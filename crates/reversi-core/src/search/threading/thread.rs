use std::cell::SyncUnsafeCell;
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::search;
use crate::search::endgame::EndGameCaches;
use crate::util::align::Align64;

use super::AbortState;
use super::in_flight::{Claim, FreshClaim, InFlightTable};
use super::pool::Message;
use super::root_epoch::{RootEpoch, RootEpochState};

/// Search the main thread hands to the other threads of the pool, such as a
/// Lazy SMP helper search; each runs it until it returns or is aborted.
pub(in crate::search) type HelperJob = Arc<dyn Fn(&Arc<Thread>) + Send + Sync>;

/// Binding of a thread to a root epoch; dropping it unbinds the thread.
pub(in crate::search) struct RootEpochGuard<'a>(&'a Thread);

impl Drop for RootEpochGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.expected_root_epoch.store(0, Ordering::Relaxed);
    }
}

/// A worker thread in the thread pool.
pub struct Thread {
    /// Mutex used with the condition variable for thread sleeping.
    pub(super) mutex_for_sleep_condition: Mutex<()>,

    /// Condition variable for waking up idle threads.
    sleep_condition: Condvar,

    /// Unique index of this thread in the pool.
    pub(super) idx: usize,

    /// Abort state of the pool this thread belongs to.
    abort_state: Arc<AbortState>,

    /// Helper job this thread is booked for, taken when the job starts.
    helper_job: Mutex<Option<HelperJob>>,

    /// Set by the main thread to end this thread's helper job.
    helper_job_aborted: AtomicBool,

    /// Epoch of the endgame root search, shared by all threads of the pool.
    root_epoch: Arc<RootEpochState>,

    /// Raw epoch this thread's endgame root search is bound to; 0 while
    /// unbound. Written only by the thread itself.
    expected_root_epoch: AtomicU64,

    /// Number of threads in the pool.
    pool_size: usize,

    /// Endgame child positions being searched; `None` in a single-thread pool.
    in_flight: Option<Arc<InFlightTable>>,

    /// Endgame cache set owned by this search thread.
    ///
    /// Access is owner-only through `endgame_caches`, on the OS thread that is
    /// currently executing search work for this `Thread`.
    endgame_caches: SyncUnsafeCell<EndGameCaches>,

    /// Shared flag indicating if the engine is thinking.
    thinking: Arc<AtomicBool>,

    /// Flag indicating if the thread has completed initialization.
    pub(super) ready: AtomicBool,

    /// Flag indicating if this thread is currently searching.
    ///
    /// Cache-padded: hot cross-thread atomic; isolate from neighbour writes.
    pub(super) searching: Align64<AtomicBool>,

    failed: AtomicBool,

    /// Flag signaling the thread to exit.
    pub(super) exit: AtomicBool,
}

impl Thread {
    /// Creates a new thread with the given index.
    pub(super) fn new(
        idx: usize,
        thinking: Arc<AtomicBool>,
        abort_state: Arc<AbortState>,
        root_epoch: Arc<RootEpochState>,
        pool_size: usize,
        in_flight: Option<Arc<InFlightTable>>,
    ) -> Thread {
        Thread {
            mutex_for_sleep_condition: Mutex::new(()),
            sleep_condition: Condvar::new(),
            idx,
            abort_state,
            helper_job: Mutex::new(None),
            helper_job_aborted: AtomicBool::new(false),
            root_epoch,
            expected_root_epoch: AtomicU64::new(0),
            pool_size,
            in_flight,
            endgame_caches: SyncUnsafeCell::new(EndGameCaches::for_thread_count(pool_size)),
            thinking,
            ready: AtomicBool::new(false),
            searching: Align64(AtomicBool::new(false)),
            failed: AtomicBool::new(false),
            exit: AtomicBool::new(false),
        }
    }

    /// Borrows this thread's endgame cache set.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(in crate::search) fn endgame_caches(&self) -> &mut EndGameCaches {
        // SAFETY: endgame caches are owner-only search scratch state. Search
        // recursion receives the `Thread` for the currently executing OS thread,
        // and no cross-thread code calls this method.
        unsafe { &mut *self.endgame_caches.get() }
    }

    /// Returns this thread's index in the pool; the main thread is 0.
    #[inline]
    pub(in crate::search) fn idx(&self) -> usize {
        self.idx
    }

    /// Returns `true` when the pool has more than one search thread.
    #[inline]
    pub(in crate::search) fn is_parallel_pool(&self) -> bool {
        self.pool_size > 1
    }

    /// Returns the number of threads in the pool.
    #[inline]
    pub(in crate::search) fn pool_size(&self) -> usize {
        self.pool_size
    }

    #[inline]
    pub(in crate::search) fn claim_fresh_hash(&self, hash: u64) -> FreshClaim<'_> {
        self.in_flight.as_ref().map_or_else(
            || FreshClaim::Acquired(Claim::untracked()),
            |table| table.claim_fresh(hash),
        )
    }

    #[inline]
    pub(in crate::search) fn enter_hash(&self, hash: u64) -> Claim<'_> {
        self.in_flight
            .as_ref()
            .map_or_else(Claim::untracked, |table| table.enter(hash))
    }

    #[inline]
    pub(in crate::search) fn active_count_hash(&self, hash: u64) -> u8 {
        self.in_flight
            .as_ref()
            .map_or(0, |table| table.active_count(hash))
    }

    #[inline]
    pub(in crate::search) fn root_epoch(&self) -> &RootEpochState {
        &self.root_epoch
    }

    /// Binds this thread's search to `epoch`: [`should_stop`](Self::should_stop)
    /// then reports the end of that epoch until the guard is dropped.
    #[inline]
    pub(in crate::search) fn bind_root_epoch(&self, epoch: RootEpoch) -> RootEpochGuard<'_> {
        self.expected_root_epoch
            .store(epoch.get(), Ordering::Relaxed);
        RootEpochGuard(self)
    }

    pub(super) fn notify_one(&self) {
        let _lock = self.mutex_for_sleep_condition.lock().unwrap();
        self.sleep_condition.notify_one();
    }

    pub(super) fn idle_loop(self: &Arc<Self>) {
        while !self.exit.load(Ordering::Acquire) {
            while self.searching.load(Ordering::Acquire) {
                let helper_job = self.helper_job.lock().unwrap().take();
                if let Some(job) = helper_job {
                    self.run_helper_job(&job);
                }
            }

            if !self.thinking.load(Ordering::Acquire) {
                let mut guard = self.mutex_for_sleep_condition.lock().unwrap();
                self.ready.store(true, Ordering::Release);
                while !self.exit.load(Ordering::Acquire) && !self.thinking.load(Ordering::Acquire) {
                    guard = self.sleep_condition.wait(guard).unwrap();
                }
            } else {
                thread::yield_now();
            }
        }
    }

    /// Runs the helper job this thread is booked for, then becomes idle.
    fn run_helper_job(self: &Arc<Self>, job: &HelperJob) {
        struct FinishJob<'a>(&'a Thread);

        impl Drop for FinishJob<'_> {
            fn drop(&mut self) {
                let _guard = self.0.helper_job.lock().unwrap();
                if thread::panicking() {
                    self.0.failed.store(true, Ordering::Relaxed);
                }
                self.0.searching.store(false, Ordering::Release);
            }
        }

        let _finish_job = FinishJob(self);
        job(self);
    }

    /// Runs the main thread message processing loop.
    pub(super) fn main_thread_loop(self: Arc<Self>, receiver: Receiver<Message>) {
        loop {
            if self.exit.load(Ordering::Acquire) {
                break;
            }

            let message = receiver.recv();

            match message {
                Ok(Message::StartThinking(task, stop, result_sender)) => {
                    self.searching.store(true, Ordering::Release);

                    let pool = task.pool.clone();
                    pool.notify_all();

                    let result = search::search_root(task, &self);

                    drop(stop);

                    self.searching.store(false, Ordering::Release);
                    pool.thinking.store(false, Ordering::Release);
                    // Leave ThreadPool::drop to the caller, which owns the pool.
                    drop(pool);

                    let _ = result_sender.send(result);
                }
                Ok(Message::Exit) => {
                    self.exit.store(true, Ordering::Release);
                    break;
                }
                Err(_) => {
                    break;
                }
            }
        }
    }

    /// Books this idle thread for the helper job `job`.
    pub(super) fn book_helper_job(&self, job: HelperJob) {
        let mut slot = self.helper_job.lock().unwrap();
        if self.failed.load(Ordering::Relaxed) {
            return;
        }
        debug_assert!(!self.searching.load(Ordering::Relaxed));
        *slot = Some(job);
        self.searching.store(true, Ordering::Release);
    }

    /// Asks this thread to end its helper job.
    pub(super) fn abort_helper_job(&self) {
        self.helper_job_aborted.store(true, Ordering::Relaxed);
    }

    /// Waits until this thread has ended its helper job, then withdraws the
    /// abort request so later searches run normally.
    pub(super) fn wait_for_helper_job(&self) {
        while self.searching.load(Ordering::Acquire) {
            spin_loop();
        }
        self.helper_job_aborted.store(false, Ordering::Relaxed);
    }

    /// Returns `true` if this thread's search has been aborted: the whole
    /// search by a deadline or an external request, or this thread's helper
    /// job by the main thread.
    #[inline]
    pub fn is_search_aborted(&self) -> bool {
        self.abort_state.is_aborted() || self.helper_job_aborted.load(Ordering::Relaxed)
    }

    /// Returns the root epoch this thread's search is bound to, if any.
    #[inline]
    pub(in crate::search) fn bound_root_epoch(&self) -> Option<RootEpoch> {
        RootEpoch::from_raw_active(self.expected_root_epoch.load(Ordering::Relaxed))
    }

    /// Returns `true` when the root epoch this thread is bound to has ended.
    #[inline]
    pub(in crate::search) fn root_job_stopped(&self) -> bool {
        self.bound_root_epoch()
            .is_some_and(|expected| !self.root_epoch.is_active(expected))
    }

    /// Returns `true` when the current branch should abandon its result:
    /// either the root epoch it searches under has ended, or the whole search
    /// has been aborted.
    #[inline]
    pub fn should_stop(&self) -> bool {
        self.root_job_stopped() || self.is_search_aborted()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_epoch_binding_detects_completion_and_clears_on_drop() {
        let epoch_state = Arc::new(RootEpochState::new());
        let epoch = epoch_state.publish_next(|_| {});
        let worker = Thread::new(
            0,
            Arc::new(AtomicBool::new(true)),
            Arc::new(AbortState::new()),
            epoch_state.clone(),
            2,
            None,
        );

        assert!(!worker.should_stop());
        {
            let _guard = worker.bind_root_epoch(epoch);
            assert!(!worker.should_stop());
            epoch_state.finish(epoch);
            assert!(worker.root_job_stopped());
            assert!(worker.should_stop());
        }
        assert!(!worker.root_job_stopped());
        assert!(!worker.should_stop());
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn panicking_helper_job_clears_assignment_and_stops_accepting_work() {
        let worker = Arc::new(Thread::new(
            1,
            Arc::new(AtomicBool::new(true)),
            Arc::new(AbortState::new()),
            Arc::new(RootEpochState::new()),
            2,
            None,
        ));
        worker.book_helper_job(Arc::new(|_| panic!("helper job fixture")));
        let handle = {
            let worker = worker.clone();
            thread::spawn(move || worker.idle_loop())
        };
        let panic = handle.join().unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"helper job fixture"));
        assert!(
            !worker.searching.load(Ordering::Acquire),
            "exited helper job remained assigned"
        );
        worker.book_helper_job(Arc::new(|_| unreachable!()));
        assert!(!worker.searching.load(Ordering::Acquire));
    }
}
