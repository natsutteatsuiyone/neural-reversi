use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::search;
use crate::search::endgame::EndGameCaches;

use super::AbortState;
use super::in_flight::{Claim, FreshClaim, InFlightTable};
use super::pool::Message;
use super::root_epoch::{RootEpoch, RootEpochState};

/// Search the main thread hands to the other threads of the pool, such as a
/// Lazy SMP helper search; each runs it until it returns or is aborted.
pub(in crate::search) type HelperJob = Arc<dyn Fn(&mut SearchThread<'_>) + Send + Sync>;

/// Pairs a shared [`Thread`] handle with the OS thread's exclusively owned
/// [`EndGameCaches`].
pub(crate) struct SearchThread<'a> {
    thread: &'a Thread,
    caches: &'a mut EndGameCaches,
}

impl<'a> SearchThread<'a> {
    /// Creates a search handle binding `thread` to `caches` on the executing OS thread.
    #[inline]
    pub(in crate::search) fn new(thread: &'a Thread, caches: &'a mut EndGameCaches) -> Self {
        Self { thread, caches }
    }

    /// Returns the underlying shared [`Thread`] reference without borrowing `self`.
    #[inline(always)]
    pub(in crate::search) fn as_thread(&self) -> &'a Thread {
        self.thread
    }

    /// Borrows this thread's endgame cache set.
    #[inline(always)]
    pub(in crate::search) fn endgame_caches(&mut self) -> &mut EndGameCaches {
        self.caches
    }

    /// Splits into disjoint references to the shared [`Thread`] and mutable [`EndGameCaches`].
    #[inline(always)]
    pub(in crate::search) fn split(&mut self) -> (&'a Thread, &mut EndGameCaches) {
        (self.thread, self.caches)
    }
}

impl Deref for SearchThread<'_> {
    type Target = Thread;

    #[inline(always)]
    fn deref(&self) -> &Thread {
        self.thread
    }
}

/// Binding of a thread to a root epoch; dropping it unbinds the thread.
pub(in crate::search) struct RootEpochGuard<'a>(&'a Thread);

impl Drop for RootEpochGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.expected_root_epoch.store(0, Ordering::Relaxed);
    }
}

/// Lifecycle state of a worker thread, guarded by [`Thread::worker`].
#[derive(Default)]
struct WorkerSlot {
    job: Option<HelperJob>,
    running: bool,
    failed: bool,
    exit: bool,
}

/// A search thread in the thread pool.
// Cache-line aligned so adjacent `Arc<Thread>` allocations never share a cache line.
#[repr(C, align(64))]
pub(crate) struct Thread {
    /// Abort state of the pool this thread belongs to.
    abort_state: Arc<AbortState>,

    /// Epoch of the endgame root search, shared by all threads of the pool.
    root_epoch: Arc<RootEpochState>,

    /// Raw epoch this thread's endgame root search is bound to; 0 while
    /// unbound. Written only by the thread itself.
    expected_root_epoch: AtomicU64,

    /// Endgame child positions being searched; `None` in a single-thread pool.
    in_flight: Option<Arc<InFlightTable>>,

    /// Set by the main thread to end this thread's helper job.
    helper_job_aborted: AtomicBool,

    /// Unique index of this thread in the pool (0 for the main thread).
    idx: usize,

    /// Number of threads in the pool.
    pool_size: usize,

    /// Cold worker lifecycle state (job booking, completion, failure, shutdown).
    worker: Mutex<WorkerSlot>,

    /// Shared flag indicating whether the pool is actively running a search.
    thinking: Arc<AtomicBool>,

    /// Fast-path flag mirrored with [`WorkerSlot::job`] so awake workers avoid
    /// locking [`Self::worker`] while waiting for a helper job.
    has_job: AtomicBool,

    /// Fast-path flag mirrored with [`WorkerSlot::exit`] so awake workers
    /// observe shutdown without locking [`Self::worker`].
    exit: AtomicBool,

    /// Notifies a sleeping worker that a job was booked, thinking started, or
    /// exit was requested.
    worker_wake: Condvar,

    /// Notifies the main thread waiting in [`wait_for_helper_job`](Self::wait_for_helper_job).
    worker_done: Condvar,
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
            idx,
            abort_state,
            helper_job_aborted: AtomicBool::new(false),
            root_epoch,
            expected_root_epoch: AtomicU64::new(0),
            pool_size,
            in_flight,
            worker: Mutex::new(WorkerSlot::default()),
            thinking,
            has_job: AtomicBool::new(false),
            exit: AtomicBool::new(false),
            worker_wake: Condvar::new(),
            worker_done: Condvar::new(),
        }
    }

    /// Returns this thread's index in the pool; the main thread is 0.
    #[inline]
    pub(in crate::search) fn idx(&self) -> usize {
        self.idx
    }

    /// Returns `true` when the pool has more than one search thread.
    #[inline]
    pub(in crate::search) fn is_parallel_pool(&self) -> bool {
        debug_assert_eq!(self.pool_size > 1, self.in_flight.is_some());
        self.in_flight.is_some()
    }

    /// Returns the number of threads in the pool.
    #[inline]
    pub(in crate::search) fn pool_size(&self) -> usize {
        self.pool_size
    }

    #[inline(always)]
    pub(in crate::search) fn claim_fresh_hash(&self, hash: u64) -> FreshClaim<'_> {
        self.in_flight.as_deref().map_or_else(
            || FreshClaim::Acquired(Claim::untracked()),
            |table| table.claim_fresh(hash),
        )
    }

    #[inline(always)]
    pub(in crate::search) fn enter_hash(&self, hash: u64) -> Claim<'_> {
        self.in_flight
            .as_deref()
            .map_or_else(Claim::untracked, |table| table.enter(hash))
    }

    #[inline(always)]
    pub(in crate::search) fn active_count_hash(&self, hash: u64) -> u8 {
        self.in_flight
            .as_deref()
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

    /// Wakes this worker if it is sleeping on [`Self::worker_wake`].
    pub(super) fn wake(&self) {
        let _slot = self.worker.lock().unwrap();
        self.worker_wake.notify_one();
    }

    /// Runs the worker idle loop until shutdown is signaled.
    pub(super) fn idle_loop(&self) {
        let mut caches = EndGameCaches::for_thread_count(self.pool_size);
        while !self.exit.load(Ordering::Acquire) {
            if self.has_job.load(Ordering::Acquire) {
                let mut slot = self.worker.lock().unwrap();
                if slot.exit {
                    return;
                }
                self.has_job.store(false, Ordering::Relaxed);
                if let Some(job) = slot.job.take() {
                    drop(slot);
                    self.run_helper_job(&job, &mut caches);
                    continue;
                }
            }

            if self.thinking.load(Ordering::Acquire) {
                thread::yield_now();
                continue;
            }

            let mut slot = self.worker.lock().unwrap();
            while !slot.exit && !self.thinking.load(Ordering::Acquire) && slot.job.is_none() {
                slot = self.worker_wake.wait(slot).unwrap();
            }
            if slot.exit {
                return;
            }
            if let Some(job) = slot.job.take() {
                self.has_job.store(false, Ordering::Relaxed);
                drop(slot);
                self.run_helper_job(&job, &mut caches);
            }
        }
    }

    /// Runs the helper job this thread is booked for, then marks it idle.
    fn run_helper_job(&self, job: &HelperJob, caches: &mut EndGameCaches) {
        struct FinishJob<'a>(&'a Thread);

        impl Drop for FinishJob<'_> {
            fn drop(&mut self) {
                let mut slot = self.0.worker.lock().unwrap();
                if thread::panicking() {
                    slot.failed = true;
                }
                slot.running = false;
                self.0.worker_done.notify_one();
            }
        }

        let _finish_job = FinishJob(self);
        let mut search_thread = SearchThread::new(self, caches);
        job(&mut search_thread);
    }

    /// Runs the main thread message processing loop.
    pub(super) fn main_thread_loop(&self, receiver: Receiver<Message>) {
        struct ClearThinking<'a>(&'a AtomicBool);

        impl Drop for ClearThinking<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }

        let mut caches = EndGameCaches::for_thread_count(self.pool_size);
        while let Ok(message) = receiver.recv() {
            match message {
                Message::StartThinking(task, stop, result_sender) => {
                    let pool = task.pool.clone();
                    // Keep workers awake across pre-helper setup and midgame-to-endgame
                    // handoffs; single writer (main thread) avoids races across queued tasks.
                    pool.thinking.store(true, Ordering::Release);
                    let clear_thinking = ClearThinking(&pool.thinking);
                    pool.wake_workers();
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let mut search_thread = SearchThread::new(self, &mut caches);
                        search::search_root(task, &mut search_thread)
                    }));
                    drop(stop);
                    drop(clear_thinking);
                    // Leave ThreadPool::drop to the caller, which owns the pool.
                    drop(pool);
                    let _ = result_sender.send(result);
                }
                Message::Exit => break,
            }
        }
    }

    /// Books this idle worker thread for `job` and wakes it.
    pub(super) fn book_helper_job(&self, job: HelperJob) {
        let mut slot = self.worker.lock().unwrap();
        if slot.failed || slot.exit {
            return;
        }
        debug_assert!(!slot.running && slot.job.is_none());
        slot.job = Some(job);
        slot.running = true;
        self.has_job.store(true, Ordering::Release);
        self.worker_wake.notify_one();
    }

    /// Asks this thread to end its helper job.
    pub(super) fn abort_helper_job(&self) {
        self.helper_job_aborted.store(true, Ordering::Relaxed);
    }

    /// Waits until this thread has ended its helper job, then withdraws the
    /// abort request so later searches run normally.
    pub(super) fn wait_for_helper_job(&self) {
        let mut slot = self.worker.lock().unwrap();
        while slot.running {
            slot = self.worker_done.wait(slot).unwrap();
        }
        self.helper_job_aborted.store(false, Ordering::Relaxed);
    }

    /// Marks this thread for shutdown and wakes it if sleeping.
    pub(super) fn signal_exit(&self) {
        let mut slot = self.worker.lock().unwrap();
        slot.exit = true;
        self.exit.store(true, Ordering::Release);
        self.worker_wake.notify_one();
    }

    #[cfg(test)]
    pub(super) fn is_busy(&self) -> bool {
        self.worker.lock().unwrap().running
    }

    #[cfg(test)]
    pub(super) fn is_exit_requested(&self) -> bool {
        self.worker.lock().unwrap().exit
    }

    /// Returns `true` if this thread's search has been aborted: the whole
    /// search by a deadline or an external request, or this thread's helper
    /// job by the main thread.
    #[inline]
    pub(in crate::search) fn is_search_aborted(&self) -> bool {
        self.abort_state.is_aborted() || self.helper_job_aborted.load(Ordering::Relaxed)
    }

    /// Returns the root epoch this thread's search is bound to, if any.
    #[inline]
    pub(in crate::search) fn bound_root_epoch(&self) -> Option<RootEpoch> {
        RootEpoch::from_raw_active(self.expected_root_epoch.load(Ordering::Relaxed))
    }

    /// Returns `true` when the root epoch this thread is bound to has ended.
    #[inline]
    fn root_job_stopped(&self) -> bool {
        self.bound_root_epoch()
            .is_some_and(|expected| !self.root_epoch.is_active(expected))
    }

    /// Returns `true` when the current branch should abandon its result:
    /// either the root epoch it searches under has ended, or the whole search
    /// has been aborted.
    #[inline]
    pub(in crate::search) fn should_stop(&self) -> bool {
        self.root_job_stopped() || self.is_search_aborted()
    }

    #[cfg(test)]
    pub(in crate::search) fn with_caches<R>(
        &self,
        f: impl FnOnce(&mut SearchThread<'_>) -> R,
    ) -> R {
        let mut caches = EndGameCaches::for_thread_count(self.pool_size);
        let mut search_thread = SearchThread::new(self, &mut caches);
        f(&mut search_thread)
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
            Arc::new(AtomicBool::new(false)),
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
            Arc::new(AtomicBool::new(false)),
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
        assert!(!worker.is_busy(), "exited helper job remained assigned");
        worker.book_helper_job(Arc::new(|_| unreachable!()));
        assert!(!worker.is_busy());
    }

    #[test]
    fn awake_worker_runs_booked_job_and_exits_while_thinking() {
        use std::sync::mpsc;
        use std::time::Duration;

        let thinking = Arc::new(AtomicBool::new(true));
        let worker = Arc::new(Thread::new(
            1,
            thinking,
            Arc::new(AbortState::new()),
            Arc::new(RootEpochState::new()),
            2,
            None,
        ));
        let handle = {
            let worker = worker.clone();
            thread::spawn(move || worker.idle_loop())
        };

        let (done_tx, done_rx) = mpsc::channel();
        worker.book_helper_job(Arc::new(move |t| {
            done_tx.send(t.idx()).unwrap();
        }));
        assert_eq!(done_rx.recv_timeout(Duration::from_secs(10)).unwrap(), 1);
        worker.wait_for_helper_job();
        assert!(!worker.is_busy());

        // Shutdown must still stop a worker spinning in the awake path.
        worker.signal_exit();
        handle.join().expect("worker thread panicked on exit");
    }
}
