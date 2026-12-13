use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::search::SearchTask;
use crate::search::result::SearchResult;
use crate::search::stop::{StopAttachment, StopToken};
use crate::search::time_control::TimeManager;

use super::AbortState;
use super::in_flight::InFlightTable;
use super::placement;
use super::root_epoch::RootEpochState;
use super::thread::{HelperJob, Thread};

/// Cap on a single `Condvar::wait_timeout` sleep so huge deadlines (such as
/// `u64::MAX` ms) cannot overflow OS timeout conversions.
const MAX_WAIT: Duration = Duration::from_secs(3600);

/// Messages that can be sent to the main thread.
pub(super) enum Message {
    /// Returns the search result or panic payload to the caller. The attachment
    /// ties the caller's stop token to this search until it ends.
    StartThinking(
        SearchTask,
        Option<StopAttachment>,
        Sender<thread::Result<SearchResult>>,
    ),

    /// Signals the thread to exit.
    Exit,
}

struct TimerJob {
    time_manager: Arc<TimeManager>,
    generation: u32,
}

struct TimerState {
    active: Option<TimerJob>,
    probing: bool,
    exit: bool,
}

struct TimerShared {
    state: Mutex<TimerState>,
    wake_timer: Condvar,
    probe_done: Condvar,
}

/// Wake handle passed to [`TimeManager`] so deadline updates wake the resident
/// timer thread without polling.
#[derive(Clone)]
pub(crate) struct TimerNotifier {
    shared: Arc<TimerShared>,
}

impl std::fmt::Debug for TimerNotifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TimerNotifier")
    }
}

impl TimerNotifier {
    pub(crate) fn notify(&self) {
        let _guard = self.shared.state.lock().unwrap();
        self.shared.wake_timer.notify_one();
    }
}

/// Resident deadline watcher thread with condition-variable waits.
struct SearchTimer {
    shared: Arc<TimerShared>,
    handle: Option<JoinHandle<()>>,
}

impl SearchTimer {
    fn new() -> Self {
        let shared = Arc::new(TimerShared {
            state: Mutex::new(TimerState {
                active: None,
                probing: false,
                exit: false,
            }),
            wake_timer: Condvar::new(),
            probe_done: Condvar::new(),
        });
        let worker_shared = shared.clone();
        let handle = thread::Builder::new()
            .name("search-timer".to_string())
            .spawn(move || Self::timer_loop(&worker_shared))
            .expect("failed to spawn timer thread");
        Self {
            shared,
            handle: Some(handle),
        }
    }

    fn start(&self, time_manager: Arc<TimeManager>, generation: u32) {
        time_manager.attach_notifier(TimerNotifier {
            shared: self.shared.clone(),
        });
        let mut state = self.shared.state.lock().unwrap();
        debug_assert!(
            state.active.is_none() && !state.probing,
            "previous search timer must be stopped before starting a new one"
        );
        state.active = Some(TimerJob {
            time_manager,
            generation,
        });
        self.shared.wake_timer.notify_one();
    }

    fn timer_loop(shared: &TimerShared) {
        let mut state = shared.state.lock().unwrap();
        loop {
            if state.exit {
                return;
            }
            let Some(job) = state.active.as_ref() else {
                state = shared.wake_timer.wait(state).unwrap();
                continue;
            };
            let Some(remaining) = job.time_manager.remaining_until_deadline() else {
                state = shared.wake_timer.wait(state).unwrap();
                continue;
            };
            if remaining.is_zero() {
                let time_manager = job.time_manager.clone();
                let generation = job.generation;
                state.probing = true;
                drop(state);

                let expired = time_manager.check_time_for(generation);

                state = shared.state.lock().unwrap();
                state.probing = false;
                if expired
                    && state
                        .active
                        .as_ref()
                        .is_some_and(|active| active.generation == generation)
                {
                    state.active = None;
                }
                shared.probe_done.notify_one();
                continue;
            }
            (state, _) = shared
                .wake_timer
                .wait_timeout(state, remaining.min(MAX_WAIT))
                .unwrap();
        }
    }

    fn stop(&self) {
        let mut state = self.shared.state.lock().unwrap();
        state.active = None;
        self.shared.wake_timer.notify_one();
        while state.probing {
            state = self.shared.probe_done.wait(state).unwrap();
        }
    }

    fn shutdown(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap();
            state.active = None;
            state.exit = true;
            self.shared.wake_timer.notify_one();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for SearchTimer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Thread pool for parallel game tree search.
pub(crate) struct ThreadPool {
    /// Collection of all threads in the pool.
    threads: Vec<Arc<Thread>>,

    /// Join handles for thread cleanup on shutdown.
    thread_handles: Vec<JoinHandle<()>>,

    /// Number of threads in the pool (at least 1).
    size: usize,

    /// Global flag indicating whether a root search is in progress so workers
    /// stay awake across pre-helper setup and phase handoffs.
    pub(super) thinking: Arc<AtomicBool>,

    /// Channel sender for sending messages to the main thread.
    sender: Sender<Message>,

    /// Generation-tagged state for aborting the current search.
    abort_state: Arc<AbortState>,

    /// Epoch of the endgame root search, shared by all threads.
    root_epoch: Arc<RootEpochState>,

    /// Endgame child positions being searched; absent in a single-thread pool.
    in_flight: Option<Arc<InFlightTable>>,

    /// Deadline watcher thread for timed searches.
    timer: SearchTimer,
}

impl ThreadPool {
    /// Creates a new thread pool with at least one thread and starts all threads
    /// immediately.
    pub(crate) fn new(n_threads: usize) -> Arc<ThreadPool> {
        let size = n_threads.max(1);
        let (sender, receiver) = mpsc::channel();

        let mut pool = ThreadPool {
            threads: Vec::with_capacity(size),
            thread_handles: Vec::with_capacity(size),
            size,
            thinking: Arc::new(AtomicBool::new(false)),
            sender,
            abort_state: Arc::new(AbortState::new()),
            root_epoch: Arc::new(RootEpochState::new()),
            in_flight: (size > 1).then(|| Arc::new(InFlightTable::new())),
            timer: SearchTimer::new(),
        };

        pool.init(receiver);
        Arc::new(pool)
    }

    /// Returns the number of threads in the pool.
    #[inline]
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// Binds each thread to its own CPU by cache topology, the main thread
    /// first; see [`placement`].
    ///
    /// Returns `false` when the platform is unsupported or the OS did not
    /// bind every thread.
    pub(crate) fn pin_threads(&self) -> bool {
        placement::pin(&self.thread_handles)
    }

    /// Initializes the thread pool by creating and starting all threads.
    fn init(&mut self, receiver: Receiver<Message>) {
        self.create_main_thread(receiver);
        self.create_worker_threads();
    }

    /// Creates a `Thread` sharing this pool's flags and registers it in `threads`.
    fn add_thread(&mut self, idx: usize) -> Arc<Thread> {
        let thread = Arc::new(Thread::new(
            idx,
            self.thinking.clone(),
            self.abort_state.clone(),
            self.root_epoch.clone(),
            self.size,
            self.in_flight.clone(),
        ));
        self.threads.push(thread.clone());
        thread
    }

    /// Creates and starts the main thread that handles control messages.
    fn create_main_thread(&mut self, receiver: Receiver<Message>) {
        let thread = self.add_thread(0);
        self.thread_handles
            .push(thread::spawn(move || thread.main_thread_loop(receiver)));
    }

    /// Creates and starts worker threads that wait in idle loops.
    fn create_worker_threads(&mut self) {
        for i in 1..self.size {
            let thread = self.add_thread(i);
            let handle = thread::spawn(move || thread.idle_loop());

            self.thread_handles.push(handle);
        }
    }

    /// Shuts down the thread pool and waits for all threads to exit.
    fn exit(&mut self) {
        if self.threads.is_empty() {
            return;
        }

        // Stop timer thread first to prevent it from setting abort flags
        self.timer.shutdown();

        // Signal all threads to exit and wake any sleeping workers
        for thread in &self.threads {
            thread.signal_exit();
        }

        // Send exit message to main thread's message loop
        // Ignore send error if receiver is already dropped
        let _ = self.sender.send(Message::Exit);

        // Panic info is absorbed (the panicking thread has already logged at
        // the panic site). A pool thread can drop the last pool reference,
        // running this on itself; it exits on its own once it returns, and
        // joining it from itself would never return.
        let current = thread::current().id();
        for handle in self.thread_handles.drain(..) {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }

        // Clear thread references
        self.threads.clear();
    }

    /// Starts a new search task on the thread pool and returns a receiver for the result.
    ///
    /// `stop` can end this search from another thread, even if it was
    /// stopped before this call. A time-controlled task also gets its
    /// deadline timer here.
    pub(crate) fn start_thinking(
        &self,
        task: SearchTask,
        stop: Option<&StopToken>,
    ) -> Receiver<thread::Result<SearchResult>> {
        debug_assert!(
            !self.threads.is_empty(),
            "Cannot start thinking: thread pool has been shut down"
        );

        let (result_sender, result_receiver) = mpsc::channel();

        // Start a fresh generation before publishing the active search; stop
        // requests and the deadline target only this generation.
        let generation = self.abort_state.begin_search();
        let stop = stop.map(|token| token.attach(&self.abort_state, generation));
        if let Some(tm) = &task.time_manager
            && tm.has_deadline()
        {
            self.timer.start(tm.clone(), generation);
        }

        // Dispatch task to main thread
        self.sender
            .send(Message::StartThinking(task, stop, result_sender))
            .expect("main thread receiver must be alive while the pool exists");

        result_receiver
    }

    /// Runs `job` on every thread but the main one.
    pub(in crate::search) fn start_helpers(&self, job: &HelperJob) {
        for thread in &self.threads[1..] {
            thread.book_helper_job(job.clone());
        }
    }

    /// Aborts the helper jobs and waits until every helper is idle.
    pub(in crate::search) fn stop_helpers(&self) {
        let helpers = &self.threads[1..];
        for thread in helpers {
            thread.abort_helper_job();
        }
        for thread in helpers {
            thread.wait_for_helper_job();
        }
    }

    /// Wakes all sleeping worker threads so they are ready before helper jobs
    /// are booked.
    pub(super) fn wake_workers(&self) {
        for thread in &self.threads[1..] {
            thread.wake();
        }
    }

    /// Returns the shared endgame root epoch state.
    pub(in crate::search) fn root_epoch(&self) -> &RootEpochState {
        &self.root_epoch
    }

    /// Returns a reference to the main thread (thread 0).
    #[cfg(test)]
    pub(crate) fn main(&self) -> &Thread {
        &self.threads[0]
    }

    /// Signals all threads to abort the current search.
    #[cfg(test)]
    pub(crate) fn abort_search(&self) {
        self.abort_state.request_abort();
    }

    /// Returns a clone of the abort state for external use (e.g., time management).
    pub(crate) fn abort_state(&self) -> Arc<AbortState> {
        self.abort_state.clone()
    }

    /// Disarms the resident timer thread if a timed search is active and waits
    /// for any in-flight deadline probe to finish.
    ///
    /// This should be called after the search result is received, or before
    /// explicitly aborting a search, to ensure clean handoff to the next search.
    pub(crate) fn stop_timer(&self) {
        self.timer.stop();
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.exit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::eval::Eval;
    use crate::player_color::PlayerColor;
    use crate::probcut::Selectivity;
    use crate::score::Score;
    use crate::search::RootPhase;
    use crate::transposition_table::TranspositionTable;

    const EXACT_SOLVE: RootPhase = RootPhase::Endgame {
        last: Selectivity::None,
    };

    fn task(
        pool: &Arc<ThreadPool>,
        eval: &Arc<Eval>,
        board: Board,
        phase: RootPhase,
        mid_selectivity: Selectivity,
    ) -> SearchTask {
        SearchTask {
            board,
            mid_selectivity,
            tt: Arc::new(TranspositionTable::new(16)),
            pool: pool.clone(),
            eval: eval.clone(),
            phase,
            multi_pv: false,
            callback: None,
            time_manager: None,
            eval_mode: None,
            corrections: Default::default(),
        }
    }

    fn ffo_41() -> Board {
        Board::from_string(
            "-OOOOO----OOOOX--OOOOOO-XXXXXOO--XXOOX--OOXOXX----OXXO---OOO--O-",
            PlayerColor::Black,
        )
        .unwrap()
    }

    #[test]
    fn workers_republish_a_searched_child_bound_at_its_parent() {
        use crate::score::DiscScore;
        use crate::search::context::SearchContext;
        use crate::search::node_type::NonPV;
        use crate::search::root_move::RootMoves;
        use crate::search::strategy::EndGameStrategy;
        use crate::search::threading::SearchThread;
        use crate::square::Square;
        use crate::transposition_table::Bound;

        fn scout(
            board: &Board,
            beta: Score,
            tt: &TranspositionTable,
            eval: &Eval,
            thread: &mut SearchThread<'_>,
        ) -> (Score, u64) {
            let roots = RootMoves::new(board);
            let mut ctx = SearchContext::new(board, Selectivity::None, roots, tt, eval);
            let score = crate::search::search::<NonPV, EndGameStrategy>(
                &mut ctx,
                board,
                board.empty_count(),
                beta - 1,
                beta,
                thread,
                true,
            );
            (score, ctx.n_nodes)
        }

        // FFO #9: White's optimum and the value of G7 are both -8 discs.
        let board = Board::from_string(
            "--XOXX--O-OOXXXX-OOOXXXX-XOXXXOXXXOXOOOXOXXOXOXX--OXOO----OOOO--",
            PlayerColor::White,
        )
        .unwrap();
        let child = board.make_move(Square::G7);
        let truth = Score::from_disc_diff(DiscScore::new(-8));
        let tt = Arc::new(TranspositionTable::new(4));
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(2);

        let on_helper = |position: Board, beta: Score| {
            let (send, recv) = std::sync::mpsc::channel();
            let tt = tt.clone();
            let eval = eval.clone();
            let job: HelperJob = Arc::new(move |thread| {
                send.send(scout(&position, beta, &tt, &eval, thread))
                    .unwrap();
            });
            pool.start_helpers(&job);
            drop(job);
            let result = recv.recv_timeout(Duration::from_secs(60)).unwrap();
            pool.stop_helpers();
            result
        };

        // First publication: search the child from the empty shared table.
        let (child_score, visited) = on_helper(child, -truth + 1);
        assert!(visited > 0);
        assert_eq!(child_score, -truth);
        let entry = tt.lookup(&child, child.hash()).unwrap();
        assert_eq!(entry.bound(), Bound::Upper);
        assert_eq!(entry.score(), child_score);
        assert_eq!(entry.depth(), child.empty_count());
        assert_eq!(entry.selectivity(), Selectivity::None);
        assert!(entry.is_endgame());
        assert!(tt.lookup(&board, board.hash()).is_none());

        // The main worker's endgame ETC uses that upper bound as a lower
        // bound on the parent. No other root child has been searched.
        let (parent_score, visited) = pool
            .main()
            .with_caches(|t| scout(&board, truth, &tt, &eval, t));
        assert!(visited > 0 && visited <= u64::from(board.legal_moves().count()));
        assert_eq!(parent_score, -child_score);
        let entry = tt.lookup(&board, board.hash()).unwrap();
        assert_eq!(entry.bound(), Bound::Lower);
        assert_eq!(entry.best_move(), Some(Square::G7));
        assert_eq!(entry.score(), truth);
        assert_eq!(entry.depth(), board.empty_count());
        assert_eq!(entry.selectivity(), Selectivity::None);
        assert!(entry.is_endgame());

        // The helper's fresh context now consumes the main worker's
        // publication at the parent without expanding another child.
        assert_eq!(on_helper(board, truth), (truth, 0));
    }

    #[test]
    fn children_claimed_elsewhere_are_still_searched() {
        use crate::move_list::MoveList;
        use crate::search::endgame;
        use crate::square::Square;

        fn descendants(board: Board, plies: u32, out: &mut Vec<Board>) {
            if plies == 0 {
                return;
            }
            for mv in MoveList::new(&board).iter() {
                let child = board.make_move_with_flipped(mv.flipped, mv.sq);
                out.push(child);
                descendants(child, plies - 1, out);
            }
        }

        let pool = ThreadPool::new(2);
        let ffo_41 = ffo_41();
        let mut positions = Vec::new();
        let plies = (ffo_41.empty_count() - endgame::MIN_DEFER_DEPTH + 1).min(3);
        descendants(ffo_41, plies, &mut positions);
        let table = pool.in_flight.as_deref().unwrap();
        let claims: Vec<_> = positions
            .iter()
            .map(|p| table.claim_fresh(p.hash()))
            .collect();
        let eval = Eval::shared_for_tests();
        let task = task(&pool, &eval, ffo_41, EXACT_SOLVE, Selectivity::None);
        let solved = pool
            .start_thinking(task, None)
            .recv_timeout(Duration::from_secs(600))
            .expect("search waited on a claimed child")
            .unwrap();
        drop(claims);
        assert_eq!(solved.score(), Some(Score::ZERO));
        assert_eq!(solved.best_move(), Some(Square::H4));
    }

    fn leaf_parent() -> (Board, Vec<Board>) {
        use crate::move_list::MoveList;
        use crate::search::endgame;

        let mut board = Board::from_string(
            "-OOO------OOOO--XXXOOXXX-XOOOXX-XXXXOOOOOXXOOOO---OXOO---OOOO---",
            PlayerColor::Black,
        )
        .unwrap();
        while board.empty_count() > endgame::MIN_DEFER_DEPTH {
            board = match board.legal_moves().iter().next() {
                Some(sq) => board.make_move(sq),
                None => board.switch_players(),
            };
        }
        let children: Vec<_> = MoveList::new(&board)
            .iter()
            .map(|mv| board.make_move_with_flipped(mv.flipped, mv.sq))
            .collect();
        assert!(children.len() >= 2);
        (board, children)
    }

    #[test]
    fn leaves_claimed_elsewhere_are_searched_after_a_bounded_wait() {
        let (board, children) = leaf_parent();
        let eval = Eval::shared_for_tests();
        let single = ThreadPool::new(1);
        let expected = single
            .start_thinking(
                task(&single, &eval, board, EXACT_SOLVE, Selectivity::None),
                None,
            )
            .recv()
            .unwrap()
            .unwrap();

        let pool = ThreadPool::new(2);
        let table = pool.in_flight.as_deref().unwrap();
        let claims: Vec<_> = children
            .iter()
            .map(|child| table.claim_fresh(child.hash()))
            .collect();
        let solved = pool
            .start_thinking(
                task(&pool, &eval, board, EXACT_SOLVE, Selectivity::None),
                None,
            )
            .recv_timeout(Duration::from_secs(600))
            .expect("search waited on a claimed leaf")
            .unwrap();
        drop(claims);
        assert_eq!(solved.score(), expected.score());
        assert_eq!(solved.best_move(), expected.best_move());
    }

    #[test]
    fn threads_alternate_between_midgame_and_endgame_helpers() {
        let pool = ThreadPool::new(8);
        let eval = Eval::shared_for_tests();
        let task = |board, phase| task(&pool, &eval, board, phase, Selectivity::Level1);
        let endgame = Board::from_string(
            "-OOO------OOOO--XXXOOXXX-XOOOXX-XXXXOOOOOXXOOOO---OXOO---OOOO---",
            PlayerColor::Black,
        )
        .unwrap();
        let midgame = Board::from_string(
            "-XXX-OO---XXOO---XXXOOO--XXXXOX--OOOOOXX---OOOX-----OO----------",
            PlayerColor::Black,
        )
        .unwrap();

        // The workers run endgame helper searches in each solve and Lazy SMP
        // helper searches in each midgame search; neither may leave state
        // behind that disturbs the other.
        for _ in 0..3 {
            let solved = pool
                .start_thinking(task(endgame, EXACT_SOLVE), None)
                .recv()
                .unwrap()
                .unwrap();
            assert!(solved.is_endgame());
            assert!(pool.in_flight.as_deref().unwrap().is_idle());

            let result = pool
                .start_thinking(task(midgame, RootPhase::Midgame { max_depth: 10 }), None)
                .recv()
                .unwrap()
                .unwrap();
            assert_eq!(result.depth(), 10);
            assert!(!pool.thinking.load(std::sync::atomic::Ordering::Acquire));
            for thread in &pool.threads {
                assert!(!thread.is_busy());
                assert!(!thread.is_search_aborted());
            }
        }
    }

    #[cfg(feature = "search-stats")]
    #[test]
    fn midgame_reports_total_nodes_and_merges_helper_counters_at_finish() {
        let pool = ThreadPool::new(2);
        let mut task = task(
            &pool,
            &Eval::shared_for_tests(),
            Board::new().make_move(crate::square::Square::D3),
            RootPhase::Midgame { max_depth: 8 },
            Selectivity::None,
        );
        let helper = Arc::clone(&pool.threads[1]);
        let (send, reports) = mpsc::channel();
        task.callback = Some(Arc::new(move |progress| {
            // Finish the helper before the main thread takes its next snapshot.
            if progress.depth == 2 {
                helper.wait_for_helper_job();
            }
            if progress.depth == 8 {
                send.send((progress.nodes, progress.counters)).unwrap();
            }
        }));
        let result = pool.start_thinking(task, None).recv().unwrap().unwrap();
        let (nodes, main) = reports.try_recv().unwrap();
        let total = result.counters();
        assert_eq!(nodes, total.n_nodes);
        assert!(main.n_nodes < total.n_nodes);
        assert!(main.tt_probes < total.tt_probes);
    }

    #[test]
    fn aborted_parallel_solve_leaves_no_claim_behind() {
        let pool = ThreadPool::new(4);
        let eval = Eval::shared_for_tests();
        let result = pool.start_thinking(
            task(&pool, &eval, ffo_41(), EXACT_SOLVE, Selectivity::None),
            None,
        );
        thread::sleep(Duration::from_millis(20));
        pool.abort_search();
        result
            .recv_timeout(Duration::from_secs(600))
            .expect("aborted solve did not return")
            .unwrap();

        // A leaked claim would make its position look busy to every later
        // search of this pool.
        assert!(!pool.thinking.load(std::sync::atomic::Ordering::Acquire));
        assert!(pool.in_flight.as_deref().unwrap().is_idle());
        for thread in &pool.threads {
            assert!(!thread.is_busy());
        }
    }

    #[test]
    fn last_pool_reference_on_worker_shuts_down_after_root_returns() {
        let pool = ThreadPool::new(2);
        let worker_pool = Arc::downgrade(&pool);
        let observed_pool = worker_pool.clone();
        let main = Arc::clone(&pool.threads[0]);
        let (retained, ready) = mpsc::channel();
        let (release, proceed) = mpsc::channel();
        let proceed = Mutex::new(proceed);
        let (exited, finished) = mpsc::channel();
        let job: HelperJob = Arc::new(move |worker| {
            let pool = worker_pool.upgrade().unwrap();
            retained.send(()).unwrap();
            if proceed.lock().unwrap().recv().is_ok() {
                drop(pool);
                exited.send(worker.is_exit_requested()).unwrap();
            }
        });
        pool.start_helpers(&job);
        drop(job);
        let timeout = Duration::from_secs(10);
        ready
            .recv_timeout(timeout)
            .expect("worker did not retain the pool");

        let eval = Eval::shared_for_tests();
        let root = task(
            &pool,
            &eval,
            Board::new(),
            RootPhase::Midgame { max_depth: 1 },
            Selectivity::None,
        );
        let result = pool.start_thinking(root, None);
        drop(pool);
        let result = result.recv_timeout(timeout).unwrap().unwrap();
        assert!(result.best_move().is_some());
        assert!(!main.is_exit_requested());

        release.send(()).unwrap();
        assert!(
            finished
                .recv_timeout(timeout)
                .expect("worker did not finish dropping the pool")
        );
        assert!(main.is_exit_requested());
        assert!(observed_pool.upgrade().is_none());
    }

    #[test]
    fn resident_timer_reuses_thread_and_wakes_on_shortened_deadline() {
        use crate::search::time_control::TimeControlMode;

        let timer = SearchTimer::new();
        let abort = Arc::new(AbortState::new());

        // First search: short fixed deadline expires and aborts its generation.
        let gen1 = abort.begin_search();
        let tm1 = Arc::new(TimeManager::new(
            TimeControlMode::Fixed {
                time_per_move_ms: 20,
            },
            abort.clone(),
            40,
            false,
        ));
        timer.start(tm1, gen1);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !abort.is_aborted() {
            assert!(
                std::time::Instant::now() < deadline,
                "first timed search did not abort"
            );
            thread::sleep(Duration::from_millis(2));
        }
        timer.stop();

        // Second search: long Fischer deadline shortened when entering endgame
        // mode wakes the parked timer promptly instead of sleeping for the old
        // budget.
        let gen2 = abort.begin_search();
        let tm2 = Arc::new(TimeManager::new(
            TimeControlMode::Fischer {
                main_time_ms: 5_000,
                increment_ms: 0,
            },
            abort.clone(),
            20,
            false,
        ));
        timer.start(tm2.clone(), gen2);
        // Let the timer enter wait_timeout on the initial budget, then shrink
        // optimum_time_ms via report_iteration (or stop cleanly).
        thread::sleep(Duration::from_millis(10));
        assert!(!abort.is_aborted());
        tm2.shrink_deadline_for_test(15);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !abort.is_aborted() {
            assert!(
                std::time::Instant::now() < deadline,
                "timer did not wake for shortened deadline"
            );
            thread::sleep(Duration::from_millis(2));
        }
        timer.stop();
    }
}
