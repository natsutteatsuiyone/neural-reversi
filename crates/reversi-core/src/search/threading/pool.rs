use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::search::SearchTask;
use crate::search::result::SearchResult;
use crate::search::stop::{StopAttachment, StopToken};
use crate::search::time_control::TimeManager;

use super::AbortState;
use super::in_flight::InFlightTable;
use super::root_epoch::RootEpochState;
use super::thread::{HelperJob, Thread};

/// Interval in milliseconds at which the timer thread checks the search deadline.
const CHECK_INTERVAL_MS: u64 = 1;

/// Interval between polls while waiting for threads to signal ready.
const READY_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Messages that can be sent to the main thread.
pub(super) enum Message {
    /// Starts a new search with the given task and returns results via the
    /// sender. The attachment ties the caller's stop token to this search
    /// until it ends.
    StartThinking(SearchTask, Option<StopAttachment>, Sender<SearchResult>),

    /// Signals the thread to exit.
    Exit,
}

/// Thread pool for parallel game tree search.
pub struct ThreadPool {
    /// Collection of all threads in the pool.
    pub(super) threads: Vec<Arc<Thread>>,

    /// Join handles for thread cleanup on shutdown.
    thread_handles: Vec<JoinHandle<()>>,

    /// Number of threads in the pool.
    pub(crate) size: usize,

    /// Global flag indicating if the engine is thinking.
    pub(super) thinking: Arc<AtomicBool>,

    /// Channel sender for sending messages to the main thread.
    sender: Sender<Message>,

    /// Generation-tagged state for aborting the current search.
    abort_state: Arc<AbortState>,

    /// Epoch of the endgame root search, shared by all threads.
    root_epoch: Arc<RootEpochState>,

    /// Endgame child positions being searched; absent in a single-thread pool.
    in_flight: Option<Arc<InFlightTable>>,

    /// Handle for the timer thread (protected by mutex for interior mutability).
    timer_handle: Mutex<Option<JoinHandle<()>>>,

    /// Flag to signal the timer thread to stop.
    timer_stop: Arc<AtomicBool>,
}

impl ThreadPool {
    /// Creates a new thread pool with the specified number of threads and starts them
    /// immediately.
    pub fn new(n_threads: usize) -> Arc<ThreadPool> {
        let (sender, receiver) = mpsc::channel();

        let mut pool = ThreadPool {
            threads: Vec::new(),
            thread_handles: Vec::new(),
            size: n_threads,
            thinking: Arc::new(AtomicBool::new(false)),
            sender,
            abort_state: Arc::new(AbortState::new()),
            root_epoch: Arc::new(RootEpochState::new()),
            in_flight: (n_threads > 1).then(|| Arc::new(InFlightTable::new())),
            timer_handle: Mutex::new(None),
            timer_stop: Arc::new(AtomicBool::new(false)),
        };

        pool.init(receiver);
        Arc::new(pool)
    }

    /// Initializes the thread pool by creating and starting all threads.
    fn init(&mut self, receiver: Receiver<Message>) {
        self.create_main_thread(receiver);
        self.create_worker_threads();
        self.wait_for_threads_ready();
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

    /// Waits for all threads to signal they are ready.
    fn wait_for_threads_ready(&self) {
        self.main().ready.store(true, Ordering::Release);

        while !self.all_threads_ready() {
            thread::sleep(READY_POLL_INTERVAL);
        }
    }

    /// Checks whether all threads have signaled they are ready.
    fn all_threads_ready(&self) -> bool {
        self.threads
            .iter()
            .all(|thread| thread.ready.load(Ordering::Acquire))
    }

    /// Shuts down the thread pool and waits for all threads to exit.
    fn exit(&mut self) {
        if self.threads.is_empty() {
            return;
        }

        // Stop timer thread first to prevent it from setting abort flags
        self.stop_timer();

        // Signal all worker threads to exit and wake them up
        for thread in &self.threads {
            let _lock = thread.mutex_for_sleep_condition.lock().unwrap();
            thread.exit.store(true, Ordering::Release);
        }

        // Wake up all sleeping threads so they can observe the exit flag
        self.notify_all();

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
    ) -> Receiver<SearchResult> {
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
            self.start_timer(tm.clone(), generation);
        }

        // Mark pool as actively thinking before sending message
        self.thinking.store(true, Ordering::Release);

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

    /// Returns a reference to the main thread (thread 0).
    pub(crate) fn main(&self) -> &Arc<Thread> {
        &self.threads[0]
    }

    /// Wakes up all threads in the pool.
    pub(super) fn notify_all(&self) {
        for thread in &self.threads {
            thread.notify_one();
        }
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

    /// Starts a timer thread that will abort search `generation` when the
    /// deadline is reached.
    ///
    /// [`start_thinking`](Self::start_thinking) skips this timer in infinite mode.
    ///
    /// - Checks every `CHECK_INTERVAL_MS` milliseconds against the current deadline
    /// - Responds to dynamic time extensions from the [`TimeManager`]
    /// - Exits cleanly when:
    ///   - Deadline is reached (requests abort)
    ///   - [`stop_timer`](Self::stop_timer) is called (search completed early)
    fn start_timer(&self, time_manager: Arc<TimeManager>, generation: u32) {
        self.timer_stop.store(false, Ordering::Release);

        let stop_flag = self.timer_stop.clone();

        let handle = thread::Builder::new()
            .name("search-timer".to_string())
            .spawn(move || {
                Self::timer_loop(&time_manager, generation, &stop_flag);
            })
            .expect("failed to spawn timer thread");

        *self.timer_handle.lock().unwrap() = Some(handle);
    }

    /// Runs the timer thread loop.
    fn timer_loop(time_manager: &TimeManager, generation: u32, stop_flag: &AtomicBool) {
        const CHECK_INTERVAL: Duration = Duration::from_millis(CHECK_INTERVAL_MS);

        while !stop_flag.load(Ordering::Acquire) && !time_manager.check_time_for(generation) {
            thread::sleep(CHECK_INTERVAL);
        }
    }

    /// Stops the timer thread if running.
    ///
    /// This should be called after the search result is received, or before
    /// explicitly aborting a search, to ensure clean shutdown.
    pub(crate) fn stop_timer(&self) {
        self.timer_stop.store(true, Ordering::Release);

        if let Some(handle) = self.timer_handle.lock().unwrap().take() {
            let _ = handle.join();
        }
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
        use crate::square::Square;
        use crate::transposition_table::Bound;

        fn scout(
            board: &Board,
            beta: Score,
            tt: &TranspositionTable,
            eval: &Eval,
            thread: &Arc<Thread>,
        ) -> (Score, u64) {
            let roots = RootMoves::new(board);
            let mut ctx = SearchContext::new(board, Selectivity::None, &roots, tt, eval);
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
        pool.thinking.store(true, Ordering::Release);
        pool.notify_all();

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
        let (parent_score, visited) = scout(&board, truth, &tt, &eval, pool.main());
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
            .expect("search waited on a claimed child");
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
            .expect("search waited on a claimed leaf");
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
                .unwrap();
            assert!(solved.is_endgame());
            assert!(pool.in_flight.as_deref().unwrap().is_idle());

            let result = pool
                .start_thinking(task(midgame, RootPhase::Midgame { max_depth: 10 }), None)
                .recv()
                .unwrap();
            assert_eq!(result.depth(), 10);
            for thread in &pool.threads {
                assert!(!thread.searching.load(Ordering::Acquire));
                assert!(!thread.is_search_aborted());
            }
        }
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
            .expect("aborted solve did not return");

        // A leaked claim would make its position look busy to every later
        // search of this pool.
        assert!(pool.in_flight.as_deref().unwrap().is_idle());
        for thread in &pool.threads {
            assert!(!thread.searching.load(Ordering::Acquire));
        }
    }

    #[test]
    fn last_pool_reference_on_worker_shuts_down_after_root_returns() {
        let pool = ThreadPool::new(2);
        let worker_pool = Arc::downgrade(&pool);
        let observed_pool = worker_pool.clone();
        let main = pool.main().clone();
        let (retained, ready) = mpsc::channel();
        let (release, proceed) = mpsc::channel();
        let proceed = Mutex::new(proceed);
        let (exited, finished) = mpsc::channel();
        let job: HelperJob = Arc::new(move |worker| {
            let pool = worker_pool.upgrade().unwrap();
            retained.send(()).unwrap();
            if proceed.lock().unwrap().recv().is_ok() {
                drop(pool);
                exited.send(worker.exit.load(Ordering::Acquire)).unwrap();
            }
        });
        pool.thinking.store(true, Ordering::Release);
        pool.start_helpers(&job);
        drop(job);
        pool.notify_all();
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
        assert!(result.recv_timeout(timeout).unwrap().best_move().is_some());
        assert!(!main.exit.load(Ordering::Acquire));

        release.send(()).unwrap();
        assert!(
            finished
                .recv_timeout(timeout)
                .expect("worker did not finish dropping the pool")
        );
        assert!(main.exit.load(Ordering::Acquire));
        assert!(observed_pool.upgrade().is_none());
    }
}
