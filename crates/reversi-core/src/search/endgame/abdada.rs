//! Parallel endgame root search in the manner of Simplified ABDADA.
//!
//! Every thread of the pool searches the same root with the same window and
//! shares results through the transposition table; the move loop in
//! `search::pvs` spreads the threads over the tree with the in-flight table.
//! Each root search is one epoch: the first thread to complete it publishes
//! its result and ends the epoch, which stops the others.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::eval::{Eval, EvalMode};
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::counters::SearchCounters;
use crate::search::node_type::Root;
use crate::search::root_move::{RootMove, RootMoves};
use crate::search::strategy::EndGameStrategy;
use crate::search::threading::{
    HelperJob, RootEpoch, RootEpochState, SearchThread, Thread, ThreadPool,
};
use crate::search::{SearchTask, search};
use crate::transposition_table::TranspositionTable;

use super::{DEPTH_TO_NWS, MAX_NWS_EMPTIES};

/// Fewest empties of a root the helpers join: the first depth above the
/// null-window leaves.
pub(in crate::search) const MIN_DEFER_DEPTH: Depth = DEPTH_TO_NWS + 1;

/// Plies below the root within which nodes claim their children.
const DEFER_WINDOW_PLIES: u32 = 13;

/// Depth at and above which nodes claim their children under any root.
const MAX_DEFER_DEPTH: Depth = 18;

/// Spins of a waiting thread before it starts yielding its time slice.
const WAIT_SPINS: u32 = 64;

const SMALL_ROOT_MAX_EMPTIES: u32 = 21;
const MEDIUM_ROOT_MAX_EMPTIES: u32 = 23;
const MANY_THREADS_MIN: usize = 24;
const MODERATE_THREADS_MIN: usize = 8;

/// Spins once, or yields once `spins` has reached [`WAIT_SPINS`].
///
/// A waiter that only spins keeps its core from the thread it waits for
/// when the pool has more threads than free cores.
#[inline]
fn spin_or_yield(spins: &mut u32) {
    if *spins < WAIT_SPINS {
        std::hint::spin_loop();
        *spins += 1;
    } else {
        std::thread::yield_now();
    }
}

/// Returns the initial depth at and below which nodes go to the null-window solver.
///
/// A null-window subtree is the smallest unit of work the threads share.
/// Under a small root that unit is too coarse for many threads, which then
/// starve, so the boundary moves down. Larger roots start at [`DEPTH_TO_NWS`].
/// The exact search can widen the boundary once it no longer needs ProbCut.
///
/// The thresholds were measured for roots of 20 to 25 empties on up to 32
/// threads.
pub(super) fn leaf_depth(n_empties: u32, n_threads: usize) -> Depth {
    let reduction = match (n_threads, n_empties) {
        (MANY_THREADS_MIN.., ..=SMALL_ROOT_MAX_EMPTIES) => 2,
        (MANY_THREADS_MIN.., ..=MEDIUM_ROOT_MAX_EMPTIES)
        | (MODERATE_THREADS_MIN.., ..=SMALL_ROOT_MAX_EMPTIES) => 1,
        _ => 0,
    };
    DEPTH_TO_NWS - reduction
}

/// Returns the minimum node depth at which children are claimed in the
/// in-flight table.
///
/// A claim writes to memory all threads share. A small tree needs claims
/// down to the leaves to keep threads off each other's children. Under a
/// deep root the claims near the leaves only lower the node rate, so only
/// nodes within [`DEFER_WINDOW_PLIES`] plies of the root or at depth
/// [`MAX_DEFER_DEPTH`] and above claim.
pub(super) fn defer_depth(n_empties: u32, leaf_depth: Depth) -> Depth {
    const _: () = assert!(DEPTH_TO_NWS < MAX_DEFER_DEPTH);
    debug_assert!(leaf_depth <= DEPTH_TO_NWS);
    n_empties
        .saturating_sub(DEFER_WINDOW_PLIES)
        .clamp(leaf_depth + 1, MAX_DEFER_DEPTH)
}

/// What the threads search in one epoch.
#[derive(Clone, Copy)]
struct JobSpec {
    pv_idx: usize,
    moves_mask: Bitboard,
    selectivity: Selectivity,
    alpha: Score,
    beta: Score,
}

/// Result of a helper that completed the root.
struct RootOutcome {
    score: Score,
    winner: Option<RootMove>,
}

/// Root search of the current epoch, guarded by the job mutex.
#[derive(Default)]
enum JobState {
    #[default]
    Idle,
    Running {
        epoch: RootEpoch,
        spec: JobSpec,
    },
    HelperWon(RootOutcome),
}

impl JobState {
    /// Publishes the next epoch for `spec`.
    fn start(&mut self, root_epoch: &RootEpochState, spec: JobSpec) -> RootEpoch {
        debug_assert!(matches!(self, JobState::Idle));
        root_epoch.publish_next(|epoch| {
            *self = JobState::Running { epoch, spec };
        })
    }

    /// Completes `epoch` with a helper's `outcome` and ends it, unless the
    /// epoch has already ended.
    fn complete_from_helper(
        &mut self,
        epoch: RootEpoch,
        outcome: RootOutcome,
        root_epoch: &RootEpochState,
    ) {
        if matches!(*self, JobState::Running { epoch: running, .. } if running == epoch) {
            *self = JobState::HelperWon(outcome);
            root_epoch.finish(epoch);
        }
    }

    /// Ends `epoch` from the main thread and resets to [`JobState::Idle`],
    /// returning the winning helper's outcome if a helper already finished it.
    fn finish_from_main(
        &mut self,
        epoch: RootEpoch,
        root_epoch: &RootEpochState,
    ) -> Option<RootOutcome> {
        match std::mem::take(self) {
            JobState::Running { epoch: running, .. } => {
                debug_assert_eq!(running, epoch);
                root_epoch.finish(running);
                None
            }
            JobState::HelperWon(outcome) => Some(outcome),
            JobState::Idle => None,
        }
    }

    /// Ends any running epoch without a result and resets to [`JobState::Idle`].
    fn finish_running(&mut self, root_epoch: &RootEpochState) {
        if let JobState::Running { epoch, .. } = std::mem::take(self) {
            root_epoch.finish(epoch);
        }
    }
}

enum EpochSearchOutcome {
    Completed(Score),
    Stopped,
}

fn search_root_with_leaf(
    ctx: &mut SearchContext,
    board: &Board,
    alpha: Score,
    beta: Score,
    thread: &mut SearchThread<'_>,
) -> Score {
    // Selective searches still need ProbCut at 13 empties.
    let wide_leaf_depth = if ctx.selectivity == Selectivity::None {
        if ctx.n_empties >= 31 {
            Some(MAX_NWS_EMPTIES)
        } else if ctx.n_empties >= 29 {
            Some(DEPTH_TO_NWS + 2)
        } else if ctx.n_empties >= 25 {
            Some(DEPTH_TO_NWS + 1)
        } else {
            None
        }
    } else {
        None
    };
    let (leaf, defer) = (ctx.abdada.leaf_depth, ctx.abdada.defer_depth);
    if let Some(wl) = wide_leaf_depth {
        ctx.abdada.configure_depths(wl, defer.max(wl + 1));
    }
    let score =
        search::<Root, EndGameStrategy>(ctx, board, ctx.n_empties, alpha, beta, thread, false);
    if wide_leaf_depth.is_some() {
        ctx.abdada.configure_depths(leaf, defer);
    }
    score
}

/// Searches the root bound to `epoch` and reports whether the search ran to
/// completion.
fn search_root_in_epoch(
    ctx: &mut SearchContext,
    board: &Board,
    alpha: Score,
    beta: Score,
    epoch: RootEpoch,
    thread: &mut SearchThread<'_>,
) -> EpochSearchOutcome {
    ctx.abdada.reset_for_epoch(ctx.n_nodes);
    let _guard = thread.as_thread().bind_root_epoch(epoch);
    let score = search_root_with_leaf(ctx, board, alpha, beta, thread);
    if thread.should_stop() {
        EpochSearchOutcome::Stopped
    } else {
        EpochSearchOutcome::Completed(score)
    }
}

/// Counts a helper as busy with an epoch until dropped.
struct ActiveHelperGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveHelperGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// State the main thread and the helpers share for one endgame solve.
struct SharedState {
    board: Board,
    tt: Arc<TranspositionTable>,
    eval: Arc<Eval>,
    job: Mutex<JobState>,
    finished: AtomicBool,
    leaf_depth: Depth,
    defer_depth: Depth,
    active_helpers: AtomicUsize,
    results: Mutex<SearchCounters>,
}

impl SharedState {
    fn finish(&self, root_epoch: &RootEpochState) {
        self.finished.store(true, Ordering::Release);
        self.job.lock().unwrap().finish_running(root_epoch);
    }

    fn wait_for_next_epoch(
        &self,
        thread: &Thread,
        last_epoch: Option<RootEpoch>,
    ) -> Option<RootEpoch> {
        let root_epoch = thread.root_epoch();
        let mut spins = 0u32;
        loop {
            if thread.is_search_aborted() || self.finished.load(Ordering::Acquire) {
                return None;
            }
            if let Some(epoch) = root_epoch.poll_active(last_epoch) {
                return Some(epoch);
            }
            spin_or_yield(&mut spins);
        }
    }

    fn try_join_epoch(&self, epoch: RootEpoch) -> Option<(JobSpec, ActiveHelperGuard<'_>)> {
        let job = self.job.lock().unwrap();
        match *job {
            JobState::Running {
                epoch: running,
                spec,
            } if running == epoch => {
                self.active_helpers.fetch_add(1, Ordering::Relaxed);
                Some((spec, ActiveHelperGuard(&self.active_helpers)))
            }
            _ => None,
        }
    }

    fn run_helper(&self, thread: &mut SearchThread<'_>) {
        let root_moves = RootMoves::new(&self.board);
        let mut ctx = SearchContext::new(
            &self.board,
            Selectivity::None,
            root_moves,
            &self.tt,
            &self.eval,
        );
        ctx.eval_mode = EvalMode::Small;
        ctx.abdada
            .configure_depths(self.leaf_depth, self.defer_depth);

        let root_epoch = thread.as_thread().root_epoch();
        let mut last_epoch = None;

        while let Some(epoch) = self.wait_for_next_epoch(thread, last_epoch) {
            last_epoch = Some(epoch);

            let Some((spec, active)) = self.try_join_epoch(epoch) else {
                continue;
            };

            ctx.selectivity = spec.selectivity;
            ctx.root_moves
                .prepare_for_mask(spec.pv_idx, spec.moves_mask);

            let result =
                search_root_in_epoch(&mut ctx, &self.board, spec.alpha, spec.beta, epoch, thread);

            let delta = ctx.take_counters();
            self.results.lock().unwrap().merge(&delta);

            if let EpochSearchOutcome::Completed(score) = result {
                ctx.root_moves.sort_from_pv_idx();
                let outcome = RootOutcome {
                    score,
                    winner: ctx.root_moves.current_pv().cloned(),
                };
                self.job
                    .lock()
                    .unwrap()
                    .complete_from_helper(epoch, outcome, root_epoch);
            }
            drop(active);
        }
    }
}

struct ActiveWorkers<'a> {
    pool: &'a ThreadPool,
    shared: Arc<SharedState>,
}

/// Helper threads of one endgame solve; holds nothing when the main thread
/// searches alone.
pub(super) struct Workers<'a>(Option<ActiveWorkers<'a>>);

impl<'a> Workers<'a> {
    #[cfg(test)]
    pub(super) fn single_threaded() -> Self {
        Self(None)
    }

    /// Starts the helpers (unless the pool has one thread or the root is too
    /// shallow to share) and configures `ctx` with the matching leaf and claim
    /// depths.
    pub(super) fn start(task: &'a SearchTask, ctx: &mut SearchContext) -> Self {
        let n_empties = ctx.n_empties;
        if task.pool.size() <= 1 || n_empties < MIN_DEFER_DEPTH {
            ctx.abdada
                .configure_depths(DEPTH_TO_NWS, defer_depth(n_empties, DEPTH_TO_NWS));
            return Self(None);
        }

        let leaf_depth = leaf_depth(n_empties, task.pool.size());
        let defer_depth = defer_depth(n_empties, leaf_depth);
        ctx.abdada.configure_depths(leaf_depth, defer_depth);
        let shared = Arc::new(SharedState {
            board: task.board,
            tt: task.tt.clone(),
            eval: task.eval.clone(),
            job: Mutex::new(JobState::default()),
            finished: AtomicBool::new(false),
            leaf_depth,
            defer_depth,
            active_helpers: AtomicUsize::new(0),
            results: Mutex::new(SearchCounters::default()),
        });
        let worker_shared = shared.clone();
        let job: HelperJob =
            Arc::new(move |thread: &mut SearchThread<'_>| worker_shared.run_helper(thread));
        task.pool.start_helpers(&job);
        Self(Some(ActiveWorkers {
            pool: &task.pool,
            shared,
        }))
    }

    /// Returns the counters the helpers have accumulated, after the helpers
    /// of the last epoch have merged theirs.
    ///
    /// No epoch may be running.
    pub(super) fn snapshot_counters(&self) -> SearchCounters {
        let Some(active) = &self.0 else {
            return SearchCounters::default();
        };
        debug_assert!(!matches!(
            *active.shared.job.lock().unwrap(),
            JobState::Running { .. }
        ));
        let mut spins = 0u32;
        while active.shared.active_helpers.load(Ordering::Acquire) != 0 {
            spin_or_yield(&mut spins);
        }
        active.shared.results.lock().unwrap().clone()
    }

    /// Searches the root together with the helpers and returns the score of
    /// the first thread to complete it.
    ///
    /// When a helper wins, its best root move replaces the root-move results
    /// of `ctx`. The score is meaningless when the search was aborted.
    pub(super) fn search_root(
        &self,
        ctx: &mut SearchContext,
        board: &Board,
        alpha: Score,
        beta: Score,
        thread: &mut SearchThread<'_>,
    ) -> Score {
        let Some(active) = &self.0 else {
            return search_root_with_leaf(ctx, board, alpha, beta, thread);
        };
        let shared = &active.shared;
        let root_epoch = thread.as_thread().root_epoch();

        let epoch = shared.job.lock().unwrap().start(
            root_epoch,
            JobSpec {
                pv_idx: ctx.root_moves.pv_idx(),
                moves_mask: ctx.root_moves.moves_bb_from_pv_idx(),
                selectivity: ctx.selectivity,
                alpha,
                beta,
            },
        );

        let result = search_root_in_epoch(ctx, board, alpha, beta, epoch, thread);

        let helper_outcome = shared
            .job
            .lock()
            .unwrap()
            .finish_from_main(epoch, root_epoch);
        match result {
            EpochSearchOutcome::Completed(score) => match helper_outcome {
                Some(outcome) => apply_outcome(ctx, outcome),
                None => score,
            },
            EpochSearchOutcome::Stopped if thread.is_search_aborted() => Score::ZERO,
            EpochSearchOutcome::Stopped => match helper_outcome {
                Some(outcome) => apply_outcome(ctx, outcome),
                None => {
                    debug_assert!(false, "an epoch ended without an abort has an outcome");
                    Score::ZERO
                }
            },
        }
    }

    fn shutdown(&mut self) -> Option<Arc<SharedState>> {
        let active = self.0.take()?;
        active.shared.finish(active.pool.root_epoch());
        active.pool.stop_helpers();
        Some(active.shared)
    }

    /// Stops the helpers and returns their counters.
    pub(super) fn stop(mut self) -> SearchCounters {
        self.shutdown()
            .map(|shared| std::mem::take(&mut *shared.results.lock().unwrap()))
            .unwrap_or_default()
    }
}

impl Drop for Workers<'_> {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

/// Replaces the root-move results of `ctx` from the current PV index on with
/// the best root move of the helper that completed the root, and returns the
/// helper's score.
fn apply_outcome(ctx: &mut SearchContext, outcome: RootOutcome) -> Score {
    if let Some(rm) = &outcome.winner {
        ctx.root_moves.replace_from_pv_idx(rm);
    }
    outcome.score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::constants::MAX_PLY;
    use crate::engine::Engine;
    use crate::eval::Eval;
    use crate::level::Level;
    use crate::player_color::PlayerColor;
    use crate::score::DiscScore;
    use crate::search::SearchRunOptions;

    #[test]
    fn leaf_depth_is_reduced_only_for_small_roots_on_many_threads() {
        assert_eq!(leaf_depth(21, 32), 10);
        assert_eq!(leaf_depth(21, 24), 10);
        assert_eq!(leaf_depth(22, 32), 11);
        assert_eq!(leaf_depth(23, 32), 11);
        assert_eq!(leaf_depth(24, 32), 12);
        assert_eq!(leaf_depth(21, 23), 11);
        assert_eq!(leaf_depth(21, 8), 11);
        assert_eq!(leaf_depth(22, 8), 12);
        assert_eq!(leaf_depth(13, 7), 12);
        assert_eq!(leaf_depth(60, 64), 12);
    }

    #[test]
    fn defer_depth_rises_with_the_root_but_stays_above_the_leaves() {
        assert_eq!(defer_depth(25, 12), 13);
        assert_eq!(defer_depth(26, 12), 13);
        assert_eq!(defer_depth(28, 12), 15);
        assert_eq!(defer_depth(31, 12), 18);
        assert_eq!(defer_depth(60, 12), 18);
        assert_eq!(defer_depth(20, 10), 11);
        assert_eq!(defer_depth(13, 12), 13);
    }

    #[test]
    fn job_state_lifecycle_resolves_races_and_shutdown() {
        let root_epoch = RootEpochState::new();
        let mut job = JobState::default();

        let spec = JobSpec {
            pv_idx: 0,
            moves_mask: Bitboard::new(0),
            selectivity: Selectivity::None,
            alpha: -Score::INF,
            beta: Score::INF,
        };
        let disc = |d| Score::from_disc_diff(DiscScore::new(d));

        let e1 = job.start(&root_epoch, spec);
        job.complete_from_helper(
            e1,
            RootOutcome {
                score: disc(4),
                winner: None,
            },
            &root_epoch,
        );
        assert!(!root_epoch.is_active(e1));
        // A second helper completing the same epoch must not overwrite the first.
        job.complete_from_helper(
            e1,
            RootOutcome {
                score: disc(-2),
                winner: None,
            },
            &root_epoch,
        );
        assert_eq!(
            job.finish_from_main(e1, &root_epoch).map(|o| o.score),
            Some(disc(4))
        );
        assert!(matches!(job, JobState::Idle));

        let e2 = job.start(&root_epoch, spec);
        assert!(job.finish_from_main(e2, &root_epoch).is_none());
        assert!(!root_epoch.is_active(e2));
        assert!(matches!(job, JobState::Idle));

        let e3 = job.start(&root_epoch, spec);
        job.finish_running(&root_epoch);
        assert!(!root_epoch.is_active(e3));
        assert!(matches!(job, JobState::Idle));
        job.complete_from_helper(
            e3,
            RootOutcome {
                score: disc(2),
                winner: None,
            },
            &root_epoch,
        );
        assert!(matches!(job, JobState::Idle));
    }

    #[test]
    fn wide_leaf_depths_are_restored_after_stale_and_completed_epochs() {
        let board = Board::from_bitboards((1_u64 << 37) - 1, 1_u64 << 37);
        assert_eq!(board.empty_count(), 26);
        let pool = ThreadPool::new(8);
        let thread = pool.main();
        let epochs = thread.root_epoch();
        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(
            &board,
            Selectivity::None,
            RootMoves::new(&board),
            &tt,
            &eval,
        );
        let leaf = leaf_depth(board.empty_count(), pool.size());
        let defer = defer_depth(board.empty_count(), leaf);
        ctx.abdada.configure_depths(leaf, defer);

        let stale = epochs.publish_next(|_| {});
        epochs.finish(stale);
        let active = epochs.publish_next(|_| {});
        for (epoch, completed) in [(stale, false), (active, true)] {
            let result = thread.with_caches(|search_thread| {
                search_root_in_epoch(
                    &mut ctx,
                    &board,
                    -Score::INF,
                    Score::INF,
                    epoch,
                    search_thread,
                )
            });
            match result {
                EpochSearchOutcome::Stopped => assert!(!completed),
                EpochSearchOutcome::Completed(score) => {
                    assert!(completed);
                    assert_eq!(score, Score::MAX);
                }
            }
            assert_eq!(
                (ctx.abdada.leaf_depth, ctx.abdada.defer_depth),
                (leaf, defer)
            );
            assert!(thread.bound_root_epoch().is_none());
        }
        epochs.finish(active);
    }

    #[test]
    fn helper_outcome_replaces_root_move_results_from_the_pv_index() {
        use crate::square::Square;

        let board = Board::new();
        let tt = TranspositionTable::new(1);
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let moves = ctx.root_moves.snapshot();
        let (earlier_pv, loser, winner) = (moves[0].sq, moves[1].sq, moves[2].sq);
        let disc = |d| Score::from_disc_diff(DiscScore::new(d));

        let no_pv = [None; MAX_PLY];
        ctx.root_moves.update(earlier_pv, disc(6), true, &no_pv);
        ctx.root_moves.update(loser, disc(2), true, &no_pv);
        ctx.root_moves.set_pv_idx(1);

        let line = vec![winner, Square::A1, Square::H8];
        let mut best = RootMove::new(winner);
        best.score = disc(4);
        best.pv = line.clone();
        apply_outcome(
            &mut ctx,
            RootOutcome {
                score: disc(4),
                winner: Some(best),
            },
        );

        let after = ctx.root_moves.snapshot();
        let of = |sq| after.iter().find(|rm| rm.sq == sq).unwrap();
        assert_eq!(of(earlier_pv).score, disc(6));
        assert_eq!(of(loser).score, -Score::INF);
        assert_eq!(of(winner).score, disc(4));
        assert_eq!(of(winner).pv, line);
    }

    #[test]
    fn parallel_multi_pv_exact_solve_matches_single_threaded() {
        let board = Board::from_string(
            "-OOO------OOOO--XXXOOXXX-XOOOXX-XXXXOOOOOXXOOOO---OXOO---OOOO---",
            PlayerColor::Black,
        )
        .unwrap();
        let eval = Eval::shared_for_tests();
        let options = SearchRunOptions::with_level(Level::perfect()).multi_pv(true);

        let st_engine = Engine::from_eval(eval.clone(), 4, Some(1));
        let st_game = st_engine.open();
        let st_result = st_engine.search(st_game, &board, &options);

        let mt_engine = Engine::from_eval(eval, 4, Some(4));
        let mt_game = mt_engine.open();
        let mt_result = mt_engine.search(mt_game, &board, &options);

        assert!(mt_result.is_endgame());
        assert_eq!(mt_result.score(), st_result.score());
        let mut st_scores: Vec<_> = st_result
            .pv_moves()
            .iter()
            .map(|m| (m.sq, m.score))
            .collect();
        let mut mt_scores: Vec<_> = mt_result
            .pv_moves()
            .iter()
            .map(|m| (m.sq, m.score))
            .collect();
        st_scores.sort_by_key(|&(sq, _)| sq.index());
        mt_scores.sort_by_key(|&(sq, _)| sq.index());
        assert_eq!(mt_scores, st_scores);
    }
}
