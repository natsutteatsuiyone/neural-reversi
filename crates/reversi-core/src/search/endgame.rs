//! Endgame search and solving algorithms.
//!
//! Reference: <https://github.com/abulmo/edax-reversi/blob/14f048c05ddfa385b6bf954a9c2905bbe677e9d3/src/endgame.c>

mod cache;
mod empties;
pub(in crate::search) mod nws;
pub(in crate::search) mod probcut;
pub(in crate::search) mod pvs;
mod small_move_list;
mod solve;
mod workers;

use crate::board::Board;
use crate::eval::EvalMode;
use crate::probcut::Selectivity;
use crate::score::{DiscScore, Score};
use crate::search::Depth;
use crate::search::aspiration::widen_aspiration_window;
use crate::search::context::SearchContext;
use crate::search::midgame::shallow;
use crate::search::result::{CompletedState, SearchResult};
use crate::search::root_move::RootMoves;
use crate::search::threading::SearchThread;
use crate::search::time_control::{TimeManager, record_abort};
use crate::search::{SearchProgress, SearchTask};
use crate::transposition_table::Bound;

use self::cache::{CacheSlot, Deep, EndGameCache, Shallow};
#[cfg(test)]
pub(in crate::search) use self::workers::MIN_DEFER_DEPTH;
use self::workers::Workers;

/// Depth threshold for switching to null window search in endgame.
pub const DEPTH_TO_NWS: Depth = 12;

/// Deepest leaf searched by the dedicated exact solver.
const MAX_NWS_EMPTIES: Depth = DEPTH_TO_NWS + 3;

const EC_SHARED_PARTITION_MAX_EMPTIES: u32 = 11;

/// Total EC cache budget distributed across endgame search threads, in bytes.
const TOTAL_EC_CACHE_BYTES: usize = 2 * 1024 * 1024;

/// Total shallow cache budget distributed across endgame search threads, in bytes.
const TOTAL_SHALLOW_CACHE_BYTES: usize = 256 * 1024;

/// Minimum per-thread EC cache budget, in bytes.
const MIN_EC_CACHE_BYTES: usize = 512 * 1024;

/// Minimum per-thread shallow cache budget, in bytes.
const MIN_SHALLOW_CACHE_BYTES: usize = 32 * 1024;

/// Maximum per-thread shallow cache budget, in bytes.
const MAX_SHALLOW_CACHE_BYTES: usize = 128 * 1024;

/// Initial aspiration window half-width.
const INITIAL_ASPIRATION_WINDOW: Score = Score::from_disc_diff(DiscScore::new(1));

/// Inter-selectivity window narrowing delta.
const INTER_SELECTIVITY_DELTA: Score = Score::from_disc_diff(DiscScore::new(1));

/// Initial aspiration window widening delta.
const ASPIRATION_DELTA: Score = Score::from_disc_diff(DiscScore::new(1));

pub(in crate::search) struct EndGameCaches {
    ec: EndGameCache<Deep>,
    shallow: EndGameCache<Shallow>,
}

impl EndGameCaches {
    pub(super) const SELECTIVITY: Selectivity = Selectivity::None;

    pub(in crate::search) fn for_thread_count(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        Self {
            ec: EndGameCache::new((TOTAL_EC_CACHE_BYTES / n_threads).max(MIN_EC_CACHE_BYTES)),
            shallow: EndGameCache::new(
                (TOTAL_SHALLOW_CACHE_BYTES / n_threads)
                    .clamp(MIN_SHALLOW_CACHE_BYTES, MAX_SHALLOW_CACHE_BYTES),
            ),
        }
    }

    #[inline(always)]
    fn ec_slot(&self, hash: u64, n_empties: u32) -> CacheSlot<Deep> {
        self.ec
            .slot_for_empties(hash, n_empties, EC_SHARED_PARTITION_MAX_EMPTIES)
    }

    #[inline(always)]
    pub(super) fn fail_low_score_with_hash(
        &self,
        board: &Board,
        hash: u64,
        alpha: DiscScore,
    ) -> Option<DiscScore> {
        self.probe_ec_with_hash(board, hash, alpha)
            .filter(|&score| score <= alpha)
    }

    #[inline(always)]
    fn probe_ec_with_hash(&self, board: &Board, hash: u64, alpha: DiscScore) -> Option<DiscScore> {
        self.ec
            .probe(self.ec_slot(hash, board.empty_count()), board, alpha)
    }
}

/// Performs root search for endgame positions using iterative selectivity.
pub fn search_root(
    task: SearchTask,
    last: Selectivity,
    thread: &mut SearchThread<'_>,
) -> SearchResult {
    let board = task.board;
    let root_moves = RootMoves::new(&board);

    let mut ctx = SearchContext::new(
        &board,
        task.mid_selectivity,
        root_moves,
        &task.tt,
        &task.eval,
    );
    if ctx.root_moves.count() == 0 {
        return SearchResult::NoLegalMove;
    }

    let base_score = estimate_aspiration_base_score(&mut ctx, &board);

    let completed = CompletedState::new(task.pv_count(ctx.root_moves.count()));
    solve_root(
        &mut ctx,
        &task,
        thread,
        base_score,
        completed,
        Selectivity::Level1,
        last,
    )
}

#[cfg(feature = "search-stats")]
type EndgameStart = Option<(std::time::Instant, crate::search::counters::SearchCounters)>;

fn notify_endgame_progress(
    ctx: &SearchContext,
    task: &SearchTask,
    workers: &Workers<'_>,
    score: Score,
    #[cfg(feature = "search-stats")] endgame_start: &mut EndgameStart,
) {
    let Some(ref callback) = task.callback else {
        return;
    };
    let Some(rm) = ctx.root_moves.current_pv() else {
        return;
    };
    let n_empties = ctx.n_empties;
    let mut counters = ctx.counters();
    counters.merge(&workers.snapshot_counters());
    let progress =
        SearchProgress::from_iteration(ctx, rm, n_empties, n_empties, score, counters, true);
    #[cfg(feature = "search-stats")]
    let progress = SearchProgress {
        endgame_start: endgame_start.take(),
        ..progress
    };
    callback(progress);
}

/// Runs the multi-PV, iterative-selectivity solve loop on an existing context.
pub(super) fn solve_root(
    ctx: &mut SearchContext,
    task: &SearchTask,
    thread: &mut SearchThread<'_>,
    base_score: Score,
    mut completed: CompletedState,
    min_reported: Selectivity,
    last: Selectivity,
) -> SearchResult {
    let board = &task.board;
    let time_manager = task.time_manager.as_deref();
    #[cfg(feature = "search-stats")]
    let mut endgame_start = (completed.last.is_some() && task.callback.is_some())
        .then(|| (std::time::Instant::now(), ctx.counters()));

    if let Some(tm) = time_manager {
        // Enable endgame time management; the midgame handoff arrives with
        // the midgame allocation still active.
        tm.enter_endgame_mode();
    }
    let endgame_clock = time_manager.map(TimeManager::endgame_clock);

    let n_empties = ctx.n_empties;
    completed.begin_phase();

    ctx.selectivity = Selectivity::None;
    ctx.eval_mode = EvalMode::Small;

    let pv_count = task.pv_count(ctx.root_moves.count());
    let workers = Workers::start(task, ctx);
    let mut interrupted = false;
    let mut lowest_completed: Option<Selectivity> = None;

    for pv_idx in 0..pv_count {
        ctx.root_moves.set_pv_idx(pv_idx);

        let previous_pv_score = pv_idx
            .checked_sub(1)
            .and_then(|idx| ctx.root_moves.get(idx))
            .map(|rm| rm.score);
        let (mut alpha, mut beta) =
            initial_aspiration_window(pv_idx, base_score, previous_pv_score);
        let mut line_completed: Option<Selectivity> = None;

        for (step, selectivity) in Selectivity::ENDGAME_LADDER.into_iter().enumerate() {
            if selectivity > last {
                break;
            }

            ctx.selectivity = selectivity;
            let score = aspiration_search(ctx, board, &mut alpha, &mut beta, &workers, thread);

            let delta = INTER_SELECTIVITY_DELTA;
            alpha = (score - delta).max(-Score::INF);
            beta = (score + delta).min(Score::INF);

            if thread.is_search_aborted() {
                record_abort(time_manager);
                break;
            }

            line_completed = Some(selectivity);
            ctx.root_moves.sort_from_pv_idx();

            if selectivity >= min_reported {
                completed.line_completed(ctx, n_empties, true);
            }

            notify_endgame_progress(
                ctx,
                task,
                &workers,
                score,
                #[cfg(feature = "search-stats")]
                &mut endgame_start,
            );

            if thread.is_search_aborted()
                || endgame_clock
                    .as_ref()
                    .is_some_and(|clock| clock.should_stop(step))
            {
                break;
            }
        }

        if thread.is_search_aborted() || time_manager.is_some_and(|tm| tm.check_time()) {
            interrupted = true;
            break;
        }

        lowest_completed = match (lowest_completed, line_completed) {
            (Some(prev), Some(level)) => Some(prev.min(level)),
            (None, Some(level)) => Some(level),
            _ => None,
        };
    }

    let worker_counters = workers.stop();
    ctx.merge_counters(&worker_counters);

    if !interrupted
        && let Some(level) = lowest_completed
        && level >= min_reported
    {
        ctx.selectivity = level;
        completed.iteration_completed(ctx, n_empties, true);
    }
    completed.into_result(ctx, board)
}

/// Estimates a base score to center the aspiration window for endgame search.
fn estimate_aspiration_base_score(ctx: &mut SearchContext, board: &Board) -> Score {
    if let Some(tt_data) = ctx.tt.probe(board, board.hash()).data()
        && tt_data.bound() == Bound::Exact
    {
        return tt_data.score();
    }

    ctx.eval_mode = EvalMode::Main;
    if ctx.n_empties >= 20 {
        return shallow::evaluate_depth2(ctx, board, -Score::INF, Score::INF);
    }

    shallow::evaluate(ctx, board)
}

fn initial_aspiration_window(
    pv_idx: usize,
    base_score: Score,
    previous_pv_score: Option<Score>,
) -> (Score, Score) {
    if pv_idx == 0 {
        return (
            (base_score - INITIAL_ASPIRATION_WINDOW).max(-Score::INF),
            (base_score + INITIAL_ASPIRATION_WINDOW).min(Score::INF),
        );
    }

    (
        -Score::INF,
        previous_pv_score
            .map(|score| Score::from_raw((score.value() + 1).min(Score::INF.value())))
            .unwrap_or(Score::INF),
    )
}

/// Performs aspiration window search for endgame at the current selectivity level.
fn aspiration_search(
    ctx: &mut SearchContext,
    board: &Board,
    alpha: &mut Score,
    beta: &mut Score,
    workers: &Workers<'_>,
    thread: &mut SearchThread<'_>,
) -> Score {
    let mut delta = ASPIRATION_DELTA;

    loop {
        let score = workers.search_root(ctx, board, *alpha, *beta, thread);

        if thread.is_search_aborted() {
            return score;
        }

        if !widen_aspiration_window(score, alpha, beta, delta) {
            return score;
        }

        delta += delta;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Eval;
    use crate::player_color::PlayerColor;
    use crate::search::RootPhase;
    use crate::search::result::Iteration;
    use crate::search::threading::ThreadPool;
    use crate::search::time_control::TimeControlMode;
    use crate::square::Square;
    use crate::transposition_table::TranspositionTable;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn aspiration_retries_both_window_boundaries_and_keeps_the_selected_root_moves() {
        let board = Board::from_bitboards(0xde52_7100_7814_a8a2_u64, 0x21ad_0eff_87eb_175d_u64);
        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let pool = ThreadPool::new(1);
        let workers = Workers::single_threaded();
        let score_of = |discs| Score::from_disc_diff(DiscScore::new(discs));

        let windows = [(0, 1, Square::H6, -4), (-30, -29, Square::G2, -16)];
        for (idx, (low, high, square, exact)) in windows.into_iter().enumerate() {
            ctx.root_moves.set_pv_idx(idx);
            let original = (score_of(low), score_of(high));
            let (mut alpha, mut beta) = original;
            let score = pool.main().with_caches(|t| {
                aspiration_search(&mut ctx, &board, &mut alpha, &mut beta, &workers, t)
            });
            assert_ne!((alpha, beta), original);
            assert!(alpha < score && score < beta);
            assert_eq!(score, score_of(exact));
            ctx.root_moves.sort_from_pv_idx();
            let chosen = ctx
                .root_moves
                .current_pv()
                .expect("expected a selected root move");
            assert_eq!((chosen.sq, chosen.score), (square, score));
        }

        let first = ctx.root_moves.get(0).expect("expected the first PV line");
        assert_eq!((first.sq, first.score), (Square::H6, score_of(-4)));
    }

    #[test]
    fn fail_low_score_reports_only_an_upper_bound_at_or_below_alpha() {
        let board = Board::from_string(
            "XXXXXXXXXXXXXXXXOOOXXXOXXOXXXXOX-OOXXOOX--OOOXXX--OOXXXX----XXXX",
            PlayerColor::Black,
        )
        .unwrap();
        let mut caches = EndGameCaches::for_thread_count(1);
        let hash = board.hash();
        let slot = caches.ec_slot(hash, board.empty_count());
        let disc = DiscScore::new;
        assert_eq!(
            caches.fail_low_score_with_hash(&board, hash, disc(64)),
            None
        );

        caches.ec.store(slot, &board, disc(2), disc(3));
        for alpha in [2, 3, 64] {
            assert_eq!(
                caches.fail_low_score_with_hash(&board, hash, disc(alpha)),
                None
            );
        }

        caches.ec.store(slot, &board, disc(7), disc(6));
        for (alpha, expected) in [(2, None), (5, None), (6, Some(6)), (64, Some(6))] {
            assert_eq!(
                caches.fail_low_score_with_hash(&board, hash, disc(alpha)),
                expected.map(disc)
            );
        }
    }

    /// Builds a 9-empty solve task whose `CompletedState` fallback carries a
    /// recognizable midgame result (depth 7, Level2, first move +4).
    fn solve_fallback_fixture(
        pool: &Arc<ThreadPool>,
        multi_pv: bool,
        callback: Option<Arc<crate::search::SearchProgressCallback>>,
    ) -> (RootMoves, SearchTask, CompletedState) {
        let board = Board::from_string(
            "XXXXXXXXXXXXXXXXOOOXXXOXXOXXXXOX-OOXXOOX--OOOXXX--OOXXXX----XXXX",
            PlayerColor::Black,
        )
        .unwrap();
        let tt = Arc::new(TranspositionTable::new(0));
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let mut fallback_moves = root_moves.snapshot();
        fallback_moves[0].score = Score::from_disc_diff(DiscScore::new(4));
        let task = SearchTask {
            board,
            mid_selectivity: Selectivity::None,
            tt,
            pool: pool.clone(),
            eval,
            phase: RootPhase::Endgame {
                last: Selectivity::None,
            },
            multi_pv,
            callback,
            time_manager: None,
            eval_mode: None,
            corrections: Default::default(),
        };
        let mut completed = CompletedState::new(task.pv_count(root_moves.count()));
        completed.last = Some(Iteration {
            root_moves: fallback_moves,
            depth: 7,
            selectivity: Selectivity::Level2,
            is_endgame: false,
        });
        (root_moves, task, completed)
    }

    fn fallback_context<'a>(task: &'a SearchTask, root_moves: RootMoves) -> SearchContext<'a> {
        SearchContext::new(
            &task.board,
            Selectivity::None,
            root_moves,
            &task.tt,
            &task.eval,
        )
    }

    fn assert_is_fallback_result(result: &SearchResult) {
        assert!(!result.is_endgame());
        assert_eq!(result.depth(), 7);
        assert_eq!(result.selectivity(), Selectivity::Level2);
        assert_eq!(
            result.score(),
            Some(Score::from_disc_diff(DiscScore::new(4)))
        );
    }

    #[test]
    fn solve_root_returns_fallback_when_aborted_before_completing_a_level() {
        let pool = ThreadPool::new(1);
        pool.abort_search();
        let (root_moves, task, completed) = solve_fallback_fixture(&pool, false, None);
        let mut ctx = fallback_context(&task, root_moves);

        let result = pool.main().with_caches(|t| {
            solve_root(
                &mut ctx,
                &task,
                t,
                Score::ZERO,
                completed,
                Selectivity::Level2,
                Selectivity::None,
            )
        });

        assert_is_fallback_result(&result);
    }

    #[test]
    fn solve_root_keeps_fallback_when_last_selectivity_is_below_ladder() {
        let pool = ThreadPool::new(1);
        let (root_moves, task, completed) = solve_fallback_fixture(&pool, false, None);
        let mut ctx = fallback_context(&task, root_moves);

        let result = pool.main().with_caches(|t| {
            solve_root(
                &mut ctx,
                &task,
                t,
                Score::ZERO,
                completed,
                Selectivity::Level1,
                Selectivity::Mid,
            )
        });

        assert_is_fallback_result(&result);
    }

    #[test]
    fn solve_root_records_timeout_only_when_discarding_a_level() {
        for expire_before_level in [false, true] {
            let pool = ThreadPool::new(1);
            let abort_state = pool.abort_state();
            let generation = abort_state.begin_search();
            let (root_moves, mut task, completed) = solve_fallback_fixture(&pool, false, None);
            let timer = Arc::new(TimeManager::new(
                TimeControlMode::Fixed {
                    time_per_move_ms: 0,
                },
                abort_state,
                task.board.empty_count(),
                true,
            ));
            task.time_manager = Some(timer.clone());
            if expire_before_level {
                assert!(timer.check_time_for(generation));
            }
            let mut ctx = fallback_context(&task, root_moves);

            let result = pool.main().with_caches(|t| {
                solve_root(
                    &mut ctx,
                    &task,
                    t,
                    Score::ZERO,
                    completed,
                    Selectivity::Level2,
                    Selectivity::None,
                )
            });

            assert_is_fallback_result(&result);
            assert!(pool.main().is_search_aborted());
            assert_eq!(timer.timed_out(), expire_before_level);
        }
    }

    #[test]
    fn multi_pv_solve_keeps_entry_fallback_until_all_pv_lines_complete() {
        let pool = ThreadPool::new(1);
        let abort_at = Arc::new(AtomicUsize::new(2));
        let (root_moves, task, completed) =
            solve_fallback_fixture(&pool, true, abort_on_report(&pool, &abort_at));
        let mut ctx = fallback_context(&task, root_moves);

        let result = pool.main().with_caches(|t| {
            solve_root(
                &mut ctx,
                &task,
                t,
                Score::ZERO,
                completed,
                Selectivity::Level2,
                Selectivity::None,
            )
        });

        assert!(pool.main().is_search_aborted());
        assert_is_fallback_result(&result);
    }

    /// Returns a callback that aborts `pool` on the progress report numbered
    /// by `abort_at` (1-based), which the test may set after building the task.
    fn abort_on_report(
        pool: &Arc<ThreadPool>,
        abort_at: &Arc<AtomicUsize>,
    ) -> Option<Arc<crate::search::SearchProgressCallback>> {
        let (pool, abort_at, reports) = (pool.clone(), abort_at.clone(), AtomicUsize::new(0));
        Some(Arc::new(move |_progress: SearchProgress| {
            if reports.fetch_add(1, Ordering::Relaxed) + 1 == abort_at.load(Ordering::Relaxed) {
                pool.abort_search();
            }
        }))
    }

    #[test]
    fn single_pv_solve_keeps_fallback_when_aborted_below_level2() {
        let pool = ThreadPool::new(1);
        let abort_at = Arc::new(AtomicUsize::new(1));
        let (root_moves, task, completed) =
            solve_fallback_fixture(&pool, false, abort_on_report(&pool, &abort_at));
        let mut ctx = fallback_context(&task, root_moves);

        let result = pool.main().with_caches(|t| {
            solve_root(
                &mut ctx,
                &task,
                t,
                Score::ZERO,
                completed,
                Selectivity::Level2,
                Selectivity::None,
            )
        });

        assert_is_fallback_result(&result);
    }

    #[test]
    fn single_pv_solve_reports_the_last_completed_level_on_abort() {
        let pool = ThreadPool::new(1);
        let abort_at = Arc::new(AtomicUsize::new(2));
        let (root_moves, task, completed) =
            solve_fallback_fixture(&pool, false, abort_on_report(&pool, &abort_at));
        let mut ctx = fallback_context(&task, root_moves);

        let result = pool.main().with_caches(|t| {
            solve_root(
                &mut ctx,
                &task,
                t,
                Score::ZERO,
                completed,
                Selectivity::Level2,
                Selectivity::None,
            )
        });

        assert!(result.is_endgame());
        assert_eq!(result.depth(), 9);
        assert_eq!(result.selectivity(), Selectivity::ENDGAME_LADDER[1]);
    }

    #[test]
    fn multi_pv_solve_keeps_fallback_while_pv_lines_differ_in_selectivity() {
        let pool = ThreadPool::new(1);
        let abort_at = Arc::new(AtomicUsize::new(0));
        let (root_moves, task, completed) =
            solve_fallback_fixture(&pool, true, abort_on_report(&pool, &abort_at));
        let mut ctx = fallback_context(&task, root_moves);
        // Abort when the last PV line reaches Level2, the first reportable
        // level, while the other lines have finished every level.
        let n_levels = Selectivity::ENDGAME_LADDER.len();
        abort_at.store(
            (ctx.root_moves.count() - 1) * n_levels + 2,
            Ordering::Relaxed,
        );

        let result = pool.main().with_caches(|t| {
            solve_root(
                &mut ctx,
                &task,
                t,
                Score::ZERO,
                completed,
                Selectivity::Level2,
                Selectivity::None,
            )
        });

        assert!(pool.main().is_search_aborted());
        assert_is_fallback_result(&result);
    }

    #[test]
    fn endgame_handoff_does_not_count_midgame_lines_as_completed_endgame_lines() {
        let pool = ThreadPool::new(1);
        let abort_at = Arc::new(AtomicUsize::new(Selectivity::ENDGAME_LADDER.len()));
        let (root_moves, task, mut completed) =
            solve_fallback_fixture(&pool, true, abort_on_report(&pool, &abort_at));
        let mut ctx = fallback_context(&task, root_moves);
        let depth = ctx.n_empties;
        let midgame_score = Score::from_disc_diff(DiscScore::new(4));
        let pv = [None; crate::constants::MAX_PLY];
        assert_eq!(ctx.selectivity, Selectivity::None);
        assert!(ctx.root_moves.count() > 1);
        for (idx, row) in ctx.root_moves.snapshot().iter().enumerate() {
            ctx.root_moves.set_pv_idx(idx);
            ctx.root_moves.update(row.sq, midgame_score, true, &pv);
            completed.line_completed(&ctx, depth, false);
        }

        let result = pool.main().with_caches(|t| {
            solve_root(
                &mut ctx,
                &task,
                t,
                midgame_score,
                completed,
                Selectivity::Level2,
                Selectivity::None,
            )
        });

        assert!(!result.is_endgame());
        assert_eq!(result.depth(), depth);
        assert_eq!(result.selectivity(), Selectivity::None);
        assert_eq!(result.score(), Some(midgame_score));
    }

    #[test]
    fn multi_pv_solve_reports_the_iteration_once_every_pv_line_finished() {
        let pool = ThreadPool::new(1);
        let abort_at = Arc::new(AtomicUsize::new(0));
        let (root_moves, task, completed) =
            solve_fallback_fixture(&pool, true, abort_on_report(&pool, &abort_at));
        let mut ctx = fallback_context(&task, root_moves);
        let n_levels = Selectivity::ENDGAME_LADDER.len();
        abort_at.store(ctx.root_moves.count() * n_levels, Ordering::Relaxed);

        let result = pool.main().with_caches(|t| {
            solve_root(
                &mut ctx,
                &task,
                t,
                Score::ZERO,
                completed,
                Selectivity::Level2,
                Selectivity::None,
            )
        });

        assert!(result.is_endgame());
        assert_eq!(result.pv_moves().len(), ctx.root_moves.count());
    }

    #[test]
    fn initial_aspiration_window_centers_first_pv_on_base_score() {
        let base_score = Score::from_disc_diff(DiscScore::new(10));

        let (alpha, beta) = initial_aspiration_window(0, base_score, None);

        assert_eq!(
            (alpha, beta),
            (
                Score::from_disc_diff(DiscScore::new(9)),
                Score::from_disc_diff(DiscScore::new(11))
            )
        );
        assert_eq!(
            initial_aspiration_window(0, Score::INF, None),
            (Score::INF - INITIAL_ASPIRATION_WINDOW, Score::INF)
        );
        assert_eq!(
            initial_aspiration_window(0, -Score::INF, None),
            (-Score::INF, -Score::INF + INITIAL_ASPIRATION_WINDOW)
        );
    }

    #[test]
    fn initial_aspiration_window_uses_previous_pv_as_later_pv_upper_bound() {
        let previous_score = Score::from_disc_diff(DiscScore::new(6));

        let (alpha, beta) = initial_aspiration_window(2, Score::ZERO, Some(previous_score));

        assert_eq!(alpha, -Score::INF);
        assert_eq!(beta, Score::from_raw(previous_score.value() + 1));
    }

    #[test]
    fn initial_aspiration_window_falls_back_to_unbounded_beta_without_previous_pv() {
        let (_alpha, beta) = initial_aspiration_window(1, Score::ZERO, None);

        assert_eq!(beta, Score::INF);
    }
}
