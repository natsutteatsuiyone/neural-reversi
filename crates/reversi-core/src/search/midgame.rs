//! Midgame search algorithms.
//!
//! Reference: <https://github.com/abulmo/edax-reversi/blob/14f048c05ddfa385b6bf954a9c2905bbe677e9d3/src/midgame.c>

mod lazy_smp;
mod probcut;
mod pvs;
pub(in crate::search) mod shallow;

use std::hash::{BuildHasher, Hasher, RandomState};

use crate::board::Board;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::aspiration::{ASPIRATION_MIN_DEPTH, midgame_window, retry_midgame};
use crate::search::context::SearchContext;
use crate::search::endgame;
use crate::search::node_type::Root;
use crate::search::result::{CompletedState, SearchResult};
use crate::search::root_move::{RootMove, RootMoves};
use crate::search::threading::SearchThread;
use crate::search::time_control::{record_abort, should_stop_iteration};
use crate::search::{SearchProgress, SearchTask};
use crate::square::Square;

use lazy_smp::{Helpers, vote_best};

/// Depth threshold for switching iteration step from +2 to +1.
const DEPTH_STEP_THRESHOLD: Depth = 10;

/// Performs the root search using iterative deepening with aspiration windows.
///
/// The other threads of a parallel pool run Lazy SMP helper searches on the
/// same root until this search returns or hands the root to the endgame
/// solver, which then runs its own helper searches on the same threads.
pub(in crate::search) fn search_root(
    task: SearchTask,
    max_depth: Depth,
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

    if let Some(mode) = task.eval_mode {
        ctx.eval_mode = mode;
    }

    if ctx.root_moves.count() == 0 {
        return SearchResult::NoLegalMove;
    }

    if board == Board::new() && !task.multi_pv {
        return SearchResult::new_random_move(random_move(&board));
    }

    let n_empties = ctx.n_empties;

    let max_depth = max_depth.max(1).min(n_empties);
    let (outcome, helper_results) =
        ctx.with_correction_history(&task.corrections, thread.idx(), |ctx| {
            let helpers = Helpers::start(&task, max_depth);
            let outcome = iterate(ctx, &task, max_depth, &helpers, thread);
            (outcome, helpers.stop())
        });
    ctx.merge_counters(&helper_results.counters);

    match outcome {
        Outcome::Done(mut completed) => {
            // A fixed-level search reports the depth it was asked for and a
            // Multi-PV search every line, so both keep the main thread's
            // iteration; a timed search lets the helpers' iterations vote.
            if !task.multi_pv && task.time_manager.is_some() {
                completed.last = vote_best(completed.last.take(), helper_results.completed);
            }
            completed.into_result(&ctx, &board)
        }
        Outcome::Endgame(completed, base_score) => {
            // A deadline can leave Level1 as the last completed iteration.
            // Infinite searches keep the midgame result until Level2.
            let min_reported = if task
                .time_manager
                .as_ref()
                .is_some_and(|tm| tm.has_deadline())
            {
                Selectivity::Level1
            } else {
                super::ENDGAME_TRACKING_MIN_SELECTIVITY
            };
            endgame::solve_root(
                &mut ctx,
                &task,
                thread,
                base_score,
                completed,
                min_reported,
                Selectivity::None,
            )
        }
    }
}

/// How the main thread's iterative deepening ended.
enum Outcome {
    /// Report the last completed iteration.
    Done(CompletedState),
    /// Hand off to the endgame selectivity ladder, centered on the score.
    Endgame(CompletedState, Score),
}

/// Runs the main thread's iterative deepening up to `max_depth`.
fn iterate(
    ctx: &mut SearchContext,
    task: &SearchTask,
    max_depth: Depth,
    helpers: &Helpers<'_>,
    thread: &mut SearchThread<'_>,
) -> Outcome {
    let board = &task.board;
    let time_manager = task.time_manager.as_deref();
    let n_empties = ctx.n_empties;
    let pv_count = task.pv_count(ctx.root_moves.count());

    let mut depth = compute_start_depth(max_depth);
    let mut completed = CompletedState::new(pv_count);
    while depth <= max_depth {
        let mut iteration_window_clean = false;
        let mut best = None;
        for pv_idx in 0..pv_count {
            ctx.root_moves.set_pv_idx(pv_idx);

            let (mut alpha, mut beta, delta) = aspiration_window(ctx, depth, 0);
            let (score, window_clean) =
                aspiration_search(ctx, board, depth, &mut alpha, &mut beta, delta, thread);

            if thread.is_search_aborted() {
                break;
            }

            ctx.root_moves.sort_from_pv_idx();

            if let Some(ref callback) = task.callback
                && let Some(rm) = ctx.root_moves.current_pv()
            {
                let mut progress = SearchProgress::from_iteration(
                    ctx,
                    rm,
                    depth,
                    max_depth,
                    score,
                    ctx.counters(),
                    false,
                );
                progress.nodes += helpers.nodes();
                callback(progress);
            }

            iteration_window_clean = window_clean;
            best = completed
                .line_completed(ctx, depth, false)
                .map(|rm| (rm.sq, rm.score));
            if thread.is_search_aborted() {
                break;
            }
        }

        let Some((best_sq, best_score)) = best else {
            record_abort(time_manager);
            return Outcome::Done(completed);
        };
        ctx.root_moves.sort_all();

        if let Some(tm) = time_manager {
            let window_clean =
                !task.multi_pv && depth >= ASPIRATION_MIN_DEPTH && iteration_window_clean;
            tm.report_iteration(best_sq, best_score.to_disc_diff_f32(), depth, window_clean);
        }

        // A forced move needs no deep search under a deadline: answer after the
        // first completed iteration and bank the time. Score and PV are already
        // available for reporting.
        if ctx.root_moves.count() == 1 && time_manager.is_some_and(|tm| tm.has_deadline()) {
            return Outcome::Done(completed);
        }

        if thread.is_search_aborted() {
            return Outcome::Done(completed);
        }

        if let Some(tm) = time_manager
            && depth >= max_depth
        {
            debug_assert_eq!(
                max_depth, n_empties,
                "time-controlled midgame searches always target all empties"
            );
            if tm.should_enter_endgame(ctx.n_nodes + helpers.nodes()) {
                return Outcome::Endgame(completed, best_score);
            }
            return Outcome::Done(completed);
        }

        if should_stop_iteration(time_manager) {
            return Outcome::Done(completed);
        }

        depth = next_iteration_depth(depth);
    }

    Outcome::Done(completed)
}

/// Returns the aspiration window `(alpha, beta, delta)` for the current PV
/// line, centered on its running average score once seeded and deep enough.
fn aspiration_window(
    ctx: &SearchContext,
    depth: Depth,
    helper_index: usize,
) -> (Score, Score, Score) {
    let history = ctx
        .root_moves
        .current_pv()
        .and_then(RootMove::score_history);
    midgame_window(depth, history, helper_index)
}

/// Computes the starting depth for iterative deepening.
fn compute_start_depth(max_depth: Depth) -> Depth {
    if max_depth.is_multiple_of(2) { 2 } else { 1 }
}

/// Performs aspiration window search at the given depth.
///
/// Returns the score and whether the search completed inside its initial
/// window (i.e. without any fail-low/fail-high re-search). A clean window is
/// evidence that the best score is stable across iterations.
fn aspiration_search(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    alpha: &mut Score,
    beta: &mut Score,
    delta: Score,
    thread: &mut SearchThread<'_>,
) -> (Score, bool) {
    retry_midgame(alpha, beta, delta, |alpha, beta| {
        let score = pvs::search::<Root>(ctx, board, depth, alpha, beta, thread, false);
        (score, thread.is_search_aborted())
    })
}

/// Computes the next iteration depth.
fn next_iteration_depth(current_depth: Depth) -> Depth {
    if current_depth <= DEPTH_STEP_THRESHOLD {
        current_depth + 2
    } else {
        current_depth + 1
    }
}

/// Selects a random legal move from the current position.
fn random_move(board: &Board) -> Square {
    let moves = board.legal_moves();
    let index = RandomState::new().build_hasher().finish() % u64::from(moves.count());
    moves.iter().nth(index as usize).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::eval::Eval;
    use crate::player_color::PlayerColor;
    use crate::score::DiscScore;
    use crate::search::RootPhase;
    use crate::search::threading::ThreadPool;
    use crate::search::time_control::{TimeControlMode, TimeManager};
    use crate::transposition_table::{Bound, TranspositionTable};

    #[test]
    fn aspiration_window_falls_back_to_full_window_when_root_move_is_unseeded_at_min_depth() {
        // Lazy SMP helpers with SKIP_SIZE == 4 can skip depths 1..=4 and hit
        // depth 5 with average_score still at the -Score::INF sentinel.
        let board = Board::new();
        let tt = TranspositionTable::new(0);
        let eval = shared_eval();
        let ctx = SearchContext::new(&board, Selectivity::Mid, RootMoves::new(&board), &tt, &eval);

        let (alpha, beta, _) = aspiration_window(&ctx, ASPIRATION_MIN_DEPTH, 14);
        assert_eq!((alpha, beta), (-Score::INF, Score::INF));
    }

    #[test]
    fn aspiration_window_accepts_history_near_the_score_sentinel() {
        let board = Board::new();
        let tt = TranspositionTable::new(0);
        let eval = shared_eval();
        let mut ctx =
            SearchContext::new(&board, Selectivity::Mid, RootMoves::new(&board), &tt, &eval);
        let first = ctx.root_moves.get(0).unwrap().sq;

        ctx.root_moves.update(
            first,
            Score::INF - 1,
            true,
            &[None; crate::constants::MAX_PLY],
        );

        let (alpha, beta, delta) = aspiration_window(&ctx, 5, 0);
        assert_eq!((alpha, beta), (-Score::INF, Score::INF));
        assert_eq!(delta.value(), 105_840);
    }

    #[test]
    fn aspiration_search_retries_both_boundaries_on_a_real_root() {
        let board = Board::new().make_move(Square::D3);
        let eval = shared_eval();
        let pool = ThreadPool::new(1);
        let search_window = |mut alpha, mut beta| {
            let roots = RootMoves::new(&board);
            let tt = TranspositionTable::new(0);
            let mut ctx = SearchContext::new(&board, Selectivity::None, roots, &tt, &eval);
            let delta = Score::ZERO + 512;
            let (score, clean) = pool.main().with_caches(|t| {
                aspiration_search(&mut ctx, &board, 5, &mut alpha, &mut beta, delta, t)
            });
            assert!(alpha < score && score < beta);
            (score, clean)
        };
        let (expected, clean) = search_window(-Score::INF, Score::INF);
        assert!(clean);
        assert_eq!(search_window(-Score::INF, expected), (expected, false));
        assert_eq!(search_window(expected, Score::INF), (expected, false));
    }

    #[test]
    fn midgame_search_keeps_finite_scores_after_a_rejected_tt_write() {
        let board = Board::new().make_move(Square::D3);
        let roots = RootMoves::new(&board);
        let tt = TranspositionTable::new(0);
        let eval = shared_eval();
        let pool = ThreadPool::new(1);
        let mut ctx = SearchContext::new(&board, Selectivity::None, roots, &tt, &eval);
        tt.store(
            tt.probe(&board, board.hash()).slot(),
            &board,
            Score::INF,
            Bound::Exact,
            12,
            None,
            Selectivity::None,
            false,
            false,
        );
        for (alpha, beta) in [(-Score::INF, -Score::INF + 1), (Score::INF - 1, Score::INF)] {
            let shallow = shallow::evaluate_shallow_with_tt(&mut ctx, &board, 3, alpha, beta);
            assert!(shallow.is_finite());
            let root = pool
                .main()
                .with_caches(|t| pvs::search::<Root>(&mut ctx, &board, 5, alpha, beta, t, false));
            assert!(root.is_finite());
        }
    }

    fn shared_eval() -> Arc<Eval> {
        Eval::shared_for_tests()
    }

    #[test]
    fn boundary_abort_after_completed_iteration_reports_reached_depth() {
        let pool = ThreadPool::new(1);
        let abort_pool = pool.clone();
        let board = Board::new().make_move(Square::D3);
        let task = SearchTask {
            board,
            mid_selectivity: Selectivity::None,
            tt: Arc::new(TranspositionTable::new(0)),
            pool: pool.clone(),
            eval: shared_eval(),
            phase: RootPhase::Midgame { max_depth: 1 },
            multi_pv: false,
            callback: Some(Arc::new(move |progress| {
                if progress.depth == 1 {
                    abort_pool.abort_search();
                }
            })),
            time_manager: None,
            eval_mode: None,
            corrections: Default::default(),
        };

        let result = pool.main().with_caches(|t| search_root(task, 1, t));

        assert_eq!(result.depth(), 1);
        assert!(result.best_move().is_some());
    }

    #[test]
    fn start_depth_is_two_for_even_targets_and_one_for_odd() {
        for (target, expected) in [(1, 1), (2, 2), (7, 1), (8, 2), (59, 1), (60, 2)] {
            assert_eq!(compute_start_depth(target), expected, "target={target}");
        }
    }

    #[test]
    fn iteration_depth_steps_by_two_then_by_one() {
        // At/below the threshold: +2.
        assert_eq!(next_iteration_depth(4), 6);
        assert_eq!(
            next_iteration_depth(DEPTH_STEP_THRESHOLD),
            DEPTH_STEP_THRESHOLD + 2
        );
        // Above the threshold: +1.
        assert_eq!(
            next_iteration_depth(DEPTH_STEP_THRESHOLD + 1),
            DEPTH_STEP_THRESHOLD + 2
        );
        assert_eq!(
            next_iteration_depth(DEPTH_STEP_THRESHOLD + 2),
            DEPTH_STEP_THRESHOLD + 3
        );
    }

    #[test]
    fn time_control_hands_off_to_endgame_solve_after_the_last_depth() {
        let pool = ThreadPool::new(1);
        // FFO position #1: 14 empties, Black to move, exact score +18 (G8).
        let board = Board::from_string(
            "--XXXXX--OOOXX-O-OOOXXOX-OXOXOXXOXXXOXXX--XOXOXX-XXXOOO--OOOOO--",
            PlayerColor::Black,
        )
        .unwrap();
        let n_empties = board.empty_count();
        let time_manager = Arc::new(TimeManager::new(
            TimeControlMode::Byoyomi {
                time_per_move_ms: 600_000,
            },
            pool.abort_state(),
            n_empties,
            false,
        ));
        let task = SearchTask {
            board,
            mid_selectivity: Selectivity::Mid,
            tt: Arc::new(TranspositionTable::new(1)),
            pool: pool.clone(),
            eval: shared_eval(),
            phase: RootPhase::Midgame {
                max_depth: n_empties,
            },
            multi_pv: false,
            callback: None,
            time_manager: Some(time_manager),
            eval_mode: None,
            corrections: Default::default(),
        };

        let result = pool.main().with_caches(|t| search_root(task, n_empties, t));

        assert!(result.is_endgame());
        assert_eq!(result.depth(), n_empties);
        assert_eq!(result.probability(), 100);
        assert_eq!(result.best_move(), Some(Square::G8));
        assert_eq!(
            result.score(),
            Some(Score::from_disc_diff(DiscScore::new(18)))
        );
    }
}
