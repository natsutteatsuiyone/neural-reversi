//! Endgame search and solving algorithms.
//!
//! Reference: <https://github.com/abulmo/edax-reversi/blob/14f048c05ddfa385b6bf954a9c2905bbe677e9d3/src/endgame.c>

mod abdada;
mod cache;
mod empties;
mod small_move_list;
mod solve;

use std::sync::atomic::{AtomicU64, Ordering};

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::eval::EvalMode;
use crate::flip;
use crate::legal_moves::LegalMoves;
use crate::move_list::MoveList;
use crate::probcut;
use crate::probcut::Selectivity;
use crate::score::{DISC_SCORE_INF, DISC_SCORE_MAX};
use crate::score::{DiscScore, Score};
use crate::search::Depth;
use crate::search::aspiration::widen_aspiration_window;
use crate::search::context::SearchContext;
use crate::search::node_type::NonPV;
use crate::search::result::{CompletedState, SearchResult};
use crate::search::root_move::RootMoves;
use crate::search::strategy::{EndGameStrategy, SearchStrategy};
use crate::search::threading::{SearchThread, Thread};
use crate::search::time_control::{TimeManager, record_abort};
use crate::search::{SearchProgress, SearchTask, midgame};
use crate::square::Square;
use crate::stability::stability_cutoff;
use crate::transposition_table::{Bound, TTEntryData, TTSlot};

#[cfg(test)]
pub(in crate::search) use self::abdada::MIN_DEFER_DEPTH;
use self::abdada::Workers;
use self::cache::{CacheSlot, Deep, EndGameCache, Shallow};
use self::empties::{Empties, odd_quadrants, quadrant};
use self::small_move_list::{GenerateOutcome, SmallMoveList};
use self::solve::{solve1, solve2, solve3, solve4, sort_last4};

/// Depth threshold for switching to null window search in endgame.
pub const DEPTH_TO_NWS: Depth = 12;

/// Deepest leaf searched by the dedicated exact solver.
const MAX_NWS_EMPTIES: Depth = DEPTH_TO_NWS + 3;

/// Depth threshold for switching to specialized shallow search.
const DEPTH_TO_SHALLOW_SEARCH: Depth = 6;

/// Minimum NWS subtree size, in nodes, required to share a boundary result.
const BOUNDARY_STORE_MIN_SUBTREE_NODES: u64 = 64;

/// Minimum empties for enhanced transposition cutoff via child EC entries.
const MIN_EC_ETC_EMPTIES: u32 = 13;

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

/// Dummy score returned while unwinding a stopped null-window search.
const ABORT_SCORE: DiscScore = DiscScore::new(0);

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
        return midgame::evaluate_depth2(ctx, board, -Score::INF, Score::INF);
    }

    midgame::evaluate(ctx, board)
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

/// Attempts ProbCut pruning for endgame positions.
#[expect(clippy::too_many_arguments)]
pub fn try_probcut(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    beta: Score,
    cut_node: bool,
    player_moves: u32,
    move_list: &MoveList,
    tt_data: Option<TTEntryData>,
    tt_move: Option<Square>,
) -> Option<Score> {
    if !ctx.selectivity.is_enabled() {
        return None;
    }
    ctx.eval_mode = EvalMode::Small;
    let skip_fail_high = tt_data.is_some_and(|tt| {
        tt.is_endgame()
            && tt.depth() >= depth
            && matches!(tt.bound(), Bound::Upper | Bound::Exact)
            && tt.score() < beta
    });
    let result = if skip_fail_high {
        None
    } else {
        probcut_decision(
            ctx,
            board,
            depth,
            beta,
            cut_node,
            player_moves,
            move_list,
            tt_move,
        )
    };
    #[cfg(feature = "probcut-trace")]
    probcut::trace::record(
        board,
        beta,
        ctx.selectivity,
        cut_node,
        skip_fail_high,
        move_list.count() < player_moves as usize,
        result,
    );
    result
}

#[expect(clippy::too_many_arguments)]
fn probcut_decision(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    beta: Score,
    cut_node: bool,
    player_moves: u32,
    move_list: &MoveList,
    tt_move: Option<Square>,
) -> Option<Score> {
    let empty_bb = !(board.player() | board.opponent()).bits();
    debug_assert_eq!(depth, empty_bb.count_ones());
    let empty_corners = (empty_bb & 0x8100_0000_0000_0081).count_ones();
    let screen_floor = probcut::endgame_fast_screen(
        depth,
        ctx.selectivity,
        cut_node,
        beta,
        player_moves + depth,
        empty_corners,
    )?;
    let (s0, risk_mult) = if ctx.eval_mode.uses_main_network(ctx.ply()) {
        (midgame::evaluate(ctx, board), 1.0)
    } else {
        let (score, risk_raw) = ctx.eval.evaluate_small_with_complexity(
            ctx.pattern_feature(),
            ctx.ply(),
            &probcut::ENDGAME_COMPLEXITY.weights,
            probcut::ENDGAME_COMPLEXITY.bias,
        );
        (score, probcut::EndgameComplexity::multiplier(risk_raw))
    };
    if s0 < screen_floor {
        return None;
    }

    let nf = probcut::EndgameNodeFeatures {
        total_mobility: player_moves + board.opponent().legal_moves(board.player()).count(),
        empty_corners,
    };
    let window = probcut::endgame_probcut_window_with_risk(
        depth,
        ctx.selectivity,
        cut_node,
        beta,
        s0,
        nf,
        risk_mult,
    );
    let pc_beta = window.pc_beta;
    if pc_beta >= Score::MAX || s0 < window.screen_beta {
        return None;
    }

    const _: () = assert!(probcut::VERIFY_DEPTH == 2);
    let max_root_moves = if s0 < pc_beta {
        VERIFY_LOW_S0_MAX_MOVES
    } else {
        usize::MAX
    };
    verify_depth2_cuts(ctx, board, pc_beta, move_list, tt_move, max_root_moves).then_some(beta)
}

/// Maximum root moves verified when `s0 < pc_beta` (where most verifications fail).
const VERIFY_LOW_S0_MAX_MOVES: usize = 4;

/// 4-tier move-order partition for depth-1 ProbCut verification:
/// corners, non-C edges, interior squares, and remaining C/X squares.
const VERIFY_DEPTH1_PREFIX_TIERS: [Bitboard; 3] = [
    Bitboard::new(0x8100_0000_0000_0081),
    Bitboard::new(0x3c00_8181_8181_003c),
    Bitboard::new(0x003c_7e7e_7e7e_3c00),
];

/// Returns `true` if any reply from `board` reaches `opp_beta` (refuting the
/// parent move's null-window verification cutoff).
#[inline]
fn verify_depth1_refutes(ctx: &mut SearchContext, board: &Board, opp_beta: Score) -> bool {
    let moves = board.legal_moves();
    if moves.is_empty() {
        let next = board.switch_players();
        if next.has_legal_moves() {
            ctx.update_pass();
            // After a pass, opponent refutes iff player cannot reach `-opp_beta + 1`.
            let refuted = !verify_depth1_refutes(ctx, &next, -opp_beta + 1);
            ctx.undo_pass();
            return refuted;
        }
        return board.terminal_score(ctx.n_empties) >= opp_beta;
    }

    let player = board.player();
    let opponent = board.opponent();
    let mut remaining = moves;

    for &mask in &VERIFY_DEPTH1_PREFIX_TIERS {
        let tier = remaining & mask;
        if tier.is_empty() {
            continue;
        }
        for sq in tier.iter() {
            let flipped = flip::flip(sq, player, opponent);
            if flipped == opponent {
                return Score::MAX >= opp_beta;
            }
            let next = board.make_move_with_flipped(flipped, sq);
            let score = -ctx.evaluate_child_main_prefetched(&next, sq, flipped);
            if score >= opp_beta {
                return true;
            }
        }
        remaining = remaining & !mask;
        if remaining.is_empty() {
            return false;
        }
    }

    for sq in remaining.iter() {
        let flipped = flip::flip(sq, player, opponent);
        if flipped == opponent {
            return Score::MAX >= opp_beta;
        }
        let next = board.make_move_with_flipped(flipped, sq);
        let score = -ctx.evaluate_child_main_prefetched(&next, sq, flipped);
        if score >= opp_beta {
            return true;
        }
    }
    false
}

/// Runs a null-window depth-2 verification search reusing `root_moves`,
/// trying `tt_move` first and returning `true` as soon as a move reaches `pc_beta`.
fn verify_depth2_cuts(
    ctx: &mut SearchContext,
    board: &Board,
    pc_beta: Score,
    root_moves: &MoveList,
    tt_move: Option<Square>,
    max_root_moves: usize,
) -> bool {
    if root_moves.wipeout_move().is_some() {
        return true;
    }

    let opp_beta = -pc_beta + 1;
    let mut tried_tt = None;
    let mut tried = 0usize;

    if let Some(tt_sq) = tt_move
        && let Some(mv) = root_moves.iter().find(|m| m.sq == tt_sq)
    {
        let next = board.make_move_with_flipped(mv.flipped, mv.sq);
        ctx.update(mv.sq, mv.flipped);
        let refuted = verify_depth1_refutes(ctx, &next, opp_beta);
        ctx.undo();
        if !refuted {
            return true;
        }
        tried_tt = Some(tt_sq);
        tried = 1;
        if root_moves.count() == 1 || tried >= max_root_moves {
            return false;
        }
    }

    let mut move_list = root_moves.clone();
    if move_list.count() - usize::from(tried_tt.is_some()) >= 2 {
        move_list.evaluate_moves_fast(ctx, board, tt_move);
    }

    for mv in move_list.best_first_iter() {
        if Some(mv.sq) == tried_tt {
            continue;
        }
        let next = board.make_move_with_flipped(mv.flipped, mv.sq);
        ctx.update(mv.sq, mv.flipped);
        let refuted = verify_depth1_refutes(ctx, &next, opp_beta);
        ctx.undo();
        if !refuted {
            return true;
        }
        tried += 1;
        if tried >= max_root_moves {
            break;
        }
    }
    false
}

/// Tells a null-window search to abandon its result.
trait StopCheck {
    fn should_stop(&self) -> bool;
}

struct NeverStop;

impl StopCheck for NeverStop {
    #[inline(always)]
    fn should_stop(&self) -> bool {
        false
    }
}

/// [`StopCheck`] that fires when the root epoch the thread is bound to ends.
///
/// One atomic load per check. It does not see a search abort directly: the
/// nodes above the leaf do, and the main thread then ends the epoch.
struct RootEpochStop<'a> {
    epoch: &'a AtomicU64,
    bound: u64,
}

impl<'a> RootEpochStop<'a> {
    /// Returns the stop check of `thread`, or `None` when it is not bound to
    /// a root epoch.
    #[inline(always)]
    fn for_thread(thread: &'a Thread) -> Option<Self> {
        let bound = thread.bound_root_epoch()?;
        Some(Self {
            epoch: thread.root_epoch().as_atomic(),
            bound: bound.get(),
        })
    }
}

impl StopCheck for RootEpochStop<'_> {
    #[inline(always)]
    fn should_stop(&self) -> bool {
        self.epoch.load(Ordering::Relaxed) != self.bound
    }
}

/// Runs [`null_window_search`] under the thread's bound root epoch, if any.
#[inline(always)]
fn run_nws(
    ctx: &mut SearchContext,
    board: &Board,
    alpha: DiscScore,
    caches: &mut EndGameCaches,
    moves: LegalMoves,
    empties: Empties,
    thread: &Thread,
) -> DiscScore {
    if let Some(stop) = RootEpochStop::for_thread(thread) {
        null_window_search(ctx, *board, alpha, caches, &stop, moves, empties)
    } else {
        null_window_search(ctx, *board, alpha, caches, &NeverStop, moves, empties)
    }
}

/// Runs a boundary null-window search at `leaf_depth`, trying `tt_move` before
/// generating the move list and returning the cutting move (if any) for TT storage.
#[expect(clippy::too_many_arguments)]
#[inline(always)]
fn run_nws_boundary(
    ctx: &mut SearchContext,
    board: &Board,
    hash: u64,
    alpha: DiscScore,
    caches: &mut EndGameCaches,
    moves: LegalMoves,
    empties: Empties,
    tt_move: Option<Square>,
    thread: &Thread,
) -> (DiscScore, Option<Square>) {
    if let Some(stop) = RootEpochStop::for_thread(thread) {
        null_window_search_boundary(
            ctx, *board, hash, alpha, caches, &stop, moves, empties, tt_move,
        )
    } else {
        null_window_search_boundary(
            ctx, *board, hash, alpha, caches, &NeverStop, moves, empties, tt_move,
        )
    }
}

#[expect(clippy::too_many_arguments)]
#[inline(never)]
fn null_window_search_boundary<C: StopCheck>(
    ctx: &mut SearchContext,
    board: Board,
    hash: u64,
    alpha: DiscScore,
    caches: &mut EndGameCaches,
    stop: &C,
    moves: LegalMoves,
    empties: Empties,
    tt_move: Option<Square>,
) -> (DiscScore, Option<Square>) {
    let n_empties = empties.count();
    let beta = alpha + 1;

    if moves.is_empty() {
        let next = board.switch_players();
        let next_moves = next.legal_moves();
        if next_moves.is_empty() {
            return (board.terminal_disc_diff(n_empties), None);
        }
        ctx.increment_nodes();
        return (
            -null_window_search(ctx, next, -beta, caches, stop, next_moves, empties),
            None,
        );
    }

    let cache_idx = caches.ec_slot(hash, n_empties);
    if let Some(score) = stability_cutoff(&board, n_empties, alpha) {
        ctx.stats.increment_stability_cut();
        return (score, None);
    }

    if let Some(sq) = moves.only_move() {
        let flipped = flip::flip(sq, board.player(), board.opponent());
        if flipped == board.opponent() {
            return (DISC_SCORE_MAX, Some(sq));
        }
        let next = board.make_move_with_flipped(flipped, sq);
        let next_moves = next.legal_moves();
        let next_empties = empties.without(sq);
        let score = search_move_nws_ec(ctx, next, next_moves, next_empties, beta, caches, stop);
        if stop.should_stop() {
            return (ABORT_SCORE, None);
        }
        caches.ec.store(cache_idx, &board, alpha, score);
        return (score, (score >= beta).then_some(sq));
    }

    let mut best_score = -DISC_SCORE_INF;
    let mut remaining_moves = moves;

    if let Some(tt_sq) = tt_move
        && moves.contains(tt_sq)
    {
        let flipped = flip::flip(tt_sq, board.player(), board.opponent());
        if flipped == board.opponent() {
            return (DISC_SCORE_MAX, Some(tt_sq));
        }
        let next = board.make_move_with_flipped(flipped, tt_sq);
        let next_moves = next.legal_moves();
        let next_empties = empties.without(tt_sq);
        let score = search_move_nws_ec(ctx, next, next_moves, next_empties, beta, caches, stop);
        if stop.should_stop() {
            return (ABORT_SCORE, None);
        }
        if score >= beta {
            caches.ec.store(cache_idx, &board, alpha, score);
            return (score, Some(tt_sq));
        }
        best_score = score;
        remaining_moves = moves & !tt_sq.bitboard();
    }

    let mut move_list = SmallMoveList::new();
    if move_list.generate(&board, remaining_moves) == GenerateOutcome::Wipeout {
        return (DISC_SCORE_MAX, None);
    }

    if n_empties >= MIN_EC_ETC_EMPTIES {
        for mv in move_list.iter() {
            if let Some(score) = caches.fail_low_score_with_hash(&mv.next, mv.next.hash(), -beta) {
                return (-score, Some(mv.sq));
            }
        }
    }

    let mut best_move = None;
    for mv in move_list.evaluate_and_iter(ctx) {
        let next_empties = empties.without(mv.sq);
        let score = search_move_nws_ec(
            ctx,
            mv.next,
            mv.next_moves,
            next_empties,
            beta,
            caches,
            stop,
        );

        if score >= beta {
            best_score = score;
            best_move = Some(mv.sq);
            break;
        }
        best_score = best_score.max(score);
    }

    if stop.should_stop() {
        return (ABORT_SCORE, None);
    }

    caches.ec.store(cache_idx, &board, alpha, best_score);

    (best_score, best_move)
}

/// Solves positions with at most [`DEPTH_TO_SHALLOW_SEARCH`] empty squares.
#[inline(always)]
fn evaluate_very_shallow(
    ctx: &mut SearchContext,
    board: &Board,
    alpha: DiscScore,
    caches: &mut EndGameCaches,
    empties: Empties,
) -> DiscScore {
    match empties.count() {
        0 => board.full_board_disc_diff(),
        1 => {
            let [sq] = empties.first();
            solve1(ctx, board.player(), alpha, sq)
        }
        2 => {
            let [sq1, sq2] = empties.first();
            solve2(ctx, board, alpha, sq1, sq2)
        }
        3 => {
            let [sq1, sq2, sq3] = empties.first();
            solve3(ctx, board, alpha, sq1, sq2, sq3)
        }
        4 => {
            let odd_quadrants = odd_quadrants(board.empty_squares());
            let (sq1, sq2, sq3, sq4) = sort_last4(empties, odd_quadrants);
            solve4(ctx, board, alpha, sq1, sq2, sq3, sq4)
        }
        5 => shallow_search::<5>(
            ctx,
            *board,
            alpha,
            &mut caches.shallow,
            board.legal_moves(),
            empties,
        ),
        _ => shallow_search::<6>(
            ctx,
            *board,
            alpha,
            &mut caches.shallow,
            board.legal_moves(),
            empties,
        ),
    }
}

#[expect(clippy::too_many_arguments)]
#[inline(always)]
fn store_boundary_tt(
    ctx: &SearchContext,
    slot: TTSlot<'_>,
    board: &Board,
    score: Score,
    alpha: Score,
    beta: Score,
    depth: Depth,
    best_move: Option<Square>,
    nodes_before: u64,
    thread: &Thread,
) {
    if ctx.n_nodes - nodes_before >= BOUNDARY_STORE_MIN_SUBTREE_NODES && !thread.should_stop() {
        ctx.tt.store(
            slot,
            board,
            score,
            Bound::classify::<NonPV>(score, alpha, beta),
            depth,
            best_move,
            EndGameStrategy::result_selectivity::<NonPV>(depth, ctx.selectivity),
            true,
            false,
        );
    }
}

/// Evaluates an endgame NonPV leaf at `depth <= ctx.abdada.leaf_depth`.
#[inline(always)]
pub(super) fn evaluate_shallow(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    alpha: Score,
    beta: Score,
    thread: &mut SearchThread<'_>,
) -> Score {
    let alpha_d = alpha.to_disc_diff();
    let (raw_thread, caches) = thread.split();

    let tt_info = if depth == ctx.abdada.leaf_depth {
        let hash = board.hash();
        if let Some(score_d) = caches.probe_ec_with_hash(board, hash, alpha_d) {
            return Score::from_disc_diff(score_d);
        }
        let probe = ctx.tt.probe(board, hash);
        if let Some(tt_data) = probe.data()
            && tt_data.can_cut(beta, depth, ctx.selectivity, true)
        {
            if tt_data.selectivity() != Selectivity::None {
                ctx.mark_selective_event();
            }
            return tt_data.score();
        }
        Some((probe.slot(), probe.best_move(), hash))
    } else {
        None
    };

    let nodes_before = ctx.n_nodes;
    let empties = Empties::new(board);
    let (score_d, best_move) = if empties.count() > DEPTH_TO_SHALLOW_SEARCH {
        if let Some((_, tt_move, hash)) = tt_info {
            run_nws_boundary(
                ctx,
                board,
                hash,
                alpha_d,
                caches,
                board.legal_moves(),
                empties,
                tt_move,
                raw_thread,
            )
        } else {
            (
                run_nws(
                    ctx,
                    board,
                    alpha_d,
                    caches,
                    board.legal_moves(),
                    empties,
                    raw_thread,
                ),
                None,
            )
        }
    } else {
        (
            evaluate_very_shallow(ctx, board, alpha_d, caches, empties),
            None,
        )
    };

    let score = Score::from_disc_diff(score_d);

    if let Some((slot, _, _)) = tt_info {
        store_boundary_tt(
            ctx,
            slot,
            board,
            score,
            alpha,
            beta,
            depth,
            best_move,
            nodes_before,
            raw_thread,
        );
    }

    score
}

/// Evaluates a null-window endgame leaf at `depth == ctx.abdada.leaf_depth`,
/// reusing a precomputed TT hash and optional legal moves.
#[inline(always)]
pub(super) fn evaluate_shallow_leaf(
    ctx: &mut SearchContext,
    board: &Board,
    tt_key: u64,
    alpha: Score,
    precomputed_moves: Option<LegalMoves>,
    thread: &mut SearchThread<'_>,
) -> Score {
    let depth = ctx.abdada.leaf_depth;
    let beta = alpha + 1;
    let alpha_d = alpha.to_disc_diff();
    let (raw_thread, caches) = thread.split();
    if let Some(score_d) = caches.probe_ec_with_hash(board, tt_key, alpha_d) {
        return Score::from_disc_diff(score_d);
    }

    let probe = ctx.tt.probe(board, tt_key);
    if let Some(tt_data) = probe.data()
        && tt_data.can_cut(beta, depth, ctx.selectivity, true)
    {
        return tt_data.score();
    }
    let slot = probe.slot();
    let tt_move = probe.best_move();

    let nodes_before = ctx.n_nodes;
    let empties = Empties::new(board);
    let (score_d, best_move) = if empties.count() > DEPTH_TO_SHALLOW_SEARCH {
        let moves = precomputed_moves.unwrap_or_else(|| board.legal_moves());
        run_nws_boundary(
            ctx, board, tt_key, alpha_d, caches, moves, empties, tt_move, raw_thread,
        )
    } else {
        (
            evaluate_very_shallow(ctx, board, alpha_d, caches, empties),
            None,
        )
    };

    let score = Score::from_disc_diff(score_d);
    store_boundary_tt(
        ctx,
        slot,
        board,
        score,
        alpha,
        beta,
        depth,
        best_move,
        nodes_before,
        raw_thread,
    );
    score
}

use crate::util::win_sysv64_fn;

win_sysv64_fn! {
    /// Searches with a null window using the endgame cache
    /// (`DEPTH_TO_SHALLOW_SEARCH + 1..=MAX_NWS_EMPTIES` empties).
    ///
    /// `moves` must be the legal moves of `board` and `empties` its empty squares.
    fn null_window_search<C: StopCheck>(
        ctx: &mut SearchContext,
        board: Board,
        alpha: DiscScore,
        caches: &mut EndGameCaches,
        stop: &C,
        moves: LegalMoves,
        empties: Empties,
    ) -> DiscScore {
        null_window_search_body(ctx, board, alpha, caches, stop, moves, empties)
    }
}

#[inline(always)]
fn null_window_search_body<C: StopCheck>(
    ctx: &mut SearchContext,
    board: Board,
    alpha: DiscScore,
    caches: &mut EndGameCaches,
    stop: &C,
    moves: LegalMoves,
    empties: Empties,
) -> DiscScore {
    debug_assert_eq!(moves, board.legal_moves());
    debug_assert_eq!(empties, Empties::new(&board));
    let n_empties = empties.count();
    let beta = alpha + 1;

    if moves.is_empty() {
        let next = board.switch_players();
        let next_moves = next.legal_moves();
        if next_moves.is_empty() {
            return board.terminal_disc_diff(n_empties);
        }
        ctx.increment_nodes();
        return -null_window_search(ctx, next, -beta, caches, stop, next_moves, empties);
    }

    let cache_idx = caches.ec_slot(board.hash(), n_empties);
    if let Some(score) = caches.ec.probe(cache_idx, &board, alpha) {
        return score;
    }

    if let Some(score) = stability_cutoff(&board, n_empties, alpha) {
        ctx.stats.increment_stability_cut();
        return score;
    }

    if let Some(sq) = moves.only_move() {
        let flipped = flip::flip(sq, board.player(), board.opponent());
        if flipped == board.opponent() {
            return DISC_SCORE_MAX;
        }
        let next = board.make_move_with_flipped(flipped, sq);
        let next_moves = next.legal_moves();
        let next_empties = empties.without(sq);
        let score = search_move_nws_ec(ctx, next, next_moves, next_empties, beta, caches, stop);
        if stop.should_stop() {
            return ABORT_SCORE;
        }
        caches.ec.store(cache_idx, &board, alpha, score);
        return score;
    }

    let mut move_list = SmallMoveList::new();
    if move_list.generate(&board, moves) == GenerateOutcome::Wipeout {
        return DISC_SCORE_MAX;
    }

    // Enhanced transposition cutoff: a child upper bound at or below `-beta`
    // proves this node fails high.
    if n_empties >= MIN_EC_ETC_EMPTIES {
        for mv in move_list.iter() {
            if let Some(score) = caches.fail_low_score_with_hash(&mv.next, mv.next.hash(), -beta) {
                return -score;
            }
        }
    }

    let mut best_score = -DISC_SCORE_INF;
    for mv in move_list.evaluate_and_iter(ctx) {
        let next_empties = empties.without(mv.sq);
        let score = search_move_nws_ec(
            ctx,
            mv.next,
            mv.next_moves,
            next_empties,
            beta,
            caches,
            stop,
        );

        if score >= beta {
            best_score = score;
            break;
        }
        best_score = best_score.max(score);
    }

    if stop.should_stop() {
        return ABORT_SCORE;
    }

    caches.ec.store(cache_idx, &board, alpha, best_score);

    best_score
}

/// Searches a move with null window, dispatching to shallow or EC search based on depth.
///
/// `next_moves` must be the legal moves of `next` and `next_empties` its
/// empty squares.
#[inline(always)]
fn search_move_nws_ec<C: StopCheck>(
    ctx: &mut SearchContext,
    next: Board,
    next_moves: LegalMoves,
    next_empties: Empties,
    beta: DiscScore,
    caches: &mut EndGameCaches,
    stop: &C,
) -> DiscScore {
    if stop.should_stop() {
        return ABORT_SCORE;
    }

    ctx.increment_nodes();
    if next_empties.count() <= DEPTH_TO_SHALLOW_SEARCH {
        debug_assert_eq!(next_empties.count(), DEPTH_TO_SHALLOW_SEARCH);
        -shallow_search::<DEPTH_TO_SHALLOW_SEARCH>(
            ctx,
            next,
            -beta,
            &mut caches.shallow,
            next_moves,
            next_empties,
        )
    } else {
        -null_window_search(ctx, next, -beta, caches, stop, next_moves, next_empties)
    }
}

win_sysv64_fn! {
    /// Searches positions with `EMPTIES` (5 or 6) empty squares using a null window.
    ///
    /// `moves` must be the legal moves of `board` and `empties` its empty squares.
    fn shallow_search<const EMPTIES: u32>(
        ctx: &mut SearchContext,
        board: Board,
        alpha: DiscScore,
        sc: &mut EndGameCache<Shallow>,
        moves: LegalMoves,
        empties: Empties,
    ) -> DiscScore {
        const { assert!(EMPTIES == 5 || EMPTIES == 6) };
        debug_assert_eq!(empties.count(), EMPTIES);
        debug_assert_eq!(empties, Empties::new(&board));
        debug_assert_eq!(moves, board.legal_moves());
        let beta = alpha + 1;

        if moves.is_empty() {
            let next = board.switch_players();
            let next_moves = next.legal_moves();
            if next_moves.is_empty() {
                return board.terminal_disc_diff(EMPTIES);
            }
            ctx.increment_nodes();
            return -shallow_search::<EMPTIES>(ctx, next, -beta, sc, next_moves, empties);
        }

        let cache_idx = sc.slot(board.hash());
        if let Some(score) = sc.probe(cache_idx, &board, alpha) {
            return score;
        }

        if let Some(score) = stability_cutoff(&board, EMPTIES, alpha) {
            ctx.stats.increment_stability_cut();
            return score;
        }

        let empty_squares = board.empty_squares();
        let node = ShallowNode {
            empties,
            odd_quadrants: odd_quadrants(empty_squares),
            beta,
        };

        if let Some(sq) = moves.only_move() {
            let score = shallow_search_move::<EMPTIES>(ctx, board, sq, &node, sc);
            sc.store(cache_idx, &board, alpha, score);
            return score;
        }

        let mut best_score = -DISC_SCORE_INF;

        // An empty square with no empty neighbor is a one-square region: search it
        // before the quadrant-parity groups.
        let empty_bits = empty_squares.bits();
        let horizontal =
            ((empty_bits << 1) & 0xFEFE_FEFE_FEFE_FEFE) | ((empty_bits >> 1) & 0x7F7F_7F7F_7F7F_7F7F);
        let row = empty_bits | horizontal;
        let isolated_moves = moves & !Bitboard::new(horizontal | (row << 8) | (row >> 8));
        let moves = moves & !isolated_moves.bitboard();

        if let Some(score) = shallow_search_moves::<EMPTIES>(
            ctx,
            board,
            isolated_moves,
            cache_idx,
            &node,
            &mut best_score,
            sc,
        ) {
            return score;
        }

        if let Some(score) = shallow_search_moves::<EMPTIES>(
            ctx,
            board,
            moves.corners(),
            cache_idx,
            &node,
            &mut best_score,
            sc,
        ) {
            return score;
        }

        let non_corners = moves.non_corners();

        if let Some(score) = shallow_search_moves::<EMPTIES>(
            ctx,
            board,
            non_corners & node.odd_quadrants,
            cache_idx,
            &node,
            &mut best_score,
            sc,
        ) {
            return score;
        }

        if let Some(score) = shallow_search_moves::<EMPTIES>(
            ctx,
            board,
            non_corners & !node.odd_quadrants,
            cache_idx,
            &node,
            &mut best_score,
            sc,
        ) {
            return score;
        }

        sc.store(cache_idx, &board, alpha, best_score);

        best_score
    }
}

/// A [`shallow_search`] node as its moves see it.
#[derive(Clone, Copy)]
struct ShallowNode {
    empties: Empties,
    odd_quadrants: Bitboard,
    /// Upper bound of the node's null window.
    beta: DiscScore,
}

/// Searches all moves in a bitboard subset for shallow search, returning on beta cutoff.
#[inline(always)]
fn shallow_search_moves<const EMPTIES: u32>(
    ctx: &mut SearchContext,
    board: Board,
    moves: LegalMoves,
    cache_idx: CacheSlot<Shallow>,
    node: &ShallowNode,
    best_score: &mut DiscScore,
    sc: &mut EndGameCache<Shallow>,
) -> Option<DiscScore> {
    let beta = node.beta;
    for sq in moves.iter() {
        let score = shallow_search_move::<EMPTIES>(ctx, board, sq, node, sc);

        if score >= beta {
            sc.store(cache_idx, &board, beta - 1, score);
            return Some(score);
        }
        *best_score = (*best_score).max(score);
    }

    None
}

win_sysv64_fn! {
    #[inline(never)]
    fn shallow_search_move<const EMPTIES: u32>(
        ctx: &mut SearchContext,
        board: Board,
        sq: Square,
        node: &ShallowNode,
        sc: &mut EndGameCache<Shallow>,
    ) -> DiscScore {
        let next = board.make_move(sq);
        let next_alpha = -node.beta;
        let next_empties = node.empties.without(sq);
        ctx.increment_nodes();
        if EMPTIES == 5 {
            let next_cache_idx = sc.slot(next.hash());
            if let Some(score) = sc.probe(next_cache_idx, &next, next_alpha) {
                return -score;
            }
            if let Some(score) = stability_cutoff(&next, 4, next_alpha) {
                ctx.stats.increment_stability_cut();
                return -score;
            }
            let next_odd_quadrants = node.odd_quadrants ^ quadrant(sq);
            let (sq1, sq2, sq3, sq4) = sort_last4(next_empties, next_odd_quadrants);
            let score = solve4(ctx, &next, next_alpha, sq1, sq2, sq3, sq4);
            sc.store(next_cache_idx, &next, next_alpha, score);
            -score
        } else {
            -shallow_search::<5>(ctx, next, next_alpha, sc, next.legal_moves(), next_empties)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Eval;
    use crate::player_color::PlayerColor;
    use crate::search::RootPhase;
    use crate::search::result::Iteration;
    use crate::search::strategy::{EndGameStrategy, SearchStrategy};
    use crate::search::threading::ThreadPool;
    use crate::search::time_control::TimeControlMode;
    use crate::transposition_table::TranspositionTable;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct AlwaysStop;

    impl StopCheck for AlwaysStop {
        fn should_stop(&self) -> bool {
            true
        }
    }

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
    fn shallow_search_preserves_a_negative_fractional_window_on_pass() {
        let player = 0xffff_fffe_u64;
        let board = Board::from_bitboards(player, !(player | 1));
        let after_pass = board.switch_players().make_move(Square::A1);
        let exact = after_pass.full_board_score();
        assert_eq!(exact.to_disc_diff().value(), -14);
        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let pool = ThreadPool::new(1);

        let pass_score = Score::from_disc_diff(DiscScore::new(-2));
        for alpha in [exact - 1, exact, pass_score - 1, pass_score] {
            let beta = alpha + 1;
            let result = pool.main().with_caches(|t| {
                EndGameStrategy::shallow_search(&mut ctx, &board, 1, alpha, beta, t)
            });
            if result >= beta {
                assert!(result <= exact);
            } else {
                assert!(exact <= result && result <= alpha);
            }
        }
    }

    #[test]
    fn stop_check_unwinds_ec_search_without_caching_dummy_score() {
        let board = Board::from_string(
            "XXXXXXXXXXXXXXXXOOOXXXOXXOXXXXOX-OOXXOOX--OOOXXX--OOXXXX----XXXX",
            PlayerColor::Black,
        )
        .unwrap();
        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let mut caches = EndGameCaches::for_thread_count(1);

        let score = null_window_search(
            &mut ctx,
            board,
            DiscScore::new(49),
            &mut caches,
            &AlwaysStop,
            board.legal_moves(),
            Empties::new(&board),
        );

        assert_eq!(score, ABORT_SCORE);
        let cache_idx = caches.ec_slot(board.hash(), board.empty_count());
        assert!(
            caches
                .ec
                .probe(cache_idx, &board, DiscScore::new(49))
                .is_none()
        );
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

    #[test]
    fn stop_check_preserves_completed_child_bound() {
        use std::cell::Cell;

        struct StopAfter(Cell<usize>);

        impl StopCheck for StopAfter {
            fn should_stop(&self) -> bool {
                let remaining = self.0.get();
                self.0.set(remaining.saturating_sub(1));
                remaining == 0
            }
        }

        let mut board = Board::new();
        while board.empty_count() > 8 {
            let moves = board.legal_moves();
            if moves.is_empty() {
                board = board.switch_players();
            } else {
                let index = (13 * board.empty_count() % moves.count()) as usize;
                board = board.make_move(moves.iter().nth(index).unwrap());
            }
        }

        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let mut caches = EndGameCaches::for_thread_count(1);
        let moves = board.legal_moves();
        assert!(moves.count() > 1);
        let alpha = DiscScore::new(0);
        let score = null_window_search(
            &mut ctx,
            board,
            alpha,
            &mut caches,
            &StopAfter(Cell::new(2)),
            moves,
            Empties::new(&board),
        );

        let slot = caches.ec_slot(board.hash(), board.empty_count());
        assert_eq!(caches.ec.probe(slot, &board, alpha), None);
        assert_eq!(score, ABORT_SCORE);
        let mut completed_shallow_children = 0;
        for sq in moves.iter() {
            let child = board.make_move(sq);
            let slot = caches.ec_slot(child.hash(), child.empty_count());
            assert_eq!(caches.ec.probe(slot, &child, -(alpha + 1)), None);

            for reply in child.legal_moves().iter() {
                let grandchild = child.make_move(reply);
                let slot = caches.shallow.slot(grandchild.hash());
                if caches.shallow.probe(slot, &grandchild, alpha).is_some() {
                    completed_shallow_children += 1;
                }
            }
        }
        assert_eq!(completed_shallow_children, 1);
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

    #[test]
    fn wide_leaf_search_handles_every_empty_square_being_legal_on_both_sides_of_the_boundary() {
        let eval = Eval::shared_for_tests();
        for n_threads in [1, 8] {
            let pool = ThreadPool::new(n_threads);
            let thread = pool.main();
            let epochs = thread.root_epoch();
            let epoch = (n_threads > 1).then(|| epochs.publish_next(|_| {}));
            let guard = epoch.map(|epoch| thread.bind_root_epoch(epoch));
            for (depth, empties, opponent) in [
                (13, 0x0001_1111_1111_1111_u64, 0x0002_2222_2222_2222_u64),
                (14, 0x0011_1111_1111_1111, 0x0022_2222_2222_2222),
            ] {
                let board = Board::from_bitboards(!(empties | opponent), opponent);
                assert_eq!(board.legal_moves().count(), depth);
                assert_eq!(board.empty_count(), depth);
                let tt = TranspositionTable::new(0);
                let mut ctx = SearchContext::new(
                    &board,
                    Selectivity::None,
                    RootMoves::new(&board),
                    &tt,
                    &eval,
                );
                ctx.abdada.configure_depths(13, 14);

                // The full last rank, rightmost file and its adjacent top-edge disc
                // give the mover sixteen permanent discs, hence a margin of at least -32.
                let floor = Score::from_disc_diff(DiscScore::new(-32));
                let alpha = floor - 1;
                let (score, cached) = thread.with_caches(|search_thread| {
                    let score = crate::search::search::<NonPV, EndGameStrategy>(
                        &mut ctx,
                        &board,
                        depth,
                        alpha,
                        floor,
                        search_thread,
                        false,
                    );
                    let cached = search_thread.endgame_caches().probe_ec_with_hash(
                        &board,
                        board.hash(),
                        alpha.to_disc_diff(),
                    );
                    (score, cached)
                });
                assert!(score >= floor);
                assert_eq!(cached, (depth == 13).then(|| score.to_disc_diff()));
            }
            drop(guard);
            if let Some(epoch) = epoch {
                epochs.finish(epoch);
            }
        }
    }

    #[test]
    fn root_epoch_stop_tracks_bound_epoch_until_epoch_changes() {
        let pool = ThreadPool::new(1);
        let thread = pool.main();
        let root_epoch = thread.root_epoch();

        assert!(RootEpochStop::for_thread(thread).is_none());
        assert!(!NeverStop.should_stop());

        let epoch = root_epoch.publish_next(|_| {});
        let _guard = thread.bind_root_epoch(epoch);
        let stop = RootEpochStop::for_thread(thread).expect("bound thread must yield a stop check");
        assert!(!stop.should_stop());

        root_epoch.finish(epoch);
        assert!(stop.should_stop());
        assert!(!NeverStop.should_stop());
    }

    #[cfg(feature = "probcut-trace")]
    #[test]
    fn trace_distinguishes_tt_skips_and_filtered_moves_from_screen_failures() {
        let _guard = probcut::trace::TEST_LOCK.lock().unwrap();
        let board = Board::from_bitboards(55736771268600868_u64, 10392330690230950168_u64);
        let depth = board.empty_count();
        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(
            &board,
            Selectivity::Level2,
            RootMoves::new(&board),
            &tt,
            &eval,
        );
        let mut moves =
            MoveList::with_at_least_one_move(&board, board.legal_moves().non_empty().unwrap());
        let count = moves.count() as u32;
        let slot = tt.probe(&board, board.hash()).slot();
        tt.store(
            slot,
            &board,
            Score::ZERO,
            Bound::Upper,
            depth,
            None,
            Selectivity::Level1,
            true,
            false,
        );
        let entry = tt.probe(&board, board.hash()).data().unwrap();
        probcut::trace::set_sampling(1, depth..=depth);
        for (filtered, bound) in [(false, None), (false, Some(entry)), (true, None)] {
            if filtered {
                let first = moves.iter().next().unwrap().sq;
                moves.retain(&board, |mv| mv.sq == first);
            }
            try_probcut(
                &mut ctx,
                &board,
                depth,
                Score::MAX,
                false,
                count,
                &moves,
                bound,
                None,
            );
        }
        probcut::trace::set_sampling(0, 0..=0);
        let flags: Vec<_> = probcut::trace::take()
            .unwrap()
            .into_iter()
            .filter(|r| r.board == board && r.beta == Score::MAX)
            .map(|r| (r.tt_skipped, r.moves_filtered))
            .collect();
        assert_eq!(flags, [(false, false), (true, false), (false, true)]);
    }

    #[test]
    fn probcut_verification_matches_main_network_after_small_screen() {
        let board = Board::from_string(
            "---OOX---OOOOXX--OOXOOX--OXXXOXX-OOXOOXX-OXXXXOX--OOOOXX--------",
            PlayerColor::Black,
        )
        .unwrap();
        let moves = board.legal_moves().non_empty().unwrap();
        let move_list = MoveList::with_at_least_one_move(&board, moves);
        assert!(move_list.count() >= 2);
        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();

        let mut ctx = SearchContext::new(
            &board,
            Selectivity::Level4,
            RootMoves::new(&board),
            &tt,
            &eval,
        );
        ctx.eval_mode = EvalMode::Main;
        let ref1 = midgame::evaluate_depth1(&mut ctx, &board, -Score::INF, Score::INF);
        let ref2 = midgame::evaluate_depth2(&mut ctx, &board, -Score::INF, Score::INF);

        ctx.eval_mode = EvalMode::Small;
        assert!(verify_depth1_refutes(&mut ctx, &board, ref1));
        assert!(!verify_depth1_refutes(&mut ctx, &board, ref1 + 1));

        assert!(verify_depth2_cuts(
            &mut ctx,
            &board,
            ref2,
            &move_list,
            None,
            usize::MAX,
        ));
        assert!(!verify_depth2_cuts(
            &mut ctx,
            &board,
            ref2 + 1,
            &move_list,
            None,
            usize::MAX,
        ));

        for mv in move_list.iter() {
            assert!(
                verify_depth2_cuts(&mut ctx, &board, ref2, &move_list, Some(mv.sq), usize::MAX),
                "verify_depth2_cuts tt_move={:?} failed to cut at ref2",
                mv.sq
            );
            assert!(
                !verify_depth2_cuts(
                    &mut ctx,
                    &board,
                    ref2 + 1,
                    &move_list,
                    Some(mv.sq),
                    usize::MAX,
                ),
                "verify_depth2_cuts tt_move={:?} cut above ref2",
                mv.sq
            );
        }
    }
}
