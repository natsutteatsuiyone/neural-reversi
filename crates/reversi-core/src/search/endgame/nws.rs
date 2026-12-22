//! Exact null-window solver for endgame leaves.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::flip;
use crate::legal_moves::LegalMoves;
use crate::score::{DISC_SCORE_INF, DISC_SCORE_MAX, DiscScore, Score};
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::node_type::NonPV;
use crate::search::threading::{SearchThread, Thread};
use crate::square::Square;
use crate::stability::stability_cutoff;
use crate::transposition_table::{Bound, TTSlot};
use crate::util::win_sysv64_fn;

use super::EndGameCaches;
use super::cache::{CacheSlot, EndGameCache, Shallow};
use super::empties::{Empties, odd_quadrants, quadrant};
use super::probcut::result_selectivity;
use super::small_move_list::{GenerateOutcome, SmallMoveList};
use super::solve::{solve1, solve2, solve3, solve4, sort_last4};

/// Depth threshold for switching to specialized shallow search.
const DEPTH_TO_SHALLOW_SEARCH: Depth = 6;

/// Minimum NWS subtree size, in nodes, required to share a boundary result.
const BOUNDARY_STORE_MIN_SUBTREE_NODES: u64 = 64;

/// Minimum empties for enhanced transposition cutoff via child EC entries.
const MIN_EC_ETC_EMPTIES: u32 = 13;

/// Dummy score returned while unwinding a stopped null-window search.
const ABORT_SCORE: DiscScore = DiscScore::new(0);

/// Tells a null-window search to abandon its result.
pub(super) trait StopCheck {
    fn should_stop(&self) -> bool;
}

pub(super) struct NeverStop;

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
            result_selectivity::<NonPV>(depth, ctx.selectivity),
            true,
            false,
        );
    }
}

/// Evaluates an endgame NonPV leaf at `depth <= ctx.abdada.leaf_depth`.
#[inline(always)]
pub(in crate::search) fn evaluate_shallow(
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
            ctx.mark_if_selective(tt_data.selectivity());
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

win_sysv64_fn! {
    /// Searches with a null window using the endgame cache
    /// (`DEPTH_TO_SHALLOW_SEARCH + 1..=MAX_NWS_EMPTIES` empties).
    ///
    /// `moves` must be the legal moves of `board` and `empties` its empty squares.
    pub(super) fn null_window_search<C: StopCheck>(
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
    use crate::probcut::Selectivity;
    use crate::search::endgame::pvs;
    use crate::search::root_move::RootMoves;
    use crate::search::threading::ThreadPool;
    use crate::transposition_table::TranspositionTable;

    struct AlwaysStop;

    impl StopCheck for AlwaysStop {
        fn should_stop(&self) -> bool {
            true
        }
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
            let result = pool
                .main()
                .with_caches(|t| evaluate_shallow(&mut ctx, &board, 1, alpha, beta, t));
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
                    let score = pvs::search::<NonPV>(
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
}
