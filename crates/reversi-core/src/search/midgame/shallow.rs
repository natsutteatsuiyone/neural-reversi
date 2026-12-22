//! Leaf evaluation and searches of up to three plies.

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::constants::INITIAL_EMPTY_COUNT;
use crate::flip;
use crate::move_list::MoveList;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::node_type::NonPV;
use crate::square::Square;
use crate::transposition_table::Bound;

/// Square-value tiers (18, 16, ..., 0) used to search depth-1 moves from strongest to weakest.
const DEPTH1_MOVE_ORDER_MASKS: [Bitboard; 10] = [
    Bitboard::new(0x8100_0000_0000_0081),
    Bitboard::new(0x2400_8100_0081_0024),
    Bitboard::new(0x0000_2400_0024_0000),
    Bitboard::new(0x1800_0081_8100_0018),
    Bitboard::new(0x0000_1824_2418_0000),
    Bitboard::new(0x0018_0042_4200_1800),
    Bitboard::new(0x0024_4200_0042_2400),
    Bitboard::new(0x4281_0000_0000_8142),
    Bitboard::new(0x0042_0000_0000_4200),
    Bitboard::new(0x0000_0018_1800_0000),
];

/// 3-tier move-order partition for bounded depth-1 small-network ordering:
/// corners first, then non-C/X squares, then C/X squares last.
const DEPTH1_SMALL_TIERS: [Bitboard; 3] = [
    Bitboard::new(0x8100_0000_0000_0081),
    Bitboard::new(0x3c3c_ffff_ffff_3c3c),
    Bitboard::new(0x42c3_0000_0000_c342),
];

/// Searches positions at depth 2 or 3 for the midgame search, with the
/// transposition table.
pub(in crate::search) fn evaluate_shallow_with_tt(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    mut alpha: Score,
    beta: Score,
) -> Score {
    debug_assert!(depth == 2 || depth == 3);

    let Some(moves) = board.legal_moves().non_empty() else {
        let next = board.switch_players();
        if next.has_legal_moves() {
            ctx.update_pass();
            let score = -evaluate_shallow_with_tt(ctx, &next, depth, -beta, -alpha);
            ctx.undo_pass();
            return score;
        } else {
            return board.terminal_score(ctx.n_empties);
        }
    };

    let org_alpha = alpha;
    let tt_probe_result = ctx.tt.probe(board, board.hash());
    let tt_move = tt_probe_result.best_move();

    if let Some(tt_data) = tt_probe_result.data()
        && tt_data.can_cut(beta, depth, Selectivity::None, false)
    {
        return tt_data.score();
    }

    let mut move_list = MoveList::with_at_least_one_move(board, moves);
    if move_list.wipeout_move().is_some() {
        return Score::MAX;
    }

    if depth == 3 {
        // The TT move is searched first and probed immediately; remaining
        // children are probed after intervening depth-2 NN evaluations, so
        // keep them in L2 to avoid evicting L1D lines.
        for mv in move_list.iter() {
            let next = board.make_move_with_flipped(mv.flipped, mv.sq);
            if Some(mv.sq) == tt_move {
                ctx.tt.prefetch(next.hash());
            } else {
                ctx.tt.prefetch_l2(next.hash());
            }
        }
    }
    if move_list.count() >= 2 {
        move_list.evaluate_moves_fast(ctx, board, tt_move);
    }

    let mut best_score = -Score::INF;
    let mut best_move = None;
    for mv in move_list.best_first_iter() {
        let next = board.make_move_with_flipped(mv.flipped, mv.sq);

        ctx.update(mv.sq, mv.flipped);
        let score = if depth == 2 {
            -evaluate_depth1(ctx, &next, -beta, -alpha)
        } else {
            -evaluate_shallow_with_tt(ctx, &next, depth - 1, -beta, -alpha)
        };
        ctx.undo();

        if score >= beta {
            best_score = score;
            best_move = Some(mv.sq);
            break;
        }
        best_score = best_score.max(score);
        if score > alpha {
            best_move = Some(mv.sq);
            alpha = score;
        }
    }

    ctx.tt.store(
        tt_probe_result.slot(),
        board,
        best_score,
        Bound::classify::<NonPV>(best_score, org_alpha, beta),
        depth,
        best_move,
        Selectivity::None,
        false,
        tt_probe_result.data().is_some_and(|data| data.is_pv()),
    );

    best_score
}

/// Searches positions at depth 2 with a specialized alpha-beta routine.
pub fn evaluate_depth2(
    ctx: &mut SearchContext,
    board: &Board,
    mut alpha: Score,
    beta: Score,
) -> Score {
    let Some(moves) = board.legal_moves().non_empty() else {
        let next = board.switch_players();
        if next.has_legal_moves() {
            ctx.update_pass();
            let score = -evaluate_depth2(ctx, &next, -beta, -alpha);
            ctx.undo_pass();
            return score;
        } else {
            return board.terminal_score(ctx.n_empties);
        }
    };

    let mut move_list = MoveList::with_at_least_one_move(board, moves);
    if move_list.wipeout_move().is_some() {
        return Score::MAX;
    }
    if move_list.count() >= 2 {
        move_list.evaluate_moves_fast(ctx, board, None);
    }

    let mut best_score = -Score::INF;
    for mv in move_list.best_first_iter() {
        let next = board.make_move_with_flipped(mv.flipped, mv.sq);

        ctx.update(mv.sq, mv.flipped);
        let score = -evaluate_depth1(ctx, &next, -beta, -alpha);
        ctx.undo();

        if score >= beta {
            best_score = score;
            break;
        }
        best_score = best_score.max(score);
        alpha = alpha.max(score);
    }

    best_score
}

/// Searches positions at depth 1 with a specialized alpha-beta routine.
pub fn evaluate_depth1(ctx: &mut SearchContext, board: &Board, alpha: Score, beta: Score) -> Score {
    let moves = board.legal_moves();
    if moves.is_empty() {
        let next = board.switch_players();
        if next.has_legal_moves() {
            ctx.update_pass();
            let score = -evaluate_depth1(ctx, &next, -beta, -alpha);
            ctx.undo_pass();
            return score;
        } else {
            return board.terminal_score(ctx.n_empties);
        }
    }

    let mut best_score = -Score::INF;

    for &mask in &DEPTH1_MOVE_ORDER_MASKS {
        for sq in (moves & mask).iter() {
            let flipped = flip::flip(sq, board.player(), board.opponent());
            if flipped == board.opponent() {
                return Score::MAX;
            }
            let next = board.make_move_with_flipped(flipped, sq);

            let score = -evaluate_child(ctx, &next, sq, flipped);

            if score >= beta {
                return score;
            }
            best_score = best_score.max(score);
        }
    }

    best_score
}

/// Searches positions at depth 1 with the small network, for move ordering.
///
/// The small network must cover the child ply. A score of at least `beta` is
/// returned at once.
///
/// When `beta == Score::INF`, all legal moves must be scored regardless of
/// order, so a single pass over `moves` avoids the tier masks.
#[inline]
pub(in crate::search) fn evaluate_depth1_small(
    ctx: &mut SearchContext,
    board: &Board,
    beta: Score,
) -> Score {
    let moves = board.legal_moves();
    if moves.is_empty() {
        let next = board.switch_players();
        if next.has_legal_moves() {
            ctx.update_pass();
            let score = -evaluate_depth1_small(ctx, &next, Score::INF);
            ctx.undo_pass();
            return score;
        }
        return board.terminal_score(ctx.n_empties);
    }

    let mut best_score = -Score::INF;
    let player = board.player();
    let opponent = board.opponent();
    if beta < Score::INF {
        for &mask in &DEPTH1_SMALL_TIERS {
            for sq in (moves & mask).iter() {
                let flipped = flip::flip(sq, player, opponent);
                if flipped == opponent {
                    return Score::MAX;
                }
                let score = -ctx.evaluate_child_small(sq, flipped);
                if score >= beta {
                    return score;
                }
                best_score = best_score.max(score);
            }
        }
    } else {
        for sq in moves.iter() {
            let flipped = flip::flip(sq, player, opponent);
            if flipped == opponent {
                return Score::MAX;
            }
            let score = -ctx.evaluate_child_small(sq, flipped);
            best_score = best_score.max(score);
        }
    }
    best_score
}

/// Evaluates the child position `next` after `(sq, flipped)` without mutating
/// `ctx.pattern_features` or board-side state.
#[inline(always)]
fn evaluate_child(ctx: &mut SearchContext, next: &Board, sq: Square, flipped: Bitboard) -> Score {
    let child_ply = ctx.ply() + 1;
    if child_ply == INITIAL_EMPTY_COUNT {
        ctx.increment_nodes();
        return next.full_board_score();
    }

    if ctx.eval_mode.uses_main_network(child_ply) {
        ctx.evaluate_child_main(next, sq, flipped)
    } else {
        ctx.evaluate_child_small(sq, flipped)
    }
}

/// Evaluates a leaf node position using the neural network.
///
/// Selects the network via
/// [`EvalMode::uses_main_network`](crate::eval::EvalMode::uses_main_network);
/// only main-network evaluations go through the eval cache and the search's
/// corrections.
#[inline(always)]
pub fn evaluate(ctx: &SearchContext, board: &Board) -> Score {
    if ctx.ply() == INITIAL_EMPTY_COUNT {
        return board.full_board_score();
    }

    if ctx.eval_mode.uses_main_network(ctx.ply()) {
        ctx.evaluate_main_with_key(board, board.hash())
    } else {
        ctx.eval.evaluate_small(ctx.pattern_feature(), ctx.ply())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use crate::eval::{Eval, EvalMode};
    use crate::search::root_move::RootMoves;
    use crate::transposition_table::TranspositionTable;

    #[test]
    fn depth1_move_order_masks_partition_the_board() {
        let mut covered = 0;
        for &mask in &DEPTH1_MOVE_ORDER_MASKS {
            let mask = mask.bits();
            assert_eq!(covered & mask, 0, "depth-1 move-order masks overlap");
            covered |= mask;
        }
        assert_eq!(
            covered,
            u64::MAX,
            "depth-1 move-order masks do not cover the board"
        );
    }

    #[test]
    fn shallow_verification_matches_exhaustive_thresholds() {
        fn exhaustive(ctx: &mut SearchContext<'_>, board: &Board, depth: Depth) -> Score {
            if depth == 0 {
                return evaluate(ctx, board);
            }
            let moves = board.legal_moves();
            if moves.is_empty() {
                let next = board.switch_players();
                if !next.has_legal_moves() {
                    return board.terminal_score(ctx.n_empties);
                }
                ctx.update_pass();
                let score = -exhaustive(ctx, &next, depth);
                ctx.undo_pass();
                return score;
            }
            moves
                .iter()
                .map(|square| {
                    let flipped = flip::flip(square, board.player(), board.opponent());
                    if flipped == board.opponent() {
                        return Score::MAX;
                    }
                    let next = board.make_move_with_flipped(flipped, square);
                    ctx.update(square, flipped);
                    let score = -exhaustive(ctx, &next, depth - 1);
                    ctx.undo();
                    score
                })
                .max()
                .unwrap()
        }

        let forced_pass = Board::from_bitboards(0xfffe, !0xffff);
        let wipeout = Board::from_bitboards(
            Square::E4.bitboard() | Square::D5.bitboard(),
            Square::D4.bitboard() | Square::C4.bitboard(),
        );
        let terminal = wipeout.make_move(Square::B4);
        assert!(!forced_pass.has_legal_moves() && forced_pass.switch_players().has_legal_moves());
        assert!(MoveList::new(&wipeout).wipeout_move().is_some());
        assert!(terminal.is_game_over());

        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        for board in [
            Board::new(),
            Board::new().make_move(Square::D3),
            forced_pass,
            wipeout,
            terminal,
        ] {
            let roots = RootMoves::new(&board);
            let mut ctx = SearchContext::new(&board, Selectivity::None, roots, &tt, &eval);
            let side = ctx.side_to_move;
            for (depth, verify) in [
                (
                    1,
                    evaluate_depth1 as fn(&mut SearchContext<'_>, &Board, Score, Score) -> Score,
                ),
                (2, evaluate_depth2),
            ] {
                let exact = exhaustive(&mut ctx, &board, depth);
                assert_eq!(verify(&mut ctx, &board, -Score::INF, Score::INF), exact);
                for beta in [exact, exact + 1] {
                    let result = verify(&mut ctx, &board, beta - 1, beta);
                    assert_eq!(result >= beta, exact >= beta);
                }
                assert_eq!(ctx.n_empties, board.empty_count());
                assert!(ctx.side_to_move == side);
            }
        }
    }

    #[test]
    fn depth1_small_matches_full_window_depth1() {
        let tt = TranspositionTable::new(1);
        let eval = Eval::shared_for_tests();

        // One move that wipes the opponent out, then the same position from
        // the side that has to pass first.
        let wipeout = Board::from_bitboards(0x0000_FFFF_FFFF_0001, 0x2);
        let mut boards = vec![wipeout, wipeout.switch_players()];

        let mut rng = StdRng::seed_from_u64(0x5eed);
        for _ in 0..200 {
            let mut board = Board::new();
            loop {
                let moves = board.legal_moves();
                let passed = board.switch_players();
                if moves.is_empty() && !passed.has_legal_moves() {
                    break;
                }
                let child_ply = INITIAL_EMPTY_COUNT - board.empty_count() as usize + 1;
                if !EvalMode::Small.uses_main_network(child_ply) {
                    boards.push(board);
                }
                board = if moves.is_empty() {
                    passed
                } else {
                    let nth = rng.random_range(0..moves.count()) as usize;
                    board.make_move(moves.iter().nth(nth).unwrap())
                };
            }
        }

        for board in boards {
            let small_ctx = || {
                let roots = RootMoves::new(&board);
                let mut ctx = SearchContext::new(&board, Selectivity::None, roots, &tt, &eval);
                ctx.eval_mode = EvalMode::Small;
                ctx
            };
            let mut reference = small_ctx();
            let expected = evaluate_depth1(&mut reference, &board, -Score::INF, Score::INF);
            let mut ctx = small_ctx();
            assert_eq!(
                evaluate_depth1_small(&mut ctx, &board, Score::INF),
                expected
            );
            assert_eq!(ctx.n_nodes, reference.n_nodes);
        }
    }
}
