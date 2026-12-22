//! Endgame move ordering.

use crate::board::Board;
use crate::constants::INITIAL_EMPTY_COUNT;
use crate::move_list::{Move, MoveList, TT_MOVE_VALUE};
use crate::score::{DiscScore, Score};
use crate::search::context::SearchContext;
use crate::search::midgame::shallow;
use crate::search::node_type::NodeType;
use crate::square::Square;

use super::NodeFrame;

/// Corner-stability bonus weight for shallow-search endgame ordering
/// (one disc-difference per stable corner-region disc).
const CORNER_STABILITY_WEIGHT_SEARCH: i32 = Score::SCALE;

/// Orders the moves left after the one searched first, if any.
#[inline(always)]
pub(super) fn order_remaining_moves<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
    alpha: Score,
    move_count: usize,
    lazy_order: bool,
) {
    let n_moves = move_list.count();
    if n_moves - move_count > 1 {
        evaluate_moves::<NT>(ctx, frame, move_list, tt_move, alpha);
        if !lazy_order {
            move_list.sort();
        } else if move_count != 0
            && let Some(tt_move) = tt_move
            && let Some(tt_idx) = move_list.iter().position(|mv| mv.sq == tt_move)
        {
            move_list.swap_moves(0, tt_idx);
        }
    } else if n_moves == 2 && Some(move_list[0].sq) != tt_move {
        move_list.swap_moves(0, 1);
    }
    debug_assert!(move_count == 0 || tt_move.is_none() || Some(move_list[0].sq) == tt_move);
}

/// Swaps the highest-valued move in `idx..` into `idx` and returns it.
#[inline(always)]
pub(super) fn select_best_move(move_list: &mut MoveList, idx: usize) -> Move {
    let n_moves = move_list.count();
    let mut max_idx = idx;
    let mut max_value = move_list[idx].value;
    for j in idx + 1..n_moves {
        let value = move_list[j].value;
        if value > max_value {
            max_idx = j;
            max_value = value;
        }
    }
    if max_idx != idx {
        move_list.swap_moves(idx, max_idx);
    }
    move_list[idx]
}

/// Assigns endgame ordering values.
fn evaluate_moves<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
    alpha: Score,
) {
    // For a full-depth search (`depth` equal to the empty count) the
    // comparison below crosses at 14 empties: 13 or fewer take the fast path.
    #[rustfmt::skip]
    const ENDGAME_MIN_SORT_DEPTH: [u32; 64] = [
        19, 18, 18, 18, 17, 17, 17, 16,  // 0-7 empty squares
        16, 16, 15, 15, 15, 14, 14, 14,  // 8-15 empty squares
        13, 13, 13, 12, 12, 12, 11, 11,  // 16-23 empty squares
        11, 10, 10, 10, 9,  9,  9,  9,   // 24-31 empty squares
        9,  9,  9,  9,  9,  9,  9,  9,   // 32-39 empty squares
        9,  9,  9,  9,  9,  9,  9,  9,   // 40-47 empty squares
        9,  9,  9,  9,  9,  9,  9,  9,   // 48-55 empty squares
        9,  9,  9,  9,  9,  9,  9,  9    // 56-63 empty squares
    ];

    if frame.depth < ENDGAME_MIN_SORT_DEPTH[ctx.n_empties as usize] {
        move_list.evaluate_moves_fast(ctx, frame.board, tt_move);
        return;
    }

    evaluate_moves_by_search::<NT>(ctx, frame, move_list, tt_move, alpha);
}

/// Assigns endgame ordering values using shallow search and mobility heuristics.
fn evaluate_moves_by_search<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
    alpha: Score,
) {
    const SKIP_MARGIN: Score = Score::from_disc_diff(DiscScore::new(10));
    const SHALLOW_CUT_MARGIN: Score = Score::from_disc_diff(DiscScore::new(6));
    const MOBILITY_SCALE_SEARCH_SELECTIVE: i32 = Score::SCALE * 10 / 8;
    const MOBILITY_SCALE_SEARCH_EXACT: i32 = Score::SCALE * 20 / 8;
    const MOBILITY_SCALE_SEARCH_EXACT_STATIC: i32 = Score::SCALE * 25 / 8;
    const POTENTIAL_MOBILITY_SCALE_SEARCH: i32 = Score::SCALE;
    const BELOW_ALPHA_SHORTFALL_MULTIPLIER: i32 = 2;

    let NodeFrame {
        board,
        depth,
        cut_node,
        ..
    } = frame;

    let sort_depth: i32 = match depth {
        0..=19 => 0,
        _ => 1,
    };

    // All-nodes search every move regardless of order, so shallow-search ordering
    // doesn't pay off - cheap mobility ordering suffices. In a non-cut non-PV
    // context, the caller has already tried the TT move without producing a
    // beta-cut, which is a strong All-node signal; otherwise fall back to a
    // static-eval margin check.
    let skip_search_ordering = !NT::PV_NODE
        && !cut_node
        && (tt_move.is_some() || shallow::evaluate(ctx, board) + SKIP_MARGIN < alpha);

    let mobility_scale = if ctx.selectivity.is_enabled() {
        MOBILITY_SCALE_SEARCH_SELECTIVE
    } else if sort_depth == 0 {
        MOBILITY_SCALE_SEARCH_EXACT_STATIC
    } else {
        MOBILITY_SCALE_SEARCH_EXACT
    };

    if skip_search_ordering {
        for mv in move_list.iter_mut() {
            if Some(mv.sq) == tt_move {
                mv.value = TT_MOVE_VALUE;
            } else {
                let next = board.make_move_with_flipped(mv.flipped, mv.sq);
                ctx.increment_nodes();
                mv.value = -(next.legal_moves().corner_weighted_count() as i32);
            }
        }
        return;
    }

    // Depth-0 shallow scoring probes the eval cache for `next` itself
    // (deeper sort searches evaluate grandchildren instead). The PVS
    // caller orders moves only with at least two remaining candidates,
    // so the child ply still has an entry in the main network.
    let child_ply = ctx.ply() + 1;
    let use_cached_child_eval = sort_depth == 0 && ctx.eval_mode.uses_main_network(child_ply);
    let use_small_child_eval =
        sort_depth == 0 && !use_cached_child_eval && child_ply < INITIAL_EMPTY_COUNT;
    let opp_beta = if NT::PV_NODE {
        Score::INF
    } else {
        Score::from_raw(((-alpha.value()) + SHALLOW_CUT_MARGIN.value()).min(Score::INF.value()))
    };

    // Wipeout moves are filtered out by callers via `wipeout_move()` before
    // reaching this loop, so `mv.flipped == board.opponent()` cannot occur here.
    for mv in move_list.iter_mut() {
        if Some(mv.sq) == tt_move {
            mv.value = TT_MOVE_VALUE;
        } else {
            let next = board.make_move_with_flipped(mv.flipped, mv.sq);
            mv.value = if use_small_child_eval {
                (-ctx.evaluate_child_small(mv.sq, mv.flipped)).value()
            } else if use_cached_child_eval {
                (-ctx.evaluate_child_main_prefetched(&next, mv.sq, mv.flipped)).value()
            } else {
                ctx.update(mv.sq, mv.flipped);
                let score = shallow_search_score(ctx, &next, sort_depth, opp_beta).value();
                ctx.undo();
                score
            };

            if !NT::PV_NODE && mv.value < alpha.value() {
                mv.value -= (alpha.value() - mv.value) * BELOW_ALPHA_SHORTFALL_MULTIPLIER;
            }
            mv.value += next.opponent().corner_stability() as i32 * CORNER_STABILITY_WEIGHT_SEARCH;
            let (moves, potential) = next.legal_moves_and_potential();
            mv.value -= moves.corner_weighted_count() as i32 * mobility_scale;
            mv.value -= potential.corner_weighted_count() as i32 * POTENTIAL_MOBILITY_SCALE_SEARCH;
        }
    }
}

/// Evaluates a position using a shallow search at the specified depth.
#[inline(always)]
fn shallow_search_score(
    ctx: &mut SearchContext,
    next: &Board,
    sort_depth: i32,
    opp_beta: Score,
) -> Score {
    if sort_depth == 0 {
        return -shallow::evaluate(ctx, next);
    }

    let leaf_ply = ctx.ply() + 1;
    if leaf_ply < INITIAL_EMPTY_COUNT && !ctx.eval_mode.uses_main_network(leaf_ply) {
        -shallow::evaluate_depth1_small(ctx, next, opp_beta)
    } else {
        -shallow::evaluate_depth1(ctx, next, -Score::INF, opp_beta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Eval;
    use crate::probcut::Selectivity;
    use crate::search::node_type::{NonPV, PV};
    use crate::search::root_move::RootMoves;
    use crate::transposition_table::TranspositionTable;

    #[test]
    fn endgame_non_pv_ordering_penalizes_below_alpha_and_keeps_tt_move_first() {
        let mut board = Board::new();
        while board.empty_count() > 16 {
            let legal = board.legal_moves();
            if legal.is_empty() {
                board = board.switch_players();
            } else {
                board = board.make_move(legal.iter().next().unwrap());
            }
        }
        let moves_ref = MoveList::new(&board);
        assert!(moves_ref.count() >= 2);
        let tt_sq = moves_ref[moves_ref.count() - 1].sq;
        let frame = NodeFrame {
            board: &board,
            tt_key: board.hash(),
            depth: board.empty_count(),
            beta: Score::MAX,
            cut_node: true,
        };

        let tt = TranspositionTable::new(1);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(
            &board,
            Selectivity::None,
            RootMoves::new(&board),
            &tt,
            &eval,
        );

        let mut pv_moves = moves_ref.clone();
        evaluate_moves::<PV>(&mut ctx, frame, &mut pv_moves, Some(tt_sq), Score::MAX);

        let mut non_pv_moves = moves_ref.clone();
        evaluate_moves::<NonPV>(&mut ctx, frame, &mut non_pv_moves, Some(tt_sq), Score::MAX);

        let mut penalized_any = false;
        for (pv, non_pv) in pv_moves.iter().zip(non_pv_moves.iter()) {
            assert_eq!(pv.sq, non_pv.sq);
            if pv.sq == tt_sq {
                assert_eq!(non_pv.value, pv.value);
            } else {
                assert!(non_pv.value < pv.value);
                penalized_any = true;
            }
        }
        assert!(penalized_any);

        non_pv_moves.sort();
        assert_eq!(non_pv_moves[0].sq, tt_sq);
    }
}
