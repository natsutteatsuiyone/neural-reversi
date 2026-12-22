//! Midgame move ordering.

use crate::board::Board;
use crate::constants::INITIAL_EMPTY_COUNT;
use crate::move_list::{MoveList, TT_MOVE_VALUE};
use crate::score::Score;
use crate::search::context::SearchContext;
use crate::search::midgame::shallow;
use crate::square::Square;

use super::NodeFrame;
use super::lmr::LMR_MIN_DEPTH;

/// Penalty per unit of the opponent's corner-weighted mobility in midgame
/// search ordering (1/4 disc). LMR reads the penalized value, so moves that
/// leave the opponent many replies are also reduced more.
const MOBILITY_SCALE_MIDGAME: i32 = Score::SCALE / 4;

/// Penalty per unit of the opponent's corner-weighted potential mobility in
/// midgame search ordering (1/8 disc). Read by LMR like the mobility penalty.
const POTENTIAL_MOBILITY_SCALE_MIDGAME: i32 = Score::SCALE / 8;

/// Assigns midgame ordering values.
pub(super) fn evaluate_moves(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
) {
    let NodeFrame { board, depth, .. } = frame;

    // LMR reads `Move::value` as a score, so the fast path must stay
    // strictly below the depth at which reductions start.
    if depth < LMR_MIN_DEPTH {
        move_list.evaluate_moves_fast(ctx, board, tt_move);
        return;
    }

    let sort_depth: i32 = match depth {
        0..=15 => 0,
        16..=25 => 1,
        _ => 2,
    };

    // Depth-0 shallow scoring probes the eval cache for `next` itself
    // (deeper sort searches evaluate grandchildren instead). The PVS
    // caller orders moves only with at least two remaining candidates,
    // so the child ply still has an entry in the main network.
    let child_ply = ctx.ply() + 1;
    let use_cached_child_eval = sort_depth == 0 && ctx.eval_mode.uses_main_network(child_ply);
    let use_small_child_eval =
        sort_depth == 0 && !use_cached_child_eval && child_ply < INITIAL_EMPTY_COUNT;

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
                let score = shallow_search_score(ctx, &next, sort_depth).value();
                ctx.undo();
                score
            };

            let (moves, potential) = next.legal_moves_and_potential();
            mv.value -= moves.corner_weighted_count() as i32 * MOBILITY_SCALE_MIDGAME;
            mv.value -= potential.corner_weighted_count() as i32 * POTENTIAL_MOBILITY_SCALE_MIDGAME;
        }
    }
}

/// Evaluates a position using a shallow search at the specified depth.
#[inline(always)]
fn shallow_search_score(ctx: &mut SearchContext, next: &Board, sort_depth: i32) -> Score {
    match sort_depth {
        0 => -shallow::evaluate(ctx, next),
        1 => {
            let leaf_ply = ctx.ply() + 1;
            if leaf_ply < INITIAL_EMPTY_COUNT && !ctx.eval_mode.uses_main_network(leaf_ply) {
                -shallow::evaluate_depth1_small(ctx, next, Score::INF)
            } else {
                -shallow::evaluate_depth1(ctx, next, -Score::INF, Score::INF)
            }
        }
        2 => -shallow::evaluate_depth2(ctx, next, -Score::INF, Score::INF),
        _ => unreachable!(),
    }
}
