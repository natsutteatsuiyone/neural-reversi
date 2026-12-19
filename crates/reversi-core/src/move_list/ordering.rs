//! Move evaluation and ordering.

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::constants::INITIAL_EMPTY_COUNT;
use crate::flip;
use crate::legal_moves::LegalMoves;
use crate::score::{DiscScore, Score};
use crate::search::Depth;
use crate::search::LMR_MIN_DEPTH;
use crate::search::context::SearchContext;
use crate::search::midgame;
use crate::search::node_type::NodeType;
use crate::search::strategy::SearchStrategy;
use crate::square::Square;

use super::{Move, MoveList};

/// Value assigned to moves suggested by the transposition table.
///
/// Must be the highest ordering value so that callers relying on `tt_move`
/// landing at index 0 after [`MoveList::sort`] remain correct.
const TT_MOVE_VALUE: i32 = 1 << 30;

/// Positional value of each square in the fast ordering.
///
/// Reference: <https://github.com/abulmo/edax-reversi/blob/14f048c05ddfa385b6bf954a9c2905bbe677e9d3/src/move.c#L30>
#[rustfmt::skip]
const SQUARE_VALUE: [i32; 64] = [
    18,  4, 16, 12, 12, 16,  4, 18,
     4,  2,  6,  8,  8,  6,  2,  4,
    16,  6, 14, 10, 10, 14,  6, 16,
    12,  8, 10,  0,  0, 10,  8, 12,
    12,  8, 10,  0,  0, 10,  8, 12,
    16,  6, 14, 10, 10, 14,  6, 16,
     4,  2,  6,  8,  8,  6,  2,  4,
    18,  4, 16, 12, 12, 16,  4, 18,
];

const SQUARE_VALUE_WEIGHT: i32 = 128;
const CORNER_STABILITY_WEIGHT: i32 = 2048;
const MOBILITY_WEIGHT: i32 = 16384;

/// Corner-stability bonus weight for shallow-search endgame ordering
/// (one disc-difference per stable corner-region disc).
const CORNER_STABILITY_WEIGHT_SEARCH: i32 = Score::SCALE;

/// Penalty per unit of the opponent's corner-weighted mobility in midgame
/// search ordering (1/4 disc). LMR reads the penalized value, so moves that
/// leave the opponent many replies are also reduced more.
const MOBILITY_SCALE_MIDGAME: i32 = Score::SCALE / 4;

/// Penalty per unit of the opponent's corner-weighted potential mobility in
/// midgame search ordering (1/8 disc). Read by LMR like the mobility penalty.
const POTENTIAL_MOBILITY_SCALE_MIDGAME: i32 = Score::SCALE / 8;

impl MoveList {
    /// Evaluates all moves and assigns ordering values.
    pub(crate) fn evaluate_moves<NT: NodeType, SS: SearchStrategy>(
        &mut self,
        ctx: &mut SearchContext,
        board: &Board,
        depth: Depth,
        tt_move: Option<Square>,
        alpha: Score,
        cut_node: bool,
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

        // Midgame LMR reads `Move::value` as a score, so the fast path must stay
        // strictly below the depth at which reductions start.
        let use_fast = if SS::IS_ENDGAME {
            depth < ENDGAME_MIN_SORT_DEPTH[ctx.n_empties as usize]
        } else {
            depth < LMR_MIN_DEPTH
        };

        if use_fast {
            self.evaluate_moves_fast(ctx, board, tt_move);
            return;
        }

        self.evaluate_moves_by_search::<NT, SS>(ctx, board, depth, tt_move, alpha, cut_node);
    }

    /// Assigns ordering values using shallow search and mobility heuristics.
    fn evaluate_moves_by_search<NT: NodeType, SS: SearchStrategy>(
        &mut self,
        ctx: &mut SearchContext,
        board: &Board,
        depth: Depth,
        tt_move: Option<Square>,
        alpha: Score,
        cut_node: bool,
    ) {
        const SKIP_MARGIN: Score = Score::from_disc_diff(DiscScore::new(10));
        const SHALLOW_CUT_MARGIN: Score = Score::from_disc_diff(DiscScore::new(6));
        const MOBILITY_SCALE_SEARCH_SELECTIVE: i32 = Score::SCALE * 10 / 8;
        const MOBILITY_SCALE_SEARCH_EXACT: i32 = Score::SCALE * 20 / 8;
        const MOBILITY_SCALE_SEARCH_EXACT_STATIC: i32 = Score::SCALE * 25 / 8;
        const POTENTIAL_MOBILITY_SCALE_SEARCH: i32 = Score::SCALE;
        const BELOW_ALPHA_SHORTFALL_MULTIPLIER: i32 = 2;

        let sort_depth: i32 = if SS::IS_ENDGAME {
            match depth {
                0..=19 => 0,
                _ => 1,
            }
        } else {
            match depth {
                0..=15 => 0,
                16..=25 => 1,
                _ => 2,
            }
        };

        // All-nodes search every move regardless of order, so shallow-search ordering
        // doesn't pay off - cheap mobility ordering suffices. In a non-cut non-PV
        // context, the caller has already tried the TT move without producing a
        // beta-cut, which is a strong All-node signal; otherwise fall back to a
        // static-eval margin check.
        let skip_search_ordering = SS::IS_ENDGAME
            && !NT::PV_NODE
            && !cut_node
            && (tt_move.is_some() || midgame::evaluate(ctx, board) + SKIP_MARGIN < alpha);

        let mobility_scale = if !SS::IS_ENDGAME {
            MOBILITY_SCALE_MIDGAME
        } else if ctx.selectivity.is_enabled() {
            MOBILITY_SCALE_SEARCH_SELECTIVE
        } else if sort_depth == 0 {
            MOBILITY_SCALE_SEARCH_EXACT_STATIC
        } else {
            MOBILITY_SCALE_SEARCH_EXACT
        };
        let potential_mobility_scale = if SS::IS_ENDGAME {
            POTENTIAL_MOBILITY_SCALE_SEARCH
        } else {
            POTENTIAL_MOBILITY_SCALE_MIDGAME
        };

        if skip_search_ordering {
            for mv in self.iter_mut() {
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
        let opp_beta = if SS::IS_ENDGAME && !NT::PV_NODE {
            Score::from_raw(((-alpha.value()) + SHALLOW_CUT_MARGIN.value()).min(Score::INF.value()))
        } else {
            Score::INF
        };

        // Wipeout moves are filtered out by callers via `wipeout_move()` before
        // reaching this loop, so `mv.flipped == board.opponent()` cannot occur here.
        for mv in self.iter_mut() {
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

                if SS::IS_ENDGAME {
                    if !NT::PV_NODE && mv.value < alpha.value() {
                        mv.value -= (alpha.value() - mv.value) * BELOW_ALPHA_SHORTFALL_MULTIPLIER;
                    }
                    mv.value +=
                        next.opponent().corner_stability() as i32 * CORNER_STABILITY_WEIGHT_SEARCH;
                }
                let (moves, potential) = next.legal_moves_and_potential();
                mv.value -= moves.corner_weighted_count() as i32 * mobility_scale;
                mv.value -= potential.corner_weighted_count() as i32 * potential_mobility_scale;
            }
        }
    }

    /// Evaluates moves using fast heuristics for move ordering.
    pub fn evaluate_moves_fast(
        &mut self,
        ctx: &mut SearchContext,
        board: &Board,
        tt_move: Option<Square>,
    ) {
        // Wipeout moves are filtered out by callers via `wipeout_move()` before
        // reaching this loop, so `mv.flipped == board.opponent()` cannot occur here.
        let Some(tt_move) = tt_move else {
            for mv in self.iter_mut() {
                mv.value = evaluate_fast_value(ctx, board, *mv);
            }
            return;
        };

        for mv in self.iter_mut() {
            mv.value = if mv.sq == tt_move {
                TT_MOVE_VALUE
            } else {
                evaluate_fast_value(ctx, board, *mv)
            };
        }
    }

    /// Sorts all moves in descending order of their evaluation values.
    #[inline]
    pub fn sort(&mut self) {
        self.moves.sort_by_key_desc(|mv| mv.value);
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
    match sort_depth {
        0 => -midgame::evaluate(ctx, next),
        1 => {
            let leaf_ply = ctx.ply() + 1;
            if leaf_ply < INITIAL_EMPTY_COUNT && !ctx.eval_mode.uses_main_network(leaf_ply) {
                -evaluate_depth1_small_bounded(ctx, next, opp_beta)
            } else {
                -midgame::evaluate_depth1(ctx, next, -Score::INF, opp_beta)
            }
        }
        2 => -midgame::evaluate_depth2(ctx, next, -Score::INF, opp_beta),
        _ => unreachable!(),
    }
}

/// 3-tier move-order partition for bounded depth-1 small-network ordering:
/// corners first, then non-C/X squares, then C/X squares last.
const DEPTH1_SMALL_TIERS: [Bitboard; 3] = [
    Bitboard::new(0x8100_0000_0000_0081),
    Bitboard::new(0x3c3c_ffff_ffff_3c3c),
    Bitboard::new(0x42c3_0000_0000_c342),
];

/// Full-window depth-1 evaluation for small-network endgame move ordering.
#[cfg(test)]
#[inline]
pub(crate) fn evaluate_depth1_small(ctx: &mut SearchContext, board: &Board) -> Score {
    evaluate_depth1_small_bounded(ctx, board, Score::INF)
}

/// Depth-1 evaluation for small-network endgame move ordering with an optional
/// upper cutoff `beta`.
///
/// When `beta == Score::INF`, all legal moves must be scored regardless of
/// order, so a single pass over `moves` avoids the tier masks.
#[inline]
fn evaluate_depth1_small_bounded(ctx: &mut SearchContext, board: &Board, beta: Score) -> Score {
    let moves = board.legal_moves();
    if moves.is_empty() {
        let next = board.switch_players();
        if next.has_legal_moves() {
            ctx.update_pass();
            let score = -evaluate_depth1_small_bounded(ctx, &next, Score::INF);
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

#[inline(always)]
fn evaluate_fast_value(ctx: &mut SearchContext, board: &Board, mv: Move) -> i32 {
    ctx.increment_nodes();
    let next = board.make_move_with_flipped(mv.flipped, mv.sq);
    fast_move_value(mv.sq, &next, next.legal_moves())
}

/// Returns the [`MoveList::evaluate_moves_fast`] value of the move to `sq`.
///
/// `next` is the position after the move and `next_moves` its legal moves.
#[inline(always)]
pub(crate) fn fast_move_value(sq: Square, next: &Board, next_moves: LegalMoves) -> i32 {
    let corner_stability = next.opponent().corner_stability() as i32;
    let weighted_mobility = next_moves.corner_weighted_count() as i32;
    // SAFETY: `sq.index() < 64`.
    let square_value = unsafe { SQUARE_VALUE.get_unchecked(sq.index()) };

    // The 36 shifts every fast value alike, so it does not affect the order.
    square_value * SQUARE_VALUE_WEIGHT
        + corner_stability * CORNER_STABILITY_WEIGHT
        + (36 - weighted_mobility) * MOBILITY_WEIGHT
}
