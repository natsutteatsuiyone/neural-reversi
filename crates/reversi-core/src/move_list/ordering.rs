//! Fast move evaluation and sorting.

use crate::board::Board;
use crate::legal_moves::LegalMoves;
use crate::search::context::SearchContext;
use crate::square::Square;

use super::{Move, MoveList};

/// Value assigned to moves suggested by the transposition table.
///
/// Must be the highest ordering value so that callers relying on `tt_move`
/// landing at index 0 after [`MoveList::sort`] remain correct.
pub(crate) const TT_MOVE_VALUE: i32 = 1 << 30;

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

impl MoveList {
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
