//! Enhanced transposition cutoff (ETC) of midgame nodes.

use crate::move_list::MoveList;
use crate::score::Score;
use crate::search::context::SearchContext;
use crate::transposition_table::{Bound, TTSlot};

use super::NodeFrame;

/// Probes the TT for every child of a node before any child is searched.
///
/// Returns the first score above `alpha` that a sufficiently deep and
/// selective child entry proves, after storing it as a lower bound at the
/// parent.
pub(super) fn enhanced_transposition_cutoff(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &MoveList,
    alpha: Score,
    tt_slot: TTSlot<'_>,
    tt_pv: bool,
) -> Option<Score> {
    let etc_depth = frame.depth - 1;

    for mv in move_list.iter() {
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        ctx.increment_nodes();
        let Some(tt_data) = ctx.tt.lookup(&next, next.hash()) else {
            continue;
        };
        if tt_data.depth() < etc_depth || tt_data.selectivity() < ctx.selectivity {
            continue;
        }

        let score = -tt_data.score();
        if matches!(tt_data.bound(), Bound::Exact | Bound::Upper) && score > alpha {
            ctx.tt.store(
                tt_slot,
                frame.board,
                score,
                Bound::Lower,
                frame.depth,
                Some(mv.sq),
                ctx.selectivity,
                false,
                tt_pv,
            );
            return Some(score);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::eval::Eval;
    use crate::probcut::Selectivity;

    #[test]
    fn enhanced_cutoff_stores_the_first_child_bound_that_beats_alpha() {
        use crate::search::root_move::RootMoves;
        use crate::transposition_table::TranspositionTable;

        let board = Board::new();
        let moves = MoveList::new(&board);
        let children = [
            (Bound::Lower, -6),
            (Bound::Exact, 2),
            (Bound::Upper, 1),
            (Bound::Exact, -3),
        ];
        assert_eq!(moves.count(), children.len());
        let tt = TranspositionTable::new(1);
        let depth = 7;
        for (mv, (bound, raw)) in moves.iter().zip(children) {
            let child = board.make_move_with_flipped(mv.flipped, mv.sq);
            let slot = tt.probe(&child, child.hash()).slot();
            tt.store(
                slot,
                &child,
                Score::from_raw(raw),
                bound,
                depth - 1,
                None,
                Selectivity::None,
                false,
                false,
            );
        }

        let root_moves = RootMoves::new(&board);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let parent = tt.probe(&board, board.hash()).slot();
        let frame = NodeFrame {
            board: &board,
            depth,
            beta: Score::from_raw(-1),
            cut_node: false,
        };
        let score = enhanced_transposition_cutoff(
            &mut ctx,
            frame,
            &moves,
            Score::from_raw(-2),
            parent,
            false,
        );
        assert_eq!(score, Some(Score::from_raw(-1)));
        let stored = tt.lookup(&board, board.hash()).unwrap();
        assert_eq!(stored.bound(), Bound::Lower);
        assert_eq!(Some(stored.score()), score);
        assert_eq!(stored.best_move(), Some(moves[2].sq));
    }
}
