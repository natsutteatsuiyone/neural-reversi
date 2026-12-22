//! Enhanced transposition cutoff (ETC) of endgame nodes.
//!
//! Probes the TT for every child of a node before any child is searched. A
//! probe that yields no cutoff still returns hints for the move loop.

use std::mem::MaybeUninit;

use crate::bitboard::Bitboard;
use crate::legal_moves::LegalMoves;
use crate::move_list::MoveList;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::context::SearchContext;
use crate::square::Square;
use crate::transposition_table::{Bound, TTSlot};

use super::{ChildPosition, NodeFrame};

#[derive(Clone, Copy)]
pub(super) struct EtcHints {
    /// Moves whose entries prove a score at or below alpha.
    pub(super) proven_fail_low: Bitboard,
    /// Highest score among the proven moves.
    pub(super) proven_best: Score,
    /// Best move that beat alpha at a lower selectivity.
    pub(super) prior_cut_move: Option<Square>,
}

pub(super) enum EtcOutcome {
    Cutoff(Score),
    Hints(EtcHints),
}

/// Probes the TT for every child of a node.
///
/// A sufficiently deep and selective child entry that proves a score above
/// `alpha` cuts the node and is stored as a lower bound at the parent. When
/// the entries prove every child at or below `alpha`, their best score cuts it
/// as an upper bound.
pub(super) fn enhanced_transposition_cutoff(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &MoveList,
    alpha: Score,
    tt_slot: TTSlot<'_>,
    tt_pv: bool,
) -> EtcOutcome {
    let etc_depth = frame.depth - 1;
    let n_moves = move_list.count();
    debug_assert!(n_moves <= LegalMoves::MAX_COUNT);
    let mut children: [MaybeUninit<ChildPosition>; LegalMoves::MAX_COUNT] =
        [const { MaybeUninit::uninit() }; LegalMoves::MAX_COUNT];
    for (idx, mv) in move_list.iter().enumerate() {
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        let hash = next.hash();
        ctx.tt.prefetch(hash);
        children[idx].write(ChildPosition {
            next,
            hash,
            sq: mv.sq,
        });
    }

    let mut proven_fail_low = Bitboard::new(0);
    let mut proven_best = -Score::INF;
    let mut proven_min_sel = Selectivity::None;
    let mut proven_count = 0usize;
    let mut prior_cut: Option<(Square, Selectivity, Score)> = None;

    for slot in &children[..n_moves] {
        // SAFETY: `0..n_moves` were initialized in the loop above.
        let child = unsafe { slot.assume_init() };
        ctx.increment_nodes();
        let Some(etc_tt_data) = ctx.tt.lookup(&child.next, child.hash) else {
            continue;
        };
        if etc_tt_data.is_endgame() && etc_tt_data.depth() >= etc_depth {
            let score = -etc_tt_data.score();
            let bound = etc_tt_data.bound();
            let sel = etc_tt_data.selectivity();
            if sel >= ctx.selectivity {
                if matches!(bound, Bound::Exact | Bound::Upper) && score > alpha {
                    ctx.mark_if_selective(sel);
                    ctx.tt.store(
                        tt_slot,
                        frame.board,
                        score,
                        Bound::Lower,
                        frame.depth,
                        Some(child.sq),
                        sel,
                        true,
                        tt_pv,
                    );
                    return EtcOutcome::Cutoff(score);
                }
                if matches!(bound, Bound::Exact | Bound::Lower) && score <= alpha {
                    proven_fail_low = proven_fail_low.with_square(child.sq);
                    proven_best = proven_best.max(score);
                    proven_min_sel = proven_min_sel.min(sel);
                    proven_count += 1;
                }
            } else if matches!(bound, Bound::Exact | Bound::Upper) && score > alpha {
                let better = match prior_cut {
                    None => true,
                    Some((_, best_sel, best_score)) => {
                        sel > best_sel || (sel == best_sel && score > best_score)
                    }
                };
                if better {
                    prior_cut = Some((child.sq, sel, score));
                }
            }
        }
    }

    if proven_count == n_moves {
        ctx.mark_if_selective(proven_min_sel);
        ctx.tt.store(
            tt_slot,
            frame.board,
            proven_best,
            Bound::Upper,
            frame.depth,
            None,
            proven_min_sel,
            true,
            tt_pv,
        );
        return EtcOutcome::Cutoff(proven_best);
    }

    ctx.mark_if_selective(proven_min_sel);
    EtcOutcome::Hints(EtcHints {
        proven_fail_low,
        proven_best,
        prior_cut_move: prior_cut.map(|(sq, _, _)| sq),
    })
}

#[cfg(test)]
mod tests {
    use super::super::{MIN_ETC_DEPTH, search};
    use super::*;
    use crate::board::Board;
    use crate::eval::Eval;
    use crate::move_list::Move;
    use crate::score::DiscScore;
    use crate::search::Depth;
    use crate::search::node_type::{NonPV, PV};
    use crate::stability::stability_cutoff;

    fn store_endgame_child_bound(
        tt: &crate::transposition_table::TranspositionTable,
        board: &Board,
        mv: &Move,
        score: Score,
        bound: Bound,
        child_depth: Depth,
        selectivity: Selectivity,
    ) {
        let child = board.make_move_with_flipped(mv.flipped, mv.sq);
        let slot = tt.probe(&child, child.hash()).slot();
        tt.store(
            slot,
            &child,
            score,
            bound,
            child_depth,
            None,
            selectivity,
            true,
            false,
        );
    }

    #[test]
    fn endgame_etc_returns_all_node_upper_bound_when_all_children_fail_low() {
        use crate::search::root_move::RootMoves;
        use crate::transposition_table::TranspositionTable;

        let board = Board::new();
        let moves = MoveList::new(&board);
        let children = [
            (Bound::Lower, 8),
            (Bound::Exact, 4),
            (Bound::Lower, 6),
            (Bound::Exact, 10),
        ];
        assert_eq!(moves.count(), children.len());
        let tt = TranspositionTable::new(1);
        let depth = MIN_ETC_DEPTH;
        for (mv, (bound, raw)) in moves.iter().zip(children) {
            store_endgame_child_bound(
                &tt,
                &board,
                mv,
                Score::from_raw(raw),
                bound,
                depth - 1,
                Selectivity::None,
            );
        }

        let root_moves = RootMoves::new(&board);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let parent = tt.probe(&board, board.hash()).slot();
        let alpha = Score::from_raw(-2);
        let frame = NodeFrame {
            board: &board,
            tt_key: board.hash(),
            depth,
            beta: alpha + 1,
            cut_node: false,
        };
        let outcome = enhanced_transposition_cutoff(&mut ctx, frame, &moves, alpha, parent, false);
        let EtcOutcome::Cutoff(score) = outcome else {
            panic!("expected All-node ETC cutoff");
        };
        assert_eq!(score, Score::from_raw(-4));
        let stored = tt.lookup(&board, board.hash()).unwrap();
        assert_eq!(stored.bound(), Bound::Upper);
        assert_eq!(stored.score(), Score::from_raw(-4));
        assert_eq!(stored.best_move(), None);
        assert_eq!(stored.selectivity(), Selectivity::None);
        assert!(stored.is_endgame());
    }

    #[test]
    fn endgame_etc_collects_proven_fail_low_and_best_prior_cut_move() {
        use crate::search::root_move::RootMoves;
        use crate::transposition_table::TranspositionTable;

        let board = Board::new();
        let moves = MoveList::new(&board);
        assert_eq!(moves.count(), 4);
        let tt = TranspositionTable::new(1);
        let depth = MIN_ETC_DEPTH;
        let entries = [
            Some((Bound::Lower, 6, Selectivity::None)),
            Some((Bound::Upper, -10, Selectivity::Level1)),
            Some((Bound::Exact, -2, Selectivity::Level2)),
            None,
        ];
        for (mv, entry) in moves.iter().zip(entries) {
            if let Some((bound, raw, sel)) = entry {
                store_endgame_child_bound(
                    &tt,
                    &board,
                    mv,
                    Score::from_raw(raw),
                    bound,
                    depth - 1,
                    sel,
                );
            }
        }

        let root_moves = RootMoves::new(&board);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let parent = tt.probe(&board, board.hash()).slot();
        let frame = NodeFrame {
            board: &board,
            tt_key: board.hash(),
            depth,
            beta: Score::from_raw(1),
            cut_node: true,
        };
        let EtcOutcome::Hints(hints) =
            enhanced_transposition_cutoff(&mut ctx, frame, &moves, Score::ZERO, parent, false)
        else {
            panic!("expected ETC hints without cutoff");
        };
        assert_eq!(hints.proven_fail_low, moves[0].sq.bitboard());
        assert_eq!(hints.proven_best, Score::from_raw(-6));
        assert_eq!(hints.prior_cut_move, Some(moves[2].sq));
        assert!(tt.lookup(&board, board.hash()).is_none());
    }

    #[test]
    fn endgame_search_preserves_fail_soft_floor_from_skipped_etc_fail_low_children() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::transposition_table::TranspositionTable;

        let mut board = Board::new();
        while board.empty_count() > MIN_ETC_DEPTH {
            let legal = board.legal_moves();
            if legal.is_empty() {
                board = board.switch_players();
            } else {
                let idx = (13 * board.empty_count() % legal.count()) as usize;
                board = board.make_move(legal.iter().nth(idx).unwrap());
            }
        }
        let moves = MoveList::new(&board);
        assert!(moves.count() >= 2);
        assert!(moves.wipeout_move().is_none());

        let depth = board.empty_count();
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(1);

        let remaining = moves[moves.count() - 1];
        let remaining_child = board.make_move_with_flipped(remaining.flipped, remaining.sq);
        let probe_tt = TranspositionTable::new(1);
        let mut probe_ctx = SearchContext::new(
            &remaining_child,
            Selectivity::None,
            RootMoves::new(&remaining_child),
            &probe_tt,
            &eval,
        );
        pool.main().with_caches(|thread| {
            let remaining_score = -search::<PV>(
                &mut probe_ctx,
                &remaining_child,
                depth - 1,
                -Score::MAX,
                Score::MAX,
                thread,
                false,
            );

            let floor = remaining_score + Score::from_disc_diff(DiscScore::new(4));
            let alpha = floor + Score::from_disc_diff(DiscScore::new(2));
            assert!(stability_cutoff(&board, depth, alpha.to_disc_diff()).is_none());
            let nws_tt = TranspositionTable::new(1);
            let mut nws_ctx = SearchContext::new(
                &remaining_child,
                Selectivity::None,
                RootMoves::new(&remaining_child),
                &nws_tt,
                &eval,
            );
            let remaining_nws = -search::<NonPV>(
                &mut nws_ctx,
                &remaining_child,
                depth - 1,
                -(alpha + 1),
                -alpha,
                thread,
                true,
            );
            assert!(remaining_nws < floor);

            let tt = TranspositionTable::new(1);
            store_endgame_child_bound(
                &tt,
                &board,
                &moves[0],
                -floor,
                Bound::Lower,
                depth - 1,
                Selectivity::None,
            );
            for mv in moves.iter().skip(1).take(moves.count() - 2) {
                store_endgame_child_bound(
                    &tt,
                    &board,
                    mv,
                    Score::MAX,
                    Bound::Lower,
                    depth - 1,
                    Selectivity::None,
                );
            }

            let root_moves = RootMoves::new(&board);
            let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
            let score = search::<NonPV>(&mut ctx, &board, depth, alpha, alpha + 1, thread, false);
            assert_eq!(score, floor);
            let stored = tt.lookup(&board, board.hash()).unwrap();
            assert_eq!(stored.bound(), Bound::Upper);
            assert_eq!(stored.score(), floor);
        });
    }
}
