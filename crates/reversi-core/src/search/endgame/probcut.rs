//! ProbCut for endgame nodes.

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::eval::EvalMode;
use crate::flip;
use crate::move_list::MoveList;
use crate::probcut;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::midgame::shallow;
use crate::search::node_type::NodeType;
use crate::square::Square;
use crate::transposition_table::{Bound, TTEntryData};

use super::DEPTH_TO_NWS;

/// Minimum depth for ProbCut.
pub(in crate::search) const MIN_PROBCUT_DEPTH: Depth = DEPTH_TO_NWS + 1;

/// Maximum root moves verified when `s0 < pc_beta` (where most verifications fail).
const VERIFY_LOW_S0_MAX_MOVES: usize = 4;

/// 4-tier move-order partition for depth-1 ProbCut verification:
/// corners, non-C edges, interior squares, and remaining C/X squares.
const VERIFY_DEPTH1_PREFIX_TIERS: [Bitboard; 3] = [
    Bitboard::new(0x8100_0000_0000_0081),
    Bitboard::new(0x3c00_8181_8181_003c),
    Bitboard::new(0x003c_7e7e_7e7e_3c00),
];

/// Attempts ProbCut pruning for endgame positions.
#[expect(clippy::too_many_arguments)]
pub(super) fn try_probcut(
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
        (shallow::evaluate(ctx, board), 1.0)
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

/// Returns the selectivity a node's result is stored with, given the
/// selectivity of the search.
#[inline(always)]
pub(super) fn result_selectivity<NT: NodeType>(
    depth: Depth,
    selectivity: Selectivity,
) -> Selectivity {
    const _: () = assert!(DEPTH_TO_NWS < MIN_PROBCUT_DEPTH);
    // ProbCut never runs below this depth, so the result does not depend
    // on the selectivity and can be shared at Selectivity::None.
    if !NT::PV_NODE && depth < MIN_PROBCUT_DEPTH {
        Selectivity::None
    } else {
        selectivity
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Eval;
    use crate::player_color::PlayerColor;
    use crate::search::root_move::RootMoves;
    use crate::transposition_table::TranspositionTable;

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
        let ref1 = shallow::evaluate_depth1(&mut ctx, &board, -Score::INF, Score::INF);
        let ref2 = shallow::evaluate_depth2(&mut ctx, &board, -Score::INF, Score::INF);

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
