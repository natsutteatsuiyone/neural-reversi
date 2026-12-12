//! Performance testing (perft) for move generation verification.

use crate::board::Board;
use crate::eval::pattern_feature::PatternFeatures;
use crate::move_list::MoveList;
use crate::search::side_to_move::SideToMove;

/// Counts the leaves at the requested depth from the standard initial position.
///
/// A depth of 0 counts the root node; depth 1 counts the immediate legal
/// moves. A terminal position counts as a leaf even when the requested
/// depth has not been reached. A forced pass does not consume depth.
/// Each placement updates [`PatternFeatures`]; builds with debug assertions
/// check the result against a rebuild from the board.
pub fn perft_root(depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }

    let board = Board::new();
    let mut pattern_features = PatternFeatures::new(&board, 0);
    let side_to_move = SideToMove::Player;
    perft(&board, &mut pattern_features, 0, side_to_move, depth)
}

/// Counts the leaves `depth` placements below `board`.
fn perft(
    board: &Board,
    pattern_features: &mut PatternFeatures,
    ply: usize,
    side_to_move: SideToMove,
    depth: u32,
) -> u64 {
    debug_assert!(depth > 0);

    let mut leaves = 0;
    let move_list = MoveList::new(board);

    if move_list.count() > 0 {
        for m in move_list.iter() {
            let next = board.make_move_with_flipped(m.flipped, m.sq);
            pattern_features.update(m.sq, m.flipped, ply, side_to_move);
            debug_assert!(
                features_match_board(pattern_features, &next, ply + 1, side_to_move.switch()),
                "pattern features diverged from the board after {:?}",
                m.sq
            );

            if depth <= 1 {
                leaves += 1;
            } else {
                leaves += perft(
                    &next,
                    pattern_features,
                    ply + 1,
                    side_to_move.switch(),
                    depth - 1,
                );
            }
        }
    } else {
        let next = board.switch_players();
        if next.has_legal_moves() {
            leaves += perft(&next, pattern_features, ply, side_to_move.switch(), depth);
        } else {
            leaves += 1;
        }
    }
    leaves
}

/// Returns whether the features at `ply` equal a rebuild from `board`, whose
/// side to move is `side_to_move`.
fn features_match_board(
    pattern_features: &PatternFeatures,
    board: &Board,
    ply: usize,
    side_to_move: SideToMove,
) -> bool {
    let rebuilt = PatternFeatures::new(board, ply);
    let (p_feature, o_feature) = match side_to_move {
        SideToMove::Player => (rebuilt.p_feature(ply), rebuilt.o_feature(ply)),
        SideToMove::Opponent => (rebuilt.o_feature(ply), rebuilt.p_feature(ply)),
    };
    pattern_features.p_feature(ply) == p_feature && pattern_features.o_feature(ply) == o_feature
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_recurses_on_the_opponent_without_consuming_depth() {
        // Player (row 2) has no legal move while the opponent (row 1) does.
        let board = Board::from_bitboards(0x000000000000ff00, 0x00000000000000ff);
        assert!(!board.has_legal_moves(), "player must have no move");
        assert!(
            board.switch_players().has_legal_moves(),
            "opponent must have a move"
        );

        let depth = 3;
        let switched = board.switch_players();
        let mut pf_pass = PatternFeatures::new(&board, 0);
        let via_pass = perft(&board, &mut pf_pass, 0, SideToMove::Player, depth);
        let mut pf_direct = PatternFeatures::new(&board, 0);
        let direct = perft(&switched, &mut pf_direct, 0, SideToMove::Opponent, depth);

        assert_eq!(via_pass, direct);
        assert!(via_pass > 0);
    }

    #[test]
    fn terminal_position_counts_as_a_single_node() {
        let board = Board::from_bitboards(u64::MAX, 0);
        assert!(!board.has_legal_moves());
        assert!(!board.switch_players().has_legal_moves());

        let mut pf = PatternFeatures::new(&board, 0);
        assert_eq!(perft(&board, &mut pf, 0, SideToMove::Player, 5), 1);
    }
}
