//! Null-window search for the last one to four empty squares.
//!
//! A result at or below `alpha` is an upper bound on the final disc
//! difference. A result above `alpha` is a lower bound.

cfg_select! {
    all(target_arch = "x86_64", target_feature = "bmi2") => {
        mod solve1_bmi2;
        use solve1_bmi2 as solve1_imp;
    }
    target_arch = "aarch64" => {
        mod solve1_aarch64;
        use solve1_aarch64 as solve1_imp;
    }
    _ => {
        mod solve1_scalar;
        use solve1_scalar as solve1_imp;
    }
}

mod solve1_tables;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::flip;
use crate::score::DISC_SCORE_INF;
use crate::score::DiscScore;
use crate::search::context::SearchContext;
use crate::search::endgame::empties::Empties;
use crate::square::Square;

/// Sorts the last four empty squares so that odd-parity quadrants are searched first.
///
/// `odd_quadrants` must be [`odd_quadrants`](super::empties::odd_quadrants) of the four
/// squares in `empties`.
#[inline(always)]
pub(in crate::search) fn sort_last4(
    empties: Empties,
    odd_quadrants: Bitboard,
) -> (Square, Square, Square, Square) {
    let [sq1, sq2, sq3, sq4] = empties.first();

    if odd_quadrants.is_empty() {
        return (sq1, sq2, sq3, sq4);
    }

    if !odd_quadrants.contains(sq1) {
        if odd_quadrants.contains(sq2) {
            if odd_quadrants.contains(sq3) {
                (sq2, sq3, sq1, sq4)
            } else {
                (sq2, sq4, sq1, sq3)
            }
        } else if odd_quadrants.contains(sq3) {
            (sq3, sq4, sq1, sq2)
        } else {
            (sq1, sq2, sq3, sq4)
        }
    } else if !odd_quadrants.contains(sq2) {
        if odd_quadrants.contains(sq3) {
            (sq1, sq3, sq2, sq4)
        } else {
            (sq1, sq4, sq2, sq3)
        }
    } else {
        (sq1, sq2, sq3, sq4)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackedSquares4(Square, Square, Square, Square);

#[repr(C)]
#[derive(Clone, Copy)]
struct PackedSquares3(Square, Square, Square);

/// Solves positions with 4 empty squares.
///
/// Both SIMD and fallback paths produce identical scores and node counts.
/// The caller counts this node. [`solve1`], [`solve2`] and [`solve3`] count their own.
#[inline(always)]
pub(in crate::search) fn solve4(
    ctx: &mut SearchContext,
    board: &Board,
    alpha: DiscScore,
    sq1: Square,
    sq2: Square,
    sq3: Square,
    sq4: Square,
) -> DiscScore {
    solve4_impl(
        ctx,
        board.player(),
        board.opponent(),
        alpha,
        PackedSquares4(sq1, sq2, sq3, sq4),
    )
}

/// Solves positions with 3 empty squares.
///
/// Both SIMD and fallback paths produce identical scores and node counts.
#[inline(always)]
pub(in crate::search) fn solve3(
    ctx: &mut SearchContext,
    board: &Board,
    alpha: DiscScore,
    sq1: Square,
    sq2: Square,
    sq3: Square,
) -> DiscScore {
    solve3_impl(
        ctx,
        board.player(),
        board.opponent(),
        alpha,
        PackedSquares3(sq1, sq2, sq3),
    )
}

cfg_select! {
    any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512cd",
            target_feature = "avx512vl"
        ),
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ) => {
        crate::util::win_sysv64_fn! {
            /// Solves 4-empty positions using eager 4-way SIMD flips.
            ///
            /// A non-empty flip implies an adjacent opponent disc, so the
            /// `is_empty` checks subsume `has_adjacent_bit`.
            fn solve4_impl(
                ctx: &mut SearchContext,
                player: Bitboard,
                opponent: Bitboard,
                alpha: DiscScore,
                squares: PackedSquares4,
            ) -> DiscScore {
                solve4_eager_body(ctx, player, opponent, alpha, squares)
            }
        }

        #[inline(always)]
        fn solve4_eager_body(
            ctx: &mut SearchContext,
            player: Bitboard,
            opponent: Bitboard,
            alpha: DiscScore,
            PackedSquares4(sq1, sq2, sq3, sq4): PackedSquares4,
        ) -> DiscScore {
            let board = Board::from_bitboards(player.bits(), opponent.bits());
            let beta = alpha + 1;
            let mut best_score = -DISC_SCORE_INF;
            let (fp1, fp2, fp3, fp4) = flip::flip4(sq1, sq2, sq3, sq4, player, opponent);

            if !fp1.is_empty() {
                best_score = -solve3(
                    ctx,
                    &board.make_move_with_flipped(fp1, sq1),
                    -beta,
                    sq2,
                    sq3,
                    sq4,
                );
                if best_score >= beta {
                    return best_score;
                }
            }

            if !fp2.is_empty() {
                let score = -solve3(
                    ctx,
                    &board.make_move_with_flipped(fp2, sq2),
                    -beta,
                    sq1,
                    sq3,
                    sq4,
                );
                if score >= beta {
                    return score;
                }
                best_score = score.max(best_score);
            }

            if !fp3.is_empty() {
                let score = -solve3(
                    ctx,
                    &board.make_move_with_flipped(fp3, sq3),
                    -beta,
                    sq1,
                    sq2,
                    sq4,
                );
                if score >= beta {
                    return score;
                }
                best_score = score.max(best_score);
            }

            if !fp4.is_empty() {
                let score = -solve3(
                    ctx,
                    &board.make_move_with_flipped(fp4, sq4),
                    -beta,
                    sq1,
                    sq2,
                    sq3,
                );
                return score.max(best_score);
            }

            if best_score != -DISC_SCORE_INF {
                return best_score;
            }

            solve4_eager_pass(
                ctx,
                player,
                opponent,
                alpha,
                PackedSquares4(sq1, sq2, sq3, sq4),
            )
        }

        crate::util::win_sysv64_fn! {
            /// Solves 4-empty pass positions where the side to move has no legal move.
            ///
            /// Kept out of line so [`solve4_impl`] does not spill shared flip masks
            /// and board broadcasts across [`solve3`] calls for this rare retry.
            #[cold]
            #[inline(never)]
            fn solve4_eager_pass(
                ctx: &mut SearchContext,
                player: Bitboard,
                opponent: Bitboard,
                alpha: DiscScore,
                squares: PackedSquares4,
            ) -> DiscScore {
                solve4_eager_pass_body(ctx, player, opponent, alpha, squares)
            }
        }

        #[inline(always)]
        fn solve4_eager_pass_body(
            ctx: &mut SearchContext,
            player: Bitboard,
            opponent: Bitboard,
            alpha: DiscScore,
            PackedSquares4(sq1, sq2, sq3, sq4): PackedSquares4,
        ) -> DiscScore {
            let board = Board::from_bitboards(player.bits(), opponent.bits());
            let pass = board.switch_players();
            let mut best_score = DISC_SCORE_INF;
            let (fo1, fo2, fo3, fo4) = flip::flip4(sq1, sq2, sq3, sq4, opponent, player);

            if !fo1.is_empty() {
                best_score = solve3(
                    ctx,
                    &pass.make_move_with_flipped(fo1, sq1),
                    alpha,
                    sq2,
                    sq3,
                    sq4,
                );
                if best_score <= alpha {
                    return best_score;
                }
            }

            if !fo2.is_empty() {
                let score = solve3(
                    ctx,
                    &pass.make_move_with_flipped(fo2, sq2),
                    alpha,
                    sq1,
                    sq3,
                    sq4,
                );
                if score <= alpha {
                    return score;
                }
                best_score = score.min(best_score);
            }

            if !fo3.is_empty() {
                let score = solve3(
                    ctx,
                    &pass.make_move_with_flipped(fo3, sq3),
                    alpha,
                    sq1,
                    sq2,
                    sq4,
                );
                if score <= alpha {
                    return score;
                }
                best_score = score.min(best_score);
            }

            if !fo4.is_empty() {
                let score = solve3(
                    ctx,
                    &pass.make_move_with_flipped(fo4, sq4),
                    alpha,
                    sq1,
                    sq2,
                    sq3,
                );
                return score.min(best_score);
            }

            if best_score == DISC_SCORE_INF {
                return board.terminal_disc_diff(4);
            }

            best_score
        }

        crate::util::win_sysv64_fn! {
            /// Solves 3-empty positions using eager 3-way SIMD flips.
            ///
            /// A non-empty flip implies an adjacent opponent disc, so the
            /// `is_empty` checks subsume `has_adjacent_bit`.
            fn solve3_impl(
                ctx: &mut SearchContext,
                player: Bitboard,
                opponent: Bitboard,
                alpha: DiscScore,
                squares: PackedSquares3,
            ) -> DiscScore {
                solve3_eager_body(ctx, player, opponent, alpha, squares)
            }
        }

        #[inline(always)]
        fn solve3_eager_body(
            ctx: &mut SearchContext,
            player: Bitboard,
            opponent: Bitboard,
            alpha: DiscScore,
            PackedSquares3(sq1, sq2, sq3): PackedSquares3,
        ) -> DiscScore {
            ctx.increment_nodes();
            let board = Board::from_bitboards(player.bits(), opponent.bits());
            let beta = alpha + 1;
            let mut best_score = -DISC_SCORE_INF;
            let (fp1, fp2, fp3) = flip::flip3(sq1, sq2, sq3, player, opponent);

            if !fp1.is_empty() {
                best_score = -solve2(
                    ctx,
                    &board.make_move_with_flipped(fp1, sq1),
                    -beta,
                    sq2,
                    sq3,
                );
                if best_score >= beta {
                    return best_score;
                }
            }

            if !fp2.is_empty() {
                let score = -solve2(
                    ctx,
                    &board.make_move_with_flipped(fp2, sq2),
                    -beta,
                    sq1,
                    sq3,
                );
                if score >= beta {
                    return score;
                }
                best_score = score.max(best_score);
            }

            if !fp3.is_empty() {
                let score = -solve2(
                    ctx,
                    &board.make_move_with_flipped(fp3, sq3),
                    -beta,
                    sq1,
                    sq2,
                );
                return score.max(best_score);
            }

            if best_score != -DISC_SCORE_INF {
                return best_score;
            }

            ctx.increment_nodes();
            let pass = board.switch_players();
            best_score = DISC_SCORE_INF;
            let (fo1, fo2, fo3) = flip::flip3(sq1, sq2, sq3, opponent, player);

            if !fo1.is_empty() {
                best_score = solve2(ctx, &pass.make_move_with_flipped(fo1, sq1), alpha, sq2, sq3);
                if best_score <= alpha {
                    return best_score;
                }
            }

            if !fo2.is_empty() {
                let score = solve2(ctx, &pass.make_move_with_flipped(fo2, sq2), alpha, sq1, sq3);
                if score <= alpha {
                    return score;
                }
                best_score = score.min(best_score);
            }

            if !fo3.is_empty() {
                let score = solve2(ctx, &pass.make_move_with_flipped(fo3, sq3), alpha, sq1, sq2);
                return score.min(best_score);
            }

            if best_score != DISC_SCORE_INF {
                return best_score;
            }

            board.terminal_disc_diff(3)
        }
    }
    _ => {
        /// Plays `sq`, an empty square, returning [`None`] if it flips no disc.
        #[inline(always)]
        fn try_make_move(board: &Board, sq: Square) -> Option<Board> {
            if !board.opponent().has_adjacent_bit(sq) {
                return None;
            }
            let flipped = flip::flip(sq, board.player(), board.opponent());
            if flipped.is_empty() {
                return None;
            }
            Some(board.make_move_with_flipped(flipped, sq))
        }

        /// Solves 4-empty positions with neighbor-guarded scalar flips.
        fn solve4_impl(
            ctx: &mut SearchContext,
            player: Bitboard,
            opponent: Bitboard,
            alpha: DiscScore,
            PackedSquares4(sq1, sq2, sq3, sq4): PackedSquares4,
        ) -> DiscScore {
            let board = &Board::from_bitboards(player.bits(), opponent.bits());
            let beta = alpha + 1;
            let mut best_score = -DISC_SCORE_INF;

            if let Some(next) = try_make_move(board, sq1) {
                best_score = -solve3(ctx, &next, -beta, sq2, sq3, sq4);
                if best_score >= beta {
                    return best_score;
                }
            }

            if let Some(next) = try_make_move(board, sq2) {
                let score = -solve3(ctx, &next, -beta, sq1, sq3, sq4);
                if score >= beta {
                    return score;
                }
                best_score = score.max(best_score);
            }

            if let Some(next) = try_make_move(board, sq3) {
                let score = -solve3(ctx, &next, -beta, sq1, sq2, sq4);
                if score >= beta {
                    return score;
                }
                best_score = score.max(best_score);
            }

            if let Some(next) = try_make_move(board, sq4) {
                let score = -solve3(ctx, &next, -beta, sq1, sq2, sq3);
                return score.max(best_score);
            }

            if best_score == -DISC_SCORE_INF {
                let pass = board.switch_players();
                best_score = DISC_SCORE_INF;

                if let Some(next) = try_make_move(&pass, sq1) {
                    best_score = solve3(ctx, &next, alpha, sq2, sq3, sq4);
                    if best_score <= alpha {
                        return best_score;
                    }
                }

                if let Some(next) = try_make_move(&pass, sq2) {
                    let score = solve3(ctx, &next, alpha, sq1, sq3, sq4);
                    if score <= alpha {
                        return score;
                    }
                    best_score = score.min(best_score);
                }

                if let Some(next) = try_make_move(&pass, sq3) {
                    let score = solve3(ctx, &next, alpha, sq1, sq2, sq4);
                    if score <= alpha {
                        return score;
                    }
                    best_score = score.min(best_score);
                }

                if let Some(next) = try_make_move(&pass, sq4) {
                    let score = solve3(ctx, &next, alpha, sq1, sq2, sq3);
                    return score.min(best_score);
                }

                if best_score == DISC_SCORE_INF {
                    return board.terminal_disc_diff(4);
                }
            }

            best_score
        }

        /// Solves 3-empty positions with neighbor-guarded scalar flips.
        fn solve3_impl(
            ctx: &mut SearchContext,
            player: Bitboard,
            opponent: Bitboard,
            alpha: DiscScore,
            PackedSquares3(sq1, sq2, sq3): PackedSquares3,
        ) -> DiscScore {
            ctx.increment_nodes();
            let board = &Board::from_bitboards(player.bits(), opponent.bits());
            let beta = alpha + 1;
            let mut best_score = -DISC_SCORE_INF;

            if let Some(next) = try_make_move(board, sq1) {
                best_score = -solve2(ctx, &next, -beta, sq2, sq3);
                if best_score >= beta {
                    return best_score;
                }
            }

            if let Some(next) = try_make_move(board, sq2) {
                let score = -solve2(ctx, &next, -beta, sq1, sq3);
                if score >= beta {
                    return score;
                }
                best_score = score.max(best_score);
            }

            if let Some(next) = try_make_move(board, sq3) {
                let score = -solve2(ctx, &next, -beta, sq1, sq2);
                return score.max(best_score);
            }

            if best_score != -DISC_SCORE_INF {
                return best_score;
            }

            ctx.increment_nodes();
            best_score = DISC_SCORE_INF;
            let pass = board.switch_players();

            if let Some(next) = try_make_move(&pass, sq1) {
                best_score = solve2(ctx, &next, alpha, sq2, sq3);
                if best_score <= alpha {
                    return best_score;
                }
            }

            if let Some(next) = try_make_move(&pass, sq2) {
                let score = solve2(ctx, &next, alpha, sq1, sq3);
                if score <= alpha {
                    return score;
                }
                best_score = score.min(best_score);
            }

            if let Some(next) = try_make_move(&pass, sq3) {
                let score = solve2(ctx, &next, alpha, sq1, sq2);
                return score.min(best_score);
            }

            if best_score != DISC_SCORE_INF {
                return best_score;
            }

            board.terminal_disc_diff(3)
        }
    }
}

/// Solves positions with 2 empty squares.
#[inline(always)]
pub(in crate::search) fn solve2(
    ctx: &mut SearchContext,
    board: &Board,
    alpha: DiscScore,
    sq1: Square,
    sq2: Square,
) -> DiscScore {
    solve2_impl(ctx, board, alpha, sq1, sq2)
}

cfg_select! {
    all(
        target_arch = "x86_64",
        target_feature = "avx512cd",
        target_feature = "avx512vl"
    ) => {
        /// Solves 2-empty positions using eager 2-way AVX-512 flips.
        ///
        /// A non-empty flip implies an adjacent opponent disc, so the
        /// `is_empty` checks subsume `has_adjacent_bit`.
        #[inline(always)]
        fn solve2_impl(
            ctx: &mut SearchContext,
            board: &Board,
            alpha: DiscScore,
            sq1: Square,
            sq2: Square,
        ) -> DiscScore {
            ctx.increment_nodes();
            let player = board.player();
            let opponent = board.opponent();
            let beta = alpha + 1;

            let (fp1, fp2) = flip::flip2(sq1, sq2, player, opponent);
            if !fp1.is_empty() {
                let best_score = -solve1(ctx, opponent.apply_flip(fp1), -beta, sq2);
                if best_score >= beta {
                    return best_score;
                }
                if !fp2.is_empty() {
                    let score = -solve1(ctx, opponent.apply_flip(fp2), -beta, sq1);
                    return score.max(best_score);
                }
                return best_score;
            } else if !fp2.is_empty() {
                return -solve1(ctx, opponent.apply_flip(fp2), -beta, sq1);
            }

            ctx.increment_nodes();
            let (fo1, fo2) = flip::flip2(sq1, sq2, opponent, player);
            if !fo1.is_empty() {
                let best_score = solve1(ctx, player.apply_flip(fo1), alpha, sq2);
                if best_score <= alpha {
                    return best_score;
                }
                if !fo2.is_empty() {
                    let score = solve1(ctx, player.apply_flip(fo2), alpha, sq1);
                    return score.min(best_score);
                }
                return best_score;
            } else if !fo2.is_empty() {
                return solve1(ctx, player.apply_flip(fo2), alpha, sq1);
            }

            board.terminal_disc_diff(2)
        }
    }
    _ => {
        /// Solves 2-empty positions with neighbor-guarded flips.
        #[inline(always)]
        fn solve2_impl(
            ctx: &mut SearchContext,
            board: &Board,
            alpha: DiscScore,
            sq1: Square,
            sq2: Square,
        ) -> DiscScore {
            ctx.increment_nodes();
            let player = board.player();
            let opponent = board.opponent();
            let beta = alpha + 1;
            let mut flipped: Bitboard;
            let best_score: DiscScore;

            if opponent.has_adjacent_bit(sq1) {
                flipped = flip::flip(sq1, player, opponent);
                if !flipped.is_empty() {
                    let next_player = opponent.apply_flip(flipped);
                    best_score = -solve1(ctx, next_player, -beta, sq2);
                    if best_score >= beta {
                        return best_score;
                    }

                    if opponent.has_adjacent_bit(sq2) {
                        flipped = flip::flip(sq2, player, opponent);
                        if !flipped.is_empty() {
                            let next_player = opponent.apply_flip(flipped);
                            let score = -solve1(ctx, next_player, -beta, sq1);
                            return score.max(best_score);
                        }
                    }
                    return best_score;
                }
            }

            if opponent.has_adjacent_bit(sq2) {
                flipped = flip::flip(sq2, player, opponent);
                if !flipped.is_empty() {
                    let next_player = opponent.apply_flip(flipped);
                    return -solve1(ctx, next_player, -beta, sq1);
                }
            }

            ctx.increment_nodes();
            if player.has_adjacent_bit(sq1) {
                flipped = flip::flip(sq1, opponent, player);
                if !flipped.is_empty() {
                    let next_player = player.apply_flip(flipped);
                    best_score = solve1(ctx, next_player, alpha, sq2);
                    if best_score <= alpha {
                        return best_score;
                    }

                    if player.has_adjacent_bit(sq2) {
                        flipped = flip::flip(sq2, opponent, player);
                        if !flipped.is_empty() {
                            let next_player = player.apply_flip(flipped);
                            let score = solve1(ctx, next_player, alpha, sq1);
                            return score.min(best_score);
                        }
                    }
                    return best_score;
                }
            }

            if player.has_adjacent_bit(sq2) {
                flipped = flip::flip(sq2, opponent, player);
                if !flipped.is_empty() {
                    let next_player = player.apply_flip(flipped);
                    return solve1(ctx, next_player, alpha, sq1);
                }
            }

            board.terminal_disc_diff(2)
        }
    }
}

/// Solves positions with 1 empty square.
#[inline(always)]
pub(in crate::search) fn solve1(
    ctx: &mut SearchContext,
    player: Bitboard,
    alpha: DiscScore,
    sq: Square,
) -> DiscScore {
    ctx.increment_nodes();
    solve_last1(player, alpha, sq)
}

/// Scores a position with exactly one empty square.
#[inline(always)]
pub(super) fn solve_last1(player: Bitboard, alpha: DiscScore, sq: Square) -> DiscScore {
    solve1_imp::solve1(player.bits(), alpha, sq)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::{DISC_SCORE_MAX, DISC_SCORE_MIN};
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    fn last_flip_count(player: Bitboard, sq: Square) -> i32 {
        let sq_bit = 1u64 << sq.index();
        let player = Bitboard::new(player.bits() & !sq_bit);
        let opponent = Bitboard::new(!player.bits() & !sq_bit);
        2 * flip::flip(sq, player, opponent).bits().count_ones() as i32
    }

    #[test]
    fn solve_last1_matches_direct_counts() {
        let mut rng = StdRng::seed_from_u64(0x51d3_f00d);
        for _ in 0..2048 {
            let p: u64 = rng.random();
            for sq_idx in 0..64u8 {
                let sq_bit = 1u64 << sq_idx;
                if p & sq_bit != 0 {
                    continue;
                }

                let sq = Square::from_u8(sq_idx).unwrap();
                let player = Bitboard::new(p);
                let alpha = rng.random_range(DISC_SCORE_MIN.value()..=DISC_SCORE_MAX.value());
                let mut n_flipped = last_flip_count(player, sq);
                let mut expected =
                    2 * player.count() as i32 - DISC_SCORE_MAX.value() + 2 + n_flipped;

                if n_flipped == 0 {
                    let score_if_opp_passes = if expected > 0 { expected } else { expected - 2 };
                    if score_if_opp_passes > alpha {
                        n_flipped = last_flip_count(!player, sq);
                        expected = if n_flipped > 0 {
                            expected - 2 - n_flipped
                        } else {
                            score_if_opp_passes
                        };
                    } else {
                        expected = score_if_opp_passes;
                    }
                }

                assert_eq!(
                    solve_last1(player, DiscScore::new(alpha), sq),
                    DiscScore::new(expected)
                );
            }
        }
    }

    #[test]
    fn dispatched_solvers_match_proved_scores_and_node_counts() {
        use crate::eval::Eval;
        use crate::probcut::Selectivity;
        use crate::search::root_move::RootMoves;
        use crate::transposition_table::TranspositionTable;

        let eval = Eval::shared_for_tests();
        let tt = TranspositionTable::new(0);
        let cases = [
            (
                0xf9c1_a591_8585_9fbc,
                0x063e_5a6e_7a7a_6040,
                [(-65, -12, 4), (64, -2, 3)],
            ),
            (
                0xfe54_7864_441e_0c00,
                0x01ab_879b_bbe1_f1f9,
                [(-65, -26, 8), (64, -22, 5)],
            ),
            (
                0x1c1c_0422_242a_1c20,
                0xe0e1_fbdd_dbd5_e3cf,
                [(-65, -40, 9), (64, -30, 4)],
            ),
            (
                0x005f_6159_5fdf_df7f,
                0xfca0_9ea6_2020_2000,
                [(-65, 2, 28), (64, 6, 5)],
            ),
            (0xffff_ffff_ffff_fff0, 0, [(-65, 64, 0), (64, 64, 0)]),
        ];
        for (player, opponent, windows) in cases {
            let board = Board::from_bitboards(player, opponent);
            let squares: Vec<_> = board.empty_squares().iter().collect();
            let roots = RootMoves::new(&board);
            let mut ctx = SearchContext::new(&board, Selectivity::None, roots, &tt, &eval);
            for (alpha, expect_score, expect_nodes) in windows {
                let alpha = DiscScore::new(alpha);
                let before = ctx.n_nodes;
                let score = match *squares.as_slice() {
                    [a, b] => solve2(&mut ctx, &board, alpha, a, b),
                    [a, b, c] => solve3(&mut ctx, &board, alpha, a, b, c),
                    [a, b, c, d] => solve4(&mut ctx, &board, alpha, a, b, c, d),
                    _ => panic!("invalid solver fixture"),
                };
                assert_eq!(
                    (score.value(), ctx.n_nodes - before),
                    (expect_score, expect_nodes),
                    "player {player:#018x}, opponent {opponent:#018x}, alpha {alpha:?}"
                );
            }
        }
    }

    #[test]
    fn sort_last4_puts_odd_quadrants_first() {
        use Square::{A1, A3, A6, A8, C1, C8, F1, H1, H6, H8};

        // Empties in list order, then the expected search order.
        let cases = [
            ([A1, H1, C1, F1], (A1, H1, C1, F1)), // every quadrant even
            ([A1, H1, A8, H8], (A1, H1, A8, H8)), // every quadrant odd
            ([A1, H1, C1, A3], (A1, H1, C1, A3)), // three empties in one quadrant
            ([A1, C1, A6, H6], (A6, H6, A1, C1)), // even pair 1st and 2nd
            ([A1, H1, C1, A6], (H1, A6, A1, C1)), // even pair 1st and 3rd
            ([A1, H1, A8, C1], (H1, A8, A1, C1)), // even pair 1st and 4th
            ([A1, H1, F1, A6], (A1, A6, H1, F1)), // even pair 2nd and 3rd
            ([A1, H1, A8, F1], (A1, A8, H1, F1)), // even pair 2nd and 4th
            ([A1, H1, A8, C8], (A1, H1, A8, C8)), // even pair 3rd and 4th
        ];
        for (empties, expected) in cases {
            let empty_bits = empties.iter().fold(0u64, |bits, sq| bits | 1 << sq.index());
            let board = Board::from_bitboards(!empty_bits, 0u64);
            let odd_quadrants = super::super::empties::odd_quadrants(board.empty_squares());
            assert_eq!(
                sort_last4(Empties::new(&board), odd_quadrants),
                expected,
                "{empties:?}"
            );
        }
    }
}
