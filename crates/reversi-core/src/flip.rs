//! Disc flip calculation for move execution.

use crate::bitboard::Bitboard;
use crate::square::Square;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    any(
        test,
        not(all(target_feature = "avx512cd", target_feature = "avx512vl"))
    )
))]
mod flip_avx2;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512cd",
    target_feature = "avx512vl"
))]
mod flip_avx512;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod flip_neon;
#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512cd",
            target_feature = "avx512vl"
        ),
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
mod flip_scalar;
mod lrmask;

/// Returns the opponent discs flipped by playing at `sq`.
#[inline(always)]
pub fn flip(sq: Square, player: Bitboard, opponent: Bitboard) -> Bitboard {
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx512cd",
            target_feature = "avx512vl"
        ) => Bitboard::new(flip_avx512::flip(sq, player.bits(), opponent.bits())),
        all(target_arch = "x86_64", target_feature = "avx2") => {
            Bitboard::new(flip_avx2::flip(sq, player.bits(), opponent.bits()))
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            Bitboard::new(flip_neon::flip(sq, player.bits(), opponent.bits()))
        }
        _ => Bitboard::new(flip_scalar::flip(sq, player.bits(), opponent.bits())),
    }
}

/// Returns flip masks in argument order for two squares on the same board.
#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        target_feature = "avx512cd",
        target_feature = "avx512vl"
    )
))]
#[inline(always)]
pub fn flip2(
    sq1: Square,
    sq2: Square,
    player: Bitboard,
    opponent: Bitboard,
) -> (Bitboard, Bitboard) {
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx512cd",
            target_feature = "avx512vl"
        ) => {
            let ctx = flip_avx512::BoardCtx::new(player.bits(), opponent.bits());
            let (f0, f1) = ctx.flip2(sq1, sq2);
            (Bitboard::new(f0), Bitboard::new(f1))
        }
        _ => (flip(sq1, player, opponent), flip(sq2, player, opponent)),
    }
}

/// Returns flip masks in argument order for three squares on the same board.
#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        target_feature = "avx512cd",
        target_feature = "avx512vl"
    ),
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[inline(always)]
pub fn flip3(
    sq1: Square,
    sq2: Square,
    sq3: Square,
    player: Bitboard,
    opponent: Bitboard,
) -> (Bitboard, Bitboard, Bitboard) {
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx512cd",
            target_feature = "avx512vl"
        ) => {
            let ctx = flip_avx512::BoardCtx::new(player.bits(), opponent.bits());
            let (f0, f1, f2) = ctx.flip3(sq1, sq2, sq3);
            (Bitboard::new(f0), Bitboard::new(f1), Bitboard::new(f2))
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            let ctx = flip_avx2::BoardCtx::new(player.bits(), opponent.bits());
            let (f0, f1, f2) = ctx.flip3(sq1, sq2, sq3);
            (Bitboard::new(f0), Bitboard::new(f1), Bitboard::new(f2))
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            let ctx = flip_neon::BoardCtx::new(player.bits(), opponent.bits());
            let (f0, f1, f2) = ctx.flip3(sq1, sq2, sq3);
            (Bitboard::new(f0), Bitboard::new(f1), Bitboard::new(f2))
        }
        _ => (
            flip(sq1, player, opponent),
            flip(sq2, player, opponent),
            flip(sq3, player, opponent),
        ),
    }
}

/// Returns flip masks in argument order for four squares on the same board.
#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        target_feature = "avx512cd",
        target_feature = "avx512vl"
    ),
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[inline(always)]
pub fn flip4(
    sq1: Square,
    sq2: Square,
    sq3: Square,
    sq4: Square,
    player: Bitboard,
    opponent: Bitboard,
) -> (Bitboard, Bitboard, Bitboard, Bitboard) {
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx512cd",
            target_feature = "avx512vl"
        ) => {
            let ctx = flip_avx512::BoardCtx::new(player.bits(), opponent.bits());
            let (f0, f1, f2, f3) = ctx.flip4(sq1, sq2, sq3, sq4);
            (
                Bitboard::new(f0),
                Bitboard::new(f1),
                Bitboard::new(f2),
                Bitboard::new(f3),
            )
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            let ctx = flip_avx2::BoardCtx::new(player.bits(), opponent.bits());
            let (f0, f1, f2, f3) = ctx.flip4(sq1, sq2, sq3, sq4);
            (
                Bitboard::new(f0),
                Bitboard::new(f1),
                Bitboard::new(f2),
                Bitboard::new(f3),
            )
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            let ctx = flip_neon::BoardCtx::new(player.bits(), opponent.bits());
            let (f0, f1, f2, f3) = ctx.flip4(sq1, sq2, sq3, sq4);
            (
                Bitboard::new(f0),
                Bitboard::new(f1),
                Bitboard::new(f2),
                Bitboard::new(f3),
            )
        }
        _ => (
            flip(sq1, player, opponent),
            flip(sq2, player, opponent),
            flip(sq3, player, opponent),
            flip(sq4, player, opponent),
        ),
    }
}

/// AVX-512 context for computing multiple flip masks on the same board.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512cd",
    target_feature = "avx512vl"
))]
pub(crate) use flip_avx512::BoardCtx as Avx512BoardCtx;

#[cfg(test)]
mod tests {
    use crate::board::Board;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn test_flip() {
        assert_eq!(
            flip(Square::D5, Bitboard::new(0), Bitboard::new(0)),
            Bitboard::new(0),
        );

        let p = Bitboard::from_square(Square::D5) | Bitboard::from_square(Square::E4);
        let o = Bitboard::from_square(Square::D4) | Bitboard::from_square(Square::E5);
        assert_eq!(flip(Square::C4, p, o), Bitboard::from_square(Square::D4));
        assert_eq!(flip(Square::D3, p, o), Bitboard::from_square(Square::D4));
        assert_eq!(flip(Square::E6, p, o), Bitboard::from_square(Square::E5));
        assert_eq!(flip(Square::F5, p, o), Bitboard::from_square(Square::E5));

        let diag = Bitboard::new(0x0040_2010_0804_0200);
        assert_eq!(
            flip(Square::A1, Bitboard::from_square(Square::H8), diag),
            diag,
        );
        assert_eq!(
            flip(Square::H8, Bitboard::from_square(Square::A1), diag),
            diag,
        );
    }

    #[test]
    fn test_flip_2() {
        let board = Board::from_string(
            "XXXXXXXOXOOXXXXOXOXXXOXOXOOXOXXOXOXOOOXOXOOOOOXOXOOOXXXO-X-OXOOO",
            crate::player_color::PlayerColor::Black,
        )
        .unwrap();
        let flipped = flip(Square::A8, board.player(), board.opponent());
        let expected = Bitboard::from_square(Square::B7)
            | Bitboard::from_square(Square::C6)
            | Bitboard::from_square(Square::D5)
            | Bitboard::from_square(Square::E4)
            | Bitboard::from_square(Square::F3);
        assert_eq!(flipped, expected);
    }

    #[test]
    fn flip_matches_reference() {
        let mut rng = StdRng::seed_from_u64(0x6eed_0e11_d15c_a11d);

        for _ in 0..2048 {
            let p: u64 = rng.random();
            let o = rng.random::<u64>() & !p;

            for sq in Bitboard::new(!(p | o)) {
                let expected = reference_flip(sq, p, o);
                assert_eq!(
                    flip_scalar::flip(sq, p, o),
                    expected,
                    "scalar sq={sq:?} p={p:#018x} o={o:#018x}",
                );
                assert_eq!(
                    flip(sq, Bitboard::new(p), Bitboard::new(o)).bits(),
                    expected,
                    "sq={sq:?} p={p:#018x} o={o:#018x}",
                );
            }
        }
    }

    fn random_squares<const N: usize>(rng: &mut StdRng) -> [Square; N] {
        std::array::from_fn(|_| Square::from_u8(rng.random_range(0..64)).unwrap())
    }

    #[test]
    fn flip2_matches_reference() {
        let mut rng = StdRng::seed_from_u64(0x1234_5678_9abc_def0);

        for _ in 0..4096 {
            let p: u64 = rng.random();
            let o = rng.random::<u64>() & !p;
            let squares @ [sq1, sq2] = random_squares(&mut rng);

            let (a, b) = flip2(sq1, sq2, Bitboard::new(p), Bitboard::new(o));
            assert_eq!(
                [a.bits(), b.bits()],
                squares.map(|sq| reference_flip(sq, p, o)),
                "squares={squares:?} p={p:#018x} o={o:#018x}",
            );
        }
    }

    #[test]
    fn flip3_matches_reference() {
        let mut rng = StdRng::seed_from_u64(0x0f1e_2d3c_4b5a_6978);

        for _ in 0..4096 {
            let p: u64 = rng.random();
            let o = rng.random::<u64>() & !p;
            let squares @ [sq1, sq2, sq3] = random_squares(&mut rng);

            let (a, b, c) = flip3(sq1, sq2, sq3, Bitboard::new(p), Bitboard::new(o));
            assert_eq!(
                [a.bits(), b.bits(), c.bits()],
                squares.map(|sq| reference_flip(sq, p, o)),
                "squares={squares:?} p={p:#018x} o={o:#018x}",
            );
        }
    }

    #[test]
    fn flip4_matches_reference() {
        let mut rng = StdRng::seed_from_u64(0xc0ff_ee15_d15e_a5ed);

        for _ in 0..4096 {
            let p: u64 = rng.random();
            let o = rng.random::<u64>() & !p;
            let squares @ [sq1, sq2, sq3, sq4] = random_squares(&mut rng);

            let (a, b, c, d) = flip4(sq1, sq2, sq3, sq4, Bitboard::new(p), Bitboard::new(o));
            assert_eq!(
                [a.bits(), b.bits(), c.bits(), d.bits()],
                squares.map(|sq| reference_flip(sq, p, o)),
                "squares={squares:?} p={p:#018x} o={o:#018x}",
            );
        }
    }

    #[test]
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512cd",
        target_feature = "avx512vl"
    ))]
    fn avx512_board_ctx_kernels_match_reference() {
        let diag = 0x0040_2010_0804_0200u64;
        let h8_ctx = Avx512BoardCtx::new(Square::H8.bitboard().bits(), diag);
        assert_eq!(h8_ctx.flip1(Square::A1), diag);
        assert_eq!(h8_ctx.flip1(Square::H8), 0);
        assert_eq!(h8_ctx.flip2_wide_load(Square::A1, Square::H8), (diag, 0));

        let mut rng = StdRng::seed_from_u64(0x5120_b0a4_dc78_f119);
        for _ in 0..1024 {
            let p: u64 = rng.random();
            let o = rng.random::<u64>() & !p;
            let ctx = Avx512BoardCtx::new(p, o);

            for sq in Square::iter() {
                assert_eq!(
                    ctx.flip1(sq),
                    reference_flip(sq, p, o),
                    "avx512 flip1 sq={sq:?} p={p:#018x} o={o:#018x}",
                );
            }

            let squares @ [sq1, sq2] = random_squares(&mut rng);
            let (a, b) = ctx.flip2_wide_load(sq1, sq2);
            assert_eq!(
                [a, b],
                squares.map(|sq| reference_flip(sq, p, o)),
                "avx512 flip2_wide_load squares={squares:?} p={p:#018x} o={o:#018x}",
            );
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_kernels_match_reference() {
        let diag = 0x0040_2010_0804_0200u64;
        assert_eq!(
            flip_avx2::flip(Square::A1, Square::H8.bitboard().bits(), diag),
            diag,
        );
        assert_eq!(
            flip_avx2::flip(Square::H8, Square::A1.bitboard().bits(), diag),
            diag,
        );

        let mut rng = StdRng::seed_from_u64(0xa7c2_f119_0000_0256);
        for _ in 0..1024 {
            let p: u64 = rng.random();
            let o = rng.random::<u64>() & !p;
            let ctx = flip_avx2::BoardCtx::new(p, o);

            for sq in Square::iter() {
                assert_eq!(
                    flip_avx2::flip(sq, p, o),
                    reference_flip(sq, p, o),
                    "avx2 flip sq={sq:?} p={p:#018x} o={o:#018x}",
                );
            }

            let sq3 @ [a0, a1, a2] = random_squares(&mut rng);
            let (f0, f1, f2) = ctx.flip3(a0, a1, a2);
            assert_eq!(
                [f0, f1, f2],
                sq3.map(|sq| reference_flip(sq, p, o)),
                "avx2 flip3 squares={sq3:?} p={p:#018x} o={o:#018x}",
            );

            let sq4 @ [b0, b1, b2, b3] = random_squares(&mut rng);
            let (g0, g1, g2, g3) = ctx.flip4(b0, b1, b2, b3);
            assert_eq!(
                [g0, g1, g2, g3],
                sq4.map(|sq| reference_flip(sq, p, o)),
                "avx2 flip4 squares={sq4:?} p={p:#018x} o={o:#018x}",
            );
        }
    }

    fn reference_flip(sq: Square, p: u64, o: u64) -> u64 {
        const DIRECTIONS: [(i32, i32); 8] = [
            (1, 0),
            (0, 1),
            (1, 1),
            (-1, 1),
            (-1, 0),
            (0, -1),
            (-1, -1),
            (1, -1),
        ];

        let sq_idx = sq.index() as i32;
        let x = sq_idx & 7;
        let y = sq_idx >> 3;
        let mut flipped = 0;

        for (dx, dy) in DIRECTIONS {
            let mut cx = x + dx;
            let mut cy = y + dy;
            let mut line = 0;

            while (0..8).contains(&cx) && (0..8).contains(&cy) {
                let bit = 1u64 << (cy * 8 + cx);
                if (o & bit) != 0 {
                    line |= bit;
                } else {
                    if line != 0 && (p & bit) != 0 {
                        flipped |= line;
                    }
                    break;
                }

                cx += dx;
                cy += dy;
            }
        }

        flipped
    }
}
