//! Bitboard operations and types.
//!
//! This module provides a [`Bitboard`] type that represents a 64-square Reversi board
//! using a single `u64`, where each bit corresponds to a square (bit 0 = A1, bit 63 = H8).

use crate::square::Square;

const A1_MASK: u64 = 0x0000000000000001;
const H1_MASK: u64 = 0x0000000000000080;
const A8_MASK: u64 = 0x0100000000000000;
const H8_MASK: u64 = 0x8000000000000000;

/// Bitboard mask representing the four corner squares.
const CORNER_MASK: u64 = A1_MASK | H1_MASK | A8_MASK | H8_MASK;
/// Horizontal: excludes files A and H.
const HORIZONTAL_MASK: u64 = 0x7E7E7E7E7E7E7E7E;
/// Vertical: excludes ranks 1 and 8.
const VERTICAL_MASK: u64 = 0x00FFFFFFFFFFFF00;
/// Diagonal: excludes all edge files and ranks.
const DIAGONAL_MASK: u64 = 0x007E7E7E7E7E7E00;

/// Newtype wrapper for a 64-bit bitboard (bit 0 = A1, bit 63 = H8).
#[must_use]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Bitboard(u64);

impl Bitboard {
    /// Creates a new bitboard from raw bits.
    #[inline(always)]
    pub const fn new(bits: u64) -> Self {
        Bitboard(bits)
    }

    /// Returns the raw 64-bit value.
    #[inline(always)]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Creates a bitboard with a single bit set at the given square.
    #[inline(always)]
    pub const fn from_square(sq: Square) -> Self {
        Bitboard(1 << sq as u8)
    }

    /// Returns a new bitboard with the bit at the given square set.
    #[inline(always)]
    pub fn with_square(self, sq: Square) -> Self {
        Bitboard(self.0 | sq.bitboard().0)
    }

    /// Checks whether the given square's bit is set.
    #[inline(always)]
    pub fn contains(self, sq: Square) -> bool {
        self.0 & sq.bitboard().0 != 0
    }

    /// Checks whether the bitboard has no bits set.
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the number of set bits (population count).
    #[inline(always)]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// Returns a new bitboard with the least significant bit cleared.
    #[inline(always)]
    pub const fn clear_lsb(self) -> Self {
        Bitboard(self.0 & self.0.wrapping_sub(1))
    }

    /// Returns the [`Square`] of the least significant set bit, or `None` if
    /// the bitboard is empty.
    #[inline(always)]
    pub fn lsb_square(self) -> Option<Square> {
        if self.is_empty() {
            return None;
        }
        Square::from_u8(self.0.trailing_zeros() as u8)
    }

    /// Flips the bitboard vertically (rank 1 ↔ rank 8, etc.).
    #[inline(always)]
    pub fn flip_vertical(self) -> Self {
        Bitboard(self.0.swap_bytes())
    }

    /// Flips the bitboard horizontally (file A ↔ file H, etc.).
    #[inline(always)]
    pub fn flip_horizontal(self) -> Self {
        const MASK1: u64 = 0x5555555555555555;
        const MASK2: u64 = 0x3333333333333333;
        const MASK3: u64 = 0x0f0f0f0f0f0f0f0f;

        let mut b = self.0;
        b = ((b >> 1) & MASK1) | ((b & MASK1) << 1);
        b = ((b >> 2) & MASK2) | ((b & MASK2) << 2);
        b = ((b >> 4) & MASK3) | ((b & MASK3) << 4);
        Bitboard(b)
    }

    /// Flips the bitboard along the A1-H8 diagonal.
    #[inline(always)]
    pub fn flip_diag_a1h8(self) -> Self {
        const MASK1: u64 = 0x5500550055005500;
        const MASK2: u64 = 0x3333000033330000;
        const MASK3: u64 = 0x0f0f0f0f00000000;

        let mut bits = self.0;
        bits = delta_swap(bits, MASK3, 28);
        bits = delta_swap(bits, MASK2, 14);
        bits = delta_swap(bits, MASK1, 7);
        Bitboard(bits)
    }

    /// Flips the bitboard along the A8-H1 diagonal.
    #[inline(always)]
    pub fn flip_diag_a8h1(self) -> Self {
        const MASK1: u64 = 0xaa00aa00aa00aa00;
        const MASK2: u64 = 0xcccc0000cccc0000;
        const MASK3: u64 = 0xf0f0f0f000000000;

        let mut bits = self.0;
        bits = delta_swap(bits, MASK3, 36);
        bits = delta_swap(bits, MASK2, 18);
        bits = delta_swap(bits, MASK1, 9);
        Bitboard(bits)
    }

    /// Rotates the bitboard 90 degrees clockwise.
    #[inline(always)]
    pub fn rotate_90_clockwise(self) -> Self {
        self.flip_diag_a8h1().flip_vertical()
    }

    /// Rotates the bitboard 180 degrees.
    #[inline(always)]
    pub fn rotate_180_clockwise(self) -> Self {
        Bitboard(self.0.reverse_bits())
    }

    /// Rotates the bitboard 270 degrees clockwise (90 degrees counter-clockwise).
    #[inline(always)]
    pub fn rotate_270_clockwise(self) -> Self {
        self.flip_diag_a1h8().flip_vertical()
    }

    /// Checks whether any bit is adjacent to `sq` in a bracketable direction.
    ///
    /// Edge-adjacent directions with no square beyond the adjacent bit are excluded
    /// because they cannot produce a legal Reversi flip.
    #[inline(always)]
    pub fn has_adjacent_bit(self, sq: Square) -> bool {
        /// Pre-computed masks for bracketable adjacent squares around each board position.
        /// Reference: <https://eukaryote.hateblo.jp/entry/2020/04/26/031246>
        #[rustfmt::skip]
        const NEIGHBOUR_MASK: [u64; 64] = [
            0x0000000000000302, 0x0000000000000604, 0x0000000000000e0a, 0x0000000000001c14,
            0x0000000000003828, 0x0000000000007050, 0x0000000000006020, 0x000000000000c040,
            0x0000000000030200, 0x0000000000060400, 0x00000000000e0a00, 0x00000000001c1400,
            0x0000000000382800, 0x0000000000705000, 0x0000000000602000, 0x0000000000c04000,
            0x0000000003020300, 0x0000000006040600, 0x000000000e0a0e00, 0x000000001c141c00,
            0x0000000038283800, 0x0000000070507000, 0x0000000060206000, 0x00000000c040c000,
            0x0000000302030000, 0x0000000604060000, 0x0000000e0a0e0000, 0x0000001c141c0000,
            0x0000003828380000, 0x0000007050700000, 0x0000006020600000, 0x000000c040c00000,
            0x0000030203000000, 0x0000060406000000, 0x00000e0a0e000000, 0x00001c141c000000,
            0x0000382838000000, 0x0000705070000000, 0x0000602060000000, 0x0000c040c0000000,
            0x0003020300000000, 0x0006040600000000, 0x000e0a0e00000000, 0x001c141c00000000,
            0x0038283800000000, 0x0070507000000000, 0x0060206000000000, 0x00c040c000000000,
            0x0002030000000000, 0x0004060000000000, 0x000a0e0000000000, 0x00141c0000000000,
            0x0028380000000000, 0x0050700000000000, 0x0020600000000000, 0x0040c00000000000,
            0x0203000000000000, 0x0406000000000000, 0x0a0e000000000000, 0x141c000000000000,
            0x2838000000000000, 0x5070000000000000, 0x2060000000000000, 0x40c0000000000000,
        ];

        (self.0 & NEIGHBOUR_MASK[sq.index()]) != 0
    }

    /// Returns the population count with corner squares weighted double.
    ///
    /// Reference: <https://github.com/abulmo/edax-reversi/blob/master/src/bit.c#L237>
    #[inline(always)]
    pub fn corner_weighted_count(self) -> u32 {
        self.count() + self.corners().count()
    }

    /// Returns a new bitboard with only the corner squares (A1, H1, A8, H8).
    #[inline(always)]
    pub const fn corners(self) -> Self {
        Bitboard(self.0 & CORNER_MASK)
    }

    /// Returns a new bitboard with corner squares cleared.
    #[inline(always)]
    pub const fn non_corners(self) -> Self {
        Bitboard(self.0 & !CORNER_MASK)
    }

    /// Returns an iterator over all set squares in LSB-first order.
    #[inline(always)]
    pub fn iter(self) -> BitboardIterator {
        BitboardIterator::new(self)
    }

    /// Returns a new bitboard after toggling the flipped discs.
    #[inline(always)]
    pub fn apply_flip(self, flipped: Bitboard) -> Bitboard {
        self ^ flipped
    }

    /// Returns the number of stable discs around corners.
    ///
    /// Counts corners plus adjacent edge squares that form stable groups.
    /// A corner is stable if occupied. An edge square adjacent to a corner
    /// is stable if both it and the corner are occupied by the same player.
    ///
    /// Reference: <https://github.com/abulmo/edax-reversi/blob/14f048c05ddfa385b6bf954a9c2905bbe677e9d3/src/board.c#L1453>
    #[inline(always)]
    pub fn corner_stability(self) -> u32 {
        let p = self.0;
        const A_FILE_CORNERS: u64 = A1_MASK | A8_MASK;
        const H_FILE_CORNERS: u64 = H1_MASK | H8_MASK;
        const RANK1_CORNERS: u64 = A1_MASK | H1_MASK;
        const RANK8_CORNERS: u64 = A8_MASK | H8_MASK;

        let stable: u64 = (((A_FILE_CORNERS & p) << 1)
            | ((H_FILE_CORNERS & p) >> 1)
            | ((RANK1_CORNERS & p) << 8)
            | ((RANK8_CORNERS & p) >> 8)
            | CORNER_MASK)
            & p;
        stable.count_ones()
    }

    /// Returns the legal moves for the player given the opponent's bitboard.
    ///
    /// Assumes `self` and `opponent` are disjoint (`(self & opponent).is_empty()`).
    #[inline(always)]
    pub fn legal_moves(self, opponent: Bitboard) -> Bitboard {
        Bitboard(legal_moves(self.0, opponent.0))
    }

    /// Returns both the legal moves and potential moves for the current player.
    ///
    /// Assumes `self` and `opponent` are disjoint (`(self & opponent).is_empty()`).
    #[inline(always)]
    pub fn legal_moves_and_potential(self, opponent: Bitboard) -> (Bitboard, Bitboard) {
        let (m, p) = legal_moves_and_potential(self.0, opponent.0);
        (Bitboard(m), Bitboard(p))
    }
}

// Operator trait implementations

impl std::ops::BitAnd for Bitboard {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self::Output {
        Bitboard(self.0 & rhs.0)
    }
}

impl std::ops::BitOr for Bitboard {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self::Output {
        Bitboard(self.0 | rhs.0)
    }
}

impl std::ops::BitXor for Bitboard {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self::Output {
        Bitboard(self.0 ^ rhs.0)
    }
}

impl std::ops::Not for Bitboard {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self::Output {
        Bitboard(!self.0)
    }
}

impl std::ops::Shl<u32> for Bitboard {
    type Output = Self;

    #[inline(always)]
    fn shl(self, rhs: u32) -> Self::Output {
        Bitboard(self.0 << rhs)
    }
}

impl std::ops::Shr<u32> for Bitboard {
    type Output = Self;

    #[inline(always)]
    fn shr(self, rhs: u32) -> Self::Output {
        Bitboard(self.0 >> rhs)
    }
}

impl std::ops::BitAndAssign for Bitboard {
    #[inline(always)]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl std::ops::BitOrAssign for Bitboard {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitXorAssign for Bitboard {
    #[inline(always)]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl std::ops::ShlAssign<u32> for Bitboard {
    #[inline(always)]
    fn shl_assign(&mut self, rhs: u32) {
        self.0 <<= rhs;
    }
}

impl std::ops::ShrAssign<u32> for Bitboard {
    #[inline(always)]
    fn shr_assign(&mut self, rhs: u32) {
        self.0 >>= rhs;
    }
}

// Conversion trait implementations

impl From<u64> for Bitboard {
    #[inline(always)]
    fn from(bits: u64) -> Self {
        Bitboard(bits)
    }
}

impl From<Bitboard> for u64 {
    #[inline(always)]
    fn from(bb: Bitboard) -> Self {
        bb.0
    }
}

impl From<Square> for Bitboard {
    #[inline(always)]
    fn from(sq: Square) -> Self {
        sq.bitboard()
    }
}

// Iterator support

impl IntoIterator for Bitboard {
    type Item = Square;
    type IntoIter = BitboardIterator;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        BitboardIterator::new(self)
    }
}

// Display trait

impl std::fmt::Display for Bitboard {
    /// Prints rank 1 first, like [`Board`](crate::board::Board).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for rank in 0..8 {
            for file in 0..8 {
                let sq = rank * 8 + file;
                if (self.0 >> sq) & 1 != 0 {
                    write!(f, "1")?;
                } else {
                    write!(f, ".")?;
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// Swaps bit pairs separated by `delta` positions where `mask` has bits set.
#[inline(always)]
fn delta_swap(bits: u64, mask: u64, delta: u32) -> u64 {
    let tmp = mask & (bits ^ (bits << delta));
    bits ^ tmp ^ (tmp >> delta)
}

/// An iterator that yields each set bit position in a bitboard as a [`Square`].
pub struct BitboardIterator {
    bitboard: Bitboard,
}

impl BitboardIterator {
    /// Creates a new [`BitboardIterator`].
    #[inline(always)]
    pub fn new(bitboard: Bitboard) -> BitboardIterator {
        BitboardIterator { bitboard }
    }
}

impl Iterator for BitboardIterator {
    type Item = Square;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let square = self.bitboard.lsb_square()?;
        self.bitboard = self.bitboard.clear_lsb();
        Some(square)
    }
}

/// Returns the legal moves for the player.
///
/// Assumes `player` and `opponent` are disjoint (`player & opponent == 0`).
///
/// Reference: <https://github.com/abulmo/edax-reversi/blob/14f048c05ddfa385b6bf954a9c2905bbe677e9d3/src/board.c#L822>
#[inline(always)]
fn legal_moves(player: u64, opponent: u64) -> u64 {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512vl") => {
            // SAFETY: `avx512vl` is enabled at compile time by the `cfg_select!` guard.
            unsafe { legal_moves_avx512(player, opponent) }
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            // SAFETY: `avx2` is enabled at compile time by the `cfg_select!` guard.
            unsafe { legal_moves_avx2(player, opponent) }
        }
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "sha3"
        ) => {
            // SAFETY: `neon` and `sha3` are enabled at compile time by the `cfg_select!` guard.
            unsafe { legal_moves_neon_sha3(player, opponent) }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            // SAFETY: `neon` is enabled at compile time by the `cfg_select!` guard.
            unsafe { legal_moves_neon(player, opponent) }
        }
        _ => legal_moves_portable(player, opponent),
    }
}

/// Reduces a 256-bit vector to a single `u64` by OR-ing all four 64-bit lanes.
#[cfg(target_arch = "x86_64")]
macro_rules! horizontal_or_u64 {
    ($mm:expr) => {{
        let mm = $mm;
        let m128 = _mm_or_si128(_mm256_castsi256_si128(mm), _mm256_extracti128_si256(mm, 1));
        _mm_cvtsi128_si64(_mm_or_si128(m128, _mm_shuffle_epi32(m128, 0x4e))) as u64
    }};
}

/// Reduces two 256-bit vectors in parallel.
///
/// Returns `(or(a lanes), or(b lanes))`. `legal_moves_and_potential_*` already
/// has both vectors live; interleaving their lanes avoids doing two independent
/// horizontal reductions on the hot combined path.
#[cfg(target_arch = "x86_64")]
macro_rules! horizontal_or2_u64 {
    ($a:expr, $b:expr) => {{
        let (a, b) = ($a, $b);
        let lo = _mm256_unpacklo_epi64(a, b);
        let hi = _mm256_unpackhi_epi64(a, b);
        let pairs = _mm256_or_si256(lo, hi);
        let m128 = _mm_or_si128(
            _mm256_castsi256_si128(pairs),
            _mm256_extracti128_si256(pairs, 1),
        );
        (
            _mm_cvtsi128_si64(m128) as u64,
            _mm_cvtsi128_si64(_mm_shuffle_epi32(m128, 0x4e)) as u64,
        )
    }};
}

/// Reduces two 512-bit vectors in parallel.
///
/// Returns `(or(a lanes), or(b lanes))`. Interleaving the two vectors first
/// keeps both reductions in one instruction chain.
#[cfg(target_arch = "x86_64")]
macro_rules! horizontal_or2_zmm_u64 {
    ($a:expr, $b:expr) => {{
        let (a, b) = ($a, $b);
        let lo = _mm512_unpacklo_epi64(a, b);
        let hi = _mm512_unpackhi_epi64(a, b);
        let pairs = _mm512_or_si512(lo, hi);
        let m256 = _mm256_or_si256(
            _mm512_castsi512_si256(pairs),
            _mm512_extracti64x4_epi64::<1>(pairs),
        );
        let m128 = _mm_or_si128(
            _mm256_castsi256_si128(m256),
            _mm256_extracti128_si256(m256, 1),
        );
        (
            _mm_cvtsi128_si64(m128) as u64,
            _mm_cvtsi128_si64(_mm_shuffle_epi32(m128, 0x4e)) as u64,
        )
    }};
}

/// AVX-512-optimized implementation of `legal_moves`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl")]
#[inline]
#[allow(dead_code)]
fn legal_moves_avx512(player: u64, opponent: u64) -> u64 {
    use std::arch::x86_64::*;

    let sh = _mm256_set_epi64x(7, 9, 8, 1);
    let masks = _mm256_set_epi64x(
        DIAGONAL_MASK as i64,
        DIAGONAL_MASK as i64,
        VERTICAL_MASK as i64,
        HORIZONTAL_MASK as i64,
    );

    let empty = !(player | opponent);

    let pp = _mm256_set1_epi64x(player as i64);
    let oo = _mm256_set1_epi64x(opponent as i64);

    let masked_oo = _mm256_and_si256(oo, masks);

    let mut fl = _mm256_and_si256(masked_oo, _mm256_sllv_epi64(pp, sh));
    let mut fr = _mm256_and_si256(masked_oo, _mm256_srlv_epi64(pp, sh));

    fl = _mm256_ternarylogic_epi64(fl, masked_oo, _mm256_sllv_epi64(fl, sh), 0xF8);
    fr = _mm256_ternarylogic_epi64(fr, masked_oo, _mm256_srlv_epi64(fr, sh), 0xF8);

    let pre_l = _mm256_and_si256(masked_oo, _mm256_sllv_epi64(masked_oo, sh));
    let pre_r = _mm256_srlv_epi64(pre_l, sh);

    let sh2 = _mm256_add_epi64(sh, sh);

    fl = _mm256_ternarylogic_epi64(fl, pre_l, _mm256_sllv_epi64(fl, sh2), 0xF8);
    fr = _mm256_ternarylogic_epi64(fr, pre_r, _mm256_srlv_epi64(fr, sh2), 0xF8);

    fl = _mm256_ternarylogic_epi64(fl, pre_l, _mm256_sllv_epi64(fl, sh2), 0xF8);
    fr = _mm256_ternarylogic_epi64(fr, pre_r, _mm256_srlv_epi64(fr, sh2), 0xF8);

    let mm = _mm256_or_si256(_mm256_sllv_epi64(fl, sh), _mm256_srlv_epi64(fr, sh));
    let moves = horizontal_or_u64!(mm);

    moves & empty
}

/// AVX2-optimized implementation of `legal_moves`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(dead_code)]
fn legal_moves_avx2(player: u64, opponent: u64) -> u64 {
    use std::arch::x86_64::*;

    let sh = _mm256_set_epi64x(7, 9, 8, 1);
    let masks = _mm256_set_epi64x(
        DIAGONAL_MASK as i64,
        DIAGONAL_MASK as i64,
        VERTICAL_MASK as i64,
        HORIZONTAL_MASK as i64,
    );

    let empty = !(player | opponent);

    let pp = _mm256_set1_epi64x(player as i64);
    let oo = _mm256_set1_epi64x(opponent as i64);
    let masked_oo = _mm256_and_si256(oo, masks);

    let mut fl = _mm256_and_si256(masked_oo, _mm256_sllv_epi64(pp, sh));
    let mut fr = _mm256_and_si256(masked_oo, _mm256_srlv_epi64(pp, sh));

    fl = _mm256_or_si256(fl, _mm256_and_si256(masked_oo, _mm256_sllv_epi64(fl, sh)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(masked_oo, _mm256_srlv_epi64(fr, sh)));

    let pre_l = _mm256_and_si256(masked_oo, _mm256_sllv_epi64(masked_oo, sh));
    let pre_r = _mm256_srlv_epi64(pre_l, sh);

    let shift2 = _mm256_add_epi64(sh, sh);

    fl = _mm256_or_si256(fl, _mm256_and_si256(pre_l, _mm256_sllv_epi64(fl, shift2)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(pre_r, _mm256_srlv_epi64(fr, shift2)));

    fl = _mm256_or_si256(fl, _mm256_and_si256(pre_l, _mm256_sllv_epi64(fl, shift2)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(pre_r, _mm256_srlv_epi64(fr, shift2)));

    let mm = _mm256_or_si256(_mm256_sllv_epi64(fl, sh), _mm256_srlv_epi64(fr, sh));
    let moves = horizontal_or_u64!(mm);

    moves & empty
}

/// AArch64 NEON implementation of `legal_moves` using SHA3 `bcax` and `eor3`.
///
/// Uses NEON for the two diagonal directions and scalar code for horizontal and
/// vertical scans.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "sha3"
))]
#[target_feature(enable = "neon,sha3")]
#[inline]
#[allow(dead_code)]
fn legal_moves_neon_sha3(player: u64, opponent: u64) -> u64 {
    use std::arch::aarch64::*;

    let h_opp = opponent & HORIZONTAL_MASK;

    let pv = vdupq_n_u64(player);
    let mv = vdupq_n_u64(h_opp);
    let sh = vcombine_s64(vdup_n_s64(7), vdup_n_s64(9));
    let sh_neg = vcombine_s64(vdup_n_s64(-7), vdup_n_s64(-9));
    let sh2 = vcombine_s64(vdup_n_s64(14), vdup_n_s64(18));
    let sh2_neg = vcombine_s64(vdup_n_s64(-14), vdup_n_s64(-18));

    let pre = vandq_u64(mv, vshlq_u64(mv, sh));
    let pre_neg = vshlq_u64(pre, sh_neg);

    let mut fl = vandq_u64(mv, vshlq_u64(pv, sh));
    let mut fr = vandq_u64(mv, vshlq_u64(pv, sh_neg));

    // When `player & opponent == 0`, the squares added here are disjoint from
    // `fl`/`fr`, so the OR is an XOR and can use one `bcax` (`a ^ (b & ~c)`).
    let nmv = vdupq_n_u64(!h_opp);
    fl = vbcaxq_u64(fl, vshlq_u64(fl, sh), nmv);
    fr = vbcaxq_u64(fr, vshlq_u64(fr, sh_neg), nmv);

    // When `player & opponent == 0`, distances {1,2} (`fl`), {3,4} (`fl2`), and
    // {5,6} (`fl4`) are pairwise disjoint (each bit in `fl2`/`fl4` has only
    // opponent discs at the preceding 2/4 steps), so one `eor3` combines all three.
    let fl2 = vandq_u64(pre, vshlq_u64(fl, sh2));
    let fl4 = vandq_u64(pre, vshlq_u64(fl2, sh2));
    fl = veor3q_u64(fl, fl2, fl4);

    let fr2 = vandq_u64(pre_neg, vshlq_u64(fr, sh2_neg));
    let fr4 = vandq_u64(pre_neg, vshlq_u64(fr2, sh2_neg));
    fr = veor3q_u64(fr, fr2, fr4);

    let md = vorrq_u64(vshlq_u64(fl, sh), vshlq_u64(fr, sh_neg));
    let diag = vgetq_lane_u64::<0>(md) | vgetq_lane_u64::<1>(md);

    finish_legal_moves_neon(player, opponent, h_opp, diag)
}

/// AArch64 NEON implementation of `legal_moves` without SHA3 instructions.
///
/// Uses NEON for the two diagonal directions and scalar code for horizontal and
/// vertical scans.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
#[inline]
#[allow(dead_code)]
fn legal_moves_neon(player: u64, opponent: u64) -> u64 {
    use std::arch::aarch64::*;

    let h_opp = opponent & HORIZONTAL_MASK;

    // Both diagonal lanes use the horizontal mask to prevent file wraparound.
    let pv = vdupq_n_u64(player);
    let mv = vdupq_n_u64(h_opp);
    let sh = vcombine_s64(vdup_n_s64(7), vdup_n_s64(9));
    let sh_neg = vcombine_s64(vdup_n_s64(-7), vdup_n_s64(-9));
    let sh2 = vcombine_s64(vdup_n_s64(14), vdup_n_s64(18));
    let sh2_neg = vcombine_s64(vdup_n_s64(-14), vdup_n_s64(-18));

    let pre = vandq_u64(mv, vshlq_u64(mv, sh));
    // (m & (m << s)) >> s == m & (m >> s).
    let pre_neg = vshlq_u64(pre, sh_neg);

    let mut fl = vandq_u64(mv, vshlq_u64(pv, sh));
    let mut fr = vandq_u64(mv, vshlq_u64(pv, sh_neg));

    fl = vorrq_u64(fl, vandq_u64(mv, vshlq_u64(fl, sh)));
    fr = vorrq_u64(fr, vandq_u64(mv, vshlq_u64(fr, sh_neg)));

    // Each step extends the run by up to two discs, from two to four to six;
    // chaining `fl2 -> fl4` directly removes an OR from the critical path.
    let fl2 = vandq_u64(pre, vshlq_u64(fl, sh2));
    let fl4 = vandq_u64(pre, vshlq_u64(fl2, sh2));
    fl = vorrq_u64(vorrq_u64(fl, fl2), fl4);

    let fr2 = vandq_u64(pre_neg, vshlq_u64(fr, sh2_neg));
    let fr4 = vandq_u64(pre_neg, vshlq_u64(fr2, sh2_neg));
    fr = vorrq_u64(vorrq_u64(fr, fr2), fr4);

    let md = vorrq_u64(vshlq_u64(fl, sh), vshlq_u64(fr, sh_neg));
    let diag = vgetq_lane_u64::<0>(md) | vgetq_lane_u64::<1>(md);

    finish_legal_moves_neon(player, opponent, h_opp, diag)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn finish_legal_moves_neon(player: u64, opponent: u64, h_opp: u64, diag: u64) -> u64 {
    let empty = !(player | opponent);

    // Bit reversal lets the same carry trick scan both horizontal directions.
    let rp = player.reverse_bits();
    let rh = h_opp.reverse_bits();
    let mut moves = h_opp.wrapping_add(h_opp & (player << 1));
    moves |= rh.wrapping_add(rh & (rp << 1)).reverse_bits();

    // Vertical runs use a parallel-prefix fill; feeding `t2` directly into `t4`
    // takes the first OR off the critical path.
    let mut flip8 = opponent & (player << 8);
    flip8 |= opponent & (flip8 << 8);
    let mut pre8 = opponent & (opponent << 8);
    let t2 = pre8 & (flip8 << 16);
    let t4 = pre8 & (t2 << 16);
    flip8 |= t2 | t4;
    moves |= flip8 << 8;

    flip8 = opponent & (player >> 8);
    flip8 |= opponent & (flip8 >> 8);
    pre8 >>= 8;
    let t2 = pre8 & (flip8 >> 16);
    let t4 = pre8 & (t2 >> 16);
    flip8 |= t2 | t4;
    moves |= flip8 >> 8;

    (moves | diag) & empty
}

/// Portable scalar implementation of `legal_moves`.
#[inline(always)]
#[allow(dead_code)]
fn legal_moves_portable(player: u64, opponent: u64) -> u64 {
    let h_opp = opponent & HORIZONTAL_MASK;

    let mut flip7 = h_opp & (player << 7);
    let mut flip9 = h_opp & (player << 9);
    let mut flip8 = opponent & (player << 8);
    let mut flip1 = h_opp & (player << 1);

    flip7 |= h_opp & (flip7 << 7);
    flip9 |= h_opp & (flip9 << 9);
    flip8 |= opponent & (flip8 << 8);
    let mut moves = h_opp.wrapping_add(flip1);

    let mut pre7 = h_opp & (h_opp << 7);
    let mut pre9 = h_opp & (h_opp << 9);
    let mut pre8 = opponent & (opponent << 8);

    flip7 |= pre7 & (flip7 << 14);
    flip9 |= pre9 & (flip9 << 18);
    flip8 |= pre8 & (flip8 << 16);
    flip7 |= pre7 & (flip7 << 14);
    flip9 |= pre9 & (flip9 << 18);
    flip8 |= pre8 & (flip8 << 16);

    moves |= (flip7 << 7) | (flip9 << 9) | (flip8 << 8);

    flip7 = h_opp & (player >> 7);
    flip9 = h_opp & (player >> 9);
    flip8 = opponent & (player >> 8);
    flip1 = h_opp & (player >> 1);

    flip7 |= h_opp & (flip7 >> 7);
    flip9 |= h_opp & (flip9 >> 9);
    flip8 |= opponent & (flip8 >> 8);
    flip1 |= h_opp & (flip1 >> 1);

    pre7 >>= 7;
    pre9 >>= 9;
    pre8 >>= 8;
    let pre1 = h_opp & (h_opp >> 1);

    flip7 |= pre7 & (flip7 >> 14);
    flip9 |= pre9 & (flip9 >> 18);
    flip8 |= pre8 & (flip8 >> 16);
    flip1 |= pre1 & (flip1 >> 2);
    flip7 |= pre7 & (flip7 >> 14);
    flip9 |= pre9 & (flip9 >> 18);
    flip8 |= pre8 & (flip8 >> 16);
    flip1 |= pre1 & (flip1 >> 2);

    moves |= (flip7 >> 7) | (flip9 >> 9) | (flip8 >> 8) | (flip1 >> 1);
    moves & !(player | opponent)
}

/// Returns both legal and potential moves for the current player.
///
/// A potential move is an empty square next to an opponent disc with room
/// for at least one more square beyond that disc in the same direction.
///
/// Assumes `player` and `opponent` are disjoint (`player & opponent == 0`).
#[inline(always)]
fn legal_moves_and_potential(player: u64, opponent: u64) -> (u64, u64) {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512vl") => {
            // SAFETY: `avx512vl` is enabled at compile time by the `cfg_select!` guard.
            unsafe { legal_moves_and_potential_avx512(player, opponent) }
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            // SAFETY: `avx2` is enabled at compile time by the `cfg_select!` guard.
            unsafe { legal_moves_and_potential_avx2(player, opponent) }
        }
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "sha3"
        ) => {
            // SAFETY: `neon` and `sha3` are enabled at compile time by the `cfg_select!` guard.
            unsafe { legal_moves_and_potential_neon_sha3(player, opponent) }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            // SAFETY: `neon` is enabled at compile time by the `cfg_select!` guard.
            unsafe { legal_moves_and_potential_neon(player, opponent) }
        }
        _ => legal_moves_and_potential_portable(player, opponent),
    }
}

/// AVX-512-optimized implementation of `legal_moves_and_potential`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl")]
#[inline]
#[allow(dead_code)]
fn legal_moves_and_potential_avx512(player: u64, opponent: u64) -> (u64, u64) {
    use std::arch::x86_64::*;

    // Positive counts in the low half and their modulo-64 negatives in the
    // high half let one rotate propagate both directions. The edge masks make
    // the wrapped rotate bits equivalent to zeros from logical shifts.
    let sh = _mm512_set_epi64(57, 55, 56, 63, 7, 9, 8, 1);
    let masks = _mm512_set_epi64(
        DIAGONAL_MASK as i64,
        DIAGONAL_MASK as i64,
        VERTICAL_MASK as i64,
        HORIZONTAL_MASK as i64,
        DIAGONAL_MASK as i64,
        DIAGONAL_MASK as i64,
        VERTICAL_MASK as i64,
        HORIZONTAL_MASK as i64,
    );
    let empty = !(player | opponent);

    let pp = _mm512_set1_epi64(player as i64);
    let oo = _mm512_set1_epi64(opponent as i64);

    let masked_oo = _mm512_and_si512(oo, masks);
    let potential_mm = _mm512_rolv_epi64(masked_oo, sh);

    let mut flips = _mm512_and_si512(masked_oo, _mm512_rolv_epi64(pp, sh));
    flips = _mm512_ternarylogic_epi64(flips, masked_oo, _mm512_rolv_epi64(flips, sh), 0xF8);

    let pre = _mm512_and_si512(masked_oo, potential_mm);
    let sh2 = _mm512_add_epi64(sh, sh);
    flips = _mm512_ternarylogic_epi64(flips, pre, _mm512_rolv_epi64(flips, sh2), 0xF8);
    flips = _mm512_ternarylogic_epi64(flips, pre, _mm512_rolv_epi64(flips, sh2), 0xF8);

    let moves_mm = _mm512_rolv_epi64(flips, sh);
    let (moves, potential) = horizontal_or2_zmm_u64!(moves_mm, potential_mm);

    (moves & empty, potential & empty)
}

/// AVX2-optimized implementation of `legal_moves_and_potential`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(dead_code)]
fn legal_moves_and_potential_avx2(player: u64, opponent: u64) -> (u64, u64) {
    use std::arch::x86_64::*;

    let sh = _mm256_set_epi64x(7, 9, 8, 1);
    let masks = _mm256_set_epi64x(
        DIAGONAL_MASK as i64,
        DIAGONAL_MASK as i64,
        VERTICAL_MASK as i64,
        HORIZONTAL_MASK as i64,
    );
    let empty = !(player | opponent);

    let pp = _mm256_set1_epi64x(player as i64);
    let oo = _mm256_set1_epi64x(opponent as i64);
    let masked_oo = _mm256_and_si256(oo, masks);
    let potential_mm = _mm256_or_si256(
        _mm256_sllv_epi64(masked_oo, sh),
        _mm256_srlv_epi64(masked_oo, sh),
    );

    let mut fl = _mm256_and_si256(masked_oo, _mm256_sllv_epi64(pp, sh));
    let mut fr = _mm256_and_si256(masked_oo, _mm256_srlv_epi64(pp, sh));

    fl = _mm256_or_si256(fl, _mm256_and_si256(masked_oo, _mm256_sllv_epi64(fl, sh)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(masked_oo, _mm256_srlv_epi64(fr, sh)));

    let pre_l = _mm256_and_si256(masked_oo, _mm256_sllv_epi64(masked_oo, sh));
    let pre_r = _mm256_srlv_epi64(pre_l, sh);

    let shift2 = _mm256_add_epi64(sh, sh);

    fl = _mm256_or_si256(fl, _mm256_and_si256(pre_l, _mm256_sllv_epi64(fl, shift2)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(pre_r, _mm256_srlv_epi64(fr, shift2)));

    fl = _mm256_or_si256(fl, _mm256_and_si256(pre_l, _mm256_sllv_epi64(fl, shift2)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(pre_r, _mm256_srlv_epi64(fr, shift2)));

    let mm = _mm256_or_si256(_mm256_sllv_epi64(fl, sh), _mm256_srlv_epi64(fr, sh));
    let (moves, potential) = horizontal_or2_u64!(mm, potential_mm);

    (moves & empty, potential & empty)
}

/// AArch64 NEON implementation of `legal_moves_and_potential` using SHA3 `bcax` and `eor3`.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "sha3"
))]
#[target_feature(enable = "neon,sha3")]
#[inline]
#[allow(dead_code)]
fn legal_moves_and_potential_neon_sha3(player: u64, opponent: u64) -> (u64, u64) {
    use std::arch::aarch64::*;

    let h_opp = opponent & HORIZONTAL_MASK;
    let d_opp = opponent & DIAGONAL_MASK;

    let pv = vdupq_n_u64(player);
    let mv = vdupq_n_u64(h_opp);
    let dd = vdupq_n_u64(d_opp);
    let sh = vcombine_s64(vdup_n_s64(7), vdup_n_s64(9));
    let sh_neg = vcombine_s64(vdup_n_s64(-7), vdup_n_s64(-9));
    let sh2 = vcombine_s64(vdup_n_s64(14), vdup_n_s64(18));
    let sh2_neg = vcombine_s64(vdup_n_s64(-14), vdup_n_s64(-18));

    let pre = vandq_u64(mv, vshlq_u64(mv, sh));
    let pre_neg = vshlq_u64(pre, sh_neg);

    let mut fl = vandq_u64(mv, vshlq_u64(pv, sh));
    let mut fr = vandq_u64(mv, vshlq_u64(pv, sh_neg));

    // When `player & opponent == 0`, the squares added here are disjoint from
    // `fl`/`fr`, so the OR is an XOR and can use one `bcax` (`a ^ (b & ~c)`).
    let nmv = vdupq_n_u64(!h_opp);
    fl = vbcaxq_u64(fl, vshlq_u64(fl, sh), nmv);
    fr = vbcaxq_u64(fr, vshlq_u64(fr, sh_neg), nmv);

    // Distances {1,2}, {3,4}, and {5,6} are pairwise disjoint when `player & opponent == 0`.
    let fl2 = vandq_u64(pre, vshlq_u64(fl, sh2));
    let fl4 = vandq_u64(pre, vshlq_u64(fl2, sh2));
    fl = veor3q_u64(fl, fl2, fl4);

    let fr2 = vandq_u64(pre_neg, vshlq_u64(fr, sh2_neg));
    let fr4 = vandq_u64(pre_neg, vshlq_u64(fr2, sh2_neg));
    fr = veor3q_u64(fr, fr2, fr4);

    let md = vorrq_u64(vshlq_u64(fl, sh), vshlq_u64(fr, sh_neg));
    let pd = vorrq_u64(vshlq_u64(dd, sh), vshlq_u64(dd, sh_neg));

    // Interleave so lane 0 carries both diagonal-move halves and lane 1 carries
    // both diagonal-potential halves, reducing both with one OR and two extracts.
    let comb = vorrq_u64(vzip1q_u64(md, pd), vzip2q_u64(md, pd));
    let diag = vgetq_lane_u64::<0>(comb);
    let pot_diag = vgetq_lane_u64::<1>(comb);

    finish_legal_moves_and_potential_neon(player, opponent, h_opp, diag, pot_diag)
}

/// AArch64 NEON implementation of `legal_moves_and_potential` without SHA3.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
#[inline]
#[allow(dead_code)]
fn legal_moves_and_potential_neon(player: u64, opponent: u64) -> (u64, u64) {
    use std::arch::aarch64::*;

    let h_opp = opponent & HORIZONTAL_MASK;
    let d_opp = opponent & DIAGONAL_MASK;

    let pv = vdupq_n_u64(player);
    let mv = vdupq_n_u64(h_opp);
    let dd = vdupq_n_u64(d_opp);
    let sh = vcombine_s64(vdup_n_s64(7), vdup_n_s64(9));
    let sh_neg = vcombine_s64(vdup_n_s64(-7), vdup_n_s64(-9));
    let sh2 = vcombine_s64(vdup_n_s64(14), vdup_n_s64(18));
    let sh2_neg = vcombine_s64(vdup_n_s64(-14), vdup_n_s64(-18));

    let pre = vandq_u64(mv, vshlq_u64(mv, sh));
    let pre_neg = vshlq_u64(pre, sh_neg);

    let mut fl = vandq_u64(mv, vshlq_u64(pv, sh));
    let mut fr = vandq_u64(mv, vshlq_u64(pv, sh_neg));

    fl = vorrq_u64(fl, vandq_u64(mv, vshlq_u64(fl, sh)));
    fr = vorrq_u64(fr, vandq_u64(mv, vshlq_u64(fr, sh_neg)));

    let fl2 = vandq_u64(pre, vshlq_u64(fl, sh2));
    let fl4 = vandq_u64(pre, vshlq_u64(fl2, sh2));
    fl = vorrq_u64(vorrq_u64(fl, fl2), fl4);

    let fr2 = vandq_u64(pre_neg, vshlq_u64(fr, sh2_neg));
    let fr4 = vandq_u64(pre_neg, vshlq_u64(fr2, sh2_neg));
    fr = vorrq_u64(vorrq_u64(fr, fr2), fr4);

    let md = vorrq_u64(vshlq_u64(fl, sh), vshlq_u64(fr, sh_neg));
    let pd = vorrq_u64(vshlq_u64(dd, sh), vshlq_u64(dd, sh_neg));

    // Interleave so lane 0 carries both diagonal-move halves and lane 1 carries
    // both diagonal-potential halves, reducing both with one OR and two extracts.
    let comb = vorrq_u64(vzip1q_u64(md, pd), vzip2q_u64(md, pd));
    let diag = vgetq_lane_u64::<0>(comb);
    let pot_diag = vgetq_lane_u64::<1>(comb);

    finish_legal_moves_and_potential_neon(player, opponent, h_opp, diag, pot_diag)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn finish_legal_moves_and_potential_neon(
    player: u64,
    opponent: u64,
    h_opp: u64,
    diag: u64,
    pot_diag: u64,
) -> (u64, u64) {
    let legal = finish_legal_moves_neon(player, opponent, h_opp, diag);
    let empty = !(player | opponent);

    let v_opp = opponent & VERTICAL_MASK;
    let pot_hv = (h_opp << 1) | (h_opp >> 1) | (v_opp << 8) | (v_opp >> 8);

    (legal, (pot_hv | pot_diag) & empty)
}

/// Portable scalar implementation of `legal_moves_and_potential`.
#[inline(always)]
#[allow(dead_code)]
fn legal_moves_and_potential_portable(player: u64, opponent: u64) -> (u64, u64) {
    let empty = !(player | opponent);
    let h_opp = opponent & HORIZONTAL_MASK;
    let v_opp = opponent & VERTICAL_MASK;
    let d_opp = opponent & DIAGONAL_MASK;
    let potential = ((h_opp << 1)
        | (h_opp >> 1)
        | (v_opp << 8)
        | (v_opp >> 8)
        | (d_opp << 7)
        | (d_opp >> 7)
        | (d_opp << 9)
        | (d_opp >> 9))
        & empty;

    (legal_moves_portable(player, opponent), potential)
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;

    const SAMPLE_BOARDS: [Bitboard; 9] = [
        Bitboard::new(0),
        Bitboard::new(u64::MAX),
        Bitboard::new(CORNER_MASK),
        Bitboard::new(0x8040_2010_0804_0201),
        Bitboard::new(0x0102_0408_1020_4080),
        Bitboard::new(0x00FF_0000_0000_FF00),
        Bitboard::new(0xAA55_AA55_55AA_55AA),
        Bitboard::new(0x1234_5678_9ABC_DEF0),
        Bitboard::new(0x0000_0018_2442_8100),
    ];

    fn bitboard_from_squares(squares: &[Square]) -> Bitboard {
        squares.iter().fold(Bitboard::new(0), |bitboard, &square| {
            bitboard | square.bitboard()
        })
    }

    fn expected_squares(bits: u64) -> Vec<Square> {
        (0..64)
            .filter(|&index| bits & (1u64 << index) != 0)
            .map(|index| Square::from_u8(index).unwrap())
            .collect()
    }

    fn bit_at(file: u8, rank: u8) -> u64 {
        1u64 << (u32::from(rank) * 8 + u32::from(file))
    }

    fn transform_bits<F>(bits: u64, transform: F) -> u64
    where
        F: Fn(u8, u8) -> (u8, u8),
    {
        let mut transformed = 0;

        for rank in 0u8..8 {
            for file in 0u8..8 {
                let bit = bit_at(file, rank);
                if bits & bit == 0 {
                    continue;
                }

                let (transformed_file, transformed_rank) = transform(file, rank);
                transformed |= bit_at(transformed_file, transformed_rank);
            }
        }

        transformed
    }

    fn reference_bracketable_adjacent_mask(square: Square) -> u64 {
        let file = square.file() as i8;
        let rank = square.rank() as i8;
        let mut mask = 0;

        for rank_delta in -1i8..=1 {
            for file_delta in -1i8..=1 {
                if file_delta == 0 && rank_delta == 0 {
                    continue;
                }

                let adjacent_file = file + file_delta;
                let adjacent_rank = rank + rank_delta;
                let beyond_file = adjacent_file + file_delta;
                let beyond_rank = adjacent_rank + rank_delta;
                if (0..8).contains(&adjacent_file)
                    && (0..8).contains(&adjacent_rank)
                    && (0..8).contains(&beyond_file)
                    && (0..8).contains(&beyond_rank)
                {
                    mask |= bit_at(adjacent_file as u8, adjacent_rank as u8);
                }
            }
        }

        mask
    }

    fn reference_corner_stability(board: Bitboard) -> u32 {
        const CORNER_NEIGHBORS: [(Square, [Square; 2]); 4] = [
            (Square::A1, [Square::B1, Square::A2]),
            (Square::H1, [Square::G1, Square::H2]),
            (Square::A8, [Square::B8, Square::A7]),
            (Square::H8, [Square::G8, Square::H7]),
        ];

        let mut stable = Bitboard::new(0);
        for (corner, neighbors) in CORNER_NEIGHBORS {
            if !board.contains(corner) {
                continue;
            }

            stable = stable.with_square(corner);
            for neighbor in neighbors {
                if board.contains(neighbor) {
                    stable = stable.with_square(neighbor);
                }
            }
        }

        stable.count()
    }

    fn assert_transform_matches_reference<F>(
        name: &str,
        actual: fn(Bitboard) -> Bitboard,
        reference: F,
    ) where
        F: Fn(u8, u8) -> (u8, u8),
    {
        for board in SAMPLE_BOARDS {
            let expected = transform_bits(board.bits(), &reference);
            assert_eq!(
                actual(board).bits(),
                expected,
                "{name} mismatch for board {:016x}",
                board.bits()
            );
        }
    }

    #[test]
    fn iterators_yield_all_squares_in_lsb_order() {
        for board in SAMPLE_BOARDS {
            let expected = expected_squares(board.bits());
            let from_iter_method: Vec<Square> = board.iter().collect();
            let from_into_iter: Vec<Square> = board.into_iter().collect();
            let reconstructed = from_iter_method
                .iter()
                .fold(Bitboard::new(0), |bitboard, &square| {
                    bitboard.with_square(square)
                });

            assert_eq!(
                from_iter_method,
                expected,
                "iter() for {:016x}",
                board.bits()
            );
            assert_eq!(
                from_into_iter,
                expected,
                "IntoIterator for {:016x}",
                board.bits()
            );
            assert_eq!(
                reconstructed,
                board,
                "reconstructed board for {:016x}",
                board.bits()
            );
        }
    }

    #[test]
    fn corner_stability_counts_occupied_corners_and_immediate_edge_neighbors() {
        let explicit_cases = [
            Bitboard::new(0),
            Square::D4.bitboard(),
            bitboard_from_squares(&[Square::A1]),
            bitboard_from_squares(&[Square::A1, Square::B1, Square::A2, Square::B2]),
            bitboard_from_squares(&[Square::A1, Square::B1, Square::C1, Square::A2, Square::A3]),
            Bitboard::new(u64::MAX),
        ];

        for board in SAMPLE_BOARDS.into_iter().chain(explicit_cases) {
            assert_eq!(
                board.corner_stability(),
                reference_corner_stability(board),
                "corner_stability for {:016x}",
                board.bits()
            );
        }

        assert_eq!(Bitboard::new(u64::MAX).corner_stability(), 12);
    }

    #[test]
    fn display_prints_rank_one_first_with_exact_board_shape() {
        let board =
            bitboard_from_squares(&[Square::A1, Square::D4, Square::E5, Square::A8, Square::H8]);

        assert_eq!(
            format!("{board}"),
            "1.......\n........\n........\n...1....\n....1...\n........\n........\n1......1\n"
        );
    }

    #[test]
    fn bracketable_adjacency_matches_coordinate_reference_for_every_square_pair() {
        for target in Square::iter() {
            let adjacent_mask = reference_bracketable_adjacent_mask(target);
            assert!(!target.bitboard().has_adjacent_bit(target));
            assert_eq!(
                Bitboard::new(adjacent_mask).has_adjacent_bit(target),
                adjacent_mask != 0
            );

            for source in Square::iter() {
                let expected = adjacent_mask & source.bitboard().bits() != 0;
                assert_eq!(
                    source.bitboard().has_adjacent_bit(target),
                    expected,
                    "source={source:?}, target={target:?}"
                );
            }
        }

        let d4_non_neighbors =
            !(reference_bracketable_adjacent_mask(Square::D4) | Square::D4.bitboard().bits());
        assert!(!Bitboard::new(d4_non_neighbors).has_adjacent_bit(Square::D4));
    }

    #[test]
    fn geometric_transforms_match_coordinate_reference() {
        assert_transform_matches_reference(
            "flip_vertical",
            Bitboard::flip_vertical,
            |file, rank| (file, 7 - rank),
        );
        assert_transform_matches_reference(
            "flip_horizontal",
            Bitboard::flip_horizontal,
            |file, rank| (7 - file, rank),
        );
        assert_transform_matches_reference(
            "flip_diag_a1h8",
            Bitboard::flip_diag_a1h8,
            |file, rank| (rank, file),
        );
        assert_transform_matches_reference(
            "flip_diag_a8h1",
            Bitboard::flip_diag_a8h1,
            |file, rank| (7 - rank, 7 - file),
        );
        assert_transform_matches_reference(
            "rotate_90_clockwise",
            Bitboard::rotate_90_clockwise,
            |file, rank| (7 - rank, file),
        );
        assert_transform_matches_reference(
            "rotate_180_clockwise",
            Bitboard::rotate_180_clockwise,
            |file, rank| (7 - file, 7 - rank),
        );
        assert_transform_matches_reference(
            "rotate_270_clockwise",
            Bitboard::rotate_270_clockwise,
            |file, rank| (rank, 7 - file),
        );
    }

    #[test]
    fn with_square_is_idempotent_for_already_set_square() {
        let bb = Bitboard::new(0).with_square(Square::D4);
        assert_eq!(bb, Square::D4.bitboard());
        assert_eq!(bb.with_square(Square::D4), bb);
    }

    #[test]
    fn corner_weighted_count_doubles_corner_squares() {
        assert_eq!(Bitboard::new(0).corner_weighted_count(), 0);
        assert_eq!(Square::D4.bitboard().corner_weighted_count(), 1);
        assert_eq!(Square::A1.bitboard().corner_weighted_count(), 2);
        assert_eq!(
            bitboard_from_squares(&[Square::A1, Square::H8, Square::D4]).corner_weighted_count(),
            5
        );
        assert_eq!(Bitboard::new(CORNER_MASK).corner_weighted_count(), 8);
    }

    #[test]
    fn shift_and_assign_operators_and_conversions() {
        assert_eq!(Bitboard::new(0x0100) << 4, Bitboard::new(0x1000));
        assert_eq!(Bitboard::new(0x1000) >> 4, Bitboard::new(0x0100));

        let mut bb = Bitboard::new(0b1100);
        bb &= Bitboard::new(0b1010);
        assert_eq!(bb, Bitboard::new(0b1000));

        let mut bb = Bitboard::new(0b1100);
        bb |= Bitboard::new(0b1010);
        assert_eq!(bb, Bitboard::new(0b1110));

        let mut bb = Bitboard::new(0b1100);
        bb ^= Bitboard::new(0b1010);
        assert_eq!(bb, Bitboard::new(0b0110));

        let mut bb = Bitboard::new(0x0100);
        bb <<= 4;
        assert_eq!(bb, Bitboard::new(0x1000));

        let mut bb = Bitboard::new(0x1000);
        bb >>= 4;
        assert_eq!(bb, Bitboard::new(0x0100));

        assert_eq!(
            u64::from(Bitboard::new(0x1234_5678_9ABC_DEF0)),
            0x1234_5678_9ABC_DEF0
        );
        assert_eq!(Bitboard::from(Square::D4), Square::D4.bitboard());
    }

    #[derive(Clone, Copy)]
    struct Direction {
        name: &'static str,
        file_delta: i8,
        rank_delta: i8,
    }

    #[derive(Clone, Copy)]
    struct Position {
        name: &'static str,
        player: u64,
        opponent: u64,
    }

    impl Position {
        fn new(name: &'static str, player: u64, opponent: u64) -> Self {
            Self {
                name,
                player,
                opponent,
            }
        }

        fn bitboards(self) -> (Bitboard, Bitboard) {
            (Bitboard::new(self.player), Bitboard::new(self.opponent))
        }
    }

    const DIRECTIONS: [Direction; 8] = [
        Direction {
            name: "southwest",
            file_delta: -1,
            rank_delta: -1,
        },
        Direction {
            name: "south",
            file_delta: 0,
            rank_delta: -1,
        },
        Direction {
            name: "southeast",
            file_delta: 1,
            rank_delta: -1,
        },
        Direction {
            name: "west",
            file_delta: -1,
            rank_delta: 0,
        },
        Direction {
            name: "east",
            file_delta: 1,
            rank_delta: 0,
        },
        Direction {
            name: "northwest",
            file_delta: -1,
            rank_delta: 1,
        },
        Direction {
            name: "north",
            file_delta: 0,
            rank_delta: 1,
        },
        Direction {
            name: "northeast",
            file_delta: 1,
            rank_delta: 1,
        },
    ];

    fn position_from_squares(
        name: &'static str,
        player_squares: &[Square],
        opponent_squares: &[Square],
    ) -> Position {
        Position::new(
            name,
            bitboard_from_squares(player_squares).bits(),
            bitboard_from_squares(opponent_squares).bits(),
        )
    }

    fn initial_position() -> Position {
        position_from_squares(
            "initial position",
            &[Square::D5, Square::E4],
            &[Square::D4, Square::E5],
        )
    }

    fn fixed_positions() -> [Position; 12] {
        [
            initial_position(),
            Position::new("empty board", 0, 0),
            Position::new("no player discs", 0, u64::MAX),
            Position::new("no opponent discs", u64::MAX, 0),
            Position::new(
                "edge players against filled center",
                0xFF00_0000_0000_00FF,
                0x00FF_FFFF_FFFF_FF00,
            ),
            Position::new(
                "file edge players",
                0x8181_8181_8181_8181,
                0x7E7E_7E7E_7E7E_7E7E,
            ),
            Position::new(
                "crossed diagonals",
                0x8040_2010_0804_0201,
                0x0102_0408_1020_4080,
            ),
            Position::new(
                "corners against x-squares",
                CORNER_MASK,
                0x4281_0000_0000_8142,
            ),
            Position::new(
                "center pressure",
                0x0000_0010_0000_0000,
                0x0000_0028_0000_0000,
            ),
            Position::new(
                "upper and lower halves",
                0xFFFF_FFFF_0000_0000,
                0x0000_0000_FFFF_FFFF,
            ),
            Position::new(
                "checkerboard with one empty",
                0xAAAA_AAAA_AAAA_AAAA,
                0x5555_5555_5555_5554,
            ),
            Position::new("nibble split", 0x0F0F_0F0F_0000_0000, 0x0000_0000_F0F0_F0F0),
        ]
    }

    fn random_position(rng: &mut StdRng) -> Position {
        let player: u64 = rng.random();
        let opponent = rng.random::<u64>() & !player;
        Position::new("deterministic random position", player, opponent)
    }

    fn for_each_reference_position(mut assert_position: impl FnMut(Position)) {
        for position in fixed_positions() {
            assert_position(position);
        }

        let mut rng = StdRng::seed_from_u64(0x9E37_79B9_7F4A_7C15);
        for _ in 0..512 {
            assert_position(random_position(&mut rng));
        }
    }

    fn on_board(coord: i8) -> bool {
        (0..8).contains(&coord)
    }

    fn offset_square(square: Square, file_delta: i8, rank_delta: i8) -> Square {
        let file = square.file() as i8 + file_delta;
        let rank = square.rank() as i8 + rank_delta;
        assert!(on_board(file), "file offset moved {square:?} off board");
        assert!(on_board(rank), "rank offset moved {square:?} off board");
        Square::from_file_rank(file as u8, rank as u8)
    }

    fn reference_legal_moves(player: u64, opponent: u64) -> u64 {
        let occupied = player | opponent;
        let mut moves = 0;

        for square in 0..64 {
            let bit = 1u64 << square;
            if occupied & bit != 0 {
                continue;
            }

            let file = (square % 8) as i8;
            let rank = (square / 8) as i8;
            if DIRECTIONS.iter().any(|direction| {
                reference_captures(
                    player,
                    opponent,
                    file,
                    rank,
                    direction.file_delta,
                    direction.rank_delta,
                )
            }) {
                moves |= bit;
            }
        }

        moves
    }

    fn reference_captures(
        player: u64,
        opponent: u64,
        file: i8,
        rank: i8,
        file_delta: i8,
        rank_delta: i8,
    ) -> bool {
        let mut file = file + file_delta;
        let mut rank = rank + rank_delta;
        let mut saw_opponent = false;

        while on_board(file) && on_board(rank) {
            let bit = bit_at(file as u8, rank as u8);
            if opponent & bit != 0 {
                saw_opponent = true;
                file += file_delta;
                rank += rank_delta;
                continue;
            }

            return saw_opponent && (player & bit != 0);
        }

        false
    }

    fn reference_potential_moves(player: u64, opponent: u64) -> u64 {
        let occupied = player | opponent;
        let mut potential = 0;

        for square in 0..64 {
            let bit = 1u64 << square;
            if occupied & bit != 0 {
                continue;
            }

            let file = (square % 8) as i8;
            let rank = (square / 8) as i8;
            if DIRECTIONS.iter().any(|direction| {
                let adjacent_file = file + direction.file_delta;
                let adjacent_rank = rank + direction.rank_delta;
                let beyond_file = adjacent_file + direction.file_delta;
                let beyond_rank = adjacent_rank + direction.rank_delta;

                on_board(adjacent_file)
                    && on_board(adjacent_rank)
                    && on_board(beyond_file)
                    && on_board(beyond_rank)
                    && (opponent & bit_at(adjacent_file as u8, adjacent_rank as u8)) != 0
            }) {
                potential |= bit;
            }
        }

        potential
    }

    fn assert_disjoint(position: Position) {
        assert_eq!(
            position.player & position.opponent,
            0,
            "{} overlaps: player={:016x}, opponent={:016x}",
            position.name,
            position.player,
            position.opponent
        );
    }

    fn assert_moves_match_reference(position: Position) {
        assert_disjoint(position);
        let expected = reference_legal_moves(position.player, position.opponent);
        let (player, opponent) = position.bitboards();

        assert_eq!(
            legal_moves_portable(position.player, position.opponent),
            expected,
            "{}: portable moves differ from reference for player={:016x}, opponent={:016x}",
            position.name,
            position.player,
            position.opponent
        );
        assert_eq!(
            player.legal_moves(opponent).bits(),
            expected,
            "{}: dispatched moves differ from reference for player={:016x}, opponent={:016x}",
            position.name,
            position.player,
            position.opponent
        );
    }

    fn assert_combined_matches_reference(position: Position) {
        assert_disjoint(position);
        let expected_moves = reference_legal_moves(position.player, position.opponent);
        let expected_potential = reference_potential_moves(position.player, position.opponent);
        let (portable_moves, portable_potential) =
            legal_moves_and_potential_portable(position.player, position.opponent);
        let (player, opponent) = position.bitboards();
        let (public_moves, public_potential) = player.legal_moves_and_potential(opponent);

        assert_eq!(
            portable_moves, expected_moves,
            "{}: portable combined moves differ from scalar moves for player={:016x}, opponent={:016x}",
            position.name, position.player, position.opponent
        );
        assert_eq!(
            portable_potential, expected_potential,
            "{}: portable combined potential differs from scalar potential for player={:016x}, opponent={:016x}",
            position.name, position.player, position.opponent
        );
        assert_eq!(
            public_moves.bits(),
            expected_moves,
            "{}: public combined moves differ from reference for player={:016x}, opponent={:016x}",
            position.name,
            position.player,
            position.opponent
        );
        assert_eq!(
            public_potential.bits(),
            expected_potential,
            "{}: public combined potential differs from reference for player={:016x}, opponent={:016x}",
            position.name,
            position.player,
            position.opponent
        );
    }

    #[cfg(target_arch = "x86_64")]
    fn detected_x86_backends() -> Option<(bool, bool)> {
        let has_avx512 =
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl");
        let has_avx2 = is_x86_feature_detected!("avx2");
        (has_avx512 || has_avx2).then_some((has_avx512, has_avx2))
    }

    #[cfg(target_arch = "x86_64")]
    fn assert_x86_backends_match_reference(position: Position, has_avx512: bool, has_avx2: bool) {
        let expected_moves = reference_legal_moves(position.player, position.opponent);
        let expected_potential = reference_potential_moves(position.player, position.opponent);

        if has_avx512 {
            let moves_avx512 = unsafe { legal_moves_avx512(position.player, position.opponent) };
            let (combined_moves_avx512, combined_potential_avx512) =
                unsafe { legal_moves_and_potential_avx512(position.player, position.opponent) };

            assert_eq!(
                moves_avx512, expected_moves,
                "{}: AVX512 moves differ from reference for player={:016x}, opponent={:016x}",
                position.name, position.player, position.opponent
            );
            assert_eq!(
                combined_moves_avx512, expected_moves,
                "{}: AVX512 combined moves differ from reference for player={:016x}, opponent={:016x}",
                position.name, position.player, position.opponent
            );
            assert_eq!(
                combined_potential_avx512, expected_potential,
                "{}: AVX512 potential differs from reference for player={:016x}, opponent={:016x}",
                position.name, position.player, position.opponent
            );
        }

        if has_avx2 {
            let moves_avx2 = unsafe { legal_moves_avx2(position.player, position.opponent) };
            let (combined_moves_avx2, combined_potential_avx2) =
                unsafe { legal_moves_and_potential_avx2(position.player, position.opponent) };

            assert_eq!(
                moves_avx2, expected_moves,
                "{}: AVX2 moves differ from reference for player={:016x}, opponent={:016x}",
                position.name, position.player, position.opponent
            );
            assert_eq!(
                combined_moves_avx2, expected_moves,
                "{}: AVX2 combined moves differ from reference for player={:016x}, opponent={:016x}",
                position.name, position.player, position.opponent
            );
            assert_eq!(
                combined_potential_avx2, expected_potential,
                "{}: AVX2 potential differs from reference for player={:016x}, opponent={:016x}",
                position.name, position.player, position.opponent
            );
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "sha3"
    ))]
    fn assert_neon_sha3_moves_match_reference(position: Position) {
        let expected_moves = reference_legal_moves(position.player, position.opponent);
        let moves_neon = unsafe { legal_moves_neon_sha3(position.player, position.opponent) };

        assert_eq!(
            moves_neon, expected_moves,
            "{}: NEON SHA3 moves differ from reference for player={:016x}, opponent={:016x}",
            position.name, position.player, position.opponent
        );
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn assert_neon_moves_match_reference(position: Position) {
        let expected_moves = reference_legal_moves(position.player, position.opponent);
        let moves_neon = unsafe { legal_moves_neon(position.player, position.opponent) };

        assert_eq!(
            moves_neon, expected_moves,
            "{}: NEON moves differ from reference for player={:016x}, opponent={:016x}",
            position.name, position.player, position.opponent
        );
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "sha3"
    ))]
    fn assert_neon_sha3_combined_matches_reference(position: Position) {
        let expected_moves = reference_legal_moves(position.player, position.opponent);
        let expected_potential = reference_potential_moves(position.player, position.opponent);
        let (moves_neon, potential_neon) =
            unsafe { legal_moves_and_potential_neon_sha3(position.player, position.opponent) };

        assert_eq!(
            moves_neon, expected_moves,
            "{}: NEON SHA3 combined moves differ from reference for player={:016x}, opponent={:016x}",
            position.name, position.player, position.opponent
        );
        assert_eq!(
            potential_neon, expected_potential,
            "{}: NEON SHA3 combined potential differs from reference for player={:016x}, opponent={:016x}",
            position.name, position.player, position.opponent
        );
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn assert_neon_combined_matches_reference(position: Position) {
        let expected_moves = reference_legal_moves(position.player, position.opponent);
        let expected_potential = reference_potential_moves(position.player, position.opponent);
        let (moves_neon, potential_neon) =
            unsafe { legal_moves_and_potential_neon(position.player, position.opponent) };

        assert_eq!(
            moves_neon, expected_moves,
            "{}: NEON moves differ from reference for player={:016x}, opponent={:016x}",
            position.name, position.player, position.opponent
        );
        assert_eq!(
            potential_neon, expected_potential,
            "{}: NEON potential differs from reference for player={:016x}, opponent={:016x}",
            position.name, position.player, position.opponent
        );
    }

    #[test]
    fn legal_moves_match_independent_reference_for_representative_positions() {
        for_each_reference_position(assert_moves_match_reference);
    }

    #[test]
    fn legal_moves_are_detected_in_each_direction() {
        let move_square = Square::D4;
        let expected = move_square.bitboard();

        for direction in DIRECTIONS {
            let adjacent_opponent =
                offset_square(move_square, direction.file_delta, direction.rank_delta);
            let closing_player = offset_square(
                move_square,
                direction.file_delta * 2,
                direction.rank_delta * 2,
            );
            let position =
                position_from_squares(direction.name, &[closing_player], &[adjacent_opponent]);

            assert_eq!(
                Bitboard::new(reference_legal_moves(position.player, position.opponent)),
                expected,
                "directional fixture should have exactly one move for {}",
                direction.name
            );
            assert_moves_match_reference(position);
        }
    }

    #[test]
    fn legal_moves_do_not_wrap_edges_or_jump_over_gaps() {
        let cases = [
            (
                position_from_squares(
                    "h1/a1 are not horizontal neighbors",
                    &[Square::H1],
                    &[Square::A1],
                ),
                Bitboard::new(0),
            ),
            (
                position_from_squares(
                    "a1/h1 are not horizontal neighbors",
                    &[Square::A1],
                    &[Square::H1],
                ),
                Bitboard::new(0),
            ),
            (
                position_from_squares("gap breaks a horizontal run", &[Square::A1], &[Square::C1]),
                Bitboard::new(0),
            ),
            (
                position_from_squares("opponent run without closing player", &[], &[Square::B1]),
                Bitboard::new(0),
            ),
            (
                position_from_squares("single bounded opponent", &[Square::A1], &[Square::B1]),
                Square::C1.bitboard(),
            ),
            (
                position_from_squares(
                    "long bounded opponent run",
                    &[Square::A1],
                    &[
                        Square::B1,
                        Square::C1,
                        Square::D1,
                        Square::E1,
                        Square::F1,
                        Square::G1,
                    ],
                ),
                Square::H1.bitboard(),
            ),
        ];

        for (position, expected) in cases {
            assert_eq!(
                Bitboard::new(reference_legal_moves(position.player, position.opponent)),
                expected,
                "{} reference fixture mismatch",
                position.name
            );
            assert_moves_match_reference(position);
        }
    }

    #[test]
    fn initial_position_has_exact_legal_and_potential_moves() {
        let position = initial_position();
        let (player, opponent) = position.bitboards();
        let (moves, potential) = player.legal_moves_and_potential(opponent);

        assert_eq!(
            moves,
            bitboard_from_squares(&[Square::C4, Square::D3, Square::E6, Square::F5])
        );
        assert_eq!(
            potential,
            bitboard_from_squares(&[
                Square::C3,
                Square::D3,
                Square::E3,
                Square::C4,
                Square::C5,
                Square::F4,
                Square::F5,
                Square::D6,
                Square::E6,
                Square::F6,
            ])
        );
    }

    #[test]
    fn combined_move_and_potential_matches_independent_reference() {
        for_each_reference_position(assert_combined_matches_reference);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn x86_backends_match_reference() {
        let Some((has_avx512, has_avx2)) = detected_x86_backends() else {
            return;
        };

        for_each_reference_position(|position| {
            assert_x86_backends_match_reference(position, has_avx512, has_avx2);
        });
    }

    #[test]
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "sha3"
    ))]
    fn neon_sha3_moves_match_reference() {
        for_each_reference_position(assert_neon_sha3_moves_match_reference);
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_moves_match_reference() {
        for_each_reference_position(assert_neon_moves_match_reference);
    }

    #[test]
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "sha3"
    ))]
    fn neon_sha3_combined_move_and_potential_matches_reference() {
        for_each_reference_position(assert_neon_sha3_combined_matches_reference);
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_combined_move_and_potential_matches_reference() {
        for_each_reference_position(assert_neon_combined_matches_reference);
    }
}
