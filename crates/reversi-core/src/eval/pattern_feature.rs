//! Pattern-based feature extraction for neural network evaluation.
//!
//! Reference: <https://github.com/abulmo/edax-reversi/blob/14f048c05ddfa385b6bf954a9c2905bbe677e9d3/src/eval.c>
//!
//! This module implements a pattern feature extraction system that converts board
//! positions into numerical features for the neural network evaluator. It uses
//! various geometric patterns (corners, edges, diagonals) to capture strategic
//! board configurations that are important for position evaluation.
//!
//! # Encoding
//!
//! Each pattern is encoded as a base-3 number where:
//! - 0 = current player's disc
//! - 1 = opponent's disc
//! - 2 = empty square
use std::ops::Index;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::constants::{BOARD_SQUARES, MAX_PLY};
use crate::search::side_to_move::SideToMove;
use crate::square::Square;
#[path = "pattern_table_data.rs"]
mod pattern_table_data;
pub(crate) use pattern_table_data::NUM_PATTERN_FEATURES;
use pattern_table_data::{EVAL_F2X_RAW, FEATURE_VECTOR_SIZE, compute_pattern_feature_index_raw};

const _: () = assert!(BOARD_SQUARES == pattern_table_data::BOARD_SQUARES);

// Without this, a typo in `sq::*` would silently miscompile `EVAL_F2X_RAW`
// into an in-range (wrong) `Square` via the `transmute` in `build_eval_f2x`.
macro_rules! assert_sq_matches_square {
    ($($s:ident),* $(,)?) => {
        $(const _: () = assert!(pattern_table_data::sq::$s == Square::$s as u8);)*
    };
}
#[rustfmt::skip]
assert_sq_matches_square!(
    A1, B1, C1, D1, E1, F1, G1, H1,
    A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3,
    A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5,
    A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7,
    A8, B8, C8, D8, E8, F8, G8, H8,
);

/// Maximum number of features that any single square can participate in.
const MAX_FEATURES_PER_SQUARE: usize = 7;

#[cfg(any(
    all(
        target_arch = "x86_64",
        any(target_feature = "avx512bw", target_feature = "avx2")
    ),
    all(target_arch = "aarch64", target_feature = "neon")
))]
use pattern_table_data::{FLIP_U16_BITS, FLIP_U16_TABLES, FLIP_U16_VALUES};
#[cfg(any(
    all(
        target_arch = "x86_64",
        any(target_feature = "avx512bw", target_feature = "avx2")
    ),
    all(target_arch = "aarch64", target_feature = "neon")
))]
const FLIP_U16_MASK: u64 = (FLIP_U16_VALUES as u64) - 1;

/// Mapping from a feature index to the board squares it covers.
///
/// Each pattern feature examines a specific set of board squares.
/// This struct defines which squares belong to each pattern.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FeatureToCoordinate {
    /// Number of squares in this pattern (up to 10).
    pub(crate) n_square: usize,
    /// Squares of this pattern; only the first `n_square` slots are used.
    pub(crate) squares: [Square; 10],
}

/// Storage for pattern features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(align(64))]
pub struct PatternFeature {
    data: [u16; FEATURE_VECTOR_SIZE],
}

impl Default for PatternFeature {
    fn default() -> Self {
        Self::new()
    }
}

impl PatternFeature {
    /// Creates a new pattern feature initialized to zero.
    pub const fn new() -> Self {
        Self {
            data: [0; FEATURE_VECTOR_SIZE],
        }
    }

    /// Creates a pattern feature from an explicit array.
    const fn from_array(data: [u16; FEATURE_VECTOR_SIZE]) -> Self {
        Self { data }
    }

    /// Computes the current player's pattern feature directly from `board`.
    #[inline(always)]
    pub fn from_board(board: &Board) -> Self {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => unsafe {
                Self::from_board_avx512(board)
            },
            all(target_arch = "x86_64", target_feature = "avx2") => unsafe {
                Self::from_board_avx2(board)
            },
            all(target_arch = "aarch64", target_feature = "neon") => unsafe {
                Self::from_board_neon(board)
            },
            _ => Self::from_board_scalar(board),
        }
    }

    /// Computes both perspectives' pattern features (`player`, `opponent`)
    /// from `board`, sharing the bitboard chunk-sum lookups across both sides.
    #[inline(always)]
    fn pair_from_board(board: &Board) -> (Self, Self) {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => unsafe {
                Self::pair_from_board_avx512(board)
            },
            all(target_arch = "x86_64", target_feature = "avx2") => unsafe {
                Self::pair_from_board_avx2(board)
            },
            all(target_arch = "aarch64", target_feature = "neon") => unsafe {
                Self::pair_from_board_neon(board)
            },
            _ => Self::pair_from_board_scalar(board),
        }
    }

    /// Computes the current player's pattern feature using the scalar fallback.
    #[allow(dead_code)]
    fn from_board_scalar(board: &Board) -> Self {
        let mut feature = Self::new();
        for (i, f2x) in EVAL_F2X.iter().enumerate() {
            for &sq in &f2x.squares[..f2x.n_square] {
                feature.data[i] = feature.data[i] * 3 + get_square_color(board, sq);
            }
        }
        feature
    }

    /// Computes both perspectives' pattern features using the scalar fallback.
    #[allow(dead_code)]
    fn pair_from_board_scalar(board: &Board) -> (Self, Self) {
        let o_board = board.switch_players();
        let mut p_feature = Self::new();
        let mut o_feature = Self::new();
        for (i, f2x) in EVAL_F2X.iter().enumerate() {
            for &sq in &f2x.squares[..f2x.n_square] {
                p_feature.data[i] = p_feature.data[i] * 3 + get_square_color(board, sq);
                o_feature.data[i] = o_feature.data[i] * 3 + get_square_color(&o_board, sq);
            }
        }
        (p_feature, o_feature)
    }

    /// Sums the base-3 place values of all set squares in `bits` using AVX-512BW.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    #[inline]
    fn sum_u16_avx512(bits: u64) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::*;

        unsafe {
            let sum_table = EVAL_FEATURE_U16_SUM.as_ptr().cast::<PatternFeature>();
            let load = |i: usize| {
                let mask = ((bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize;
                _mm512_load_si512((&*sum_table.add(i * FLIP_U16_VALUES + mask)).as_m512_ptr())
            };
            let s0 = load(0);
            let s1 = load(1);
            let s2 = load(2);
            let s3 = load(3);
            _mm512_add_epi16(_mm512_add_epi16(s0, s1), _mm512_add_epi16(s2, s3))
        }
    }

    /// Computes the current player's pattern feature using AVX-512BW.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    fn from_board_avx512(board: &Board) -> Self {
        use std::arch::x86_64::*;

        unsafe {
            let all_empty = _mm512_load_si512(ALL_EMPTY_FEATURE.as_m512_ptr());
            let sum_p = Self::sum_u16_avx512(board.player().bits());
            let sum_o = Self::sum_u16_avx512(board.opponent().bits());
            let two_p_plus_o = _mm512_add_epi16(_mm512_add_epi16(sum_p, sum_p), sum_o);

            let mut out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            _mm512_store_si512(
                out.as_mut_ptr().cast::<__m512i>(),
                _mm512_sub_epi16(all_empty, two_p_plus_o),
            );
            out.assume_init()
        }
    }

    /// Computes both perspectives' pattern features using AVX-512BW.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    fn pair_from_board_avx512(board: &Board) -> (Self, Self) {
        use std::arch::x86_64::*;

        unsafe {
            let all_empty = _mm512_load_si512(ALL_EMPTY_FEATURE.as_m512_ptr());
            let sum_p = Self::sum_u16_avx512(board.player().bits());
            let sum_o = Self::sum_u16_avx512(board.opponent().bits());
            let common = _mm512_sub_epi16(all_empty, _mm512_add_epi16(sum_p, sum_o));

            let mut p_out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let mut o_out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            _mm512_store_si512(
                p_out.as_mut_ptr().cast::<__m512i>(),
                _mm512_sub_epi16(common, sum_p),
            );
            _mm512_store_si512(
                o_out.as_mut_ptr().cast::<__m512i>(),
                _mm512_sub_epi16(common, sum_o),
            );
            (p_out.assume_init(), o_out.assume_init())
        }
    }

    /// Sums the base-3 place values of all set squares in `bits` using AVX2.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    #[inline]
    fn sum_u16_avx2(bits: u64) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
        use std::arch::x86_64::*;

        unsafe {
            let sum_table = EVAL_FEATURE_U16_SUM.as_ptr().cast::<PatternFeature>();
            let load = |i: usize| {
                let mask = ((bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize;
                (&*sum_table.add(i * FLIP_U16_VALUES + mask)).as_m256_ptr()
            };
            let s0 = load(0);
            let s1 = load(1);
            let s2 = load(2);
            let s3 = load(3);

            let sum0 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_load_si256(s0), _mm256_load_si256(s1)),
                _mm256_add_epi16(_mm256_load_si256(s2), _mm256_load_si256(s3)),
            );
            let sum1 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_load_si256(s0.add(1)), _mm256_load_si256(s1.add(1))),
                _mm256_add_epi16(_mm256_load_si256(s2.add(1)), _mm256_load_si256(s3.add(1))),
            );
            (sum0, sum1)
        }
    }

    /// Computes the current player's pattern feature using AVX2.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    fn from_board_avx2(board: &Board) -> Self {
        use std::arch::x86_64::*;

        unsafe {
            let all_empty_ptr = ALL_EMPTY_FEATURE.as_m256_ptr();
            let all_empty0 = _mm256_load_si256(all_empty_ptr);
            let all_empty1 = _mm256_load_si256(all_empty_ptr.add(1));

            let (sum_p0, sum_p1) = Self::sum_u16_avx2(board.player().bits());
            let (sum_o0, sum_o1) = Self::sum_u16_avx2(board.opponent().bits());

            let delta0 = _mm256_add_epi16(_mm256_add_epi16(sum_p0, sum_p0), sum_o0);
            let delta1 = _mm256_add_epi16(_mm256_add_epi16(sum_p1, sum_p1), sum_o1);

            let mut out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let out_ptr = out.as_mut_ptr().cast::<__m256i>();
            _mm256_store_si256(out_ptr, _mm256_sub_epi16(all_empty0, delta0));
            _mm256_store_si256(out_ptr.add(1), _mm256_sub_epi16(all_empty1, delta1));
            out.assume_init()
        }
    }

    /// Computes both perspectives' pattern features using AVX2.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    fn pair_from_board_avx2(board: &Board) -> (Self, Self) {
        use std::arch::x86_64::*;

        unsafe {
            let all_empty_ptr = ALL_EMPTY_FEATURE.as_m256_ptr();
            let all_empty0 = _mm256_load_si256(all_empty_ptr);
            let all_empty1 = _mm256_load_si256(all_empty_ptr.add(1));

            let (sum_p0, sum_p1) = Self::sum_u16_avx2(board.player().bits());
            let (sum_o0, sum_o1) = Self::sum_u16_avx2(board.opponent().bits());

            let common0 = _mm256_sub_epi16(all_empty0, _mm256_add_epi16(sum_p0, sum_o0));
            let common1 = _mm256_sub_epi16(all_empty1, _mm256_add_epi16(sum_p1, sum_o1));

            let mut p_out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let mut o_out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let p_ptr = p_out.as_mut_ptr().cast::<__m256i>();
            let o_ptr = o_out.as_mut_ptr().cast::<__m256i>();
            _mm256_store_si256(p_ptr, _mm256_sub_epi16(common0, sum_p0));
            _mm256_store_si256(p_ptr.add(1), _mm256_sub_epi16(common1, sum_p1));
            _mm256_store_si256(o_ptr, _mm256_sub_epi16(common0, sum_o0));
            _mm256_store_si256(o_ptr.add(1), _mm256_sub_epi16(common1, sum_o1));
            (p_out.assume_init(), o_out.assume_init())
        }
    }

    /// Sums the base-3 place values of all set squares in `bits` using ARM NEON.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    #[inline]
    fn sum_u16_neon(bits: u64) -> [std::arch::aarch64::int16x8_t; 4] {
        use std::arch::aarch64::*;

        unsafe {
            let load = |i: usize| {
                EVAL_FEATURE_U16_SUM
                    .get_unchecked(i)
                    .get_unchecked(((bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize)
                    .as_neon_ptr()
            };
            let s0 = load(0);
            let s1 = load(1);
            let s2 = load(2);
            let s3 = load(3);

            [
                vaddq_s16(
                    vaddq_s16(vld1q_s16(s0), vld1q_s16(s1)),
                    vaddq_s16(vld1q_s16(s2), vld1q_s16(s3)),
                ),
                vaddq_s16(
                    vaddq_s16(vld1q_s16(s0.add(8)), vld1q_s16(s1.add(8))),
                    vaddq_s16(vld1q_s16(s2.add(8)), vld1q_s16(s3.add(8))),
                ),
                vaddq_s16(
                    vaddq_s16(vld1q_s16(s0.add(16)), vld1q_s16(s1.add(16))),
                    vaddq_s16(vld1q_s16(s2.add(16)), vld1q_s16(s3.add(16))),
                ),
                vaddq_s16(
                    vaddq_s16(vld1q_s16(s0.add(24)), vld1q_s16(s1.add(24))),
                    vaddq_s16(vld1q_s16(s2.add(24)), vld1q_s16(s3.add(24))),
                ),
            ]
        }
    }

    /// Computes the current player's pattern feature using ARM NEON.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    fn from_board_neon(board: &Board) -> Self {
        use std::arch::aarch64::*;

        unsafe {
            let all_empty_ptr = ALL_EMPTY_FEATURE.as_neon_ptr();
            let sum_p = Self::sum_u16_neon(board.player().bits());
            let sum_o = Self::sum_u16_neon(board.opponent().bits());

            let mut out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let out_ptr = out.as_mut_ptr().cast::<i16>();
            for k in 0..4 {
                let offset = k * 8;
                let all_empty = vld1q_s16(all_empty_ptr.add(offset));
                let delta = vaddq_s16(vaddq_s16(sum_p[k], sum_p[k]), sum_o[k]);
                vst1q_s16(out_ptr.add(offset), vsubq_s16(all_empty, delta));
            }
            out.assume_init()
        }
    }

    /// Computes both perspectives' pattern features using ARM NEON.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    fn pair_from_board_neon(board: &Board) -> (Self, Self) {
        use std::arch::aarch64::*;

        unsafe {
            let all_empty_ptr = ALL_EMPTY_FEATURE.as_neon_ptr();
            let sum_p = Self::sum_u16_neon(board.player().bits());
            let sum_o = Self::sum_u16_neon(board.opponent().bits());

            let mut p_out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let mut o_out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let p_ptr = p_out.as_mut_ptr().cast::<i16>();
            let o_ptr = o_out.as_mut_ptr().cast::<i16>();
            for k in 0..4 {
                let offset = k * 8;
                let all_empty = vld1q_s16(all_empty_ptr.add(offset));
                let common = vsubq_s16(all_empty, vaddq_s16(sum_p[k], sum_o[k]));
                vst1q_s16(p_ptr.add(offset), vsubq_s16(common, sum_p[k]));
                vst1q_s16(o_ptr.add(offset), vsubq_s16(common, sum_o[k]));
            }
            (p_out.assume_init(), o_out.assume_init())
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(super) fn row(&self, index: usize) -> usize {
        debug_assert!(
            self.data[index] < PATTERN_FEATURE_SIZES[index],
            "pattern feature value out of range"
        );
        PATTERN_FEATURE_OFFSETS[index] + usize::from(self.data[index])
    }

    #[cfg(test)]
    pub(crate) fn set(&mut self, idx: usize, value: u16) {
        assert!(
            value < PATTERN_FEATURE_SIZES[idx],
            "pattern feature value out of range"
        );
        self.data[idx] = value;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
impl PatternFeature {
    /// Returns a pointer to the internal data as a 512-bit SIMD vector.
    ///
    /// # Safety
    ///
    /// The returned pointer is only valid for as long as `self` is borrowed,
    /// and the data must be 64-byte aligned for aligned SIMD loads.
    #[inline(always)]
    unsafe fn as_m512_ptr(&self) -> *const std::arch::x86_64::__m512i {
        self.data.as_ptr() as *const std::arch::x86_64::__m512i
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl PatternFeature {
    /// Returns a pointer to the internal data as a 256-bit SIMD vector.
    ///
    /// # Safety
    ///
    /// The returned pointer is only valid for as long as `self` is borrowed,
    /// and the data must be 32-byte aligned for aligned SIMD loads.
    #[inline(always)]
    #[allow(dead_code)]
    unsafe fn as_m256_ptr(&self) -> *const std::arch::x86_64::__m256i {
        self.data.as_ptr() as *const std::arch::x86_64::__m256i
    }
}

#[cfg(target_arch = "aarch64")]
impl PatternFeature {
    /// Returns a pointer to the internal data as an i16 pointer for NEON loads.
    ///
    /// # Safety
    ///
    /// The returned pointer is only valid for as long as `self` is borrowed.
    #[inline(always)]
    unsafe fn as_neon_ptr(&self) -> *const i16 {
        self.data.as_ptr() as *const i16
    }
}

impl Index<usize> for PatternFeature {
    type Output = u16;

    #[inline(always)]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.data[idx]
    }
}

/// A mapping from a board square to the features it participates in.
///
/// Since each square can be part of multiple patterns, this struct
/// tracks all features affected when a square changes.
#[derive(Debug, Clone, Copy)]
struct CoordinateToFeature {
    /// Number of features this square participates in.
    n_features: u32,
    /// Array of `[feature_index, power_of_3]` pairs.
    ///
    /// `power_of_3` indicates the square's position in the pattern.
    features: [[u32; 2]; MAX_FEATURES_PER_SQUARE],
}

impl CoordinateToFeature {
    /// Returns a slice of the features this square participates in.
    #[inline(always)]
    fn features(&self) -> &[[u32; 2]] {
        &self.features[..self.n_features as usize]
    }
}

const fn build_eval_f2x() -> [FeatureToCoordinate; NUM_PATTERN_FEATURES] {
    let mut out = [FeatureToCoordinate {
        n_square: 0,
        squares: [Square::A1; 10],
    }; NUM_PATTERN_FEATURES];
    let mut i = 0;
    while i < NUM_PATTERN_FEATURES {
        let (n_square, raw_squares) = EVAL_F2X_RAW[i];
        let mut squares = [Square::A1; 10];
        let mut j = 0;
        while j < n_square {
            assert!(raw_squares[j] < 64);
            // SAFETY: `raw_squares[j] < 64` is a valid `Square` discriminant.
            squares[j] = unsafe { std::mem::transmute::<u8, Square>(raw_squares[j]) };
            j += 1;
        }
        out[i] = FeatureToCoordinate { n_square, squares };
        i += 1;
    }
    out
}

/// Board squares that make up each pattern. Source of truth lives in
/// `pattern_table_data::EVAL_F2X_RAW`; this is the typed wrapper.
pub(crate) const EVAL_F2X: [FeatureToCoordinate; NUM_PATTERN_FEATURES] = build_eval_f2x();

/// Calculates the size of a pattern feature (3^n where n is the number of squares).
pub(crate) const fn calc_pattern_size(pattern_index: usize) -> usize {
    PATTERN_FEATURE_SIZES[pattern_index] as usize
}

const PATTERN_FEATURE_SIZES: [u16; NUM_PATTERN_FEATURES] = {
    let mut sizes = [0u16; NUM_PATTERN_FEATURES];
    let mut i = 0;
    while i < NUM_PATTERN_FEATURES {
        let size = 3u32.pow(EVAL_F2X[i].n_square as u32);
        assert!(size <= u16::MAX as u32);
        sizes[i] = size as u16;
        i += 1;
    }
    sizes
};

/// Pattern feature values for an all-empty board (`3^n - 1` per pattern).
#[allow(dead_code)]
const ALL_EMPTY_FEATURE: PatternFeature = {
    let mut data = [0u16; FEATURE_VECTOR_SIZE];
    let mut i = 0;
    while i < NUM_PATTERN_FEATURES {
        data[i] = PATTERN_FEATURE_SIZES[i] - 1;
        i += 1;
    }
    PatternFeature::from_array(data)
};

/// Computes the total number of input features across all patterns.
const fn sum_eval_f2x() -> usize {
    let mut total = 0;
    let mut i = 0;
    while i < NUM_PATTERN_FEATURES {
        total += calc_pattern_size(i);
        i += 1;
    }
    total
}

/// Total number of input feature dimensions for the neural network.
///
/// This is the sum of all pattern feature sizes (3^n for n-square patterns).
pub(crate) const INPUT_FEATURE_DIMS: usize = sum_eval_f2x();

/// Precomputes the starting offset for each pattern feature in the feature vector.
const fn calc_feature_offsets() -> [usize; NUM_PATTERN_FEATURES] {
    let mut offsets = [0; NUM_PATTERN_FEATURES];
    let mut current_offset = 0;
    let mut i = 0;
    while i < NUM_PATTERN_FEATURES {
        offsets[i] = current_offset;
        current_offset += calc_pattern_size(i);
        i += 1;
    }
    offsets
}

/// Precomputed offsets for each pattern feature in the feature vector.
pub(crate) const PATTERN_FEATURE_OFFSETS: [usize; NUM_PATTERN_FEATURES] = calc_feature_offsets();

/// Generates the EVAL_FEATURE lookup table at compile time.
const fn generate_eval_feature() -> [PatternFeature; BOARD_SQUARES] {
    let mut result = [PatternFeature::new(); BOARD_SQUARES];
    let mut square_idx = 0;

    while square_idx < BOARD_SQUARES {
        let board = 1u64 << square_idx;
        let mut feature_values = [0u16; FEATURE_VECTOR_SIZE];

        // Compute feature index for each pattern
        let mut pattern_idx = 0;
        while pattern_idx < NUM_PATTERN_FEATURES {
            let (n_square, squares) = EVAL_F2X_RAW[pattern_idx];
            feature_values[pattern_idx] =
                compute_pattern_feature_index_raw(board, n_square, squares) as u16;
            pattern_idx += 1;
        }

        result[square_idx] = PatternFeature::from_array(feature_values);
        square_idx += 1;
    }

    result
}

/// Type alias for the 16-bit chunk-sum lookup.
///
/// The table itself is generated by `build.rs` and embedded via
/// `include_bytes!`; see [`EVAL_FEATURE_U16_SUM`].
#[cfg(any(
    all(
        target_arch = "x86_64",
        any(target_feature = "avx512bw", target_feature = "avx2")
    ),
    all(target_arch = "aarch64", target_feature = "neon")
))]
type EvalFeatureU16SumTable = [[PatternFeature; FLIP_U16_VALUES]; FLIP_U16_TABLES];

/// Generates the EVAL_X2F lookup table at compile time.
///
/// # Panics
///
/// Panics at compile time if any square participates in more than
/// `MAX_FEATURES_PER_SQUARE` patterns. This ensures pattern definition
/// errors are caught during compilation rather than causing silent truncation.
const fn generate_eval_x2f() -> [CoordinateToFeature; BOARD_SQUARES] {
    let mut result = [CoordinateToFeature {
        n_features: 0,
        features: [[0, 0]; MAX_FEATURES_PER_SQUARE],
    }; BOARD_SQUARES];

    let mut square_idx = 0;
    while square_idx < BOARD_SQUARES {
        let board = 1u64 << square_idx;
        let mut n_features = 0u32;
        let mut features = [[0u32, 0u32]; MAX_FEATURES_PER_SQUARE];

        // Find all features that include this square
        let mut feature_idx = 0;
        while feature_idx < NUM_PATTERN_FEATURES {
            let (n_square, raw_squares) = EVAL_F2X_RAW[feature_idx];
            let feature_value = compute_pattern_feature_index_raw(board, n_square, raw_squares);
            if feature_value > 0 {
                if n_features >= MAX_FEATURES_PER_SQUARE as u32 {
                    panic!(
                        "Square participates in more patterns than MAX_FEATURES_PER_SQUARE allows"
                    );
                }
                features[n_features as usize] = [feature_idx as u32, feature_value];
                n_features += 1;
            }
            feature_idx += 1;
        }

        result[square_idx] = CoordinateToFeature {
            n_features,
            features,
        };
        square_idx += 1;
    }

    result
}

/// Per-square base-3 place values for pattern input IDs.
///
/// `EVAL_FEATURE[sq]` is a 32-element vector (padded for SIMD) whose
/// `i`-th entry is the base-3 place value of `sq` within pattern `i`.
/// Entries for patterns that do not include `sq` are zero. Update code uses
/// this as the delta unit when the square's digit changes: player,
/// opponent, and empty squares are encoded as digits 0, 1, and 2, so placing
/// a player disc on an empty square subtracts `2 * power`.
///
/// Example: A1 belongs to pattern 4 (diagonal A1-H8), pattern 8 (row 1),
/// and pattern 10 (column A), each with place value `3^7` because A1 sits
/// at the front (`squares[0]`) of those eight-square patterns, plus pattern 20
/// (corner A1 3x3) with place value `3^8`:
///
/// ```text
/// EVAL_FEATURE[A1] = [
///     0, 0, 0, 0, 2187, 0, 0, 0,
///     2187, 0, 2187, 0, 0, 0, 0, 0,
///     0, 0, 0, 0, 6561, 0, 0, 0,
///     0, 0, 0, 0, 0, 0, 0, 0,
/// ];
/// ```
#[allow(dead_code)]
const EVAL_FEATURE: [PatternFeature; BOARD_SQUARES] = generate_eval_feature();

/// Chunk-sum lookup: a 64-bit `flipped` bitboard reduces to four
/// `EVAL_FEATURE_U16_SUM[chunk][mask]` loads summed elementwise. Emitted by
/// `build.rs` because const-eval is too slow for the 16 MiB payload.
#[cfg(any(
    all(
        target_arch = "x86_64",
        any(target_feature = "avx512bw", target_feature = "avx2")
    ),
    all(target_arch = "aarch64", target_feature = "neon")
))]
static EVAL_FEATURE_U16_SUM: EvalFeatureU16SumTable = {
    const TABLE_BYTES: usize = std::mem::size_of::<EvalFeatureU16SumTable>();
    const _: () =
        assert!(TABLE_BYTES == FLIP_U16_TABLES * FLIP_U16_VALUES * FEATURE_VECTOR_SIZE * 2);

    // SAFETY: size match is statically asserted above and the build script
    // writes lanes in the target's native byte order. The transmute is
    // by-value, so the `static`'s 64-byte alignment (from `PatternFeature`'s
    // `#[repr(align(64))]`) is what backs the aligned SIMD loads — not the
    // align-1 of the `include_bytes!` source.
    unsafe {
        std::mem::transmute::<[u8; TABLE_BYTES], EvalFeatureU16SumTable>(*include_bytes!(concat!(
            env!("OUT_DIR"),
            "/eval_feature_u16_sum.bin"
        )))
    }
};

/// Reverse mapping: square -> list of `(pattern_index, power)`.
///
/// `EVAL_X2F[sq]` lists every pattern `sq` participates in, paired with
/// the base-3 place value for `sq`'s position inside that pattern. On a
/// move or flip, the affected pattern input IDs are updated incrementally
/// by walking `EVAL_X2F[sq].features()`; the network input vector is
/// adjusted in place rather than rebuilt.
///
/// Example for A1:
///
/// ```text
/// EVAL_X2F[A1] = CoordinateToFeature {
///     n_features: 4,
///     features: [[4, 2187], [8, 2187], [10, 2187], [20, 6561]],
/// };
/// ```
static EVAL_X2F: [CoordinateToFeature; BOARD_SQUARES] = generate_eval_x2f();

/// Container for pattern features for both players throughout a game.
///
/// Maintains pattern features for each ply of the game, allowing
/// incremental updates as moves are made.
pub struct PatternFeatures {
    p_features: [PatternFeature; MAX_PLY],
    o_features: [PatternFeature; MAX_PLY],
}

impl PatternFeatures {
    /// Creates a container with every feature of every ply set to zero.
    fn zeroed() -> Self {
        PatternFeatures {
            p_features: [PatternFeature::new(); MAX_PLY],
            o_features: [PatternFeature::new(); MAX_PLY],
        }
    }

    /// Returns a reference to the player's pattern feature at the given ply.
    ///
    /// The features describe a board only at the ply the container was
    /// created with and at any plies reached via incremental updates.
    ///
    /// # Panics
    ///
    /// Panics if `ply` is not less than [`MAX_PLY`].
    #[inline(always)]
    pub fn p_feature(&self, ply: usize) -> &PatternFeature {
        &self.p_features[ply]
    }

    /// Returns a reference to the opponent's pattern feature at the given ply.
    ///
    /// See [`p_feature`](Self::p_feature) for which plies are meaningful.
    ///
    /// # Panics
    ///
    /// Panics if `ply` is not less than [`MAX_PLY`].
    #[inline(always)]
    pub(crate) fn o_feature(&self, ply: usize) -> &PatternFeature {
        &self.o_features[ply]
    }

    /// Creates new pattern features from the given board position.
    pub fn new(board: &Board, ply: usize) -> Self {
        let mut pattern_features = Self::zeroed();
        let (p_feature, o_feature) = PatternFeature::pair_from_board(board);
        pattern_features.p_features[ply] = p_feature;
        pattern_features.o_features[ply] = o_feature;
        pattern_features
    }

    /// Incrementally updates pattern features after a move is made.
    ///
    /// The source slot at `ply` must describe the position before the move.
    /// `sq`, `flipped`, and `side_to_move` describe the move in that position.
    ///
    /// In that position `sq` must be empty and every square of `flipped` must
    /// hold a disc of the side not to move.
    ///
    /// # Panics
    ///
    /// Panics if the move flips no discs or `ply + 1` is outside the feature slots.
    #[inline(always)]
    pub(crate) fn update(
        &mut self,
        sq: Square,
        flipped: Bitboard,
        ply: usize,
        side_to_move: SideToMove,
    ) {
        assert!(ply < MAX_PLY - 1, "pattern update requires a successor ply");
        assert!(!flipped.is_empty(), "a move must flip at least one disc");

        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => unsafe {
                self.update_avx512(sq, flipped, ply, side_to_move)
            },
            all(target_arch = "x86_64", target_feature = "avx2") => unsafe {
                self.update_avx2(sq, flipped, ply, side_to_move)
            },
            all(target_arch = "aarch64", target_feature = "neon") => unsafe {
                self.update_neon(sq, flipped, ply, side_to_move)
            },
            _ => {
                self.update_scalar(sq, flipped, ply, side_to_move);
            }
        }
    }

    /// Computes only the successor side-to-move's [`PatternFeature`] after
    /// `(sq, flipped)` without modifying `self`.
    ///
    /// Used by leaf move-ordering evaluations that only need the child's
    /// side-to-move feature and immediately discard it.
    #[inline(always)]
    pub(crate) fn child_feature(
        &self,
        sq: Square,
        flipped: Bitboard,
        ply: usize,
        side_to_move: SideToMove,
    ) -> PatternFeature {
        debug_assert!(ply < MAX_PLY - 1, "child_feature requires a valid ply");
        debug_assert!(!flipped.is_empty(), "a move must flip at least one disc");

        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => unsafe {
                self.child_feature_avx512(sq, flipped, ply, side_to_move)
            },
            all(target_arch = "x86_64", target_feature = "avx2") => unsafe {
                self.child_feature_avx2(sq, flipped, ply, side_to_move)
            },
            all(target_arch = "aarch64", target_feature = "neon") => unsafe {
                self.child_feature_neon(sq, flipped, ply, side_to_move)
            },
            _ => self.child_feature_scalar(sq, flipped, ply, side_to_move),
        }
    }

    #[allow(dead_code)]
    fn child_feature_scalar(
        &self,
        sq: Square,
        flipped: Bitboard,
        ply: usize,
        side_to_move: SideToMove,
    ) -> PatternFeature {
        let mut out = if side_to_move == SideToMove::Player {
            self.o_features[ply]
        } else {
            self.p_features[ply]
        };

        for &[feature_idx, power] in EVAL_X2F[sq.index()].features() {
            let idx = feature_idx as usize;
            out.data[idx] = out.data[idx].wrapping_sub(power as u16);
        }
        for x in flipped.iter() {
            for &[feature_idx, power] in EVAL_X2F[x as usize].features() {
                let idx = feature_idx as usize;
                out.data[idx] = out.data[idx].wrapping_add(power as u16);
            }
        }
        out
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    fn child_feature_avx512(
        &self,
        sq: Square,
        flipped: Bitboard,
        ply: usize,
        side_to_move: SideToMove,
    ) -> PatternFeature {
        use std::arch::x86_64::*;

        unsafe {
            let base = if side_to_move == SideToMove::Player {
                self.o_features.get_unchecked(ply)
            } else {
                self.p_features.get_unchecked(ply)
            };
            let base_v = _mm512_load_si512(base.as_m512_ptr());
            let f = _mm512_load_si512(EVAL_FEATURE.get_unchecked(sq.index()).as_m512_ptr());
            let base_minus_f = _mm512_sub_epi16(base_v, f);

            let flipped_bits = flipped.bits();
            let sum_table = EVAL_FEATURE_U16_SUM.as_ptr().cast::<PatternFeature>();
            let load_u16_sum = |i: usize| {
                let mask = ((flipped_bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize;
                _mm512_load_si512((&*sum_table.add(i * FLIP_U16_VALUES + mask)).as_m512_ptr())
            };
            let s0 = load_u16_sum(0);
            let s1 = load_u16_sum(1);
            let s2 = load_u16_sum(2);
            let s3 = load_u16_sum(3);

            let sum = _mm512_add_epi16(_mm512_add_epi16(s0, s1), _mm512_add_epi16(s2, s3));
            let mut out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            _mm512_store_si512(
                out.as_mut_ptr().cast::<__m512i>(),
                _mm512_add_epi16(base_minus_f, sum),
            );
            out.assume_init()
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    fn child_feature_avx2(
        &self,
        sq: Square,
        flipped: Bitboard,
        ply: usize,
        side_to_move: SideToMove,
    ) -> PatternFeature {
        use std::arch::x86_64::*;

        unsafe {
            let base = if side_to_move == SideToMove::Player {
                self.o_features.get_unchecked(ply)
            } else {
                self.p_features.get_unchecked(ply)
            };
            let base_ptr = base.as_m256_ptr();
            let f_ptr = EVAL_FEATURE.get_unchecked(sq.index()).as_m256_ptr();
            let base_minus_f0 =
                _mm256_sub_epi16(_mm256_load_si256(base_ptr), _mm256_load_si256(f_ptr));
            let base_minus_f1 = _mm256_sub_epi16(
                _mm256_load_si256(base_ptr.add(1)),
                _mm256_load_si256(f_ptr.add(1)),
            );

            let flipped_bits = flipped.bits();
            let sum_table = EVAL_FEATURE_U16_SUM.as_ptr().cast::<PatternFeature>();
            let load_u16_sum = |i: usize| {
                let mask = ((flipped_bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize;
                (&*sum_table.add(i * FLIP_U16_VALUES + mask)).as_m256_ptr()
            };
            let s0 = load_u16_sum(0);
            let s1 = load_u16_sum(1);
            let s2 = load_u16_sum(2);
            let s3 = load_u16_sum(3);

            let sum0 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_load_si256(s0), _mm256_load_si256(s1)),
                _mm256_add_epi16(_mm256_load_si256(s2), _mm256_load_si256(s3)),
            );
            let sum1 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_load_si256(s0.add(1)), _mm256_load_si256(s1.add(1))),
                _mm256_add_epi16(_mm256_load_si256(s2.add(1)), _mm256_load_si256(s3.add(1))),
            );

            let mut out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let out_ptr = out.as_mut_ptr().cast::<__m256i>();
            _mm256_store_si256(out_ptr, _mm256_add_epi16(base_minus_f0, sum0));
            _mm256_store_si256(out_ptr.add(1), _mm256_add_epi16(base_minus_f1, sum1));
            out.assume_init()
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    fn child_feature_neon(
        &self,
        sq: Square,
        flipped: Bitboard,
        ply: usize,
        side_to_move: SideToMove,
    ) -> PatternFeature {
        use std::arch::aarch64::*;

        unsafe {
            let base = if side_to_move == SideToMove::Player {
                self.o_features.get_unchecked(ply)
            } else {
                self.p_features.get_unchecked(ply)
            };
            let base_ptr = base.as_neon_ptr();
            let f_ptr = EVAL_FEATURE.get_unchecked(sq.index()).as_neon_ptr();
            let bf0 = vsubq_s16(vld1q_s16(base_ptr), vld1q_s16(f_ptr));
            let bf1 = vsubq_s16(vld1q_s16(base_ptr.add(8)), vld1q_s16(f_ptr.add(8)));
            let bf2 = vsubq_s16(vld1q_s16(base_ptr.add(16)), vld1q_s16(f_ptr.add(16)));
            let bf3 = vsubq_s16(vld1q_s16(base_ptr.add(24)), vld1q_s16(f_ptr.add(24)));

            let flipped_bits = flipped.bits();
            let load_u16_sum = |i: usize| {
                EVAL_FEATURE_U16_SUM
                    .get_unchecked(i)
                    .get_unchecked(((flipped_bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize)
                    .as_neon_ptr()
            };
            let s0 = load_u16_sum(0);
            let s1 = load_u16_sum(1);
            let s2 = load_u16_sum(2);
            let s3 = load_u16_sum(3);

            let sum0 = vaddq_s16(
                vaddq_s16(vld1q_s16(s0), vld1q_s16(s1)),
                vaddq_s16(vld1q_s16(s2), vld1q_s16(s3)),
            );
            let sum1 = vaddq_s16(
                vaddq_s16(vld1q_s16(s0.add(8)), vld1q_s16(s1.add(8))),
                vaddq_s16(vld1q_s16(s2.add(8)), vld1q_s16(s3.add(8))),
            );
            let sum2 = vaddq_s16(
                vaddq_s16(vld1q_s16(s0.add(16)), vld1q_s16(s1.add(16))),
                vaddq_s16(vld1q_s16(s2.add(16)), vld1q_s16(s3.add(16))),
            );
            let sum3 = vaddq_s16(
                vaddq_s16(vld1q_s16(s0.add(24)), vld1q_s16(s1.add(24))),
                vaddq_s16(vld1q_s16(s2.add(24)), vld1q_s16(s3.add(24))),
            );

            let mut out = std::mem::MaybeUninit::<PatternFeature>::uninit();
            let out_ptr = out.as_mut_ptr().cast::<i16>();
            vst1q_s16(out_ptr, vaddq_s16(bf0, sum0));
            vst1q_s16(out_ptr.add(8), vaddq_s16(bf1, sum1));
            vst1q_s16(out_ptr.add(16), vaddq_s16(bf2, sum2));
            vst1q_s16(out_ptr.add(24), vaddq_s16(bf3, sum3));
            out.assume_init()
        }
    }

    /// Updates pattern features using the scalar fallback.
    #[allow(dead_code)]
    fn update_scalar(
        &mut self,
        sq: Square,
        flipped: Bitboard,
        ply: usize,
        side_to_move: SideToMove,
    ) {
        self.p_features[ply + 1] = self.p_features[ply];
        self.o_features[ply + 1] = self.o_features[ply];
        let p_out = &mut self.p_features[ply + 1].data;
        let o_out = &mut self.o_features[ply + 1].data;

        let placed = &EVAL_X2F[sq.index()];

        if side_to_move == SideToMove::Player {
            for &[feature_idx, power] in placed.features() {
                let idx = feature_idx as usize;
                let delta = power as u16;
                p_out[idx] = p_out[idx].wrapping_sub(delta << 1);
                o_out[idx] = o_out[idx].wrapping_sub(delta);
            }

            for x in flipped.iter() {
                let flipped_sq = &EVAL_X2F[x as usize];
                for &[feature_idx, power] in flipped_sq.features() {
                    let idx = feature_idx as usize;
                    let delta = power as u16;
                    p_out[idx] = p_out[idx].wrapping_sub(delta);
                    o_out[idx] = o_out[idx].wrapping_add(delta);
                }
            }
        } else {
            for &[feature_idx, power] in placed.features() {
                let idx = feature_idx as usize;
                let delta = power as u16;
                p_out[idx] = p_out[idx].wrapping_sub(delta);
                o_out[idx] = o_out[idx].wrapping_sub(delta << 1);
            }

            for x in flipped.iter() {
                let flipped_sq = &EVAL_X2F[x as usize];
                for &[feature_idx, power] in flipped_sq.features() {
                    let idx = feature_idx as usize;
                    let delta = power as u16;
                    p_out[idx] = p_out[idx].wrapping_add(delta);
                    o_out[idx] = o_out[idx].wrapping_sub(delta);
                }
            }
        }
    }

    /// Updates pattern features using the AVX-512BW implementation.
    ///
    /// Processes the whole 32-lane `u16` feature vector as a single 512-bit
    /// register and uses mask blends to avoid a hard-to-predict branch on
    /// `side_to_move`.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    fn update_avx512(
        &mut self,
        sq: Square,
        flipped: Bitboard,
        ply: usize,
        side_to_move: SideToMove,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let ef = &EVAL_FEATURE;
            let f = _mm512_load_si512(ef.get_unchecked(sq.index()).as_m512_ptr());
            let flipped_bits = flipped.bits();

            let sum_table = EVAL_FEATURE_U16_SUM.as_ptr().cast::<PatternFeature>();
            let load_u16_sum = |i: usize| {
                let mask = ((flipped_bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize;
                _mm512_load_si512((&*sum_table.add(i * FLIP_U16_VALUES + mask)).as_m512_ptr())
            };
            let s0 = load_u16_sum(0);
            let s1 = load_u16_sum(1);
            let s2 = load_u16_sum(2);
            let s3 = load_u16_sum(3);

            let sum = _mm512_add_epi16(_mm512_add_epi16(s0, s1), _mm512_add_epi16(s2, s3));

            let f_minus_sum = _mm512_sub_epi16(f, sum);
            let twof_plus_sum = _mm512_add_epi16(_mm512_add_epi16(f, f), sum);

            let p_feats = &mut self.p_features;
            let o_feats = &mut self.o_features;
            let p_in = _mm512_load_si512(p_feats.get_unchecked(ply).as_m512_ptr());
            let o_in = _mm512_load_si512(o_feats.get_unchecked(ply).as_m512_ptr());

            let p_out_ptr =
                std::ptr::from_mut(p_feats.get_unchecked_mut(ply + 1)).cast::<__m512i>();
            let o_out_ptr =
                std::ptr::from_mut(o_feats.get_unchecked_mut(ply + 1)).cast::<__m512i>();

            let side_mask: __mmask32 =
                0u32.wrapping_sub((side_to_move != SideToMove::Player) as u32);
            let delta_p = _mm512_mask_blend_epi16(side_mask, twof_plus_sum, f_minus_sum);
            let delta_o = _mm512_mask_blend_epi16(side_mask, f_minus_sum, twof_plus_sum);

            _mm512_store_si512(p_out_ptr, _mm512_sub_epi16(p_in, delta_p));
            _mm512_store_si512(o_out_ptr, _mm512_sub_epi16(o_in, delta_o));
        }
    }

    /// Updates pattern features using the AVX2 implementation.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    fn update_avx2(&mut self, sq: Square, flipped: Bitboard, ply: usize, side_to_move: SideToMove) {
        use std::arch::x86_64::*;

        unsafe {
            let ef = &EVAL_FEATURE;

            let f_ptr = ef.get_unchecked(sq.index()).as_m256_ptr();
            let f0 = _mm256_load_si256(f_ptr);
            let f1 = _mm256_load_si256(f_ptr.add(1));

            let flipped_bits = flipped.bits();
            let sum_table = EVAL_FEATURE_U16_SUM.as_ptr().cast::<PatternFeature>();
            let load_u16_sum = |i: usize| {
                let mask = ((flipped_bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize;
                (&*sum_table.add(i * FLIP_U16_VALUES + mask)).as_m256_ptr()
            };

            let s0 = load_u16_sum(0);
            let s1 = load_u16_sum(1);
            let s2 = load_u16_sum(2);
            let s3 = load_u16_sum(3);

            let sum0 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_load_si256(s0), _mm256_load_si256(s1)),
                _mm256_add_epi16(_mm256_load_si256(s2), _mm256_load_si256(s3)),
            );
            let sum1 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_load_si256(s0.add(1)), _mm256_load_si256(s1.add(1))),
                _mm256_add_epi16(_mm256_load_si256(s2.add(1)), _mm256_load_si256(s3.add(1))),
            );

            let f2_0 = _mm256_slli_epi16(f0, 1);
            let f2_1 = _mm256_slli_epi16(f1, 1);
            let f_minus_sum_0 = _mm256_sub_epi16(f0, sum0);
            let f_minus_sum_1 = _mm256_sub_epi16(f1, sum1);
            let twof_plus_sum_0 = _mm256_add_epi16(f2_0, sum0);
            let twof_plus_sum_1 = _mm256_add_epi16(f2_1, sum1);

            let p_feats = &mut self.p_features;
            let o_feats = &mut self.o_features;
            let p_in_ptr = p_feats.get_unchecked(ply).as_m256_ptr();
            let o_in_ptr = o_feats.get_unchecked(ply).as_m256_ptr();
            let p_in0 = _mm256_load_si256(p_in_ptr);
            let p_in1 = _mm256_load_si256(p_in_ptr.add(1));
            let o_in0 = _mm256_load_si256(o_in_ptr);
            let o_in1 = _mm256_load_si256(o_in_ptr.add(1));

            let p_out_ptr =
                std::ptr::from_mut(p_feats.get_unchecked_mut(ply + 1)).cast::<__m256i>();
            let o_out_ptr =
                std::ptr::from_mut(o_feats.get_unchecked_mut(ply + 1)).cast::<__m256i>();

            let side_mask =
                _mm256_set1_epi16(0i16.wrapping_sub((side_to_move != SideToMove::Player) as i16));
            let delta_p0 = _mm256_blendv_epi8(twof_plus_sum_0, f_minus_sum_0, side_mask);
            let delta_p1 = _mm256_blendv_epi8(twof_plus_sum_1, f_minus_sum_1, side_mask);
            let delta_o0 = _mm256_blendv_epi8(f_minus_sum_0, twof_plus_sum_0, side_mask);
            let delta_o1 = _mm256_blendv_epi8(f_minus_sum_1, twof_plus_sum_1, side_mask);

            let p_out0 = _mm256_sub_epi16(p_in0, delta_p0);
            let p_out1 = _mm256_sub_epi16(p_in1, delta_p1);
            let o_out0 = _mm256_sub_epi16(o_in0, delta_o0);
            let o_out1 = _mm256_sub_epi16(o_in1, delta_o1);

            _mm256_store_si256(p_out_ptr, p_out0);
            _mm256_store_si256(p_out_ptr.add(1), p_out1);
            _mm256_store_si256(o_out_ptr, o_out0);
            _mm256_store_si256(o_out_ptr.add(1), o_out1);
        }
    }

    /// Updates pattern features using the ARM NEON implementation.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    fn update_neon(&mut self, sq: Square, flipped: Bitboard, ply: usize, side_to_move: SideToMove) {
        use std::arch::aarch64::*;

        unsafe {
            let ef = &EVAL_FEATURE;
            let f_ptr = ef.get_unchecked(sq.index()).as_neon_ptr();
            let f0 = vld1q_s16(f_ptr);
            let f1 = vld1q_s16(f_ptr.add(8));
            let f2 = vld1q_s16(f_ptr.add(16));
            let f3 = vld1q_s16(f_ptr.add(24));

            let flipped_bits = flipped.bits();
            let load_u16_sum = |i: usize| {
                EVAL_FEATURE_U16_SUM
                    .get_unchecked(i)
                    .get_unchecked(((flipped_bits >> (i * FLIP_U16_BITS)) & FLIP_U16_MASK) as usize)
                    .as_neon_ptr()
            };

            let s0 = load_u16_sum(0);
            let s1 = load_u16_sum(1);
            let s2 = load_u16_sum(2);
            let s3 = load_u16_sum(3);

            let sum0 = vaddq_s16(
                vaddq_s16(vld1q_s16(s0), vld1q_s16(s1)),
                vaddq_s16(vld1q_s16(s2), vld1q_s16(s3)),
            );
            let sum1 = vaddq_s16(
                vaddq_s16(vld1q_s16(s0.add(8)), vld1q_s16(s1.add(8))),
                vaddq_s16(vld1q_s16(s2.add(8)), vld1q_s16(s3.add(8))),
            );
            let sum2 = vaddq_s16(
                vaddq_s16(vld1q_s16(s0.add(16)), vld1q_s16(s1.add(16))),
                vaddq_s16(vld1q_s16(s2.add(16)), vld1q_s16(s3.add(16))),
            );
            let sum3 = vaddq_s16(
                vaddq_s16(vld1q_s16(s0.add(24)), vld1q_s16(s1.add(24))),
                vaddq_s16(vld1q_s16(s2.add(24)), vld1q_s16(s3.add(24))),
            );

            let p_feats = &mut self.p_features;
            let o_feats = &mut self.o_features;
            let p_in_ptr = p_feats.get_unchecked(ply).as_neon_ptr();
            let o_in_ptr = o_feats.get_unchecked(ply).as_neon_ptr();

            // Both outputs subtract one `f`, and that part does not depend on the
            // sum rows, so it is folded into the inputs while those loads are
            // still in flight. What remains after the sum arrives is `2f + sum`
            // reduced to `f + sum` for the mover and a bare add for the other.
            let p_less_f0 = vsubq_s16(vld1q_s16(p_in_ptr), f0);
            let p_less_f1 = vsubq_s16(vld1q_s16(p_in_ptr.add(8)), f1);
            let p_less_f2 = vsubq_s16(vld1q_s16(p_in_ptr.add(16)), f2);
            let p_less_f3 = vsubq_s16(vld1q_s16(p_in_ptr.add(24)), f3);

            let o_less_f0 = vsubq_s16(vld1q_s16(o_in_ptr), f0);
            let o_less_f1 = vsubq_s16(vld1q_s16(o_in_ptr.add(8)), f1);
            let o_less_f2 = vsubq_s16(vld1q_s16(o_in_ptr.add(16)), f2);
            let o_less_f3 = vsubq_s16(vld1q_s16(o_in_ptr.add(24)), f3);

            let f_plus_sum_0 = vaddq_s16(f0, sum0);
            let f_plus_sum_1 = vaddq_s16(f1, sum1);
            let f_plus_sum_2 = vaddq_s16(f2, sum2);
            let f_plus_sum_3 = vaddq_s16(f3, sum3);

            let p_out_ptr = std::ptr::from_mut(p_feats.get_unchecked_mut(ply + 1)).cast::<i16>();
            let o_out_ptr = std::ptr::from_mut(o_feats.get_unchecked_mut(ply + 1)).cast::<i16>();

            if side_to_move == SideToMove::Player {
                vst1q_s16(p_out_ptr, vsubq_s16(p_less_f0, f_plus_sum_0));
                vst1q_s16(p_out_ptr.add(8), vsubq_s16(p_less_f1, f_plus_sum_1));
                vst1q_s16(p_out_ptr.add(16), vsubq_s16(p_less_f2, f_plus_sum_2));
                vst1q_s16(p_out_ptr.add(24), vsubq_s16(p_less_f3, f_plus_sum_3));

                vst1q_s16(o_out_ptr, vaddq_s16(o_less_f0, sum0));
                vst1q_s16(o_out_ptr.add(8), vaddq_s16(o_less_f1, sum1));
                vst1q_s16(o_out_ptr.add(16), vaddq_s16(o_less_f2, sum2));
                vst1q_s16(o_out_ptr.add(24), vaddq_s16(o_less_f3, sum3));
            } else {
                vst1q_s16(p_out_ptr, vaddq_s16(p_less_f0, sum0));
                vst1q_s16(p_out_ptr.add(8), vaddq_s16(p_less_f1, sum1));
                vst1q_s16(p_out_ptr.add(16), vaddq_s16(p_less_f2, sum2));
                vst1q_s16(p_out_ptr.add(24), vaddq_s16(p_less_f3, sum3));

                vst1q_s16(o_out_ptr, vsubq_s16(o_less_f0, f_plus_sum_0));
                vst1q_s16(o_out_ptr.add(8), vsubq_s16(o_less_f1, f_plus_sum_1));
                vst1q_s16(o_out_ptr.add(16), vsubq_s16(o_less_f2, f_plus_sum_2));
                vst1q_s16(o_out_ptr.add(24), vsubq_s16(o_less_f3, f_plus_sum_3));
            }
        }
    }
}

/// Returns the ternary color of a square: 0 = player, 1 = opponent, 2 = empty.
#[allow(dead_code)]
#[inline]
fn get_square_color(board: &Board, sq: Square) -> u16 {
    if board.player().contains(sq) {
        0
    } else if board.opponent().contains(sq) {
        1
    } else {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn row_rejects_a_pattern_index_outside_the_table() {
        let _ = PatternFeature::new().row(NUM_PATTERN_FEATURES);
    }

    #[test]
    fn feature_offsets_match_the_production_pattern_partitions() {
        let mut max_feature = PatternFeature::new();
        let zero_feature = PatternFeature::new();
        let mut start = 0;
        for (i, squares) in [10; 12]
            .into_iter()
            .chain([9; 8])
            .chain([8; 8])
            .chain([7; 4])
            .enumerate()
        {
            let size = 3usize.pow(squares);
            assert_eq!(calc_pattern_size(i), size);
            assert_eq!(zero_feature.row(i), start);
            max_feature.set(i, (size - 1) as u16);
            assert_eq!(max_feature.row(i), start + size - 1);
            start += size;
        }
        assert_eq!(start, INPUT_FEATURE_DIMS);
        assert_eq!(start, 927_288);
    }
    use crate::flip;

    #[derive(Clone, Copy)]
    struct MoveCase {
        label: &'static str,
        board: Board,
        sq: Square,
        flipped: Bitboard,
        side_to_move: SideToMove,
        ply: usize,
    }

    fn bitboard(squares: &[Square]) -> Bitboard {
        let mut bits = 0u64;
        for &sq in squares {
            bits |= 1u64 << sq.index();
        }
        Bitboard::new(bits)
    }

    fn board(player: &[Square], opponent: &[Square]) -> Board {
        Board::from_bitboards(bitboard(player), bitboard(opponent))
    }

    fn pow3(exp: usize) -> usize {
        let mut value = 1;
        for _ in 0..exp {
            value *= 3;
        }
        value
    }

    fn reference_color(board: &Board, sq: Square) -> u16 {
        if board.player().contains(sq) {
            0
        } else if board.opponent().contains(sq) {
            1
        } else {
            2
        }
    }

    fn reference_pattern_value(board: &Board, feature: &FeatureToCoordinate) -> u16 {
        let mut value = 0u16;
        for &sq in &feature.squares[..feature.n_square] {
            value = value * 3 + reference_color(board, sq);
        }
        value
    }

    fn expected_square_power(feature: &FeatureToCoordinate, sq: Square) -> Option<u32> {
        for (pos, &pattern_sq) in feature.squares[..feature.n_square].iter().enumerate() {
            if pattern_sq == sq {
                return Some(pow3(feature.n_square - pos - 1) as u32);
            }
        }
        None
    }

    #[track_caller]
    fn assert_pattern_feature_eq(
        label: &str,
        slot: &str,
        expected: &PatternFeature,
        actual: &PatternFeature,
    ) {
        for idx in 0..FEATURE_VECTOR_SIZE {
            assert_eq!(actual[idx], expected[idx], "{label} {slot}[{idx}]");
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[track_caller]
    fn assert_features_match(
        label: &str,
        expected: &PatternFeatures,
        actual: &PatternFeatures,
        ply: usize,
    ) {
        assert_pattern_feature_eq(
            label,
            "player",
            expected.p_feature(ply),
            actual.p_feature(ply),
        );
        assert_pattern_feature_eq(
            label,
            "opponent",
            expected.o_feature(ply),
            actual.o_feature(ply),
        );
    }

    fn rebuilt_board_after(case: MoveCase) -> Board {
        match case.side_to_move {
            SideToMove::Player => case.board.make_move_with_flipped(case.flipped, case.sq),
            SideToMove::Opponent => Board::from_bitboards(
                case.board.player() & !case.flipped,
                case.board.opponent() | case.flipped | case.sq.bitboard(),
            ),
        }
    }

    #[track_caller]
    fn assert_case_matches_full_rebuild(updated: &PatternFeatures, case: MoveCase) {
        let rebuilt = rebuilt_board_after(case);
        let fresh = PatternFeatures::new(&rebuilt, case.ply + 1);

        match case.side_to_move {
            SideToMove::Player => {
                assert_pattern_feature_eq(
                    case.label,
                    "player",
                    fresh.o_feature(case.ply + 1),
                    updated.p_feature(case.ply + 1),
                );
                assert_pattern_feature_eq(
                    case.label,
                    "opponent",
                    fresh.p_feature(case.ply + 1),
                    updated.o_feature(case.ply + 1),
                );
            }
            SideToMove::Opponent => {
                assert_pattern_feature_eq(
                    case.label,
                    "player",
                    fresh.p_feature(case.ply + 1),
                    updated.p_feature(case.ply + 1),
                );
                assert_pattern_feature_eq(
                    case.label,
                    "opponent",
                    fresh.o_feature(case.ply + 1),
                    updated.o_feature(case.ply + 1),
                );
            }
        }
    }

    #[track_caller]
    fn assert_case_flips_match_move_generator(case: MoveCase) {
        let generated = match case.side_to_move {
            SideToMove::Player => flip::flip(case.sq, case.board.player(), case.board.opponent()),
            SideToMove::Opponent => flip::flip(case.sq, case.board.opponent(), case.board.player()),
        };

        assert_eq!(generated, case.flipped, "{} flipped discs", case.label);
    }

    fn update_cases() -> [MoveCase; 6] {
        [
            MoveCase {
                label: "opening player move",
                board: Board::new(),
                sq: Square::D3,
                flipped: Square::D4.bitboard(),
                side_to_move: SideToMove::Player,
                ply: 0,
            },
            MoveCase {
                label: "opening opponent move",
                board: Board::new(),
                sq: Square::C5,
                flipped: Square::D5.bitboard(),
                side_to_move: SideToMove::Opponent,
                ply: 1,
            },
            MoveCase {
                label: "edge line flip",
                board: board(&[Square::A1], &[Square::B1, Square::C1, Square::D1]),
                sq: Square::E1,
                flipped: bitboard(&[Square::B1, Square::C1, Square::D1]),
                side_to_move: SideToMove::Player,
                ply: 10,
            },
            MoveCase {
                label: "multi direction flip",
                board: board(
                    &[Square::D1, Square::A4, Square::D8],
                    &[
                        Square::D2,
                        Square::D3,
                        Square::B4,
                        Square::C4,
                        Square::D5,
                        Square::D6,
                        Square::D7,
                    ],
                ),
                sq: Square::D4,
                flipped: bitboard(&[
                    Square::D2,
                    Square::D3,
                    Square::B4,
                    Square::C4,
                    Square::D5,
                    Square::D6,
                    Square::D7,
                ]),
                side_to_move: SideToMove::Player,
                ply: 15,
            },
            MoveCase {
                label: "diagonal flip across every u16 chunk",
                board: board(
                    &[Square::A1],
                    &[
                        Square::B2,
                        Square::C3,
                        Square::D4,
                        Square::E5,
                        Square::F6,
                        Square::G7,
                    ],
                ),
                sq: Square::H8,
                flipped: bitboard(&[
                    Square::B2,
                    Square::C3,
                    Square::D4,
                    Square::E5,
                    Square::F6,
                    Square::G7,
                ]),
                side_to_move: SideToMove::Player,
                ply: 3,
            },
            MoveCase {
                label: "high ply opponent corner move",
                board: board(&[Square::B1], &[Square::C1]),
                sq: Square::A1,
                flipped: Square::B1.bitboard(),
                side_to_move: SideToMove::Opponent,
                ply: MAX_PLY - 2,
            },
        ]
    }

    #[test]
    fn pattern_definitions_have_unique_squares() {
        for (idx, feature) in EVAL_F2X.iter().enumerate() {
            let mut seen = [false; BOARD_SQUARES];
            for &sq in &feature.squares[..feature.n_square] {
                assert!(
                    !seen[sq.index()],
                    "pattern {idx} contains {sq:?} more than once"
                );
                seen[sq.index()] = true;
            }
        }
    }

    #[test]
    fn pattern_features_new_encodes_pattern_digits_for_both_perspectives() {
        let board = board(
            &[Square::A1, Square::D1, Square::D5, Square::E4],
            &[Square::B1, Square::H1, Square::D4, Square::E5],
        );
        let ply = 7;
        let features = PatternFeatures::new(&board, ply);
        let switched = board.switch_players();

        // Pattern 0 is row 1 + X squares (B2, G2, both empty = 2 here).
        assert_eq!(
            features.p_feature(ply)[0],
            9 * (729 + 2 * 243 + 2 * 27 + 2 * 9 + 2 * 3 + 1) + 2 * 3 + 2
        );
        assert_eq!(
            features.o_feature(ply)[0],
            9 * (2187 + 2 * 243 + 81 + 2 * 27 + 2 * 9 + 2 * 3) + 2 * 3 + 2
        );

        for (idx, feature) in EVAL_F2X.iter().enumerate() {
            assert_eq!(
                features.p_feature(ply)[idx],
                reference_pattern_value(&board, feature),
                "player {idx}"
            );
            assert_eq!(
                features.o_feature(ply)[idx],
                reference_pattern_value(&switched, feature),
                "opponent {idx}"
            );
        }
    }

    #[test]
    fn forward_and_reverse_square_maps_are_exact_inverses() {
        for (sq_idx, sq) in Square::iter().enumerate() {
            let mut expected_feature = [0u16; FEATURE_VECTOR_SIZE];
            let mut expected_pairs = [[0u32; 2]; MAX_FEATURES_PER_SQUARE];
            let mut expected_count = 0usize;

            for (feature_idx, feature) in EVAL_F2X.iter().enumerate() {
                if let Some(power) = expected_square_power(feature, sq) {
                    expected_feature[feature_idx] = power as u16;
                    assert!(
                        expected_count < MAX_FEATURES_PER_SQUARE,
                        "{sq:?} participates in more than {MAX_FEATURES_PER_SQUARE} patterns"
                    );
                    expected_pairs[expected_count] = [feature_idx as u32, power];
                    expected_count += 1;
                }
            }

            assert!(expected_count > 0, "{sq:?} is not covered by any pattern");
            assert_eq!(EVAL_FEATURE[sq_idx].data, expected_feature, "{sq:?}");

            let x2f = &EVAL_X2F[sq_idx];
            assert_eq!(x2f.n_features as usize, expected_count, "{sq:?}");
            assert_eq!(x2f.features(), &expected_pairs[..expected_count], "{sq:?}");
        }
    }

    #[test]
    fn incremental_update_matches_full_rebuild_for_movegen_verified_cases() {
        for case in update_cases() {
            assert_case_flips_match_move_generator(case);

            let mut updated = PatternFeatures::new(&case.board, case.ply);
            updated.update(case.sq, case.flipped, case.ply, case.side_to_move);

            assert_case_matches_full_rebuild(&updated, case);
        }
    }

    #[test]
    fn scalar_update_matches_full_rebuild_for_movegen_verified_cases() {
        for case in update_cases() {
            assert_case_flips_match_move_generator(case);

            let mut updated = PatternFeatures::new(&case.board, case.ply);
            updated.update_scalar(case.sq, case.flipped, case.ply, case.side_to_move);

            assert_case_matches_full_rebuild(&updated, case);
        }
    }

    #[test]
    #[should_panic(expected = "a move must flip at least one disc")]
    fn update_rejects_empty_flip_mask() {
        let board = Board::from_bitboards(Bitboard::new(0), Bitboard::new(0));
        let mut features = PatternFeatures::new(&board, 0);
        features.update(Square::A1, Bitboard::new(0), 0, SideToMove::Player);
    }

    #[test]
    fn update_rejects_a_missing_successor_without_writing() {
        let zero = PatternFeature::new();
        let mut features = PatternFeatures::zeroed();
        for ply in [MAX_PLY - 1, MAX_PLY, usize::MAX] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                features.update(Square::A1, Square::B1.bitboard(), ply, SideToMove::Player);
            }));
            assert!(result.is_err());
        }
        assert_eq!(features.p_feature(MAX_PLY - 1).data, zero.data);
        assert_eq!(features.o_feature(MAX_PLY - 1).data, zero.data);
    }

    #[test]
    fn scalar_update_wraps_raw_seeded_features() {
        let mut features = PatternFeatures::zeroed();
        features.update_scalar(Square::A1, Square::B1.bitboard(), 0, SideToMove::Player);

        for lane in 0..NUM_PATTERN_FEATURES {
            let placed = i32::from(EVAL_FEATURE[Square::A1.index()][lane]);
            let flipped = i32::from(EVAL_FEATURE[Square::B1.index()][lane]);
            assert_eq!(features.p_feature(1)[lane], (-2 * placed - flipped) as u16);
            assert_eq!(features.o_feature(1)[lane], (-placed + flipped) as u16);
        }
    }

    #[cfg(any(
        all(
            target_arch = "x86_64",
            any(target_feature = "avx512bw", target_feature = "avx2")
        ),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    #[test]
    fn eval_feature_u16_sum_matches_scalar_square_sums_for_every_mask() {
        for (chunk_idx, chunk) in EVAL_FEATURE_U16_SUM.iter().enumerate() {
            for (mask, entry) in chunk.iter().enumerate() {
                let mut expected = [0u16; FEATURE_VECTOR_SIZE];

                for bit in 0..FLIP_U16_BITS {
                    if (mask & (1usize << bit)) == 0 {
                        continue;
                    }

                    let square_idx = chunk_idx * FLIP_U16_BITS + bit;
                    for (feature_idx, expected_value) in expected.iter_mut().enumerate() {
                        *expected_value += EVAL_FEATURE[square_idx][feature_idx];
                    }
                }

                assert_eq!(entry.data, expected, "chunk {chunk_idx}, mask {mask:#06x}");
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn avx2_update_matches_scalar_for_move_cases() {
        for case in update_cases() {
            let mut expected = PatternFeatures::new(&case.board, case.ply);
            expected.update_scalar(case.sq, case.flipped, case.ply, case.side_to_move);

            let mut actual = PatternFeatures::new(&case.board, case.ply);
            unsafe {
                actual.update_avx2(case.sq, case.flipped, case.ply, case.side_to_move);
            }

            assert_features_match(case.label, &expected, &actual, case.ply + 1);
        }
    }

    #[test]
    fn child_feature_matches_scalar_update_for_move_cases() {
        for case in update_cases() {
            let mut expected = PatternFeatures::new(&case.board, case.ply);
            expected.update_scalar(case.sq, case.flipped, case.ply, case.side_to_move);
            let expected_child = if case.side_to_move == SideToMove::Player {
                expected.o_feature(case.ply + 1)
            } else {
                expected.p_feature(case.ply + 1)
            };

            let features = PatternFeatures::new(&case.board, case.ply);
            let scalar =
                features.child_feature_scalar(case.sq, case.flipped, case.ply, case.side_to_move);
            let active = features.child_feature(case.sq, case.flipped, case.ply, case.side_to_move);

            assert_eq!(
                scalar.data[..NUM_PATTERN_FEATURES],
                expected_child.data[..NUM_PATTERN_FEATURES],
                "scalar child_feature mismatch for {}",
                case.label
            );
            assert_eq!(
                active.data[..NUM_PATTERN_FEATURES],
                expected_child.data[..NUM_PATTERN_FEATURES],
                "active child_feature mismatch for {}",
                case.label
            );
        }
    }

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn sample_boards() -> Vec<Board> {
        let mut boards = vec![
            Board::from_bitboards(0, 0),
            Board::new(),
            Board::from_bitboards(u64::MAX, 0),
            Board::from_bitboards(0, u64::MAX),
            Board::from_bitboards(0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
            Board::from_bitboards(0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA),
        ];
        for case in update_cases() {
            boards.push(case.board);
            boards.push(rebuilt_board_after(case));
        }
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..100 {
            let a = next_u64(&mut state);
            let b = next_u64(&mut state);
            let player = a & b;
            let opponent = a & !b;
            boards.push(Board::from_bitboards(player, opponent));
        }
        boards
    }

    #[test]
    fn from_board_and_new_match_scalar_reference_across_positions() {
        for (i, board) in sample_boards().into_iter().enumerate() {
            let label = format!("sample board {i}");
            let expected_p = PatternFeature::from_board_scalar(&board);
            let (pair_scalar_p, pair_scalar_o) = PatternFeature::pair_from_board_scalar(&board);
            assert_pattern_feature_eq(&label, "scalar p", &expected_p, &pair_scalar_p);

            let active_p = PatternFeature::from_board(&board);
            assert_pattern_feature_eq(&label, "from_board", &expected_p, &active_p);

            let ply = i % MAX_PLY;
            let active_pair = PatternFeatures::new(&board, ply);
            assert_pattern_feature_eq(&label, "new p", &pair_scalar_p, active_pair.p_feature(ply));
            assert_pattern_feature_eq(&label, "new o", &pair_scalar_o, active_pair.o_feature(ply));

            for (idx, feature) in EVAL_F2X.iter().enumerate() {
                assert_eq!(
                    active_p[idx],
                    reference_pattern_value(&board, feature),
                    "{label} ref[{idx}]"
                );
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn avx2_from_board_and_pair_match_scalar() {
        for (i, board) in sample_boards().into_iter().enumerate() {
            let label = format!("avx2 sample board {i}");
            let (expected_p, expected_o) = PatternFeature::pair_from_board_scalar(&board);

            let actual_single = unsafe { PatternFeature::from_board_avx2(&board) };
            let (actual_p, actual_o) = unsafe { PatternFeature::pair_from_board_avx2(&board) };

            assert_pattern_feature_eq(&label, "from_board_avx2", &expected_p, &actual_single);
            assert_pattern_feature_eq(&label, "pair_avx2 p", &expected_p, &actual_p);
            assert_pattern_feature_eq(&label, "pair_avx2 o", &expected_o, &actual_o);
        }
    }
}
