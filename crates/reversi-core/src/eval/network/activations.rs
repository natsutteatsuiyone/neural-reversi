//! Activation functions for neural network evaluation.
//!
//! Reference:
//! - [Clipped ReLU](https://github.com/official-stockfish/Stockfish/blob/f3bfce353168b03e4fedce515de1898c691f81ec/src/nnue/layers/clipped_relu.h)
//! - [Squared Clipped ReLU](https://github.com/official-stockfish/Stockfish/blob/f3bfce353168b03e4fedce515de1898c691f81ec/src/nnue/layers/sqr_clipped_relu.h)

#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
use crate::util::align::Align64;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::*;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use std::arch::aarch64::*;

/// Right shift for the hidden linear branch (`(h + 32) >> 6`): at
/// `weight_scale_hidden = 128` (`1.0 = 128 * 255 = 32640`), `HIDDEN_ACT_SCALE = 2.0`
/// reaches full `u8` (`255`) at `h = 0.5` (`16320`).
const HIDDEN_RELU_SHIFT: i32 = 6;
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
const HIDDEN_RELU_ROUND: i16 = 1 << (HIDDEN_RELU_SHIFT - 1);

/// Right shift for the hidden squared branch (`(clamp(h, i16)^2 + 2^19) >> 20`).
const HIDDEN_SQR_SHIFT: u32 = (HIDDEN_RELU_SHIFT * 2 + 8) as u32;
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
const HIDDEN_SQR_ROUND: u64 = 1u64 << (HIDDEN_SQR_SHIFT - 1);

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const SIMD_SQR_SHIFT: i32 = HIDDEN_SQR_SHIFT as i32 - 16;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const SIMD_SQR_ROUND: i16 = 1 << (SIMD_SQR_SHIFT - 1);

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
// `vqdmulhq_s16` removes 15 scale bits; `vqrshrun_n_s16` rounds and shifts away the rest.
const NEON_SQR_SHIFT: i32 = HIDDEN_SQR_SHIFT as i32 - 15;

/// Applies a clipped ReLU activation function to `input`.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
#[inline(always)]
fn clipped_relu_scalar(input: &[i32], output: &mut [u8]) {
    for (out, &value) in output.iter_mut().zip(input) {
        *out = (value.saturating_add(i32::from(HIDDEN_RELU_ROUND)) >> HIDDEN_RELU_SHIFT)
            .clamp(0, 255) as u8;
    }
}

/// Applies the squared clipped ReLU activation to `input`.
///
/// Negative inputs are squared just like positive ones (no rectification) before scaling and clipping.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
#[inline(always)]
fn sqr_clipped_relu_scalar(input: &[i32], output: &mut [u8]) {
    for (out, &value) in output.iter_mut().zip(input) {
        let saturated = i64::from(value.clamp(i16::MIN as i32, i16::MAX as i32));
        let val =
            (((saturated * saturated) as u64 + HIDDEN_SQR_ROUND) >> HIDDEN_SQR_SHIFT).min(255);
        *out = val as u8;
    }
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
const fn identity_store_order<const N: usize>() -> [usize; N] {
    let mut order = [0; N];
    let mut i = 0;
    while i < N {
        order[i] = i;
        i += 1;
    }
    order
}

/// Returns the mapping `store_order[phys] = canonical` produced by the
/// 16-input paired activation kernels on the active compilation target.
pub const fn sqr_clipped_and_clipped_relu_16_store_order() -> [usize; 32] {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => avx512_paired_16_store_order(),
        all(target_arch = "x86_64", target_feature = "avx2") => avx2_paired_16_store_order(),
        _ => identity_store_order(),
    }
}

#[cfg(any(test, all(target_arch = "x86_64", target_feature = "avx512bw")))]
const fn avx512_paired_16_store_order() -> [usize; 32] {
    [
        0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15, 24,
        25, 26, 27, 28, 29, 30, 31,
    ]
}

#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    )
))]
const fn avx2_paired_16_store_order() -> [usize; 32] {
    [
        0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27, 4, 5, 6, 7, 12, 13, 14, 15, 20,
        21, 22, 23, 28, 29, 30, 31,
    ]
}

/// Applies the paired activation to 16 `i32` inputs in an AVX-512 register, returning
/// 32 `u8` activations in [`avx512_paired_16_store_order`] order.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
pub(super) fn sqr_clipped_and_clipped_relu_16_avx512_regs(v: __m512i) -> __m256i {
    unsafe {
        let words = _mm512_cvtsepi32_epi16(v);
        let sqr_round = _mm256_set1_epi16(SIMD_SQR_ROUND);
        let relu_round = _mm256_set1_epi16(HIDDEN_RELU_ROUND);
        let sqr_words = _mm256_srli_epi16::<SIMD_SQR_SHIFT>(_mm256_add_epi16(
            _mm256_mulhi_epi16(words, words),
            sqr_round,
        ));
        let relu_words =
            _mm256_srai_epi16::<HIDDEN_RELU_SHIFT>(_mm256_adds_epi16(words, relu_round));
        _mm256_packus_epi16(sqr_words, relu_words)
    }
}

/// Applies the paired activation to 16 `i32` inputs in AVX2 registers, returning
/// 32 `u8` activations in [`avx2_paired_16_store_order`] order.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    any(test, not(target_feature = "avx512bw"))
))]
#[inline(always)]
pub(super) fn sqr_clipped_and_clipped_relu_16_avx2_regs(v0: __m256i, v1: __m256i) -> __m256i {
    unsafe {
        let words = _mm256_packs_epi32(v0, v1);
        let sqr_round = _mm256_set1_epi16(SIMD_SQR_ROUND);
        let relu_round = _mm256_set1_epi16(HIDDEN_RELU_ROUND);
        let sqr_words = _mm256_srli_epi16::<SIMD_SQR_SHIFT>(_mm256_add_epi16(
            _mm256_mulhi_epi16(words, words),
            sqr_round,
        ));
        let relu_words =
            _mm256_srai_epi16::<HIDDEN_RELU_SHIFT>(_mm256_adds_epi16(words, relu_round));
        _mm256_packus_epi16(sqr_words, relu_words)
    }
}

/// Applies the paired activation to 16 `i32` inputs in NEON registers, returning
/// `(sqr[0..16], relu[0..16])` in natural order.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(super) fn sqr_clipped_and_clipped_relu_16_neon_regs(
    v0: int32x4_t,
    v1: int32x4_t,
    v2: int32x4_t,
    v3: int32x4_t,
) -> (uint8x16_t, uint8x16_t) {
    unsafe {
        // Saturating to i16 is shared by both outputs. Values outside the i16
        // range already saturate either activation's final u8 result.
        let s0 = vqmovn_high_s32(vqmovn_s32(v0), v1);
        let s1 = vqmovn_high_s32(vqmovn_s32(v2), v3);

        let relu =
            vqrshrun_high_n_s16::<HIDDEN_RELU_SHIFT>(vqrshrun_n_s16::<HIDDEN_RELU_SHIFT>(s0), s1);

        let sqr0 = vqdmulhq_s16(s0, s0);
        let sqr1 = vqdmulhq_s16(s1, s1);
        let sqr =
            vqrshrun_high_n_s16::<NEON_SQR_SHIFT>(vqrshrun_n_s16::<NEON_SQR_SHIFT>(sqr0), sqr1);

        (sqr, relu)
    }
}

/// Applies [`sqr_clipped_relu_scalar`] and [`clipped_relu_scalar`] to the first 16
/// values of `input`, writing `[sqr[0..16], relu[0..16]]` into `output[..32]`.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
#[inline(always)]
pub fn sqr_clipped_and_clipped_relu_16<const IN: usize, const OUT: usize>(
    input: &Align64<[i32; IN]>,
    output: &mut Align64<[u8; OUT]>,
) {
    const { assert!(IN >= 16 && OUT >= 32) };

    let (sqr_out, relu_out) = output[..32].split_at_mut(16);
    sqr_clipped_relu_scalar(&input[..16], sqr_out);
    clipped_relu_scalar(&input[..16], relu_out);
}

/// Returns the mapping `store_order[phys] = canonical` produced by the
/// 16-bit paired activation register helpers (`sqr_clipped_and_clipped_relu_32_*_u16_regs`)
/// on the active compilation target.
pub const fn sqr_clipped_and_clipped_relu_32_u16_store_order() -> [usize; 64] {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => avx512_paired_u16_store_order(),
        all(target_arch = "x86_64", target_feature = "avx2") => avx2_paired_u16_store_order(),
        _ => identity_store_order(),
    }
}

#[cfg(any(test, all(target_arch = "x86_64", target_feature = "avx512bw")))]
const fn avx512_paired_u16_store_order() -> [usize; 64] {
    let mut order = [0; 64];
    let mut i = 0;
    while i < 64 {
        let base = (i / 32) * 32;
        let p = i % 32;
        let lane = p / 8;
        let in_lane = p % 8;
        let half = (in_lane / 4) * 16;
        order[i] = base + half + lane * 4 + (in_lane % 4);
        i += 1;
    }
    order
}

#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    )
))]
const fn avx2_paired_u16_store_order() -> [usize; 64] {
    let mut order = [0; 64];
    let mut i = 0;
    while i < 64 {
        let base = (i / 32) * 32;
        let p = i % 32;
        let reg = (p / 16) * 16;
        let in_reg = p % 16;
        let lane = (in_reg / 8) * 4;
        let half = ((in_reg % 8) / 4) * 8;
        order[i] = base + reg + half + lane + (in_reg % 4);
        i += 1;
    }
    order
}

/// Computes the paired activation as two `i16` vectors (`sqr`, `relu`) clamped
/// to `0..=255` in [`avx512_paired_u16_store_order`] order so `OutputLayer` can
/// consume them directly without a pack-to-`u8` and widen-to-`i16` round-trip.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
pub(super) fn sqr_clipped_and_clipped_relu_32_avx512_u16_regs(
    v0: __m512i,
    v1: __m512i,
) -> (__m512i, __m512i) {
    unsafe {
        let words = _mm512_packs_epi32(v0, v1);

        const SHIFT: u32 = SIMD_SQR_SHIFT as u32;
        let sqr_round = _mm512_set1_epi16(SIMD_SQR_ROUND);
        let relu_round = _mm512_set1_epi16(HIDDEN_RELU_ROUND);
        let max255 = _mm512_set1_epi16(255);
        let zero = _mm512_setzero_si512();
        // `mulhi_epi16(w, w)` is always in `[0, 16384]`, so `sqr` needs only an upper clamp.
        let sqr_words = _mm512_min_epi16(
            _mm512_srli_epi16::<SHIFT>(_mm512_add_epi16(
                _mm512_mulhi_epi16(words, words),
                sqr_round,
            )),
            max255,
        );
        let relu_words = _mm512_max_epi16(
            _mm512_min_epi16(
                _mm512_srai_epi16::<{ HIDDEN_RELU_SHIFT as u32 }>(_mm512_adds_epi16(
                    words, relu_round,
                )),
                max255,
            ),
            zero,
        );

        (sqr_words, relu_words)
    }
}

/// Computes the paired activation as four `i16` vectors clamped to `0..=255`
/// in [`avx2_paired_u16_store_order`] order so `OutputLayer` can consume them
/// directly without a pack-to-`u8` and widen-to-`i16` round-trip.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    any(test, not(target_feature = "avx512bw"))
))]
#[inline(always)]
pub(super) fn sqr_clipped_and_clipped_relu_32_avx2_u16_regs(
    v0: __m256i,
    v1: __m256i,
    v2: __m256i,
    v3: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    unsafe {
        let w0 = _mm256_packs_epi32(v0, v1);
        let w1 = _mm256_packs_epi32(v2, v3);

        let sqr_round = _mm256_set1_epi16(SIMD_SQR_ROUND);
        let relu_round = _mm256_set1_epi16(HIDDEN_RELU_ROUND);
        let max255 = _mm256_set1_epi16(255);
        let zero = _mm256_setzero_si256();
        // `mulhi_epi16(w, w)` is always in `[0, 16384]`, so `sqr` needs only an upper clamp.
        let sqr0 = _mm256_min_epi16(
            _mm256_srli_epi16(
                _mm256_add_epi16(_mm256_mulhi_epi16(w0, w0), sqr_round),
                SIMD_SQR_SHIFT,
            ),
            max255,
        );
        let sqr1 = _mm256_min_epi16(
            _mm256_srli_epi16(
                _mm256_add_epi16(_mm256_mulhi_epi16(w1, w1), sqr_round),
                SIMD_SQR_SHIFT,
            ),
            max255,
        );
        let relu0 = _mm256_max_epi16(
            _mm256_min_epi16(
                _mm256_srai_epi16(_mm256_adds_epi16(w0, relu_round), HIDDEN_RELU_SHIFT),
                max255,
            ),
            zero,
        );
        let relu1 = _mm256_max_epi16(
            _mm256_min_epi16(
                _mm256_srai_epi16(_mm256_adds_epi16(w1, relu_round), HIDDEN_RELU_SHIFT),
                max255,
            ),
            zero,
        );

        (sqr0, sqr1, relu0, relu1)
    }
}

/// Applies the paired activation to 32 `i32` inputs in NEON registers, returning
/// `[sqr[0..16], sqr[16..32], relu[0..16], relu[16..32]]` in natural order.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(super) fn sqr_clipped_and_clipped_relu_32_neon_regs(v: [int32x4_t; 8]) -> [uint8x16_t; 4] {
    let (sqr0, relu0) = sqr_clipped_and_clipped_relu_16_neon_regs(v[0], v[1], v[2], v[3]);
    let (sqr1, relu1) = sqr_clipped_and_clipped_relu_16_neon_regs(v[4], v[5], v[6], v[7]);
    [sqr0, sqr1, relu0, relu1]
}

/// Applies [`sqr_clipped_relu_scalar`] and [`clipped_relu_scalar`] to the first 32
/// values of `input`, writing `[sqr[0..32], relu[0..32]]` into `output[..64]`.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
#[inline(always)]
pub fn sqr_clipped_and_clipped_relu_32<const IN: usize, const OUT: usize>(
    input: &Align64<[i32; IN]>,
    output: &mut Align64<[u8; OUT]>,
) {
    const { assert!(IN >= 32 && OUT >= 64) };

    let (sqr_out, relu_out) = output[..64].split_at_mut(32);
    sqr_clipped_relu_scalar(&input[..32], sqr_out);
    clipped_relu_scalar(&input[..32], relu_out);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_clipped_relu(value: i32) -> u8 {
        ((i64::from(value) + 32) >> 6).clamp(0, 255) as u8
    }

    fn reference_sqr_clipped_relu(value: i32) -> u8 {
        (((i64::from(value).pow(2) as u64 + (1 << 19)) >> 20).min(255)) as u8
    }

    const PAIRED_INPUT: [i32; 32] = [
        i32::MIN,
        -32_769,
        -32_768,
        -16_336,
        -16_335,
        -1_255,
        -1_254,
        -725,
        -724,
        -33,
        -32,
        -31,
        -1,
        0,
        1,
        31,
        32,
        95,
        96,
        724,
        725,
        1_254,
        1_255,
        4_096,
        16_287,
        16_288,
        16_335,
        16_336,
        32_735,
        32_767,
        32_768,
        i32::MAX,
    ];

    fn expected_paired_output<const N: usize, const OUT: usize>(
        input: &[i32; N],
        order: &[usize; OUT],
    ) -> [u8; OUT] {
        const { assert!(OUT == N * 2) };
        let mut canonical = [0u8; OUT];
        for (out, &value) in canonical[..N].iter_mut().zip(input) {
            *out = reference_sqr_clipped_relu(value);
        }
        for (out, &value) in canonical[N..].iter_mut().zip(input) {
            *out = reference_clipped_relu(value);
        }
        order.map(|src| canonical[src])
    }

    fn assert_is_bijection<const N: usize>(order: [usize; N]) {
        let mut seen = [false; N];
        for idx in order {
            assert!(!seen[idx], "duplicate index {idx} in {order:?}");
            seen[idx] = true;
        }
        assert!(seen.into_iter().all(|hit| hit));
    }

    #[test]
    fn clipped_relu_scalar_matches_hand_computed_values_across_the_i32_range() {
        let cases: [(i32, u8); 13] = [
            (i32::MIN, 0),
            (-100_000, 0),
            (-33, 0),
            (-32, 0),
            (0, 0),
            (31, 0), // (31 + 32) >> 6 = 0
            (32, 1), // (32 + 32) >> 6 = 1
            (95, 1),
            (96, 2),
            (16_287, 254),
            (16_288, 255), // (16_288 + 32) >> 6 first reaches 255 here
            (32_767, 255),
            (i32::MAX, 255),
        ];

        let input: [i32; 13] = cases.map(|(value, _)| value);
        let mut actual = [0u8; 13];
        clipped_relu_scalar(&input, &mut actual);

        for (out, &(value, expected)) in actual.iter().zip(&cases) {
            assert_eq!(*out, expected, "value={value}");
        }
    }

    #[test]
    fn sqr_clipped_relu_scalar_matches_hand_computed_values_across_the_i32_range() {
        let cases: [(i32, u8); 15] = [
            (0, 0),
            (724, 0), // 724^2 = 524_176 < 2^19 -> rounds to 0
            (725, 1), // 725^2 = 525_625 >= 2^19 -> rounds to 1
            (-725, 1),
            (4_096, 16),
            (-4_096, 16),
            (8_192, 64),
            (16_320, 254),
            (16_335, 254),
            (16_336, 255), // (x^2 + 2^19) >> 20 first reaches 255 here
            (32_767, 255),
            (46_341, 255),
            (-100_000, 255),
            (i32::MIN, 255),
            (i32::MAX, 255),
        ];

        let input: [i32; 15] = cases.map(|(value, _)| value);
        let mut actual = [0u8; 15];
        sqr_clipped_relu_scalar(&input, &mut actual);

        for (out, &(value, expected)) in actual.iter().zip(&cases) {
            assert_eq!(*out, expected, "value={value}");
        }
    }

    #[test]
    fn paired_16_store_orders_are_bijections_over_32_outputs() {
        for order in [
            avx512_paired_16_store_order(),
            avx2_paired_16_store_order(),
            identity_store_order::<32>(),
        ] {
            assert_is_bijection(order);
        }
    }

    #[test]
    fn paired_32_u16_store_orders_are_bijections_over_64_outputs() {
        for order in [
            avx512_paired_u16_store_order(),
            avx2_paired_u16_store_order(),
            identity_store_order::<64>(),
        ] {
            assert_is_bijection(order);
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn avx512_paired_16_activation_kernel_matches_reference() {
        let order = avx512_paired_16_store_order();
        let mut output = Align64([0u8; 32]);

        let check = |values: [i32; 16], output: &mut Align64<[u8; 32]>| {
            let input = Align64(values);
            unsafe {
                let packed = sqr_clipped_and_clipped_relu_16_avx512_regs(_mm512_load_si512(
                    input.as_ptr().cast::<__m512i>(),
                ));
                _mm256_store_si256(output.as_mut_ptr().cast::<__m256i>(), packed);
            }
            assert_eq!(output.0, expected_paired_output(&input.0, &order));
        };

        for &chunk in PAIRED_INPUT.as_chunks::<16>().0 {
            check(chunk, &mut output);
        }
        for base in (i16::MIN as i32..=i16::MAX as i32).step_by(16) {
            check(std::array::from_fn(|i| base + i as i32), &mut output);
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_paired_16_activation_kernel_matches_reference() {
        let order = avx2_paired_16_store_order();
        let mut output = Align64([0u8; 32]);

        let check = |values: [i32; 16], output: &mut Align64<[u8; 32]>| {
            let input = Align64(values);
            unsafe {
                let in_ptr = input.as_ptr().cast::<__m256i>();
                let packed = sqr_clipped_and_clipped_relu_16_avx2_regs(
                    _mm256_load_si256(in_ptr),
                    _mm256_load_si256(in_ptr.add(1)),
                );
                _mm256_store_si256(output.as_mut_ptr().cast::<__m256i>(), packed);
            }
            assert_eq!(output.0, expected_paired_output(&input.0, &order));
        };

        for &chunk in PAIRED_INPUT.as_chunks::<16>().0 {
            check(chunk, &mut output);
        }
        for base in (i16::MIN as i32..=i16::MAX as i32).step_by(16) {
            check(std::array::from_fn(|i| base + i as i32), &mut output);
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_paired_16_activation_kernel_matches_reference() {
        let order = identity_store_order::<32>();
        let mut output = Align64([0u8; 32]);

        let check = |values: [i32; 16], output: &mut Align64<[u8; 32]>| {
            let input = Align64(values);
            unsafe {
                let in_ptr = input.as_ptr();
                let (sqr, relu) = sqr_clipped_and_clipped_relu_16_neon_regs(
                    vld1q_s32(in_ptr),
                    vld1q_s32(in_ptr.add(4)),
                    vld1q_s32(in_ptr.add(8)),
                    vld1q_s32(in_ptr.add(12)),
                );
                let out_ptr = output.as_mut_ptr();
                vst1q_u8(out_ptr, sqr);
                vst1q_u8(out_ptr.add(16), relu);
            }
            assert_eq!(output.0, expected_paired_output(&input.0, &order));
        };

        for &chunk in PAIRED_INPUT.as_chunks::<16>().0 {
            check(chunk, &mut output);
        }
        for base in (i16::MIN as i32..=i16::MAX as i32).step_by(16) {
            check(std::array::from_fn(|i| base + i as i32), &mut output);
        }
    }

    #[test]
    fn scalar_paired_16_activation_writes_square_then_clipped_outputs_only() {
        let order = identity_store_order::<32>();
        for &arr in PAIRED_INPUT.as_chunks::<16>().0 {
            let input = Align64(std::array::from_fn::<i32, 20, _>(|i| {
                if i < 16 { arr[i] } else { 12_345 }
            }));
            let mut output = Align64([0xCC; 40]);

            sqr_clipped_and_clipped_relu_16(&input, &mut output);

            assert_eq!(&output[..32], &expected_paired_output(&arr, &order));
            assert_eq!(&output[32..], &[0xCC; 8]);
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn avx512_paired_32_u16_activation_kernel_matches_reference() {
        let order = avx512_paired_u16_store_order();
        let mut output = Align64([0i16; 64]);

        let check = |values: [i32; 32], output: &mut Align64<[i16; 64]>| {
            let input = Align64(values);
            unsafe {
                let in_ptr = input.as_ptr().cast::<__m512i>();
                let (sqr, relu) = sqr_clipped_and_clipped_relu_32_avx512_u16_regs(
                    _mm512_load_si512(in_ptr),
                    _mm512_load_si512(in_ptr.add(1)),
                );
                let out_ptr = output.as_mut_ptr().cast::<__m512i>();
                _mm512_store_si512(out_ptr, sqr);
                _mm512_store_si512(out_ptr.add(1), relu);
            }
            let expected = expected_paired_output(&input.0, &order).map(i16::from);
            assert_eq!(output.0, expected);
        };

        check(PAIRED_INPUT, &mut output);
        for base in (i16::MIN as i32..=i16::MAX as i32).step_by(32) {
            check(std::array::from_fn(|i| base + i as i32), &mut output);
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_paired_32_u16_activation_kernel_matches_reference() {
        let order = avx2_paired_u16_store_order();
        let mut output = Align64([0i16; 64]);

        let check = |values: [i32; 32], output: &mut Align64<[i16; 64]>| {
            let input = Align64(values);
            unsafe {
                let in_ptr = input.as_ptr().cast::<__m256i>();
                let (s0, s1, r0, r1) = sqr_clipped_and_clipped_relu_32_avx2_u16_regs(
                    _mm256_load_si256(in_ptr),
                    _mm256_load_si256(in_ptr.add(1)),
                    _mm256_load_si256(in_ptr.add(2)),
                    _mm256_load_si256(in_ptr.add(3)),
                );
                let out_ptr = output.as_mut_ptr().cast::<__m256i>();
                _mm256_store_si256(out_ptr, s0);
                _mm256_store_si256(out_ptr.add(1), s1);
                _mm256_store_si256(out_ptr.add(2), r0);
                _mm256_store_si256(out_ptr.add(3), r1);
            }
            let expected = expected_paired_output(&input.0, &order).map(i16::from);
            assert_eq!(output.0, expected);
        };

        check(PAIRED_INPUT, &mut output);
        for base in (i16::MIN as i32..=i16::MAX as i32).step_by(32) {
            check(std::array::from_fn(|i| base + i as i32), &mut output);
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_paired_32_activation_kernel_matches_reference() {
        let order = identity_store_order::<64>();
        let mut output = Align64([0u8; 64]);

        let check = |values: [i32; 32], output: &mut Align64<[u8; 64]>| {
            let input = Align64(values);
            unsafe {
                let in_ptr = input.as_ptr();
                let regs = sqr_clipped_and_clipped_relu_32_neon_regs(std::array::from_fn(|i| {
                    vld1q_s32(in_ptr.add(i * 4))
                }));
                let out_ptr = output.as_mut_ptr();
                for (i, reg) in regs.into_iter().enumerate() {
                    vst1q_u8(out_ptr.add(i * 16), reg);
                }
            }
            assert_eq!(output.0, expected_paired_output(&input.0, &order));
        };

        check(PAIRED_INPUT, &mut output);
        for base in (i16::MIN as i32..=i16::MAX as i32).step_by(32) {
            check(std::array::from_fn(|i| base + i as i32), &mut output);
        }
    }

    #[test]
    fn scalar_paired_32_activation_writes_square_then_clipped_outputs_only() {
        let input = Align64(PAIRED_INPUT);
        let mut output = Align64([0xCC; 72]);

        sqr_clipped_and_clipped_relu_32(&input, &mut output);

        let expected = expected_paired_output(&PAIRED_INPUT, &identity_store_order::<64>());
        assert_eq!(&output[..64], &expected);
        assert_eq!(&output[64..], &[0xCC; 8]);
    }
}
