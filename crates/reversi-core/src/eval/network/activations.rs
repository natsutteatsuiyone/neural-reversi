//! Activation functions for neural network evaluation.
//!
//! Reference:
//! - [Clipped ReLU](https://github.com/official-stockfish/Stockfish/blob/f3bfce353168b03e4fedce515de1898c691f81ec/src/nnue/layers/clipped_relu.h)
//! - [Squared Clipped ReLU](https://github.com/official-stockfish/Stockfish/blob/f3bfce353168b03e4fedce515de1898c691f81ec/src/nnue/layers/sqr_clipped_relu.h)

use crate::util::align::Align64;

cfg_select! {
    all(target_arch = "x86_64", target_feature = "avx2") => {
        use std::arch::x86_64::*;
        const AVX2_SIMD_WIDTH: usize = std::mem::size_of::<__m256i>() / std::mem::size_of::<u8>();
        const SSE2_SIMD_WIDTH: usize = std::mem::size_of::<__m128i>() / std::mem::size_of::<u8>();
    }
    all(target_arch = "aarch64", target_feature = "neon") => {
        const NEON_SIMD_WIDTH: usize = 16;
        // `vqdmulhq_s16` removes 15 scale bits; narrow away the remaining bits.
        const NEON_SQR_SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 15;
    }
    _ => {}
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
const AVX512_SIMD_WIDTH: usize = std::mem::size_of::<__m512i>() / std::mem::size_of::<u8>();

const HIDDEN_WEIGHT_SCALE_BITS: i32 = 6;

/// Applies a clipped ReLU activation function to `input`.
///
/// Values are right-shifted by `HIDDEN_WEIGHT_SCALE_BITS` (6) and clamped to `[0, 255]`.
#[inline(always)]
#[allow(dead_code)]
fn clipped_relu_scalar(input: &[i32], output: &mut [u8]) {
    for (out, &value) in output.iter_mut().zip(input) {
        *out = (value >> HIDDEN_WEIGHT_SCALE_BITS).clamp(0, 255) as u8;
    }
}

/// Applies the squared clipped ReLU activation to `input`.
///
/// Negative inputs are squared just like positive ones (no rectification) before scaling and clipping.
/// Output = min((input² >> (2 * HIDDEN_WEIGHT_SCALE_BITS + 8)), 255).
#[inline(always)]
#[allow(dead_code)]
fn sqr_clipped_relu_scalar(input: &[i32], output: &mut [u8]) {
    for (out, &value) in output.iter_mut().zip(input) {
        let saturated = i64::from(value.clamp(i16::MIN as i32, i16::MAX as i32));
        let val = ((saturated * saturated) as u64 >> (2 * HIDDEN_WEIGHT_SCALE_BITS + 8)).min(255);
        *out = val as u8;
    }
}

/// Applies [`sqr_clipped_relu_scalar`] and [`clipped_relu_scalar`] to the first 16
/// values of `input`, writing both into a single 32-byte output buffer.
///
/// The first 16 bytes receive the square-clipped output, and the next 16 bytes
/// receive the clipped-ReLU output.
#[inline(always)]
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
pub fn sqr_clipped_and_clipped_relu_16<const IN: usize, const OUT: usize>(
    input: &Align64<[i32; IN]>,
    output: &mut Align64<[u8; OUT]>,
) {
    const { assert!(IN >= 16 && OUT >= 32) };

    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx512bw",
            target_feature = "avx512vl"
        ) => {
            unsafe { sqr_clipped_and_clipped_relu_16_avx512(input, output) };
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            unsafe { sqr_clipped_and_clipped_relu_16_avx2(input, output) };
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            unsafe { sqr_clipped_and_clipped_relu_16_neon(input, output) };
        }
        _ => {
            let (sqr_out, relu_out) = output[..32].split_at_mut(16);
            sqr_clipped_relu_scalar(&input[..16], sqr_out);
            clipped_relu_scalar(&input[..16], relu_out);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(dead_code)]
fn sqr_clipped_and_clipped_relu_16_avx2<const IN: usize, const OUT: usize>(
    input: &Align64<[i32; IN]>,
    output: &mut Align64<[u8; OUT]>,
) {
    const { assert!(IN >= 16 && OUT >= 32) };
    unsafe {
        let input_ptr = input.as_ptr() as *const __m256i;

        // Both halves share the i16-saturated words: saturating before the shift cannot
        // move a value across [0, 255], and `packus_epi16` re-clamps into that range.
        let words = _mm256_packs_epi32(
            _mm256_load_si256(input_ptr),
            _mm256_load_si256(input_ptr.add(1)),
        );

        const SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16;
        let sqr_words = _mm256_srli_epi16(_mm256_mulhi_epi16(words, words), SHIFT);
        let relu_words = _mm256_srai_epi16(words, HIDDEN_WEIGHT_SCALE_BITS);

        let shuffle: __m256i = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
        _mm256_store_si256(
            output.as_mut_ptr() as *mut __m256i,
            _mm256_permutevar8x32_epi32(_mm256_packus_epi16(sqr_words, relu_words), shuffle),
        );
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[target_feature(enable = "avx512bw,avx512vl")]
#[inline]
fn sqr_clipped_and_clipped_relu_16_avx512<const IN: usize, const OUT: usize>(
    input: &Align64<[i32; IN]>,
    output: &mut Align64<[u8; OUT]>,
) {
    const { assert!(IN >= 16 && OUT >= 32) };
    unsafe {
        // Both halves share the i16-saturated words, as in the AVX2 kernel. `vpmovuswb`
        // reads its source as unsigned, so the shifted words need an explicit 0 floor.
        let words = _mm512_cvtsepi32_epi16(_mm512_load_si512(input.as_ptr() as *const __m512i));

        const SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16;
        let sqr_words = _mm256_srli_epi16(_mm256_mulhi_epi16(words, words), SHIFT);
        let relu_words = _mm256_max_epi16(
            _mm256_srai_epi16(words, HIDDEN_WEIGHT_SCALE_BITS),
            _mm256_setzero_si256(),
        );

        let output_ptr = output.as_mut_ptr() as *mut __m128i;
        _mm_store_si128(output_ptr, _mm256_cvtusepi16_epi8(sqr_words));
        _mm_store_si128(output_ptr.add(1), _mm256_cvtusepi16_epi8(relu_words));
    }
}

/// Computes the fused L1 activation for 16 `i32` lanes in registers on AVX-512.
///
/// Leaves the 32 packed `u8` outputs in the 8 four-byte chunk order produced by
/// `VPACKUSWB` (`[0, 1, 4, 5, 2, 3, 6, 7]`) so the fused L2 kernel can consume
/// them without a cross-lane permute or memory round-trip.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
pub(super) fn sqr_clipped_and_clipped_relu_16_avx512_regs(l1: __m512i) -> __m256i {
    unsafe {
        let words = _mm512_cvtsepi32_epi16(l1);
        const SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16;
        let sqr_words = _mm256_srli_epi16(_mm256_mulhi_epi16(words, words), SHIFT);
        let relu_words = _mm256_srai_epi16(words, HIDDEN_WEIGHT_SCALE_BITS);
        _mm256_packus_epi16(sqr_words, relu_words)
    }
}

/// Computes the fused L1 activation for 16 `i32` lanes in registers on AVX2.
///
/// Leaves the 32 packed `u8` outputs in the 8 four-byte chunk order produced by
/// `VPACKSSDW` followed by `VPACKUSWB` (`[0, 2, 4, 6, 1, 3, 5, 7]`) so the
/// fused L2 kernel can consume them without `VPERMD` or a memory round-trip.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
#[allow(dead_code)]
pub(super) fn sqr_clipped_and_clipped_relu_16_avx2_regs(l1: [__m256i; 2]) -> __m256i {
    unsafe {
        let words = _mm256_packs_epi32(l1[0], l1[1]);
        const SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16;
        let sqr_words = _mm256_srli_epi16(_mm256_mulhi_epi16(words, words), SHIFT);
        let relu_words = _mm256_srai_epi16(words, HIDDEN_WEIGHT_SCALE_BITS);
        _mm256_packus_epi16(sqr_words, relu_words)
    }
}

/// Applies the fused L1 activation using ARM NEON.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
#[inline]
fn sqr_clipped_and_clipped_relu_16_neon<const IN: usize, const OUT: usize>(
    input: &Align64<[i32; IN]>,
    output: &mut Align64<[u8; OUT]>,
) {
    use std::arch::aarch64::*;

    const { assert!(IN >= 16 && OUT >= 32) };

    unsafe {
        let input_ptr = input.as_ptr();
        let output_ptr = output.0.as_mut_ptr();

        let v0 = vld1q_s32(input_ptr);
        let v1 = vld1q_s32(input_ptr.add(4));
        let v2 = vld1q_s32(input_ptr.add(8));
        let v3 = vld1q_s32(input_ptr.add(12));

        // Saturating to i16 is shared by both outputs. Values outside the i16
        // range already saturate either activation's final u8 result.
        let s0 = vqmovn_high_s32(vqmovn_s32(v0), v1);
        let s1 = vqmovn_high_s32(vqmovn_s32(v2), v3);

        let relu = vqshrun_high_n_s16::<HIDDEN_WEIGHT_SCALE_BITS>(
            vqshrun_n_s16::<HIDDEN_WEIGHT_SCALE_BITS>(s0),
            s1,
        );
        vst1q_u8(output_ptr.add(16), relu);

        let sqr0 = vqdmulhq_s16(s0, s0);
        let sqr1 = vqdmulhq_s16(s1, s1);
        let sqr = vqshrun_high_n_s16::<NEON_SQR_SHIFT>(vqshrun_n_s16::<NEON_SQR_SHIFT>(sqr0), sqr1);
        vst1q_u8(output_ptr, sqr);
    }
}

/// Applies the Squared Clipped ReLU (SCReLU) activation function to `input`.
///
/// Clamps input to `[0, 255 << HIDDEN_WEIGHT_SCALE_BITS]`, squares, then scales down.
/// Output = (clamp(input, 0, max)² >> (2 * HIDDEN_WEIGHT_SCALE_BITS + 8)).
///
/// The output is **not** in input order: `output[i]` holds the activation of
/// `input[screlu_store_order::<SIZE>()[i]]`, because the vector kernels keep the
/// lane interleaving their `packus` chain produces. Consumers must reorder their
/// own per-element data by [`screlu_store_order`].
#[inline(always)]
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
pub fn screlu<const SIZE: usize>(input: &Align64<[i32; SIZE]>, output: &mut Align64<[u8; SIZE]>) {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => {
            unsafe { screlu_avx512(input, output) };
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            unsafe { screlu_avx2(input, output) };
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            unsafe { screlu_neon(input, output) };
        }
        _ => {
            screlu_scalar(&input[..], &mut output[..], 0);
        }
    }
}

/// Returns the input element index [`screlu`] writes at each output position.
///
/// The order is the identity for the kernels that emit input order (scalar,
/// 128-bit x86-64, and NEON).
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
pub fn screlu_store_order<const SIZE: usize>() -> [usize; SIZE] {
    let lanes = screlu_store_lanes::<SIZE>();
    std::array::from_fn(|pos| {
        if lanes == 0 {
            pos
        } else {
            // Each `packus` pair keeps its 4-element groups in lane order: group
            // `q` of a `lanes * 4`-element block comes from element `4 * (q / 4)`
            // of the `q % 4`-th source vector.
            let block = lanes * 4;
            let p = pos % block;
            let q = p / 4;
            pos - p + 4 * (q / 4) + lanes * (q % 4) + p % 4
        }
    })
}

/// Returns the input element index at each `u16` lane of the fused x86-64
/// SCReLU output (`VPACKUSDW` only, skipping `VPACKUSWB`).
///
/// Consumers that multiply those `u16` lanes directly (such as the fused
/// output layer) reorder their weights by this permutation at load time.
#[allow(dead_code)]
pub fn screlu_u16_store_order<const SIZE: usize>() -> [usize; SIZE] {
    let lanes = screlu_u16_store_lanes::<SIZE>();
    std::array::from_fn(|pos| {
        if lanes == 0 {
            pos
        } else {
            // `packus_epi32(a, b)` packs 4 elements of `a` then 4 elements of
            // `b` inside each 128-bit lane, interleaving 4-element groups in a
            // `2 * lanes` block.
            let block = lanes * 2;
            let p = pos % block;
            pos - p + 4 * (p / 8) + ((p % 8) / 4) * lanes + p % 4
        }
    })
}

/// Returns the number of `i32` lanes in the vectors the fused `u16` SCReLU
/// packs from, or `0` when the active target does not use that path.
#[allow(dead_code)]
const fn screlu_u16_store_lanes<const SIZE: usize>() -> usize {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => {
            if SIZE.is_multiple_of(AVX512_SIMD_WIDTH / 2) {
                AVX512_SIMD_WIDTH / size_of::<i32>()
            } else {
                0
            }
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            if SIZE.is_multiple_of(AVX2_SIMD_WIDTH / 2) {
                AVX2_SIMD_WIDTH / size_of::<i32>()
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// Computes Squared Clipped ReLU for 64 `i32` lanes into two `u16` AVX-512
/// registers (`0..=254` per lane) in [`screlu_u16_store_order`] order.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
pub(super) fn screlu_u16_avx512_regs(l2: [__m512i; 4]) -> [__m512i; 2] {
    unsafe {
        let max_val = _mm512_set1_epi32(255 << HIDDEN_WEIGHT_SCALE_BITS);
        let words0 = _mm512_packus_epi32(
            _mm512_min_epi32(l2[0], max_val),
            _mm512_min_epi32(l2[1], max_val),
        );
        let words1 = _mm512_packus_epi32(
            _mm512_min_epi32(l2[2], max_val),
            _mm512_min_epi32(l2[3], max_val),
        );
        const SHIFT: u32 = (HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16) as u32;
        [
            _mm512_srli_epi16::<SHIFT>(_mm512_mulhi_epu16(words0, words0)),
            _mm512_srli_epi16::<SHIFT>(_mm512_mulhi_epu16(words1, words1)),
        ]
    }
}

/// Computes Squared Clipped ReLU for 64 `i32` lanes into four `u16` AVX2
/// registers (`0..=254` per lane) in [`screlu_u16_store_order`] order.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
#[allow(dead_code)]
pub(super) fn screlu_u16_avx2_regs(l2: [__m256i; 8]) -> [__m256i; 4] {
    unsafe {
        let max_val = _mm256_set1_epi32(255 << HIDDEN_WEIGHT_SCALE_BITS);
        const SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16;
        macro_rules! pair {
            ($a:expr, $b:expr) => {{
                let w = _mm256_packus_epi32(
                    _mm256_min_epi32($a, max_val),
                    _mm256_min_epi32($b, max_val),
                );
                _mm256_srli_epi16(_mm256_mulhi_epu16(w, w), SHIFT)
            }};
        }
        [
            pair!(l2[0], l2[1]),
            pair!(l2[2], l2[3]),
            pair!(l2[4], l2[5]),
            pair!(l2[6], l2[7]),
        ]
    }
}

/// Returns the number of `i32` lanes in the vectors [`screlu`] packs from, or `0`
/// when the selected kernel emits input order.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
const fn screlu_store_lanes<const SIZE: usize>() -> usize {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => {
            if SIZE.is_multiple_of(AVX512_SIMD_WIDTH) {
                AVX512_SIMD_WIDTH / size_of::<i32>()
            } else if SIZE.is_multiple_of(AVX2_SIMD_WIDTH) {
                AVX2_SIMD_WIDTH / size_of::<i32>()
            } else {
                0
            }
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            if SIZE.is_multiple_of(AVX2_SIMD_WIDTH) {
                AVX2_SIMD_WIDTH / size_of::<i32>()
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// Computes Squared Clipped ReLU using the scalar fallback.
#[inline(always)]
fn screlu_scalar(input: &[i32], output: &mut [u8], start_idx: usize) {
    for i in start_idx..input.len() {
        let clamped = input[i].clamp(0, 255 << HIDDEN_WEIGHT_SCALE_BITS) as u64;
        const SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8;
        let val = (clamped * clamped) >> SHIFT;
        output[i] = val as u8;
    }
}

/// Computes Squared Clipped ReLU using AVX2 SIMD.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
fn screlu_avx2<const SIZE: usize>(input: &Align64<[i32; SIZE]>, output: &mut Align64<[u8; SIZE]>) {
    unsafe {
        if SIZE.is_multiple_of(AVX2_SIMD_WIDTH) {
            let num_chunks = SIZE / AVX2_SIMD_WIDTH;
            let input_ptr = input.as_ptr() as *const __m256i;
            let output_ptr = output.as_mut_ptr() as *mut __m256i;
            let max_val = _mm256_set1_epi32(255 << HIDDEN_WEIGHT_SCALE_BITS);

            for i in 0..num_chunks {
                // `packus_epi32` saturates negatives to 0, so only the ceiling is clamped.
                let mut words0 = _mm256_packus_epi32(
                    _mm256_min_epi32(_mm256_load_si256(input_ptr.add(i * 4)), max_val),
                    _mm256_min_epi32(_mm256_load_si256(input_ptr.add(i * 4 + 1)), max_val),
                );
                let mut words1 = _mm256_packus_epi32(
                    _mm256_min_epi32(_mm256_load_si256(input_ptr.add(i * 4 + 2)), max_val),
                    _mm256_min_epi32(_mm256_load_si256(input_ptr.add(i * 4 + 3)), max_val),
                );

                const SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16;
                words0 = _mm256_srli_epi16(_mm256_mulhi_epu16(words0, words0), SHIFT);
                words1 = _mm256_srli_epi16(_mm256_mulhi_epu16(words1, words1), SHIFT);

                _mm256_store_si256(output_ptr.add(i), _mm256_packus_epi16(words0, words1));
            }
            return;
        }

        let num_chunks = SIZE / SSE2_SIMD_WIDTH;
        let input_ptr = input.as_ptr() as *const __m128i;
        let output_ptr = output.as_mut_ptr() as *mut __m128i;
        let max_val = _mm_set1_epi16(255 << HIDDEN_WEIGHT_SCALE_BITS);

        for i in 0..num_chunks {
            let mut words0 = _mm_packus_epi32(
                _mm_load_si128(input_ptr.add(i * 4)),
                _mm_load_si128(input_ptr.add(i * 4 + 1)),
            );
            let mut words1 = _mm_packus_epi32(
                _mm_load_si128(input_ptr.add(i * 4 + 2)),
                _mm_load_si128(input_ptr.add(i * 4 + 3)),
            );

            words0 = _mm_min_epu16(words0, max_val);
            words1 = _mm_min_epu16(words1, max_val);

            const SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16;
            words0 = _mm_srli_epi16(_mm_mulhi_epu16(words0, words0), SHIFT);
            words1 = _mm_srli_epi16(_mm_mulhi_epu16(words1, words1), SHIFT);

            _mm_store_si128(output_ptr.add(i), _mm_packus_epi16(words0, words1));
        }
    }

    let start_idx = SIZE / SSE2_SIMD_WIDTH * SSE2_SIMD_WIDTH;
    screlu_scalar(&input[..], &mut output[..], start_idx);
}

/// Computes Squared Clipped ReLU using AVX-512 SIMD.
///
/// Processes 64 `i32` elements per iteration when `SIZE` is a multiple of 64;
/// other sizes are delegated to [`screlu_avx2`].
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[target_feature(enable = "avx512bw")]
#[inline]
fn screlu_avx512<const SIZE: usize>(
    input: &Align64<[i32; SIZE]>,
    output: &mut Align64<[u8; SIZE]>,
) {
    if !SIZE.is_multiple_of(AVX512_SIMD_WIDTH) {
        screlu_avx2(input, output);
        return;
    }

    unsafe {
        let num_chunks = SIZE / AVX512_SIMD_WIDTH;
        let input_ptr = input.as_ptr() as *const __m512i;
        let output_ptr = output.as_mut_ptr() as *mut __m512i;
        let max_val = _mm512_set1_epi32(255 << HIDDEN_WEIGHT_SCALE_BITS);

        for i in 0..num_chunks {
            // `packus_epi32` saturates negatives to 0, so only the ceiling is clamped.
            let mut words0 = _mm512_packus_epi32(
                _mm512_min_epi32(_mm512_load_si512(input_ptr.add(i * 4)), max_val),
                _mm512_min_epi32(_mm512_load_si512(input_ptr.add(i * 4 + 1)), max_val),
            );
            let mut words1 = _mm512_packus_epi32(
                _mm512_min_epi32(_mm512_load_si512(input_ptr.add(i * 4 + 2)), max_val),
                _mm512_min_epi32(_mm512_load_si512(input_ptr.add(i * 4 + 3)), max_val),
            );

            const SHIFT: u32 = (HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 16) as u32;
            words0 = _mm512_srli_epi16::<SHIFT>(_mm512_mulhi_epu16(words0, words0));
            words1 = _mm512_srli_epi16::<SHIFT>(_mm512_mulhi_epu16(words1, words1));

            _mm512_store_si512(output_ptr.add(i), _mm512_packus_epi16(words0, words1));
        }
    }
}

/// Computes Squared Clipped ReLU using ARM NEON SIMD.
///
/// Processes 16 `i32` elements per iteration. Unsigned-saturating pack to u16,
/// clamp to `[0, 255 << HIDDEN_WEIGHT_SCALE_BITS]`, reinterpret as signed i16,
/// doubling-high square, then saturating right-shift narrow by the remaining
/// scale bits directly to u8.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
#[inline]
fn screlu_neon<const SIZE: usize>(input: &Align64<[i32; SIZE]>, output: &mut Align64<[u8; SIZE]>) {
    use std::arch::aarch64::*;
    let num_chunks = SIZE / NEON_SIMD_WIDTH;
    unsafe {
        let input_ptr = input.as_ptr();
        let output_ptr = output.0.as_mut_ptr();
        let max_val = vdupq_n_u16((255 << HIDDEN_WEIGHT_SCALE_BITS) as u16);
        for i in 0..num_chunks {
            let base = i * NEON_SIMD_WIDTH;
            let v0 = vld1q_s32(input_ptr.add(base));
            let v1 = vld1q_s32(input_ptr.add(base + 4));
            let v2 = vld1q_s32(input_ptr.add(base + 8));
            let v3 = vld1q_s32(input_ptr.add(base + 12));

            // The clamp keeps every lane below i16::MAX, so signed SQDMULH is exact.
            let s0 =
                vreinterpretq_s16_u16(vminq_u16(vqmovun_high_s32(vqmovun_s32(v0), v1), max_val));
            let s1 =
                vreinterpretq_s16_u16(vminq_u16(vqmovun_high_s32(vqmovun_s32(v2), v3), max_val));

            let sqr0 = vqdmulhq_s16(s0, s0);
            let sqr1 = vqdmulhq_s16(s1, s1);
            let bytes =
                vqshrun_high_n_s16::<NEON_SQR_SHIFT>(vqshrun_n_s16::<NEON_SQR_SHIFT>(sqr0), sqr1);
            vst1q_u8(output_ptr.add(base), bytes);
        }
    }
    let start_idx = num_chunks * NEON_SIMD_WIDTH;
    screlu_scalar(&input[..], &mut output[..], start_idx);
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACTIVATION_CEILING: i32 = 255 << HIDDEN_WEIGHT_SCALE_BITS;
    const SQR_SHIFT: u32 = (HIDDEN_WEIGHT_SCALE_BITS * 2 + 8) as u32;

    fn reference_clipped_relu(value: i32) -> u8 {
        (value >> HIDDEN_WEIGHT_SCALE_BITS).clamp(0, 255) as u8
    }

    fn reference_sqr_clipped_relu(value: i32) -> u8 {
        let squared = i64::from(value) * i64::from(value);
        ((squared as u64 >> SQR_SHIFT).min(255)) as u8
    }

    fn reference_screlu(value: i32) -> u8 {
        let clamped = value.clamp(0, ACTIVATION_CEILING) as u64;
        ((clamped * clamped) >> SQR_SHIFT) as u8
    }

    fn patterned_input<const SIZE: usize>(seed: i32, step: i32, bias: i32) -> [i32; SIZE] {
        let mut input = [0; SIZE];
        for (idx, value) in input.iter_mut().enumerate() {
            *value = ((idx as i32 * step + seed).rem_euclid(50_000)) - bias;
        }
        input
    }

    fn assert_screlu_matches_reference<const SIZE: usize>(input: [i32; SIZE]) {
        let input = Align64(input);
        let mut actual = Align64([0xA5; SIZE]);
        let mut expected = [0; SIZE];

        screlu(&input, &mut actual);
        for (out, &src) in expected.iter_mut().zip(screlu_store_order::<SIZE>().iter()) {
            *out = reference_screlu(input[src]);
        }

        assert_eq!(actual.as_ref(), &expected);
    }

    #[test]
    fn screlu_rectifies_before_squaring_and_saturates_at_255() {
        assert_screlu_matches_reference([
            i32::MIN,
            -1,
            0,
            1,
            (1 << HIDDEN_WEIGHT_SCALE_BITS) - 1,
            1 << HIDDEN_WEIGHT_SCALE_BITS,
            4096,
            8192,
            ACTIVATION_CEILING - 1,
            ACTIVATION_CEILING,
            ACTIVATION_CEILING + 1,
            i32::MAX,
            17_000,
            31,
            63,
            64,
            patterned_input::<1>(123, 1, 0)[0],
        ]);
        assert_screlu_matches_reference(patterned_input::<32>(7680, 68, 0)); // Distinct outputs.
        assert_screlu_matches_reference(patterned_input::<37>(23, 4099, 20_000));
    }

    #[test]
    fn screlu_matches_reference_for_64_element_chunks() {
        let mut input = patterned_input::<64>(29, 5347, 20_000);
        input[..8].copy_from_slice(&[
            i32::MIN,
            -1,
            0,
            ACTIVATION_CEILING - 1,
            ACTIVATION_CEILING,
            ACTIVATION_CEILING + 1,
            i32::MAX,
            63,
        ]);
        assert_screlu_matches_reference(input);
        assert_screlu_matches_reference(patterned_input::<128>(7680, 68, 0)); // Distinct outputs.
    }

    const FUSED_L1_INPUT: [i32; 16] = [
        -16_321,
        -16_320,
        -4096,
        -1024,
        -1,
        0,
        1,
        1024,
        4096,
        8192,
        16_319,
        16_320,
        16_321,
        i32::MAX,
        i32::MIN,
        9999,
    ];

    fn expected_fused_l1_output(input: &[i32; 16]) -> [u8; 32] {
        let mut expected = [0; 32];
        for (out, &value) in expected[..16].iter_mut().zip(input.iter()) {
            *out = reference_sqr_clipped_relu(value);
        }
        for (out, &value) in expected[16..].iter_mut().zip(input.iter()) {
            *out = reference_clipped_relu(value);
        }
        expected
    }

    #[test]
    fn fused_l1_activation_writes_square_then_clipped_outputs_only() {
        let input = Align64(FUSED_L1_INPUT);
        let mut output = Align64([0xCC; 40]);

        sqr_clipped_and_clipped_relu_16(&input, &mut output);

        assert_eq!(
            &output.as_ref()[..32],
            &expected_fused_l1_output(&FUSED_L1_INPUT)
        );
        assert_eq!(&output.as_ref()[32..], &[0xCC; 8]);
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_fused_l1_activation_kernel_matches_reference() {
        let input = Align64(FUSED_L1_INPUT);
        let mut output = Align64([0; 32]);

        unsafe { sqr_clipped_and_clipped_relu_16_avx2(&input, &mut output) };

        assert_eq!(output.as_ref(), &expected_fused_l1_output(&FUSED_L1_INPUT));
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn avx512_fused_l1_regs_matches_reference_in_chunk_order() {
        let input = Align64(FUSED_L1_INPUT);
        let expected = expected_fused_l1_output(&FUSED_L1_INPUT);
        let mut actual = Align64([0u8; 32]);
        unsafe {
            let v = _mm512_load_si512(input.as_ptr() as *const __m512i);
            let packed = sqr_clipped_and_clipped_relu_16_avx512_regs(v);
            _mm256_store_si256(actual.as_mut_ptr() as *mut __m256i, packed);
        }
        const CHUNK_ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
        for (slot, &chunk) in CHUNK_ORDER.iter().enumerate() {
            assert_eq!(
                &actual[slot * 4..slot * 4 + 4],
                &expected[chunk * 4..chunk * 4 + 4],
                "slot {slot} -> chunk {chunk}"
            );
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_fused_l1_regs_matches_reference_in_chunk_order() {
        let input = Align64(FUSED_L1_INPUT);
        let expected = expected_fused_l1_output(&FUSED_L1_INPUT);
        let mut actual = Align64([0u8; 32]);
        unsafe {
            let ptr = input.as_ptr() as *const __m256i;
            let packed = sqr_clipped_and_clipped_relu_16_avx2_regs([
                _mm256_load_si256(ptr),
                _mm256_load_si256(ptr.add(1)),
            ]);
            _mm256_store_si256(actual.as_mut_ptr() as *mut __m256i, packed);
        }
        const CHUNK_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        for (slot, &chunk) in CHUNK_ORDER.iter().enumerate() {
            assert_eq!(
                &actual[slot * 4..slot * 4 + 4],
                &expected[chunk * 4..chunk * 4 + 4],
                "slot {slot} -> chunk {chunk}"
            );
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn screlu_u16_avx512_regs_matches_reference_and_store_order() {
        let mut input = patterned_input::<64>(29, 5347, 20_000);
        input[..8].copy_from_slice(&[
            i32::MIN,
            -1,
            0,
            ACTIVATION_CEILING - 1,
            ACTIVATION_CEILING,
            ACTIVATION_CEILING + 1,
            i32::MAX,
            63,
        ]);
        let input = Align64(input);
        let mut actual = Align64([0u16; 64]);
        unsafe {
            let ptr = input.as_ptr() as *const __m512i;
            let [w0, w1] = screlu_u16_avx512_regs([
                _mm512_load_si512(ptr),
                _mm512_load_si512(ptr.add(1)),
                _mm512_load_si512(ptr.add(2)),
                _mm512_load_si512(ptr.add(3)),
            ]);
            let out_ptr = actual.as_mut_ptr() as *mut __m512i;
            _mm512_store_si512(out_ptr, w0);
            _mm512_store_si512(out_ptr.add(1), w1);
        }
        let order = screlu_u16_store_order::<64>();
        for (pos, &src) in order.iter().enumerate() {
            assert_eq!(
                actual[pos],
                u16::from(reference_screlu(input[src])),
                "pos {pos}, src {src}"
            );
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn screlu_u16_avx2_regs_matches_reference_and_store_order() {
        let mut input = patterned_input::<64>(29, 5347, 20_000);
        input[..8].copy_from_slice(&[
            i32::MIN,
            -1,
            0,
            ACTIVATION_CEILING - 1,
            ACTIVATION_CEILING,
            ACTIVATION_CEILING + 1,
            i32::MAX,
            63,
        ]);
        let input = Align64(input);
        let mut actual = Align64([0u16; 64]);
        unsafe {
            let ptr = input.as_ptr() as *const __m256i;
            let ws = screlu_u16_avx2_regs(std::array::from_fn(|i| _mm256_load_si256(ptr.add(i))));
            let out_ptr = actual.as_mut_ptr() as *mut __m256i;
            for (i, w) in ws.into_iter().enumerate() {
                _mm256_store_si256(out_ptr.add(i), w);
            }
        }
        for pos in 0..64 {
            let b = pos / 16;
            let p = pos % 16;
            let src = b * 16 + 4 * (p / 8) + ((p % 8) / 4) * 8 + p % 4;
            assert_eq!(
                actual[pos],
                u16::from(reference_screlu(input[src])),
                "pos {pos}, src {src}"
            );
        }
        #[cfg(not(target_feature = "avx512bw"))]
        {
            let order = screlu_u16_store_order::<64>();
            for (pos, &src) in order.iter().enumerate() {
                assert_eq!(
                    actual[pos],
                    u16::from(reference_screlu(input[src])),
                    "store_order pos {pos}, src {src}"
                );
            }
        }
    }

    #[test]
    fn sqr_clipped_relu_scalar_matches_hand_computed_values_across_the_i32_range() {
        // The scalar fallback computes `(clamp_i16(x))^2 >> SQR_SHIFT`, capped at
        // 255, widening to i64 so the square cannot overflow. The i16 clamp mirrors
        // the SIMD backends' signed-saturating pack (e.g. AVX2 `_mm256_packs_epi32`).
        // Any |x| at or above 16_352 already pins the u8 output to 255, so the
        // clamp never changes the result for out-of-i16 inputs; its job is to keep
        // the square from overflowing the way the previous `x * x` (i32) did for
        // |x| > 46_340. Expected values are computed by hand (SQR_SHIFT = 20, i.e.
        // `(x^2 >> 20).min(255)`) so the test pins the arithmetic instead of just
        // restating the implementation against a same-formula reference.
        let cases: [(i32, u8); 11] = [
            (0, 0),
            (4_096, 16),
            (-4_096, 16),
            (8_192, 64),
            (16_000, 244),
            (16_352, 255), // x^2 >> 20 first reaches the 255 ceiling here
            (32_767, 255), // i16::MAX, still within range
            (46_341, 255), // beyond i16: the old `x * x` overflowed i32 here
            (-100_000, 255),
            (i32::MAX, 255),
            (i32::MIN, 255),
        ];

        let input: [i32; 11] = cases.map(|(value, _)| value);
        let mut actual = [0u8; 11];

        sqr_clipped_relu_scalar(&input, &mut actual);

        for (out, &(value, expected)) in actual.iter().zip(cases.iter()) {
            assert_eq!(*out, expected, "value={value}");
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_square_paths_match_references_for_every_i16_value() {
        const CHUNK_SIZE: usize = 16;
        let mut input = Align64([0; CHUNK_SIZE]);
        let mut screlu_out = Align64([0; CHUNK_SIZE]);
        let mut fused = Align64([0; CHUNK_SIZE * 2]);

        for base in (i16::MIN as i32..=i16::MAX as i32).step_by(CHUNK_SIZE) {
            for (offset, value) in input.iter_mut().enumerate() {
                *value = base + offset as i32;
            }

            unsafe {
                screlu_neon(&input, &mut screlu_out);
                sqr_clipped_and_clipped_relu_16_neon(&input, &mut fused);
            }

            for (idx, &value) in input.iter().enumerate() {
                assert_eq!(screlu_out[idx], reference_screlu(value), "screlu {value}");
            }
            assert_eq!(
                fused.as_ref(),
                &expected_fused_l1_output(&input.0),
                "fused base={base}"
            );
        }
    }
}
