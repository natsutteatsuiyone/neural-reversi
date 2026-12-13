//! Linear transformation layer for neural network.
//!
//! Reference: <https://github.com/official-stockfish/Stockfish/blob/f3bfce353168b03e4fedce515de1898c691f81ec/src/nnue/layers/affine_transform.h>

use std::io;

use crate::eval::nrw1::NrwReader;
use crate::util::align::Align64;

/// Linear transformation layer.
pub struct LinearLayer<
    const INPUT_DIMS: usize,
    const OUTPUT_DIMS: usize,
    const PADDED_INPUT_DIMS: usize,
    const PADDED_OUTPUT_DIMS: usize,
> {
    biases: Align64<[i32; PADDED_OUTPUT_DIMS]>,
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
    ))]
    biases_sdot: Align64<[i32; PADDED_OUTPUT_DIMS]>,
    weights: Align64<[[i8; OUTPUT_DIMS]; PADDED_INPUT_DIMS]>,
}

impl<
    const INPUT_DIMS: usize,
    const OUTPUT_DIMS: usize,
    const PADDED_INPUT_DIMS: usize,
    const PADDED_OUTPUT_DIMS: usize,
> LinearLayer<INPUT_DIMS, OUTPUT_DIMS, PADDED_INPUT_DIMS, PADDED_OUTPUT_DIMS>
{
    /// Loads weights and biases from an NRW1 stream, permuting active input
    /// columns so physical column `c` reads canonical column `input_order[c]`.
    pub fn load_with_input_order(
        reader: &mut NrwReader<'_>,
        input_order: &[usize; INPUT_DIMS],
    ) -> io::Result<Self> {
        let mut biases = Align64([0i32; PADDED_OUTPUT_DIMS]);
        reader.read_i32_slice(&mut biases.0[..OUTPUT_DIMS])?;

        let mut raw_weights = vec![0i8; OUTPUT_DIMS * PADDED_INPUT_DIMS];
        reader.read_rice_i8(&mut raw_weights)?;

        let mut weights = Align64([[0i8; OUTPUT_DIMS]; PADDED_INPUT_DIMS]);
        let weights_flat = weights.0.as_flattened_mut();

        for row in 0..OUTPUT_DIMS {
            let row_slice = &raw_weights[row * PADDED_INPUT_DIMS..(row + 1) * PADDED_INPUT_DIMS];
            for (phys_col, &src_col) in input_order.iter().enumerate() {
                let idx = Self::get_weight_index(
                    row * PADDED_INPUT_DIMS + phys_col,
                    PADDED_INPUT_DIMS,
                    OUTPUT_DIMS,
                );
                weights_flat[idx] = row_slice[src_col];
            }
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
        ))]
        let biases_sdot = Self::compute_sdot_biases(&biases, &weights);

        Ok(LinearLayer {
            biases,
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
            ))]
            biases_sdot,
            weights,
        })
    }

    /// Precomputes `biases[row] + 128 * sum_col(weights[row, col])` (mod 2^32) so
    /// signed dot-product kernels (`SDOT` / `SMULL`) can evaluate `u8 * i8` via
    /// `(x ^ 0x80) as i8` with a single instruction per weight vector.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
    ))]
    fn compute_sdot_biases(
        biases: &Align64<[i32; PADDED_OUTPUT_DIMS]>,
        weights: &Align64<[[i8; OUTPUT_DIMS]; PADDED_INPUT_DIMS]>,
    ) -> Align64<[i32; PADDED_OUTPUT_DIMS]> {
        let mut out = *biases;
        let weights_flat = weights.0.as_flattened();
        let num_chunks = INPUT_DIMS.div_ceil(4);
        for chunk in 0..num_chunks {
            let col_base = chunk * OUTPUT_DIMS * 4;
            for row in 0..OUTPUT_DIMS {
                let w_base = col_base + row * 4;
                let sum4 = i32::from(weights_flat[w_base])
                    + i32::from(weights_flat[w_base + 1])
                    + i32::from(weights_flat[w_base + 2])
                    + i32::from(weights_flat[w_base + 3]);
                out[row] = out[row].wrapping_add(sum4.wrapping_mul(128));
            }
        }
        out
    }

    /// Converts matrix index to packed format for SIMD efficiency.
    fn get_weight_index(i: usize, input_size: usize, output_size: usize) -> usize {
        const STRIDE_MULTIPLIER: usize = 4;
        let output_stride = output_size * STRIDE_MULTIPLIER;
        (i / 4) % (input_size / 4) * output_stride + i / input_size * STRIDE_MULTIPLIER + i % 4
    }

    #[cfg(test)]
    #[inline(always)]
    fn get_packed_weight_index(&self, input_idx: usize, output_idx: usize) -> usize {
        let conceptual_index = output_idx * PADDED_INPUT_DIMS + input_idx;
        Self::get_weight_index(conceptual_index, PADDED_INPUT_DIMS, OUTPUT_DIMS)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        any(
            test,
            not(any(
                all(target_feature = "avx512bw", target_feature = "avx512vnni"),
                all(not(target_feature = "avx512bw"), target_feature = "avxvnni")
            ))
        )
    ))]
    pub(super) fn is_unsaturated(&self) -> bool {
        Self::pair_sums_fit_i16(self.weights.0.as_flattened())
    }

    /// Returns whether `VPMADDUBSW` sums every adjacent pair of packed `weights`
    /// exactly for any `u8` inputs.
    ///
    /// A pair is safe when its positive parts and its negative parts each sum to
    /// at most 128 in magnitude, since 255 * 128 < 2^15.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        any(
            test,
            not(any(
                all(target_feature = "avx512bw", target_feature = "avx512vnni"),
                all(not(target_feature = "avx512bw"), target_feature = "avxvnni")
            ))
        )
    ))]
    fn pair_sums_fit_i16(weights: &[i8]) -> bool {
        weights.as_chunks::<2>().0.iter().all(|&[w0, w1]| {
            let (w0, w1) = (i32::from(w0), i32::from(w1));
            w0.max(0) + w1.max(0) <= 128 && w0.min(0) + w1.min(0) >= -128
        })
    }

    /// Computes a 16-output AVX-512 forward pass, returning the single 16-lane `i32`
    /// result vector directly in a register.
    ///
    /// # Safety
    ///
    /// When `USE_VNNI` is `true`, the CPU must support `avx512vnni` (and the caller
    /// must execute in a context where `avx512vnni` is enabled).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(super) unsafe fn forward_avx512_16_regs<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
    ) -> std::arch::x86_64::__m512i {
        use crate::eval::util::{mm512_dpbusd_epi32, mm512_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;

        const {
            assert!(OUTPUT_DIMS == 16);
            assert!(PADDED_OUTPUT_DIMS >= 16);
            assert!(PADDED_INPUT_DIMS >= INPUT_DIMS.div_ceil(4) * 4);
        }

        unsafe {
            let dot = |src: __m512i, a: __m512i, b: __m512i| {
                if UNSATURATED {
                    mm512_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm512_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };
            let input32 = input.as_ptr() as *const i32;
            let weights = self.weights.0.as_ptr().cast::<__m512i>();
            let bias = self.biases.as_ptr() as *const __m512i;

            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let mut p0 = _mm512_load_si512(bias);
            let mut p1 = _mm512_setzero_si512();
            let mut p2 = _mm512_setzero_si512();
            let mut p3 = _mm512_setzero_si512();

            let main_end = num_chunks & !3;
            let mut i = 0;
            while i < main_end {
                let in0 = _mm512_set1_epi32(*input32.add(i));
                let in1 = _mm512_set1_epi32(*input32.add(i + 1));
                let in2 = _mm512_set1_epi32(*input32.add(i + 2));
                let in3 = _mm512_set1_epi32(*input32.add(i + 3));

                p0 = dot(p0, in0, *weights.add(i));
                p1 = dot(p1, in1, *weights.add(i + 1));
                p2 = dot(p2, in2, *weights.add(i + 2));
                p3 = dot(p3, in3, *weights.add(i + 3));
                i += 4;
            }

            while i < num_chunks {
                let in0 = _mm512_set1_epi32(*input32.add(i));
                p0 = dot(p0, in0, *weights.add(i));
                i += 1;
            }

            _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3))
        }
    }

    /// Computes a 32-output AVX-512 forward pass, returning the two 16-lane `i32`
    /// result vectors directly in registers so fused callers avoid a memory round-trip.
    ///
    /// # Safety
    ///
    /// When `USE_VNNI` is `true`, the CPU must support `avx512vnni` (and the caller
    /// must execute in a context where `avx512vnni` is enabled).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(super) unsafe fn forward_avx512_32_regs<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
    ) -> (std::arch::x86_64::__m512i, std::arch::x86_64::__m512i) {
        use crate::eval::util::{mm512_dpbusd_epi32, mm512_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;

        const {
            assert!(OUTPUT_DIMS == 32);
            assert!(PADDED_OUTPUT_DIMS >= 32);
            assert!(PADDED_INPUT_DIMS >= INPUT_DIMS.div_ceil(4) * 4);
        }

        unsafe {
            let dot = |src: __m512i, a: __m512i, b: __m512i| {
                if UNSATURATED {
                    mm512_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm512_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };
            let input32 = input.as_ptr() as *const i32;
            let weights = self.weights.0.as_ptr().cast::<i8>();
            let bias = self.biases.as_ptr() as *const __m512i;

            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let mut p00 = _mm512_load_si512(bias);
            let mut p01 = _mm512_load_si512(bias.add(1));
            let mut p10 = _mm512_setzero_si512();
            let mut p11 = _mm512_setzero_si512();
            let mut p20 = _mm512_setzero_si512();
            let mut p21 = _mm512_setzero_si512();
            let mut p30 = _mm512_setzero_si512();
            let mut p31 = _mm512_setzero_si512();

            let main_end = num_chunks & !3;
            let mut i = 0;
            while i < main_end {
                let in0 = _mm512_set1_epi32(*input32.add(i));
                let in1 = _mm512_set1_epi32(*input32.add(i + 1));
                let in2 = _mm512_set1_epi32(*input32.add(i + 2));
                let in3 = _mm512_set1_epi32(*input32.add(i + 3));
                let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m512i;
                let col1 = weights.add((i + 1) * OUTPUT_DIMS * 4) as *const __m512i;
                let col2 = weights.add((i + 2) * OUTPUT_DIMS * 4) as *const __m512i;
                let col3 = weights.add((i + 3) * OUTPUT_DIMS * 4) as *const __m512i;

                p00 = dot(p00, in0, *col0);
                p01 = dot(p01, in0, *col0.add(1));
                p10 = dot(p10, in1, *col1);
                p11 = dot(p11, in1, *col1.add(1));
                p20 = dot(p20, in2, *col2);
                p21 = dot(p21, in2, *col2.add(1));
                p30 = dot(p30, in3, *col3);
                p31 = dot(p31, in3, *col3.add(1));
                i += 4;
            }

            while i < num_chunks {
                let in0 = _mm512_set1_epi32(*input32.add(i));
                let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m512i;
                p00 = dot(p00, in0, *col0);
                p01 = dot(p01, in0, *col0.add(1));
                i += 1;
            }

            (
                _mm512_add_epi32(_mm512_add_epi32(p00, p10), _mm512_add_epi32(p20, p30)),
                _mm512_add_epi32(_mm512_add_epi32(p01, p11), _mm512_add_epi32(p21, p31)),
            )
        }
    }

    /// Computes a 16-output AVX2 forward pass, returning the two 8-lane `i32`
    /// result vectors directly in registers.
    ///
    /// # Safety
    ///
    /// When `USE_VNNI` is `true`, the CPU must support `avxvnni` (and the caller
    /// must execute in a context where `avxvnni` is enabled).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        any(test, not(target_feature = "avx512bw"))
    ))]
    #[inline(always)]
    pub(super) unsafe fn forward_avx2_16_regs<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
    ) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
        use crate::eval::util::{mm256_dpbusd_epi32, mm256_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;

        const {
            assert!(OUTPUT_DIMS == 16);
            assert!(PADDED_OUTPUT_DIMS >= 16);
            assert!(PADDED_INPUT_DIMS >= INPUT_DIMS.div_ceil(4) * 4);
        }

        unsafe {
            let dot = |src: __m256i, a: __m256i, b: __m256i| {
                if UNSATURATED {
                    mm256_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm256_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };
            let input32 = input.as_ptr() as *const i32;
            let weights = self.weights.0.as_ptr().cast::<__m256i>();
            let bias = self.biases.as_ptr() as *const __m256i;

            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let mut p00 = _mm256_load_si256(bias);
            let mut p01 = _mm256_load_si256(bias.add(1));
            let mut p10 = _mm256_setzero_si256();
            let mut p11 = _mm256_setzero_si256();
            let mut p20 = _mm256_setzero_si256();
            let mut p21 = _mm256_setzero_si256();
            let mut p30 = _mm256_setzero_si256();
            let mut p31 = _mm256_setzero_si256();

            let main_end = num_chunks & !3;
            let mut i = 0;
            while i < main_end {
                let in0 = _mm256_set1_epi32(*input32.add(i));
                let in1 = _mm256_set1_epi32(*input32.add(i + 1));
                let in2 = _mm256_set1_epi32(*input32.add(i + 2));
                let in3 = _mm256_set1_epi32(*input32.add(i + 3));
                let col = weights.add(i * 2);

                p00 = dot(p00, in0, *col);
                p01 = dot(p01, in0, *col.add(1));
                p10 = dot(p10, in1, *col.add(2));
                p11 = dot(p11, in1, *col.add(3));
                p20 = dot(p20, in2, *col.add(4));
                p21 = dot(p21, in2, *col.add(5));
                p30 = dot(p30, in3, *col.add(6));
                p31 = dot(p31, in3, *col.add(7));
                i += 4;
            }

            while i < num_chunks {
                let in0 = _mm256_set1_epi32(*input32.add(i));
                let col = weights.add(i * 2);
                p00 = dot(p00, in0, *col);
                p01 = dot(p01, in0, *col.add(1));
                i += 1;
            }

            (
                _mm256_add_epi32(_mm256_add_epi32(p00, p10), _mm256_add_epi32(p20, p30)),
                _mm256_add_epi32(_mm256_add_epi32(p01, p11), _mm256_add_epi32(p21, p31)),
            )
        }
    }

    /// Computes a 32-output AVX2 forward pass, returning the four 8-lane `i32`
    /// result vectors directly in registers so fused callers avoid a memory round-trip.
    ///
    /// # Safety
    ///
    /// When `USE_VNNI` is `true`, the CPU must support `avxvnni` (and the caller
    /// must execute in a context where `avxvnni` is enabled).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        any(test, not(target_feature = "avx512bw"))
    ))]
    #[inline(always)]
    pub(super) unsafe fn forward_avx2_32_regs<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
    ) -> (
        std::arch::x86_64::__m256i,
        std::arch::x86_64::__m256i,
        std::arch::x86_64::__m256i,
        std::arch::x86_64::__m256i,
    ) {
        use crate::eval::util::{mm256_dpbusd_epi32, mm256_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;

        const {
            assert!(OUTPUT_DIMS == 32);
            assert!(PADDED_OUTPUT_DIMS >= 32);
            assert!(PADDED_INPUT_DIMS >= INPUT_DIMS.div_ceil(4) * 4);
        }

        unsafe {
            let dot = |src: __m256i, a: __m256i, b: __m256i| {
                if UNSATURATED {
                    mm256_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm256_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };
            let input32 = input.as_ptr() as *const i32;
            let weights = self.weights.0.as_ptr().cast::<i8>();
            let bias = self.biases.as_ptr() as *const __m256i;

            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let mut p00 = _mm256_load_si256(bias);
            let mut p01 = _mm256_load_si256(bias.add(1));
            let mut p02 = _mm256_load_si256(bias.add(2));
            let mut p03 = _mm256_load_si256(bias.add(3));
            let mut p10 = _mm256_setzero_si256();
            let mut p11 = _mm256_setzero_si256();
            let mut p12 = _mm256_setzero_si256();
            let mut p13 = _mm256_setzero_si256();

            let main_end = num_chunks & !1;
            let mut i = 0;
            while i < main_end {
                let in0 = _mm256_set1_epi32(*input32.add(i));
                let in1 = _mm256_set1_epi32(*input32.add(i + 1));
                let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m256i;
                let col1 = weights.add((i + 1) * OUTPUT_DIMS * 4) as *const __m256i;

                p00 = dot(p00, in0, *col0);
                p01 = dot(p01, in0, *col0.add(1));
                p02 = dot(p02, in0, *col0.add(2));
                p03 = dot(p03, in0, *col0.add(3));
                p10 = dot(p10, in1, *col1);
                p11 = dot(p11, in1, *col1.add(1));
                p12 = dot(p12, in1, *col1.add(2));
                p13 = dot(p13, in1, *col1.add(3));
                i += 2;
            }

            if i < num_chunks {
                let in0 = _mm256_set1_epi32(*input32.add(i));
                let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m256i;
                p00 = dot(p00, in0, *col0);
                p01 = dot(p01, in0, *col0.add(1));
                p02 = dot(p02, in0, *col0.add(2));
                p03 = dot(p03, in0, *col0.add(3));
            }

            (
                _mm256_add_epi32(p00, p10),
                _mm256_add_epi32(p01, p11),
                _mm256_add_epi32(p02, p12),
                _mm256_add_epi32(p03, p13),
            )
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(super) fn weights_ptr(&self) -> *const i8 {
        self.weights.0.as_ptr().cast::<i8>()
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(super) fn biases_ptr(&self) -> *const i32 {
        self.biases.as_ptr()
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
    ))]
    #[inline(always)]
    pub(super) fn biases_sdot_ptr(&self) -> *const i32 {
        self.biases_sdot.as_ptr()
    }

    /// Computes a 64->16 ARM NEON+I8MM forward pass directly from four `uint8x16_t`
    /// input registers, returning the 16 `i32` outputs in four `int32x4_t` registers.
    ///
    /// Iterates sequentially across contiguous 64-byte weight chunks (enabling 32-byte
    /// `ldp` loads) with four partial accumulator sets to saturate 4-wide `SUDOT` pipes.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,i8mm")]
    #[inline]
    pub(super) fn forward_neon_i8mm_16_regs(
        &self,
        input: [std::arch::aarch64::uint8x16_t; 4],
        weights_base: *const i8,
        bias_ptr: *const i32,
    ) -> [std::arch::aarch64::int32x4_t; 4] {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 64 && OUTPUT_DIMS == 16) };

        unsafe {
            let b = vld1q_s32_x4(bias_ptr);
            let mut p0 = [b.0, b.1, b.2, b.3];
            let mut p1 = [vdupq_n_s32(0); 4];
            let mut p2 = [vdupq_n_s32(0); 4];
            let mut p3 = [vdupq_n_s32(0); 4];

            macro_rules! accum_chunk {
                ($col:expr, $acc:ident, $inp:expr, $lane:literal) => {{
                    let w = vld1q_s8_x4($col);
                    $acc[0] = vsudotq_laneq_s32::<$lane>($acc[0], w.0, $inp);
                    $acc[1] = vsudotq_laneq_s32::<$lane>($acc[1], w.1, $inp);
                    $acc[2] = vsudotq_laneq_s32::<$lane>($acc[2], w.2, $inp);
                    $acc[3] = vsudotq_laneq_s32::<$lane>($acc[3], w.3, $inp);
                }};
            }

            for (blk, &inp) in input.iter().enumerate() {
                let base = weights_base.add(blk * 256);
                accum_chunk!(base, p0, inp, 0);
                accum_chunk!(base.add(64), p1, inp, 1);
                accum_chunk!(base.add(128), p2, inp, 2);
                accum_chunk!(base.add(192), p3, inp, 3);
            }

            [
                vaddq_s32(vaddq_s32(p0[0], p1[0]), vaddq_s32(p2[0], p3[0])),
                vaddq_s32(vaddq_s32(p0[1], p1[1]), vaddq_s32(p2[1], p3[1])),
                vaddq_s32(vaddq_s32(p0[2], p1[2]), vaddq_s32(p2[2], p3[2])),
                vaddq_s32(vaddq_s32(p0[3], p1[3]), vaddq_s32(p2[3], p3[3])),
            ]
        }
    }

    /// Computes a 32->32 ARM NEON+I8MM forward pass directly from two `uint8x16_t`
    /// input registers, returning the 32 `i32` outputs in eight `int32x4_t` registers.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,i8mm")]
    #[inline]
    pub(super) fn forward_neon_i8mm_32_regs(
        &self,
        in0: std::arch::aarch64::uint8x16_t,
        in1: std::arch::aarch64::uint8x16_t,
        bias_ptr: *const i32,
    ) -> [std::arch::aarch64::int32x4_t; 8] {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 32 && OUTPUT_DIMS == 32) };

        unsafe {
            let weights_base = self.weights.0.as_ptr().cast::<i8>();

            let b0 = vld1q_s32_x4(bias_ptr);
            let b1 = vld1q_s32_x4(bias_ptr.add(16));
            let mut p0 = [b0.0, b0.1, b0.2, b0.3, b1.0, b1.1, b1.2, b1.3];
            let mut p1 = [vdupq_n_s32(0); 8];

            macro_rules! accum_chunk {
                ($col:expr, $acc:ident, $inp:expr, $lane:literal) => {{
                    for j in 0..8 {
                        let w = vld1q_s8($col.add(j * 16));
                        $acc[j] = vsudotq_laneq_s32::<$lane>($acc[j], w, $inp);
                    }
                }};
            }

            // Accumulate `in1` (`a1_relu`) first: it finishes before `in0` (`a1_sqr`),
            // which waits on `vqdmulhq_s16`, so `L2` can start ~3-4 cycles earlier.
            accum_chunk!(weights_base.add(512), p0, in1, 0);
            accum_chunk!(weights_base.add(640), p1, in1, 1);
            accum_chunk!(weights_base.add(768), p0, in1, 2);
            accum_chunk!(weights_base.add(896), p1, in1, 3);
            accum_chunk!(weights_base, p0, in0, 0);
            accum_chunk!(weights_base.add(128), p1, in0, 1);
            accum_chunk!(weights_base.add(256), p0, in0, 2);
            accum_chunk!(weights_base.add(384), p1, in0, 3);

            [
                vaddq_s32(p0[0], p1[0]),
                vaddq_s32(p0[1], p1[1]),
                vaddq_s32(p0[2], p1[2]),
                vaddq_s32(p0[3], p1[3]),
                vaddq_s32(p0[4], p1[4]),
                vaddq_s32(p0[5], p1[5]),
                vaddq_s32(p0[6], p1[6]),
                vaddq_s32(p0[7], p1[7]),
            ]
        }
    }

    /// Computes a 64->16 ARM NEON+DotProd forward pass directly from four `uint8x16_t`
    /// input registers using `SDOT` with `x ^ 0x80` and load-time folded `biases_sdot`.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
    ))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    pub(super) fn forward_neon_dotprod_16_regs(
        &self,
        input: [std::arch::aarch64::uint8x16_t; 4],
        weights_base: *const i8,
        bias_ptr: *const i32,
    ) -> [std::arch::aarch64::int32x4_t; 4] {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 64 && OUTPUT_DIMS == 16) };

        unsafe {
            let sign_bit = vdupq_n_u8(0x80);

            let b = vld1q_s32_x4(bias_ptr);
            let mut p0 = [b.0, b.1, b.2, b.3];
            let mut p1 = [vdupq_n_s32(0); 4];
            let mut p2 = [vdupq_n_s32(0); 4];
            let mut p3 = [vdupq_n_s32(0); 4];

            macro_rules! accum_chunk {
                ($col:expr, $acc:ident, $inp:expr, $lane:literal) => {{
                    let w = vld1q_s8_x4($col);
                    $acc[0] = vdotq_laneq_s32::<$lane>($acc[0], w.0, $inp);
                    $acc[1] = vdotq_laneq_s32::<$lane>($acc[1], w.1, $inp);
                    $acc[2] = vdotq_laneq_s32::<$lane>($acc[2], w.2, $inp);
                    $acc[3] = vdotq_laneq_s32::<$lane>($acc[3], w.3, $inp);
                }};
            }

            for (blk, &inp_u8) in input.iter().enumerate() {
                let inp = vreinterpretq_s8_u8(veorq_u8(inp_u8, sign_bit));
                let base = weights_base.add(blk * 256);
                accum_chunk!(base, p0, inp, 0);
                accum_chunk!(base.add(64), p1, inp, 1);
                accum_chunk!(base.add(128), p2, inp, 2);
                accum_chunk!(base.add(192), p3, inp, 3);
            }

            [
                vaddq_s32(vaddq_s32(p0[0], p1[0]), vaddq_s32(p2[0], p3[0])),
                vaddq_s32(vaddq_s32(p0[1], p1[1]), vaddq_s32(p2[1], p3[1])),
                vaddq_s32(vaddq_s32(p0[2], p1[2]), vaddq_s32(p2[2], p3[2])),
                vaddq_s32(vaddq_s32(p0[3], p1[3]), vaddq_s32(p2[3], p3[3])),
            ]
        }
    }

    /// Computes a 32->32 ARM NEON+DotProd forward pass directly from two `uint8x16_t`
    /// input registers using `SDOT` with `x ^ 0x80` and load-time folded `biases_sdot`.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
    ))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    pub(super) fn forward_neon_dotprod_32_regs(
        &self,
        in0: std::arch::aarch64::uint8x16_t,
        in1: std::arch::aarch64::uint8x16_t,
        bias_ptr: *const i32,
    ) -> [std::arch::aarch64::int32x4_t; 8] {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 32 && OUTPUT_DIMS == 32) };

        unsafe {
            let weights_base = self.weights.0.as_ptr().cast::<i8>();
            let sign_bit = vdupq_n_u8(0x80);
            let in0_s8 = vreinterpretq_s8_u8(veorq_u8(in0, sign_bit));
            let in1_s8 = vreinterpretq_s8_u8(veorq_u8(in1, sign_bit));

            let b0 = vld1q_s32_x4(bias_ptr);
            let b1 = vld1q_s32_x4(bias_ptr.add(16));
            let mut p0 = [b0.0, b0.1, b0.2, b0.3, b1.0, b1.1, b1.2, b1.3];
            let mut p1 = [vdupq_n_s32(0); 8];

            macro_rules! accum_chunk {
                ($col:expr, $acc:ident, $inp:expr, $lane:literal) => {{
                    for j in 0..8 {
                        let w = vld1q_s8($col.add(j * 16));
                        $acc[j] = vdotq_laneq_s32::<$lane>($acc[j], w, $inp);
                    }
                }};
            }

            // Accumulate `in1_s8` (`a1_relu`) first so `L2` starts before `a1_sqr`
            // finishes its `vqdmulhq_s16` + narrowing chain.
            accum_chunk!(weights_base.add(512), p0, in1_s8, 0);
            accum_chunk!(weights_base.add(640), p1, in1_s8, 1);
            accum_chunk!(weights_base.add(768), p0, in1_s8, 2);
            accum_chunk!(weights_base.add(896), p1, in1_s8, 3);
            accum_chunk!(weights_base, p0, in0_s8, 0);
            accum_chunk!(weights_base.add(128), p1, in0_s8, 1);
            accum_chunk!(weights_base.add(256), p0, in0_s8, 2);
            accum_chunk!(weights_base.add(384), p1, in0_s8, 3);

            [
                vaddq_s32(p0[0], p1[0]),
                vaddq_s32(p0[1], p1[1]),
                vaddq_s32(p0[2], p1[2]),
                vaddq_s32(p0[3], p1[3]),
                vaddq_s32(p0[4], p1[4]),
                vaddq_s32(p0[5], p1[5]),
                vaddq_s32(p0[6], p1[6]),
                vaddq_s32(p0[7], p1[7]),
            ]
        }
    }

    /// Computes a 64->16 base ARM NEON forward pass (no `dotprod` / `i8mm`) directly
    /// from four `uint8x16_t` input registers using signed `vmull_s8` + `vpaddlq_s16`
    /// with `x ^ 0x80` and `biases_sdot`.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(target_feature = "dotprod"))
    ))]
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn forward_neon_base_16_regs(
        &self,
        input: [std::arch::aarch64::uint8x16_t; 4],
    ) -> [std::arch::aarch64::int32x4_t; 4] {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 64 && OUTPUT_DIMS == 16) };

        unsafe {
            let weights_base = self.weights.0.as_ptr().cast::<i8>();
            let bias_ptr = self.biases_sdot.as_ptr();
            let sign_bit = vdupq_n_u8(0x80);

            let mut acc = [
                vld1q_s32(bias_ptr),
                vld1q_s32(bias_ptr.add(4)),
                vld1q_s32(bias_ptr.add(8)),
                vld1q_s32(bias_ptr.add(12)),
            ];

            macro_rules! accum_lane {
                ($col:expr, $inp_s32:expr, $lane:literal) => {{
                    let x = vreinterpretq_s8_s32(vdupq_laneq_s32::<$lane>($inp_s32));
                    let x_lo = vget_low_s8(x);
                    for j in 0..4 {
                        let w = vld1q_s8($col.add(j * 16));
                        let p_lo = vmull_s8(vget_low_s8(w), x_lo);
                        let p_hi = vmull_high_s8(w, x);
                        let delta = vpaddq_s32(vpaddlq_s16(p_lo), vpaddlq_s16(p_hi));
                        acc[j] = vaddq_s32(acc[j], delta);
                    }
                }};
            }

            for (blk, &inp_u8) in input.iter().enumerate() {
                let inp_s32 = vreinterpretq_s32_u8(veorq_u8(inp_u8, sign_bit));
                let base = weights_base.add(blk * 256);
                accum_lane!(base, inp_s32, 0);
                accum_lane!(base.add(64), inp_s32, 1);
                accum_lane!(base.add(128), inp_s32, 2);
                accum_lane!(base.add(192), inp_s32, 3);
            }

            acc
        }
    }

    /// Computes a 32->32 base ARM NEON forward pass (no `dotprod` / `i8mm`) directly
    /// from two `uint8x16_t` input registers using signed `vmull_s8` + `vpaddlq_s16`
    /// with `x ^ 0x80` and `biases_sdot`.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(target_feature = "dotprod"))
    ))]
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn forward_neon_base_32_regs(
        &self,
        in0: std::arch::aarch64::uint8x16_t,
        in1: std::arch::aarch64::uint8x16_t,
    ) -> [std::arch::aarch64::int32x4_t; 8] {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 32 && OUTPUT_DIMS == 32) };

        unsafe {
            let weights_base = self.weights.0.as_ptr().cast::<i8>();
            let bias_ptr = self.biases_sdot.as_ptr();
            let sign_bit = vdupq_n_u8(0x80);
            let in0_s32 = vreinterpretq_s32_u8(veorq_u8(in0, sign_bit));
            let in1_s32 = vreinterpretq_s32_u8(veorq_u8(in1, sign_bit));

            let mut acc = [
                vld1q_s32(bias_ptr),
                vld1q_s32(bias_ptr.add(4)),
                vld1q_s32(bias_ptr.add(8)),
                vld1q_s32(bias_ptr.add(12)),
                vld1q_s32(bias_ptr.add(16)),
                vld1q_s32(bias_ptr.add(20)),
                vld1q_s32(bias_ptr.add(24)),
                vld1q_s32(bias_ptr.add(28)),
            ];

            macro_rules! accum_lane {
                ($col:expr, $inp_s32:expr, $lane:literal) => {{
                    let x = vreinterpretq_s8_s32(vdupq_laneq_s32::<$lane>($inp_s32));
                    let x_lo = vget_low_s8(x);
                    for j in 0..8 {
                        let w = vld1q_s8($col.add(j * 16));
                        let p_lo = vmull_s8(vget_low_s8(w), x_lo);
                        let p_hi = vmull_high_s8(w, x);
                        let delta = vpaddq_s32(vpaddlq_s16(p_lo), vpaddlq_s16(p_hi));
                        acc[j] = vaddq_s32(acc[j], delta);
                    }
                }};
            }

            accum_lane!(weights_base.add(512), in1_s32, 0);
            accum_lane!(weights_base.add(640), in1_s32, 1);
            accum_lane!(weights_base.add(768), in1_s32, 2);
            accum_lane!(weights_base.add(896), in1_s32, 3);
            accum_lane!(weights_base, in0_s32, 0);
            accum_lane!(weights_base.add(128), in0_s32, 1);
            accum_lane!(weights_base.add(256), in0_s32, 2);
            accum_lane!(weights_base.add(384), in0_s32, 3);

            acc
        }
    }

    /// Performs the scalar forward pass of the linear layer.
    #[cfg(any(
        test,
        not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon")
        ))
    ))]
    pub fn forward(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        output[..OUTPUT_DIMS].copy_from_slice(&self.biases[..OUTPUT_DIMS]);

        // Each packed block holds four consecutive input weights per output.
        let (blocks, _) = self.weights.0.as_chunks::<4>();
        for (chunk, block) in input[..INPUT_DIMS].chunks(4).zip(blocks) {
            let mut lanes = [0; 4];
            lanes[..chunk.len()].copy_from_slice(chunk);
            let [a, b, c, d] = lanes.map(i32::from);
            let (rows, _) = block.as_flattened().as_chunks::<4>();
            for (out, row) in output.iter_mut().zip(rows) {
                let [w, x, y, z] = row.map(i32::from);
                *out = out.wrapping_add(a * w + b * x + c * y + d * z);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::nrw1::test_util::NrwWriter;

    fn load_nrw_layer<const I: usize, const O: usize, const PI: usize, const PO: usize>(
        biases: &[i32; O],
        raw_weights: &[i8],
        input_order: &[usize; I],
    ) -> LinearLayer<I, O, PI, PO> {
        assert_eq!(raw_weights.len(), O * PI);
        let mut w = NrwWriter::new();
        w.write_i32(biases);
        w.write_i8(raw_weights);
        let bytes = w.finish();

        let mut reader = NrwReader::new(&bytes).unwrap();
        let layer = LinearLayer::load_with_input_order(&mut reader, input_order).unwrap();
        reader.expect_eof().unwrap();
        layer
    }

    fn reference_forward<const I: usize, const O: usize, const PI: usize>(
        biases: &[i32; O],
        raw_weights: &[i8],
        input_order: &[usize; I],
        input: &[u8; PI],
    ) -> [i32; O] {
        std::array::from_fn(|row| {
            let mut sum = biases[row];
            for (phys_col, &src_col) in input_order.iter().enumerate() {
                let w = raw_weights[row * PI + src_col];
                sum = sum.wrapping_add(i32::from(input[phys_col]) * i32::from(w));
            }
            sum
        })
    }

    fn rotated_order<const I: usize>(seed: usize) -> [usize; I] {
        std::array::from_fn(|i| (I - 1 - i + seed) % I)
    }

    fn patterned_biases<const O: usize>(seed: usize) -> [i32; O] {
        std::array::from_fn(|row| match (row + seed) % 6 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => 0,
            _ => (row as i32 * 131 + seed as i32 * 57) - 4_000,
        })
    }

    fn patterned_weights<const I: usize, const O: usize, const PI: usize>(
        seed: usize,
        unsaturated: bool,
    ) -> Vec<i8> {
        const UNSAT_PAIRS: [[i8; 2]; 4] = [[127, 1], [-128, 0], [64, 64], [-64, -64]];
        let mut raw = vec![0i8; O * PI];
        for row in 0..O {
            for col in 0..PI {
                raw[row * PI + col] = if col >= I {
                    // Non-zero serialized padding must be discarded at load time.
                    if col % 2 == 0 { i8::MAX } else { i8::MIN }
                } else if unsaturated {
                    // Even/odd columns remain paired after identity or pair-preserving orders.
                    UNSAT_PAIRS[(col / 2 + row + seed) % 4][col % 2]
                } else {
                    match seed {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => ((row * 37 + col * 19 + seed * 11) % 256) as u8 as i8,
                    }
                };
            }
        }
        raw
    }

    fn patterned_input<const I: usize, const PI: usize>(seed: usize) -> Align64<[u8; PI]> {
        const BOUNDARIES: [u8; 6] = [0, 1, 127, 128, 254, 255];
        Align64(std::array::from_fn(|idx| {
            if idx >= I {
                239
            } else if seed < 2 {
                u8::MAX
            } else if seed == 2 {
                BOUNDARIES[(idx + seed) % BOUNDARIES.len()]
            } else {
                ((idx * 53 + seed * 17 + 11) & 0xff) as u8
            }
        }))
    }

    #[test]
    fn weight_index_maps_row_major_matrix_into_unique_packed_slots() {
        const INPUT_SIZE: usize = 8;
        const OUTPUT_SIZE: usize = 3;
        let expected = [
            0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 16, 17, 18, 19, 8, 9, 10, 11, 20, 21, 22, 23,
        ];
        let mut seen = [false; INPUT_SIZE * OUTPUT_SIZE];

        for (conceptual_idx, &expected_idx) in expected.iter().enumerate() {
            let packed_idx = LinearLayer::<6, OUTPUT_SIZE, INPUT_SIZE, 8>::get_weight_index(
                conceptual_idx,
                INPUT_SIZE,
                OUTPUT_SIZE,
            );
            assert_eq!(
                packed_idx, expected_idx,
                "conceptual index {conceptual_idx}"
            );
            assert!(!seen[packed_idx], "duplicate packed index {packed_idx}");
            seen[packed_idx] = true;
        }

        assert!(seen.into_iter().all(|hit| hit));
    }

    #[test]
    fn load_with_input_order_permutes_columns_zeroes_padding_and_rejects_truncation() {
        const I: usize = 6;
        const O: usize = 3;
        const PI: usize = 8;
        const PO: usize = 8;

        let biases = [-100, 0, 250];
        let order = [5, 3, 1, 4, 2, 0];
        let raw_weights: Vec<i8> = (0..O * PI).map(|idx| idx as i8 - 40).collect();
        let layer = load_nrw_layer::<I, O, PI, PO>(&biases, &raw_weights, &order);

        assert_eq!(&layer.biases[..O], &biases);
        assert_eq!(&layer.biases[O..PO], &[0; PO - O]);
        for output_idx in 0..O {
            for input_idx in 0..PI {
                let packed_idx = layer.get_packed_weight_index(input_idx, output_idx);
                let expected = if input_idx < I {
                    raw_weights[output_idx * PI + order[input_idx]]
                } else {
                    0
                };
                assert_eq!(
                    layer.weights.0.as_flattened()[packed_idx],
                    expected,
                    "input {input_idx}, output {output_idx}"
                );
            }
        }

        let mut w = NrwWriter::new();
        w.write_i32(&biases);
        w.write_i8(&raw_weights);
        let valid = w.finish();

        // Truncated inside the `i32` bias section (after the 8-byte NRW1 header).
        let mut short_bias = NrwReader::new(&valid[..16]).unwrap();
        assert_eq!(
            LinearLayer::<I, O, PI, PO>::load_with_input_order(&mut short_bias, &order)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );

        // Truncated inside the Rice-coded `i8` weight section.
        let mut short_weights = NrwReader::new(&valid[..valid.len() - 1]).unwrap();
        assert_eq!(
            LinearLayer::<I, O, PI, PO>::load_with_input_order(&mut short_weights, &order)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn pair_sums_fit_i16_accepts_only_even_aligned_pairs_within_the_saturation_bound() {
        type Layer = LinearLayer<4, 8, 8, 8>;

        for (pair, fits) in [
            ([127, 1], true),
            ([127, 2], false),
            ([-128, 0], true),
            ([-128, -1], false),
            ([127, -128], true),
        ] {
            assert_eq!(Layer::pair_sums_fit_i16(&pair), fits, "{pair:?}");
        }

        assert!(Layer::pair_sums_fit_i16(&[1, 127, 127, 1]));
        assert!(!Layer::pair_sums_fit_i16(&[0, 0, 127, 127]));

        let order = [0, 1, 2, 3];
        let biases = [0; 8];
        let unsat =
            load_nrw_layer::<4, 8, 8, 8>(&biases, &patterned_weights::<4, 8, 8>(0, true), &order);
        assert!(unsat.is_unsaturated());

        let sat =
            load_nrw_layer::<4, 8, 8, 8>(&biases, &patterned_weights::<4, 8, 8>(1, false), &order);
        assert!(!sat.is_unsaturated());
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn avx512_16_and_32_register_kernels_match_reference() {
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx512bw,avx512vnni")]
        unsafe fn run_16_vnni<const I: usize, const PI: usize>(
            layer: &LinearLayer<I, 16, PI, 16>,
            input: &Align64<[u8; PI]>,
        ) -> [i32; 16] {
            let mut out = Align64([0i32; 16]);
            unsafe {
                _mm512_store_si512(
                    out.as_mut_ptr().cast::<__m512i>(),
                    layer.forward_avx512_16_regs::<true, false>(input),
                );
            }
            out.0
        }

        #[target_feature(enable = "avx512bw,avx512vnni")]
        unsafe fn run_32_vnni<const I: usize, const PI: usize>(
            layer: &LinearLayer<I, 32, PI, 32>,
            input: &Align64<[u8; PI]>,
        ) -> [i32; 32] {
            let mut out = Align64([0i32; 32]);
            unsafe {
                let (v0, v1) = layer.forward_avx512_32_regs::<true, false>(input);
                let ptr = out.as_mut_ptr().cast::<__m512i>();
                _mm512_store_si512(ptr, v0);
                _mm512_store_si512(ptr.add(1), v1);
            }
            out.0
        }

        fn check_16<const I: usize, const PI: usize>() {
            let has_vnni = std::arch::is_x86_feature_detected!("avx512vnni");
            for seed in 0..6 {
                let biases = patterned_biases::<16>(seed);
                let order = rotated_order::<I>(seed);
                let raw = patterned_weights::<I, 16, PI>(seed, false);
                let layer = load_nrw_layer::<I, 16, PI, 16>(&biases, &raw, &order);
                let input = patterned_input::<I, PI>(seed);
                let expected = reference_forward(&biases, &raw, &order, &input.0);

                let mut out = Align64([0i32; 16]);
                unsafe {
                    _mm512_store_si512(
                        out.as_mut_ptr().cast::<__m512i>(),
                        layer.forward_avx512_16_regs::<false, false>(&input),
                    );
                }
                assert_eq!(out.0, expected, "avx512_16 no_vnni I={I} seed={seed}");

                if has_vnni {
                    assert_eq!(
                        unsafe { run_16_vnni(&layer, &input) },
                        expected,
                        "avx512_16 vnni I={I} seed={seed}"
                    );
                }
            }

            let biases = patterned_biases::<16>(0);
            let identity: [usize; I] = std::array::from_fn(|i| i);
            let raw = patterned_weights::<I, 16, PI>(0, true);
            let layer = load_nrw_layer::<I, 16, PI, 16>(&biases, &raw, &identity);
            assert!(layer.is_unsaturated());
            let input = Align64([u8::MAX; PI]);
            let expected = reference_forward(&biases, &raw, &identity, &input.0);

            let mut out = Align64([0i32; 16]);
            unsafe {
                _mm512_store_si512(
                    out.as_mut_ptr().cast::<__m512i>(),
                    layer.forward_avx512_16_regs::<false, true>(&input),
                );
            }
            assert_eq!(out.0, expected, "avx512_16 unsaturated I={I}");
        }

        fn check_32<const I: usize, const PI: usize>() {
            let has_vnni = std::arch::is_x86_feature_detected!("avx512vnni");
            for seed in 0..6 {
                let biases = patterned_biases::<32>(seed);
                let order = rotated_order::<I>(seed);
                let raw = patterned_weights::<I, 32, PI>(seed, false);
                let layer = load_nrw_layer::<I, 32, PI, 32>(&biases, &raw, &order);
                let input = patterned_input::<I, PI>(seed);
                let expected = reference_forward(&biases, &raw, &order, &input.0);

                let mut out = Align64([0i32; 32]);
                unsafe {
                    let (v0, v1) = layer.forward_avx512_32_regs::<false, false>(&input);
                    let ptr = out.as_mut_ptr().cast::<__m512i>();
                    _mm512_store_si512(ptr, v0);
                    _mm512_store_si512(ptr.add(1), v1);
                }
                assert_eq!(out.0, expected, "avx512_32 no_vnni I={I} seed={seed}");

                if has_vnni {
                    assert_eq!(
                        unsafe { run_32_vnni(&layer, &input) },
                        expected,
                        "avx512_32 vnni I={I} seed={seed}"
                    );
                }
            }

            let biases = patterned_biases::<32>(1);
            let identity: [usize; I] = std::array::from_fn(|i| i);
            let raw = patterned_weights::<I, 32, PI>(1, true);
            let layer = load_nrw_layer::<I, 32, PI, 32>(&biases, &raw, &identity);
            assert!(layer.is_unsaturated());
            let input = Align64([u8::MAX; PI]);
            let expected = reference_forward(&biases, &raw, &identity, &input.0);

            let mut out = Align64([0i32; 32]);
            unsafe {
                let (v0, v1) = layer.forward_avx512_32_regs::<false, true>(&input);
                let ptr = out.as_mut_ptr().cast::<__m512i>();
                _mm512_store_si512(ptr, v0);
                _mm512_store_si512(ptr.add(1), v1);
            }
            assert_eq!(out.0, expected, "avx512_32 unsaturated I={I}");
        }

        check_16::<64, 64>();
        check_16::<18, 24>(); // exercises `while i < num_chunks` tail
        check_32::<32, 32>();
        check_32::<18, 24>(); // exercises `while i < num_chunks` tail
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_16_and_32_register_kernels_match_reference() {
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2,avxvnni")]
        unsafe fn run_16_vnni<const I: usize, const PI: usize>(
            layer: &LinearLayer<I, 16, PI, 16>,
            input: &Align64<[u8; PI]>,
        ) -> [i32; 16] {
            let mut out = Align64([0i32; 16]);
            unsafe {
                let (v0, v1) = layer.forward_avx2_16_regs::<true, false>(input);
                let ptr = out.as_mut_ptr().cast::<__m256i>();
                _mm256_store_si256(ptr, v0);
                _mm256_store_si256(ptr.add(1), v1);
            }
            out.0
        }

        #[target_feature(enable = "avx2,avxvnni")]
        unsafe fn run_32_vnni<const I: usize, const PI: usize>(
            layer: &LinearLayer<I, 32, PI, 32>,
            input: &Align64<[u8; PI]>,
        ) -> [i32; 32] {
            let mut out = Align64([0i32; 32]);
            unsafe {
                let (v0, v1, v2, v3) = layer.forward_avx2_32_regs::<true, false>(input);
                let ptr = out.as_mut_ptr().cast::<__m256i>();
                _mm256_store_si256(ptr, v0);
                _mm256_store_si256(ptr.add(1), v1);
                _mm256_store_si256(ptr.add(2), v2);
                _mm256_store_si256(ptr.add(3), v3);
            }
            out.0
        }

        fn check_16<const I: usize, const PI: usize>() {
            let has_vnni = std::arch::is_x86_feature_detected!("avxvnni");
            for seed in 0..6 {
                let biases = patterned_biases::<16>(seed);
                let order = rotated_order::<I>(seed);
                let raw = patterned_weights::<I, 16, PI>(seed, false);
                let layer = load_nrw_layer::<I, 16, PI, 16>(&biases, &raw, &order);
                let input = patterned_input::<I, PI>(seed);
                let expected = reference_forward(&biases, &raw, &order, &input.0);

                let mut out = Align64([0i32; 16]);
                unsafe {
                    let (v0, v1) = layer.forward_avx2_16_regs::<false, false>(&input);
                    let ptr = out.as_mut_ptr().cast::<__m256i>();
                    _mm256_store_si256(ptr, v0);
                    _mm256_store_si256(ptr.add(1), v1);
                }
                assert_eq!(out.0, expected, "avx2_16 no_vnni I={I} seed={seed}");

                if has_vnni {
                    assert_eq!(
                        unsafe { run_16_vnni(&layer, &input) },
                        expected,
                        "avx2_16 vnni I={I} seed={seed}"
                    );
                }
            }

            let biases = patterned_biases::<16>(0);
            let identity: [usize; I] = std::array::from_fn(|i| i);
            let raw = patterned_weights::<I, 16, PI>(0, true);
            let layer = load_nrw_layer::<I, 16, PI, 16>(&biases, &raw, &identity);
            assert!(layer.is_unsaturated());
            let input = Align64([u8::MAX; PI]);
            let expected = reference_forward(&biases, &raw, &identity, &input.0);

            let mut out = Align64([0i32; 16]);
            unsafe {
                let (v0, v1) = layer.forward_avx2_16_regs::<false, true>(&input);
                let ptr = out.as_mut_ptr().cast::<__m256i>();
                _mm256_store_si256(ptr, v0);
                _mm256_store_si256(ptr.add(1), v1);
            }
            assert_eq!(out.0, expected, "avx2_16 unsaturated I={I}");
        }

        fn check_32<const I: usize, const PI: usize>() {
            let has_vnni = std::arch::is_x86_feature_detected!("avxvnni");
            for seed in 0..6 {
                let biases = patterned_biases::<32>(seed);
                let order = rotated_order::<I>(seed);
                let raw = patterned_weights::<I, 32, PI>(seed, false);
                let layer = load_nrw_layer::<I, 32, PI, 32>(&biases, &raw, &order);
                let input = patterned_input::<I, PI>(seed);
                let expected = reference_forward(&biases, &raw, &order, &input.0);

                let mut out = Align64([0i32; 32]);
                unsafe {
                    let (v0, v1, v2, v3) = layer.forward_avx2_32_regs::<false, false>(&input);
                    let ptr = out.as_mut_ptr().cast::<__m256i>();
                    _mm256_store_si256(ptr, v0);
                    _mm256_store_si256(ptr.add(1), v1);
                    _mm256_store_si256(ptr.add(2), v2);
                    _mm256_store_si256(ptr.add(3), v3);
                }
                assert_eq!(out.0, expected, "avx2_32 no_vnni I={I} seed={seed}");

                if has_vnni {
                    assert_eq!(
                        unsafe { run_32_vnni(&layer, &input) },
                        expected,
                        "avx2_32 vnni I={I} seed={seed}"
                    );
                }
            }

            let biases = patterned_biases::<32>(1);
            let identity: [usize; I] = std::array::from_fn(|i| i);
            let raw = patterned_weights::<I, 32, PI>(1, true);
            let layer = load_nrw_layer::<I, 32, PI, 32>(&biases, &raw, &identity);
            assert!(layer.is_unsaturated());
            let input = Align64([u8::MAX; PI]);
            let expected = reference_forward(&biases, &raw, &identity, &input.0);

            let mut out = Align64([0i32; 32]);
            unsafe {
                let (v0, v1, v2, v3) = layer.forward_avx2_32_regs::<false, true>(&input);
                let ptr = out.as_mut_ptr().cast::<__m256i>();
                _mm256_store_si256(ptr, v0);
                _mm256_store_si256(ptr.add(1), v1);
                _mm256_store_si256(ptr.add(2), v2);
                _mm256_store_si256(ptr.add(3), v3);
            }
            assert_eq!(out.0, expected, "avx2_32 unsaturated I={I}");
        }

        check_16::<64, 64>();
        check_16::<18, 24>(); // exercises `while i < num_chunks` tail
        check_32::<32, 32>();
        check_32::<18, 24>(); // `num_chunks = 5`, exercises `if i < num_chunks` tail
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_16_and_32_register_kernels_match_reference() {
        use std::arch::aarch64::*;

        unsafe fn store_regs<const N: usize, const REGS: usize>(
            regs: [int32x4_t; REGS],
        ) -> [i32; N] {
            const { assert!(N == REGS * 4) };
            let mut out = [0i32; N];
            unsafe {
                for (i, reg) in regs.into_iter().enumerate() {
                    vst1q_s32(out.as_mut_ptr().add(i * 4), reg);
                }
            }
            out
        }

        let has_i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

        for seed in 0..6 {
            let biases16 = patterned_biases::<16>(seed);
            let order64 = rotated_order::<64>(seed);
            let raw16 = patterned_weights::<64, 16, 64>(seed, false);
            let l1 = load_nrw_layer::<64, 16, 64, 16>(&biases16, &raw16, &order64);
            let in64 = patterned_input::<64, 64>(seed);
            let expected16 = reference_forward(&biases16, &raw16, &order64, &in64.0);

            unsafe {
                let ptr = in64.as_ptr();
                let regs64 = [
                    vld1q_u8(ptr),
                    vld1q_u8(ptr.add(16)),
                    vld1q_u8(ptr.add(32)),
                    vld1q_u8(ptr.add(48)),
                ];
                if has_i8mm {
                    let actual = store_regs::<16, 4>(l1.forward_neon_i8mm_16_regs(
                        regs64,
                        l1.weights_ptr(),
                        l1.biases_ptr(),
                    ));
                    assert_eq!(actual, expected16, "neon_i8mm_16 seed={seed}");
                }
                if has_dotprod {
                    let actual = store_regs::<16, 4>(l1.forward_neon_dotprod_16_regs(
                        regs64,
                        l1.weights_ptr(),
                        l1.biases_sdot_ptr(),
                    ));
                    assert_eq!(actual, expected16, "neon_dotprod_16 seed={seed}");
                }
                let actual = store_regs::<16, 4>(l1.forward_neon_base_16_regs(regs64));
                assert_eq!(actual, expected16, "neon_base_16 seed={seed}");
            }

            let biases32 = patterned_biases::<32>(seed);
            let order32 = rotated_order::<32>(seed);
            let raw32 = patterned_weights::<32, 32, 32>(seed, false);
            let l2 = load_nrw_layer::<32, 32, 32, 32>(&biases32, &raw32, &order32);
            let in32 = patterned_input::<32, 32>(seed);
            let expected32 = reference_forward(&biases32, &raw32, &order32, &in32.0);

            unsafe {
                let ptr = in32.as_ptr();
                let (r0, r1) = (vld1q_u8(ptr), vld1q_u8(ptr.add(16)));
                if has_i8mm {
                    let actual =
                        store_regs::<32, 8>(l2.forward_neon_i8mm_32_regs(r0, r1, l2.biases_ptr()));
                    assert_eq!(actual, expected32, "neon_i8mm_32 seed={seed}");
                }
                if has_dotprod {
                    let actual = store_regs::<32, 8>(l2.forward_neon_dotprod_32_regs(
                        r0,
                        r1,
                        l2.biases_sdot_ptr(),
                    ));
                    assert_eq!(actual, expected32, "neon_dotprod_32 seed={seed}");
                }
                let actual = store_regs::<32, 8>(l2.forward_neon_base_32_regs(r0, r1));
                assert_eq!(actual, expected32, "neon_base_32 seed={seed}");
            }
        }
    }

    #[test]
    fn scalar_forward_matches_reference_across_padding_tails_and_i32_wrapping() {
        fn check<const I: usize, const O: usize, const PI: usize, const PO: usize>() {
            for seed in 0..6 {
                let biases = patterned_biases::<O>(seed);
                let order = rotated_order::<I>(seed);
                let raw = patterned_weights::<I, O, PI>(seed, false);
                let layer = load_nrw_layer::<I, O, PI, PO>(&biases, &raw, &order);
                let input = patterned_input::<I, PI>(seed);
                let expected = reference_forward(&biases, &raw, &order, &input.0);

                let mut output = Align64([0x5555_5555; PO]);
                layer.forward(&input, &mut output);

                assert_eq!(&output[..O], &expected, "shape {I}x{O} seed={seed}");
                assert_eq!(&output[O..PO], &vec![0x5555_5555; PO - O]);
            }
        }

        check::<64, 16, 64, 16>();
        check::<32, 32, 32, 32>();
        check::<5, 3, 8, 8>(); // partial 4-byte chunk + input and output padding

        // Explicit `i32::MAX + 1 -> i32::MIN` wrap check.
        let layer = load_nrw_layer::<1, 1, 4, 4>(&[i32::MAX], &[1, 127, -128, 64], &[0]);
        let mut output = Align64([77; 4]);
        layer.forward(&Align64([1, 255, 255, 255]), &mut output);
        assert_eq!(output.0, [i32::MIN, 77, 77, 77]);
    }
}
