//! Output layer with 16-bit weights for neural network evaluation.
//!
//! v7.0.0 large network passes `cat([a1 (32), a2 (64), l1_input (64)])` (160 `u8` activations)
//! into a single linear output neuron with `i16` weights and `i32` bias.

use std::io;

use crate::eval::nrw1::NrwReader;
use crate::util::align::Align64;

/// Output layer with 16-bit weights for computing a single scalar output.
#[repr(C)]
pub struct OutputLayer<const INPUT_DIMS: usize> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    weights_lo: Align64<[u8; INPUT_DIMS]>,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    weights_hi: Align64<[i8; INPUT_DIMS]>,
    bias: i32,
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
    ))]
    bias_sdot: i32,
    #[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "dotprod"))))]
    weights: Align64<[i16; INPUT_DIMS]>,
}

impl<const INPUT_DIMS: usize> OutputLayer<INPUT_DIMS> {
    /// Loads the output layer from an NRW1 stream (`i32[1]` bias, `i16[INPUT_DIMS]` weights).
    pub fn load(reader: &mut NrwReader<'_>) -> io::Result<Self> {
        let mut bias = [0i32; 1];
        reader.read_i32_slice(&mut bias)?;

        let mut weights = Align64([0i16; INPUT_DIMS]);
        reader.read_rice_i16(&mut weights.0)?;

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let (weights_lo, weights_hi) = {
            let mut lo = Align64([0u8; INPUT_DIMS]);
            let mut hi = Align64([0i8; INPUT_DIMS]);
            for i in 0..INPUT_DIMS {
                lo.0[i] = weights.0[i] as u8;
                hi.0[i] = (weights.0[i] >> 8) as i8;
            }
            (lo, hi)
        };

        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
        ))]
        let bias_sdot = {
            let sum_hi = weights_hi
                .0
                .iter()
                .fold(0i32, |acc, &w| acc.wrapping_add(i32::from(w)));
            bias[0].wrapping_add(sum_hi.wrapping_mul(32_768))
        };

        Ok(Self {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            weights_lo,
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            weights_hi,
            bias: bias[0],
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
            ))]
            bias_sdot,
            #[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "dotprod"))))]
            weights,
        })
    }

    /// Reorders the `order.len()` weights starting at `offset` so that index
    /// `offset + i` holds the weight previously at `offset + order[i]`.
    pub(super) fn permute_weights_range(&mut self, offset: usize, order: &[usize]) {
        #[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "dotprod"))))]
        {
            let permuted: Vec<i16> = order
                .iter()
                .map(|&src| self.weights[offset + src])
                .collect();
            self.weights[offset..offset + order.len()].copy_from_slice(&permuted);
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            let permuted_lo: Vec<u8> = order
                .iter()
                .map(|&src| self.weights_lo[offset + src])
                .collect();
            let permuted_hi: Vec<i8> = order
                .iter()
                .map(|&src| self.weights_hi[offset + src])
                .collect();
            self.weights_lo[offset..offset + order.len()].copy_from_slice(&permuted_lo);
            self.weights_hi[offset..offset + order.len()].copy_from_slice(&permuted_hi);
        }
    }

    /// Computes the fused AVX-512 output dot product over `a1` (32 `u8` in a YMM),
    /// `a2_sqr`, `a2_relu` (32 `i16` each in ZMMs), and `l1_input` (64 `u8`).
    ///
    /// # Safety
    ///
    /// `avx512bw` must be available, and when `USE_VNNI` is `true`, `avx512vnni`
    /// must also be available.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(super) unsafe fn forward_avx512_with_regs<const USE_VNNI: bool>(
        &self,
        a1: std::arch::x86_64::__m256i,
        a2_sqr: std::arch::x86_64::__m512i,
        a2_relu: std::arch::x86_64::__m512i,
        l1_input: &Align64<[u8; 64]>,
    ) -> i32 {
        use crate::eval::util::mm512_dpwssd_epi32;
        use std::arch::x86_64::*;

        const { assert!(INPUT_DIMS == 160) };

        unsafe {
            let w_ptr = self.weights.0.as_ptr().cast::<__m512i>();
            let in_ptr = l1_input.0.as_ptr().cast::<__m256i>();
            let a1_i16 = _mm512_cvtepu8_epi16(a1);
            let in0_i16 = _mm512_cvtepu8_epi16(_mm256_load_si256(in_ptr));
            let in1_i16 = _mm512_cvtepu8_epi16(_mm256_load_si256(in_ptr.add(1)));

            let p0 = _mm512_madd_epi16(a1_i16, _mm512_load_si512(w_ptr));
            let p1 = _mm512_madd_epi16(a2_sqr, _mm512_load_si512(w_ptr.add(1)));
            let p2 = _mm512_madd_epi16(a2_relu, _mm512_load_si512(w_ptr.add(2)));
            let p0 = mm512_dpwssd_epi32::<USE_VNNI>(p0, in0_i16, _mm512_load_si512(w_ptr.add(3)));
            let p1 = mm512_dpwssd_epi32::<USE_VNNI>(p1, in1_i16, _mm512_load_si512(w_ptr.add(4)));
            let total = _mm512_add_epi32(_mm512_add_epi32(p0, p1), p2);
            self.bias.wrapping_add(_mm512_reduce_add_epi32(total))
        }
    }

    /// Computes the fused AVX2 output dot product over `a1` (32 `u8` in a YMM),
    /// `a2_sqr0..1`, `a2_relu0..1` (16 `i16` each in YMMs), and `l1_input` (64 `u8`).
    ///
    /// # Safety
    ///
    /// `avx2` must be available, and when `USE_VNNI` is `true`, `avxvnni` must
    /// also be available.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        any(test, not(target_feature = "avx512bw"))
    ))]
    #[inline(always)]
    pub(super) unsafe fn forward_avx2_with_regs<const USE_VNNI: bool>(
        &self,
        a1: std::arch::x86_64::__m256i,
        a2_sqr0: std::arch::x86_64::__m256i,
        a2_sqr1: std::arch::x86_64::__m256i,
        a2_relu0: std::arch::x86_64::__m256i,
        a2_relu1: std::arch::x86_64::__m256i,
        l1_input: &Align64<[u8; 64]>,
    ) -> i32 {
        use crate::eval::util::{m256_hadd, mm256_dpwssd_epi32};
        use std::arch::x86_64::*;

        const { assert!(INPUT_DIMS == 160) };

        unsafe {
            let w_ptr = self.weights.0.as_ptr().cast::<__m256i>();
            let in_ptr = l1_input.0.as_ptr().cast::<__m128i>();
            let a1_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(a1));
            let a1_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(a1));

            let p0 = _mm256_madd_epi16(a1_lo, _mm256_load_si256(w_ptr));
            let p1 = _mm256_madd_epi16(a1_hi, _mm256_load_si256(w_ptr.add(1)));
            let p0 = mm256_dpwssd_epi32::<USE_VNNI>(p0, a2_sqr0, _mm256_load_si256(w_ptr.add(2)));
            let p1 = mm256_dpwssd_epi32::<USE_VNNI>(p1, a2_sqr1, _mm256_load_si256(w_ptr.add(3)));
            let p0 = mm256_dpwssd_epi32::<USE_VNNI>(p0, a2_relu0, _mm256_load_si256(w_ptr.add(4)));
            let p1 = mm256_dpwssd_epi32::<USE_VNNI>(p1, a2_relu1, _mm256_load_si256(w_ptr.add(5)));
            let p0 = mm256_dpwssd_epi32::<USE_VNNI>(
                p0,
                _mm256_cvtepu8_epi16(_mm_load_si128(in_ptr)),
                _mm256_load_si256(w_ptr.add(6)),
            );
            let p1 = mm256_dpwssd_epi32::<USE_VNNI>(
                p1,
                _mm256_cvtepu8_epi16(_mm_load_si128(in_ptr.add(1))),
                _mm256_load_si256(w_ptr.add(7)),
            );
            let p0 = mm256_dpwssd_epi32::<USE_VNNI>(
                p0,
                _mm256_cvtepu8_epi16(_mm_load_si128(in_ptr.add(2))),
                _mm256_load_si256(w_ptr.add(8)),
            );
            let p1 = mm256_dpwssd_epi32::<USE_VNNI>(
                p1,
                _mm256_cvtepu8_epi16(_mm_load_si128(in_ptr.add(3))),
                _mm256_load_si256(w_ptr.add(9)),
            );
            self.bias.wrapping_add(m256_hadd(_mm256_add_epi32(p0, p1)))
        }
    }

    /// Computes the fused NEON+I8MM output dot product over 160 `u8` activations held
    /// in 10 `uint8x16_t` registers (`a1[2]`, `a2[4]`, `l1_input[4]`).
    ///
    /// Splits each `i16` weight into `w_lo: u8` + `256 * w_hi: i8` at load time so
    /// the dot product reduces to 10 `UDOT` + 10 `USDOT` instructions with zero
    /// widening.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    pub(super) fn forward_neon_i8mm_with_regs(
        &self,
        a1: [std::arch::aarch64::uint8x16_t; 2],
        a2: [std::arch::aarch64::uint8x16_t; 4],
        l1_input: [std::arch::aarch64::uint8x16_t; 4],
    ) -> i32 {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 160) };

        unsafe {
            let lo_ptr = self.weights_lo.0.as_ptr();
            let hi_ptr = self.weights_hi.0.as_ptr();

            // Accumulate already-ready skip inputs (`l1_input` and `a1`) first so
            // out-of-order execution overlaps them with `L2`/`A2`, then consume
            // `a2[2..4]` (`a2_relu`, ready ahead of `a2_sqr`) and finally `a2[0..2]`.
            let wlo_in = vld1q_u8_x4(lo_ptr.add(96));
            let whi_in = vld1q_s8_x4(hi_ptr.add(96));
            let mut acc_lo0 = vdotq_u32(vdupq_n_u32(0), l1_input[0], wlo_in.0);
            let mut acc_lo1 = vdotq_u32(vdupq_n_u32(0), l1_input[1], wlo_in.1);
            let mut acc_hi0 = vusdotq_s32(vdupq_n_s32(0), l1_input[0], whi_in.0);
            let mut acc_hi1 = vusdotq_s32(vdupq_n_s32(0), l1_input[1], whi_in.1);

            acc_lo0 = vdotq_u32(acc_lo0, l1_input[2], wlo_in.2);
            acc_lo1 = vdotq_u32(acc_lo1, l1_input[3], wlo_in.3);
            acc_hi0 = vusdotq_s32(acc_hi0, l1_input[2], whi_in.2);
            acc_hi1 = vusdotq_s32(acc_hi1, l1_input[3], whi_in.3);

            let wlo_a1 = vld1q_u8_x2(lo_ptr);
            let whi_a1 = vld1q_s8_x2(hi_ptr);
            acc_lo0 = vdotq_u32(acc_lo0, a1[0], wlo_a1.0);
            acc_lo1 = vdotq_u32(acc_lo1, a1[1], wlo_a1.1);
            acc_hi0 = vusdotq_s32(acc_hi0, a1[0], whi_a1.0);
            acc_hi1 = vusdotq_s32(acc_hi1, a1[1], whi_a1.1);

            let wlo_a2 = vld1q_u8_x4(lo_ptr.add(32));
            let whi_a2 = vld1q_s8_x4(hi_ptr.add(32));
            acc_lo0 = vdotq_u32(acc_lo0, a2[2], wlo_a2.2);
            acc_lo1 = vdotq_u32(acc_lo1, a2[3], wlo_a2.3);
            acc_hi0 = vusdotq_s32(acc_hi0, a2[2], whi_a2.2);
            acc_hi1 = vusdotq_s32(acc_hi1, a2[3], whi_a2.3);

            acc_lo0 = vdotq_u32(acc_lo0, a2[0], wlo_a2.0);
            acc_lo1 = vdotq_u32(acc_lo1, a2[1], wlo_a2.1);
            acc_hi0 = vusdotq_s32(acc_hi0, a2[0], whi_a2.0);
            acc_hi1 = vusdotq_s32(acc_hi1, a2[1], whi_a2.1);

            let sum_lo = vaddvq_u32(vaddq_u32(acc_lo0, acc_lo1)) as i32;
            let sum_hi = vaddvq_s32(vaddq_s32(acc_hi0, acc_hi1));
            self.bias
                .wrapping_add(sum_lo)
                .wrapping_add(sum_hi.wrapping_shl(8))
        }
    }

    /// Computes the fused NEON+DotProd output dot product over 160 `u8` activations
    /// held in 10 `uint8x16_t` registers (`a1[2]`, `a2[4]`, `l1_input[4]`).
    ///
    /// Uses `UDOT` for `w_lo` and signed `SDOT` on `x ^ 0x80` for `w_hi`, folding
    /// the `+128 * 256 * sum(w_hi)` offset into `self.bias_sdot` at load time.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
    ))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    pub(super) fn forward_neon_dotprod_with_regs(
        &self,
        a1: [std::arch::aarch64::uint8x16_t; 2],
        a2: [std::arch::aarch64::uint8x16_t; 4],
        l1_input: [std::arch::aarch64::uint8x16_t; 4],
    ) -> i32 {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 160) };

        unsafe {
            let lo_ptr = self.weights_lo.0.as_ptr();
            let hi_ptr = self.weights_hi.0.as_ptr();
            let sign_bit = vdupq_n_u8(0x80);

            macro_rules! s8_of {
                ($x:expr) => {
                    vreinterpretq_s8_u8(veorq_u8($x, sign_bit))
                };
            }

            let wlo_in = vld1q_u8_x4(lo_ptr.add(96));
            let whi_in = vld1q_s8_x4(hi_ptr.add(96));
            let mut acc_lo0 = vdotq_u32(vdupq_n_u32(0), l1_input[0], wlo_in.0);
            let mut acc_lo1 = vdotq_u32(vdupq_n_u32(0), l1_input[1], wlo_in.1);
            let mut acc_hi0 = vdotq_s32(vdupq_n_s32(0), s8_of!(l1_input[0]), whi_in.0);
            let mut acc_hi1 = vdotq_s32(vdupq_n_s32(0), s8_of!(l1_input[1]), whi_in.1);

            acc_lo0 = vdotq_u32(acc_lo0, l1_input[2], wlo_in.2);
            acc_lo1 = vdotq_u32(acc_lo1, l1_input[3], wlo_in.3);
            acc_hi0 = vdotq_s32(acc_hi0, s8_of!(l1_input[2]), whi_in.2);
            acc_hi1 = vdotq_s32(acc_hi1, s8_of!(l1_input[3]), whi_in.3);

            let wlo_a1 = vld1q_u8_x2(lo_ptr);
            let whi_a1 = vld1q_s8_x2(hi_ptr);
            acc_lo0 = vdotq_u32(acc_lo0, a1[0], wlo_a1.0);
            acc_lo1 = vdotq_u32(acc_lo1, a1[1], wlo_a1.1);
            acc_hi0 = vdotq_s32(acc_hi0, s8_of!(a1[0]), whi_a1.0);
            acc_hi1 = vdotq_s32(acc_hi1, s8_of!(a1[1]), whi_a1.1);

            let wlo_a2 = vld1q_u8_x4(lo_ptr.add(32));
            let whi_a2 = vld1q_s8_x4(hi_ptr.add(32));
            acc_lo0 = vdotq_u32(acc_lo0, a2[2], wlo_a2.2);
            acc_lo1 = vdotq_u32(acc_lo1, a2[3], wlo_a2.3);
            acc_hi0 = vdotq_s32(acc_hi0, s8_of!(a2[2]), whi_a2.2);
            acc_hi1 = vdotq_s32(acc_hi1, s8_of!(a2[3]), whi_a2.3);

            acc_lo0 = vdotq_u32(acc_lo0, a2[0], wlo_a2.0);
            acc_lo1 = vdotq_u32(acc_lo1, a2[1], wlo_a2.1);
            acc_hi0 = vdotq_s32(acc_hi0, s8_of!(a2[0]), whi_a2.0);
            acc_hi1 = vdotq_s32(acc_hi1, s8_of!(a2[1]), whi_a2.1);

            let sum_lo = vaddvq_u32(vaddq_u32(acc_lo0, acc_lo1)) as i32;
            let sum_hi = vaddvq_s32(vaddq_s32(acc_hi0, acc_hi1));
            self.bias_sdot
                .wrapping_add(sum_lo)
                .wrapping_add(sum_hi.wrapping_shl(8))
        }
    }

    /// Computes the fused base-NEON output dot product (no `dotprod` / `i8mm`) over 160
    /// `u8` activations held in 10 `uint8x16_t` registers using `vmovl_u8` + `vmlal_s16`.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(target_feature = "dotprod"))
    ))]
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn forward_neon_base_with_regs(
        &self,
        a1: [std::arch::aarch64::uint8x16_t; 2],
        a2: [std::arch::aarch64::uint8x16_t; 4],
        l1_input: [std::arch::aarch64::uint8x16_t; 4],
    ) -> i32 {
        use std::arch::aarch64::*;

        const { assert!(INPUT_DIMS == 160) };

        unsafe {
            let w_ptr = self.weights.0.as_ptr();
            let xs = [
                a1[0],
                a1[1],
                a2[0],
                a2[1],
                a2[2],
                a2[3],
                l1_input[0],
                l1_input[1],
                l1_input[2],
                l1_input[3],
            ];

            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            let mut acc2 = vdupq_n_s32(0);
            let mut acc3 = vdupq_n_s32(0);

            for (i, &x) in xs.iter().enumerate() {
                let x_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(x)));
                let x_hi = vreinterpretq_s16_u16(vmovl_high_u8(x));
                let w_lo = vld1q_s16(w_ptr.add(i * 16));
                let w_hi = vld1q_s16(w_ptr.add(i * 16 + 8));
                acc0 = vmlal_s16(acc0, vget_low_s16(x_lo), vget_low_s16(w_lo));
                acc1 = vmlal_high_s16(acc1, x_lo, w_lo);
                acc2 = vmlal_s16(acc2, vget_low_s16(x_hi), vget_low_s16(w_hi));
                acc3 = vmlal_high_s16(acc3, x_hi, w_hi);
            }

            let total = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
            self.bias.wrapping_add(vaddvq_s32(total))
        }
    }

    /// Computes the scalar forward pass over `INPUT_DIMS` `u8` activations.
    #[cfg(any(
        test,
        not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon")
        ))
    ))]
    pub fn forward(&self, input: &Align64<[u8; INPUT_DIMS]>) -> i32 {
        let mut sum = self.bias;
        for (&x, &w) in input.0.iter().zip(self.weights.0.iter()) {
            sum = sum.wrapping_add(i32::from(x) * i32::from(w));
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::nrw1::test_util::NrwWriter;

    fn load_nrw_output<const N: usize>(bias: i32, weights: &[i16; N]) -> OutputLayer<N> {
        let mut w = NrwWriter::new();
        w.write_i32(&[bias]);
        w.write_i16(weights);
        let bytes = w.finish();

        let mut reader = NrwReader::new(&bytes).unwrap();
        let layer = OutputLayer::load(&mut reader).unwrap();
        reader.expect_eof().unwrap();
        layer
    }

    fn reference_output_forward<const N: usize>(
        bias: i32,
        weights: &[i16; N],
        input: &[u8; N],
    ) -> i32 {
        weights.iter().zip(input).fold(bias, |acc, (&w, &x)| {
            acc.wrapping_add(i32::from(x) * i32::from(w))
        })
    }

    fn boundary_case(seed: usize) -> (i32, [i16; 160], Align64<[u8; 160]>) {
        const EDGE_WEIGHTS: [i16; 14] = [
            i16::MIN,
            -32_767,
            -257,
            -256,
            -255,
            -128,
            -1,
            0,
            1,
            127,
            255,
            256,
            257,
            i16::MAX,
        ];
        const EDGE_INPUTS: [u8; 6] = [0, 1, 127, 128, 254, 255];

        let bias = match seed % 5 {
            0 => i32::MAX,
            1 => i32::MIN,
            2 => 0,
            3 => -4_321,
            _ => 123_456,
        };
        let weights: [i16; 160] = std::array::from_fn(|i| match seed {
            0 => i16::MIN,
            1 => i16::MAX,
            2 => EDGE_WEIGHTS[(i + seed) % EDGE_WEIGHTS.len()],
            _ => ((i * 521 + seed * 173) % 65_536) as u16 as i16,
        });
        let input: Align64<[u8; 160]> = Align64(std::array::from_fn(|i| match seed {
            0 | 1 => u8::MAX,
            2 => EDGE_INPUTS[(i * 3 + seed) % EDGE_INPUTS.len()],
            _ => ((i * 53 + seed * 29 + 7) & 0xff) as u8,
        }));
        (bias, weights, input)
    }

    fn permuted_160_case(seed: usize) -> (OutputLayer<160>, Align64<[u8; 160]>, i32) {
        let (bias, raw_weights, input) = boundary_case(seed);
        let a1_order: [usize; 32] = std::array::from_fn(|i| (31 - i + seed) % 32);
        let a2_order: [usize; 64] = std::array::from_fn(|i| (63 - i + seed * 3) % 64);

        let mut layer = load_nrw_output(bias, &raw_weights);
        layer.permute_weights_range(0, &a1_order);
        layer.permute_weights_range(32, &a2_order);

        let mut logical_weights = raw_weights;
        for (i, &src) in a1_order.iter().enumerate() {
            logical_weights[i] = raw_weights[src];
        }
        for (i, &src) in a2_order.iter().enumerate() {
            logical_weights[32 + i] = raw_weights[32 + src];
        }

        let expected = reference_output_forward(bias, &logical_weights, &input.0);
        (layer, input, expected)
    }

    #[test]
    fn load_and_permute_weights_range_reorder_only_target_slices_and_reject_truncation() {
        for seed in 0..6 {
            let (layer, input, expected) = permuted_160_case(seed);
            assert_eq!(layer.forward(&input), expected, "seed={seed}");
        }

        let weights: [i16; 8] = [-32_768, -256, -1, 0, 1, 255, 256, 32_767];
        let mut w = NrwWriter::new();
        w.write_i32(&[-99]);
        w.write_i16(&weights);
        let valid = w.finish();

        // Truncated inside the 4-byte `i32` bias (after the 8-byte NRW1 header).
        let mut short_bias = NrwReader::new(&valid[..10]).unwrap();
        assert_eq!(
            OutputLayer::<8>::load(&mut short_bias)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );

        // Truncated inside the Rice-coded `i16` weights.
        let mut short_weights = NrwReader::new(&valid[..valid.len() - 1]).unwrap();
        assert_eq!(
            OutputLayer::<8>::load(&mut short_weights)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn avx512_output_kernel_matches_reference() {
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx512bw,avx512vnni")]
        unsafe fn run_vnni(
            layer: &OutputLayer<160>,
            a1: __m256i,
            a2_sqr: __m512i,
            a2_relu: __m512i,
            l1_input: &Align64<[u8; 64]>,
        ) -> i32 {
            unsafe { layer.forward_avx512_with_regs::<true>(a1, a2_sqr, a2_relu, l1_input) }
        }

        let has_vnni = std::arch::is_x86_feature_detected!("avx512vnni");
        for seed in 0..8 {
            let (layer, input, expected) = permuted_160_case(seed);
            let a2_sqr_words: Align64<[i16; 32]> =
                Align64(std::array::from_fn(|i| i16::from(input[32 + i])));
            let a2_relu_words: Align64<[i16; 32]> =
                Align64(std::array::from_fn(|i| i16::from(input[64 + i])));
            let l1_input: Align64<[u8; 64]> = Align64(std::array::from_fn(|i| input[96 + i]));

            unsafe {
                let a1 = _mm256_load_si256(input.as_ptr().cast::<__m256i>());
                let a2_sqr = _mm512_load_si512(a2_sqr_words.as_ptr().cast::<__m512i>());
                let a2_relu = _mm512_load_si512(a2_relu_words.as_ptr().cast::<__m512i>());

                assert_eq!(
                    layer.forward_avx512_with_regs::<false>(a1, a2_sqr, a2_relu, &l1_input),
                    expected,
                    "avx512 no_vnni seed={seed}"
                );
                if has_vnni {
                    assert_eq!(
                        run_vnni(&layer, a1, a2_sqr, a2_relu, &l1_input),
                        expected,
                        "avx512 vnni seed={seed}"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_output_kernel_matches_reference() {
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2,avxvnni")]
        unsafe fn run_vnni(
            layer: &OutputLayer<160>,
            a1: __m256i,
            a2_sqr0: __m256i,
            a2_sqr1: __m256i,
            a2_relu0: __m256i,
            a2_relu1: __m256i,
            l1_input: &Align64<[u8; 64]>,
        ) -> i32 {
            unsafe {
                layer.forward_avx2_with_regs::<true>(
                    a1, a2_sqr0, a2_sqr1, a2_relu0, a2_relu1, l1_input,
                )
            }
        }

        let has_vnni = std::arch::is_x86_feature_detected!("avxvnni");
        for seed in 0..8 {
            let (layer, input, expected) = permuted_160_case(seed);
            let a2_words: Align64<[i16; 64]> =
                Align64(std::array::from_fn(|i| i16::from(input[32 + i])));
            let l1_input: Align64<[u8; 64]> = Align64(std::array::from_fn(|i| input[96 + i]));

            unsafe {
                let a1 = _mm256_load_si256(input.as_ptr().cast::<__m256i>());
                let a2_ptr = a2_words.as_ptr().cast::<__m256i>();
                let a2_sqr0 = _mm256_load_si256(a2_ptr);
                let a2_sqr1 = _mm256_load_si256(a2_ptr.add(1));
                let a2_relu0 = _mm256_load_si256(a2_ptr.add(2));
                let a2_relu1 = _mm256_load_si256(a2_ptr.add(3));

                assert_eq!(
                    layer.forward_avx2_with_regs::<false>(
                        a1, a2_sqr0, a2_sqr1, a2_relu0, a2_relu1, &l1_input
                    ),
                    expected,
                    "avx2 no_vnni seed={seed}"
                );
                if has_vnni {
                    assert_eq!(
                        run_vnni(&layer, a1, a2_sqr0, a2_sqr1, a2_relu0, a2_relu1, &l1_input),
                        expected,
                        "avx2 vnni seed={seed}"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_output_kernels_match_reference() {
        use std::arch::aarch64::*;

        let has_i8mm = std::arch::is_aarch64_feature_detected!("i8mm")
            && std::arch::is_aarch64_feature_detected!("dotprod");
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

        for seed in 0..8 {
            let (layer, input, expected) = permuted_160_case(seed);
            unsafe {
                let ptr = input.as_ptr();
                let a1 = [vld1q_u8(ptr), vld1q_u8(ptr.add(16))];
                let a2 = [
                    vld1q_u8(ptr.add(32)),
                    vld1q_u8(ptr.add(48)),
                    vld1q_u8(ptr.add(64)),
                    vld1q_u8(ptr.add(80)),
                ];
                let l1_input = [
                    vld1q_u8(ptr.add(96)),
                    vld1q_u8(ptr.add(112)),
                    vld1q_u8(ptr.add(128)),
                    vld1q_u8(ptr.add(144)),
                ];

                if has_i8mm {
                    assert_eq!(
                        layer.forward_neon_i8mm_with_regs(a1, a2, l1_input),
                        expected,
                        "neon i8mm seed={seed}"
                    );
                }
                if has_dotprod {
                    assert_eq!(
                        layer.forward_neon_dotprod_with_regs(a1, a2, l1_input),
                        expected,
                        "neon dotprod seed={seed}"
                    );
                }
                assert_eq!(
                    layer.forward_neon_base_with_regs(a1, a2, l1_input),
                    expected,
                    "neon base seed={seed}"
                );
            }
        }
    }

    #[test]
    fn scalar_output_forward_wraps_on_i32_overflow() {
        let pos = load_nrw_output(i32::MAX, &[1, 0, 0, 0]);
        assert_eq!(pos.forward(&Align64([1, 0, 0, 0])), i32::MIN);

        let neg = load_nrw_output(i32::MIN, &[-1, 0, 0, 0]);
        assert_eq!(neg.forward(&Align64([1, 0, 0, 0])), i32::MAX);
    }
}
