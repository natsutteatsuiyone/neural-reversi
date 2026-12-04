//! Output layer with 16-bit weights for neural network evaluation.

use std::io::{self, Read};

use byteorder::{LittleEndian, ReadBytesExt};

use crate::util::align::Align64;
#[cfg(target_arch = "aarch64")]
use crate::util::aligned_buffer::AlignedBuffer;

#[cfg(target_arch = "aarch64")]
const NEON_CHUNK: usize = size_of::<std::arch::aarch64::uint8x16_t>();
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const AVX2_CHUNK: usize = size_of::<std::arch::x86_64::__m128i>();
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
const AVX512_CHUNK: usize = size_of::<std::arch::x86_64::__m256i>();

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
type ForwardFn<const SEG0_DIMS: usize, const SEG1_DIMS: usize, const PADDED_INPUT_DIMS: usize> =
    unsafe fn(
        &OutputLayer<SEG0_DIMS, SEG1_DIMS, PADDED_INPUT_DIMS>,
        &Align64<[u8; SEG0_DIMS]>,
        &Align64<[u8; SEG1_DIMS]>,
    ) -> i32;

/// Output layer with 16-bit weights for computing a single scalar output.
pub struct OutputLayer<
    const SEG0_DIMS: usize,
    const SEG1_DIMS: usize,
    const PADDED_INPUT_DIMS: usize,
> {
    /// Bias term for the output neuron.
    bias: i32,
    /// Weight vector aligned for SIMD access.
    weights: Align64<[i16; PADDED_INPUT_DIMS]>,
    /// Weights packed as per-chunk low/high bytes for the AArch64 I8MM path.
    #[cfg(target_arch = "aarch64")]
    i8mm_weights: AlignedBuffer<u8>,
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    forward_fn: ForwardFn<SEG0_DIMS, SEG1_DIMS, PADDED_INPUT_DIMS>,
}

impl<const SEG0_DIMS: usize, const SEG1_DIMS: usize, const PADDED_INPUT_DIMS: usize>
    OutputLayer<SEG0_DIMS, SEG1_DIMS, PADDED_INPUT_DIMS>
{
    /// Loads the output layer from a binary reader.
    pub fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let bias = reader.read_i32::<LittleEndian>()?;

        let mut weights = Align64([0i16; PADDED_INPUT_DIMS]);
        reader.read_i16_into::<LittleEndian>(weights.as_mut_slice())?;

        #[cfg(target_arch = "aarch64")]
        let i8mm_weights = Self::pack_i8mm_weights(&weights);

        #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
        let forward_fn = Self::select_forward_fn();

        Ok(Self {
            bias,
            weights,
            #[cfg(target_arch = "aarch64")]
            i8mm_weights,
            #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
            forward_fn,
        })
    }

    #[cfg(target_arch = "aarch64")]
    fn pack_i8mm_weights(weights: &[i16; PADDED_INPUT_DIMS]) -> AlignedBuffer<u8> {
        const CHUNK: usize = NEON_CHUNK;

        let packed_len = PADDED_INPUT_DIMS.div_ceil(CHUNK) * CHUNK * 2;
        let mut packed = AlignedBuffer::<u8>::from_elem(0, packed_len);
        let mut offset = 0usize;
        while offset < PADDED_INPUT_DIMS {
            let packed_offset = offset * 2;
            let chunk_len = (PADDED_INPUT_DIMS - offset).min(CHUNK);
            for lane in 0..chunk_len {
                let weight = weights[offset + lane];
                packed[packed_offset + lane] = weight as u8;
                packed[packed_offset + CHUNK + lane] = (weight >> 8) as u8;
            }
            offset += CHUNK;
        }

        packed
    }

    /// Reorders the leading `order.len()` weights so that index `i` holds the
    /// weight previously at `order[i]`.
    ///
    /// Absorbs a producer's output permutation into the weights, which keeps
    /// the output dot product plain and positional.
    ///
    /// # Panics
    ///
    /// Panics if `order` is longer than the weight vector or holds an index
    /// outside it.
    pub(super) fn permute_leading_weights(&mut self, order: &[usize]) {
        let permuted: Vec<i16> = order.iter().map(|&src| self.weights[src]).collect();
        self.weights[..order.len()].copy_from_slice(&permuted);

        #[cfg(target_arch = "aarch64")]
        {
            self.i8mm_weights = Self::pack_i8mm_weights(&self.weights);
        }
    }

    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    fn select_forward_fn() -> ForwardFn<SEG0_DIMS, SEG1_DIMS, PADDED_INPUT_DIMS> {
        const CHUNK: usize = cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => AVX512_CHUNK,
            all(target_arch = "x86_64", target_feature = "avx2") => AVX2_CHUNK,
            all(target_arch = "aarch64", target_feature = "neon") => NEON_CHUNK,
            _ => 1,
        };
        let whole_chunks = SEG0_DIMS.is_multiple_of(CHUNK) && SEG1_DIMS.is_multiple_of(CHUNK);
        if !whole_chunks {
            return Self::forward_scalar_wrapper;
        }

        #[cfg(target_arch = "x86_64")]
        {
            cfg_select! {
                target_feature = "avx512bw" => {
                    use std::arch::is_x86_feature_detected;
                    if is_x86_feature_detected!("avx512vnni") {
                        Self::forward_avx512_vnni
                    } else {
                        Self::forward_avx512_no_vnni
                    }
                }
                target_feature = "avx2" => {
                    use std::arch::is_x86_feature_detected;
                    if is_x86_feature_detected!("avxvnni") {
                        Self::forward_avx2_vnni
                    } else {
                        Self::forward_avx2_no_vnni
                    }
                }
                _ => Self::forward_scalar_wrapper,
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            cfg_select! {
                target_feature = "neon" => {
                    use std::arch::is_aarch64_feature_detected;

                    if is_aarch64_feature_detected!("i8mm")
                        && is_aarch64_feature_detected!("dotprod")
                    {
                        Self::forward_neon_i8mm
                    } else {
                        Self::forward_neon
                    }
                }
                _ => Self::forward_scalar_wrapper,
            }
        }

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::forward_scalar_wrapper
        }
    }

    /// Computes the weighted sum of 8-bit inputs with 16-bit weights, plus the bias term.
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    #[inline(always)]
    pub fn forward(&self, seg0: &Align64<[u8; SEG0_DIMS]>, seg1: &Align64<[u8; SEG1_DIMS]>) -> i32 {
        const { assert!(SEG0_DIMS + SEG1_DIMS <= PADDED_INPUT_DIMS) };
        // SAFETY: `select_forward_fn` returns only a kernel whose target features and chunk width fit these segments.
        unsafe { (self.forward_fn)(self, seg0, seg1) }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(super) fn bias(&self) -> i32 {
        self.bias
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(super) fn i8mm_weights_ptr(&self) -> *const u8 {
        self.i8mm_weights.as_ptr()
    }

    /// Computes the forward pass using the scalar fallback.
    ///
    /// # Safety
    ///
    /// This wrapper has no additional safety requirements; it exists only to
    /// match the `unsafe fn` signature of the SIMD forward implementations.
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    unsafe fn forward_scalar_wrapper(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        self.forward_scalar(seg0, seg1)
    }

    /// Computes the forward pass on AVX-512 with VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw,avx512vnni")]
    fn forward_avx512_vnni(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        self.forward_avx512::<true>(seg0, seg1)
    }

    /// Computes the forward pass on AVX-512 without VNNI (emulated via `VPMADDWD` + `VPADDD`).
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    fn forward_avx512_no_vnni(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        self.forward_avx512::<false>(seg0, seg1)
    }

    /// Computes the forward pass on AVX2 with VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(dead_code)]
    fn forward_avx2_vnni(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        self.forward_avx2::<true>(seg0, seg1)
    }

    /// Computes the forward pass on AVX2 without VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    fn forward_avx2_no_vnni(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        self.forward_avx2::<false>(seg0, seg1)
    }

    /// Computes the forward pass on ARM NEON.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    #[inline]
    fn forward_neon(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        use std::arch::aarch64::*;

        const CHUNK: usize = NEON_CHUNK;
        const UNROLL: usize = 2;

        unsafe {
            // Eight independent i32x4 accumulators expose ILP across SIMD issue ports.
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            let mut acc2 = vdupq_n_s32(0);
            let mut acc3 = vdupq_n_s32(0);
            let mut acc4 = vdupq_n_s32(0);
            let mut acc5 = vdupq_n_s32(0);
            let mut acc6 = vdupq_n_s32(0);
            let mut acc7 = vdupq_n_s32(0);

            macro_rules! accumulate_chunk {
                ($input_u8:expr, $w_lo:expr, $w_hi:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
                    let input_u8 = $input_u8;

                    let inp_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(input_u8)));
                    let inp_hi = vreinterpretq_s16_u16(vmovl_high_u8(input_u8));

                    let w_lo = $w_lo;
                    let w_hi = $w_hi;

                    $a0 = vmlal_s16($a0, vget_low_s16(inp_lo), vget_low_s16(w_lo));
                    $a1 = vmlal_high_s16($a1, inp_lo, w_lo);
                    $a2 = vmlal_s16($a2, vget_low_s16(inp_hi), vget_low_s16(w_hi));
                    $a3 = vmlal_high_s16($a3, inp_hi, w_hi);
                }};
            }

            macro_rules! accumulate_segment {
                ($input:expr, $len:expr, $weight_offset:expr) => {{
                    let input = $input;
                    let len: usize = $len;
                    let weight_offset: usize = $weight_offset;
                    debug_assert_eq!(len % CHUNK, 0);

                    let num_chunks = len / CHUNK;
                    let input_ptr = input.as_ptr();
                    let weight_ptr = self.weights.as_ptr().add(weight_offset);
                    let mut chunk_idx = 0usize;

                    while chunk_idx + UNROLL <= num_chunks {
                        let offset = chunk_idx * CHUNK;
                        let input_u8 = vld1q_u8_x2(input_ptr.add(offset));
                        let weights = vld1q_s16_x4(weight_ptr.add(offset));

                        accumulate_chunk!(input_u8.0, weights.0, weights.1, acc0, acc1, acc2, acc3);
                        accumulate_chunk!(input_u8.1, weights.2, weights.3, acc4, acc5, acc6, acc7);

                        chunk_idx += UNROLL;
                    }

                    while chunk_idx < num_chunks {
                        let offset = chunk_idx * CHUNK;
                        let input_u8 = vld1q_u8(input_ptr.add(offset));
                        let weights = vld1q_s16_x2(weight_ptr.add(offset));

                        accumulate_chunk!(input_u8, weights.0, weights.1, acc0, acc1, acc2, acc3);
                        chunk_idx += 1;
                    }
                }};
            }
            accumulate_segment!(seg0, SEG0_DIMS, 0);
            accumulate_segment!(seg1, SEG1_DIMS, SEG0_DIMS);

            acc0 = vaddq_s32(acc0, acc4);
            acc1 = vaddq_s32(acc1, acc5);
            acc2 = vaddq_s32(acc2, acc6);
            acc3 = vaddq_s32(acc3, acc7);

            let sum01 = vaddq_s32(acc0, acc1);
            let sum23 = vaddq_s32(acc2, acc3);
            vaddvq_s32(vaddq_s32(sum01, sum23)).wrapping_add(self.bias)
        }
    }

    /// Computes the forward pass on ARM NEON using I8MM/DotProd instructions.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    fn forward_neon_i8mm(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        use std::arch::aarch64::*;

        const CHUNK: usize = NEON_CHUNK;
        const UNROLL: usize = 4;

        unsafe {
            // `i8mm_weights` stores each i16 chunk as low bytes then signed high
            // bytes: `udot` accumulates the low partial, `usdot` the high. The
            // `high << 8` recombination is deferred to the end
            // (`Σ(h << 8) == (Σ h) << 8`), saving a shift and two adds per chunk.
            let mut acc_lo0 = vdupq_n_u32(0);
            let mut acc_lo1 = vdupq_n_u32(0);
            let mut acc_lo2 = vdupq_n_u32(0);
            let mut acc_lo3 = vdupq_n_u32(0);
            let mut acc_hi0 = vdupq_n_s32(0);
            let mut acc_hi1 = vdupq_n_s32(0);
            let mut acc_hi2 = vdupq_n_s32(0);
            let mut acc_hi3 = vdupq_n_s32(0);

            macro_rules! accumulate_chunk {
                ($input_u8:expr, $weight_low:expr, $weight_high:expr, $acc_lo:ident, $acc_hi:ident) => {{
                    let input_u8 = $input_u8;
                    let weight_low = $weight_low;
                    let weight_high = vreinterpretq_s8_u8($weight_high);

                    $acc_lo = vdotq_u32($acc_lo, input_u8, weight_low);
                    $acc_hi = vusdotq_s32($acc_hi, input_u8, weight_high);
                }};
            }

            macro_rules! accumulate_segment {
                ($input:expr, $len:expr, $weight_offset:expr) => {{
                    let input = $input;
                    let len: usize = $len;
                    let weight_offset: usize = $weight_offset;
                    debug_assert_eq!(len % CHUNK, 0);

                    let num_chunks = len / CHUNK;
                    let input_ptr = input.as_ptr();
                    let weight_ptr = self.i8mm_weights.as_ptr().add(weight_offset * 2);
                    let mut chunk_idx = 0usize;

                    while chunk_idx + UNROLL <= num_chunks {
                        let offset = chunk_idx * CHUNK;
                        let input01_u8 = vld1q_u8_x2(input_ptr.add(offset));
                        let packed01 = vld1q_u8_x4(weight_ptr.add(offset * 2));

                        accumulate_chunk!(input01_u8.0, packed01.0, packed01.1, acc_lo0, acc_hi0);
                        accumulate_chunk!(input01_u8.1, packed01.2, packed01.3, acc_lo1, acc_hi1);

                        let input23_u8 = vld1q_u8_x2(input_ptr.add(offset + CHUNK * 2));
                        let packed23 = vld1q_u8_x4(weight_ptr.add((offset + CHUNK * 2) * 2));

                        accumulate_chunk!(input23_u8.0, packed23.0, packed23.1, acc_lo2, acc_hi2);
                        accumulate_chunk!(input23_u8.1, packed23.2, packed23.3, acc_lo3, acc_hi3);

                        chunk_idx += UNROLL;
                    }

                    while chunk_idx < num_chunks {
                        let offset = chunk_idx * CHUNK;
                        let input_u8 = vld1q_u8(input_ptr.add(offset));
                        let packed = vld1q_u8_x2(weight_ptr.add(offset * 2));

                        accumulate_chunk!(input_u8, packed.0, packed.1, acc_lo0, acc_hi0);
                        chunk_idx += 1;
                    }
                }};
            }
            accumulate_segment!(seg0, SEG0_DIMS, 0);
            accumulate_segment!(seg1, SEG1_DIMS, SEG0_DIMS);

            let lo = vaddq_u32(vaddq_u32(acc_lo0, acc_lo1), vaddq_u32(acc_lo2, acc_lo3));
            let hi = vaddq_s32(vaddq_s32(acc_hi0, acc_hi1), vaddq_s32(acc_hi2, acc_hi3));
            vaddvq_s32(vaddq_s32(vreinterpretq_s32_u32(lo), vshlq_n_s32::<8>(hi)))
                .wrapping_add(self.bias)
        }
    }

    /// Computes the forward pass using the scalar fallback for non-SIMD architectures or testing.
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    fn forward_scalar(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        let mut acc = self.bias;

        let mut weight_offset = 0usize;
        for segment in [&seg0.0[..], &seg1.0[..]] {
            for (i, &value) in segment.iter().enumerate() {
                acc = acc.wrapping_add((value as i32) * (self.weights[weight_offset + i] as i32));
            }
            weight_offset += segment.len();
        }

        acc
    }

    /// Computes the fused AVX-512 forward pass when `seg0` (64 `u16` activations in
    /// `0..=254`) is already in two ZMM registers, skipping `VPACKUSWB`, memory
    /// round-trip, and `VPMOVZXBW`.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(super) fn forward_avx512_with_u16_regs<const USE_VNNI: bool>(
        &self,
        seg0: [std::arch::x86_64::__m512i; 2],
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        use crate::eval::util::mm512_dpwssd_epi32;
        use std::arch::x86_64::*;

        const CHUNK: usize = AVX512_CHUNK;
        const UNROLL: usize = 4;
        debug_assert_eq!(SEG0_DIMS, CHUNK * 2);
        debug_assert_eq!(SEG1_DIMS % CHUNK, 0);
        debug_assert!(SEG1_DIMS / CHUNK >= UNROLL);

        unsafe {
            let seg0_weights = self.weights.as_ptr() as *const __m512i;
            // `u16` inputs in `0..=255` keep each `madd_epi16` pair sum within
            // `±2 * 255 * 32768 < 2^31`, so signed `i32` cannot overflow.
            let mut acc0 = _mm512_madd_epi16(seg0[0], _mm512_load_si512(seg0_weights));
            let mut acc1 = _mm512_madd_epi16(seg0[1], _mm512_load_si512(seg0_weights.add(1)));

            let num_chunks = SEG1_DIMS / CHUNK;
            let input_ptr = seg1.as_ptr() as *const __m256i;
            let seg1_weights = self.weights.as_ptr().add(SEG0_DIMS) as *const __m512i;

            let in0 = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr));
            acc0 = mm512_dpwssd_epi32::<USE_VNNI>(acc0, in0, _mm512_load_si512(seg1_weights));
            let in1 = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr.add(1)));
            acc1 =
                mm512_dpwssd_epi32::<USE_VNNI>(acc1, in1, _mm512_load_si512(seg1_weights.add(1)));
            let in2 = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr.add(2)));
            let mut acc2 = _mm512_madd_epi16(in2, _mm512_load_si512(seg1_weights.add(2)));
            let in3 = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr.add(3)));
            let mut acc3 = _mm512_madd_epi16(in3, _mm512_load_si512(seg1_weights.add(3)));

            let mut chunk_idx = UNROLL;
            while chunk_idx + UNROLL <= num_chunks {
                let in0 = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr.add(chunk_idx)));
                acc0 = mm512_dpwssd_epi32::<USE_VNNI>(
                    acc0,
                    in0,
                    _mm512_load_si512(seg1_weights.add(chunk_idx)),
                );
                let in1 = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr.add(chunk_idx + 1)));
                acc1 = mm512_dpwssd_epi32::<USE_VNNI>(
                    acc1,
                    in1,
                    _mm512_load_si512(seg1_weights.add(chunk_idx + 1)),
                );
                let in2 = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr.add(chunk_idx + 2)));
                acc2 = mm512_dpwssd_epi32::<USE_VNNI>(
                    acc2,
                    in2,
                    _mm512_load_si512(seg1_weights.add(chunk_idx + 2)),
                );
                let in3 = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr.add(chunk_idx + 3)));
                acc3 = mm512_dpwssd_epi32::<USE_VNNI>(
                    acc3,
                    in3,
                    _mm512_load_si512(seg1_weights.add(chunk_idx + 3)),
                );
                chunk_idx += UNROLL;
            }

            while chunk_idx < num_chunks {
                let inp = _mm512_cvtepu8_epi16(_mm256_load_si256(input_ptr.add(chunk_idx)));
                acc0 = mm512_dpwssd_epi32::<USE_VNNI>(
                    acc0,
                    inp,
                    _mm512_load_si512(seg1_weights.add(chunk_idx)),
                );
                chunk_idx += 1;
            }

            acc0 = _mm512_add_epi32(acc0, acc1);
            acc2 = _mm512_add_epi32(acc2, acc3);
            acc0 = _mm512_add_epi32(acc0, acc2);
            _mm512_reduce_add_epi32(acc0).wrapping_add(self.bias)
        }
    }

    /// Computes the forward pass using the AVX-512 implementation.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    #[inline]
    fn forward_avx512<const USE_VNNI: bool>(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        use crate::eval::util::mm512_dpwssd_epi32;
        use std::arch::x86_64::*;

        const CHUNK: usize = AVX512_CHUNK;
        const UNROLL: usize = 4;

        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let mut acc2 = _mm512_setzero_si512();
        let mut acc3 = _mm512_setzero_si512();

        unsafe {
            macro_rules! accumulate_segment {
                ($input:expr, $len:expr, $weight_offset:expr) => {{
                    let input = $input;
                    let len: usize = $len;
                    let weight_offset: usize = $weight_offset;
                    debug_assert_eq!(len % CHUNK, 0);

                    let num_chunks = len / CHUNK;
                    let input_ptr = input.as_ptr() as *const __m256i;
                    let weight_ptr = self.weights.as_ptr().add(weight_offset) as *const __m512i;
                    let mut chunk_idx = 0usize;

                    while chunk_idx + UNROLL <= num_chunks {
                        let input_u8_0 = _mm256_load_si256(input_ptr.add(chunk_idx));
                        let input_low_0 = _mm512_cvtepu8_epi16(input_u8_0);
                        let weight_0 = _mm512_load_si512(weight_ptr.add(chunk_idx));
                        acc0 = mm512_dpwssd_epi32::<USE_VNNI>(acc0, input_low_0, weight_0);

                        let input_u8_1 = _mm256_load_si256(input_ptr.add(chunk_idx + 1));
                        let input_low_1 = _mm512_cvtepu8_epi16(input_u8_1);
                        let weight_1 = _mm512_load_si512(weight_ptr.add(chunk_idx + 1));
                        acc1 = mm512_dpwssd_epi32::<USE_VNNI>(acc1, input_low_1, weight_1);

                        let input_u8_2 = _mm256_load_si256(input_ptr.add(chunk_idx + 2));
                        let input_low_2 = _mm512_cvtepu8_epi16(input_u8_2);
                        let weight_2 = _mm512_load_si512(weight_ptr.add(chunk_idx + 2));
                        acc2 = mm512_dpwssd_epi32::<USE_VNNI>(acc2, input_low_2, weight_2);

                        let input_u8_3 = _mm256_load_si256(input_ptr.add(chunk_idx + 3));
                        let input_low_3 = _mm512_cvtepu8_epi16(input_u8_3);
                        let weight_3 = _mm512_load_si512(weight_ptr.add(chunk_idx + 3));
                        acc3 = mm512_dpwssd_epi32::<USE_VNNI>(acc3, input_low_3, weight_3);

                        chunk_idx += UNROLL;
                    }

                    while chunk_idx < num_chunks {
                        let input_u8 = _mm256_load_si256(input_ptr.add(chunk_idx));
                        let input_i16 = _mm512_cvtepu8_epi16(input_u8);
                        let weight = _mm512_load_si512(weight_ptr.add(chunk_idx));
                        acc0 = mm512_dpwssd_epi32::<USE_VNNI>(acc0, input_i16, weight);

                        chunk_idx += 1;
                    }
                }};
            }
            accumulate_segment!(seg0, SEG0_DIMS, 0);
            accumulate_segment!(seg1, SEG1_DIMS, SEG0_DIMS);
        }

        acc0 = _mm512_add_epi32(acc0, acc1);
        acc2 = _mm512_add_epi32(acc2, acc3);
        acc0 = _mm512_add_epi32(acc0, acc2);

        _mm512_reduce_add_epi32(acc0).wrapping_add(self.bias)
    }

    /// Computes the fused AVX2 forward pass when `seg0` (64 `u16` activations in
    /// `0..=254`) is already in four YMM registers, skipping `VPACKUSWB`, memory
    /// round-trip, and `VPMOVZXBW`.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn forward_avx2_with_u16_regs<const USE_VNNI: bool>(
        &self,
        seg0: [std::arch::x86_64::__m256i; 4],
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        use crate::eval::util::{m256_hadd, mm256_dpwssd_epi32};
        use std::arch::x86_64::*;

        const CHUNK: usize = AVX2_CHUNK;
        const UNROLL: usize = 4;
        debug_assert_eq!(SEG0_DIMS, CHUNK * 4);
        debug_assert_eq!(SEG1_DIMS % CHUNK, 0);

        unsafe {
            let seg0_weights = self.weights.as_ptr() as *const __m256i;
            let mut acc0 = _mm256_madd_epi16(seg0[0], _mm256_load_si256(seg0_weights));
            let mut acc1 = _mm256_madd_epi16(seg0[1], _mm256_load_si256(seg0_weights.add(1)));
            let mut acc2 = _mm256_madd_epi16(seg0[2], _mm256_load_si256(seg0_weights.add(2)));
            let mut acc3 = _mm256_madd_epi16(seg0[3], _mm256_load_si256(seg0_weights.add(3)));

            let num_chunks = SEG1_DIMS / CHUNK;
            let input_ptr = seg1.as_ptr() as *const __m128i;
            let seg1_weights = self.weights.as_ptr().add(SEG0_DIMS) as *const __m256i;
            let mut chunk_idx = 0usize;

            while chunk_idx + UNROLL <= num_chunks {
                let in0 = _mm256_cvtepu8_epi16(_mm_load_si128(input_ptr.add(chunk_idx)));
                acc0 = mm256_dpwssd_epi32::<USE_VNNI>(
                    acc0,
                    in0,
                    _mm256_load_si256(seg1_weights.add(chunk_idx)),
                );
                let in1 = _mm256_cvtepu8_epi16(_mm_load_si128(input_ptr.add(chunk_idx + 1)));
                acc1 = mm256_dpwssd_epi32::<USE_VNNI>(
                    acc1,
                    in1,
                    _mm256_load_si256(seg1_weights.add(chunk_idx + 1)),
                );
                let in2 = _mm256_cvtepu8_epi16(_mm_load_si128(input_ptr.add(chunk_idx + 2)));
                acc2 = mm256_dpwssd_epi32::<USE_VNNI>(
                    acc2,
                    in2,
                    _mm256_load_si256(seg1_weights.add(chunk_idx + 2)),
                );
                let in3 = _mm256_cvtepu8_epi16(_mm_load_si128(input_ptr.add(chunk_idx + 3)));
                acc3 = mm256_dpwssd_epi32::<USE_VNNI>(
                    acc3,
                    in3,
                    _mm256_load_si256(seg1_weights.add(chunk_idx + 3)),
                );
                chunk_idx += UNROLL;
            }

            while chunk_idx < num_chunks {
                let inp = _mm256_cvtepu8_epi16(_mm_load_si128(input_ptr.add(chunk_idx)));
                acc0 = mm256_dpwssd_epi32::<USE_VNNI>(
                    acc0,
                    inp,
                    _mm256_load_si256(seg1_weights.add(chunk_idx)),
                );
                chunk_idx += 1;
            }

            acc0 = _mm256_add_epi32(acc0, acc1);
            acc2 = _mm256_add_epi32(acc2, acc3);
            acc0 = _mm256_add_epi32(acc0, acc2);
            m256_hadd(acc0).wrapping_add(self.bias)
        }
    }

    /// Computes the forward pass using the AVX2 implementation.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    fn forward_avx2<const USE_VNNI: bool>(
        &self,
        seg0: &Align64<[u8; SEG0_DIMS]>,
        seg1: &Align64<[u8; SEG1_DIMS]>,
    ) -> i32 {
        use crate::eval::util::{m256_hadd, mm256_dpwssd_epi32};
        use std::arch::x86_64::*;

        const CHUNK: usize = AVX2_CHUNK;
        const UNROLL: usize = 4;

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        unsafe {
            macro_rules! accumulate_segment {
                ($input:expr, $len:expr, $weight_offset:expr) => {{
                    let input = $input;
                    let len: usize = $len;
                    let weight_offset: usize = $weight_offset;
                    debug_assert_eq!(len % CHUNK, 0);

                    let num_chunks = len / CHUNK;
                    let input_ptr = input.as_ptr() as *const __m128i;
                    let weight_ptr = self.weights.as_ptr().add(weight_offset) as *const __m256i;
                    let mut chunk_idx = 0usize;

                    while chunk_idx + UNROLL <= num_chunks {
                        let input_chunk0 = _mm_load_si128(input_ptr.add(chunk_idx));
                        let input_i16_0 = _mm256_cvtepu8_epi16(input_chunk0);
                        let weight_chunk0 = _mm256_load_si256(weight_ptr.add(chunk_idx));
                        acc0 = mm256_dpwssd_epi32::<USE_VNNI>(acc0, input_i16_0, weight_chunk0);

                        let input_chunk1 = _mm_load_si128(input_ptr.add(chunk_idx + 1));
                        let input_i16_1 = _mm256_cvtepu8_epi16(input_chunk1);
                        let weight_chunk1 = _mm256_load_si256(weight_ptr.add(chunk_idx + 1));
                        acc1 = mm256_dpwssd_epi32::<USE_VNNI>(acc1, input_i16_1, weight_chunk1);

                        let input_chunk2 = _mm_load_si128(input_ptr.add(chunk_idx + 2));
                        let input_i16_2 = _mm256_cvtepu8_epi16(input_chunk2);
                        let weight_chunk2 = _mm256_load_si256(weight_ptr.add(chunk_idx + 2));
                        acc2 = mm256_dpwssd_epi32::<USE_VNNI>(acc2, input_i16_2, weight_chunk2);

                        let input_chunk3 = _mm_load_si128(input_ptr.add(chunk_idx + 3));
                        let input_i16_3 = _mm256_cvtepu8_epi16(input_chunk3);
                        let weight_chunk3 = _mm256_load_si256(weight_ptr.add(chunk_idx + 3));
                        acc3 = mm256_dpwssd_epi32::<USE_VNNI>(acc3, input_i16_3, weight_chunk3);

                        chunk_idx += UNROLL;
                    }

                    while chunk_idx < num_chunks {
                        let input_chunk = _mm_load_si128(input_ptr.add(chunk_idx));
                        let input_i16 = _mm256_cvtepu8_epi16(input_chunk);
                        let weight_chunk = _mm256_load_si256(weight_ptr.add(chunk_idx));
                        acc0 = mm256_dpwssd_epi32::<USE_VNNI>(acc0, input_i16, weight_chunk);

                        chunk_idx += 1;
                    }
                }};
            }
            accumulate_segment!(seg0, SEG0_DIMS, 0);
            accumulate_segment!(seg1, SEG1_DIMS, SEG0_DIMS);
        }

        acc0 = _mm256_add_epi32(acc0, acc1);
        acc2 = _mm256_add_epi32(acc2, acc3);
        acc0 = _mm256_add_epi32(acc0, acc2);

        m256_hadd(acc0).wrapping_add(self.bias)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use byteorder::{LittleEndian, WriteBytesExt};
    use std::io::Cursor;

    fn build_layer<const SEG0: usize, const SEG1: usize, const PADDED: usize>(
        bias: i32,
        seed: i32,
    ) -> OutputLayer<SEG0, SEG1, PADDED> {
        let mut weights = Align64([0i16; PADDED]);
        for (idx, weight) in weights.iter_mut().take(SEG0 + SEG1).enumerate() {
            *weight = ((idx as i32 * 4099 + seed).rem_euclid(60_001) - 30_000) as i16;
        }

        #[cfg(target_arch = "aarch64")]
        let i8mm_weights = OutputLayer::<SEG0, SEG1, PADDED>::pack_i8mm_weights(&weights);

        OutputLayer {
            bias,
            weights,
            #[cfg(target_arch = "aarch64")]
            i8mm_weights,
            forward_fn: OutputLayer::<SEG0, SEG1, PADDED>::select_forward_fn(),
        }
    }

    fn reference_forward<const SEG0: usize, const SEG1: usize, const PADDED: usize>(
        layer: &OutputLayer<SEG0, SEG1, PADDED>,
        seg0: &Align64<[u8; SEG0]>,
        seg1: &Align64<[u8; SEG1]>,
    ) -> i32 {
        let mut acc = layer.bias;
        let mut weight_offset = 0;
        for segment in [&seg0.0[..], &seg1.0[..]] {
            for (idx, &value) in segment.iter().enumerate() {
                acc += i32::from(value) * i32::from(layer.weights[weight_offset + idx]);
            }
            weight_offset += segment.len();
        }
        debug_assert_eq!(weight_offset, SEG0 + SEG1);
        acc
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    type Chunk16Segments = (Align64<[u8; 16]>, Align64<[u8; 48]>);

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn chunk16_segments() -> Chunk16Segments {
        let seg0 = Align64([
            3, 17, 31, 45, 59, 73, 87, 101, 115, 129, 143, 157, 171, 185, 199, 213,
        ]);
        let seg1 = Align64([
            255, 200, 150, 100, 50, 25, 12, 6, 3, 1, 0, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27,
            29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 8, 6, 7, 5, 3, 0, 9, 11, 13, 15, 17, 19, 23,
            29, 31, 37,
        ]);
        (seg0, seg1)
    }

    #[allow(dead_code)]
    fn patterned_segments<const A: usize, const B: usize>() -> (Align64<[u8; A]>, Align64<[u8; B]>)
    {
        let value = |idx: usize| ((idx * 37 + 11) & 0xff) as u8;
        (
            Align64(std::array::from_fn(value)),
            Align64(std::array::from_fn(|idx| value(A + idx))),
        )
    }

    #[test]
    fn load_reads_bias_and_every_padded_weight() {
        const SEG0: usize = 3;
        const SEG1: usize = 2;
        const PADDED: usize = 8;
        let bias = -123_456;
        let weights = [-30000, -257, -1, 0, 1, 255, 1024, 30_000];
        let mut data = Vec::new();
        data.write_i32::<LittleEndian>(bias).unwrap();
        for weight in weights {
            data.write_i16::<LittleEndian>(weight).unwrap();
        }

        let mut cursor = Cursor::new(data);
        let layer = OutputLayer::<SEG0, SEG1, PADDED>::load(&mut cursor).unwrap();

        assert_eq!(layer.bias, bias);
        assert_eq!(&layer.weights[..], &weights);
    }

    #[test]
    fn load_reports_truncated_biases_or_weights() {
        type Layer = OutputLayer<2, 2, 8>;

        let mut missing_bias = Cursor::new([0u8; 2]);
        assert!(Layer::load(&mut missing_bias).is_err());

        let mut missing_weight = Vec::new();
        missing_weight.write_i32::<LittleEndian>(1).unwrap();
        for _ in 0..7 {
            missing_weight.write_i16::<LittleEndian>(2).unwrap();
        }
        assert!(Layer::load(&mut Cursor::new(missing_weight)).is_err());
    }

    #[test]
    fn forward_scalar_matches_reference_for_arbitrary_segment_lengths() {
        const SEG0: usize = 3;
        const SEG1: usize = 4;
        const PADDED: usize = 8;
        let layer = build_layer::<SEG0, SEG1, PADDED>(1234, 17);
        let seg0 = Align64([255, 0, 7]);
        let seg1 = Align64([1, 2, 3, 4]);
        let expected = reference_forward(&layer, &seg0, &seg1);

        assert_eq!(layer.forward_scalar(&seg0, &seg1), expected);
    }

    #[test]
    fn forward_handles_partial_chunks_and_keeps_the_second_segment_offset() {
        let layer = build_layer::<3, 32, 40>(1234, 17);
        let (seg0, seg1) = patterned_segments::<3, 32>();
        assert_eq!(
            layer.forward(&seg0, &seg1),
            reference_forward(&layer, &seg0, &seg1)
        );

        let layer = build_layer::<32, 3, 40>(1234, 17);
        let (seg0, seg1) = patterned_segments::<32, 3>();
        assert_eq!(
            layer.forward(&seg0, &seg1),
            reference_forward(&layer, &seg0, &seg1)
        );
    }

    #[test]
    fn forward_matches_reference_when_segments_fill_16_byte_but_not_32_byte_chunks() {
        let layer = build_layer::<16, 48, 64>(-4321, 29);
        let (seg0, seg1) = patterned_segments::<16, 48>();
        assert_eq!(
            layer.forward(&seg0, &seg1),
            reference_forward(&layer, &seg0, &seg1)
        );
    }

    #[test]
    fn forward_wraps_bias_for_both_signed_endpoints() {
        let mut input = Align64([0u8; 32]);
        let empty = Align64([]);
        input[0] = 1;
        for (bias, weight, expected) in [(i32::MAX, 1i16, i32::MIN), (i32::MIN, -1, i32::MAX)] {
            let mut bytes = bias.to_le_bytes().to_vec();
            bytes.extend(weight.to_le_bytes());
            bytes.resize(4 + 32 * 2, 0);
            let layer = OutputLayer::<32, 0, 32>::load(&mut Cursor::new(bytes)).unwrap();
            assert_eq!(layer.forward(&input, &empty), expected);
        }
    }

    #[test]
    fn forward_wraps_an_overflowing_dot_across_both_segments() {
        let first = Align64([255u8; 64]);
        let second = Align64([253u8; 256]);
        for weight in [i16::MIN + 7, i16::MAX] {
            let mut bytes = 0i32.to_le_bytes().to_vec();
            for _ in 0..320 {
                bytes.extend(weight.to_le_bytes());
            }
            let layer = OutputLayer::<64, 256, 320>::load(&mut Cursor::new(bytes)).unwrap();
            let expected = (i64::from(weight) * (64 * 255 + 256 * 253)) as i32;
            assert_eq!(layer.forward(&first, &second), expected);
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            assert_eq!(unsafe { layer.forward_neon(&first, &second) }, expected);
        }
    }

    #[test]
    fn permuting_the_first_segment_updates_the_dispatched_weights() {
        let mut layer = build_layer::<32, 32, 64>(1234, 17);
        let (first, second) = patterned_segments::<32, 32>();
        let expected = reference_forward(&layer, &first, &second);
        let order: [usize; 32] = std::array::from_fn(|i| 31 - i);
        let reordered = Align64(order.map(|i| first[i]));
        layer.permute_leading_weights(&order);
        assert_eq!(layer.forward(&reordered, &second), expected);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn pack_i8mm_weights_splits_low_and_high_bytes_by_chunk() {
        const PADDED: usize = 20;
        let mut weights = [0i16; PADDED];
        weights[0] = 0x1234;
        weights[1] = -2;
        weights[15] = i16::MIN;
        weights[16] = i16::MAX;
        weights[17] = -30_000;

        let packed = OutputLayer::<20, 0, PADDED>::pack_i8mm_weights(&weights);

        assert_eq!(packed.len(), 64);
        assert_eq!(packed[0], 0x34);
        assert_eq!(packed[16], 0x12);
        assert_eq!(packed[1], 0xFE);
        assert_eq!(packed[17], 0xFF);
        assert_eq!(packed[15], 0x00);
        assert_eq!(packed[31], 0x80);
        assert_eq!(packed[32], 0xFF);
        assert_eq!(packed[48], 0x7F);
        assert_eq!(packed[33], weights[17] as u8);
        assert_eq!(packed[49], (weights[17] >> 8) as u8);
        assert!(packed[34..48].iter().all(|&byte| byte == 0));
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_forward_kernels_match_reference_for_chunked_segments() {
        let layer = build_layer::<16, 48, 64>(-6789, 4099);
        let (seg0, seg1) = chunk16_segments();
        let expected = reference_forward(&layer, &seg0, &seg1);

        unsafe {
            assert_eq!(layer.forward_neon(&seg0, &seg1), expected, "neon");
        }

        if std::arch::is_aarch64_feature_detected!("i8mm")
            && std::arch::is_aarch64_feature_detected!("dotprod")
        {
            unsafe {
                assert_eq!(layer.forward_neon_i8mm(&seg0, &seg1), expected, "i8mm");
            }

            let mut single = Align64([0; 64]);
            for (idx, value) in single.iter_mut().enumerate() {
                *value = ((idx * 37 + 11) & 0xff) as u8;
            }
            let empty = Align64([]);
            let single_layer = build_layer::<64, 0, 64>(-6789, 4099);
            let single_expected = reference_forward(&single_layer, &single, &empty);
            unsafe {
                assert_eq!(
                    single_layer.forward_neon_i8mm(&single, &empty),
                    single_expected,
                    "i8mm unrolled",
                );
            }
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_forward_kernels_match_reference_for_chunked_segments() {
        let layer = build_layer::<16, 80, 96>(-6789, 29);
        let (seg0, seg1) = patterned_segments::<16, 80>();
        let expected = reference_forward(&layer, &seg0, &seg1);

        unsafe {
            assert_eq!(layer.forward_avx2_no_vnni(&seg0, &seg1), expected, "avx2");
        }

        if std::arch::is_x86_feature_detected!("avxvnni") {
            unsafe {
                assert_eq!(layer.forward_avx2_vnni(&seg0, &seg1), expected, "avx2 vnni");
            }
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn avx512_forward_kernels_match_reference_for_chunked_segments() {
        let layer = build_layer::<32, 160, 192>(-6789, 29);
        let (seg0, seg1) = patterned_segments::<32, 160>();
        let expected = reference_forward(&layer, &seg0, &seg1);

        unsafe {
            assert_eq!(
                layer.forward_avx512_no_vnni(&seg0, &seg1),
                expected,
                "avx512"
            );
        }

        if std::arch::is_x86_feature_detected!("avx512vnni") {
            unsafe {
                assert_eq!(
                    layer.forward_avx512_vnni(&seg0, &seg1),
                    expected,
                    "avx512 vnni",
                );
            }
        }
    }
}
