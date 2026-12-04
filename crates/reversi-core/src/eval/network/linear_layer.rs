//! Linear transformation layer for neural network.
//!
//! Reference: <https://github.com/official-stockfish/Stockfish/blob/f3bfce353168b03e4fedce515de1898c691f81ec/src/nnue/layers/affine_transform.h>

use std::io::{self, Read};

use byteorder::{LittleEndian, ReadBytesExt};

use crate::util::align::Align64;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const I8MM_MAX_REGS: usize = 16;

/// Linear transformation layer.
pub struct LinearLayer<
    const INPUT_DIMS: usize,
    const OUTPUT_DIMS: usize,
    const PADDED_INPUT_DIMS: usize,
    const PADDED_OUTPUT_DIMS: usize,
> {
    biases: Align64<[i32; PADDED_OUTPUT_DIMS]>,
    weights: Align64<[[i8; OUTPUT_DIMS]; PADDED_INPUT_DIMS]>,
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    forward_fn: ForwardFn<INPUT_DIMS, OUTPUT_DIMS, PADDED_INPUT_DIMS, PADDED_OUTPUT_DIMS>,
}

/// Type alias for the forward function pointer.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
type ForwardFn<
    const INPUT_DIMS: usize,
    const OUTPUT_DIMS: usize,
    const PADDED_INPUT_DIMS: usize,
    const PADDED_OUTPUT_DIMS: usize,
> = unsafe fn(
    &LinearLayer<INPUT_DIMS, OUTPUT_DIMS, PADDED_INPUT_DIMS, PADDED_OUTPUT_DIMS>,
    &Align64<[u8; PADDED_INPUT_DIMS]>,
    &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
);

impl<
    const INPUT_DIMS: usize,
    const OUTPUT_DIMS: usize,
    const PADDED_INPUT_DIMS: usize,
    const PADDED_OUTPUT_DIMS: usize,
> LinearLayer<INPUT_DIMS, OUTPUT_DIMS, PADDED_INPUT_DIMS, PADDED_OUTPUT_DIMS>
{
    /// Loads weights and biases from binary format.
    ///
    /// Reads `OUTPUT_DIMS` little-endian `i32` biases followed by that many
    /// rows of `PADDED_INPUT_DIMS` signed `i8` weights. The input padding
    /// in each row is consumed from the stream and discarded.
    ///
    /// `PADDED_INPUT_DIMS` must be a multiple of 4 for correct weight repacking.
    pub fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let mut biases = Align64([0i32; PADDED_OUTPUT_DIMS]);
        let mut weights = Align64([[0i8; OUTPUT_DIMS]; PADDED_INPUT_DIMS]);

        for i in 0..OUTPUT_DIMS {
            biases[i] = reader.read_i32::<LittleEndian>()?;
        }

        let weights_flat = weights.0.as_flattened_mut();
        let mut row_buf = [0u8; PADDED_INPUT_DIMS];
        for row in 0..OUTPUT_DIMS {
            reader.read_exact(&mut row_buf)?;
            for (col, &byte) in row_buf.iter().take(INPUT_DIMS).enumerate() {
                let idx = Self::get_weight_index(
                    row * PADDED_INPUT_DIMS + col,
                    PADDED_INPUT_DIMS,
                    OUTPUT_DIMS,
                );
                weights_flat[idx] = byte as i8;
            }
        }

        // Select the optimal forward implementation at load time
        #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
        let forward_fn = Self::select_forward_fn(weights.0.as_flattened());

        Ok(LinearLayer {
            biases,
            weights,
            #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
            forward_fn,
        })
    }

    /// Loads weights and biases from a stream whose rows are wider than
    /// `PADDED_INPUT_DIMS`, splitting column `INPUT_DIMS` out as a separate
    /// per-output weight vector and discarding any trailing padding bytes.
    pub(super) fn load_with_trailing<const STREAM_PADDED_INPUT_DIMS: usize, R: Read>(
        reader: &mut R,
    ) -> io::Result<(Self, [i8; OUTPUT_DIMS])> {
        const { assert!(INPUT_DIMS <= PADDED_INPUT_DIMS) };
        const { assert!(INPUT_DIMS < STREAM_PADDED_INPUT_DIMS) };

        let mut biases = Align64([0i32; PADDED_OUTPUT_DIMS]);
        let mut weights = Align64([[0i8; OUTPUT_DIMS]; PADDED_INPUT_DIMS]);
        let mut trailing = [0i8; OUTPUT_DIMS];

        for i in 0..OUTPUT_DIMS {
            biases[i] = reader.read_i32::<LittleEndian>()?;
        }

        let weights_flat = weights.0.as_flattened_mut();
        let mut row_buf = [0u8; STREAM_PADDED_INPUT_DIMS];
        for (row, trailing_slot) in trailing.iter_mut().enumerate() {
            reader.read_exact(&mut row_buf)?;
            for (col, &byte) in row_buf.iter().take(INPUT_DIMS).enumerate() {
                let idx = Self::get_weight_index(
                    row * PADDED_INPUT_DIMS + col,
                    PADDED_INPUT_DIMS,
                    OUTPUT_DIMS,
                );
                weights_flat[idx] = byte as i8;
            }
            *trailing_slot = row_buf[INPUT_DIMS] as i8;
        }

        #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
        let forward_fn = Self::select_forward_fn(weights.0.as_flattened());

        Ok((
            LinearLayer {
                biases,
                weights,
                #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
                forward_fn,
            },
            trailing,
        ))
    }

    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "avx2")),
        allow(unused_variables)
    )]
    fn select_forward_fn(
        weights: &[i8],
    ) -> ForwardFn<INPUT_DIMS, OUTPUT_DIMS, PADDED_INPUT_DIMS, PADDED_OUTPUT_DIMS> {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => {
                use crate::eval::util::ceil_to_multiple;
                use std::arch::is_x86_feature_detected;
                use std::arch::x86_64::{__m256i, __m512i};

                const AVX2_OUTPUT_WIDTH: usize = size_of::<__m256i>() / size_of::<i32>();
                const AVX512_OUTPUT_WIDTH: usize = size_of::<__m512i>() / size_of::<i32>();
                let has_simd_padding = PADDED_INPUT_DIMS >= ceil_to_multiple(INPUT_DIMS, 8)
                    && PADDED_OUTPUT_DIMS >= OUTPUT_DIMS;

                if has_simd_padding
                    && OUTPUT_DIMS != 0
                    && OUTPUT_DIMS.is_multiple_of(AVX512_OUTPUT_WIDTH)
                {
                    if is_x86_feature_detected!("avx512vnni") {
                        Self::forward_avx512_vnni
                    } else if Self::pair_sums_fit_i16(weights) {
                        Self::forward_avx512_no_vnni_unsaturated
                    } else {
                        Self::forward_avx512_no_vnni
                    }
                } else if has_simd_padding
                    && OUTPUT_DIMS != 0
                    && OUTPUT_DIMS.is_multiple_of(AVX2_OUTPUT_WIDTH)
                {
                    if is_x86_feature_detected!("avxvnni") {
                        Self::forward_avx2_vnni
                    } else if Self::pair_sums_fit_i16(weights) {
                        Self::forward_avx2_no_vnni_unsaturated
                    } else {
                        Self::forward_avx2_no_vnni
                    }
                } else {
                    Self::forward_scalar_wrapper
                }
            }
            all(target_arch = "x86_64", target_feature = "avx2") => {
                use crate::eval::util::ceil_to_multiple;
                use std::arch::is_x86_feature_detected;
                use std::arch::x86_64::__m256i;

                const OUTPUT_SIMD_WIDTH: usize = size_of::<__m256i>() / size_of::<i32>();
                let can_use_avx2 = OUTPUT_DIMS != 0
                    && OUTPUT_DIMS.is_multiple_of(OUTPUT_SIMD_WIDTH)
                    && PADDED_INPUT_DIMS >= ceil_to_multiple(INPUT_DIMS, 8)
                    && PADDED_OUTPUT_DIMS >= OUTPUT_DIMS;

                if can_use_avx2 {
                    if is_x86_feature_detected!("avxvnni") {
                        Self::forward_avx2_vnni
                    } else if Self::pair_sums_fit_i16(weights) {
                        Self::forward_avx2_no_vnni_unsaturated
                    } else {
                        Self::forward_avx2_no_vnni
                    }
                } else {
                    Self::forward_scalar_wrapper
                }
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                use crate::eval::util::ceil_to_multiple;
                use std::arch::is_aarch64_feature_detected;

                let can_use_neon = OUTPUT_DIMS != 0
                    && OUTPUT_DIMS.is_multiple_of(4)
                    && PADDED_INPUT_DIMS >= ceil_to_multiple(INPUT_DIMS, 8)
                    && PADDED_OUTPUT_DIMS >= OUTPUT_DIMS;

                if !can_use_neon {
                    Self::forward_scalar_wrapper
                } else if OUTPUT_DIMS / 4 <= I8MM_MAX_REGS && is_aarch64_feature_detected!("i8mm") {
                    Self::forward_neon_i8mm_wrapper
                } else if is_aarch64_feature_detected!("dotprod") {
                    Self::forward_neon_dotprod_wrapper
                } else {
                    Self::forward_neon_wrapper
                }
            }
            _ => Self::forward_scalar_wrapper,
        }
    }

    /// Returns whether every packed weight pair satisfies [`pair_sums_fit_i16`](Self::pair_sums_fit_i16).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        any(
            test,
            all(target_feature = "avx512bw", not(target_feature = "avx512vnni")),
            all(not(target_feature = "avx512bw"), not(target_feature = "avxvnni"))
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
            all(target_feature = "avx512bw", not(target_feature = "avx512vnni")),
            all(not(target_feature = "avx512bw"), not(target_feature = "avxvnni"))
        )
    ))]
    fn pair_sums_fit_i16(weights: &[i8]) -> bool {
        weights.as_chunks::<2>().0.iter().all(|&[w0, w1]| {
            let (w0, w1) = (i32::from(w0), i32::from(w1));
            w0.max(0) + w1.max(0) <= 128 && w0.min(0) + w1.min(0) >= -128
        })
    }

    /// Converts matrix index to packed format for SIMD efficiency.
    fn get_weight_index(i: usize, input_size: usize, output_size: usize) -> usize {
        const STRIDE_MULTIPLIER: usize = 4;
        let output_stride = output_size * STRIDE_MULTIPLIER;
        (i / 4) % (input_size / 4) * output_stride + i / input_size * STRIDE_MULTIPLIER + i % 4
    }

    /// Returns the packed index for the weight at (input_idx, output_idx).
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    #[inline(always)]
    fn get_packed_weight_index(&self, input_idx: usize, output_idx: usize) -> usize {
        let conceptual_index = output_idx * PADDED_INPUT_DIMS + input_idx;
        Self::get_weight_index(conceptual_index, PADDED_INPUT_DIMS, OUTPUT_DIMS)
    }

    /// Performs the forward pass of the linear layer.
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    #[inline(always)]
    pub fn forward(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        unsafe { (self.forward_fn)(self, input, output) }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(super) fn biases_ptr(&self) -> *const i32 {
        self.biases.as_ptr()
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn weights_ptr(&self) -> *const i8 {
        self.weights.0.as_ptr().cast::<i8>()
    }

    /// Wraps [`forward_scalar`](Self::forward_scalar) to match the unsafe fn signature.
    ///
    /// # Safety
    ///
    /// This wrapper imposes no additional requirements; it forwards directly to
    /// the safe [`forward_scalar`](Self::forward_scalar) and is `unsafe`
    /// only to match the [`ForwardFn`] pointer type.
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    #[allow(dead_code)]
    unsafe fn forward_scalar_wrapper(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_scalar(input, output)
    }

    /// Runs the AVX-512 accelerated forward pass with VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw,avx512vnni")]
    fn forward_avx512_vnni(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_avx512::<true, false>(input, output)
    }

    /// Runs the AVX-512 accelerated forward pass without VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    fn forward_avx512_no_vnni(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_avx512::<false, false>(input, output)
    }

    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    fn forward_avx512_no_vnni_unsaturated(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_avx512::<false, true>(input, output)
    }

    /// Runs the AVX2 accelerated forward pass with VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    fn forward_avx2_vnni(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_avx2::<true, false>(input, output)
    }

    /// Runs the AVX2 accelerated forward pass without VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    fn forward_avx2_no_vnni(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_avx2::<false, false>(input, output)
    }

    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    fn forward_avx2_no_vnni_unsaturated(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_avx2::<false, true>(input, output)
    }

    /// Runs the ARM NEON forward pass (thin wrapper with the right `target_feature`).
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    fn forward_neon_wrapper(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_neon(input, output)
    }

    /// Runs the ARM NEON+dotprod forward pass (thin wrapper with the right `target_feature`).
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod")]
    fn forward_neon_dotprod_wrapper(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_neon_dotprod(input, output)
    }

    /// Runs the ARM NEON+i8mm forward pass (thin wrapper with the right `target_feature`).
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,i8mm")]
    fn forward_neon_i8mm_wrapper(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        self.forward_neon_i8mm(input, output)
    }

    /// Runs the portable forward pass.
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    fn forward_scalar(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        output[..OUTPUT_DIMS].copy_from_slice(&self.biases[..OUTPUT_DIMS]);

        let weights = self.weights.0.as_flattened();
        for (i, &input_byte) in input.iter().take(INPUT_DIMS).enumerate() {
            let input_val = input_byte as i32;
            if input_val == 0 {
                continue;
            }

            for (k, out) in output.iter_mut().take(OUTPUT_DIMS).enumerate() {
                let weight_idx = self.get_packed_weight_index(i, k);
                let weight_val = weights[weight_idx] as i32;
                *out = out.wrapping_add(input_val * weight_val);
            }
        }
    }

    /// Computes a 16-output AVX-512 forward pass directly into one ZMM register,
    /// folding in the scalar mobility feature without touching scratch memory.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(super) fn forward_avx512_16_regs<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        mobility: u8,
        mobility_weights: &Align64<[i32; 16]>,
    ) -> std::arch::x86_64::__m512i {
        use crate::eval::util::{mm512_dpbusd_epi32, mm512_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;

        const { assert!(OUTPUT_DIMS == 16) };
        const { assert!(INPUT_DIMS == PADDED_INPUT_DIMS) };
        const { assert!(INPUT_DIMS.is_multiple_of(16)) };

        unsafe {
            let dot = |src: __m512i, a: __m512i, b: __m512i| {
                if UNSATURATED {
                    mm512_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm512_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };

            let input32 = input.as_ptr() as *const i32;
            let weights = self.weights_ptr();
            let bias = self.biases.as_ptr() as *const __m512i;
            let mob = _mm512_set1_epi32(i32::from(mobility));
            let mob_w = mobility_weights.as_ptr() as *const __m512i;

            let num_chunks = INPUT_DIMS / 4;
            let mut p0 = _mm512_load_si512(bias);
            // Each `mobility_weights` lane holds `7 * w` in `[-896, 889]` (fits in
            // low `i16`), and `mob`'s high `i16` is 0, so `VPMADDWD` computes the
            // exact `i32` product `mobility * 7 * w`.
            let mut p1 = _mm512_madd_epi16(mob, _mm512_load_si512(mob_w));
            let mut p2 = _mm512_setzero_si512();
            let mut p3 = _mm512_setzero_si512();

            let mut i = 0;
            while i < num_chunks {
                let in0 = _mm512_set1_epi32(*input32.add(i));
                let in1 = _mm512_set1_epi32(*input32.add(i + 1));
                let in2 = _mm512_set1_epi32(*input32.add(i + 2));
                let in3 = _mm512_set1_epi32(*input32.add(i + 3));
                let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m512i;
                let col1 = weights.add((i + 1) * OUTPUT_DIMS * 4) as *const __m512i;
                let col2 = weights.add((i + 2) * OUTPUT_DIMS * 4) as *const __m512i;
                let col3 = weights.add((i + 3) * OUTPUT_DIMS * 4) as *const __m512i;

                p0 = dot(p0, in0, *col0);
                p1 = dot(p1, in1, *col1);
                p2 = dot(p2, in2, *col2);
                p3 = dot(p3, in3, *col3);
                i += 4;
            }

            _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3))
        }
    }

    /// Computes a 32×64 AVX-512 forward pass from a packed YMM input in chunk
    /// order `[0, 1, 4, 5, 2, 3, 6, 7]`, returning 64 `i32` outputs in four ZMM
    /// registers without touching scratch memory.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(super) fn forward_avx512_32x64_regs<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        packed_input: std::arch::x86_64::__m256i,
    ) -> [std::arch::x86_64::__m512i; 4] {
        use crate::eval::util::{mm512_dpbusd_epi32, mm512_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;

        debug_assert_eq!(INPUT_DIMS, 32);
        debug_assert_eq!(OUTPUT_DIMS, 64);

        unsafe {
            let dot = |src: __m512i, a: __m512i, b: __m512i| {
                if UNSATURATED {
                    mm512_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm512_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };

            let weights = self.weights_ptr();
            let bias = self.biases.as_ptr() as *const __m512i;

            let mut p00 = _mm512_load_si512(bias);
            let mut p01 = _mm512_load_si512(bias.add(1));
            let mut p02 = _mm512_load_si512(bias.add(2));
            let mut p03 = _mm512_load_si512(bias.add(3));
            let mut p10 = _mm512_setzero_si512();
            let mut p11 = _mm512_setzero_si512();
            let mut p12 = _mm512_setzero_si512();
            let mut p13 = _mm512_setzero_si512();

            macro_rules! accumulate_chunk {
                ($idx:expr, $input:expr, $p0:ident, $p1:ident, $p2:ident, $p3:ident) => {{
                    let input = $input;
                    let col = weights.add($idx * OUTPUT_DIMS * 4) as *const __m512i;
                    $p0 = dot($p0, input, *col);
                    $p1 = dot($p1, input, *col.add(1));
                    $p2 = dot($p2, input, *col.add(2));
                    $p3 = dot($p3, input, *col.add(3));
                }};
            }

            let packed512 = _mm512_castsi256_si512(packed_input);
            let lo512 = _mm512_shuffle_i32x4::<0x00>(packed512, packed512);
            accumulate_chunk!(0, _mm512_shuffle_epi32::<0x00>(lo512), p00, p01, p02, p03);
            accumulate_chunk!(1, _mm512_shuffle_epi32::<0x55>(lo512), p10, p11, p12, p13);
            accumulate_chunk!(4, _mm512_shuffle_epi32::<0xAA>(lo512), p00, p01, p02, p03);
            accumulate_chunk!(5, _mm512_shuffle_epi32::<0xFF>(lo512), p10, p11, p12, p13);

            let hi512 = _mm512_shuffle_i32x4::<0x55>(packed512, packed512);
            accumulate_chunk!(2, _mm512_shuffle_epi32::<0x00>(hi512), p00, p01, p02, p03);
            accumulate_chunk!(3, _mm512_shuffle_epi32::<0x55>(hi512), p10, p11, p12, p13);
            accumulate_chunk!(6, _mm512_shuffle_epi32::<0xAA>(hi512), p00, p01, p02, p03);
            accumulate_chunk!(7, _mm512_shuffle_epi32::<0xFF>(hi512), p10, p11, p12, p13);

            [
                _mm512_add_epi32(p00, p10),
                _mm512_add_epi32(p01, p11),
                _mm512_add_epi32(p02, p12),
                _mm512_add_epi32(p03, p13),
            ]
        }
    }

    /// Runs the AVX-512 accelerated forward pass, optionally using VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    #[inline]
    fn forward_avx512<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        use crate::eval::util::ceil_to_multiple;
        use crate::eval::util::clone_biases;
        use crate::eval::util::{mm512_dpbusd_epi32, mm512_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;
        use std::mem::size_of;
        use std::ptr::copy_nonoverlapping;

        const OUTPUT_SIMD_WIDTH: usize = size_of::<__m512i>() / size_of::<i32>();

        unsafe {
            let dot = |src: __m512i, a: __m512i, b: __m512i| {
                if UNSATURATED {
                    mm512_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm512_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };
            let input32 = input.as_ptr() as *const i32;
            let weights = self.weights_ptr();
            let bias = self.biases.as_ptr() as *const __m512i;
            let out = output.as_mut_ptr() as *mut __m512i;

            if OUTPUT_DIMS == OUTPUT_SIMD_WIDTH {
                let num_chunks: usize = INPUT_DIMS.div_ceil(4);
                let mut p0 = _mm512_setzero_si512();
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
                    let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m512i;
                    let col1 = weights.add((i + 1) * OUTPUT_DIMS * 4) as *const __m512i;
                    let col2 = weights.add((i + 2) * OUTPUT_DIMS * 4) as *const __m512i;
                    let col3 = weights.add((i + 3) * OUTPUT_DIMS * 4) as *const __m512i;

                    p0 = dot(p0, in0, *col0);
                    p1 = dot(p1, in1, *col1);
                    p2 = dot(p2, in2, *col2);
                    p3 = dot(p3, in3, *col3);
                    i += 4;
                }

                while i < num_chunks {
                    let in0 = _mm512_set1_epi32(*input32.add(i));
                    let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m512i;
                    p0 = dot(p0, in0, *col0);
                    i += 1;
                }

                let sum = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
                _mm512_store_si512(out, _mm512_add_epi32(_mm512_load_si512(bias), sum));
                return;
            }

            if INPUT_DIMS == 32 && OUTPUT_DIMS == OUTPUT_SIMD_WIDTH * 4 {
                let mut p00 = _mm512_setzero_si512();
                let mut p01 = _mm512_setzero_si512();
                let mut p02 = _mm512_setzero_si512();
                let mut p03 = _mm512_setzero_si512();
                let mut p10 = _mm512_setzero_si512();
                let mut p11 = _mm512_setzero_si512();
                let mut p12 = _mm512_setzero_si512();
                let mut p13 = _mm512_setzero_si512();
                let mut p20 = _mm512_setzero_si512();
                let mut p21 = _mm512_setzero_si512();
                let mut p22 = _mm512_setzero_si512();
                let mut p23 = _mm512_setzero_si512();
                let mut p30 = _mm512_setzero_si512();
                let mut p31 = _mm512_setzero_si512();
                let mut p32 = _mm512_setzero_si512();
                let mut p33 = _mm512_setzero_si512();

                macro_rules! accumulate_chunk {
                    ($idx:expr, $p0:ident, $p1:ident, $p2:ident, $p3:ident) => {{
                        let input = _mm512_set1_epi32(*input32.add($idx));
                        let col = weights.add($idx * OUTPUT_DIMS * 4) as *const __m512i;
                        $p0 = dot($p0, input, *col);
                        $p1 = dot($p1, input, *col.add(1));
                        $p2 = dot($p2, input, *col.add(2));
                        $p3 = dot($p3, input, *col.add(3));
                    }};
                }

                accumulate_chunk!(0, p00, p01, p02, p03);
                accumulate_chunk!(1, p10, p11, p12, p13);
                accumulate_chunk!(2, p20, p21, p22, p23);
                accumulate_chunk!(3, p30, p31, p32, p33);
                accumulate_chunk!(4, p00, p01, p02, p03);
                accumulate_chunk!(5, p10, p11, p12, p13);
                accumulate_chunk!(6, p20, p21, p22, p23);
                accumulate_chunk!(7, p30, p31, p32, p33);

                let sum0 = _mm512_add_epi32(_mm512_add_epi32(p00, p10), _mm512_add_epi32(p20, p30));
                let sum1 = _mm512_add_epi32(_mm512_add_epi32(p01, p11), _mm512_add_epi32(p21, p31));
                let sum2 = _mm512_add_epi32(_mm512_add_epi32(p02, p12), _mm512_add_epi32(p22, p32));
                let sum3 = _mm512_add_epi32(_mm512_add_epi32(p03, p13), _mm512_add_epi32(p23, p33));

                _mm512_store_si512(out, _mm512_add_epi32(_mm512_load_si512(bias), sum0));
                _mm512_store_si512(
                    out.add(1),
                    _mm512_add_epi32(_mm512_load_si512(bias.add(1)), sum1),
                );
                _mm512_store_si512(
                    out.add(2),
                    _mm512_add_epi32(_mm512_load_si512(bias.add(2)), sum2),
                );
                _mm512_store_si512(
                    out.add(3),
                    _mm512_add_epi32(_mm512_load_si512(bias.add(3)), sum3),
                );
                return;
            }

            let num_chunks: usize = ceil_to_multiple(INPUT_DIMS, 8) / 4;
            let num_regs = (OUTPUT_DIMS / OUTPUT_SIMD_WIDTH).max(1);
            // A single accumulator serializes the chunk loop on `dpbusd`
            // latency; split into `unroll` partial sums and reduce. Integer
            // add is associative, so the result is bit-identical.
            let unroll = (4 / num_regs).max(1);

            let mut p0: Align64<[i32; OUTPUT_DIMS]> = Align64([0; OUTPUT_DIMS]);
            let mut p1: Align64<[i32; OUTPUT_DIMS]> = Align64([0; OUTPUT_DIMS]);
            let mut p2: Align64<[i32; OUTPUT_DIMS]> = Align64([0; OUTPUT_DIMS]);
            let mut p3: Align64<[i32; OUTPUT_DIMS]> = Align64([0; OUTPUT_DIMS]);
            let lanes: [*mut __m512i; 4] = [
                p0.as_mut_ptr() as *mut __m512i,
                p1.as_mut_ptr() as *mut __m512i,
                p2.as_mut_ptr() as *mut __m512i,
                p3.as_mut_ptr() as *mut __m512i,
            ];

            let mut i = 0;
            while i + unroll <= num_chunks {
                for (u, &lane) in lanes[..unroll].iter().enumerate() {
                    let in0 = _mm512_set1_epi32(*input32.add(i + u));
                    let col0 = weights.add((i + u) * OUTPUT_DIMS * 4) as *const __m512i;
                    for j in 0..num_regs {
                        *lane.add(j) = dot(*lane.add(j), in0, *col0.add(j));
                    }
                }
                i += unroll;
            }
            while i < num_chunks {
                let in0 = _mm512_set1_epi32(*input32.add(i));
                let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m512i;
                let lane = lanes[0];
                for j in 0..num_regs {
                    *lane.add(j) = dot(*lane.add(j), in0, *col0.add(j));
                }
                i += 1;
            }

            let mut acc: Align64<[i32; OUTPUT_DIMS]> = clone_biases(&self.biases);
            let acc_ptr = acc.as_mut_ptr() as *mut __m512i;
            for j in 0..num_regs {
                let mut s = *lanes[0].add(j);
                for &lane in &lanes[1..unroll] {
                    s = _mm512_add_epi32(s, *lane.add(j));
                }
                *acc_ptr.add(j) = _mm512_add_epi32(*acc_ptr.add(j), s);
            }

            copy_nonoverlapping(acc_ptr, output.as_mut_ptr() as *mut __m512i, num_regs);
        }
    }

    /// Computes a 16-output AVX2 forward pass directly into two YMM registers,
    /// folding in the scalar mobility feature without touching scratch memory.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn forward_avx2_16_regs<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        mobility: u8,
        mobility_weights: &Align64<[i32; 16]>,
    ) -> [std::arch::x86_64::__m256i; 2] {
        use crate::eval::util::{mm256_dpbusd_epi32, mm256_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;

        const { assert!(OUTPUT_DIMS == 16) };
        const { assert!(INPUT_DIMS == PADDED_INPUT_DIMS) };
        const { assert!(INPUT_DIMS.is_multiple_of(16)) };

        unsafe {
            let dot = |src: __m256i, a: __m256i, b: __m256i| {
                if UNSATURATED {
                    mm256_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm256_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };

            let input32 = input.as_ptr() as *const i32;
            let weights = self.weights_ptr();
            let bias = self.biases.as_ptr() as *const __m256i;
            let mob = _mm256_set1_epi32(i32::from(mobility));
            let mob_w = mobility_weights.as_ptr() as *const __m256i;

            let num_chunks = INPUT_DIMS / 4;
            let mut p00 = _mm256_load_si256(bias);
            let mut p01 = _mm256_load_si256(bias.add(1));
            let mut p10 = _mm256_madd_epi16(mob, _mm256_load_si256(mob_w));
            let mut p11 = _mm256_madd_epi16(mob, _mm256_load_si256(mob_w.add(1)));
            let mut p20 = _mm256_setzero_si256();
            let mut p21 = _mm256_setzero_si256();
            let mut p30 = _mm256_setzero_si256();
            let mut p31 = _mm256_setzero_si256();

            let mut i = 0;
            while i < num_chunks {
                let in0 = _mm256_set1_epi32(*input32.add(i));
                let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m256i;
                p00 = dot(p00, in0, *col0);
                p01 = dot(p01, in0, *col0.add(1));

                let in1 = _mm256_set1_epi32(*input32.add(i + 1));
                let col1 = weights.add((i + 1) * OUTPUT_DIMS * 4) as *const __m256i;
                p10 = dot(p10, in1, *col1);
                p11 = dot(p11, in1, *col1.add(1));

                let in2 = _mm256_set1_epi32(*input32.add(i + 2));
                let col2 = weights.add((i + 2) * OUTPUT_DIMS * 4) as *const __m256i;
                p20 = dot(p20, in2, *col2);
                p21 = dot(p21, in2, *col2.add(1));

                let in3 = _mm256_set1_epi32(*input32.add(i + 3));
                let col3 = weights.add((i + 3) * OUTPUT_DIMS * 4) as *const __m256i;
                p30 = dot(p30, in3, *col3);
                p31 = dot(p31, in3, *col3.add(1));

                i += 4;
            }

            [
                _mm256_add_epi32(_mm256_add_epi32(p00, p10), _mm256_add_epi32(p20, p30)),
                _mm256_add_epi32(_mm256_add_epi32(p01, p11), _mm256_add_epi32(p21, p31)),
            ]
        }
    }

    /// Computes a 32×64 AVX2 forward pass from a packed YMM input in chunk
    /// order `[0, 2, 4, 6, 1, 3, 5, 7]`, returning 64 `i32` outputs in eight
    /// YMM registers.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn forward_avx2_32x64_regs<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        packed_input: std::arch::x86_64::__m256i,
    ) -> [std::arch::x86_64::__m256i; 8] {
        use crate::eval::util::{mm256_dpbusd_epi32, mm256_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;

        debug_assert_eq!(INPUT_DIMS, 32);
        debug_assert_eq!(OUTPUT_DIMS, 64);

        unsafe {
            let weights = self.weights_ptr();
            let bias = self.biases.as_ptr() as *const __m256i;

            let mut acc0 = _mm256_load_si256(bias);
            let mut acc1 = _mm256_load_si256(bias.add(1));
            let mut acc2 = _mm256_load_si256(bias.add(2));
            let mut acc3 = _mm256_load_si256(bias.add(3));
            let mut acc4 = _mm256_load_si256(bias.add(4));
            let mut acc5 = _mm256_load_si256(bias.add(5));
            let mut acc6 = _mm256_load_si256(bias.add(6));
            let mut acc7 = _mm256_load_si256(bias.add(7));

            macro_rules! accumulate_pass {
                ($packed:expr, $vnni:expr) => {{
                    let packed = $packed;
                    macro_rules! accumulate_chunk {
                        ($idx:expr, $input:expr) => {{
                            let input = $input;
                            let col = weights.add($idx * OUTPUT_DIMS * 4) as *const __m256i;
                            if $vnni {
                                acc0 = mm256_dpbusd_epi32::<true>(acc0, input, *col);
                                acc1 = mm256_dpbusd_epi32::<true>(acc1, input, *col.add(1));
                                acc2 = mm256_dpbusd_epi32::<true>(acc2, input, *col.add(2));
                                acc3 = mm256_dpbusd_epi32::<true>(acc3, input, *col.add(3));
                                acc4 = mm256_dpbusd_epi32::<true>(acc4, input, *col.add(4));
                                acc5 = mm256_dpbusd_epi32::<true>(acc5, input, *col.add(5));
                                acc6 = mm256_dpbusd_epi32::<true>(acc6, input, *col.add(6));
                                acc7 = mm256_dpbusd_epi32::<true>(acc7, input, *col.add(7));
                            } else {
                                acc0 = mm256_dpbusd_epi32_unsaturated(acc0, input, *col);
                                acc1 = mm256_dpbusd_epi32_unsaturated(acc1, input, *col.add(1));
                                acc2 = mm256_dpbusd_epi32_unsaturated(acc2, input, *col.add(2));
                                acc3 = mm256_dpbusd_epi32_unsaturated(acc3, input, *col.add(3));
                                acc4 = mm256_dpbusd_epi32_unsaturated(acc4, input, *col.add(4));
                                acc5 = mm256_dpbusd_epi32_unsaturated(acc5, input, *col.add(5));
                                acc6 = mm256_dpbusd_epi32_unsaturated(acc6, input, *col.add(6));
                                acc7 = mm256_dpbusd_epi32_unsaturated(acc7, input, *col.add(7));
                            }
                        }};
                    }

                    let lo256 = _mm256_permute2x128_si256::<0x00>(packed, packed);
                    accumulate_chunk!(0, _mm256_shuffle_epi32::<0x00>(lo256));
                    accumulate_chunk!(2, _mm256_shuffle_epi32::<0x55>(lo256));
                    accumulate_chunk!(4, _mm256_shuffle_epi32::<0xAA>(lo256));
                    accumulate_chunk!(6, _mm256_shuffle_epi32::<0xFF>(lo256));

                    let hi256 = _mm256_permute2x128_si256::<0x11>(packed, packed);
                    accumulate_chunk!(1, _mm256_shuffle_epi32::<0x00>(hi256));
                    accumulate_chunk!(3, _mm256_shuffle_epi32::<0x55>(hi256));
                    accumulate_chunk!(5, _mm256_shuffle_epi32::<0xAA>(hi256));
                    accumulate_chunk!(7, _mm256_shuffle_epi32::<0xFF>(hi256));
                }};
            }

            if UNSATURATED {
                accumulate_pass!(packed_input, false);
            } else if USE_VNNI {
                accumulate_pass!(packed_input, true);
            } else {
                // Pre-split `packed_input` once into `lo7` (`0..=127`) and `msb` (`{0, 128}`)
                // and loop over the 8 chunks so LLVM does not transpose-unroll and spill all
                // 16 broadcast vectors across the 8 output accumulators.
                #[repr(C, align(32))]
                struct SplitChunks {
                    lo7: [i32; 8],
                    msb: [i32; 8],
                }
                let highest_bit = _mm256_set1_epi8(0x80u8 as i8);
                let ones16 = _mm256_set1_epi16(1);
                let mut split = SplitChunks {
                    lo7: [0; 8],
                    msb: [0; 8],
                };
                _mm256_store_si256(
                    split.lo7.as_mut_ptr() as *mut __m256i,
                    _mm256_andnot_si256(highest_bit, packed_input),
                );
                _mm256_store_si256(
                    split.msb.as_mut_ptr() as *mut __m256i,
                    _mm256_and_si256(packed_input, highest_bit),
                );

                let mut slot = 0usize;
                while slot < 8 {
                    let idx = ((slot & 3) << 1) | (slot >> 2);
                    let col = weights.add(idx * OUTPUT_DIMS * 4) as *const __m256i;
                    let a_low7 = _mm256_set1_epi32(*split.lo7.as_ptr().add(slot));
                    let a_msb = _mm256_set1_epi32(*split.msb.as_ptr().add(slot));
                    macro_rules! dot_split {
                        ($acc:ident, $off:expr) => {{
                            let w = *col.add($off);
                            let lo = _mm256_madd_epi16(_mm256_maddubs_epi16(a_low7, w), ones16);
                            $acc = _mm256_add_epi32($acc, lo);
                            let hi = _mm256_madd_epi16(_mm256_maddubs_epi16(a_msb, w), ones16);
                            $acc = _mm256_add_epi32($acc, hi);
                        }};
                    }
                    dot_split!(acc0, 0);
                    dot_split!(acc1, 1);
                    dot_split!(acc2, 2);
                    dot_split!(acc3, 3);
                    dot_split!(acc4, 4);
                    dot_split!(acc5, 5);
                    dot_split!(acc6, 6);
                    dot_split!(acc7, 7);
                    slot += 1;
                }
            }

            [acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7]
        }
    }

    /// Runs the AVX2 accelerated forward pass, optionally using VNNI.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    fn forward_avx2<const USE_VNNI: bool, const UNSATURATED: bool>(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        use crate::eval::util::ceil_to_multiple;
        use crate::eval::util::clone_biases;
        use crate::eval::util::{mm256_dpbusd_epi32, mm256_dpbusd_epi32_unsaturated};
        use std::arch::x86_64::*;
        use std::mem::size_of;
        use std::ptr::copy_nonoverlapping;

        const OUTPUT_SIMD_WIDTH: usize = size_of::<__m256i>() / size_of::<i32>();
        const MAX_LANES: usize = 4;

        unsafe {
            let dot = |src: __m256i, a: __m256i, b: __m256i| {
                if UNSATURATED {
                    mm256_dpbusd_epi32_unsaturated(src, a, b)
                } else {
                    mm256_dpbusd_epi32::<USE_VNNI>(src, a, b)
                }
            };
            let num_chunks: usize = ceil_to_multiple(INPUT_DIMS, 8) / 4;
            let num_regs = (OUTPUT_DIMS / OUTPUT_SIMD_WIDTH).max(1);
            // Split partial sums break the `dpbusd` dependency chain across the
            // chunk loop. Integer add is associative, so the reduction below is
            // bit-identical to a single accumulator.
            let unroll = (8 / num_regs).clamp(1, MAX_LANES);

            let mut p0: Align64<[i32; OUTPUT_DIMS]> = Align64([0; OUTPUT_DIMS]);
            let mut p1: Align64<[i32; OUTPUT_DIMS]> = Align64([0; OUTPUT_DIMS]);
            let mut p2: Align64<[i32; OUTPUT_DIMS]> = Align64([0; OUTPUT_DIMS]);
            let mut p3: Align64<[i32; OUTPUT_DIMS]> = Align64([0; OUTPUT_DIMS]);
            let lanes: [*mut __m256i; MAX_LANES] = [
                p0.as_mut_ptr() as *mut __m256i,
                p1.as_mut_ptr() as *mut __m256i,
                p2.as_mut_ptr() as *mut __m256i,
                p3.as_mut_ptr() as *mut __m256i,
            ];

            let input32 = input.as_ptr() as *const i32;
            let weights = self.weights_ptr();

            let mut i = 0;
            while i + unroll <= num_chunks {
                for (u, &lane) in lanes[..unroll].iter().enumerate() {
                    let in0 = _mm256_set1_epi32(*input32.add(i + u));
                    let col0 = weights.add((i + u) * OUTPUT_DIMS * 4) as *const __m256i;
                    for j in 0..num_regs {
                        *lane.add(j) = dot(*lane.add(j), in0, *col0.add(j));
                    }
                }
                i += unroll;
            }
            while i < num_chunks {
                let in0 = _mm256_set1_epi32(*input32.add(i));
                let col0 = weights.add(i * OUTPUT_DIMS * 4) as *const __m256i;
                let lane = lanes[0];
                for j in 0..num_regs {
                    *lane.add(j) = dot(*lane.add(j), in0, *col0.add(j));
                }
                i += 1;
            }

            let mut acc: Align64<[i32; OUTPUT_DIMS]> = clone_biases(&self.biases);
            let acc_ptr = acc.as_mut_ptr() as *mut __m256i;
            for j in 0..num_regs {
                let mut s = *lanes[0].add(j);
                for &lane in &lanes[1..unroll] {
                    s = _mm256_add_epi32(s, *lane.add(j));
                }
                *acc_ptr.add(j) = _mm256_add_epi32(*acc_ptr.add(j), s);
            }

            copy_nonoverlapping(acc_ptr, output.as_mut_ptr() as *mut __m256i, num_regs);
        }
    }

    /// Runs the ARM NEON forward pass.
    ///
    /// Processes one input chunk of 4 `u8` values per outer iteration, broadcasting
    /// it into a `uint8x16_t` and accumulating 4 output neurons per inner `int32x4_t`
    /// register via `neon_dpbusd_s32`. Operates entirely within the pre-packed weight
    /// layout produced by `get_weight_index`, matching the AVX2 kernel.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    #[inline]
    fn forward_neon(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        use crate::eval::util::clone_biases;
        use crate::eval::util::neon_dpbusd_s32;
        use std::arch::aarch64::*;
        use std::ptr::copy_nonoverlapping;

        const OUTPUT_SIMD_WIDTH: usize = 4;

        unsafe {
            let mut acc: Align64<[i32; OUTPUT_DIMS]> = clone_biases(&self.biases);
            let acc_ptr = acc.as_mut_ptr() as *mut i32;

            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let num_regs = OUTPUT_DIMS / OUTPUT_SIMD_WIDTH;

            let input32 = input.as_ptr() as *const i32;
            for i in 0..num_chunks {
                let in0 = vreinterpretq_u8_s32(vld1q_dup_s32(input32.add(i)));
                let col0 = self.weights_ptr().add(i * OUTPUT_DIMS * 4);

                for j in 0..num_regs {
                    let a_ptr = acc_ptr.add(j * OUTPUT_SIMD_WIDTH);
                    let a = vld1q_s32(a_ptr);
                    let w = vld1q_s8(col0.add(j * 16));
                    let updated = neon_dpbusd_s32(a, in0, w);
                    vst1q_s32(a_ptr, updated);
                }
            }

            copy_nonoverlapping(
                acc_ptr as *const i32,
                output.as_mut_ptr() as *mut i32,
                OUTPUT_DIMS,
            );
        }
    }

    /// Runs the ARM NEON forward pass using `SDOT` (FEAT_DotProd) with sign-correction
    /// emulation of the missing `USDOT`.
    ///
    /// Picked when i8mm is unavailable but dotprod is present (e.g. Apple M1,
    /// Cortex-A76..A78, Neoverse N1).
    ///
    /// Splits the unsigned input `a` into its low 7 bits and its sign bit: the latter,
    /// reinterpreted as i8, contributes −128·msb·b under SDOT, which the final subtraction
    /// undoes to yield +128·msb·b. The split depends only on `a`, so it is hoisted out
    /// of the inner loop.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    fn forward_neon_dotprod(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        let num_regs = OUTPUT_DIMS / 4;
        if num_regs <= 4 {
            self.forward_neon_dotprod_deferred_sign_fix(input, output)
        } else if num_regs <= I8MM_MAX_REGS {
            self.forward_neon_dotprod_register_accumulators(input, output)
        } else {
            self.forward_neon_dotprod_memory_accumulators(input, output)
        }
    }

    #[allow(clippy::needless_range_loop)]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline(always)]
    fn forward_neon_dotprod_deferred_sign_fix(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        use std::arch::aarch64::*;

        unsafe {
            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let num_regs = OUTPUT_DIMS / 4;
            let high_bit = vdupq_n_u8(0x80);
            let weights_base = self.weights_ptr();
            let input_ptr = input.as_ptr();
            let input32 = input.as_ptr() as *const i32;
            let bias_ptr = self.biases.as_ptr();
            let out_ptr = output.as_mut_ptr() as *mut i32;
            let main_end = num_chunks & !3;

            let mut pos = [vdupq_n_s32(0); 4];
            let mut neg = [vdupq_n_s32(0); 4];
            for j in 0..num_regs {
                pos[j] = vld1q_s32(bias_ptr.add(j * 4));
            }

            let mut i = 0;
            while i < main_end {
                let input16 = vld1q_u8(input_ptr.add(i * 4));
                let a_low7_s8 = vreinterpretq_s8_u8(vbicq_u8(input16, high_bit));
                let a_msb_i8 = vreinterpretq_s8_u8(vandq_u8(input16, high_bit));

                macro_rules! accum_col {
                    ($offset:expr, $lane:literal) => {{
                        let col = weights_base.add((i + $offset) * OUTPUT_DIMS * 4);
                        for j in 0..num_regs {
                            let w = vld1q_s8(col.add(j * 16));
                            pos[j] = vdotq_laneq_s32::<$lane>(pos[j], w, a_low7_s8);
                            neg[j] = vdotq_laneq_s32::<$lane>(neg[j], w, a_msb_i8);
                        }
                    }};
                }

                accum_col!(0, 0);
                accum_col!(1, 1);
                accum_col!(2, 2);
                accum_col!(3, 3);
                i += 4;
            }

            while i < num_chunks {
                let in0 = vreinterpretq_u8_s32(vld1q_dup_s32(input32.add(i)));
                let a_low7_s8 = vreinterpretq_s8_u8(vbicq_u8(in0, high_bit));
                let a_msb_i8 = vreinterpretq_s8_u8(vandq_u8(in0, high_bit));
                let col0 = weights_base.add(i * OUTPUT_DIMS * 4);
                for j in 0..num_regs {
                    let w = vld1q_s8(col0.add(j * 16));
                    pos[j] = vdotq_s32(pos[j], w, a_low7_s8);
                    neg[j] = vdotq_s32(neg[j], w, a_msb_i8);
                }
                i += 1;
            }

            for j in 0..num_regs {
                vst1q_s32(out_ptr.add(j * 4), vsubq_s32(pos[j], neg[j]));
            }
        }
    }

    #[allow(clippy::needless_range_loop)]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline(always)]
    fn forward_neon_dotprod_register_accumulators(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        use crate::eval::util::neon_dpbusd_s32_dotprod;
        use std::arch::aarch64::*;

        unsafe {
            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let num_regs = OUTPUT_DIMS / 4;
            let high_bit = vdupq_n_u8(0x80);
            let weights_base = self.weights_ptr();
            let input_ptr = input.as_ptr();
            let input32 = input.as_ptr() as *const i32;
            let bias_ptr = self.biases.as_ptr();
            let out_ptr = output.as_mut_ptr() as *mut i32;
            let main_end = num_chunks & !3;

            let mut acc = [vdupq_n_s32(0); I8MM_MAX_REGS];
            for j in 0..num_regs {
                acc[j] = vld1q_s32(bias_ptr.add(j * 4));
            }

            let mut i = 0;
            while i < main_end {
                let input16 = vld1q_u8(input_ptr.add(i * 4));
                let a_low7_s8 = vreinterpretq_s8_u8(vbicq_u8(input16, high_bit));
                let a_msb_i8 = vreinterpretq_s8_u8(vandq_u8(input16, high_bit));

                let col0 = weights_base.add(i * OUTPUT_DIMS * 4);
                let col1 = weights_base.add((i + 1) * OUTPUT_DIMS * 4);
                let col2 = weights_base.add((i + 2) * OUTPUT_DIMS * 4);
                let col3 = weights_base.add((i + 3) * OUTPUT_DIMS * 4);

                for j in 0..num_regs {
                    let w0 = vld1q_s8(col0.add(j * 16));
                    let w1 = vld1q_s8(col1.add(j * 16));
                    let w2 = vld1q_s8(col2.add(j * 16));
                    let w3 = vld1q_s8(col3.add(j * 16));
                    let mut pos = acc[j];
                    let mut neg = vdupq_n_s32(0);
                    pos = vdotq_laneq_s32::<0>(pos, w0, a_low7_s8);
                    pos = vdotq_laneq_s32::<1>(pos, w1, a_low7_s8);
                    pos = vdotq_laneq_s32::<2>(pos, w2, a_low7_s8);
                    pos = vdotq_laneq_s32::<3>(pos, w3, a_low7_s8);
                    neg = vdotq_laneq_s32::<0>(neg, w0, a_msb_i8);
                    neg = vdotq_laneq_s32::<1>(neg, w1, a_msb_i8);
                    neg = vdotq_laneq_s32::<2>(neg, w2, a_msb_i8);
                    neg = vdotq_laneq_s32::<3>(neg, w3, a_msb_i8);
                    acc[j] = vsubq_s32(pos, neg);
                }
                i += 4;
            }

            while i < num_chunks {
                let in0 = vreinterpretq_u8_s32(vld1q_dup_s32(input32.add(i)));
                let col0 = weights_base.add(i * OUTPUT_DIMS * 4);
                for j in 0..num_regs {
                    let w = vld1q_s8(col0.add(j * 16));
                    acc[j] = neon_dpbusd_s32_dotprod(acc[j], in0, w);
                }
                i += 1;
            }

            for j in 0..num_regs {
                vst1q_s32(out_ptr.add(j * 4), acc[j]);
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline(always)]
    fn forward_neon_dotprod_memory_accumulators(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        use crate::eval::util::clone_biases;
        use crate::eval::util::neon_dpbusd_s32_dotprod;
        use std::arch::aarch64::*;
        use std::ptr::copy_nonoverlapping;

        const OUTPUT_SIMD_WIDTH: usize = 4;

        unsafe {
            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let num_regs = OUTPUT_DIMS / OUTPUT_SIMD_WIDTH;
            let high_bit = vdupq_n_u8(0x80);
            let weights_base = self.weights_ptr();
            let input_ptr = input.as_ptr();
            let input32 = input.as_ptr() as *const i32;
            let out_ptr = output.as_mut_ptr() as *mut i32;
            let main_end = num_chunks & !3;

            let mut acc: Align64<[i32; OUTPUT_DIMS]> = clone_biases(&self.biases);
            let acc_ptr = acc.as_mut_ptr() as *mut i32;

            let mut i = 0;
            while i < main_end {
                let input16 = vld1q_u8(input_ptr.add(i * 4));
                let a_low7_s8 = vreinterpretq_s8_u8(vbicq_u8(input16, high_bit));
                let a_msb_i8 = vreinterpretq_s8_u8(vandq_u8(input16, high_bit));

                let col0 = weights_base.add(i * OUTPUT_DIMS * 4);
                let col1 = weights_base.add((i + 1) * OUTPUT_DIMS * 4);
                let col2 = weights_base.add((i + 2) * OUTPUT_DIMS * 4);
                let col3 = weights_base.add((i + 3) * OUTPUT_DIMS * 4);

                for j in 0..num_regs {
                    let a_ptr = acc_ptr.add(j * OUTPUT_SIMD_WIDTH);
                    let mut pos = vld1q_s32(a_ptr);
                    let mut neg = vdupq_n_s32(0);
                    let w0 = vld1q_s8(col0.add(j * 16));
                    let w1 = vld1q_s8(col1.add(j * 16));
                    let w2 = vld1q_s8(col2.add(j * 16));
                    let w3 = vld1q_s8(col3.add(j * 16));
                    pos = vdotq_laneq_s32::<0>(pos, w0, a_low7_s8);
                    pos = vdotq_laneq_s32::<1>(pos, w1, a_low7_s8);
                    pos = vdotq_laneq_s32::<2>(pos, w2, a_low7_s8);
                    pos = vdotq_laneq_s32::<3>(pos, w3, a_low7_s8);
                    neg = vdotq_laneq_s32::<0>(neg, w0, a_msb_i8);
                    neg = vdotq_laneq_s32::<1>(neg, w1, a_msb_i8);
                    neg = vdotq_laneq_s32::<2>(neg, w2, a_msb_i8);
                    neg = vdotq_laneq_s32::<3>(neg, w3, a_msb_i8);
                    vst1q_s32(a_ptr, vsubq_s32(pos, neg));
                }
                i += 4;
            }

            while i < num_chunks {
                let in0 = vreinterpretq_u8_s32(vld1q_dup_s32(input32.add(i)));
                let col0 = weights_base.add(i * OUTPUT_DIMS * 4);
                for j in 0..num_regs {
                    let a_ptr = acc_ptr.add(j * OUTPUT_SIMD_WIDTH);
                    let a = vld1q_s32(a_ptr);
                    let w = vld1q_s8(col0.add(j * 16));
                    vst1q_s32(a_ptr, neon_dpbusd_s32_dotprod(a, in0, w));
                }
                i += 1;
            }

            copy_nonoverlapping(acc_ptr as *const i32, out_ptr, OUTPUT_DIMS);
        }
    }

    /// Runs the ARM NEON forward pass using the `USDOT` instruction via FEAT_I8MM.
    // Index loops are deliberate: `iter_mut().enumerate()` defeats register
    // promotion here (~2% slower), and the index drives the pointer math.
    #[allow(clippy::needless_range_loop)]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,i8mm")]
    #[inline]
    fn forward_neon_i8mm(
        &self,
        input: &Align64<[u8; PADDED_INPUT_DIMS]>,
        output: &mut Align64<[i32; PADDED_OUTPUT_DIMS]>,
    ) {
        use crate::eval::util::neon_dpbusd_s32_i8mm;
        use std::arch::aarch64::*;

        const OUTPUT_SIMD_WIDTH: usize = 4;
        unsafe {
            let num_chunks: usize = INPUT_DIMS.div_ceil(4);
            let num_regs = OUTPUT_DIMS / OUTPUT_SIMD_WIDTH;
            debug_assert!(num_regs <= I8MM_MAX_REGS);

            let weights_base = self.weights_ptr();
            let input_ptr = input.as_ptr();
            let input32 = input.as_ptr() as *const i32;
            let bias_ptr = self.biases.as_ptr();
            let out_ptr = output.as_mut_ptr() as *mut i32;
            let main_end = num_chunks & !3;

            if num_regs <= 4 {
                let mut p = [vdupq_n_s32(0); I8MM_MAX_REGS];
                for j in 0..num_regs {
                    p[j * 4] = vld1q_s32(bias_ptr.add(j * 4));
                }

                let mut i = 0;
                while i < main_end {
                    let input16 = vld1q_u8(input_ptr.add(i * 4));
                    let col0 = weights_base.add(i * OUTPUT_DIMS * 4);
                    let col1 = weights_base.add((i + 1) * OUTPUT_DIMS * 4);
                    let col2 = weights_base.add((i + 2) * OUTPUT_DIMS * 4);
                    let col3 = weights_base.add((i + 3) * OUTPUT_DIMS * 4);
                    for j in 0..num_regs {
                        let w0 = vld1q_s8(col0.add(j * 16));
                        let w1 = vld1q_s8(col1.add(j * 16));
                        let w2 = vld1q_s8(col2.add(j * 16));
                        let w3 = vld1q_s8(col3.add(j * 16));
                        p[j * 4] = vsudotq_laneq_s32::<0>(p[j * 4], w0, input16);
                        p[j * 4 + 1] = vsudotq_laneq_s32::<1>(p[j * 4 + 1], w1, input16);
                        p[j * 4 + 2] = vsudotq_laneq_s32::<2>(p[j * 4 + 2], w2, input16);
                        p[j * 4 + 3] = vsudotq_laneq_s32::<3>(p[j * 4 + 3], w3, input16);
                    }
                    i += 4;
                }

                while i < num_chunks {
                    let col0 = weights_base.add(i * OUTPUT_DIMS * 4);
                    if i * 4 + 16 <= PADDED_INPUT_DIMS {
                        let input16 = vld1q_u8(input_ptr.add(i * 4));
                        let mut j = 0;
                        while j + 1 < num_regs {
                            let w = vld1q_s8_x2(col0.add(j * 16));
                            p[j * 4] = vsudotq_laneq_s32::<0>(p[j * 4], w.0, input16);
                            p[(j + 1) * 4] = vsudotq_laneq_s32::<0>(p[(j + 1) * 4], w.1, input16);
                            j += 2;
                        }
                        if j < num_regs {
                            let w = vld1q_s8(col0.add(j * 16));
                            p[j * 4] = vsudotq_laneq_s32::<0>(p[j * 4], w, input16);
                        }
                    } else {
                        let in0 = vreinterpretq_u8_s32(vld1q_dup_s32(input32.add(i)));
                        for j in 0..num_regs {
                            let w = vld1q_s8(col0.add(j * 16));
                            p[j * 4] = neon_dpbusd_s32_i8mm(p[j * 4], in0, w);
                        }
                    }
                    i += 1;
                }

                for j in 0..num_regs {
                    let s = vaddq_s32(
                        vaddq_s32(p[j * 4], p[j * 4 + 1]),
                        vaddq_s32(p[j * 4 + 2], p[j * 4 + 3]),
                    );
                    vst1q_s32(out_ptr.add(j * 4), s);
                }
            } else {
                let mut acc = [vdupq_n_s32(0); I8MM_MAX_REGS];
                for j in 0..num_regs {
                    acc[j] = vld1q_s32(bias_ptr.add(j * 4));
                }

                let mut i = 0;
                while i < main_end {
                    let input16 = vld1q_u8(input_ptr.add(i * 4));
                    macro_rules! accum_col {
                        ($offset:expr, $lane:literal) => {{
                            let col = weights_base.add((i + $offset) * OUTPUT_DIMS * 4);
                            let mut j = 0;
                            while j + 1 < num_regs {
                                let w = vld1q_s8_x2(col.add(j * 16));
                                acc[j] = vsudotq_laneq_s32::<$lane>(acc[j], w.0, input16);
                                acc[j + 1] = vsudotq_laneq_s32::<$lane>(acc[j + 1], w.1, input16);
                                j += 2;
                            }
                            if j < num_regs {
                                let w = vld1q_s8(col.add(j * 16));
                                acc[j] = vsudotq_laneq_s32::<$lane>(acc[j], w, input16);
                            }
                        }};
                    }
                    accum_col!(0, 0);
                    accum_col!(1, 1);
                    accum_col!(2, 2);
                    accum_col!(3, 3);
                    i += 4;
                }

                while i < num_chunks {
                    let col0 = weights_base.add(i * OUTPUT_DIMS * 4);
                    let in0 = vreinterpretq_u8_s32(vld1q_dup_s32(input32.add(i)));
                    for j in 0..num_regs {
                        let w = vld1q_s8(col0.add(j * 16));
                        acc[j] = neon_dpbusd_s32_i8mm(acc[j], in0, w);
                    }
                    i += 1;
                }

                for j in 0..num_regs {
                    vst1q_s32(out_ptr.add(j * 4), acc[j]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use byteorder::{LittleEndian, WriteBytesExt};
    use std::io::Cursor;

    fn build_layer<const I: usize, const O: usize, const PI: usize, const PO: usize>(
        seed: i32,
    ) -> LinearLayer<I, O, PI, PO> {
        let weights = Align64([[0i8; O]; PI]);
        let mut layer = LinearLayer {
            biases: Align64([0; PO]),
            forward_fn: LinearLayer::<I, O, PI, PO>::select_forward_fn(weights.0.as_flattened()),
            weights,
        };

        for output_idx in 0..O {
            layer.biases[output_idx] = (output_idx as i32 * 101 + seed).rem_euclid(20_000) - 10_000;
            for input_idx in 0..I {
                let weight_idx = layer.get_packed_weight_index(input_idx, output_idx);
                layer.weights.0.as_flattened_mut()[weight_idx] =
                    ((output_idx as i32 * 37 + input_idx as i32 * 19 + seed).rem_euclid(255) - 127)
                        as i8;
            }
        }
        layer.forward_fn =
            LinearLayer::<I, O, PI, PO>::select_forward_fn(layer.weights.0.as_flattened());

        layer
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn saturation_bound_layer<const I: usize, const O: usize, const PI: usize, const PO: usize>()
    -> LinearLayer<I, O, PI, PO> {
        const PAIRS: [[i8; 2]; 4] = [[127, 1], [-128, 0], [64, 64], [-64, -64]];
        let mut layer = build_layer::<I, O, PI, PO>(0);
        for output_idx in 0..O {
            for input_idx in 0..I {
                let weight_idx = layer.get_packed_weight_index(input_idx, output_idx);
                layer.weights.0.as_flattened_mut()[weight_idx] =
                    PAIRS[(input_idx / 2 + output_idx) % 4][input_idx % 2];
            }
        }
        assert!(LinearLayer::<I, O, PI, PO>::pair_sums_fit_i16(
            layer.weights.0.as_flattened()
        ));
        layer.forward_fn =
            LinearLayer::<I, O, PI, PO>::select_forward_fn(layer.weights.0.as_flattened());
        layer
    }

    fn reference_forward<const I: usize, const O: usize, const PI: usize, const PO: usize>(
        layer: &LinearLayer<I, O, PI, PO>,
        input: &Align64<[u8; PI]>,
    ) -> [i32; O] {
        let mut output = [0; O];
        output.copy_from_slice(&layer.biases[..O]);
        let weights = layer.weights.0.as_flattened();

        for input_idx in 0..I {
            let input_value = i32::from(input[input_idx]);
            if input_value == 0 {
                continue;
            }
            for (output_idx, out) in output.iter_mut().enumerate() {
                let weight_idx = layer.get_packed_weight_index(input_idx, output_idx);
                *out = out.wrapping_add(input_value * i32::from(weights[weight_idx]));
            }
        }

        output
    }

    fn patterned_input<const I: usize, const PI: usize>(seed: usize) -> Align64<[u8; PI]> {
        let mut input = Align64([0; PI]);
        for (idx, value) in input.iter_mut().take(I).enumerate() {
            *value = ((idx * 53 + seed * 17 + 11) & 0xff) as u8;
        }
        for value in input.iter_mut().skip(I) {
            *value = 239;
        }
        input
    }

    fn assert_forward_matches_reference<
        const I: usize,
        const O: usize,
        const PI: usize,
        const PO: usize,
    >(
        seed: i32,
        input_seed: usize,
    ) {
        let layer = build_layer::<I, O, PI, PO>(seed);
        let input = patterned_input::<I, PI>(input_seed);
        let expected = reference_forward(&layer, &input);
        let mut actual = Align64([i32::MIN; PO]);

        layer.forward(&input, &mut actual);

        assert_eq!(&actual.as_ref()[..O], &expected);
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
    fn load_repackages_active_weights_and_consumes_serialized_padding() {
        const I: usize = 6;
        const O: usize = 3;
        const PI: usize = 8;
        const PO: usize = 8;
        let biases = [-100, 0, 250];
        let mut data = Vec::new();
        for bias in biases {
            data.write_i32::<LittleEndian>(bias).unwrap();
        }
        for conceptual_idx in 0..PI * O {
            data.write_i8(conceptual_idx as i8 - 40).unwrap();
        }
        data.push(99);

        let mut cursor = Cursor::new(data);
        let layer = LinearLayer::<I, O, PI, PO>::load(&mut cursor).unwrap();
        assert_eq!(cursor.read_u8().unwrap(), 99);

        assert_eq!(&layer.biases[..O], &biases);
        assert_eq!(&layer.biases[O..PO], &[0; PO - O]);
        for output_idx in 0..O {
            for input_idx in 0..PI {
                let conceptual_idx = output_idx * PI + input_idx;
                let packed_idx = layer.get_packed_weight_index(input_idx, output_idx);
                let expected = if input_idx < I {
                    conceptual_idx as i8 - 40
                } else {
                    0
                };
                assert_eq!(
                    layer.weights.0.as_flattened()[packed_idx],
                    expected,
                    "input {input_idx}, output {output_idx}",
                );
            }
        }
    }

    #[test]
    fn load_reports_truncated_biases_or_weights() {
        type Layer = LinearLayer<2, 2, 4, 4>;

        let mut missing_bias = Cursor::new(1i32.to_le_bytes().to_vec());
        assert!(Layer::load(&mut missing_bias).is_err());

        let mut missing_weight = Vec::new();
        missing_weight.write_i32::<LittleEndian>(1).unwrap();
        missing_weight.write_i32::<LittleEndian>(2).unwrap();
        missing_weight.extend([7u8; 7]);
        assert!(Layer::load(&mut Cursor::new(missing_weight)).is_err());
    }

    #[test]
    fn forward_scalar_wraps_on_i32_overflow() {
        let mut layer = build_layer::<1, 1, 4, 1>(0);
        layer.biases[0] = i32::MAX;
        layer.weights.0.as_flattened_mut()[0] = 1;
        let input = Align64([1, 0, 0, 0]);
        let mut output = Align64([0]);

        layer.forward_scalar(&input, &mut output);

        assert_eq!(output[0], i32::MIN);
    }

    #[test]
    fn forward_dispatch_matches_reference_with_main_chunks_and_padding() {
        assert_forward_matches_reference::<6, 3, 8, 8>(19, 2);
        assert_forward_matches_reference::<10, 8, 12, 8>(29, 5);
        assert_forward_matches_reference::<18, 8, 24, 8>(43, 3);
        assert_forward_matches_reference::<64, 16, 64, 16>(97, 11);
    }

    #[test]
    fn forward_ignores_serialized_padding_weights() {
        type Layer = LinearLayer<5, 16, 8, 32>;
        let mut data = Vec::new();
        for _ in 0..16 {
            data.extend(i32::MAX.to_le_bytes());
        }
        for _ in 0..16 {
            data.extend([0, 0, 0, 0, 1, 127, 128, 255]);
        }
        let layer = Layer::load(&mut Cursor::new(data)).unwrap();
        let input = Align64([0, 0, 0, 0, 1, 255, 128, 127]);
        let mut output = Align64([17; 32]);

        layer.forward(&input, &mut output);

        assert_eq!(&output[..16], &[i32::MIN; 16]);
        assert_eq!(&output[16..], &[17; 16]);
    }

    #[test]
    fn forward_dispatch_handles_more_than_64_outputs() {
        assert_forward_matches_reference::<18, 68, 24, 72>(91, 7);
    }

    #[test]
    fn forward_loaded_layers_match_row_major_reference() {
        fn run<const I: usize, const O: usize, const PI: usize, const PO: usize>() {
            for seed in 0..8 {
                let mut data = Vec::new();
                let mut output = Align64([17; PO]);
                let mut expected = [17; PO];
                let mut input = Align64([0; PI]);
                for (i, value) in input.iter_mut().enumerate() {
                    *value = match seed {
                        0 | 1 => u8::MAX,
                        _ => (i * 193 + seed * 61) as u8,
                    };
                }
                let biases: [i32; O] = std::array::from_fn(|row| match (row + seed) % 4 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => 0,
                    _ => -151,
                });
                for bias in biases {
                    data.extend(bias.to_le_bytes());
                }
                for (row, out) in expected[..O].iter_mut().enumerate() {
                    let mut sum = i64::from(biases[row]);
                    for (column, &value) in input.iter().enumerate() {
                        let weight = match seed {
                            0 => i8::MIN,
                            1 => i8::MAX,
                            _ => (row * 13 + column * 29 + seed * 17) as i8,
                        };
                        data.push(weight as u8);
                        if column < I {
                            sum += i64::from(value) * i64::from(weight);
                        }
                    }
                    *out = sum as i32;
                }
                let layer = LinearLayer::<I, O, PI, PO>::load(&mut Cursor::new(data)).unwrap();
                layer.forward(&input, &mut output);
                assert_eq!(output.0, expected, "shape {I}x{O}, seed {seed}");
            }
        }

        use super::super::{
            L1_FEATURE_DIMS, L1_OUTPUT_DIMS, L2_INPUT_DIMS, L2_OUTPUT_DIMS, L2_PADDED_INPUT_DIMS,
            L2_PADDED_OUTPUT_DIMS,
        };
        run::<L1_FEATURE_DIMS, L1_OUTPUT_DIMS, L1_FEATURE_DIMS, L1_OUTPUT_DIMS>();
        run::<L2_INPUT_DIMS, L2_OUTPUT_DIMS, L2_PADDED_INPUT_DIMS, L2_PADDED_OUTPUT_DIMS>();
        run::<18, 48, 24, 56>();
        run::<23, 8, 24, 8>();
        run::<10, 8, 12, 8>();
        run::<18, 68, 24, 72>();
        run::<7, 3, 8, 5>();
        run::<0, 16, 0, 16>();
        run::<3, 0, 8, 8>();
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon_forward_kernels_match_reference_for_main_and_remainder_chunks() {
        fn run<const I: usize, const O: usize, const PI: usize, const PO: usize>(
            seed: i32,
            input_seed: usize,
        ) {
            let layer = build_layer::<I, O, PI, PO>(seed);
            let input = patterned_input::<I, PI>(input_seed);
            let expected = reference_forward(&layer, &input);
            let mut actual = Align64([0; PO]);

            unsafe { layer.forward_neon(&input, &mut actual) };
            assert_eq!(&actual.as_ref()[..O], &expected, "neon");

            if std::arch::is_aarch64_feature_detected!("dotprod") {
                let mut dotprod = Align64([0; PO]);
                unsafe { layer.forward_neon_dotprod(&input, &mut dotprod) };
                assert_eq!(&dotprod.as_ref()[..O], &expected, "dotprod");
            }

            if std::arch::is_aarch64_feature_detected!("i8mm") {
                let mut i8mm = Align64([0; PO]);
                unsafe { layer.forward_neon_i8mm(&input, &mut i8mm) };
                assert_eq!(&i8mm.as_ref()[..O], &expected, "i8mm");
            }
        }

        run::<18, 8, 24, 8>(23, 5);
        run::<18, 12, 24, 12>(31, 9);
        run::<18, 12, 32, 12>(37, 11);
        run::<64, 16, 64, 16>(71, 13);
        run::<257, 16, 288, 32>(103, 17);
        run::<32, 20, 32, 20>(41, 19);
        run::<18, 20, 24, 20>(47, 23);
        run::<32, 64, 32, 64>(51, 7);
        run::<18, 64, 24, 64>(89, 3);
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn avx2_forward_kernels_match_reference() {
        fn run<const I: usize, const O: usize, const PI: usize, const PO: usize>(
            seed: i32,
            input_seed: usize,
        ) {
            let layer = build_layer::<I, O, PI, PO>(seed);
            let input = patterned_input::<I, PI>(input_seed);
            let expected = reference_forward(&layer, &input);
            let mut actual = Align64([0; PO]);

            unsafe { layer.forward_avx2_no_vnni(&input, &mut actual) };
            assert_eq!(&actual.as_ref()[..O], &expected, "avx2");

            if std::arch::is_x86_feature_detected!("avxvnni") {
                let mut vnni = Align64([0; PO]);
                unsafe { layer.forward_avx2_vnni(&input, &mut vnni) };
                assert_eq!(&vnni.as_ref()[..O], &expected, "avx2 vnni");
            }
        }

        fn run_unsaturated<const I: usize, const O: usize, const PI: usize, const PO: usize>() {
            let layer = saturation_bound_layer::<I, O, PI, PO>();
            let input = Align64([255; PI]);
            let expected = reference_forward(&layer, &input);
            let mut actual = Align64([0; PO]);

            unsafe { layer.forward_avx2_no_vnni_unsaturated(&input, &mut actual) };
            assert_eq!(&actual.as_ref()[..O], &expected, "avx2 unsaturated");

            let mut dispatched = Align64([0; PO]);
            layer.forward(&input, &mut dispatched);
            assert_eq!(&dispatched.as_ref()[..O], &expected, "avx2 dispatch");
        }

        run::<18, 8, 24, 8>(23, 5);
        run::<64, 8, 64, 8>(71, 13);
        run::<64, 16, 64, 16>(71, 13);
        run::<32, 64, 32, 64>(51, 7);
        run_unsaturated::<18, 8, 24, 8>();
        run_unsaturated::<257, 16, 288, 32>();
        run_unsaturated::<32, 64, 32, 64>();
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn pair_sums_fit_i16_accepts_only_pairs_within_the_saturation_bound() {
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
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn pair_sums_fit_i16_pairs_bytes_from_even_offsets() {
        type Layer = LinearLayer<4, 8, 8, 8>;

        assert!(Layer::pair_sums_fit_i16(&[1, 127, 127, 1]));
        assert!(!Layer::pair_sums_fit_i16(&[0, 0, 127, 127]));
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn avx512_forward_kernels_match_reference() {
        fn run<const I: usize, const O: usize, const PI: usize, const PO: usize>(
            seed: i32,
            input_seed: usize,
        ) {
            let layer = build_layer::<I, O, PI, PO>(seed);
            let input = patterned_input::<I, PI>(input_seed);
            let expected = reference_forward(&layer, &input);
            let mut actual = Align64([0; PO]);

            unsafe { layer.forward_avx512_no_vnni(&input, &mut actual) };
            assert_eq!(&actual.as_ref()[..O], &expected, "avx512");

            if std::arch::is_x86_feature_detected!("avx512vnni") {
                let mut vnni = Align64([0; PO]);
                unsafe { layer.forward_avx512_vnni(&input, &mut vnni) };
                assert_eq!(&vnni.as_ref()[..O], &expected, "avx512 vnni");
            }
        }

        fn run_unsaturated<const I: usize, const O: usize, const PI: usize, const PO: usize>() {
            let layer = saturation_bound_layer::<I, O, PI, PO>();
            let input = Align64([255; PI]);
            let expected = reference_forward(&layer, &input);
            let mut actual = Align64([0; PO]);

            unsafe { layer.forward_avx512_no_vnni_unsaturated(&input, &mut actual) };
            assert_eq!(&actual.as_ref()[..O], &expected, "avx512 unsaturated");

            let mut dispatched = Align64([0; PO]);
            layer.forward(&input, &mut dispatched);
            assert_eq!(&dispatched.as_ref()[..O], &expected, "avx512 dispatch");
        }

        run::<18, 16, 24, 16>(23, 5);
        run::<64, 16, 64, 16>(71, 13);
        run::<32, 64, 32, 64>(51, 7);
        run::<18, 64, 24, 64>(89, 3);
        run_unsaturated::<257, 16, 288, 32>();
        run_unsaturated::<32, 64, 32, 64>();
        run_unsaturated::<18, 64, 24, 64>();
    }
}
