//! Small neural network for endgame evaluation.
//!
//! This module implements a lightweight neural network optimized for evaluating
//! positions in the endgame phase (ply 30-59).

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use byteorder::{LittleEndian, ReadBytesExt};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use crate::eval::pattern_feature::PATTERN_FEATURE_OFFSETS;
use crate::eval::pattern_feature::{INPUT_FEATURE_DIMS, NUM_PATTERN_FEATURES, PatternFeature};
use crate::eval::util::{accumulate_scalar, expect_end_of_weights};
use crate::score::Score;
use crate::util::align::Align64;
use crate::util::aligned_buffer::AlignedBuffer;

/// Hidden layer dimension.
const PA_OUTPUT_DIMS: usize = 128;
const _: () = assert!(NUM_PATTERN_FEATURES == 32);

/// Fixed-point scaling factor for output weights (divide by 2^8).
const OUTPUT_WEIGHT_SCALE_BITS: u32 = 8;

/// Number of input layers, each covering a segment of endgame plies.
const NUM_INPUT_LAYERS: usize = 3;

/// Number of output layers (one per endgame ply from 30 to 59).
const NUM_OUTPUT_LAYERS: usize = 30;

/// The ply at which the endgame phase begins.
pub(crate) const ENDGAME_START_PLY: usize = 30;

/// Number of plies each input layer covers (30 / 3 = 10 plies per layer).
const INPUT_LAYER_SEGMENT_SIZE: usize = NUM_OUTPUT_LAYERS / NUM_INPUT_LAYERS;

/// Maximum value for clamped ReLU activation (10-bit precision, 2^10 - 1).
const ACTIVATION_CLAMP_MAX: i16 = 1023;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const CHUNK_OFFSET_META: [u64; NUM_PATTERN_FEATURES / 4] = {
    let mut meta = [0u64; NUM_PATTERN_FEATURES / 4];
    let mut chunk = 0;
    while chunk < NUM_PATTERN_FEATURES / 4 {
        let base = PATTERN_FEATURE_OFFSETS[chunk * 4];
        let step = PATTERN_FEATURE_OFFSETS[chunk * 4 + 1] - base;
        assert!(PATTERN_FEATURE_OFFSETS[chunk * 4 + 2] == base + step * 2);
        assert!(PATTERN_FEATURE_OFFSETS[chunk * 4 + 3] == base + step * 3);
        assert!(base <= u32::MAX as usize && step <= u32::MAX as usize);
        meta[chunk] = (base as u64) | ((step as u64) << 32);
        chunk += 1;
    }
    meta
};

/// Input layer for the small network.
#[derive(Debug)]
struct InputLayer {
    biases: Align64<[i16; PA_OUTPUT_DIMS]>,
    weights: AlignedBuffer<i16>,
}

impl InputLayer {
    fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let mut biases = Align64([0i16; PA_OUTPUT_DIMS]);
        let mut weights = AlignedBuffer::<i16>::from_elem(0, INPUT_FEATURE_DIMS * PA_OUTPUT_DIMS);

        reader.read_i16_into::<LittleEndian>(biases.as_mut_slice())?;
        reader.read_i16_into::<LittleEndian>(weights.as_mut_slice())?;

        Ok(Self { biases, weights })
    }
}

/// Output layer for the small network.
#[derive(Debug)]
struct OutputLayer {
    bias: i32,
    weights: Align64<[i16; PA_OUTPUT_DIMS]>,
}

impl OutputLayer {
    fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let bias = reader.read_i32::<LittleEndian>()?;

        let mut weights = Align64([0i16; PA_OUTPUT_DIMS]);
        reader.read_i16_into::<LittleEndian>(weights.as_mut_slice())?;

        Ok(Self { bias, weights })
    }
}

/// Small neural network optimized for endgame positions.
pub struct NetworkSmall {
    input_layers: Box<[InputLayer; NUM_INPUT_LAYERS]>,
    output_layers: Box<[OutputLayer; NUM_OUTPUT_LAYERS]>,
    forward_fn: unsafe fn(&PatternFeature, &InputLayer, &OutputLayer) -> i32,
}

impl NetworkSmall {
    /// Creates a new small network from a zstd-compressed weights file.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the file cannot be opened or the weights are malformed.
    pub fn new(file_path: &Path) -> io::Result<Self> {
        let file = File::open(file_path)?;
        let reader = BufReader::new(file);
        Self::from_reader(reader)
    }

    /// Creates a new small network from a zstd-compressed in-memory blob.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the weights are malformed.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let cursor = io::Cursor::new(bytes);
        Self::from_reader(cursor)
    }

    fn from_reader<R: Read>(reader: R) -> io::Result<Self> {
        let mut decoder = zstd::stream::read::Decoder::new(reader)?;

        let mut input_layers = Vec::with_capacity(NUM_INPUT_LAYERS);
        for _ in 0..NUM_INPUT_LAYERS {
            let input_layer = InputLayer::load(&mut decoder)?;
            input_layers.push(input_layer);
        }

        let mut output_layers = Vec::with_capacity(NUM_OUTPUT_LAYERS);
        for _ in 0..NUM_OUTPUT_LAYERS {
            let output_layer = OutputLayer::load(&mut decoder)?;
            output_layers.push(output_layer);
        }
        expect_end_of_weights(&mut decoder)?;
        let (Ok(input_layers), Ok(output_layers)) =
            (Box::try_from(input_layers), Box::try_from(output_layers))
        else {
            unreachable!()
        };

        // Select the optimal forward implementation at load time
        let forward_fn = Self::select_forward_fn();

        Ok(NetworkSmall {
            input_layers,
            output_layers,
            forward_fn,
        })
    }

    /// Selects the optimal forward implementation based on CPU features.
    fn select_forward_fn() -> unsafe fn(&PatternFeature, &InputLayer, &OutputLayer) -> i32 {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => {
                if is_x86_feature_detected!("avx512vnni") {
                    Self::forward_avx512_vnni
                } else {
                    Self::forward_avx512_no_vnni
                }
            }
            all(target_arch = "x86_64", target_feature = "avx2") => {
                if is_x86_feature_detected!("avxvnni") {
                    Self::forward_avx2_vnni
                } else {
                    Self::forward_avx2_no_vnni
                }
            }
            all(target_arch = "aarch64", target_feature = "neon") => Self::forward_neon,
            _ => Self::forward_scalar_wrapper,
        }
    }

    /// Evaluates a position using the small network.
    ///
    /// Faster but less accurate than the main [`Network`](super::network::Network).
    ///
    /// # Panics
    ///
    /// Panics if `ply` is outside the endgame range `[30, 60)`.
    #[inline(always)]
    pub fn evaluate(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        debug_assert!(ply >= ENDGAME_START_PLY);
        debug_assert!(ply < ENDGAME_START_PLY + NUM_OUTPUT_LAYERS);

        let ply_offset = ply - ENDGAME_START_PLY;
        let input_layer_index = ply_offset / INPUT_LAYER_SEGMENT_SIZE;
        let input_layer = &self.input_layers[input_layer_index];

        let output_layer = &self.output_layers[ply_offset];

        let sum = unsafe { (self.forward_fn)(pattern_feature, input_layer, output_layer) };
        let score = (sum.wrapping_add(output_layer.bias) >> OUTPUT_WEIGHT_SCALE_BITS)
            .clamp(-Score::INF.value(), Score::INF.value());
        let score = Score::from_raw(score);

        score.clamp(Score::MIN + 1, Score::MAX - 1)
    }

    /// Computes the forward pass using the scalar fallback wrapper.
    ///
    /// # Safety
    ///
    /// This wrapper has no additional safety requirements; it exists only to
    /// match the `unsafe fn` signature of the SIMD forward implementations.
    #[allow(dead_code)]
    unsafe fn forward_scalar_wrapper(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        Self::forward_scalar(pattern_feature, input_layer, output_layer)
    }

    /// Computes the forward pass on AVX-512 using VNNI instructions (`VPDPWSSD`).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw,avx512vnni")]
    fn forward_avx512_vnni(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        Self::forward_avx512::<true>(pattern_feature, input_layer, output_layer)
    }

    /// Computes the forward pass on AVX-512 without VNNI (emulated via `VPMADDWD` + `VPADDD`).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    fn forward_avx512_no_vnni(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        Self::forward_avx512::<false>(pattern_feature, input_layer, output_layer)
    }

    /// Computes the forward pass on AVX2 with VNNI.
    ///
    /// Selected at runtime if CPU supports AVXVNNI.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(dead_code)]
    fn forward_avx2_vnni(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        Self::forward_avx2::<true>(pattern_feature, input_layer, output_layer)
    }

    /// Computes the forward pass on AVX2 without VNNI.
    ///
    /// Selected at runtime as fallback.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    fn forward_avx2_no_vnni(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        Self::forward_avx2::<false>(pattern_feature, input_layer, output_layer)
    }

    /// Computes the forward pass using the scalar fallback for non-SIMD architectures or testing.
    fn forward_scalar(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        let mut acc = input_layer.biases.0;
        accumulate_scalar(pattern_feature, &input_layer.weights, &mut acc);

        // Apply squared clipped ReLU and compute dot product with output weights
        let mut output = 0i32;
        for (value, &weight) in acc.iter().zip(output_layer.weights.iter()) {
            if *value > 0 {
                let clamped = i32::from((*value).min(ACTIVATION_CLAMP_MAX));
                let activation = (clamped * clamped) >> 10;
                output = output.wrapping_add(activation * (weight as i32));
            }
        }

        output
    }

    /// Computes the forward pass using the AVX-512 implementation.
    ///
    /// # Algorithm
    ///
    /// 1. Accumulate input weights based on pattern features
    /// 2. Clamp values to [0, 1023] (10-bit range)
    /// 3. Apply squared activation: `(v << 6) * v >> 16` = `v^2 >> 10`
    /// 4. Compute dot product with output weights
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    #[inline]
    fn forward_avx512<const USE_VNNI: bool>(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        use crate::eval::util::mm512_dpwssd_epi32;
        use std::arch::x86_64::*;

        // Compile-time assertion: AVX-512 uses 4 registers (512-bit each) for 128 dimensions
        const NUM_REGS: usize = PA_OUTPUT_DIMS / 32;
        const _: () = assert!(NUM_REGS == 4, "AVX-512 implementation assumes 4 registers");

        let weights_ptr = input_layer.weights.as_ptr() as *const __m512i;
        let bias_ptr = input_layer.biases.as_ptr() as *const __m512i;

        unsafe {
            let mut acc0 = _mm512_load_si512(bias_ptr);
            let mut acc1 = _mm512_load_si512(bias_ptr.add(1));
            let mut acc2 = _mm512_load_si512(bias_ptr.add(2));
            let mut acc3 = _mm512_load_si512(bias_ptr.add(3));

            macro_rules! accumulate_4 {
                ($base:expr) => {{
                    let idx0 = pattern_feature.row($base) * NUM_REGS;
                    let idx1 = pattern_feature.row($base + 1) * NUM_REGS;
                    let idx2 = pattern_feature.row($base + 2) * NUM_REGS;
                    let idx3 = pattern_feature.row($base + 3) * NUM_REGS;

                    let w0 = _mm512_load_si512(weights_ptr.add(idx0));
                    let w1 = _mm512_load_si512(weights_ptr.add(idx1));
                    let w2 = _mm512_load_si512(weights_ptr.add(idx2));
                    let w3 = _mm512_load_si512(weights_ptr.add(idx3));
                    let sum01 = _mm512_add_epi16(w0, w1);
                    let sum23 = _mm512_add_epi16(w2, w3);
                    let sum = _mm512_add_epi16(sum01, sum23);
                    acc0 = _mm512_add_epi16(acc0, sum);

                    let w0 = _mm512_load_si512(weights_ptr.add(idx0 + 1));
                    let w1 = _mm512_load_si512(weights_ptr.add(idx1 + 1));
                    let w2 = _mm512_load_si512(weights_ptr.add(idx2 + 1));
                    let w3 = _mm512_load_si512(weights_ptr.add(idx3 + 1));
                    let sum01 = _mm512_add_epi16(w0, w1);
                    let sum23 = _mm512_add_epi16(w2, w3);
                    let sum = _mm512_add_epi16(sum01, sum23);
                    acc1 = _mm512_add_epi16(acc1, sum);

                    let w0 = _mm512_load_si512(weights_ptr.add(idx0 + 2));
                    let w1 = _mm512_load_si512(weights_ptr.add(idx1 + 2));
                    let w2 = _mm512_load_si512(weights_ptr.add(idx2 + 2));
                    let w3 = _mm512_load_si512(weights_ptr.add(idx3 + 2));
                    let sum01 = _mm512_add_epi16(w0, w1);
                    let sum23 = _mm512_add_epi16(w2, w3);
                    let sum = _mm512_add_epi16(sum01, sum23);
                    acc2 = _mm512_add_epi16(acc2, sum);

                    let w0 = _mm512_load_si512(weights_ptr.add(idx0 + 3));
                    let w1 = _mm512_load_si512(weights_ptr.add(idx1 + 3));
                    let w2 = _mm512_load_si512(weights_ptr.add(idx2 + 3));
                    let w3 = _mm512_load_si512(weights_ptr.add(idx3 + 3));
                    let sum01 = _mm512_add_epi16(w0, w1);
                    let sum23 = _mm512_add_epi16(w2, w3);
                    let sum = _mm512_add_epi16(sum01, sum23);
                    acc3 = _mm512_add_epi16(acc3, sum);
                }};
            }

            accumulate_4!(0);
            accumulate_4!(4);
            accumulate_4!(8);
            accumulate_4!(12);
            accumulate_4!(16);
            accumulate_4!(20);
            accumulate_4!(24);
            accumulate_4!(28);

            // Clamp values to [0, ACTIVATION_CLAMP_MAX] for squared clipped ReLU
            let zero = _mm512_setzero_si512();
            let clamp_max = _mm512_set1_epi16(ACTIVATION_CLAMP_MAX);

            let v0 = _mm512_min_epi16(_mm512_max_epi16(acc0, zero), clamp_max);
            let v1 = _mm512_min_epi16(_mm512_max_epi16(acc1, zero), clamp_max);
            let v2 = _mm512_min_epi16(_mm512_max_epi16(acc2, zero), clamp_max);
            let v3 = _mm512_min_epi16(_mm512_max_epi16(acc3, zero), clamp_max);

            // Squared activation: (v << SHIFT) * v >> 16 = v^2 >> 10
            const SHIFT: u32 = 6;
            let act0 = _mm512_mulhi_epu16(_mm512_slli_epi16(v0, SHIFT), v0);
            let act1 = _mm512_mulhi_epu16(_mm512_slli_epi16(v1, SHIFT), v1);
            let act2 = _mm512_mulhi_epu16(_mm512_slli_epi16(v2, SHIFT), v2);
            let act3 = _mm512_mulhi_epu16(_mm512_slli_epi16(v3, SHIFT), v3);

            let out_w_ptr = output_layer.weights.as_ptr() as *const __m512i;
            let ow0 = _mm512_load_si512(out_w_ptr);
            let ow1 = _mm512_load_si512(out_w_ptr.add(1));
            let ow2 = _mm512_load_si512(out_w_ptr.add(2));
            let ow3 = _mm512_load_si512(out_w_ptr.add(3));

            let out0 = mm512_dpwssd_epi32::<USE_VNNI>(_mm512_setzero_si512(), act0, ow0);
            let out1 = mm512_dpwssd_epi32::<USE_VNNI>(_mm512_setzero_si512(), act1, ow1);
            let out2 = mm512_dpwssd_epi32::<USE_VNNI>(_mm512_setzero_si512(), act2, ow2);
            let out3 = mm512_dpwssd_epi32::<USE_VNNI>(_mm512_setzero_si512(), act3, ow3);

            let sum01 = _mm512_add_epi32(out0, out1);
            let sum23 = _mm512_add_epi32(out2, out3);
            _mm512_reduce_add_epi32(_mm512_add_epi32(sum01, sum23))
        }
    }

    /// Computes the forward pass using the AVX2 implementation.
    ///
    /// # Algorithm
    ///
    /// 1. Accumulate input weights based on pattern features
    /// 2. Clamp values to [0, 1023] (10-bit range)
    /// 3. Apply squared activation: `(v << 6) * v >> 16` = `v^2 >> 10`
    /// 4. Compute dot product with output weights
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    fn forward_avx2<const USE_VNNI: bool>(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        use crate::eval::util::mm256_dpwssd_epi32;
        use std::arch::x86_64::*;

        // Compile-time assertion: AVX2 uses 8 registers (256-bit each) for 128 dimensions
        const NUM_REGS: usize = PA_OUTPUT_DIMS / 16;
        const _: () = assert!(NUM_REGS == 8, "AVX2 implementation assumes 8 registers");

        let weights_ptr = input_layer.weights.as_ptr() as *const __m256i;
        let bias_ptr = input_layer.biases.as_ptr() as *const __m256i;

        unsafe {
            use crate::eval::util::m256_hadd;

            let mut acc0 = _mm256_load_si256(bias_ptr);
            let mut acc1 = _mm256_load_si256(bias_ptr.add(1));
            let mut acc2 = _mm256_load_si256(bias_ptr.add(2));
            let mut acc3 = _mm256_load_si256(bias_ptr.add(3));
            let mut acc4 = _mm256_load_si256(bias_ptr.add(4));
            let mut acc5 = _mm256_load_si256(bias_ptr.add(5));
            let mut acc6 = _mm256_load_si256(bias_ptr.add(6));
            let mut acc7 = _mm256_load_si256(bias_ptr.add(7));

            macro_rules! accumulate_4 {
                ($base:expr) => {{
                    let idx0 = pattern_feature.row($base) * NUM_REGS;
                    let idx1 = pattern_feature.row($base + 1) * NUM_REGS;
                    let idx2 = pattern_feature.row($base + 2) * NUM_REGS;
                    let idx3 = pattern_feature.row($base + 3) * NUM_REGS;

                    macro_rules! accumulate_reg {
                        ($j:expr, $acc:ident) => {{
                            let w0 = _mm256_load_si256(weights_ptr.add(idx0 + $j));
                            let w1 = _mm256_load_si256(weights_ptr.add(idx1 + $j));
                            let w2 = _mm256_load_si256(weights_ptr.add(idx2 + $j));
                            let w3 = _mm256_load_si256(weights_ptr.add(idx3 + $j));
                            let sum01 = _mm256_add_epi16(w0, w1);
                            let sum23 = _mm256_add_epi16(w2, w3);
                            let sum = _mm256_add_epi16(sum01, sum23);
                            $acc = _mm256_add_epi16($acc, sum);
                        }};
                    }

                    accumulate_reg!(0, acc0);
                    accumulate_reg!(1, acc1);
                    accumulate_reg!(2, acc2);
                    accumulate_reg!(3, acc3);
                    accumulate_reg!(4, acc4);
                    accumulate_reg!(5, acc5);
                    accumulate_reg!(6, acc6);
                    accumulate_reg!(7, acc7);
                }};
            }

            accumulate_4!(0);
            accumulate_4!(4);
            accumulate_4!(8);
            accumulate_4!(12);
            accumulate_4!(16);
            accumulate_4!(20);
            accumulate_4!(24);
            accumulate_4!(28);

            // Clamp values to [0, ACTIVATION_CLAMP_MAX] for squared clipped ReLU
            let zero = _mm256_setzero_si256();
            let clamp_max = _mm256_set1_epi16(ACTIVATION_CLAMP_MAX);

            let v0 = _mm256_min_epi16(_mm256_max_epi16(acc0, zero), clamp_max);
            let v1 = _mm256_min_epi16(_mm256_max_epi16(acc1, zero), clamp_max);
            let v2 = _mm256_min_epi16(_mm256_max_epi16(acc2, zero), clamp_max);
            let v3 = _mm256_min_epi16(_mm256_max_epi16(acc3, zero), clamp_max);
            let v4 = _mm256_min_epi16(_mm256_max_epi16(acc4, zero), clamp_max);
            let v5 = _mm256_min_epi16(_mm256_max_epi16(acc5, zero), clamp_max);
            let v6 = _mm256_min_epi16(_mm256_max_epi16(acc6, zero), clamp_max);
            let v7 = _mm256_min_epi16(_mm256_max_epi16(acc7, zero), clamp_max);

            // Squared activation: (v << SHIFT) * v >> 16 = v^2 >> 10
            const SHIFT: i32 = 6;
            let act0 = _mm256_mulhi_epu16(_mm256_slli_epi16(v0, SHIFT), v0);
            let act1 = _mm256_mulhi_epu16(_mm256_slli_epi16(v1, SHIFT), v1);
            let act2 = _mm256_mulhi_epu16(_mm256_slli_epi16(v2, SHIFT), v2);
            let act3 = _mm256_mulhi_epu16(_mm256_slli_epi16(v3, SHIFT), v3);
            let act4 = _mm256_mulhi_epu16(_mm256_slli_epi16(v4, SHIFT), v4);
            let act5 = _mm256_mulhi_epu16(_mm256_slli_epi16(v5, SHIFT), v5);
            let act6 = _mm256_mulhi_epu16(_mm256_slli_epi16(v6, SHIFT), v6);
            let act7 = _mm256_mulhi_epu16(_mm256_slli_epi16(v7, SHIFT), v7);

            let out_w_ptr = output_layer.weights.as_ptr() as *const __m256i;

            let out0 = mm256_dpwssd_epi32::<USE_VNNI>(
                _mm256_setzero_si256(),
                act0,
                _mm256_load_si256(out_w_ptr),
            );
            let out1 = mm256_dpwssd_epi32::<USE_VNNI>(
                _mm256_setzero_si256(),
                act1,
                _mm256_load_si256(out_w_ptr.add(1)),
            );
            let out2 = mm256_dpwssd_epi32::<USE_VNNI>(
                _mm256_setzero_si256(),
                act2,
                _mm256_load_si256(out_w_ptr.add(2)),
            );
            let out3 = mm256_dpwssd_epi32::<USE_VNNI>(
                _mm256_setzero_si256(),
                act3,
                _mm256_load_si256(out_w_ptr.add(3)),
            );
            let out4 = mm256_dpwssd_epi32::<USE_VNNI>(
                _mm256_setzero_si256(),
                act4,
                _mm256_load_si256(out_w_ptr.add(4)),
            );
            let out5 = mm256_dpwssd_epi32::<USE_VNNI>(
                _mm256_setzero_si256(),
                act5,
                _mm256_load_si256(out_w_ptr.add(5)),
            );
            let out6 = mm256_dpwssd_epi32::<USE_VNNI>(
                _mm256_setzero_si256(),
                act6,
                _mm256_load_si256(out_w_ptr.add(6)),
            );
            let out7 = mm256_dpwssd_epi32::<USE_VNNI>(
                _mm256_setzero_si256(),
                act7,
                _mm256_load_si256(out_w_ptr.add(7)),
            );

            let sum01 = _mm256_add_epi32(out0, out1);
            let sum23 = _mm256_add_epi32(out2, out3);
            let sum45 = _mm256_add_epi32(out4, out5);
            let sum67 = _mm256_add_epi32(out6, out7);
            let combined = _mm256_add_epi32(
                _mm256_add_epi32(sum01, sum23),
                _mm256_add_epi32(sum45, sum67),
            );

            m256_hadd(combined)
        }
    }

    /// Computes the forward pass using the NEON implementation.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    #[inline]
    fn forward_neon(
        pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        use std::arch::aarch64::*;

        // Compile-time assertion: NEON uses 16 registers (128-bit each) for 128 dimensions
        const NUM_REGS: usize = PA_OUTPUT_DIMS / 8;
        const _: () = assert!(NUM_REGS == 16, "NEON implementation assumes 16 registers");

        let weights_ptr = input_layer.weights.as_ptr();
        let bias_ptr = input_layer.biases.as_ptr();
        let out_w_ptr = output_layer.weights.as_ptr();

        unsafe {
            let mut acc0 = vld1q_s16(bias_ptr);
            let mut acc1 = vld1q_s16(bias_ptr.add(8));
            let mut acc2 = vld1q_s16(bias_ptr.add(16));
            let mut acc3 = vld1q_s16(bias_ptr.add(24));
            let mut acc4 = vld1q_s16(bias_ptr.add(32));
            let mut acc5 = vld1q_s16(bias_ptr.add(40));
            let mut acc6 = vld1q_s16(bias_ptr.add(48));
            let mut acc7 = vld1q_s16(bias_ptr.add(56));
            let mut acc8 = vld1q_s16(bias_ptr.add(64));
            let mut acc9 = vld1q_s16(bias_ptr.add(72));
            let mut acc10 = vld1q_s16(bias_ptr.add(80));
            let mut acc11 = vld1q_s16(bias_ptr.add(88));
            let mut acc12 = vld1q_s16(bias_ptr.add(96));
            let mut acc13 = vld1q_s16(bias_ptr.add(104));
            let mut acc14 = vld1q_s16(bias_ptr.add(112));
            let mut acc15 = vld1q_s16(bias_ptr.add(120));

            const _: () = assert!(
                std::mem::size_of::<PatternFeature>() == NUM_PATTERN_FEATURES * 2,
                "PatternFeature must be tightly packed [u16; 32]"
            );
            const _: () = assert!(
                std::mem::align_of::<PatternFeature>() >= std::mem::align_of::<u64>(),
                "PatternFeature must be at least 8-byte aligned"
            );

            let pf_u64_ptr = std::ptr::from_ref(pattern_feature).cast::<u64>();
            let meta_ptr = CHUNK_OFFSET_META.as_ptr();

            for chunk in 0..(NUM_PATTERN_FEATURES / 4) {
                let pf4 = *pf_u64_ptr.add(chunk);
                let meta = *meta_ptr.add(chunk);

                let off0 = (meta as u32) as usize;
                let step = (meta >> 32) as usize;
                let off1 = off0 + step;
                let off2 = off0 + (step << 1);
                let off3 = off1 + (step << 1);

                let row0 = off0 + ((pf4 & 0xffff) as usize);
                let row1 = off1 + (((pf4 >> 16) & 0xffff) as usize);
                let row2 = off2 + (((pf4 >> 32) & 0xffff) as usize);
                let row3 = off3 + ((pf4 >> 48) as usize);

                debug_assert_eq!(row0, pattern_feature.row(chunk * 4));
                debug_assert_eq!(row1, pattern_feature.row(chunk * 4 + 1));
                debug_assert_eq!(row2, pattern_feature.row(chunk * 4 + 2));
                debug_assert_eq!(row3, pattern_feature.row(chunk * 4 + 3));

                let base0 = weights_ptr.add(row0 * PA_OUTPUT_DIMS);
                let base1 = weights_ptr.add(row1 * PA_OUTPUT_DIMS);
                let base2 = weights_ptr.add(row2 * PA_OUTPUT_DIMS);
                let base3 = weights_ptr.add(row3 * PA_OUTPUT_DIMS);

                macro_rules! add_quad_pair {
                    ($acc_a:ident, $acc_b:ident, $off:expr) => {{
                        let a0 = vld1q_s16(base0.add($off));
                        let b0 = vld1q_s16(base0.add($off + 8));
                        let a1 = vld1q_s16(base1.add($off));
                        let b1 = vld1q_s16(base1.add($off + 8));
                        let s01_a = vaddq_s16(a0, a1);
                        let s01_b = vaddq_s16(b0, b1);
                        let a2 = vld1q_s16(base2.add($off));
                        let b2 = vld1q_s16(base2.add($off + 8));
                        let a3 = vld1q_s16(base3.add($off));
                        let b3 = vld1q_s16(base3.add($off + 8));
                        let s23_a = vaddq_s16(a2, a3);
                        let s23_b = vaddq_s16(b2, b3);
                        $acc_a = vaddq_s16($acc_a, vaddq_s16(s01_a, s23_a));
                        $acc_b = vaddq_s16($acc_b, vaddq_s16(s01_b, s23_b));
                    }};
                }

                add_quad_pair!(acc0, acc1, 0);
                add_quad_pair!(acc2, acc3, 16);
                add_quad_pair!(acc4, acc5, 32);
                add_quad_pair!(acc6, acc7, 48);
                add_quad_pair!(acc8, acc9, 64);
                add_quad_pair!(acc10, acc11, 80);
                add_quad_pair!(acc12, acc13, 96);
                add_quad_pair!(acc14, acc15, 112);
            }

            let clamp_max = vdupq_n_s16(ACTIVATION_CLAMP_MAX);

            // Squared activation v² >> 10. SQSHLU<5> fuses clamp-to-non-negative
            // with the <<5; 1023<<5 = 32736 stays within u16, and negatives
            // saturate to 0 so the product zeroes out.
            macro_rules! clamp_and_square {
                ($acc:ident) => {{
                    let v_min = vminq_s16($acc, clamp_max);
                    vqdmulhq_s16(vreinterpretq_s16_u16(vqshluq_n_s16::<5>(v_min)), v_min)
                }};
            }

            macro_rules! dot_start {
                ($acc:ident, $off:expr) => {{
                    let act = clamp_and_square!($acc);
                    let ow = vld1q_s16(out_w_ptr.add($off));
                    let p = vmull_s16(vget_low_s16(act), vget_low_s16(ow));
                    vmlal_high_s16(p, act, ow)
                }};
            }

            macro_rules! dot_accum {
                ($s:ident, $acc:ident, $off:expr) => {{
                    let act = clamp_and_square!($acc);
                    let ow = vld1q_s16(out_w_ptr.add($off));
                    $s = vmlal_s16($s, vget_low_s16(act), vget_low_s16(ow));
                    $s = vmlal_high_s16($s, act, ow);
                }};
            }

            let mut s0 = dot_start!(acc0, 0);
            let mut s1 = dot_start!(acc1, 8);
            let mut s2 = dot_start!(acc2, 16);
            let mut s3 = dot_start!(acc3, 24);
            let mut s4 = dot_start!(acc4, 32);
            let mut s5 = dot_start!(acc5, 40);
            let mut s6 = dot_start!(acc6, 48);
            let mut s7 = dot_start!(acc7, 56);

            dot_accum!(s0, acc8, 64);
            dot_accum!(s1, acc9, 72);
            dot_accum!(s2, acc10, 80);
            dot_accum!(s3, acc11, 88);
            dot_accum!(s4, acc12, 96);
            dot_accum!(s5, acc13, 104);
            dot_accum!(s6, acc14, 112);
            dot_accum!(s7, acc15, 120);

            let s01 = vpaddq_s32(s0, s1);
            let s23 = vpaddq_s32(s2, s3);
            let s45 = vpaddq_s32(s4, s5);
            let s67 = vpaddq_s32(s6, s7);
            let lo = vpaddq_s32(s01, s23);
            let hi = vpaddq_s32(s45, s67);
            vaddvq_s32(vpaddq_s32(lo, hi))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    use crate::eval::pattern_feature::calc_pattern_size;
    use byteorder::{LittleEndian, WriteBytesExt};

    fn empty_input_layer(layer_idx: usize) -> InputLayer {
        let mut biases = Align64([0i16; PA_OUTPUT_DIMS]);
        biases[0] = ((layer_idx + 1) as i16) << 12;

        InputLayer {
            biases,
            weights: AlignedBuffer::from_elem(0i16, 0),
        }
    }

    fn empty_output_layer(output_idx: usize) -> OutputLayer {
        let mut weights = Align64([0i16; PA_OUTPUT_DIMS]);
        weights[0] = (output_idx as i16) << 8;

        OutputLayer { bias: 0, weights }
    }

    fn network_with_forward_fn(
        forward_fn: unsafe fn(&PatternFeature, &InputLayer, &OutputLayer) -> i32,
    ) -> NetworkSmall {
        NetworkSmall {
            input_layers: Box::new(std::array::from_fn(empty_input_layer)),
            output_layers: Box::new(std::array::from_fn(empty_output_layer)),
            forward_fn,
        }
    }

    unsafe fn route_probe_forward(
        _pattern_feature: &PatternFeature,
        input_layer: &InputLayer,
        output_layer: &OutputLayer,
    ) -> i32 {
        i32::from(input_layer.biases[0]) + i32::from(output_layer.weights[0])
    }

    unsafe fn zero_forward(
        _pattern_feature: &PatternFeature,
        _input_layer: &InputLayer,
        _output_layer: &OutputLayer,
    ) -> i32 {
        0
    }

    fn activation(value: i32) -> i32 {
        if value <= 0 {
            return 0;
        }

        let clamped = value.min(i32::from(ACTIVATION_CLAMP_MAX));
        (clamped * clamped) >> 10
    }

    fn expected_dot(acc: &[i32; PA_OUTPUT_DIMS], output_layer: &OutputLayer) -> i32 {
        acc.iter()
            .zip(output_layer.weights.iter())
            .map(|(&value, &weight)| activation(value) * i32::from(weight))
            .sum()
    }

    fn build_forward_fixture() -> (
        PatternFeature,
        InputLayer,
        OutputLayer,
        [i32; PA_OUTPUT_DIMS],
    ) {
        let mut pattern_feature = PatternFeature::new();
        for feature_idx in 0..NUM_PATTERN_FEATURES {
            pattern_feature.set(
                feature_idx,
                ((feature_idx * 4099 + 17) % calc_pattern_size(feature_idx)) as u16,
            );
        }

        let mut input_layer = InputLayer {
            biases: Align64([0i16; PA_OUTPUT_DIMS]),
            weights: AlignedBuffer::zeroed(INPUT_FEATURE_DIMS * PA_OUTPUT_DIMS),
        };
        let mut expected_acc = [0i32; PA_OUTPUT_DIMS];

        for (idx, bias) in input_layer.biases.as_mut_slice().iter_mut().enumerate() {
            *bias = match idx % 8 {
                0 => -200,
                1 => -1,
                2 => 0,
                3 => 10,
                4 => 700,
                5 => 1023,
                6 => 1400,
                _ => 3000,
            };
            expected_acc[idx] = i32::from(*bias);
        }

        let weights = input_layer.weights.as_mut_slice();
        for feature_idx in 0..NUM_PATTERN_FEATURES {
            let offset = pattern_feature.row(feature_idx) * PA_OUTPUT_DIMS;
            let row = &mut weights[offset..offset + PA_OUTPUT_DIMS];

            for (idx, weight) in row.iter_mut().enumerate() {
                let value = (((feature_idx * 13 + idx * 7) % 9) as i16) - 4;
                *weight = if value == 0 { 5 } else { value };
                expected_acc[idx] += i32::from(*weight);
            }
        }

        let mut output_layer = OutputLayer {
            bias: 0,
            weights: Align64([0i16; PA_OUTPUT_DIMS]),
        };
        for (idx, weight) in output_layer.weights.as_mut_slice().iter_mut().enumerate() {
            *weight = ((idx * 7 % 19) as i16) - 9;
        }

        (pattern_feature, input_layer, output_layer, expected_acc)
    }

    #[test]
    fn output_layer_load_reads_little_endian_bias_and_weights() {
        let mut bytes = Vec::with_capacity(4 + PA_OUTPUT_DIMS * 2);
        bytes.write_i32::<LittleEndian>(-123_456).unwrap();
        for idx in 0..PA_OUTPUT_DIMS {
            bytes
                .write_i16::<LittleEndian>((idx as i16 * 3) - 127)
                .unwrap();
        }

        let loaded = OutputLayer::load(&mut Cursor::new(bytes)).unwrap();

        assert_eq!(loaded.bias, -123_456);
        for idx in 0..PA_OUTPUT_DIMS {
            assert_eq!(loaded.weights[idx], (idx as i16 * 3) - 127, "weight {idx}");
        }
    }

    #[test]
    fn from_bytes_rejects_invalid_or_truncated_weight_streams() {
        assert!(NetworkSmall::from_bytes(b"not a zstd stream").is_err());

        let empty_frame = zstd::stream::encode_all(&[][..], 0).unwrap();
        let err = NetworkSmall::from_bytes(&empty_frame).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn from_bytes_rejects_weights_longer_than_the_network_layout() {
        use std::io::Write;

        static ZEROS: [u8; 64 * 1024] = [0; 64 * 1024];
        let decoded_len = NUM_INPUT_LAYERS
            * (PA_OUTPUT_DIMS + INPUT_FEATURE_DIMS * PA_OUTPUT_DIMS)
            * std::mem::size_of::<i16>()
            + NUM_OUTPUT_LAYERS
                * (std::mem::size_of::<i32>() + PA_OUTPUT_DIMS * std::mem::size_of::<i16>());
        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 1).unwrap();
        let mut remaining = decoded_len;
        while remaining > 0 {
            let chunk = remaining.min(ZEROS.len());
            encoder.write_all(&ZEROS[..chunk]).unwrap();
            remaining -= chunk;
        }
        let mut bytes = encoder.finish().unwrap();
        assert!(NetworkSmall::from_bytes(&bytes).is_ok());

        // A second zstd frame continues the decoded stream by one byte.
        bytes.extend(zstd::stream::encode_all(&[0u8][..], 0).unwrap());
        let err = NetworkSmall::from_bytes(&bytes).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn evaluate_routes_plies_to_expected_input_and_output_layers() {
        let network = network_with_forward_fn(route_probe_forward);
        let pattern_feature = PatternFeature::new();

        for (offset, ply) in (30..60).enumerate() {
            let expected_raw = (16 * (offset / 10 + 1) + offset) as i32;
            assert_eq!(
                network.evaluate(&pattern_feature, ply),
                Score::from_raw(expected_raw),
                "ply {ply}"
            );
        }
    }

    #[test]
    fn evaluate_rejects_plies_outside_the_small_network() {
        let network = network_with_forward_fn(zero_forward);
        let pattern = PatternFeature::new();
        for ply in [0, 29, 60, usize::MAX] {
            assert!(std::panic::catch_unwind(|| network.evaluate(&pattern, ply)).is_err());
        }
    }

    #[test]
    fn evaluate_clamps_scores_inside_search_bounds() {
        let mut network = network_with_forward_fn(zero_forward);
        network.output_layers[0].bias = (Score::MAX.value() + 10) << OUTPUT_WEIGHT_SCALE_BITS;
        network.output_layers[1].bias = (Score::MIN.value() - 10) << OUTPUT_WEIGHT_SCALE_BITS;
        let pattern_feature = PatternFeature::new();

        assert_eq!(
            network.evaluate(&pattern_feature, ENDGAME_START_PLY),
            Score::MAX - 1
        );
        assert_eq!(
            network.evaluate(&pattern_feature, ENDGAME_START_PLY + 1),
            Score::MIN + 1
        );
    }

    #[test]
    fn evaluate_wraps_output_bias_at_i32_boundaries() {
        let mut network = network_with_forward_fn(route_probe_forward);
        network.input_layers[0].biases[0] = 0;
        network.output_layers[0].bias = i32::MAX;
        network.output_layers[0].weights[0] = 1;
        network.output_layers[1].bias = i32::MIN;
        network.output_layers[1].weights[0] = -1;
        let pattern = PatternFeature::new();

        assert_eq!(network.evaluate(&pattern, 30), Score::MIN + 1);
        assert_eq!(network.evaluate(&pattern, 31), Score::MAX - 1);
    }

    #[test]
    fn scalar_wraps_hidden_sum_before_activation() {
        let mut input = InputLayer {
            biases: Align64([0; PA_OUTPUT_DIMS]),
            weights: AlignedBuffer::zeroed(INPUT_FEATURE_DIMS * PA_OUTPUT_DIMS),
        };
        input.biases[0] = i16::MAX;
        input.weights[0] = 1;
        let mut output = empty_output_layer(0);
        output.weights[0] = 1;
        let pattern = PatternFeature::new();

        assert_eq!(NetworkSmall::forward_scalar(&pattern, &input, &output), 0);
    }

    #[test]
    fn dispatched_dot_wraps_across_both_halves() {
        let input = InputLayer {
            biases: Align64([1023; PA_OUTPUT_DIMS]),
            weights: AlignedBuffer::zeroed(INPUT_FEATURE_DIMS * PA_OUTPUT_DIMS),
        };
        let pattern = PatternFeature::new();
        let kernel = NetworkSmall::select_forward_fn();

        for weight in [i16::MIN, i16::MAX] {
            let output = OutputLayer {
                bias: 0,
                weights: Align64([weight; PA_OUTPUT_DIMS]),
            };
            let expected = (128 * 1022 * i64::from(weight)) as i32;
            assert_eq!(unsafe { kernel(&pattern, &input, &output) }, expected);
        }
    }

    #[test]
    fn dispatched_scores_match_wide_arithmetic_with_explicit_word_boundaries() {
        use crate::eval::pattern_feature::PATTERN_FEATURE_OFFSETS;

        let (pattern, mut input, _, _) = build_forward_fixture();
        let mut hidden = input.biases.0.map(i64::from);
        for feature in 0..NUM_PATTERN_FEATURES {
            let row = PATTERN_FEATURE_OFFSETS[feature] + usize::from(pattern[feature]);
            let start = row * PA_OUTPUT_DIMS;
            for (column, sum) in hidden.iter_mut().enumerate() {
                let weight = (feature * 32_759 + column * 7919 + 1031) as i16;
                input.weights[start + column] = weight;
                *sum += i64::from(weight);
            }
        }
        let activation = hidden.map(|sum| {
            let v = i64::from((sum as i16).clamp(0, 1023));
            v * v / 1024
        });
        let kernel = NetworkSmall::select_forward_fn();
        let mut network = network_with_forward_fn(kernel);
        network.input_layers[0] = input;
        for (offset, raw) in [i32::MIN, -257, -1, 0, 255, 256, i32::MAX]
            .into_iter()
            .enumerate()
        {
            let output = &mut network.output_layers[offset];
            output.weights.0 = std::array::from_fn(|i| (i * 11_531 + offset * 32_549) as i16);
            let dot = activation
                .iter()
                .zip(output.weights.iter())
                .map(|(&value, &weight)| value * i64::from(weight))
                .sum::<i64>() as i32;
            output.bias = raw.wrapping_sub(dot);
            let input = &network.input_layers[0];
            assert_eq!(NetworkSmall::forward_scalar(&pattern, input, output), dot);
            assert_eq!(unsafe { kernel(&pattern, input, output) }, dot);
            let expected = raw.div_euclid(256).clamp(-16_383, 16_383);
            assert_eq!(network.evaluate(&pattern, 30 + offset).value(), expected);
        }
    }

    #[test]
    fn scalar_forward_matches_independent_activation_and_dot_reference() {
        let (pattern_feature, input_layer, output_layer, expected_acc) = build_forward_fixture();

        let expected = expected_dot(&expected_acc, &output_layer);
        let actual = NetworkSmall::forward_scalar(&pattern_feature, &input_layer, &output_layer);

        assert_eq!(actual, expected);
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn forward_avx2_matches_scalar_for_sparse_feature_rows() {
        let (pattern_feature, input_layer, output_layer, _) = build_forward_fixture();
        let scalar = NetworkSmall::forward_scalar(&pattern_feature, &input_layer, &output_layer);
        let avx2_no_vnni = unsafe {
            NetworkSmall::forward_avx2_no_vnni(&pattern_feature, &input_layer, &output_layer)
        };
        assert_eq!(avx2_no_vnni, scalar);

        if is_x86_feature_detected!("avxvnni") {
            let avx2_vnni = unsafe {
                NetworkSmall::forward_avx2_vnni(&pattern_feature, &input_layer, &output_layer)
            };
            assert_eq!(avx2_vnni, scalar);
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn forward_avx512_matches_scalar_for_sparse_feature_rows() {
        let (pattern_feature, input_layer, output_layer, _) = build_forward_fixture();
        let scalar = NetworkSmall::forward_scalar(&pattern_feature, &input_layer, &output_layer);
        let avx512_no_vnni = unsafe {
            NetworkSmall::forward_avx512_no_vnni(&pattern_feature, &input_layer, &output_layer)
        };
        assert_eq!(avx512_no_vnni, scalar);

        if is_x86_feature_detected!("avx512vnni") {
            let avx512_vnni = unsafe {
                NetworkSmall::forward_avx512_vnni(&pattern_feature, &input_layer, &output_layer)
            };
            assert_eq!(avx512_vnni, scalar);
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn forward_neon_matches_scalar_for_sparse_feature_rows() {
        let (pattern_feature, input_layer, output_layer, _) = build_forward_fixture();
        let scalar = NetworkSmall::forward_scalar(&pattern_feature, &input_layer, &output_layer);
        let neon =
            unsafe { NetworkSmall::forward_neon(&pattern_feature, &input_layer, &output_layer) };

        assert_eq!(neon, scalar);
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn forward_neon_matches_scalar_at_pattern_index_bounds() {
        let (_, mut input_layer, output_layer, _) = build_forward_fixture();

        let mut min_pattern = PatternFeature::new();
        let mut max_pattern = PatternFeature::new();
        for feature_idx in 0..NUM_PATTERN_FEATURES {
            min_pattern.set(feature_idx, 0);
            max_pattern.set(feature_idx, (calc_pattern_size(feature_idx) - 1) as u16);
        }

        for pattern in [&min_pattern, &max_pattern] {
            {
                let weights = input_layer.weights.as_mut_slice();
                for feature_idx in 0..NUM_PATTERN_FEATURES {
                    let offset = pattern.row(feature_idx) * PA_OUTPUT_DIMS;
                    for (lane, weight) in weights[offset..offset + PA_OUTPUT_DIMS]
                        .iter_mut()
                        .enumerate()
                    {
                        *weight = (((feature_idx * 29 + lane * 11) % 31) as i16) - 15;
                    }
                }
            }
            let scalar = NetworkSmall::forward_scalar(pattern, &input_layer, &output_layer);
            let neon = unsafe { NetworkSmall::forward_neon(pattern, &input_layer, &output_layer) };
            assert_eq!(neon, scalar);
        }
    }
}
