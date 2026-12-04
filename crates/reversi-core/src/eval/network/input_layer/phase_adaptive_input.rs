//! Phase-adaptive input layer for neural network evaluation.

use std::io::{self, Read};
use std::mem::MaybeUninit;

use byteorder::{LittleEndian, ReadBytesExt};

use crate::eval::network::layer_stack::NUM_LAYER_STACKS;
use crate::eval::pattern_feature::NUM_PATTERN_FEATURES;
use crate::eval::pattern_feature::{INPUT_FEATURE_DIMS, PatternFeature};
use crate::util::align::Align64;
use crate::util::aligned_buffer::AlignedBuffer;

use super::accumulate_scalar;

const ACTIVATION_MAX: i16 = 255 * 2;
const ACTIVATION_SHIFT: u32 = 10;
pub(in crate::eval::network) const OUTPUT_DIMS: usize = 128;
const NUM_PA_INPUTS: usize = 6;
const PA_INPUT_BUCKET_SIZE: usize = NUM_LAYER_STACKS / NUM_PA_INPUTS;
const _: () = assert!(NUM_PATTERN_FEATURES == 32);

/// Phase-adaptive input layer.
#[derive(Debug)]
pub struct PhaseAdaptiveInputLayer {
    biases: Align64<[i16; OUTPUT_DIMS]>,
    weights: AlignedBuffer<i16>,
}

impl PhaseAdaptiveInputLayer {
    /// Loads network weights and biases from a binary reader.
    pub fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let mut biases = Align64([0i16; OUTPUT_DIMS]);
        let mut weights = AlignedBuffer::<i16>::from_elem(0, INPUT_FEATURE_DIMS * OUTPUT_DIMS);

        reader.read_i16_into::<LittleEndian>(biases.as_mut_slice())?;
        reader.read_i16_into::<LittleEndian>(weights.as_mut_slice())?;

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // Permute weights and biases for optimal SIMD access patterns.
            use super::simd_layout::permute_rows;
            permute_rows(biases.as_mut_slice(), OUTPUT_DIMS);
            permute_rows(weights.as_mut_slice(), OUTPUT_DIMS);
        }

        Ok(PhaseAdaptiveInputLayer { biases, weights })
    }

    /// Performs a forward pass through the phase-adaptive input layer,
    /// initializing all `OUTPUT_DIMS` bytes of `output`.
    #[inline(always)]
    #[allow(dead_code)]
    pub fn forward(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]>,
    ) {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => {
                unsafe { self.forward_avx512(pattern_feature, output) };
            }
            all(target_arch = "x86_64", target_feature = "avx2") => {
                unsafe { self.forward_avx2(pattern_feature, output) };
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                unsafe { self.forward_neon(pattern_feature, output) };
            }
            _ => {
                self.forward_scalar(pattern_feature, output);
            }
        }
    }

    /// Computes the forward pass using the scalar fallback.
    #[allow(dead_code)]
    fn forward_scalar(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]>,
    ) {
        let mut acc = self.biases;
        accumulate_scalar::<OUTPUT_DIMS>(pattern_feature, &self.weights, &mut acc);

        for (out, &acc_v) in output.0.iter_mut().zip(acc.0.iter()) {
            let v = acc_v.clamp(0, ACTIVATION_MAX) as u32;
            out.write(((v * v) >> ACTIVATION_SHIFT) as u8);
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    #[allow(dead_code)]
    fn forward_avx512(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]>,
    ) {
        // SAFETY: `avx512bw` is enabled by this function's `target_feature` attribute.
        unsafe { self.forward_avx512_inline(pattern_feature, output) }
    }

    /// AVX-512 forward body intended to be inlined into an `avx512bw`-enabled caller.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `avx512bw` enabled.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(in crate::eval::network) unsafe fn forward_avx512_inline(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]>,
    ) {
        use std::arch::x86_64::*;

        const NUM_REGS: usize = 4;

        unsafe {
            let weights_ptr = self.weights.as_ptr() as *const __m512i;
            let bias_ptr = self.biases.as_ptr() as *const __m512i;

            let mut acc0 = _mm512_load_si512(bias_ptr);
            let mut acc1 = _mm512_load_si512(bias_ptr.add(1));
            let mut acc2 = _mm512_load_si512(bias_ptr.add(2));
            let mut acc3 = _mm512_load_si512(bias_ptr.add(3));

            macro_rules! accumulate_reg {
                ($idx0:ident, $idx1:ident, $idx2:ident, $idx3:ident, $j:expr, $acc:ident) => {{
                    let w0 = _mm512_load_si512(weights_ptr.add($idx0 + $j));
                    let w1 = _mm512_load_si512(weights_ptr.add($idx1 + $j));
                    let w2 = _mm512_load_si512(weights_ptr.add($idx2 + $j));
                    let w3 = _mm512_load_si512(weights_ptr.add($idx3 + $j));
                    let sum01 = _mm512_add_epi16(w0, w1);
                    let sum23 = _mm512_add_epi16(w2, w3);
                    $acc = _mm512_add_epi16($acc, _mm512_add_epi16(sum01, sum23));
                }};
            }

            macro_rules! accumulate_feature_group {
                ($base:expr) => {{
                    let idx0 = pattern_feature.row($base) * NUM_REGS;
                    let idx1 = pattern_feature.row($base + 1) * NUM_REGS;
                    let idx2 = pattern_feature.row($base + 2) * NUM_REGS;
                    let idx3 = pattern_feature.row($base + 3) * NUM_REGS;
                    accumulate_reg!(idx0, idx1, idx2, idx3, 0, acc0);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 1, acc1);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 2, acc2);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 3, acc3);
                }};
            }

            // Issue the coldest 9-square pattern groups (`20..28`, 3^9 rows each)
            // first so their L3/DRAM misses overlap with the smaller 8- and 7-square groups.
            accumulate_feature_group!(20);
            accumulate_feature_group!(24);
            accumulate_feature_group!(0);
            accumulate_feature_group!(4);
            accumulate_feature_group!(8);
            accumulate_feature_group!(12);
            accumulate_feature_group!(16);
            accumulate_feature_group!(28);

            let one = _mm512_set1_epi16(ACTIVATION_MAX);
            let zero = _mm512_setzero_si512();
            let output_ptr = output.0.as_mut_ptr().cast::<__m512i>();

            macro_rules! activate_pair {
                ($a:ident, $b:ident, $dst:expr) => {{
                    let a = _mm512_max_epi16(_mm512_min_epi16($a, one), zero);
                    let b = _mm512_max_epi16(_mm512_min_epi16($b, one), zero);
                    let a = _mm512_mulhi_epu16(_mm512_slli_epi16(a, 6), a);
                    let b = _mm512_mulhi_epu16(_mm512_slli_epi16(b, 6), b);
                    _mm512_store_si512(output_ptr.add($dst), _mm512_packus_epi16(a, b));
                }};
            }

            activate_pair!(acc0, acc1, 0);
            activate_pair!(acc2, acc3, 1);
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[target_feature(enable = "avx2")]
    fn forward_avx2(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]>,
    ) {
        use std::arch::x86_64::*;

        const NUM_REGS: usize = 8;

        unsafe {
            let weights_ptr = self.weights.as_ptr() as *const __m256i;
            let bias_ptr = self.biases.as_ptr() as *const __m256i;

            let mut acc0 = _mm256_load_si256(bias_ptr);
            let mut acc1 = _mm256_load_si256(bias_ptr.add(1));
            let mut acc2 = _mm256_load_si256(bias_ptr.add(2));
            let mut acc3 = _mm256_load_si256(bias_ptr.add(3));
            let mut acc4 = _mm256_load_si256(bias_ptr.add(4));
            let mut acc5 = _mm256_load_si256(bias_ptr.add(5));
            let mut acc6 = _mm256_load_si256(bias_ptr.add(6));
            let mut acc7 = _mm256_load_si256(bias_ptr.add(7));

            macro_rules! accumulate_reg {
                ($idx0:ident, $idx1:ident, $idx2:ident, $idx3:ident, $j:expr, $acc:ident) => {{
                    let w0 = _mm256_load_si256(weights_ptr.add($idx0 + $j));
                    let w1 = _mm256_load_si256(weights_ptr.add($idx1 + $j));
                    let w2 = _mm256_load_si256(weights_ptr.add($idx2 + $j));
                    let w3 = _mm256_load_si256(weights_ptr.add($idx3 + $j));
                    let sum01 = _mm256_add_epi16(w0, w1);
                    let sum23 = _mm256_add_epi16(w2, w3);
                    $acc = _mm256_add_epi16($acc, _mm256_add_epi16(sum01, sum23));
                }};
            }

            macro_rules! accumulate_feature_group {
                ($base:expr) => {{
                    let idx0 = pattern_feature.row($base) * NUM_REGS;
                    let idx1 = pattern_feature.row($base + 1) * NUM_REGS;
                    let idx2 = pattern_feature.row($base + 2) * NUM_REGS;
                    let idx3 = pattern_feature.row($base + 3) * NUM_REGS;
                    accumulate_reg!(idx0, idx1, idx2, idx3, 0, acc0);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 1, acc1);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 2, acc2);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 3, acc3);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 4, acc4);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 5, acc5);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 6, acc6);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 7, acc7);
                }};
            }

            accumulate_feature_group!(0);
            accumulate_feature_group!(4);
            accumulate_feature_group!(8);
            accumulate_feature_group!(12);
            accumulate_feature_group!(16);
            accumulate_feature_group!(20);
            accumulate_feature_group!(24);
            accumulate_feature_group!(28);

            let one = _mm256_set1_epi16(ACTIVATION_MAX);
            let zero = _mm256_setzero_si256();
            let output_ptr = output.0.as_mut_ptr().cast::<__m256i>();

            macro_rules! activate_pair {
                ($a:ident, $b:ident, $dst:expr) => {{
                    let a = _mm256_max_epi16(_mm256_min_epi16($a, one), zero);
                    let b = _mm256_max_epi16(_mm256_min_epi16($b, one), zero);
                    let a = _mm256_mulhi_epu16(_mm256_slli_epi16(a, 6), a);
                    let b = _mm256_mulhi_epu16(_mm256_slli_epi16(b, 6), b);
                    _mm256_store_si256(output_ptr.add($dst), _mm256_packus_epi16(a, b));
                }};
            }

            activate_pair!(acc0, acc1, 0);
            activate_pair!(acc2, acc3, 1);
            activate_pair!(acc4, acc5, 2);
            activate_pair!(acc6, acc7, 3);
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    #[allow(dead_code)]
    fn forward_neon(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]>,
    ) {
        use super::chunk_rows;
        use std::arch::aarch64::*;

        unsafe {
            let weights_ptr = self.weights.as_ptr();
            let bias_ptr = self.biases.as_ptr();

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

            for chunk in 0..(NUM_PATTERN_FEATURES / 4) {
                let [row0, row1, row2, row3] = chunk_rows(pattern_feature, chunk);

                let base0 = weights_ptr.add(row0 * OUTPUT_DIMS);
                let base1 = weights_ptr.add(row1 * OUTPUT_DIMS);
                let base2 = weights_ptr.add(row2 * OUTPUT_DIMS);
                let base3 = weights_ptr.add(row3 * OUTPUT_DIMS);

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

            let one = vdupq_n_s16(ACTIVATION_MAX);
            let output_ptr = output.0.as_mut_ptr().cast::<u8>();

            // SQSHLU fuses clamp-to-non-negative with the <<5 step. After
            // `vminq_s16(_, one)` the post-shift max is 510<<5 = 16320 (within
            // u16); negatives saturate to 0, zeroing the squared product.
            macro_rules! activate_pair {
                ($a:ident, $b:ident, $dst:expr) => {{
                    let a_min = vminq_s16($a, one);
                    let b_min = vminq_s16($b, one);
                    let a = vqdmulhq_s16(vreinterpretq_s16_u16(vqshluq_n_s16::<5>(a_min)), a_min);
                    let b = vqdmulhq_s16(vreinterpretq_s16_u16(vqshluq_n_s16::<5>(b_min)), b_min);
                    vst1q_u8(
                        output_ptr.add($dst * 16),
                        vqmovun_high_s16(vqmovun_s16(a), b),
                    );
                }};
            }

            activate_pair!(acc0, acc1, 0);
            activate_pair!(acc2, acc3, 1);
            activate_pair!(acc4, acc5, 2);
            activate_pair!(acc6, acc7, 3);
            activate_pair!(acc8, acc9, 4);
            activate_pair!(acc10, acc11, 5);
            activate_pair!(acc12, acc13, 6);
            activate_pair!(acc14, acc15, 7);
        }
    }
}

/// A set of phase-adaptive input layers for different game phases.
///
/// Encapsulates the phase selection logic, choosing the appropriate
/// input layer based on the current ply.
#[derive(Debug)]
pub struct PhaseAdaptiveInput {
    inputs: Box<[PhaseAdaptiveInputLayer; NUM_PA_INPUTS]>,
}

impl PhaseAdaptiveInput {
    /// Loads all phase-adaptive input layers from a binary reader.
    pub fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let inputs = (0..NUM_PA_INPUTS)
            .map(|_| PhaseAdaptiveInputLayer::load(reader))
            .collect::<io::Result<Vec<_>>>()?;
        let Ok(inputs) = Box::try_from(inputs) else {
            unreachable!()
        };
        Ok(PhaseAdaptiveInput { inputs })
    }

    /// Performs a forward pass, selecting the input layer based on the current
    /// ply and initializing all `OUTPUT_DIMS` bytes of `output`.
    #[inline(always)]
    #[allow(dead_code)]
    pub fn forward(
        &self,
        pattern_feature: &PatternFeature,
        ply: usize,
        output: &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]>,
    ) {
        debug_assert!(
            ply < NUM_LAYER_STACKS,
            "ply {ply} out of valid range 0-{}",
            NUM_LAYER_STACKS - 1
        );
        let pa_index = ply / PA_INPUT_BUCKET_SIZE;
        let pa_input = &self.inputs[pa_index];
        pa_input.forward(pattern_feature, output);
    }

    /// Inlineable AVX-512 forward pass for the fused network evaluation path.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `avx512bw` enabled.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(in crate::eval::network) unsafe fn forward_avx512_inline(
        &self,
        pattern_feature: &PatternFeature,
        ply: usize,
        output: &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]>,
    ) {
        debug_assert!(
            ply < NUM_LAYER_STACKS,
            "ply {ply} out of valid range 0-{}",
            NUM_LAYER_STACKS - 1
        );
        let pa_index = ply / PA_INPUT_BUCKET_SIZE;
        let pa_input = &self.inputs[pa_index];
        // SAFETY: forwarded from caller's `avx512bw` guarantee.
        unsafe { pa_input.forward_avx512_inline(pattern_feature, output) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::pattern_feature::{PATTERN_FEATURE_OFFSETS, calc_pattern_size};

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    use super::super::simd_layout::permute_rows;

    fn valid_pattern_feature(seed: usize) -> PatternFeature {
        let mut pattern_feature = PatternFeature::new();
        for idx in 0..NUM_PATTERN_FEATURES {
            pattern_feature.set(idx, ((idx * seed + 17) % calc_pattern_size(idx)) as u16);
        }
        pattern_feature
    }

    fn build_layer(pattern_feature: &PatternFeature, seed: i32) -> PhaseAdaptiveInputLayer {
        let mut layer = PhaseAdaptiveInputLayer {
            biases: Align64([0; OUTPUT_DIMS]),
            weights: AlignedBuffer::zeroed(INPUT_FEATURE_DIMS * OUTPUT_DIMS),
        };

        for (idx, bias) in layer.biases.iter_mut().enumerate() {
            *bias = ((idx as i32 * 31 + seed).rem_euclid(1100) - 350) as i16;
        }

        for feature_idx in 0..NUM_PATTERN_FEATURES {
            let row =
                PATTERN_FEATURE_OFFSETS[feature_idx] + usize::from(pattern_feature[feature_idx]);
            let start = row * OUTPUT_DIMS;
            for (dim, weight) in layer.weights[start..start + OUTPUT_DIMS]
                .iter_mut()
                .enumerate()
            {
                *weight =
                    ((feature_idx as i32 * 19 + dim as i32 * 5 + seed).rem_euclid(37) - 18) as i16;
            }
        }

        layer
    }

    fn constant_layer(value: i16) -> PhaseAdaptiveInputLayer {
        PhaseAdaptiveInputLayer {
            biases: Align64([value; OUTPUT_DIMS]),
            weights: AlignedBuffer::zeroed(INPUT_FEATURE_DIMS * OUTPUT_DIMS),
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn dispatch_ready_layer(natural: &PhaseAdaptiveInputLayer) -> PhaseAdaptiveInputLayer {
        let mut layer = PhaseAdaptiveInputLayer {
            biases: natural.biases,
            weights: natural.weights.clone(),
        };
        permute_rows(layer.biases.as_mut_slice(), OUTPUT_DIMS);
        permute_rows(layer.weights.as_mut_slice(), OUTPUT_DIMS);
        layer
    }

    fn reference_forward(
        layer: &PhaseAdaptiveInputLayer,
        pattern_feature: &PatternFeature,
    ) -> [u8; OUTPUT_DIMS] {
        let mut acc = [0i16; OUTPUT_DIMS];
        acc.copy_from_slice(&layer.biases[..OUTPUT_DIMS]);

        for feature_idx in 0..NUM_PATTERN_FEATURES {
            let row =
                PATTERN_FEATURE_OFFSETS[feature_idx] + usize::from(pattern_feature[feature_idx]);
            let start = row * OUTPUT_DIMS;
            for (acc_value, &weight) in acc
                .iter_mut()
                .zip(&layer.weights[start..start + OUTPUT_DIMS])
            {
                *acc_value += weight;
            }
        }

        let mut output = [0; OUTPUT_DIMS];
        for (out, &value) in output.iter_mut().zip(acc.iter()) {
            let value = value.clamp(0, ACTIVATION_MAX) as u32;
            *out = ((value * value) >> ACTIVATION_SHIFT) as u8;
        }
        output
    }

    fn as_uninit_mut(
        buf: &mut Align64<[u8; OUTPUT_DIMS]>,
    ) -> &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]> {
        // SAFETY: identical layout; tests write only initialized bytes.
        unsafe { &mut *std::ptr::from_mut(buf).cast() }
    }

    #[test]
    fn layer_forward_scalar_matches_independent_accumulate_and_screlu_reference() {
        let pattern_feature = valid_pattern_feature(4099);
        let layer = build_layer(&pattern_feature, 29);
        let expected = reference_forward(&layer, &pattern_feature);
        let mut actual = Align64([0xCC; OUTPUT_DIMS]);

        layer.forward_scalar(&pattern_feature, as_uninit_mut(&mut actual));

        assert_eq!(actual.as_ref(), &expected);
    }

    #[test]
    fn phase_adaptive_input_selects_the_expected_ten_ply_bucket() {
        let pattern_feature = PatternFeature::new();
        let input = PhaseAdaptiveInput {
            inputs: Box::new(std::array::from_fn(|bucket| {
                constant_layer((bucket as i16) * 64)
            })),
        };
        for ply in 0..60 {
            let mut output = Align64([0xFF; OUTPUT_DIMS]);
            input.forward(&pattern_feature, ply, as_uninit_mut(&mut output));
            let value = (ply as u32 / 10) * 64;
            let expected = ((value * value) >> ACTIVATION_SHIFT) as u8;

            assert_eq!(output.as_ref(), &[expected; OUTPUT_DIMS], "ply {ply}");
        }
    }

    #[test]
    fn dispatched_phase_layer_squares_wrapped_values_and_checks_output_boundaries() {
        let pattern = PatternFeature::new();
        let mut layer = constant_layer(0);
        layer.weights[..OUTPUT_DIMS].fill(i16::MAX);
        let edges = [i16::MIN, -1, 0, 1, 31, 32, 255, 509, 510, 511, i16::MAX];
        let mut expected = [0; OUTPUT_DIMS];
        for (i, result) in expected.iter_mut().enumerate() {
            let value = edges[i % edges.len()];
            layer.biases[i] = value.wrapping_sub(i16::MAX);
            let clipped = i32::from(value.clamp(0, 510));
            *result = (clipped * clipped / 1024) as u8;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            permute_rows(layer.biases.as_mut_slice(), OUTPUT_DIMS);
            permute_rows(layer.weights.as_mut_slice(), OUTPUT_DIMS);
        }

        let mut output = Align64([MaybeUninit::new(0xCC); OUTPUT_DIMS * 2]);
        layer.forward(&pattern, output.sub_array_mut::<OUTPUT_DIMS, OUTPUT_DIMS>());
        let output = unsafe { output.assume_init_ref() };
        assert_eq!(&output[OUTPUT_DIMS..], &expected);
        assert_eq!(&output[..OUTPUT_DIMS], &[0xCC; OUTPUT_DIMS]);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "ply 60 out of valid range 0-59")]
    fn phase_adaptive_input_rejects_ply_60_in_debug_builds() {
        let pattern_feature = PatternFeature::new();
        let input = PhaseAdaptiveInput {
            inputs: Box::new(std::array::from_fn(|_| constant_layer(0))),
        };
        let mut output = Align64::<[MaybeUninit<u8>; OUTPUT_DIMS]>::uninit();

        input.forward(&pattern_feature, 60, &mut output);
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn forward_neon_matches_scalar_for_natural_layout() {
        let pattern_feature = valid_pattern_feature(1237);
        let layer = build_layer(&pattern_feature, 101);
        let expected = reference_forward(&layer, &pattern_feature);
        let mut actual = Align64([0; OUTPUT_DIMS]);

        unsafe { layer.forward_neon(&pattern_feature, as_uninit_mut(&mut actual)) };

        assert_eq!(actual.as_ref(), &expected);
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn forward_neon_matches_scalar_at_pattern_index_bounds() {
        let mut min_pattern = PatternFeature::new();
        let mut max_pattern = PatternFeature::new();
        for idx in 0..NUM_PATTERN_FEATURES {
            min_pattern.set(idx, 0);
            max_pattern.set(idx, (calc_pattern_size(idx) - 1) as u16);
        }

        for (seed, pattern) in [(17, &min_pattern), (53, &max_pattern)] {
            let layer = build_layer(pattern, seed);
            let expected = reference_forward(&layer, pattern);
            let mut actual = Align64([0xAA; OUTPUT_DIMS]);
            unsafe { layer.forward_neon(pattern, as_uninit_mut(&mut actual)) };
            assert_eq!(actual.as_ref(), &expected, "seed {seed}");
        }
    }

    #[test]
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw"),
    ))]
    fn forward_avx2_matches_scalar_for_permuted_layout() {
        let pattern_feature = valid_pattern_feature(1237);
        let natural = build_layer(&pattern_feature, 101);
        let simd = dispatch_ready_layer(&natural);
        let expected = reference_forward(&natural, &pattern_feature);
        let mut actual = Align64([0; OUTPUT_DIMS]);

        unsafe { simd.forward_avx2(&pattern_feature, as_uninit_mut(&mut actual)) };

        assert_eq!(actual.as_ref(), &expected);
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    fn forward_avx512_matches_scalar_for_permuted_layout() {
        let pattern_feature = valid_pattern_feature(1237);
        let natural = build_layer(&pattern_feature, 101);
        let simd = dispatch_ready_layer(&natural);
        let expected = reference_forward(&natural, &pattern_feature);
        let mut actual = Align64([0; OUTPUT_DIMS]);

        unsafe { simd.forward_avx512(&pattern_feature, as_uninit_mut(&mut actual)) };

        assert_eq!(actual.as_ref(), &expected);
    }
}
