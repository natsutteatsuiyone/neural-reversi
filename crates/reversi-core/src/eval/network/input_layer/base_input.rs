//! Base input layer for neural network evaluation.

use std::io::{self, Read};
use std::mem::MaybeUninit;

use byteorder::{LittleEndian, ReadBytesExt};

use crate::eval::pattern_feature::NUM_PATTERN_FEATURES;
use crate::eval::pattern_feature::{INPUT_FEATURE_DIMS, PatternFeature};
use crate::util::align::Align64;
use crate::util::aligned_buffer::AlignedBuffer;

use super::accumulate_scalar;

const ACTIVATION_MAX: i16 = 255 * 2;
const ACTIVATION_SHIFT: u32 = 10;
pub(in crate::eval::network) const OUTPUT_DIMS: usize = 128;
const HIDDEN_DIMS: usize = OUTPUT_DIMS * 2;
const _: () = assert!(NUM_PATTERN_FEATURES == 32);

/// Neural network base input layer.
///
/// Reference: <https://github.com/official-stockfish/Stockfish/blob/f3bfce353168b03e4fedce515de1898c691f81ec/src/nnue/nnue_feature_transformer.h>
pub struct BaseInput {
    biases: Align64<[i16; HIDDEN_DIMS]>,
    weights: AlignedBuffer<i16>,
}

impl BaseInput {
    /// Loads network weights and biases from a binary reader.
    pub fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let mut biases = Align64([0i16; HIDDEN_DIMS]);
        let mut weights = AlignedBuffer::<i16>::from_elem(0, INPUT_FEATURE_DIMS * HIDDEN_DIMS);

        reader.read_i16_into::<LittleEndian>(biases.as_mut_slice())?;
        reader.read_i16_into::<LittleEndian>(weights.as_mut_slice())?;

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // Permute weights and biases for optimal SIMD access patterns.
            use super::simd_layout::permute_rows;
            permute_rows(biases.as_mut_slice(), HIDDEN_DIMS);
            permute_rows(weights.as_mut_slice(), HIDDEN_DIMS);
        }

        Ok(BaseInput { biases, weights })
    }

    /// Performs a forward pass through the base input layer, initializing all
    /// `OUTPUT_DIMS` bytes of `output`.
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

        accumulate_scalar::<HIDDEN_DIMS>(pattern_feature, &self.weights, &mut acc);

        let (lo, hi) = acc.0.split_at(OUTPUT_DIMS);
        for ((out, &v0), &v1) in output.0.iter_mut().zip(lo).zip(hi) {
            let sum0 = v0.clamp(0, ACTIVATION_MAX) as u32;
            let sum1 = v1.clamp(0, ACTIVATION_MAX) as u32;
            out.write(((sum0 * sum1) >> ACTIVATION_SHIFT) as u8);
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

        const NUM_REGS: usize = 8;

        unsafe {
            let weights_ptr = self.weights.as_ptr() as *const __m512i;
            let bias_ptr = self.biases.as_ptr() as *const __m512i;

            let mut acc0 = _mm512_load_si512(bias_ptr);
            let mut acc1 = _mm512_load_si512(bias_ptr.add(1));
            let mut acc2 = _mm512_load_si512(bias_ptr.add(2));
            let mut acc3 = _mm512_load_si512(bias_ptr.add(3));
            let mut acc4 = _mm512_load_si512(bias_ptr.add(4));
            let mut acc5 = _mm512_load_si512(bias_ptr.add(5));
            let mut acc6 = _mm512_load_si512(bias_ptr.add(6));
            let mut acc7 = _mm512_load_si512(bias_ptr.add(7));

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
                    accumulate_reg!(idx0, idx1, idx2, idx3, 4, acc4);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 5, acc5);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 6, acc6);
                    accumulate_reg!(idx0, idx1, idx2, idx3, 7, acc7);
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
                ($lo0:ident, $lo1:ident, $hi0:ident, $hi1:ident, $dst:expr) => {{
                    let lo0 = _mm512_max_epi16(_mm512_min_epi16($lo0, one), zero);
                    let lo1 = _mm512_max_epi16(_mm512_min_epi16($lo1, one), zero);
                    let hi0 = _mm512_min_epi16($hi0, one);
                    let hi1 = _mm512_min_epi16($hi1, one);
                    let out0 = _mm512_mulhi_epi16(_mm512_slli_epi16(lo0, 6), hi0);
                    let out1 = _mm512_mulhi_epi16(_mm512_slli_epi16(lo1, 6), hi1);
                    _mm512_store_si512(output_ptr.add($dst), _mm512_packus_epi16(out0, out1));
                }};
            }

            activate_pair!(acc0, acc1, acc4, acc5, 0);
            activate_pair!(acc2, acc3, acc6, acc7, 1);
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

        const NUM_REGS: usize = 16;
        const HALF_REGS: usize = NUM_REGS / 2;

        unsafe {
            let weights_ptr = self.weights.as_ptr() as *const __m256i;
            let bias_ptr = self.biases.as_ptr() as *const __m256i;
            let mut lo_acc = Align64([0i16; OUTPUT_DIMS]);
            let lo_acc_ptr = lo_acc.as_mut_ptr() as *mut __m256i;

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

            _mm256_store_si256(lo_acc_ptr, acc0);
            _mm256_store_si256(lo_acc_ptr.add(1), acc1);
            _mm256_store_si256(lo_acc_ptr.add(2), acc2);
            _mm256_store_si256(lo_acc_ptr.add(3), acc3);
            _mm256_store_si256(lo_acc_ptr.add(4), acc4);
            _mm256_store_si256(lo_acc_ptr.add(5), acc5);
            _mm256_store_si256(lo_acc_ptr.add(6), acc6);
            _mm256_store_si256(lo_acc_ptr.add(7), acc7);

            let mut acc0 = _mm256_load_si256(bias_ptr.add(HALF_REGS));
            let mut acc1 = _mm256_load_si256(bias_ptr.add(HALF_REGS + 1));
            let mut acc2 = _mm256_load_si256(bias_ptr.add(HALF_REGS + 2));
            let mut acc3 = _mm256_load_si256(bias_ptr.add(HALF_REGS + 3));
            let mut acc4 = _mm256_load_si256(bias_ptr.add(HALF_REGS + 4));
            let mut acc5 = _mm256_load_si256(bias_ptr.add(HALF_REGS + 5));
            let mut acc6 = _mm256_load_si256(bias_ptr.add(HALF_REGS + 6));
            let mut acc7 = _mm256_load_si256(bias_ptr.add(HALF_REGS + 7));

            macro_rules! accumulate_feature_group_hi {
                ($base:expr) => {{
                    let idx0 = pattern_feature.row($base) * NUM_REGS + HALF_REGS;
                    let idx1 = pattern_feature.row($base + 1) * NUM_REGS + HALF_REGS;
                    let idx2 = pattern_feature.row($base + 2) * NUM_REGS + HALF_REGS;
                    let idx3 = pattern_feature.row($base + 3) * NUM_REGS + HALF_REGS;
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

            accumulate_feature_group_hi!(0);
            accumulate_feature_group_hi!(4);
            accumulate_feature_group_hi!(8);
            accumulate_feature_group_hi!(12);
            accumulate_feature_group_hi!(16);
            accumulate_feature_group_hi!(20);
            accumulate_feature_group_hi!(24);
            accumulate_feature_group_hi!(28);

            let one = _mm256_set1_epi16(ACTIVATION_MAX);
            let zero = _mm256_setzero_si256();
            let output_ptr = output.0.as_mut_ptr().cast::<__m256i>();

            macro_rules! activate_pair {
                ($lo_idx:expr, $hi0:ident, $hi1:ident, $dst:expr) => {{
                    let lo0 = _mm256_max_epi16(
                        _mm256_min_epi16(_mm256_load_si256(lo_acc_ptr.add($lo_idx)), one),
                        zero,
                    );
                    let lo1 = _mm256_max_epi16(
                        _mm256_min_epi16(_mm256_load_si256(lo_acc_ptr.add($lo_idx + 1)), one),
                        zero,
                    );
                    let hi0 = _mm256_min_epi16($hi0, one);
                    let hi1 = _mm256_min_epi16($hi1, one);
                    let out0 = _mm256_mulhi_epi16(_mm256_slli_epi16(lo0, 6), hi0);
                    let out1 = _mm256_mulhi_epi16(_mm256_slli_epi16(lo1, 6), hi1);
                    _mm256_store_si256(output_ptr.add($dst), _mm256_packus_epi16(out0, out1));
                }};
            }

            activate_pair!(0, acc0, acc1, 0);
            activate_pair!(2, acc2, acc3, 1);
            activate_pair!(4, acc4, acc5, 2);
            activate_pair!(6, acc6, acc7, 3);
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
            let output_ptr = output.0.as_mut_ptr().cast::<u8>();
            let one = vdupq_n_s16(ACTIVATION_MAX);

            macro_rules! process_half {
                ($half:expr) => {{
                    let mut lo0 = vld1q_s16(bias_ptr.add($half));
                    let mut lo1 = vld1q_s16(bias_ptr.add($half + 8));
                    let mut lo2 = vld1q_s16(bias_ptr.add($half + 16));
                    let mut lo3 = vld1q_s16(bias_ptr.add($half + 24));
                    let mut lo4 = vld1q_s16(bias_ptr.add($half + 32));
                    let mut lo5 = vld1q_s16(bias_ptr.add($half + 40));
                    let mut lo6 = vld1q_s16(bias_ptr.add($half + 48));
                    let mut lo7 = vld1q_s16(bias_ptr.add($half + 56));

                    let mut hi0 = vld1q_s16(bias_ptr.add(OUTPUT_DIMS + $half));
                    let mut hi1 = vld1q_s16(bias_ptr.add(OUTPUT_DIMS + $half + 8));
                    let mut hi2 = vld1q_s16(bias_ptr.add(OUTPUT_DIMS + $half + 16));
                    let mut hi3 = vld1q_s16(bias_ptr.add(OUTPUT_DIMS + $half + 24));
                    let mut hi4 = vld1q_s16(bias_ptr.add(OUTPUT_DIMS + $half + 32));
                    let mut hi5 = vld1q_s16(bias_ptr.add(OUTPUT_DIMS + $half + 40));
                    let mut hi6 = vld1q_s16(bias_ptr.add(OUTPUT_DIMS + $half + 48));
                    let mut hi7 = vld1q_s16(bias_ptr.add(OUTPUT_DIMS + $half + 56));

                    let half_weights = weights_ptr.add($half);

                    for chunk in 0..(NUM_PATTERN_FEATURES / 4) {
                        let [row0, row1, row2, row3] = chunk_rows(pattern_feature, chunk);

                        let base0 = half_weights.add(row0 * HIDDEN_DIMS);
                        let base1 = half_weights.add(row1 * HIDDEN_DIMS);
                        let base2 = half_weights.add(row2 * HIDDEN_DIMS);
                        let base3 = half_weights.add(row3 * HIDDEN_DIMS);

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

                        add_quad_pair!(lo0, lo1, 0);
                        add_quad_pair!(lo2, lo3, 16);
                        add_quad_pair!(lo4, lo5, 32);
                        add_quad_pair!(lo6, lo7, 48);
                        add_quad_pair!(hi0, hi1, OUTPUT_DIMS);
                        add_quad_pair!(hi2, hi3, OUTPUT_DIMS + 16);
                        add_quad_pair!(hi4, hi5, OUTPUT_DIMS + 32);
                        add_quad_pair!(hi6, hi7, OUTPUT_DIMS + 48);
                    }

                    macro_rules! activate_pair {
                        ($l0:ident, $l1:ident, $h0:ident, $h1:ident, $dst:expr) => {{
                            let l0 = vreinterpretq_s16_u16(vqshluq_n_s16::<5>(vminq_s16($l0, one)));
                            let l1 = vreinterpretq_s16_u16(vqshluq_n_s16::<5>(vminq_s16($l1, one)));
                            let h0 = vminq_s16($h0, one);
                            let h1 = vminq_s16($h1, one);
                            let out0 = vqdmulhq_s16(l0, h0);
                            let out1 = vqdmulhq_s16(l1, h1);
                            vst1q_u8(
                                output_ptr.add($half + $dst * 16),
                                vqmovun_high_s16(vqmovun_s16(out0), out1),
                            );
                        }};
                    }

                    activate_pair!(lo0, lo1, hi0, hi1, 0);
                    activate_pair!(lo2, lo3, hi2, hi3, 1);
                    activate_pair!(lo4, lo5, hi4, hi5, 2);
                    activate_pair!(lo6, lo7, hi6, hi7, 3);
                }};
            }

            process_half!(0);
            process_half!(64);
        }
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

    fn build_layer(pattern_feature: &PatternFeature, seed: i32) -> BaseInput {
        let mut layer = BaseInput {
            biases: Align64([0; HIDDEN_DIMS]),
            weights: AlignedBuffer::zeroed(INPUT_FEATURE_DIMS * HIDDEN_DIMS),
        };

        for (idx, bias) in layer.biases.iter_mut().enumerate() {
            *bias = ((idx as i32 * 37 + seed).rem_euclid(1400) - 450) as i16;
        }

        for feature_idx in 0..NUM_PATTERN_FEATURES {
            let row =
                PATTERN_FEATURE_OFFSETS[feature_idx] + usize::from(pattern_feature[feature_idx]);
            let start = row * HIDDEN_DIMS;
            for (dim, weight) in layer.weights[start..start + HIDDEN_DIMS]
                .iter_mut()
                .enumerate()
            {
                *weight =
                    ((feature_idx as i32 * 17 + dim as i32 * 7 + seed).rem_euclid(41) - 20) as i16;
            }
        }

        layer
    }

    fn reference_forward(layer: &BaseInput, pattern_feature: &PatternFeature) -> [u8; OUTPUT_DIMS] {
        let mut acc = [0i16; HIDDEN_DIMS];
        acc.copy_from_slice(&layer.biases[..HIDDEN_DIMS]);

        for feature_idx in 0..NUM_PATTERN_FEATURES {
            let row =
                PATTERN_FEATURE_OFFSETS[feature_idx] + usize::from(pattern_feature[feature_idx]);
            let start = row * HIDDEN_DIMS;
            for (acc_value, &weight) in acc
                .iter_mut()
                .zip(&layer.weights[start..start + HIDDEN_DIMS])
            {
                *acc_value += weight;
            }
        }

        let mut output = [0; OUTPUT_DIMS];
        for idx in 0..OUTPUT_DIMS {
            let lo = acc[idx].clamp(0, ACTIVATION_MAX) as u32;
            let hi = acc[idx + OUTPUT_DIMS].clamp(0, ACTIVATION_MAX) as u32;
            output[idx] = ((lo * hi) >> ACTIVATION_SHIFT) as u8;
        }
        output
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn dispatch_ready_layer(natural: &BaseInput) -> BaseInput {
        let mut layer = BaseInput {
            biases: natural.biases,
            weights: natural.weights.clone(),
        };
        permute_rows(layer.biases.as_mut_slice(), HIDDEN_DIMS);
        permute_rows(layer.weights.as_mut_slice(), HIDDEN_DIMS);
        layer
    }

    fn as_uninit_mut(
        buf: &mut Align64<[u8; OUTPUT_DIMS]>,
    ) -> &mut Align64<[MaybeUninit<u8>; OUTPUT_DIMS]> {
        // SAFETY: identical layout; tests write only initialized bytes.
        unsafe { &mut *std::ptr::from_mut(buf).cast() }
    }

    #[test]
    fn forward_scalar_matches_independent_accumulate_and_activation_reference() {
        let pattern_feature = valid_pattern_feature(4099);
        let layer = build_layer(&pattern_feature, 23);
        let expected = reference_forward(&layer, &pattern_feature);
        let mut actual = Align64([0xCC; OUTPUT_DIMS]);

        layer.forward_scalar(&pattern_feature, as_uninit_mut(&mut actual));

        assert_eq!(actual.as_ref(), &expected);
    }

    #[test]
    fn dispatched_base_handles_wrapping_products_and_output_boundaries() {
        let pattern = PatternFeature::new();
        let mut layer = BaseInput {
            biases: Align64([0; HIDDEN_DIMS]),
            weights: AlignedBuffer::zeroed(INPUT_FEATURE_DIMS * HIDDEN_DIMS),
        };
        layer.weights[..HIDDEN_DIMS].fill(i16::MAX);
        let edges = [i16::MIN, -1, 0, 1, 31, 32, 255, 509, 510, 511, i16::MAX];
        let mut expected = [0; OUTPUT_DIMS];
        for (i, result) in expected.iter_mut().enumerate() {
            let lo = edges[i % edges.len()];
            let hi = edges[(i / edges.len()) % edges.len()];
            layer.biases[i] = lo.wrapping_sub(i16::MAX);
            layer.biases[i + OUTPUT_DIMS] = hi.wrapping_sub(i16::MAX);
            let product = i32::from(lo.clamp(0, 510)) * i32::from(hi.clamp(0, 510));
            *result = (product / 1024) as u8;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            permute_rows(layer.biases.as_mut_slice(), HIDDEN_DIMS);
            permute_rows(layer.weights.as_mut_slice(), HIDDEN_DIMS);
        }

        let mut output = Align64([MaybeUninit::new(0xCC); OUTPUT_DIMS * 2]);
        layer.forward(&pattern, output.sub_array_mut::<0, OUTPUT_DIMS>());
        let output = unsafe { output.assume_init_ref() };
        assert_eq!(&output[..OUTPUT_DIMS], &expected);
        assert_eq!(&output[OUTPUT_DIMS..], &[0xCC; OUTPUT_DIMS]);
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
