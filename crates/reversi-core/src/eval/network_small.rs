//! Small neural network for endgame evaluation (ply 30-59).
//!
//! v7.0.0 architecture (NRW1):
//! - 3 ten-ply `OrbitD4SmallTable` phase tables (~22.5 MB/phase, `r^2`-paired 128 B/val)
//! - 30 per-ply linear output layers (`i32` bias + `i16[16]` weights)
//! - `score = ((bias + dot(x_phased, W_out)) >> 6).clamp(Score::MIN + 1, Score::MAX - 1)`

use std::io;
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
use std::mem::MaybeUninit;
use std::path::Path;

use crate::eval::feature_transformer::OrbitD4SmallTable;
use crate::eval::nrw1::NrwReader;
use crate::eval::pattern_feature::PatternFeature;
use crate::score::Score;
use crate::util::align::Align64;

/// Hidden layer dimension (8-view pooled `OrbitD4SmallTable` output).
const PHASED_OUTPUT_DIMS: usize = OrbitD4SmallTable::UNITS;

/// Fixed-point scaling factor for output weights (divide by 2^6).
const OUTPUT_WEIGHT_SCALE_BITS: u32 = 6;

/// Number of input phase tables, each covering 10 endgame plies.
const NUM_INPUT_LAYERS: usize = 3;

/// Number of output layers (one per endgame ply from 30 to 59).
const NUM_OUTPUT_LAYERS: usize = 30;

/// The ply at which the endgame phase begins.
pub(crate) const ENDGAME_START_PLY: usize = 30;

/// Number of plies each input layer covers (30 / 3 = 10 plies per layer).
const INPUT_LAYER_SEGMENT_SIZE: usize = NUM_OUTPUT_LAYERS / NUM_INPUT_LAYERS;

/// Small neural network optimized for endgame positions.
///
/// Output weights and biases are stored in SoA form so each ply's 16 `i16`
/// weights are 32-byte aligned and all 30 biases share two cache lines.
pub struct NetworkSmall {
    input_layers: [OrbitD4SmallTable; NUM_INPUT_LAYERS],
    output_weights: Align64<[[i16; PHASED_OUTPUT_DIMS]; NUM_OUTPUT_LAYERS]>,
    output_biases: [i32; NUM_OUTPUT_LAYERS],
}

impl NetworkSmall {
    /// Creates a new small network from an NRW1 weights file.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the file cannot be opened or the weights are malformed.
    pub fn new(file_path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(file_path)?;
        Self::from_bytes(&bytes)
    }

    /// Creates a new small network from an NRW1 in-memory blob.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the weights are malformed.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut reader = NrwReader::new(bytes)?;

        let mut input_layers = Vec::with_capacity(NUM_INPUT_LAYERS);
        for _ in 0..NUM_INPUT_LAYERS {
            input_layers.push(OrbitD4SmallTable::load(&mut reader)?);
        }

        let mut output_weights = Align64([[0i16; PHASED_OUTPUT_DIMS]; NUM_OUTPUT_LAYERS]);
        let mut output_biases = [0i32; NUM_OUTPUT_LAYERS];

        for ply_off in 0..NUM_OUTPUT_LAYERS {
            let mut bias = [0i32; 1];
            reader.read_i32_slice(&mut bias)?;
            output_biases[ply_off] = bias[0];

            reader.read_rice_i16(&mut output_weights.0[ply_off])?;
        }

        reader.expect_eof()?;

        let Ok(input_layers) = <[OrbitD4SmallTable; NUM_INPUT_LAYERS]>::try_from(input_layers)
        else {
            unreachable!()
        };

        Ok(Self {
            input_layers,
            output_weights,
            output_biases,
        })
    }

    /// Evaluates a position using the small network.
    ///
    /// # Panics
    ///
    /// Panics if `ply` is outside the endgame range `[30, 60)`.
    #[inline(always)]
    pub fn evaluate(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        debug_assert!(ply >= ENDGAME_START_PLY);
        debug_assert!(ply < ENDGAME_START_PLY + NUM_OUTPUT_LAYERS);

        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => {
                // SAFETY: `avx512bw` is statically enabled.
                unsafe { self.evaluate_avx512(pattern_feature, ply) }
            }
            all(target_arch = "x86_64", target_feature = "avx2") => {
                // SAFETY: `avx2` is statically enabled.
                unsafe { self.evaluate_avx2(pattern_feature, ply) }
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                // SAFETY: `neon` is statically enabled.
                unsafe { self.evaluate_neon(pattern_feature, ply) }
            }
            _ => {
                let ply_offset = ply - ENDGAME_START_PLY;
                let input_layer = &self.input_layers[ply_offset / INPUT_LAYER_SEGMENT_SIZE];
                let sum = Self::forward_scalar(
                    pattern_feature,
                    input_layer,
                    &self.output_weights.0[ply_offset],
                );
                Self::finalize_score(sum, self.output_biases[ply_offset])
            }
        }
    }

    #[inline(always)]
    fn finalize_score(sum: i32, bias: i32) -> Score {
        let score = (sum.wrapping_add(bias) >> OUTPUT_WEIGHT_SCALE_BITS)
            .clamp(Score::MIN.value() + 1, Score::MAX.value() - 1);
        Score::from_raw(score)
    }

    /// Evaluates using AVX-512BW (`vpmaddwd` computes the 16-lane `i16` dot
    /// product in one YMM register).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    #[inline(never)]
    unsafe fn evaluate_avx512(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        use crate::eval::util::m256_hadd;
        use std::arch::x86_64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let input_layer = &self.input_layers[ply_offset / INPUT_LAYER_SEGMENT_SIZE];
        let weights = &self.output_weights.0[ply_offset];
        unsafe {
            let x_i16 = input_layer.forward_avx512_16_i16_reg(pattern_feature);
            let w_i16 = _mm256_load_si256(weights.as_ptr().cast::<__m256i>());
            let sum = m256_hadd(_mm256_madd_epi16(x_i16, w_i16));
            Self::finalize_score(sum, self.output_biases[ply_offset])
        }
    }

    /// Evaluates using AVX2 (`vpmaddwd` computes the 16-lane `i16` dot
    /// product in one YMM register).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    unsafe fn evaluate_avx2(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        use crate::eval::util::m256_hadd;
        use std::arch::x86_64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let input_layer = &self.input_layers[ply_offset / INPUT_LAYER_SEGMENT_SIZE];
        let weights = &self.output_weights.0[ply_offset];
        unsafe {
            let x_i16 = input_layer.forward_avx2_16_i16_reg(pattern_feature);
            let w_i16 = _mm256_load_si256(weights.as_ptr().cast::<__m256i>());
            let sum = m256_hadd(_mm256_madd_epi16(x_i16, w_i16));
            Self::finalize_score(sum, self.output_biases[ply_offset])
        }
    }

    /// Evaluates using ARM NEON, keeping the 16 pooled activations in registers
    /// and fusing the rounded `>> 8` shift with the 16-lane `i16` output dot product.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    #[inline(never)]
    unsafe fn evaluate_neon(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        use std::arch::aarch64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let input_layer = &self.input_layers[ply_offset / INPUT_LAYER_SEGMENT_SIZE];
        let w_ptr = self.output_weights.0[ply_offset].as_ptr();
        unsafe {
            let [s0, s1] = input_layer.forward_neon_16_pooled_u16_regs(pattern_feature);
            let x0 = vreinterpretq_s16_u16(vrshrq_n_u16::<8>(s0));
            let x1 = vreinterpretq_s16_u16(vrshrq_n_u16::<8>(s1));

            let w0 = vld1q_s16(w_ptr);
            let w1 = vld1q_s16(w_ptr.add(8));

            let mut acc0 = vmull_s16(vget_low_s16(x0), vget_low_s16(w0));
            let mut acc1 = vmull_high_s16(x0, w0);
            acc0 = vmlal_s16(acc0, vget_low_s16(x1), vget_low_s16(w1));
            acc1 = vmlal_high_s16(acc1, x1, w1);

            let sum = vaddvq_s32(vaddq_s32(acc0, acc1));
            Self::finalize_score(sum, self.output_biases[ply_offset])
        }
    }

    #[cfg(any(
        test,
        not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon")
        ))
    ))]
    fn forward_scalar(
        pattern_feature: &PatternFeature,
        input_layer: &OrbitD4SmallTable,
        weights: &[i16; PHASED_OUTPUT_DIMS],
    ) -> i32 {
        let mut x_phased = Align64::<[MaybeUninit<u8>; PHASED_OUTPUT_DIMS]>::uninit();
        input_layer.forward_scalar(pattern_feature, &mut x_phased);
        let x_phased = unsafe { x_phased.assume_init_ref() };
        let mut sum = 0i32;
        for (&x, &w) in x_phased.0.iter().zip(weights.iter()) {
            sum = sum.wrapping_add(i32::from(x) * i32::from(w));
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::nrw1::test_util::NrwWriter;
    use crate::eval::pattern_feature::{
        INPUT_FEATURE_DIMS, NUM_PATTERN_FEATURES, calc_pattern_size,
    };

    #[test]
    fn small_network_round_trips_nrw1_and_matches_scalar_reference() {
        let mut writer = NrwWriter::new();
        for phase in 0..NUM_INPUT_LAYERS {
            let mut bias = [0i16; PHASED_OUTPUT_DIMS];
            bias[0] = 100 + 20 * phase as i16;
            bias[15] = 80;
            let mut weights = vec![0i8; INPUT_FEATURE_DIMS * PHASED_OUTPUT_DIMS];
            weights[PHASED_OUTPUT_DIMS] = 12; // row 1, unit 0
            writer.write_i16(&bias);
            writer.write_i8(&weights);
        }
        for ply_off in 0..NUM_OUTPUT_LAYERS {
            let bias = [64 * ply_off as i32 - 320];
            let mut weights = [0i16; PHASED_OUTPUT_DIMS];
            weights[0] = 17;
            weights[15] = -9;
            writer.write_i32(&bias);
            writer.write_i16(&weights);
        }
        let bytes = writer.finish();
        let net = NetworkSmall::from_bytes(&bytes).unwrap();

        let mut pf = PatternFeature::new();
        for idx in 0..NUM_PATTERN_FEATURES {
            pf.set(idx, ((idx * 37 + 5) % calc_pattern_size(idx)) as u16);
        }
        for ply in ENDGAME_START_PLY..ENDGAME_START_PLY + NUM_OUTPUT_LAYERS {
            let ply_off = ply - ENDGAME_START_PLY;
            let input_layer = &net.input_layers[ply_off / INPUT_LAYER_SEGMENT_SIZE];
            let weights = &net.output_weights.0[ply_off];
            let scalar = NetworkSmall::forward_scalar(&pf, input_layer, weights);
            let expected = NetworkSmall::finalize_score(scalar, net.output_biases[ply_off]).value();
            assert_eq!(net.evaluate(&pf, ply).value(), expected);
        }

        // Reject truncated or trailing data.
        assert_eq!(
            NetworkSmall::from_bytes(&bytes[..bytes.len() - 1])
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
        let mut extra = bytes.clone();
        extra.push(0);
        assert_eq!(
            NetworkSmall::from_bytes(&extra).err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
