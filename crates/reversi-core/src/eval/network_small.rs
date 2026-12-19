//! The small network shares one 16-unit D4 input table across 20 plies.
//! Each ply has a linear output layer with an `i32` bias and 16 `i16` weights.

use std::io;
use std::path::Path;

use crate::eval::feature_transformer::OrbitD4SmallTable;
use crate::eval::nrw1::NrwReader;
use crate::eval::pattern_feature::PatternFeature;
use crate::score::Score;
use crate::util::align::Align64;

const SHARED_OUTPUT_DIMS: usize = OrbitD4SmallTable::UNITS;

const _: () = assert!(SHARED_OUTPUT_DIMS == 16);

const OUTPUT_WEIGHT_SCALE_BITS: u32 = 6;
const NUM_OUTPUT_LAYERS: usize = 20;

pub(crate) const ENDGAME_START_PLY: usize = 30;
pub(crate) const ENDGAME_END_PLY: usize = ENDGAME_START_PLY + NUM_OUTPUT_LAYERS;

/// Endgame evaluator for plies 30 through 49.
pub struct NetworkSmall {
    input_layer: OrbitD4SmallTable,
    output_weights: Align64<[[i16; SHARED_OUTPUT_DIMS]; NUM_OUTPUT_LAYERS]>,
    output_biases: [i32; NUM_OUTPUT_LAYERS],
}

impl NetworkSmall {
    /// Loads the small network from a weights file.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the file cannot be opened or the weights are malformed.
    pub fn new(file_path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(file_path)?;
        Self::from_bytes(&bytes)
    }

    /// Decodes the small network from the supplied weights.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the weights are malformed.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut reader = NrwReader::new(bytes)?;

        let input_layer = OrbitD4SmallTable::load(&mut reader)?;

        let mut output_weights = Align64([[0i16; SHARED_OUTPUT_DIMS]; NUM_OUTPUT_LAYERS]);
        let mut output_biases = [0i32; NUM_OUTPUT_LAYERS];

        for ply_off in 0..NUM_OUTPUT_LAYERS {
            let mut bias = [0i32; 1];
            reader.read_i32_slice(&mut bias)?;
            output_biases[ply_off] = bias[0];

            reader.read_rice_i16(&mut output_weights.0[ply_off])?;
        }

        reader.expect_eof()?;

        Ok(Self {
            input_layer,
            output_weights,
            output_biases,
        })
    }

    /// Returns the score from the perspective encoded by `pattern_feature`.
    ///
    /// # Panics
    ///
    /// Panics if `ply` is outside the endgame range `[30, 50)`.
    #[inline(always)]
    pub fn evaluate(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        debug_assert!(ply >= ENDGAME_START_PLY);
        debug_assert!(ply < ENDGAME_END_PLY);

        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => {
                self.evaluate_avx512(pattern_feature, ply)
            }
            all(target_arch = "x86_64", target_feature = "avx2") => {
                self.evaluate_avx2(pattern_feature, ply)
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                self.evaluate_neon(pattern_feature, ply)
            }
            _ => {
                let ply_offset = ply - ENDGAME_START_PLY;
                let sum = Self::forward_scalar(
                    pattern_feature,
                    &self.input_layer,
                    &self.output_weights.0[ply_offset],
                );
                Self::finalize_score(sum, self.output_biases[ply_offset])
            }
        }
    }

    /// Evaluates the position and computes an auxiliary `i16` dot-product risk
    /// score from the same 16 pooled hidden activations (with no extra table lookups).
    ///
    /// # Panics
    ///
    /// Panics if `ply` is outside the endgame range `[30, 50)`.
    #[inline(always)]
    pub fn evaluate_with_complexity(
        &self,
        pattern_feature: &PatternFeature,
        ply: usize,
        complexity_weights: &Align64<[i16; SHARED_OUTPUT_DIMS]>,
        complexity_bias: i32,
    ) -> (Score, i32) {
        debug_assert!(ply >= ENDGAME_START_PLY);
        debug_assert!(ply < ENDGAME_END_PLY);

        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => self
                .evaluate_with_complexity_avx512(
                    pattern_feature,
                    ply,
                    complexity_weights,
                    complexity_bias,
                ),
            all(target_arch = "x86_64", target_feature = "avx2") => self
                .evaluate_with_complexity_avx2(
                    pattern_feature,
                    ply,
                    complexity_weights,
                    complexity_bias,
                ),
            all(target_arch = "aarch64", target_feature = "neon") => self
                .evaluate_with_complexity_neon(
                    pattern_feature,
                    ply,
                    complexity_weights,
                    complexity_bias,
                ),
            _ => {
                let ply_offset = ply - ENDGAME_START_PLY;
                let x_shared = self.input_layer.forward_scalar(pattern_feature);
                let mut sum = 0i32;
                let mut csum = complexity_bias;
                for ((&x, &w), &cw) in x_shared
                    .iter()
                    .zip(&self.output_weights.0[ply_offset])
                    .zip(&complexity_weights.0)
                {
                    let xi = i32::from(x);
                    sum = sum.wrapping_add(xi * i32::from(w));
                    csum = csum.wrapping_add(xi * i32::from(cw));
                }
                (
                    Self::finalize_score(sum, self.output_biases[ply_offset]),
                    csum,
                )
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(never)]
    fn evaluate_with_complexity_avx512(
        &self,
        pattern_feature: &PatternFeature,
        ply: usize,
        complexity_weights: &Align64<[i16; SHARED_OUTPUT_DIMS]>,
        complexity_bias: i32,
    ) -> (Score, i32) {
        use crate::eval::util::m256_hadd;
        use std::arch::x86_64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let weights = &self.output_weights.0[ply_offset];
        unsafe {
            let x_i16 = self.input_layer.forward_avx512_16_i16_reg(pattern_feature);
            let w_i16 = _mm256_load_si256(weights.as_ptr().cast::<__m256i>());
            let cw_i16 = _mm256_load_si256(complexity_weights.0.as_ptr().cast::<__m256i>());
            let sum = m256_hadd(_mm256_madd_epi16(x_i16, w_i16));
            let csum = m256_hadd(_mm256_madd_epi16(x_i16, cw_i16)).wrapping_add(complexity_bias);
            (
                Self::finalize_score(sum, self.output_biases[ply_offset]),
                csum,
            )
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[inline(never)]
    fn evaluate_with_complexity_avx2(
        &self,
        pattern_feature: &PatternFeature,
        ply: usize,
        complexity_weights: &Align64<[i16; SHARED_OUTPUT_DIMS]>,
        complexity_bias: i32,
    ) -> (Score, i32) {
        use crate::eval::util::m256_hadd;
        use std::arch::x86_64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let weights = &self.output_weights.0[ply_offset];
        unsafe {
            let x_i16 = self.input_layer.forward_avx2_16_i16_reg(pattern_feature);
            let w_i16 = _mm256_load_si256(weights.as_ptr().cast::<__m256i>());
            let cw_i16 = _mm256_load_si256(complexity_weights.0.as_ptr().cast::<__m256i>());
            let sum = m256_hadd(_mm256_madd_epi16(x_i16, w_i16));
            let csum = m256_hadd(_mm256_madd_epi16(x_i16, cw_i16)).wrapping_add(complexity_bias);
            (
                Self::finalize_score(sum, self.output_biases[ply_offset]),
                csum,
            )
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(never)]
    fn evaluate_with_complexity_neon(
        &self,
        pattern_feature: &PatternFeature,
        ply: usize,
        complexity_weights: &Align64<[i16; SHARED_OUTPUT_DIMS]>,
        complexity_bias: i32,
    ) -> (Score, i32) {
        use std::arch::aarch64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let w_ptr = self.output_weights.0[ply_offset].as_ptr();
        let cw_ptr = complexity_weights.0.as_ptr();
        unsafe {
            let [s0, s1] = self
                .input_layer
                .forward_neon_16_pooled_u16_regs(pattern_feature);
            let x0 = vreinterpretq_s16_u16(vrshrq_n_u16::<8>(s0));
            let x1 = vreinterpretq_s16_u16(vrshrq_n_u16::<8>(s1));

            let w0 = vld1q_s16(w_ptr);
            let w1 = vld1q_s16(w_ptr.add(8));
            let acc0 = vmlal_high_s16(vmull_s16(vget_low_s16(x0), vget_low_s16(w0)), x0, w0);
            let acc1 = vmlal_high_s16(vmull_s16(vget_low_s16(x1), vget_low_s16(w1)), x1, w1);
            let sum = vaddvq_s32(acc0).wrapping_add(vaddvq_s32(acc1));

            let cw0 = vld1q_s16(cw_ptr);
            let cw1 = vld1q_s16(cw_ptr.add(8));
            let cacc0 = vmlal_high_s16(vmull_s16(vget_low_s16(x0), vget_low_s16(cw0)), x0, cw0);
            let cacc1 = vmlal_high_s16(vmull_s16(vget_low_s16(x1), vget_low_s16(cw1)), x1, cw1);
            let csum = vaddvq_s32(cacc0)
                .wrapping_add(vaddvq_s32(cacc1))
                .wrapping_add(complexity_bias);

            (
                Self::finalize_score(sum, self.output_biases[ply_offset]),
                csum,
            )
        }
    }

    #[inline(always)]
    fn finalize_score(sum: i32, bias: i32) -> Score {
        let score = (sum.wrapping_add(bias) >> OUTPUT_WEIGHT_SCALE_BITS)
            .clamp(Score::MIN.value() + 1, Score::MAX.value() - 1);
        Score::from_raw(score)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(never)]
    fn evaluate_avx512(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        use crate::eval::util::m256_hadd;
        use std::arch::x86_64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let weights = &self.output_weights.0[ply_offset];
        unsafe {
            let x_i16 = self.input_layer.forward_avx512_16_i16_reg(pattern_feature);
            let w_i16 = _mm256_load_si256(weights.as_ptr().cast::<__m256i>());
            let sum = m256_hadd(_mm256_madd_epi16(x_i16, w_i16));
            Self::finalize_score(sum, self.output_biases[ply_offset])
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[inline(never)]
    fn evaluate_avx2(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        use crate::eval::util::m256_hadd;
        use std::arch::x86_64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let weights = &self.output_weights.0[ply_offset];
        unsafe {
            let x_i16 = self.input_layer.forward_avx2_16_i16_reg(pattern_feature);
            let w_i16 = _mm256_load_si256(weights.as_ptr().cast::<__m256i>());
            let sum = m256_hadd(_mm256_madd_epi16(x_i16, w_i16));
            Self::finalize_score(sum, self.output_biases[ply_offset])
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(never)]
    fn evaluate_neon(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        use std::arch::aarch64::*;

        let ply_offset = ply - ENDGAME_START_PLY;
        let w_ptr = self.output_weights.0[ply_offset].as_ptr();
        unsafe {
            let [s0, s1] = self
                .input_layer
                .forward_neon_16_pooled_u16_regs(pattern_feature);
            let x0 = vreinterpretq_s16_u16(vrshrq_n_u16::<8>(s0));
            let x1 = vreinterpretq_s16_u16(vrshrq_n_u16::<8>(s1));

            let w0 = vld1q_s16(w_ptr);
            let w1 = vld1q_s16(w_ptr.add(8));

            let acc0 = vmlal_high_s16(vmull_s16(vget_low_s16(x0), vget_low_s16(w0)), x0, w0);
            let acc1 = vmlal_high_s16(vmull_s16(vget_low_s16(x1), vget_low_s16(w1)), x1, w1);

            let sum = vaddvq_s32(acc0).wrapping_add(vaddvq_s32(acc1));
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
        weights: &[i16; SHARED_OUTPUT_DIMS],
    ) -> i32 {
        let x_shared = input_layer.forward_scalar(pattern_feature);
        let mut sum = 0i32;
        for (x, &w) in x_shared.into_iter().zip(weights) {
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

    #[track_caller]
    fn assert_scores(net: &NetworkSmall, pf: &PatternFeature, expected: [i32; 20]) {
        for (off, score) in expected.into_iter().enumerate() {
            let ply = 30 + off;
            assert_eq!(net.evaluate(pf, ply).value(), score, "ply {ply}");

            #[cfg(any(
                all(target_arch = "x86_64", target_feature = "avx2"),
                all(target_arch = "aarch64", target_feature = "neon")
            ))]
            {
                let sum =
                    NetworkSmall::forward_scalar(pf, &net.input_layer, &net.output_weights.0[off]);
                let scalar = NetworkSmall::finalize_score(sum, net.output_biases[off]);
                assert_eq!(scalar.value(), score, "scalar ply {ply}");
            }
        }
    }

    #[test]
    fn small_network_round_trips_weights_and_uses_the_selected_output_layer() {
        let mut writer = NrwWriter::new();
        let mut bias = [0i16; SHARED_OUTPUT_DIMS];
        bias[0] = 100;
        bias[1] = 255;
        bias[2] = 12;
        bias[15] = 80;
        let mut weights = vec![0i8; INPUT_FEATURE_DIMS * SHARED_OUTPUT_DIMS];
        weights[SHARED_OUTPUT_DIMS] = 12; // row 1, unit 0
        weights[SHARED_OUTPUT_DIMS + 15] = -7; // row 1, unit 15
        writer.write_i16(&bias);
        writer.write_i8(&weights);

        for ply_off in 0..NUM_OUTPUT_LAYERS {
            let bias = [64 * ply_off as i32 - 320];
            let mut weights = [0i16; SHARED_OUTPUT_DIMS];
            weights[0] = 17;
            weights[1] = 64;
            weights[2] = -64;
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
        pf.set(0, 1);
        let activations = net.input_layer.forward_scalar(&pf);
        assert_eq!([0, 1, 2, 15].map(|u| activations[u]), [40, 254, 1, 24]);
        assert_scores(&net, &pf, std::array::from_fn(|off| 255 + off as i32));

        let cw = Align64([
            48, -8, -1, -14, -2, 4, 37, 24, 18, -1, -2, 80, 20, -1, 43, 15,
        ]);
        let cbias = -5602;
        let expected_risk: i32 = activations
            .iter()
            .zip(&cw.0)
            .fold(cbias, |acc, (&x, &w)| acc + i32::from(x) * i32::from(w));
        for ply in [30, 40, 49] {
            let (score, risk) = net.evaluate_with_complexity(&pf, ply, &cw, cbias);
            assert_eq!(score, net.evaluate(&pf, ply));
            assert_eq!(risk, expected_risk);
        }

        for ply in [29, 50] {
            let result = std::panic::catch_unwind(|| net.evaluate(&pf, ply));
            assert!(result.is_err(), "accepted ply {ply}");
        }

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

    #[test]
    fn small_network_covers_all_lanes_negative_scores_and_clamping() {
        let mut writer = NrwWriter::new();
        let input_bias: [i16; SHARED_OUTPUT_DIMS] = std::array::from_fn(|u| 40 + (u as i16) * 14);
        writer.write_i16(&input_bias);
        writer.write_i8(&vec![0i8; INPUT_FEATURE_DIMS * SHARED_OUTPUT_DIMS]);

        let mut output_biases = [0i32; NUM_OUTPUT_LAYERS];
        let mut output_weights = [[0i16; SHARED_OUTPUT_DIMS]; NUM_OUTPUT_LAYERS];
        for ply_off in 0..NUM_OUTPUT_LAYERS {
            output_weights[ply_off] = std::array::from_fn(|u| {
                let mag = ((ply_off + 1) * 37 + (u + 1) * 19) as i16;
                if (u + ply_off) % 2 == 0 { mag } else { -mag }
            });
            output_biases[ply_off] = -64 * (ply_off as i32 + 1) - 13;
        }
        output_weights[0][0] = i16::MAX;
        output_weights[0][1] = i16::MIN;
        output_biases[1] = 10_000_000;
        output_biases[2] = -10_000_000;
        output_biases[3] = i32::MAX;
        output_biases[4] = i32::MIN;
        output_weights[5] = [-1i16; SHARED_OUTPUT_DIMS];
        output_biases[5] = -33;

        for ply_off in 0..NUM_OUTPUT_LAYERS {
            writer.write_i32(&[output_biases[ply_off]]);
            writer.write_i16(&output_weights[ply_off]);
        }

        let net = NetworkSmall::from_bytes(&writer.finish()).unwrap();
        let activations = input_bias.map(|bias| {
            let view = (i32::from(bias).pow(2) + 4) / 8;
            (8 * view + 128) / 256
        });
        let reference_score = |off: usize| {
            let dot: i32 = activations
                .into_iter()
                .zip(output_weights[off])
                .map(|(x, w)| x * i32::from(w))
                .sum();
            let total = (i64::from(dot) + i64::from(output_biases[off])) as i32;
            total.div_euclid(64).clamp(-16_383, 16_383)
        };
        let expected = std::array::from_fn(reference_score);
        assert_scores(&net, &PatternFeature::new(), expected);
    }
}
