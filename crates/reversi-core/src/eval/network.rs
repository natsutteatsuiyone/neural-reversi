//! Main neural network for position evaluation (v7.0.0 NRW1).
//!
//! Architecture:
//! - `input_tables`: 6 ten-ply `CompactD4PairTable` phase tables (64 B/row interleaved `shared` + `phased`)
//! - `layer_stacks`: 60 per-ply stacks (`L1 64->16`, `L2 32->32`, `Out 160->1` with input skip)

use std::io;
use std::path::Path;

use crate::eval::feature_transformer::CompactD4PairTable;
use crate::eval::network::layer_stack::{LayerStack, NUM_LAYER_STACKS, load_layer_stacks};
use crate::eval::nrw1::{D4OrbitCanon, NrwReader, d4_orbit_canon};
use crate::eval::pattern_feature::PatternFeature;
use crate::eval::util::ceil_to_multiple;
use crate::score::Score;

mod activations;
mod layer_stack;
mod linear_layer;
mod output_layer;

const SHARED_OUTPUT_DIMS: usize = 32;
const PHASED_OUTPUT_DIMS: usize = 32;
const NUM_PHASED_INPUTS: usize = 6;
const PHASED_INPUT_BUCKET_SIZE: usize = NUM_LAYER_STACKS / NUM_PHASED_INPUTS;

const L1_INPUT_DIMS: usize = SHARED_OUTPUT_DIMS + PHASED_OUTPUT_DIMS;
const L1_PADDED_INPUT_DIMS: usize = ceil_to_multiple(L1_INPUT_DIMS, 32);
const L1_OUTPUT_DIMS: usize = 16;
const L1_PADDED_OUTPUT_DIMS: usize = ceil_to_multiple(L1_OUTPUT_DIMS, 16);

const L2_INPUT_DIMS: usize = L1_OUTPUT_DIMS * 2;
const L2_PADDED_INPUT_DIMS: usize = ceil_to_multiple(L2_INPUT_DIMS, 32);
const L2_OUTPUT_DIMS: usize = 32;
const L2_PADDED_OUTPUT_DIMS: usize = ceil_to_multiple(L2_OUTPUT_DIMS, 32);
const L2_ACT_DIMS: usize = L2_OUTPUT_DIMS * 2;

const LO_INPUT_DIMS: usize = L2_INPUT_DIMS + L2_ACT_DIMS + L1_INPUT_DIMS;

const _: () = assert!(SHARED_OUTPUT_DIMS == CompactD4PairTable::UNITS);
const _: () = assert!(PHASED_OUTPUT_DIMS == CompactD4PairTable::UNITS);
const _: () = assert!(L1_INPUT_DIMS == 64);
const _: () = assert!(L1_INPUT_DIMS == L1_PADDED_INPUT_DIMS);
const _: () = assert!(LO_INPUT_DIMS == 160);

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    not(target_feature = "dotprod")
))]
#[derive(Clone, Copy)]
enum NeonTier {
    I8mm,
    DotProd,
    Base,
}

/// Main neural network structure for position evaluation.
pub struct Network {
    input_tables: Box<[CompactD4PairTable; NUM_PHASED_INPUTS]>,
    layer_stacks: Box<[LayerStack; NUM_LAYER_STACKS]>,
    d4_canon: &'static D4OrbitCanon,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        not(target_feature = "avx512vnni")
    ))]
    use_avx512_vnni: bool,
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "dotprod",
        not(target_feature = "i8mm")
    ))]
    use_neon_i8mm: bool,
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(target_feature = "dotprod")
    ))]
    neon_tier: NeonTier,
}

impl Network {
    /// Creates a new network by loading weights from an NRW1 file.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the file cannot be opened or the weights are malformed.
    pub fn new(file_path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(file_path)?;
        Self::from_bytes(&bytes)
    }

    /// Creates a new network by loading weights from an NRW1 in-memory blob.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the weights are malformed.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut reader = NrwReader::new(bytes)?;
        let input_tables = CompactD4PairTable::load_phases::<NUM_PHASED_INPUTS>(&mut reader)?;
        let layer_stacks = load_layer_stacks(&mut reader)?;
        reader.expect_eof()?;

        Ok(Network {
            input_tables,
            layer_stacks,
            d4_canon: d4_orbit_canon(),
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                not(target_feature = "avx512vnni")
            ))]
            use_avx512_vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "dotprod",
                not(target_feature = "i8mm")
            ))]
            use_neon_i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                not(target_feature = "dotprod")
            ))]
            neon_tier: if std::arch::is_aarch64_feature_detected!("i8mm")
                && std::arch::is_aarch64_feature_detected!("dotprod")
            {
                NeonTier::I8mm
            } else if std::arch::is_aarch64_feature_detected!("dotprod") {
                NeonTier::DotProd
            } else {
                NeonTier::Base
            },
        })
    }

    /// Returns the score from the perspective encoded by `pattern_feature`.
    ///
    /// # Panics
    ///
    /// Panics if `ply >= 60`.
    #[inline(always)]
    pub fn evaluate(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        cfg_select! {
            all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vnni"
            ) => {
                // SAFETY: `avx512bw`, `avx512vl`, and `avx512vnni` are statically enabled.
                unsafe { self.evaluate_avx512_vnni(pattern_feature, ply) }
            }
            all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl"
            ) => {
                if self.use_avx512_vnni {
                    // SAFETY: `use_avx512_vnni` is set only when `avx512vnni` is detected.
                    unsafe { self.evaluate_avx512_vnni(pattern_feature, ply) }
                } else {
                    self.evaluate_default(pattern_feature, ply)
                }
            }
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "dotprod",
                target_feature = "i8mm"
            ) => {
                // SAFETY: `neon`, `dotprod`, and `i8mm` are statically enabled.
                unsafe { self.evaluate_neon_i8mm(pattern_feature, ply) }
            }
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "dotprod"
            ) => {
                if self.use_neon_i8mm {
                    // SAFETY: `dotprod` is statically enabled and `i8mm` was detected.
                    unsafe { self.evaluate_neon_i8mm(pattern_feature, ply) }
                } else {
                    // SAFETY: `neon` and `dotprod` are statically enabled.
                    unsafe { self.evaluate_neon_dotprod(pattern_feature, ply) }
                }
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                match self.neon_tier {
                    // SAFETY: `neon_tier` records features detected at construction time.
                    NeonTier::I8mm => unsafe { self.evaluate_neon_i8mm(pattern_feature, ply) },
                    NeonTier::DotProd => unsafe {
                        self.evaluate_neon_dotprod(pattern_feature, ply)
                    },
                    NeonTier::Base => unsafe { self.evaluate_neon_base(pattern_feature, ply) },
                }
            }
            _ => self.evaluate_default(pattern_feature, ply),
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    #[target_feature(enable = "avx512bw,avx512vl,avx512vnni")]
    #[inline(never)]
    fn evaluate_avx512_vnni(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        use crate::util::align::Align64;

        let stack = &self.layer_stacks[ply];
        let input = &self.input_tables[ply / PHASED_INPUT_BUCKET_SIZE];

        let mut l1_input = Align64::uninit();
        // SAFETY: `avx512bw` is enabled by this function's `target_feature` attribute
        // and `pattern_feature` holds valid in-range pattern feature values.
        unsafe {
            input.forward_avx512_inline(self.d4_canon, pattern_feature, &mut l1_input);
        }
        // SAFETY: `forward_avx512_inline` initializes all 64 bytes of `l1_input`,
        // and `avx512vnni` is enabled by this function's `target_feature` attribute.
        unsafe {
            let l1_input = l1_input.assume_init_ref();
            stack.forward_avx512::<true, false, false>(l1_input)
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline(never)]
    fn evaluate_neon_i8mm(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        let stack = &self.layer_stacks[ply];
        let input = &self.input_tables[ply / PHASED_INPUT_BUCKET_SIZE];
        // SAFETY: `neon` is enabled and `pattern_feature` holds valid in-range values.
        let l1_input = unsafe { input.forward_neon_regs(self.d4_canon, pattern_feature) };
        stack.forward_neon_i8mm_regs(l1_input)
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(all(target_feature = "dotprod", target_feature = "i8mm")))
    ))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline(never)]
    fn evaluate_neon_dotprod(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        let stack = &self.layer_stacks[ply];
        let input = &self.input_tables[ply / PHASED_INPUT_BUCKET_SIZE];
        // SAFETY: `neon` is enabled and `pattern_feature` holds valid in-range values.
        let l1_input = unsafe { input.forward_neon_regs(self.d4_canon, pattern_feature) };
        stack.forward_neon_dotprod_regs(l1_input)
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(target_feature = "dotprod"))
    ))]
    #[target_feature(enable = "neon")]
    #[inline(never)]
    fn evaluate_neon_base(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        let stack = &self.layer_stacks[ply];
        let input = &self.input_tables[ply / PHASED_INPUT_BUCKET_SIZE];
        // SAFETY: `neon` is enabled and `pattern_feature` holds valid in-range values.
        let l1_input = unsafe { input.forward_neon_regs(self.d4_canon, pattern_feature) };
        stack.forward_neon_base_regs(l1_input)
    }

    #[cfg(all(
        not(all(target_arch = "aarch64", target_feature = "neon")),
        any(
            test,
            not(all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vnni"
            ))
        )
    ))]
    #[inline(always)]
    fn evaluate_default(&self, pattern_feature: &PatternFeature, ply: usize) -> Score {
        let stack = &self.layer_stacks[ply];
        let input = &self.input_tables[ply / PHASED_INPUT_BUCKET_SIZE];
        let l1_input = input.forward(self.d4_canon, pattern_feature);
        stack.forward(&l1_input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::nrw1::test_util::NrwWriter;
    use crate::eval::pattern_feature::INPUT_FEATURE_DIMS;

    #[test]
    fn nrw1_main_weights_produce_the_expected_score_for_every_ply() {
        let mut w = NrwWriter::new();

        // One view sees pattern 0 = 1 (row 1); the other seven views see only bias.
        let mut shared_bias = [0i16; SHARED_OUTPUT_DIMS];
        shared_bias[0] = 150;
        let mut shared_weights = vec![0i8; INPUT_FEATURE_DIMS * SHARED_OUTPUT_DIMS];
        shared_weights[SHARED_OUTPUT_DIMS] = 20; // row 1, unit 0
        w.write_i16(&shared_bias);
        w.write_i8(&shared_weights);

        // Phased inputs: distinct unsaturated bias and row-1 weight per phase on unit 0.
        for phase in 0..NUM_PHASED_INPUTS {
            let mut phased_bias = [0i16; PHASED_OUTPUT_DIMS];
            phased_bias[0] = 96 + 16 * phase as i16;
            let mut phased_weights = vec![0i8; INPUT_FEATURE_DIMS * PHASED_OUTPUT_DIMS];
            phased_weights[PHASED_OUTPUT_DIMS] = -12 - 2 * phase as i8; // row 1, unit 0
            w.write_i16(&phased_bias);
            w.write_i8(&phased_weights);
        }

        for ply in 0..NUM_LAYER_STACKS {
            let ply_i32 = ply as i32;
            let mut l1_biases = [0i32; L1_OUTPUT_DIMS];
            l1_biases[0] = -256 + 24 * ply_i32;
            let mut l1_weights = vec![0i8; L1_OUTPUT_DIMS * L1_INPUT_DIMS];
            l1_weights[0] = 15; // row 0, shared[0]
            l1_weights[SHARED_OUTPUT_DIMS] = -2; // row 0, phased[0]
            w.write_i32(&l1_biases);
            w.write_i8(&l1_weights);

            let mut l2_biases = [0i32; L2_OUTPUT_DIMS];
            l2_biases[17] = 3_456 + 113 * ply_i32;
            let mut l2_weights = vec![0i8; L2_OUTPUT_DIMS * L2_INPUT_DIMS];
            l2_weights[17 * L2_INPUT_DIMS] = 7; // a1_sqr[0]
            l2_weights[17 * L2_INPUT_DIMS + L1_OUTPUT_DIMS] = 23; // a1_relu[0]
            w.write_i32(&l2_biases);
            w.write_i8(&l2_weights);

            let lo_bias = [64 * ply_i32 - 513];
            let mut lo_weights = [0i16; LO_INPUT_DIMS];
            lo_weights[0] = 19; // a1_sqr[0]
            lo_weights[L1_OUTPUT_DIMS] = -13; // a1_relu[0]
            lo_weights[L2_INPUT_DIMS + 17] = -61; // a2_sqr[17]
            lo_weights[L2_INPUT_DIMS + L2_OUTPUT_DIMS + 17] = 41; // a2_relu[17]
            lo_weights[L2_INPUT_DIMS + L2_ACT_DIMS] = 11; // shared[0] skip
            lo_weights[L2_INPUT_DIMS + L2_ACT_DIMS + SHARED_OUTPUT_DIMS] = -7; // phased[0] skip
            w.write_i32(&lo_bias);
            w.write_i16(&lo_weights);
        }

        let bytes = w.finish();
        let network = Network::from_bytes(&bytes).unwrap();
        let mut pf = PatternFeature::new();
        pf.set(0, 1);

        let pool = |bias: u32, row1_acc: u32| -> i32 {
            let v0 = (row1_acc * row1_acc + 4) >> 3;
            let rest = ((bias * bias + 4) >> 3) * 7;
            ((v0 + rest + 64) >> 7).min(255) as i32
        };
        let shared = pool(150, 170);
        for ply in 0..NUM_LAYER_STACKS {
            let phase = (ply / PHASED_INPUT_BUCKET_SIZE) as u32;
            let pb = 96 + 16 * phase;
            let phased = pool(pb, pb - (12 + 2 * phase));
            let ply_i32 = ply as i32;
            let l1_0 = -256 + 24 * ply_i32 + 15 * shared - 2 * phased;
            let a1_sqr = (((i64::from(l1_0).pow(2) as u64 + (1 << 19)) >> 20).min(255)) as i32;
            let a1_relu = ((l1_0 + 32) >> 6).clamp(0, 255);
            let l2_17 = 3_456 + 113 * ply_i32 + 7 * a1_sqr + 23 * a1_relu;
            let a2_sqr = (((i64::from(l2_17).pow(2) as u64 + (1 << 19)) >> 20).min(255)) as i32;
            let a2_relu = ((l2_17 + 32) >> 6).clamp(0, 255);
            let raw = 64 * ply_i32 - 513 + 19 * a1_sqr - 13 * a1_relu - 61 * a2_sqr
                + 41 * a2_relu
                + 11 * shared
                - 7 * phased;
            let expected = raw.div_euclid(64);

            assert_eq!(network.evaluate(&pf, ply).value(), expected, "ply {ply}");
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            assert_eq!(
                network.evaluate_default(&pf, ply).value(),
                expected,
                "default ply {ply}"
            );
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl"
            ))]
            if std::arch::is_x86_feature_detected!("avx512vnni") {
                assert_eq!(
                    unsafe { network.evaluate_avx512_vnni(&pf, ply) }.value(),
                    expected,
                    "avx512_vnni ply {ply}"
                );
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                assert_eq!(
                    unsafe { network.evaluate_neon_base(&pf, ply) }.value(),
                    expected,
                    "neon_base ply {ply}"
                );
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    assert_eq!(
                        unsafe { network.evaluate_neon_dotprod(&pf, ply) }.value(),
                        expected,
                        "neon_dotprod ply {ply}"
                    );
                }
                if std::arch::is_aarch64_feature_detected!("i8mm")
                    && std::arch::is_aarch64_feature_detected!("dotprod")
                {
                    assert_eq!(
                        unsafe { network.evaluate_neon_i8mm(&pf, ply) }.value(),
                        expected,
                        "neon_i8mm ply {ply}"
                    );
                }
            }
        }

        assert_eq!(
            Network::from_bytes(&bytes[..bytes.len() - 1])
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
        let mut extra = bytes;
        extra.push(0);
        assert_eq!(
            Network::from_bytes(&extra).err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn layer_stack_is_64_byte_aligned_and_inline() {
        assert_eq!(std::mem::align_of::<LayerStack>(), 64);
        assert!(
            std::mem::size_of::<LayerStack>()
                >= L1_PADDED_INPUT_DIMS * L1_OUTPUT_DIMS + L2_PADDED_INPUT_DIMS * L2_OUTPUT_DIMS
        );
    }
}
