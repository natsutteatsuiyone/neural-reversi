//! Main neural network for position evaluation.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::mem::MaybeUninit;
use std::path::Path;

use crate::board::Board;
use crate::eval::network::input_layer::{
    BASE_OUTPUT_DIMS, BaseInput, PA_OUTPUT_DIMS, PhaseAdaptiveInput,
};
use crate::eval::network::layer_stack::{
    LayerStack, NUM_LAYER_STACKS, OUTPUT_WEIGHT_SCALE_BITS, load_layer_stacks,
};
use crate::eval::pattern_feature::PatternFeature;
use crate::eval::util::{ceil_to_multiple, expect_end_of_weights};
use crate::score::Score;
use crate::util::align::Align64;

mod activations;
mod input_layer;
mod layer_stack;
mod linear_layer;
mod output_layer;

const L1_FEATURE_DIMS: usize = BASE_OUTPUT_DIMS + PA_OUTPUT_DIMS;
const L1_INPUT_DIMS: usize = L1_FEATURE_DIMS + 1;
const L1_PADDED_INPUT_DIMS: usize = ceil_to_multiple(L1_INPUT_DIMS, 32);
const L1_OUTPUT_DIMS: usize = 16;

const L2_INPUT_DIMS: usize = L1_OUTPUT_DIMS * 2;
const L2_PADDED_INPUT_DIMS: usize = ceil_to_multiple(L2_INPUT_DIMS, 32);
const L2_OUTPUT_DIMS: usize = 64;
const L2_PADDED_OUTPUT_DIMS: usize = ceil_to_multiple(L2_OUTPUT_DIMS, 32);

const LO_INPUT_DIMS: usize = L2_OUTPUT_DIMS + L1_FEATURE_DIMS;
const LO_PADDED_INPUT_DIMS: usize = ceil_to_multiple(LO_INPUT_DIMS, 32);

const PA_INPUT_START: usize = BASE_OUTPUT_DIMS;
const MOBILITY_SCALE: u8 = 7;

/// Main neural network structure for position evaluation.
pub struct Network {
    base_input: BaseInput,
    pa_input: PhaseAdaptiveInput,
    layer_stacks: Box<[LayerStack; NUM_LAYER_STACKS]>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        not(target_feature = "avx512vnni")
    ))]
    use_avx512_vnni: bool,
}

impl Network {
    /// Creates a new network by loading weights from a compressed file.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the file cannot be opened or the weights are malformed.
    pub fn new(file_path: &Path) -> io::Result<Self> {
        let file = File::open(file_path)?;
        let reader = BufReader::new(file);
        Self::from_reader(reader)
    }

    /// Creates a new network by loading weights from an in-memory blob.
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
        let base_input = BaseInput::load(&mut decoder)?;
        let pa_input = PhaseAdaptiveInput::load(&mut decoder)?;
        let layer_stacks = load_layer_stacks(&mut decoder)?;
        expect_end_of_weights(&mut decoder)?;
        Ok(Network {
            base_input,
            pa_input,
            layer_stacks,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                not(target_feature = "avx512vnni")
            ))]
            use_avx512_vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
        })
    }

    /// Evaluates a board position using the neural network.
    #[inline(always)]
    pub fn evaluate(&self, board: &Board, pattern_feature: &PatternFeature, ply: usize) -> Score {
        cfg_select! {
            all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vnni"
            ) => {
                // SAFETY: `avx512bw`, `avx512vl`, and `avx512vnni` are statically enabled.
                unsafe { self.evaluate_avx512_vnni(board, pattern_feature, ply) }
            }
            all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl"
            ) => {
                if self.use_avx512_vnni {
                    // SAFETY: `use_avx512_vnni` is set only when `avx512vnni` is detected.
                    unsafe { self.evaluate_avx512_vnni(board, pattern_feature, ply) }
                } else {
                    self.evaluate_default(board, pattern_feature, ply)
                }
            }
            _ => self.evaluate_default(board, pattern_feature, ply),
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    #[target_feature(enable = "avx512bw,avx512vl,avx512vnni")]
    #[inline(never)]
    fn evaluate_avx512_vnni(
        &self,
        board: &Board,
        pattern_feature: &PatternFeature,
        ply: usize,
    ) -> Score {
        let stack = &self.layer_stacks[ply];
        let mobility = board.legal_moves().count() as u8;
        let mut l1_input = Align64::<[MaybeUninit<u8>; L1_FEATURE_DIMS]>::uninit();
        // SAFETY: `avx512bw` is enabled by this function's `target_feature` attribute.
        unsafe {
            self.base_input.forward_avx512_inline(
                pattern_feature,
                l1_input.sub_array_mut::<0, BASE_OUTPUT_DIMS>(),
            );
            // Prevent LLVM from CSE-ing all 32 `u16` feature loads across `BaseInput`
            // and `PA`, which otherwise spills ~26 live indices onto the stack instead
            // of re-reading the single L1-hot `PatternFeature` cache line.
            let pa_feature = std::hint::black_box(pattern_feature);
            self.pa_input.forward_avx512_inline(
                pa_feature,
                ply,
                l1_input.sub_array_mut::<PA_INPUT_START, PA_OUTPUT_DIMS>(),
            );
        }
        // SAFETY: `base_input` initialized `[0..128]` and `pa_input` initialized `[128..256]`.
        let l1_input = unsafe { l1_input.assume_init_ref() };
        let raw = stack.forward_avx512::<true, false, false>(l1_input, mobility);
        Score::from_raw(
            (raw >> OUTPUT_WEIGHT_SCALE_BITS).clamp(Score::MIN.value() + 1, Score::MAX.value() - 1),
        )
    }

    #[cfg(any(
        test,
        not(all(
            target_arch = "x86_64",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vnni"
        ))
    ))]
    #[inline(always)]
    fn evaluate_default(
        &self,
        board: &Board,
        pattern_feature: &PatternFeature,
        ply: usize,
    ) -> Score {
        let mobility = board.legal_moves().count() as u8;
        let mut l1_input = Align64::<[MaybeUninit<u8>; L1_FEATURE_DIMS]>::uninit();
        self.base_input.forward(
            pattern_feature,
            l1_input.sub_array_mut::<0, BASE_OUTPUT_DIMS>(),
        );
        self.pa_input.forward(
            pattern_feature,
            ply,
            l1_input.sub_array_mut::<PA_INPUT_START, PA_OUTPUT_DIMS>(),
        );
        // SAFETY: `base_input` initialized `[0..128]` and `pa_input` initialized `[128..256]`.
        let l1_input = unsafe { l1_input.assume_init_ref() };
        let raw = self.layer_stacks[ply].forward_raw(l1_input, mobility);
        Score::from_raw(
            (raw >> OUTPUT_WEIGHT_SCALE_BITS).clamp(Score::MIN.value() + 1, Score::MAX.value() - 1),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn compressed_main_weights_produce_the_expected_score_for_every_ply() {
        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 1).unwrap();
        encoder.include_checksum(true).unwrap();
        let mut position = 0;
        let mut write_at = |offset, bytes: &[u8]| {
            static ZEROS: [u8; 64 * 1024] = [0; 64 * 1024];
            let mut remaining = usize::try_from(offset - position).unwrap();
            while remaining > 0 {
                let chunk = remaining.min(ZEROS.len());
                encoder.write_all(&ZEROS[..chunk]).unwrap();
                remaining -= chunk;
            }
            encoder.write_all(bytes).unwrap();
            position = offset + bytes.len() as u64;
        };

        let rows = 297_432;
        let base_size = 512 * (rows + 1);
        let phase_size = 256 * (rows + 1);
        write_at(0, &256i16.to_le_bytes());
        write_at(2 * 128, &256i16.to_le_bytes());
        write_at(512 + 512, &256i16.to_le_bytes());
        for phase in 0..6 {
            let bias = 256 + 32 * phase as i16;
            write_at(base_size + phase * phase_size, &bias.to_le_bytes());
        }

        let stacks_start = base_size + 6 * phase_size;
        for ply in 0..60 {
            let l1 = stacks_start + 7_620 * ply;
            let l2 = l1 + 16 * (4 + 288);
            let output = l2 + 64 * (4 + 32);
            let l1_bias = -256 + 24 * ply as i32;
            let l2_bias = 3_456 + 113 * ply as i32;
            let output_bias = 64 * ply as i32 - 513;
            write_at(l1, &l1_bias.to_le_bytes());
            write_at(l1 + 16 * 4, &[3]);
            write_at(l1 + 16 * 4 + 128, &[(-2i8) as u8]);
            write_at(l1 + 16 * 4 + 256, &[36, 127]);
            write_at(l2 + 37 * 4, &l2_bias.to_le_bytes());
            write_at(l2 + 64 * 4 + 37 * 32, &[7]);
            write_at(l2 + 64 * 4 + 37 * 32 + 16, &[23]);
            write_at(output, &output_bias.to_le_bytes());
            write_at(output + 4 + 2 * 37, &(-61i16).to_le_bytes());
            write_at(output + 4 + 2 * 64, &32i16.to_le_bytes());
            write_at(output + 4 + 2 * 192, &(-16i16).to_le_bytes());
        }
        write_at(609_599_984, &[]);

        let bytes = encoder.finish().unwrap();
        let network = Network::from_bytes(&bytes).unwrap();
        let feature = PatternFeature::new();
        let mut different_feature = feature;
        different_feature.set(0, 1);
        let initial = Board::new();
        let single_move = Board::from_bitboards(1u64, 2u64);
        for ply in 0..60 {
            let phase_bias = 256 + 32 * i32::try_from(ply / 10).unwrap();
            let phase = phase_bias.pow(2) / 1_024;
            for (board, feature, mobility, base) in [
                (&initial, &feature, 4, 64),
                (&single_move, &different_feature, 1, 127),
            ] {
                let ply_i32 = i32::try_from(ply).unwrap();
                let l1 = -256 + 24 * ply_i32 + 3 * base - 2 * phase + 36 * 7 * mobility;
                let square = (l1.pow(2) / 1_048_576).min(255);
                let relu = (l1 / 64).clamp(0, 255);
                let l2 = 3_456 + 113 * ply_i32 + 7 * square + 23 * relu;
                let activation = l2.clamp(0, 255 * 64).pow(2) / 1_048_576;
                let raw = 64 * ply_i32 - 513 - 61 * activation + 32 * base - 16 * phase;
                let expected = raw.div_euclid(64);
                assert_eq!(
                    network.evaluate(board, feature, ply).value(),
                    expected,
                    "ply {ply}, mobility {mobility}"
                );
                assert_eq!(
                    network.evaluate_default(board, feature, ply).value(),
                    expected,
                    "default ply {ply}, mobility {mobility}"
                );
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512bw",
                    target_feature = "avx512vl"
                ))]
                if std::arch::is_x86_feature_detected!("avx512vnni") {
                    assert_eq!(
                        unsafe { network.evaluate_avx512_vnni(board, feature, ply) }.value(),
                        expected,
                        "avx512_vnni ply {ply}, mobility {mobility}"
                    );
                }
            }
        }
        drop(network);
        assert_eq!(
            Network::from_bytes(&bytes[..bytes.len() - 1])
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn layer_stack_is_64_byte_aligned_and_inline() {
        assert_eq!(std::mem::align_of::<LayerStack>(), 64);
    }
}
