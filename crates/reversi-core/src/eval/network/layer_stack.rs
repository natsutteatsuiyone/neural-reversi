#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use std::arch::aarch64::{int32x4_t, uint8x16_t};
use std::io::{self, Read};

use crate::score::Score;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use super::MOBILITY_INPUT_INDEX;
use super::activations::{screlu, screlu_store_order, sqr_clipped_and_clipped_relu_16};
use super::linear_layer::LinearLayer;
use super::output_layer::OutputLayer;
use super::{
    L1_INPUT_DIMS, L1_OUTPUT_DIMS, L1_PADDED_INPUT_DIMS, L1_PADDED_OUTPUT_DIMS, L2_INPUT_DIMS,
    L2_OUTPUT_DIMS, L2_PADDED_INPUT_DIMS, L2_PADDED_OUTPUT_DIMS, LO_PADDED_INPUT_DIMS,
    NetworkBuffers, PA_INPUT_END,
};

const OUTPUT_WEIGHT_SCALE_BITS: u32 = 6;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const HIDDEN_WEIGHT_SCALE_BITS: i32 = 6;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const NEON_SQR_SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 15;
pub(in crate::eval::network) const NUM_LAYER_STACKS: usize = 60;

type L1Layer =
    LinearLayer<L1_INPUT_DIMS, L1_OUTPUT_DIMS, L1_PADDED_INPUT_DIMS, L1_PADDED_OUTPUT_DIMS>;
type L2Layer =
    LinearLayer<L2_INPUT_DIMS, L2_OUTPUT_DIMS, L2_PADDED_INPUT_DIMS, L2_PADDED_OUTPUT_DIMS>;
type FinalOutputLayer = OutputLayer<L2_OUTPUT_DIMS, PA_INPUT_END, LO_PADDED_INPUT_DIMS>;

/// Layer stack for a specific game ply.
pub(super) struct LayerStack {
    l1: L1Layer,
    l2: L2Layer,
    lo: FinalOutputLayer,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    forward_fn: unsafe fn(&Self, &mut NetworkBuffers) -> Score,
}

impl LayerStack {
    fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let l1 = LinearLayer::load(reader)?;
        let l2 = LinearLayer::load(reader)?;
        let mut lo = OutputLayer::load(reader)?;
        // `screlu` emits the L2 activations in its own store order; the first
        // output-layer segment reads them positionally.
        lo.permute_leading_weights(
            &screlu_store_order::<L2_PADDED_OUTPUT_DIMS>()[..L2_OUTPUT_DIMS],
        );
        Ok(Self {
            l1,
            l2,
            lo,
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            forward_fn: Self::select_forward_fn(),
        })
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn select_forward_fn() -> unsafe fn(&Self, &mut NetworkBuffers) -> Score {
        use std::arch::is_aarch64_feature_detected;

        if is_aarch64_feature_detected!("i8mm") && is_aarch64_feature_detected!("dotprod") {
            Self::forward_neon_i8mm
        } else {
            Self::forward_default_wrapper
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn forward_default_wrapper(&self, buffers: &mut NetworkBuffers) -> Score {
        self.forward_default(buffers)
    }

    #[inline(always)]
    pub(super) fn forward(&self, buffers: &mut NetworkBuffers) -> Score {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe { (self.forward_fn)(self, buffers) }
        }

        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            self.forward_default(buffers)
        }
    }

    #[inline(always)]
    fn forward_default(&self, buffers: &mut NetworkBuffers) -> Score {
        self.forward_l1(buffers);
        self.forward_l2(buffers);
        self.forward_output(buffers)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    fn forward_neon_i8mm(&self, buffers: &mut NetworkBuffers) -> Score {
        const _: () = assert!(L1_INPUT_DIMS == 257);
        const _: () = assert!(L1_PADDED_INPUT_DIMS >= 272);
        const _: () = assert!(L1_OUTPUT_DIMS == 16);
        const _: () = assert!(L2_INPUT_DIMS == 32);
        const _: () = assert!(L2_OUTPUT_DIMS == 64);
        const _: () = assert!(PA_INPUT_END == 256);

        let l1 = self.l1_dot_neon_i8mm(buffers);
        let (l1_sqr, l1_relu) = Self::l1_sqr_and_relu_neon(l1);
        let l2 = self.l2_dot_neon_i8mm(l1_sqr, l1_relu);
        self.screlu_and_output_neon_i8mm(l2, buffers)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline(always)]
    fn l1_dot_neon_i8mm(&self, buffers: &NetworkBuffers) -> [int32x4_t; 4] {
        use std::arch::aarch64::*;

        const MOBILITY_CHUNK: usize = MOBILITY_INPUT_INDEX / 4;

        unsafe {
            let l1_in_ptr = buffers.l1_input.as_ptr();
            let l1_w_ptr = self.l1.weights_ptr();
            let l1_b_ptr = self.l1.biases_ptr();

            let mut even_chunks = [
                vld1q_s32(l1_b_ptr),
                vld1q_s32(l1_b_ptr.add(4)),
                vld1q_s32(l1_b_ptr.add(8)),
                vld1q_s32(l1_b_ptr.add(12)),
            ];
            let mut odd_chunks = [vdupq_n_s32(0); 4];

            let mut i = 0usize;
            while i < MOBILITY_CHUNK {
                let input16 = vld1q_u8(l1_in_ptr.add(i * 4));
                macro_rules! l1_col {
                    ($p:ident, $col_off:expr, $lane:literal) => {{
                        let col = l1_w_ptr.add((i + $col_off) * L1_OUTPUT_DIMS * 4);
                        let w01 = vld1q_s8_x2(col);
                        let w23 = vld1q_s8_x2(col.add(32));
                        $p[0] = vsudotq_laneq_s32::<$lane>($p[0], w01.0, input16);
                        $p[1] = vsudotq_laneq_s32::<$lane>($p[1], w01.1, input16);
                        $p[2] = vsudotq_laneq_s32::<$lane>($p[2], w23.0, input16);
                        $p[3] = vsudotq_laneq_s32::<$lane>($p[3], w23.1, input16);
                    }};
                }
                l1_col!(even_chunks, 0, 0);
                l1_col!(odd_chunks, 1, 1);
                l1_col!(even_chunks, 2, 2);
                l1_col!(odd_chunks, 3, 3);
                i += 4;
            }

            let mobility_in = vld1q_u8(l1_in_ptr.add(MOBILITY_CHUNK * 4));
            let mobility_col = l1_w_ptr.add(MOBILITY_CHUNK * L1_OUTPUT_DIMS * 4);
            let w01 = vld1q_s8_x2(mobility_col);
            let w23 = vld1q_s8_x2(mobility_col.add(32));
            even_chunks[0] = vsudotq_laneq_s32::<0>(even_chunks[0], w01.0, mobility_in);
            even_chunks[1] = vsudotq_laneq_s32::<0>(even_chunks[1], w01.1, mobility_in);
            even_chunks[2] = vsudotq_laneq_s32::<0>(even_chunks[2], w23.0, mobility_in);
            even_chunks[3] = vsudotq_laneq_s32::<0>(even_chunks[3], w23.1, mobility_in);

            [
                vaddq_s32(even_chunks[0], odd_chunks[0]),
                vaddq_s32(even_chunks[1], odd_chunks[1]),
                vaddq_s32(even_chunks[2], odd_chunks[2]),
                vaddq_s32(even_chunks[3], odd_chunks[3]),
            ]
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline(always)]
    fn l1_sqr_and_relu_neon(l1: [int32x4_t; 4]) -> (uint8x16_t, uint8x16_t) {
        use std::arch::aarch64::*;

        let s0 = vqmovn_high_s32(vqmovn_s32(l1[0]), l1[1]);
        let s1 = vqmovn_high_s32(vqmovn_s32(l1[2]), l1[3]);
        let l1_relu = vqshrun_high_n_s16::<HIDDEN_WEIGHT_SCALE_BITS>(
            vqshrun_n_s16::<HIDDEN_WEIGHT_SCALE_BITS>(s0),
            s1,
        );
        let sqr0 = vqdmulhq_s16(s0, s0);
        let sqr1 = vqdmulhq_s16(s1, s1);
        let l1_sqr =
            vqshrun_high_n_s16::<NEON_SQR_SHIFT>(vqshrun_n_s16::<NEON_SQR_SHIFT>(sqr0), sqr1);
        (l1_sqr, l1_relu)
    }

    #[allow(clippy::needless_range_loop)]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline(always)]
    fn l2_dot_neon_i8mm(&self, l1_sqr: uint8x16_t, l1_relu: uint8x16_t) -> [int32x4_t; 16] {
        use std::arch::aarch64::*;

        unsafe {
            let l2_b_ptr = self.l2.biases_ptr();
            let l2_w_ptr = self.l2.weights_ptr();
            let mut acc = [vdupq_n_s32(0); 16];
            for j in 0..16 {
                acc[j] = vld1q_s32(l2_b_ptr.add(j * 4));
            }

            macro_rules! l2_col {
                ($col_idx:expr, $input_reg:ident, $lane:literal) => {{
                    let col = l2_w_ptr.add($col_idx * L2_OUTPUT_DIMS * 4);
                    let mut j = 0usize;
                    while j < 16 {
                        let w = vld1q_s8_x2(col.add(j * 16));
                        acc[j] = vsudotq_laneq_s32::<$lane>(acc[j], w.0, $input_reg);
                        acc[j + 1] = vsudotq_laneq_s32::<$lane>(acc[j + 1], w.1, $input_reg);
                        j += 2;
                    }
                }};
            }

            l2_col!(0, l1_sqr, 0);
            l2_col!(1, l1_sqr, 1);
            l2_col!(2, l1_sqr, 2);
            l2_col!(3, l1_sqr, 3);
            l2_col!(4, l1_relu, 0);
            l2_col!(5, l1_relu, 1);
            l2_col!(6, l1_relu, 2);
            l2_col!(7, l1_relu, 3);
            acc
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline(always)]
    fn screlu_and_output_neon_i8mm(&self, l2: [int32x4_t; 16], buffers: &NetworkBuffers) -> Score {
        use std::arch::aarch64::*;

        unsafe {
            let max_val = vdupq_n_u16((255 << HIDDEN_WEIGHT_SCALE_BITS) as u16);
            let lo_w_ptr = self.lo.i8mm_weights_ptr();

            macro_rules! screlu_dot_group {
                ($base:expr, $w_byte_off:expr) => {{
                    let a0 = vreinterpretq_s16_u16(vminq_u16(
                        vqmovun_high_s32(vqmovun_s32(l2[$base]), l2[$base + 1]),
                        max_val,
                    ));
                    let a1 = vreinterpretq_s16_u16(vminq_u16(
                        vqmovun_high_s32(vqmovun_s32(l2[$base + 2]), l2[$base + 3]),
                        max_val,
                    ));
                    let q0 = vqdmulhq_s16(a0, a0);
                    let q1 = vqdmulhq_s16(a1, a1);
                    let l2_u8 = vqshrun_high_n_s16::<NEON_SQR_SHIFT>(
                        vqshrun_n_s16::<NEON_SQR_SHIFT>(q0),
                        q1,
                    );
                    let w = vld1q_u8_x2(lo_w_ptr.add($w_byte_off));
                    (
                        vdotq_u32(vdupq_n_u32(0), l2_u8, w.0),
                        vusdotq_s32(vdupq_n_s32(0), l2_u8, vreinterpretq_s8_u8(w.1)),
                    )
                }};
            }

            let (mut acc_lo0, mut acc_hi0) = screlu_dot_group!(0, 0);
            let (mut acc_lo1, mut acc_hi1) = screlu_dot_group!(4, 32);
            let (mut acc_lo2, mut acc_hi2) = screlu_dot_group!(8, 64);
            let (mut acc_lo3, mut acc_hi3) = screlu_dot_group!(12, 96);

            let bypass_in_ptr = buffers.l1_input.as_ptr();
            let bypass_w_ptr = lo_w_ptr.add(L2_OUTPUT_DIMS * 2);
            let mut chunk = 0usize;
            while chunk < 16 {
                let off = chunk * 16;
                let in01 = vld1q_u8_x2(bypass_in_ptr.add(off));
                let pw01 = vld1q_u8_x4(bypass_w_ptr.add(off * 2));
                acc_lo0 = vdotq_u32(acc_lo0, in01.0, pw01.0);
                acc_hi0 = vusdotq_s32(acc_hi0, in01.0, vreinterpretq_s8_u8(pw01.1));
                acc_lo1 = vdotq_u32(acc_lo1, in01.1, pw01.2);
                acc_hi1 = vusdotq_s32(acc_hi1, in01.1, vreinterpretq_s8_u8(pw01.3));

                let in23 = vld1q_u8_x2(bypass_in_ptr.add(off + 32));
                let pw23 = vld1q_u8_x4(bypass_w_ptr.add((off + 32) * 2));
                acc_lo2 = vdotq_u32(acc_lo2, in23.0, pw23.0);
                acc_hi2 = vusdotq_s32(acc_hi2, in23.0, vreinterpretq_s8_u8(pw23.1));
                acc_lo3 = vdotq_u32(acc_lo3, in23.1, pw23.2);
                acc_hi3 = vusdotq_s32(acc_hi3, in23.1, vreinterpretq_s8_u8(pw23.3));

                chunk += 4;
            }

            let lo = vaddq_u32(vaddq_u32(acc_lo0, acc_lo1), vaddq_u32(acc_lo2, acc_lo3));
            let hi = vaddq_s32(vaddq_s32(acc_hi0, acc_hi1), vaddq_s32(acc_hi2, acc_hi3));
            let dot = vaddvq_s32(vaddq_s32(vreinterpretq_s32_u32(lo), vshlq_n_s32::<8>(hi)))
                .wrapping_add(self.lo.bias());
            let score =
                (dot >> OUTPUT_WEIGHT_SCALE_BITS).clamp(-Score::INF.value(), Score::INF.value());
            Score::from_raw(score)
        }
    }

    #[inline(always)]
    fn forward_l1(&self, buffers: &mut NetworkBuffers) {
        self.l1.forward(&buffers.l1_input, &mut buffers.l1_li_out);
        sqr_clipped_and_clipped_relu_16(&buffers.l1_li_out, &mut buffers.l1_out);
    }

    #[inline(always)]
    fn forward_l2(&self, buffers: &mut NetworkBuffers) {
        self.l2.forward(&buffers.l1_out, &mut buffers.l2_li_out);
        screlu(&buffers.l2_li_out, &mut buffers.l2_out);
    }

    #[inline(always)]
    fn forward_output(&self, buffers: &NetworkBuffers) -> Score {
        let (l2_out, bypass) = buffers.output_segments();
        let score = (self.lo.forward(l2_out, bypass) >> OUTPUT_WEIGHT_SCALE_BITS)
            .clamp(-Score::INF.value(), Score::INF.value());
        Score::from_raw(score)
    }
}

pub(super) fn load_layer_stacks<R: Read>(
    reader: &mut R,
) -> io::Result<Box<[LayerStack; NUM_LAYER_STACKS]>> {
    let mut layer_stacks = Vec::with_capacity(NUM_LAYER_STACKS);
    for _ in 0..NUM_LAYER_STACKS {
        layer_stacks.push(LayerStack::load(reader)?);
    }
    let Ok(layer_stacks) = Box::try_from(layer_stacks) else {
        unreachable!()
    };
    Ok(layer_stacks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::network::{LO_INPUT_DIMS, with_network_buffers};
    use std::io::Cursor;

    #[test]
    fn loaded_stack_preserves_output_order_and_signed_scaling() {
        let hidden: [i32; L2_OUTPUT_DIMS] = std::array::from_fn(|i| i as i32 * 283 - 401);
        let bypass: [u8; LO_INPUT_DIMS - L2_OUTPUT_DIMS] =
            std::array::from_fn(|i| (i * 29 + 71) as u8);
        let weights: [i16; LO_PADDED_INPUT_DIMS] =
            std::array::from_fn(|i| (i * 3299 + 12_307) as i16);
        let activations = hidden.map(|value| {
            let clipped = i64::from(value.clamp(0, 255 * 64));
            (clipped * clipped / (1 << 20)) as u8
        });
        let dot: i64 = activations
            .into_iter()
            .chain(bypass)
            .zip(weights)
            .map(|(a, w)| i64::from(a) * i64::from(w))
            .sum();

        let mut hidden_layers = vec![0; L1_OUTPUT_DIMS * (4 + L1_PADDED_INPUT_DIMS)];
        for value in hidden {
            hidden_layers.extend(value.to_le_bytes());
        }
        hidden_layers.resize(
            hidden_layers.len() + L2_OUTPUT_DIMS * L2_PADDED_INPUT_DIMS,
            0,
        );

        for raw in [
            i32::MIN,
            -2_097_089,
            -65,
            -1,
            0,
            63,
            64,
            2_097_152,
            i32::MAX,
        ] {
            let mut bytes = hidden_layers.clone();
            bytes.extend(raw.wrapping_sub(dot as i32).to_le_bytes());
            for weight in weights {
                bytes.extend(weight.to_le_bytes());
            }
            let len = bytes.len();
            let mut reader = Cursor::new(bytes);
            let stack = LayerStack::load(&mut reader).unwrap();
            assert_eq!(reader.position(), len as u64);

            let actual = with_network_buffers(|buffers| {
                buffers.l1_input[..bypass.len()].copy_from_slice(&bypass);
                stack.forward(buffers)
            });
            assert_eq!(actual.value(), raw.div_euclid(64).clamp(-32767, 32767));
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn fused_neon_i8mm_matches_default_across_random_stacks() {
        if !(std::arch::is_aarch64_feature_detected!("i8mm")
            && std::arch::is_aarch64_feature_detected!("dotprod"))
        {
            return;
        }

        let mut state = 0x51a7_c0de_f00d_cafeu64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        fn push_linear_layer(
            bytes: &mut Vec<u8>,
            next_u64: &mut impl FnMut() -> u64,
            output_dims: usize,
            padded_input_dims: usize,
        ) {
            for _ in 0..output_dims {
                let bias = ((next_u64() % 40_001) as i32) - 20_000;
                bytes.extend(bias.to_le_bytes());
            }
            for _ in 0..(output_dims * padded_input_dims) {
                bytes.push(next_u64() as u8);
            }
        }

        fn push_output_layer(bytes: &mut Vec<u8>, next_u64: &mut impl FnMut() -> u64) {
            let bias = ((next_u64() % 100_001) as i32) - 50_000;
            bytes.extend(bias.to_le_bytes());
            for _ in 0..LO_PADDED_INPUT_DIMS {
                let weight = ((next_u64() % 2001) as i16) - 1000;
                bytes.extend(weight.to_le_bytes());
            }
        }

        for case in 0..8 {
            let mut bytes = Vec::new();
            push_linear_layer(
                &mut bytes,
                &mut next_u64,
                L1_OUTPUT_DIMS,
                L1_PADDED_INPUT_DIMS,
            );
            push_linear_layer(
                &mut bytes,
                &mut next_u64,
                L2_OUTPUT_DIMS,
                L2_PADDED_INPUT_DIMS,
            );
            push_output_layer(&mut bytes, &mut next_u64);

            let mut reader = Cursor::new(bytes);
            let stack = LayerStack::load(&mut reader).unwrap();

            let mut l1_in = [0u8; L1_PADDED_INPUT_DIMS];
            for value in l1_in.iter_mut().take(L1_INPUT_DIMS) {
                *value = match case {
                    0 => 0,
                    1 => u8::MAX,
                    _ => next_u64() as u8,
                };
            }

            let expected = with_network_buffers(|buffers| {
                buffers.l1_input.0 = l1_in;
                stack.forward_default(buffers)
            });
            let actual = with_network_buffers(|buffers| {
                buffers.l1_input.0 = l1_in;
                unsafe { stack.forward_neon_i8mm(buffers) }
            });
            assert_eq!(actual, expected, "case {case}");
        }
    }
}
