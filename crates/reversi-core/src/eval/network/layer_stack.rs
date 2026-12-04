#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use std::arch::aarch64::{int32x4_t, uint8x16_t};
use std::io::{self, Read};

use crate::util::align::Align64;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use super::activations::screlu_u16_store_order;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
use super::activations::{screlu, screlu_store_order, sqr_clipped_and_clipped_relu_16};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(target_feature = "avx512bw")
))]
use super::activations::{screlu_u16_avx2_regs, sqr_clipped_and_clipped_relu_16_avx2_regs};
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
use super::activations::{screlu_u16_avx512_regs, sqr_clipped_and_clipped_relu_16_avx512_regs};
use super::linear_layer::LinearLayer;
use super::output_layer::OutputLayer;
use super::{
    L1_FEATURE_DIMS, L1_OUTPUT_DIMS, L1_PADDED_INPUT_DIMS, L2_INPUT_DIMS, L2_OUTPUT_DIMS,
    L2_PADDED_INPUT_DIMS, L2_PADDED_OUTPUT_DIMS, LO_PADDED_INPUT_DIMS, MOBILITY_SCALE,
};

pub(in crate::eval::network) const OUTPUT_WEIGHT_SCALE_BITS: u32 = 6;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const HIDDEN_WEIGHT_SCALE_BITS: i32 = 6;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const NEON_SQR_SHIFT: i32 = HIDDEN_WEIGHT_SCALE_BITS * 2 + 8 - 15;
pub(in crate::eval::network) const NUM_LAYER_STACKS: usize = 60;

type L1Layer = LinearLayer<L1_FEATURE_DIMS, L1_OUTPUT_DIMS, L1_FEATURE_DIMS, L1_OUTPUT_DIMS>;
type L2Layer =
    LinearLayer<L2_INPUT_DIMS, L2_OUTPUT_DIMS, L2_PADDED_INPUT_DIMS, L2_PADDED_OUTPUT_DIMS>;
type FinalOutputLayer = OutputLayer<L2_OUTPUT_DIMS, L1_FEATURE_DIMS, LO_PADDED_INPUT_DIMS>;

/// Layer stack for a specific game ply.
pub(super) struct LayerStack {
    l1: L1Layer,
    /// Pre-scaled (`7 * w`) mobility column split out of L1's serialized weights.
    l1_mobility_weights: Align64<[i32; L1_OUTPUT_DIMS]>,
    l2: L2Layer,
    lo: FinalOutputLayer,
    #[cfg(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512bw",
            not(target_feature = "avx512vnni")
        ),
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "avx512bw"),
            not(target_feature = "avxvnni")
        ),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    forward_fn: unsafe fn(&Self, &Align64<[u8; L1_FEATURE_DIMS]>, u8) -> i32,
}

impl LayerStack {
    fn load<R: Read>(reader: &mut R) -> io::Result<Self> {
        let (l1, mob_raw) = L1Layer::load_with_trailing::<L1_PADDED_INPUT_DIMS, _>(reader)?;
        let l1_mobility_weights =
            Align64(mob_raw.map(|w| i32::from(w) * i32::from(MOBILITY_SCALE)));
        let l2 = LinearLayer::load(reader)?;
        let mut lo = OutputLayer::load(reader)?;
        // Fused x86-64 skips `VPACKUSWB` and feeds `u16` SCReLU registers directly
        // into `OutputLayer`; other backends use `screlu`'s `u8` store order.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let order = screlu_u16_store_order::<L2_PADDED_OUTPUT_DIMS>();
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        let order = screlu_store_order::<L2_PADDED_OUTPUT_DIMS>();
        lo.permute_leading_weights(&order[..L2_OUTPUT_DIMS]);

        #[cfg(any(
            all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                not(target_feature = "avx512vnni")
            ),
            all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "avx512bw"),
                not(target_feature = "avxvnni")
            ),
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        let forward_fn = Self::select_forward_fn(&l1, &l2);

        Ok(Self {
            l1,
            l1_mobility_weights,
            l2,
            lo,
            #[cfg(any(
                all(
                    target_arch = "x86_64",
                    target_feature = "avx512bw",
                    not(target_feature = "avx512vnni")
                ),
                all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    not(target_feature = "avx512bw"),
                    not(target_feature = "avxvnni")
                ),
                all(target_arch = "aarch64", target_feature = "neon")
            ))]
            forward_fn,
        })
    }

    #[cfg(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512bw",
            not(target_feature = "avx512vnni")
        ),
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "avx512bw"),
            not(target_feature = "avxvnni")
        )
    ))]
    fn select_forward_fn(
        l1: &L1Layer,
        l2: &L2Layer,
    ) -> unsafe fn(&Self, &Align64<[u8; L1_FEATURE_DIMS]>, u8) -> i32 {
        cfg_select! {
            target_feature = "avx512bw" => {
                if std::arch::is_x86_feature_detected!("avx512vnni") {
                    Self::forward_avx512_vnni
                } else {
                    match (l1.is_unsaturated(), l2.is_unsaturated()) {
                        (true, true) => Self::forward_avx512_no_vnni::<true, true>,
                        (true, false) => Self::forward_avx512_no_vnni::<true, false>,
                        (false, true) => Self::forward_avx512_no_vnni::<false, true>,
                        (false, false) => Self::forward_avx512_no_vnni::<false, false>,
                    }
                }
            }
            _ => {
                if std::arch::is_x86_feature_detected!("avxvnni") {
                    Self::forward_avx2_vnni
                } else {
                    match (l1.is_unsaturated(), l2.is_unsaturated()) {
                        (true, true) => Self::forward_avx2_no_vnni::<true, true>,
                        (true, false) => Self::forward_avx2_no_vnni::<true, false>,
                        (false, true) => Self::forward_avx2_no_vnni::<false, true>,
                        (false, false) => Self::forward_avx2_no_vnni::<false, false>,
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn select_forward_fn(
        _l1: &L1Layer,
        _l2: &L2Layer,
    ) -> unsafe fn(&Self, &Align64<[u8; L1_FEATURE_DIMS]>, u8) -> i32 {
        use std::arch::is_aarch64_feature_detected;

        if is_aarch64_feature_detected!("i8mm") && is_aarch64_feature_detected!("dotprod") {
            Self::forward_neon_i8mm
        } else {
            Self::forward_default_wrapper
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn forward_default_wrapper(
        &self,
        l1_input: &Align64<[u8; L1_FEATURE_DIMS]>,
        mobility: u8,
    ) -> i32 {
        self.forward_default(l1_input, mobility)
    }

    /// Computes the raw unshifted output dot product (including output bias).
    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn forward_raw(
        &self,
        l1_input: &Align64<[u8; L1_FEATURE_DIMS]>,
        mobility: u8,
    ) -> i32 {
        cfg_select! {
            all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ) => {
                // SAFETY: `avx512bw` and `avx512vnni` are statically enabled.
                unsafe { self.forward_avx512_vnni(l1_input, mobility) }
            }
            all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "avxvnni",
                not(target_feature = "avx512bw")
            ) => {
                // SAFETY: `avx2` and `avxvnni` are statically enabled.
                unsafe { self.forward_avx2_vnni(l1_input, mobility) }
            }
            any(
                all(target_arch = "x86_64", target_feature = "avx2"),
                all(target_arch = "aarch64", target_feature = "neon")
            ) => {
                // SAFETY: `select_forward_fn` picks a kernel whose target features
                // and weight-saturation invariants hold for this CPU and layer stack.
                unsafe { (self.forward_fn)(self, l1_input, mobility) }
            }
            _ => self.forward_default(l1_input, mobility),
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw,avx512vnni")]
    #[allow(dead_code)]
    fn forward_avx512_vnni(&self, l1_input: &Align64<[u8; L1_FEATURE_DIMS]>, mobility: u8) -> i32 {
        self.forward_avx512::<true, false, false>(l1_input, mobility)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        any(test, not(target_feature = "avx512vnni"))
    ))]
    #[target_feature(enable = "avx512bw")]
    fn forward_avx512_no_vnni<const L1_UNSAT: bool, const L2_UNSAT: bool>(
        &self,
        l1_input: &Align64<[u8; L1_FEATURE_DIMS]>,
        mobility: u8,
    ) -> i32 {
        self.forward_avx512::<false, L1_UNSAT, L2_UNSAT>(l1_input, mobility)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(super) fn forward_avx512<
        const USE_VNNI: bool,
        const L1_UNSAT: bool,
        const L2_UNSAT: bool,
    >(
        &self,
        l1_input: &Align64<[u8; L1_FEATURE_DIMS]>,
        mobility: u8,
    ) -> i32 {
        let l1 = self.l1.forward_avx512_16_regs::<USE_VNNI, L1_UNSAT>(
            l1_input,
            mobility,
            &self.l1_mobility_weights,
        );
        let l1_act = sqr_clipped_and_clipped_relu_16_avx512_regs(l1);
        let l2 = self
            .l2
            .forward_avx512_32x64_regs::<USE_VNNI, L2_UNSAT>(l1_act);
        let l2_act = screlu_u16_avx512_regs(l2);
        self.lo
            .forward_avx512_with_u16_regs::<USE_VNNI>(l2_act, l1_input)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[target_feature(enable = "avx2,avxvnni")]
    fn forward_avx2_vnni(&self, l1_input: &Align64<[u8; L1_FEATURE_DIMS]>, mobility: u8) -> i32 {
        self.forward_avx2::<true, false, false>(l1_input, mobility)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw"),
        any(test, not(target_feature = "avxvnni"))
    ))]
    #[target_feature(enable = "avx2")]
    fn forward_avx2_no_vnni<const L1_UNSAT: bool, const L2_UNSAT: bool>(
        &self,
        l1_input: &Align64<[u8; L1_FEATURE_DIMS]>,
        mobility: u8,
    ) -> i32 {
        self.forward_avx2::<false, L1_UNSAT, L2_UNSAT>(l1_input, mobility)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[inline(always)]
    fn forward_avx2<const USE_VNNI: bool, const L1_UNSAT: bool, const L2_UNSAT: bool>(
        &self,
        l1_input: &Align64<[u8; L1_FEATURE_DIMS]>,
        mobility: u8,
    ) -> i32 {
        let l1 = self.l1.forward_avx2_16_regs::<USE_VNNI, L1_UNSAT>(
            l1_input,
            mobility,
            &self.l1_mobility_weights,
        );
        let l1_act = sqr_clipped_and_clipped_relu_16_avx2_regs(l1);
        let l2 = self
            .l2
            .forward_avx2_32x64_regs::<USE_VNNI, L2_UNSAT>(l1_act);
        let l2_act = screlu_u16_avx2_regs(l2);
        self.lo
            .forward_avx2_with_u16_regs::<USE_VNNI>(l2_act, l1_input)
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    #[inline(always)]
    fn forward_default(&self, l1_input: &Align64<[u8; L1_FEATURE_DIMS]>, mobility: u8) -> i32 {
        let mut l1_li_out = Align64([0i32; L1_OUTPUT_DIMS]);
        self.l1.forward(l1_input, &mut l1_li_out);
        let mob = i32::from(mobility);
        for (out, &w) in l1_li_out.iter_mut().zip(self.l1_mobility_weights.iter()) {
            *out = out.wrapping_add(mob * w);
        }
        let mut l1_out = Align64([0u8; L2_PADDED_INPUT_DIMS]);
        sqr_clipped_and_clipped_relu_16(&l1_li_out, &mut l1_out);

        let mut l2_li_out = Align64([0i32; L2_PADDED_OUTPUT_DIMS]);
        self.l2.forward(&l1_out, &mut l2_li_out);
        let mut l2_out = Align64([0u8; L2_PADDED_OUTPUT_DIMS]);
        screlu(&l2_li_out, &mut l2_out);

        self.lo.forward(&l2_out, l1_input)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    fn forward_neon_i8mm(&self, l1_input: &Align64<[u8; L1_FEATURE_DIMS]>, mobility: u8) -> i32 {
        const _: () = assert!(L1_FEATURE_DIMS == 256);
        const _: () = assert!(L1_OUTPUT_DIMS == 16);
        const _: () = assert!(L2_INPUT_DIMS == 32);
        const _: () = assert!(L2_OUTPUT_DIMS == 64);

        let l1 = self.l1_dot_neon_i8mm(l1_input, mobility);
        let (l1_sqr, l1_relu) = Self::l1_sqr_and_relu_neon(l1);
        let l2 = self.l2_dot_neon_i8mm(l1_sqr, l1_relu);
        self.screlu_and_output_neon_i8mm(l2, l1_input)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline(always)]
    fn l1_dot_neon_i8mm(
        &self,
        l1_input: &Align64<[u8; L1_FEATURE_DIMS]>,
        mobility: u8,
    ) -> [int32x4_t; 4] {
        use std::arch::aarch64::*;

        const NUM_CHUNKS: usize = L1_FEATURE_DIMS / 4;

        unsafe {
            let l1_in_ptr = l1_input.as_ptr();
            let l1_w_ptr = self.l1.weights_ptr();
            let l1_b_ptr = self.l1.biases_ptr();
            let mob_w_ptr = self.l1_mobility_weights.as_ptr();
            let mob = i32::from(mobility);

            let mut even_chunks = [
                vld1q_s32(l1_b_ptr),
                vld1q_s32(l1_b_ptr.add(4)),
                vld1q_s32(l1_b_ptr.add(8)),
                vld1q_s32(l1_b_ptr.add(12)),
            ];
            let mut odd_chunks = [
                vmulq_n_s32(vld1q_s32(mob_w_ptr), mob),
                vmulq_n_s32(vld1q_s32(mob_w_ptr.add(4)), mob),
                vmulq_n_s32(vld1q_s32(mob_w_ptr.add(8)), mob),
                vmulq_n_s32(vld1q_s32(mob_w_ptr.add(12)), mob),
            ];

            let mut i = 0usize;
            while i < NUM_CHUNKS {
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
    fn screlu_and_output_neon_i8mm(
        &self,
        l2: [int32x4_t; 16],
        l1_input: &Align64<[u8; L1_FEATURE_DIMS]>,
    ) -> i32 {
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

            let bypass_in_ptr = l1_input.as_ptr();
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
            vaddvq_s32(vaddq_s32(vreinterpretq_s32_u32(lo), vshlq_n_s32::<8>(hi)))
                .wrapping_add(self.lo.bias())
        }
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
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    use crate::eval::network::L1_INPUT_DIMS;
    use crate::eval::network::LO_INPUT_DIMS;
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

        let l1_in = Align64(bypass);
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

            let actual = stack.forward_raw(&l1_in, 0);
            assert_eq!(actual, raw);
            assert_eq!(actual >> OUTPUT_WEIGHT_SCALE_BITS, raw.div_euclid(64));
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn fused_x86_variants_match_scalar_reference_for_saturated_and_unsaturated_stacks() {
        fn next_u64(state: &mut u64) -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        }

        fn gen_linear_layer(
            state: &mut u64,
            output_dims: usize,
            input_dims: usize,
            padded_input_dims: usize,
            unsaturated: bool,
        ) -> (Vec<i32>, Vec<i8>) {
            let biases: Vec<i32> = (0..output_dims)
                .map(|_| ((next_u64(state) % 40_001) as i32) - 20_000)
                .collect();
            let mut weights = vec![0i8; output_dims * padded_input_dims];
            for row in 0..output_dims {
                for col in 0..input_dims {
                    weights[row * padded_input_dims + col] = if unsaturated {
                        // Magnitude <= 64 keeps every adjacent pair sum within [-128, 128].
                        ((next_u64(state) % 129) as i32 - 64) as i8
                    } else {
                        next_u64(state) as i8
                    };
                }
            }
            (biases, weights)
        }

        fn reference_stack_forward(
            (l1_b, l1_w): (&[i32], &[i8]),
            (l2_b, l2_w): (&[i32], &[i8]),
            (lo_b, lo_w): (i32, &[i16]),
            l1_in: &[u8; L1_FEATURE_DIMS],
            mobility: u8,
        ) -> i32 {
            let mut l1_act = [0u8; L2_INPUT_DIMS];
            for o in 0..L1_OUTPUT_DIMS {
                let mut acc = l1_b[o];
                for (i, &v) in l1_in.iter().enumerate() {
                    acc = acc
                        .wrapping_add(i32::from(v) * i32::from(l1_w[o * L1_PADDED_INPUT_DIMS + i]));
                }
                acc = acc.wrapping_add(
                    i32::from(mobility)
                        * i32::from(MOBILITY_SCALE)
                        * i32::from(l1_w[o * L1_PADDED_INPUT_DIMS + L1_FEATURE_DIMS]),
                );
                let sat = i64::from(acc.clamp(i16::MIN as i32, i16::MAX as i32));
                l1_act[o] = (((sat * sat) as u64 >> 20).min(255)) as u8;
                l1_act[o + L1_OUTPUT_DIMS] = (acc >> 6).clamp(0, 255) as u8;
            }

            let mut l2_act = [0u8; L2_OUTPUT_DIMS];
            for o in 0..L2_OUTPUT_DIMS {
                let mut acc = l2_b[o];
                for (i, &v) in l1_act.iter().enumerate() {
                    acc = acc
                        .wrapping_add(i32::from(v) * i32::from(l2_w[o * L2_PADDED_INPUT_DIMS + i]));
                }
                let clamped = acc.clamp(0, 255 << 6) as u64;
                l2_act[o] = ((clamped * clamped) >> 20) as u8;
            }

            let mut dot = lo_b;
            for (i, &v) in l2_act.iter().enumerate() {
                dot = dot.wrapping_add(i32::from(v) * i32::from(lo_w[i]));
            }
            for (i, &v) in l1_in.iter().enumerate() {
                dot = dot.wrapping_add(i32::from(v) * i32::from(lo_w[L2_OUTPUT_DIMS + i]));
            }
            dot
        }

        let mut state = 0x51a7_c0de_f00d_cafeu64;
        for (l1_unsat, l2_unsat) in [(false, false), (true, false), (false, true), (true, true)] {
            let (l1_b, l1_w) = gen_linear_layer(
                &mut state,
                L1_OUTPUT_DIMS,
                L1_INPUT_DIMS,
                L1_PADDED_INPUT_DIMS,
                l1_unsat,
            );
            let (l2_b, l2_w) = gen_linear_layer(
                &mut state,
                L2_OUTPUT_DIMS,
                L2_INPUT_DIMS,
                L2_PADDED_INPUT_DIMS,
                l2_unsat,
            );
            let lo_b = ((next_u64(&mut state) % 100_001) as i32) - 50_000;
            let lo_w: Vec<i16> = (0..LO_PADDED_INPUT_DIMS)
                .map(|_| ((next_u64(&mut state) % 2001) as i16) - 1000)
                .collect();

            let mut bytes = Vec::new();
            for &b in &l1_b {
                bytes.extend(b.to_le_bytes());
            }
            bytes.extend(l1_w.iter().map(|&w| w as u8));
            for &b in &l2_b {
                bytes.extend(b.to_le_bytes());
            }
            bytes.extend(l2_w.iter().map(|&w| w as u8));
            bytes.extend(lo_b.to_le_bytes());
            for &w in &lo_w {
                bytes.extend(w.to_le_bytes());
            }

            let stack = LayerStack::load(&mut Cursor::new(bytes)).unwrap();
            if l1_unsat {
                assert!(stack.l1.is_unsaturated());
            }
            if l2_unsat {
                assert!(stack.l2.is_unsaturated());
            }

            for case in 0..6 {
                let mut l1_in = Align64([0u8; L1_FEATURE_DIMS]);
                for v in l1_in.iter_mut() {
                    *v = match case {
                        0 => 0,
                        1 => u8::MAX,
                        2 => 128,
                        _ => next_u64(&mut state) as u8,
                    };
                }
                let mobility = match case {
                    0 => 0,
                    1 => 35,
                    2 => 17,
                    _ => (next_u64(&mut state) % 36) as u8,
                };
                let expected = reference_stack_forward(
                    (&l1_b, &l1_w),
                    (&l2_b, &l2_w),
                    (lo_b, &lo_w),
                    &l1_in,
                    mobility,
                );

                assert_eq!(
                    stack.forward_raw(&l1_in, mobility),
                    expected,
                    "dispatched ({l1_unsat},{l2_unsat}) case {case}"
                );

                #[cfg(target_feature = "avx512bw")]
                {
                    if std::arch::is_x86_feature_detected!("avx512vnni") {
                        assert_eq!(
                            unsafe { stack.forward_avx512_vnni(&l1_in, mobility) },
                            expected,
                            "avx512_vnni ({l1_unsat},{l2_unsat}) case {case}"
                        );
                    }
                    assert_eq!(
                        unsafe { stack.forward_avx512_no_vnni::<false, false>(&l1_in, mobility) },
                        expected,
                        "avx512_no_vnni<F,F> ({l1_unsat},{l2_unsat}) case {case}"
                    );
                    if l1_unsat {
                        assert_eq!(
                            unsafe {
                                stack.forward_avx512_no_vnni::<true, false>(&l1_in, mobility)
                            },
                            expected,
                            "avx512_no_vnni<T,F> ({l1_unsat},{l2_unsat}) case {case}"
                        );
                    }
                    if l2_unsat {
                        assert_eq!(
                            unsafe {
                                stack.forward_avx512_no_vnni::<false, true>(&l1_in, mobility)
                            },
                            expected,
                            "avx512_no_vnni<F,T> ({l1_unsat},{l2_unsat}) case {case}"
                        );
                    }
                    if l1_unsat && l2_unsat {
                        assert_eq!(
                            unsafe { stack.forward_avx512_no_vnni::<true, true>(&l1_in, mobility) },
                            expected,
                            "avx512_no_vnni<T,T> ({l1_unsat},{l2_unsat}) case {case}"
                        );
                    }
                }

                #[cfg(not(target_feature = "avx512bw"))]
                {
                    if std::arch::is_x86_feature_detected!("avxvnni") {
                        assert_eq!(
                            unsafe { stack.forward_avx2_vnni(&l1_in, mobility) },
                            expected,
                            "avx2_vnni ({l1_unsat},{l2_unsat}) case {case}"
                        );
                    }
                    assert_eq!(
                        unsafe { stack.forward_avx2_no_vnni::<false, false>(&l1_in, mobility) },
                        expected,
                        "avx2_no_vnni<F,F> ({l1_unsat},{l2_unsat}) case {case}"
                    );
                    if l1_unsat {
                        assert_eq!(
                            unsafe { stack.forward_avx2_no_vnni::<true, false>(&l1_in, mobility) },
                            expected,
                            "avx2_no_vnni<T,F> ({l1_unsat},{l2_unsat}) case {case}"
                        );
                    }
                    if l2_unsat {
                        assert_eq!(
                            unsafe { stack.forward_avx2_no_vnni::<false, true>(&l1_in, mobility) },
                            expected,
                            "avx2_no_vnni<F,T> ({l1_unsat},{l2_unsat}) case {case}"
                        );
                    }
                    if l1_unsat && l2_unsat {
                        assert_eq!(
                            unsafe { stack.forward_avx2_no_vnni::<true, true>(&l1_in, mobility) },
                            expected,
                            "avx2_no_vnni<T,T> ({l1_unsat},{l2_unsat}) case {case}"
                        );
                    }
                }
            }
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

            let mut l1_in = Align64([0u8; L1_FEATURE_DIMS]);
            for value in l1_in.iter_mut() {
                *value = match case {
                    0 => 0,
                    1 => u8::MAX,
                    _ => next_u64() as u8,
                };
            }
            let mobility = (next_u64() % 36) as u8;

            let expected = stack.forward_default(&l1_in, mobility);
            let actual = unsafe { stack.forward_neon_i8mm(&l1_in, mobility) };
            assert_eq!(actual, expected, "case {case}");
        }
    }
}
