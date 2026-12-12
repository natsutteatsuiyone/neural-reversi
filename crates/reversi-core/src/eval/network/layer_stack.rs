use std::io;

use crate::eval::nrw1::NrwReader;
use crate::score::Score;
use crate::util::align::Align64;

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
use super::L2_ACT_DIMS;
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
use super::activations::{sqr_clipped_and_clipped_relu_16, sqr_clipped_and_clipped_relu_32};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(target_feature = "avx512bw")
))]
use super::activations::{
    sqr_clipped_and_clipped_relu_16_avx2_regs, sqr_clipped_and_clipped_relu_32_avx2_u16_regs,
};
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
use super::activations::{
    sqr_clipped_and_clipped_relu_16_avx512_regs, sqr_clipped_and_clipped_relu_32_avx512_u16_regs,
};
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use super::activations::{
    sqr_clipped_and_clipped_relu_16_neon_regs, sqr_clipped_and_clipped_relu_32_neon_regs,
};
use super::activations::{
    sqr_clipped_and_clipped_relu_16_store_order, sqr_clipped_and_clipped_relu_32_u16_store_order,
};
use super::linear_layer::LinearLayer;
use super::output_layer::OutputLayer;
use super::{
    L1_INPUT_DIMS, L1_OUTPUT_DIMS, L1_PADDED_INPUT_DIMS, L1_PADDED_OUTPUT_DIMS, L2_INPUT_DIMS,
    L2_OUTPUT_DIMS, L2_PADDED_INPUT_DIMS, L2_PADDED_OUTPUT_DIMS, LO_INPUT_DIMS,
};

const OUTPUT_WEIGHT_SCALE_BITS: u32 = 6;
pub(in crate::eval::network) const NUM_LAYER_STACKS: usize = 60;

type L1Layer =
    LinearLayer<L1_INPUT_DIMS, L1_OUTPUT_DIMS, L1_PADDED_INPUT_DIMS, L1_PADDED_OUTPUT_DIMS>;
type L2Layer =
    LinearLayer<L2_INPUT_DIMS, L2_OUTPUT_DIMS, L2_PADDED_INPUT_DIMS, L2_PADDED_OUTPUT_DIMS>;
type FinalOutputLayer = OutputLayer<LO_INPUT_DIMS>;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(any(
        all(target_feature = "avx512bw", target_feature = "avx512vnni"),
        all(not(target_feature = "avx512bw"), target_feature = "avxvnni")
    ))
))]
type StackForwardFn = unsafe fn(&LayerStack, &Align64<[u8; L1_PADDED_INPUT_DIMS]>) -> Score;

/// Layer stack for a specific game ply (`L1 64->16`, `L2 32->32`, `Out 160->1` with input skip).
pub(super) struct LayerStack {
    l1: L1Layer,
    l2: L2Layer,
    lo: FinalOutputLayer,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(any(
            all(target_feature = "avx512bw", target_feature = "avx512vnni"),
            all(not(target_feature = "avx512bw"), target_feature = "avxvnni")
        ))
    ))]
    forward_fn: StackForwardFn,
}

impl LayerStack {
    fn load(reader: &mut NrwReader<'_>) -> io::Result<Self> {
        let a1_order = sqr_clipped_and_clipped_relu_16_store_order();
        let a2_order = sqr_clipped_and_clipped_relu_32_u16_store_order();

        let l1 = LinearLayer::load_with_input_order(reader, &std::array::from_fn(|i| i))?;
        let l2 = LinearLayer::load_with_input_order(reader, &a1_order)?;
        let mut lo = OutputLayer::load(reader)?;
        lo.permute_weights_range(0, &a1_order);
        lo.permute_weights_range(L2_INPUT_DIMS, &a2_order);

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(any(
                all(target_feature = "avx512bw", target_feature = "avx512vnni"),
                all(not(target_feature = "avx512bw"), target_feature = "avxvnni")
            ))
        ))]
        let forward_fn = Self::select_forward_fn(&l1, &l2);

        Ok(Self {
            l1,
            l2,
            lo,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(any(
                    all(target_feature = "avx512bw", target_feature = "avx512vnni"),
                    all(not(target_feature = "avx512bw"), target_feature = "avxvnni")
                ))
            ))]
            forward_fn,
        })
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(any(
            all(target_feature = "avx512bw", target_feature = "avx512vnni"),
            all(not(target_feature = "avx512bw"), target_feature = "avxvnni")
        ))
    ))]
    fn select_forward_fn(l1: &L1Layer, l2: &L2Layer) -> StackForwardFn {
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

    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn forward(&self, l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>) -> Score {
        cfg_select! {
            all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ) => self.forward_avx512::<true, false, false>(l1_input),
            all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "avx512bw"),
                target_feature = "avxvnni"
            ) => self.forward_avx2::<true, false, false>(l1_input),
            all(target_arch = "x86_64", target_feature = "avx2") => {
                // SAFETY: `select_forward_fn` returns only a kernel valid for this CPU.
                unsafe { (self.forward_fn)(self, l1_input) }
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                self.forward_neon_dispatch(l1_input)
            }
            _ => self.forward_default(l1_input),
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[allow(dead_code)]
    fn forward_neon_dispatch(&self, l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>) -> Score {
        use std::arch::aarch64::vld1q_u8;

        let ptr = l1_input.0.as_ptr();
        let regs = unsafe {
            [
                vld1q_u8(ptr),
                vld1q_u8(ptr.add(16)),
                vld1q_u8(ptr.add(32)),
                vld1q_u8(ptr.add(48)),
            ]
        };
        cfg_select! {
            all(target_feature = "dotprod", target_feature = "i8mm") => {
                // SAFETY: `neon`, `dotprod`, and `i8mm` are statically enabled.
                unsafe { self.forward_neon_i8mm_regs(regs) }
            }
            target_feature = "dotprod" => {
                if std::arch::is_aarch64_feature_detected!("i8mm") {
                    // SAFETY: `dotprod` is statically enabled and `i8mm` was detected.
                    unsafe { self.forward_neon_i8mm_regs(regs) }
                } else {
                    // SAFETY: `neon` and `dotprod` are statically enabled.
                    unsafe { self.forward_neon_dotprod_regs(regs) }
                }
            }
            _ => {
                if std::arch::is_aarch64_feature_detected!("i8mm")
                    && std::arch::is_aarch64_feature_detected!("dotprod")
                {
                    unsafe { self.forward_neon_i8mm_regs(regs) }
                } else if std::arch::is_aarch64_feature_detected!("dotprod") {
                    unsafe { self.forward_neon_dotprod_regs(regs) }
                } else {
                    unsafe { self.forward_neon_base_regs(regs) }
                }
            }
        }
    }

    /// Materializes four layer base pointers in scratch GPRs in a single `asm!`
    /// barrier without letting LLVM fold their constant offsets back into
    /// `&LayerStack`, so the AArch64 load/store optimizer pairs adjacent 16-byte
    /// loads into `ldp q, q` (whose signed scaled immediate is limited to
    /// `[-1024, +1008]`).
    ///
    /// Called once at the entry of `forward_neon_*_regs` (omitting `pure` so it is
    /// not hoisted above the feature transformer) so it introduces no scheduling
    /// barriers between `L1`, `A1`, `L2`, `A2`, and `OutputLayer`.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    unsafe fn anchor_layer_ptrs(
        mut l1_w: *const i8,
        mut l1_b: *const i32,
        mut l2_b: *const i32,
        mut lo: *const FinalOutputLayer,
    ) -> (*const i8, *const i32, *const i32, *const FinalOutputLayer) {
        unsafe {
            std::arch::asm!(
                "/* {0} {1} {2} {3} */",
                inout(reg) l1_w,
                inout(reg) l1_b,
                inout(reg) l2_b,
                inout(reg) lo,
                options(nostack, readonly),
            );
        }
        (l1_w, l1_b, l2_b, lo)
    }

    /// Fused register-resident NEON+I8MM layer stack forward pass.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline(always)]
    pub(super) fn forward_neon_i8mm_regs(
        &self,
        l1_input: [std::arch::aarch64::uint8x16_t; 4],
    ) -> Score {
        let (l1_w, l1_b, l2_b, lo) = unsafe {
            let (l1_w, l1_b, l2_b, lo_ptr) = Self::anchor_layer_ptrs(
                self.l1.weights_ptr(),
                self.l1.biases_ptr(),
                self.l2.biases_ptr(),
                &self.lo,
            );
            (l1_w, l1_b, l2_b, &*lo_ptr)
        };
        let l1 = self.l1.forward_neon_i8mm_16_regs(l1_input, l1_w, l1_b);
        let (a1_sqr, a1_relu) =
            sqr_clipped_and_clipped_relu_16_neon_regs(l1[0], l1[1], l1[2], l1[3]);
        let l2 = self.l2.forward_neon_i8mm_32_regs(a1_sqr, a1_relu, l2_b);
        let a2 = sqr_clipped_and_clipped_relu_32_neon_regs(l2);
        let lo_raw = lo.forward_neon_i8mm_with_regs([a1_sqr, a1_relu], a2, l1_input);
        Self::finalize_score(lo_raw)
    }

    /// Fused register-resident NEON+DotProd layer stack forward pass.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(target_feature = "i8mm"))
    ))]
    #[target_feature(enable = "neon,dotprod")]
    #[inline(always)]
    pub(super) fn forward_neon_dotprod_regs(
        &self,
        l1_input: [std::arch::aarch64::uint8x16_t; 4],
    ) -> Score {
        let (l1_w, l1_b, l2_b, lo) = unsafe {
            let (l1_w, l1_b, l2_b, lo_ptr) = Self::anchor_layer_ptrs(
                self.l1.weights_ptr(),
                self.l1.biases_sdot_ptr(),
                self.l2.biases_sdot_ptr(),
                &self.lo,
            );
            (l1_w, l1_b, l2_b, &*lo_ptr)
        };
        let l1 = self.l1.forward_neon_dotprod_16_regs(l1_input, l1_w, l1_b);
        let (a1_sqr, a1_relu) =
            sqr_clipped_and_clipped_relu_16_neon_regs(l1[0], l1[1], l1[2], l1[3]);
        let l2 = self.l2.forward_neon_dotprod_32_regs(a1_sqr, a1_relu, l2_b);
        let a2 = sqr_clipped_and_clipped_relu_32_neon_regs(l2);
        let lo_raw = lo.forward_neon_dotprod_with_regs([a1_sqr, a1_relu], a2, l1_input);
        Self::finalize_score(lo_raw)
    }

    /// Fused register-resident base-NEON layer stack forward pass (no `dotprod` / `i8mm`).
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        any(test, not(target_feature = "dotprod"))
    ))]
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn forward_neon_base_regs(
        &self,
        l1_input: [std::arch::aarch64::uint8x16_t; 4],
    ) -> Score {
        let l1 = self.l1.forward_neon_base_16_regs(l1_input);
        let (a1_sqr, a1_relu) =
            sqr_clipped_and_clipped_relu_16_neon_regs(l1[0], l1[1], l1[2], l1[3]);
        let l2 = self.l2.forward_neon_base_32_regs(a1_sqr, a1_relu);
        let a2 = sqr_clipped_and_clipped_relu_32_neon_regs(l2);
        let lo_raw = self
            .lo
            .forward_neon_base_with_regs([a1_sqr, a1_relu], a2, l1_input);
        Self::finalize_score(lo_raw)
    }

    #[inline(always)]
    fn finalize_score(lo_raw: i32) -> Score {
        let score = (lo_raw >> OUTPUT_WEIGHT_SCALE_BITS)
            .clamp(Score::MIN.value() + 1, Score::MAX.value() - 1);
        Score::from_raw(score)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        any(test, not(target_feature = "avx512vnni"))
    ))]
    #[target_feature(enable = "avx512bw,avx512vnni")]
    fn forward_avx512_vnni(&self, l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>) -> Score {
        self.forward_avx512::<true, false, false>(l1_input)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        any(test, not(target_feature = "avx512vnni"))
    ))]
    #[target_feature(enable = "avx512bw")]
    fn forward_avx512_no_vnni<const L1_UNSAT: bool, const L2_UNSAT: bool>(
        &self,
        l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>,
    ) -> Score {
        self.forward_avx512::<false, L1_UNSAT, L2_UNSAT>(l1_input)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(super) fn forward_avx512<
        const USE_VNNI: bool,
        const L1_UNSAT: bool,
        const L2_UNSAT: bool,
    >(
        &self,
        l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>,
    ) -> Score {
        use std::arch::x86_64::*;

        unsafe {
            let l1 = self
                .l1
                .forward_avx512_16_regs::<USE_VNNI, L1_UNSAT>(l1_input);

            let a1 = sqr_clipped_and_clipped_relu_16_avx512_regs(l1);
            let mut a1_buf = Align64::<[std::mem::MaybeUninit<u8>; L2_PADDED_INPUT_DIMS]>::uninit();
            _mm256_store_si256(a1_buf.0.as_mut_ptr().cast::<__m256i>(), a1);
            // SAFETY: the 32-byte store above initializes every byte of `a1_buf`.
            let a1_buf = a1_buf.assume_init_ref();

            let (l2_0, l2_1) = self.l2.forward_avx512_32_regs::<USE_VNNI, L2_UNSAT>(a1_buf);
            let (a2_sqr, a2_relu) = sqr_clipped_and_clipped_relu_32_avx512_u16_regs(l2_0, l2_1);

            let lo_raw = self
                .lo
                .forward_avx512_with_regs::<USE_VNNI>(a1, a2_sqr, a2_relu, l1_input);
            Self::finalize_score(lo_raw)
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw"),
        any(test, not(target_feature = "avxvnni"))
    ))]
    #[target_feature(enable = "avx2,avxvnni")]
    fn forward_avx2_vnni(&self, l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>) -> Score {
        self.forward_avx2::<true, false, false>(l1_input)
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
        l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>,
    ) -> Score {
        self.forward_avx2::<false, L1_UNSAT, L2_UNSAT>(l1_input)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[inline(always)]
    fn forward_avx2<const USE_VNNI: bool, const L1_UNSAT: bool, const L2_UNSAT: bool>(
        &self,
        l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>,
    ) -> Score {
        use std::arch::x86_64::*;

        unsafe {
            let (l1_0, l1_1) = self.l1.forward_avx2_16_regs::<USE_VNNI, L1_UNSAT>(l1_input);

            let a1 = sqr_clipped_and_clipped_relu_16_avx2_regs(l1_0, l1_1);
            let mut a1_buf = Align64::<[std::mem::MaybeUninit<u8>; L2_PADDED_INPUT_DIMS]>::uninit();
            _mm256_store_si256(a1_buf.0.as_mut_ptr().cast::<__m256i>(), a1);
            // SAFETY: the 32-byte store above initializes every byte of `a1_buf`.
            let a1_buf = a1_buf.assume_init_ref();

            let (l2_0, l2_1, l2_2, l2_3) =
                self.l2.forward_avx2_32_regs::<USE_VNNI, L2_UNSAT>(a1_buf);
            let (a2_sqr0, a2_sqr1, a2_relu0, a2_relu1) =
                sqr_clipped_and_clipped_relu_32_avx2_u16_regs(l2_0, l2_1, l2_2, l2_3);

            let lo_raw = self.lo.forward_avx2_with_regs::<USE_VNNI>(
                a1, a2_sqr0, a2_sqr1, a2_relu0, a2_relu1, l1_input,
            );
            Self::finalize_score(lo_raw)
        }
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    fn forward_default(&self, l1_input: &Align64<[u8; L1_PADDED_INPUT_DIMS]>) -> Score {
        let mut l1_out = Align64([0i32; L1_PADDED_OUTPUT_DIMS]);
        let mut a1 = Align64([0u8; L2_PADDED_INPUT_DIMS]);
        let mut l2_out = Align64([0i32; L2_PADDED_OUTPUT_DIMS]);
        let mut a2 = Align64([0u8; L2_ACT_DIMS]);

        self.l1.forward(l1_input, &mut l1_out);
        sqr_clipped_and_clipped_relu_16(&l1_out, &mut a1);
        self.l2.forward(&a1, &mut l2_out);
        sqr_clipped_and_clipped_relu_32(&l2_out, &mut a2);

        let mut lo_input = Align64([0u8; LO_INPUT_DIMS]);
        lo_input[..L2_INPUT_DIMS].copy_from_slice(&a1[..L2_INPUT_DIMS]);
        lo_input[L2_INPUT_DIMS..L2_INPUT_DIMS + L2_ACT_DIMS].copy_from_slice(&a2.0);
        lo_input[L2_INPUT_DIMS + L2_ACT_DIMS..].copy_from_slice(&l1_input.0);
        let lo_raw = self.lo.forward(&lo_input);
        Self::finalize_score(lo_raw)
    }
}

pub(super) fn load_layer_stacks(
    reader: &mut NrwReader<'_>,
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
    use crate::eval::nrw1::test_util::NrwWriter;

    fn reference_paired_activation<const N: usize, const OUT: usize>(
        values: &[i32; N],
    ) -> [u8; OUT] {
        const { assert!(OUT == N * 2) };
        let mut out = [0u8; OUT];
        for (i, &value) in values.iter().enumerate() {
            let sat = i64::from(value.clamp(i16::MIN as i32, i16::MAX as i32));
            out[i] = (((sat * sat) as u64 + (1u64 << 19)) >> 20).min(255) as u8;
            out[i + N] = (value.saturating_add(32) >> 6).clamp(0, 255) as u8;
        }
        out
    }

    #[test]
    fn layer_stack_matches_scalar_reference_with_nonzero_weights() {
        for unsaturated in [false, true] {
            let l1_biases: [i32; L1_OUTPUT_DIMS] = std::array::from_fn(|i| i as i32 * 131 - 1_500);
            let l1_weights: [i8; L1_OUTPUT_DIMS * L1_INPUT_DIMS] = std::array::from_fn(|idx| {
                let row = idx / L1_INPUT_DIMS;
                let col = idx % L1_INPUT_DIMS;
                if unsaturated {
                    (((row * 17 + col * 7) % 61) as i32 - 30) as i8
                } else {
                    (((row * 37 + col * 19) % 255) as i32 - 127) as i8
                }
            });
            let l2_biases: [i32; L2_OUTPUT_DIMS] = std::array::from_fn(|i| i as i32 * 193 - 900);
            let l2_weights: [i8; L2_OUTPUT_DIMS * L2_INPUT_DIMS] = std::array::from_fn(|idx| {
                let row = idx / L2_INPUT_DIMS;
                let col = idx % L2_INPUT_DIMS;
                if unsaturated {
                    (((row * 13 + col * 11) % 61) as i32 - 30) as i8
                } else {
                    (((row * 41 + col * 23) % 255) as i32 - 127) as i8
                }
            });
            let lo_bias = [-4_321i32];
            let lo_weights: [i16; LO_INPUT_DIMS] =
                std::array::from_fn(|i| ((i * 251 + 19) % 2001) as i16 - 1000);

            let mut w = NrwWriter::new();
            w.write_i32(&l1_biases);
            w.write_i8(&l1_weights);
            w.write_i32(&l2_biases);
            w.write_i8(&l2_weights);
            w.write_i32(&lo_bias);
            w.write_i16(&lo_weights);
            let bytes = w.finish();

            let mut reader = NrwReader::new(&bytes).unwrap();
            let stack = LayerStack::load(&mut reader).unwrap();
            reader.expect_eof().unwrap();

            let l1_input: Align64<[u8; L1_PADDED_INPUT_DIMS]> =
                Align64(std::array::from_fn(|i| ((i * 53 + 17) & 0xff) as u8));

            let mut l1_out = l1_biases;
            for (row, out) in l1_out.iter_mut().enumerate() {
                for (col, &inp) in l1_input.iter().enumerate() {
                    *out = out.wrapping_add(
                        i32::from(inp) * i32::from(l1_weights[row * L1_INPUT_DIMS + col]),
                    );
                }
            }
            let a1: [u8; 32] = reference_paired_activation(&l1_out);
            let mut l2_out = l2_biases;
            for (row, out) in l2_out.iter_mut().enumerate() {
                for (col, &inp) in a1.iter().enumerate() {
                    *out = out.wrapping_add(
                        i32::from(inp) * i32::from(l2_weights[row * L2_INPUT_DIMS + col]),
                    );
                }
            }
            let a2: [u8; 64] = reference_paired_activation(&l2_out);
            let mut lo_raw = lo_bias[0];
            for (inp, w) in a1.into_iter().chain(a2).chain(l1_input.0).zip(lo_weights) {
                lo_raw = lo_raw.wrapping_add(i32::from(inp) * i32::from(w));
            }
            let expected = (lo_raw >> OUTPUT_WEIGHT_SCALE_BITS)
                .clamp(Score::MIN.value() + 1, Score::MAX.value() - 1);

            assert_eq!(stack.forward(&l1_input).value(), expected);

            #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
            unsafe {
                assert_eq!(
                    stack
                        .forward_avx512_no_vnni::<false, false>(&l1_input)
                        .value(),
                    expected
                );
                if unsaturated {
                    assert_eq!(
                        stack
                            .forward_avx512_no_vnni::<true, true>(&l1_input)
                            .value(),
                        expected
                    );
                }
                if std::arch::is_x86_feature_detected!("avx512vnni") {
                    assert_eq!(stack.forward_avx512_vnni(&l1_input).value(), expected);
                }
            }

            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "avx512bw")
            ))]
            unsafe {
                assert_eq!(
                    stack
                        .forward_avx2_no_vnni::<false, false>(&l1_input)
                        .value(),
                    expected
                );
                if unsaturated {
                    assert_eq!(
                        stack.forward_avx2_no_vnni::<true, true>(&l1_input).value(),
                        expected
                    );
                }
                if std::arch::is_x86_feature_detected!("avxvnni") {
                    assert_eq!(stack.forward_avx2_vnni(&l1_input).value(), expected);
                }
            }

            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            unsafe {
                use std::arch::aarch64::vld1q_u8;
                let ptr = l1_input.0.as_ptr();
                let regs = [
                    vld1q_u8(ptr),
                    vld1q_u8(ptr.add(16)),
                    vld1q_u8(ptr.add(32)),
                    vld1q_u8(ptr.add(48)),
                ];
                assert_eq!(
                    stack.forward_neon_base_regs(regs).value(),
                    expected,
                    "neon base"
                );
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    assert_eq!(
                        stack.forward_neon_dotprod_regs(regs).value(),
                        expected,
                        "neon dotprod"
                    );
                }
                if std::arch::is_aarch64_feature_detected!("i8mm")
                    && std::arch::is_aarch64_feature_detected!("dotprod")
                {
                    assert_eq!(
                        stack.forward_neon_i8mm_regs(regs).value(),
                        expected,
                        "neon i8mm"
                    );
                }
            }
        }
    }
}
