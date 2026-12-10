use std::io::{self, Write};

use flip_scalar_difftest::SplitMix64;

use super::activations::{
    sqr_clipped_and_clipped_relu_16_store_order, sqr_clipped_and_clipped_relu_32_u16_store_order,
};
use super::align::Align64;

const BACKEND: &str = cfg_select! {
    all(target_arch = "x86_64", target_feature = "avx512bw") => "avx512",
    all(target_arch = "x86_64", target_feature = "avx2") => "avx2",
    all(target_arch = "aarch64", target_feature = "neon") => "neon",
    _ => "scalar",
};

const EDGES: [i32; 32] = [
    i32::MIN,
    i16::MIN as i32 - 1,
    i16::MIN as i32,
    i16::MIN as i32 + 1,
    -16336,
    -16335,
    -725,
    -724,
    -33,
    -32,
    -31,
    -1,
    0,
    31,
    32,
    95,
    96,
    724,
    725,
    1448,
    1449,
    16287,
    16288,
    16335,
    16336,
    i16::MAX as i32 - 32,
    i16::MAX as i32 - 31,
    i16::MAX as i32,
    i16::MAX as i32 + 1,
    i32::MAX - 32,
    i32::MAX - 31,
    i32::MAX,
];

pub fn write_cases(out: &mut impl Write) -> io::Result<()> {
    writeln!(out, "{BACKEND}")?;
    let mut rng = SplitMix64(0x7265_6c75_2d63_6173);
    let order_16 = sqr_clipped_and_clipped_relu_16_store_order();
    let order_32 = sqr_clipped_and_clipped_relu_32_u16_store_order();
    for case in 0..160 {
        let input = make_input::<16>(case, &mut rng);
        write_case(out, "a16", &input.0, &paired_16(&input), &order_16)?;
        let input = make_input::<32>(case, &mut rng);
        write_case(out, "a32", &input.0, &paired_32(&input), &order_32)?;
    }
    Ok(())
}

fn make_input<const SIZE: usize>(case: usize, rng: &mut SplitMix64) -> Align64<[i32; SIZE]> {
    Align64(std::array::from_fn(|i| {
        if case < EDGES.len() {
            EDGES[(case + i) % EDGES.len()]
        } else if case == EDGES.len() {
            7680 + 68 * i as i32
        } else if case.is_multiple_of(2) {
            (rng.next_u64() % 50_000) as i32 - 25_000
        } else {
            rng.next_u64() as i32
        }
    }))
}

fn paired_16(input: &Align64<[i32; 16]>) -> [u8; 32] {
    let mut output = Align64([0xa5u8; 32]);
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => {
            use std::arch::x86_64::*;
            // SAFETY: both arrays are 64-byte aligned and `avx512bw` is statically enabled.
            unsafe {
                let packed = super::activations::sqr_clipped_and_clipped_relu_16_avx512_regs(
                    _mm512_load_si512(input.0.as_ptr().cast()),
                );
                _mm256_store_si256(output.0.as_mut_ptr().cast(), packed);
            }
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            use std::arch::x86_64::*;
            // SAFETY: both arrays are 64-byte aligned and `avx2` is statically enabled.
            unsafe {
                let source = input.0.as_ptr().cast::<__m256i>();
                let packed = super::activations::sqr_clipped_and_clipped_relu_16_avx2_regs(
                    _mm256_load_si256(source),
                    _mm256_load_si256(source.add(1)),
                );
                _mm256_store_si256(output.0.as_mut_ptr().cast(), packed);
            }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            use std::arch::aarch64::*;
            // SAFETY: the arrays hold 16 inputs and 32 outputs and `neon` is statically enabled.
            unsafe {
                let source = input.0.as_ptr();
                let (sqr, relu) = super::activations::sqr_clipped_and_clipped_relu_16_neon_regs(
                    vld1q_s32(source),
                    vld1q_s32(source.add(4)),
                    vld1q_s32(source.add(8)),
                    vld1q_s32(source.add(12)),
                );
                vst1q_u8(output.0.as_mut_ptr(), sqr);
                vst1q_u8(output.0.as_mut_ptr().add(16), relu);
            }
        }
        _ => super::activations::sqr_clipped_and_clipped_relu_16(input, &mut output),
    }
    output.0
}

fn paired_32(input: &Align64<[i32; 32]>) -> [i32; 64] {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => {
            use std::arch::x86_64::*;
            let mut words = Align64([0i16; 64]);
            // SAFETY: both arrays are 64-byte aligned and `avx512bw` is statically enabled.
            unsafe {
                let source = input.0.as_ptr().cast::<__m512i>();
                let (sqr, relu) =
                    super::activations::sqr_clipped_and_clipped_relu_32_avx512_u16_regs(
                        _mm512_load_si512(source),
                        _mm512_load_si512(source.add(1)),
                    );
                let target = words.0.as_mut_ptr().cast::<__m512i>();
                _mm512_store_si512(target, sqr);
                _mm512_store_si512(target.add(1), relu);
            }
            words.0.map(i32::from)
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            use std::arch::x86_64::*;
            let mut words = Align64([0i16; 64]);
            // SAFETY: both arrays are 64-byte aligned and `avx2` is statically enabled.
            unsafe {
                let source = input.0.as_ptr().cast::<__m256i>();
                let (sqr0, sqr1, relu0, relu1) =
                    super::activations::sqr_clipped_and_clipped_relu_32_avx2_u16_regs(
                        _mm256_load_si256(source),
                        _mm256_load_si256(source.add(1)),
                        _mm256_load_si256(source.add(2)),
                        _mm256_load_si256(source.add(3)),
                    );
                let target = words.0.as_mut_ptr().cast::<__m256i>();
                _mm256_store_si256(target, sqr0);
                _mm256_store_si256(target.add(1), sqr1);
                _mm256_store_si256(target.add(2), relu0);
                _mm256_store_si256(target.add(3), relu1);
            }
            words.0.map(i32::from)
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            use std::arch::aarch64::*;
            let mut bytes = [0u8; 64];
            // SAFETY: the arrays hold 32 inputs and 64 outputs and `neon` is statically enabled.
            unsafe {
                let source = input.0.as_ptr();
                let regs = super::activations::sqr_clipped_and_clipped_relu_32_neon_regs(
                    std::array::from_fn(|i| vld1q_s32(source.add(4 * i))),
                );
                for (i, reg) in regs.into_iter().enumerate() {
                    vst1q_u8(bytes.as_mut_ptr().add(16 * i), reg);
                }
            }
            bytes.map(i32::from)
        }
        _ => {
            let mut bytes = Align64([0xa5u8; 64]);
            super::activations::sqr_clipped_and_clipped_relu_32(input, &mut bytes);
            bytes.0.map(i32::from)
        }
    }
}

fn write_case(
    out: &mut impl Write,
    tag: &str,
    input: &[i32],
    output: &[impl std::fmt::Display],
    order: &[usize],
) -> io::Result<()> {
    write!(out, "{tag}|")?;
    write_values(out, input)?;
    write!(out, "|")?;
    write_values(out, output)?;
    write!(out, "|")?;
    write_values(out, order)?;
    writeln!(out)
}

fn write_values(out: &mut impl Write, values: &[impl std::fmt::Display]) -> io::Result<()> {
    for (i, value) in values.iter().enumerate() {
        if i != 0 {
            write!(out, " ")?;
        }
        write!(out, "{value}")?;
    }
    Ok(())
}
