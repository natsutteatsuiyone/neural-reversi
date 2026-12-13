//! Utility functions for neural network evaluation.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::*;

/// Returns the smallest multiple of `base` that is greater than or equal to `n`.
///
/// Used to pad neural network layer dimensions to SIMD-friendly boundaries.
pub const fn ceil_to_multiple(n: usize, base: usize) -> usize {
    n.div_ceil(base) * base
}

/// Multiplies signed 16-bit lanes by signed 16-bit lanes and accumulates into 32-bit results.
///
/// Matches the semantics of `VPDPWSSD`, using a portable fallback when VNNI is unavailable.
///
/// # Safety
///
/// When `USE_VNNI` is `true`, the CPU must support `avx512vnni` (and the caller
/// must execute in a context where `avx512vnni` is enabled).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
pub unsafe fn mm512_dpwssd_epi32<const USE_VNNI: bool>(
    src: __m512i,
    a: __m512i,
    b: __m512i,
) -> __m512i {
    unsafe {
        if USE_VNNI {
            _mm512_dpwssd_epi32(src, a, b)
        } else {
            let products = _mm512_madd_epi16(a, b);
            _mm512_add_epi32(src, products)
        }
    }
}

/// Multiplies unsigned 8-bit lanes by signed 8-bit lanes and accumulates into 32-bit results.
///
/// Emulates `VPDPBUSD`, expanding to a VNNI-free sequence when the instruction is missing.
///
/// # Safety
///
/// When `USE_VNNI` is `true`, the CPU must support `avx512vnni` (and the caller
/// must execute in a context where `avx512vnni` is enabled).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
pub unsafe fn mm512_dpbusd_epi32<const USE_VNNI: bool>(
    src: __m512i,
    a: __m512i,
    b: __m512i,
) -> __m512i {
    unsafe {
        if USE_VNNI {
            _mm512_dpbusd_epi32(src, a, b)
        } else {
            let highest_bit = _mm512_set1_epi8(0x80u8 as i8);
            let ones16 = _mm512_set1_epi16(1);
            let a_low7 = _mm512_andnot_si512(highest_bit, a);
            let a_msb = _mm512_and_si512(a, highest_bit);
            let low7_i16 = _mm512_maddubs_epi16(a_low7, b);
            let msb_i16 = _mm512_maddubs_epi16(a_msb, b);
            let low7_i32 = _mm512_madd_epi16(low7_i16, ones16);
            let msb_i32 = _mm512_madd_epi16(msb_i16, ones16);
            _mm512_add_epi32(src, _mm512_add_epi32(low7_i32, msb_i32))
        }
    }
}

/// Multiplies unsigned 8-bit lanes by signed 8-bit lanes and accumulates into 32-bit results.
///
/// Matches `VPDPBUSD` only while no adjacent pair of products overflows `i16`:
/// `VPMADDUBSW` saturates the pair sum.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
pub fn mm512_dpbusd_epi32_unsaturated(src: __m512i, a: __m512i, b: __m512i) -> __m512i {
    unsafe {
        let ones16 = _mm512_set1_epi16(1);
        _mm512_add_epi32(src, _mm512_madd_epi16(_mm512_maddubs_epi16(a, b), ones16))
    }
}

/// Multiplies signed 16-bit lanes by signed 16-bit lanes and accumulates into 32-bit results.
///
/// Matches the semantics of `VPDPWSSD`, using a portable fallback when VNNI is unavailable.
///
/// # Safety
///
/// When `USE_VNNI` is `true`, the CPU must support `avxvnni` (and the caller
/// must execute in a context where `avxvnni` is enabled).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    any(test, not(target_feature = "avx512bw"))
))]
#[inline(always)]
pub unsafe fn mm256_dpwssd_epi32<const USE_VNNI: bool>(
    src: __m256i,
    a: __m256i,
    b: __m256i,
) -> __m256i {
    unsafe {
        if USE_VNNI {
            _mm256_dpwssd_avx_epi32(src, a, b)
        } else {
            let products = _mm256_madd_epi16(a, b);
            _mm256_add_epi32(src, products)
        }
    }
}

/// Multiplies unsigned 8-bit lanes by signed 8-bit lanes and accumulates into 32-bit results.
///
/// Emulates `VPDPBUSD`, expanding to a VNNI-free sequence when the instruction is missing.
///
/// # Safety
///
/// When `USE_VNNI` is `true`, the CPU must support `avxvnni` (and the caller
/// must execute in a context where `avxvnni` is enabled).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    any(test, not(target_feature = "avx512bw"))
))]
#[inline(always)]
pub unsafe fn mm256_dpbusd_epi32<const USE_VNNI: bool>(
    src: __m256i,
    a: __m256i,
    b: __m256i,
) -> __m256i {
    unsafe {
        if USE_VNNI {
            _mm256_dpbusd_avx_epi32(src, a, b)
        } else {
            let highest_bit = _mm256_set1_epi8(0x80u8 as i8);
            let ones16 = _mm256_set1_epi16(1);
            let a_low7 = _mm256_andnot_si256(highest_bit, a);
            let a_msb = _mm256_and_si256(a, highest_bit);
            let low7_i16 = _mm256_maddubs_epi16(a_low7, b);
            let msb_i16 = _mm256_maddubs_epi16(a_msb, b);
            let low7_i32 = _mm256_madd_epi16(low7_i16, ones16);
            let msb_i32 = _mm256_madd_epi16(msb_i16, ones16);
            _mm256_add_epi32(src, _mm256_add_epi32(low7_i32, msb_i32))
        }
    }
}

/// Multiplies unsigned 8-bit lanes by signed 8-bit lanes and accumulates into 32-bit results.
///
/// Matches `VPDPBUSD` only while no adjacent pair of products overflows `i16`:
/// `VPMADDUBSW` saturates the pair sum.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    any(test, not(target_feature = "avx512bw"))
))]
#[inline(always)]
pub fn mm256_dpbusd_epi32_unsaturated(src: __m256i, a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let ones16 = _mm256_set1_epi16(1);
        _mm256_add_epi32(src, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), ones16))
    }
}

/// Horizontally adds all 32-bit lanes in a 256-bit vector.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub fn m256_hadd(sum_vec: __m256i) -> i32 {
    unsafe {
        let mut sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(sum_vec),
            _mm256_extracti128_si256(sum_vec, 1),
        );
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0b01_00_11_10));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0b10_11_00_01));
        _mm_cvtsi128_si32(sum128)
    }
}
