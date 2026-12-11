//! Shared 8-view D4-equivariant sparse feature transformers (`CompactD4PairTable`, `OrbitD4SmallTable`).
//!
//! Both tables group weights by D4 pattern orbits so all 8 symmetry views of a pattern
//! live in a single contiguous block:
//! - Main network (`CompactD4PairTable`, 32+32 units interleaved = 64 B/row):
//!   canonical orbit-grouped 512 B (256 B for diagonals) blocks (~59.9 MB/phase, 32 block lookups).
//! - Small network (`OrbitD4SmallTable`, 16 units = 16 B/view, 32 B/pair):
//!   `val`-indexed `r^2`-paired 128 B (64 B for diagonals) blocks (~22.5 MB/phase, 0 lookup tables).
//!
//! Both representations compute the exact same 8-view D4-pooled squared clipped ReLU
//! with nearest rounding:
//!
//! ```text
//! acc[v, u] = bias[u] + sum_{p=0..31} compact_weight[perm[row(p)][v], u]   (wrapping i16)
//! c[v, u]   = clamp(acc[v, u], 0, 255)
//! Main network (`POOL_GAIN = 2`):
//!   out[u]  = min((sum_{v=0..7} ((c[v, u] * c[v, u] + 4) >> 3) + 64) >> 7, 255) (u8 in 0..=255)
//! Small network (`POOL_GAIN = 1`):
//!   out[u]  = (sum_{v=0..7} ((c[v, u] * c[v, u] + 4) >> 3) + 128) >> 8          (u8 in 0..=254)
//! ```

use std::io;
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
use std::mem::MaybeUninit;

#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
use crate::eval::nrw1::NUM_D4_VIEWS;
use crate::eval::nrw1::{
    D4DigitRemaps, D4OrbitCanon, FLIP_H8_PAIRS, KLEIN8_ORBITS, NrwReader, POW3_8, POW3_10,
    REV_7_LEN, REV7_PAIRS, REV8_PAIRS, REV10_PAIRS, TR9_PAIRS, TRANSPOSE_3X3_LEN,
};
use crate::eval::pattern_feature::{INPUT_FEATURE_DIMS, PATTERN_FEATURE_OFFSETS, PatternFeature};
use crate::util::align::Align64;
use crate::util::aligned_buffer::AlignedBuffer;

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
const ACTIVATION_MAX: i16 = 255;

/// Permutes `biases` into the lane order accumulated by `unpack + maddubs`
/// so `packus_epi16` restores natural `[0..UNITS]` order without shuffles.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn permute_biases_for_x86<const UNITS: usize>(
    biases: &Align64<[i16; UNITS]>,
) -> Align64<[i16; UNITS]> {
    let mut out = Align64([0i16; UNITS]);
    if UNITS == 64 {
        cfg_select! {
            target_feature = "avx512bw" => {
                for lane in 0..4 {
                    out[lane * 8..lane * 8 + 8].copy_from_slice(&biases[lane * 16..lane * 16 + 8]);
                    out[32 + lane * 8..32 + lane * 8 + 8]
                        .copy_from_slice(&biases[lane * 16 + 8..lane * 16 + 16]);
                }
            }
            _ => {
                for half in 0..2 {
                    let base = half * 32;
                    out[base..base + 8].copy_from_slice(&biases[base..base + 8]);
                    out[base + 8..base + 16].copy_from_slice(&biases[base + 16..base + 24]);
                    out[base + 16..base + 24].copy_from_slice(&biases[base + 8..base + 16]);
                    out[base + 24..base + 32].copy_from_slice(&biases[base + 24..base + 32]);
                }
            }
        }
    } else if UNITS == 32 {
        out[0..8].copy_from_slice(&biases[0..8]);
        out[8..16].copy_from_slice(&biases[16..24]);
        out[16..24].copy_from_slice(&biases[8..16]);
        out[24..32].copy_from_slice(&biases[24..32]);
    } else {
        out = *biases;
    }
    out
}

// ============================================================================
// Main network: D4-orbit-grouped interleaved 32+32-unit table (64 B/row)
// ============================================================================

/// Row offsets (in 64-byte rows) of each D4 orbit group in [`CompactD4PairTable::weights`].
mod pair_layout {
    use super::*;

    pub(super) const G0_OFF: usize = 0; // 0..4: REV10_PAIRS * 8
    pub(super) const G1_OFF: usize = G0_OFF + REV10_PAIRS * 8; // 4..12: POW3_10 * 8
    pub(super) const G2_OFF: usize = G1_OFF + POW3_10 * 8; // 12..16: TR9_PAIRS * 8
    pub(super) const G3_OFF: usize = G2_OFF + TR9_PAIRS * 8; // 16..20: TR9_PAIRS * 8
    pub(super) const G4_OFF: usize = G3_OFF + TR9_PAIRS * 8; // 20..24: FLIP_H8_PAIRS * 8
    pub(super) const G5_OFF: usize = G4_OFF + FLIP_H8_PAIRS * 8; // 24..26: REV8_PAIRS * 4
    // Pad G5 to a multiple of 8 rows (512 B) so every 512 B block in G6/G7 is 512 B-aligned,
    // enabling `(base_byte | flip_byte) ^ slot_byte` indexing without carries.
    pub(super) const G6_OFF: usize = (G5_OFF + REV8_PAIRS * 4).next_multiple_of(8); // 26..28: KLEIN8_ORBITS * 8
    pub(super) const G7_OFF: usize = G6_OFF + KLEIN8_ORBITS * 8; // 28..32: REV7_PAIRS * 8
    pub(super) const TOTAL_ROWS: usize = G7_OFF + REV7_PAIRS * 8;

    /// Byte offsets of each group's start inside `weights` (each row = 64 B).
    pub(super) const G0_BYTE: u32 = (G0_OFF * 64) as u32;
    pub(super) const G1_BYTE: u32 = (G1_OFF * 64) as u32;
    pub(super) const G2_BYTE: u32 = (G2_OFF * 64) as u32;
    pub(super) const G3_BYTE: u32 = (G3_OFF * 64) as u32;
    pub(super) const G4_BYTE: u32 = (G4_OFF * 64) as u32;
    pub(super) const G5_BYTE: u32 = (G5_OFF * 64) as u32;
    pub(super) const G6_BYTE: u32 = (G6_OFF * 64) as u32;
    pub(super) const G7_BYTE: u32 = (G7_OFF * 64) as u32;

    /// Per-pattern, per-view byte offset within its 512 B (or 256 B for G5) orbit block.
    ///
    /// Combined with `base_off[p]` via XOR:
    /// `row_byte_off = base_off[p] ^ VIEW_SLOT_BYTES[p][v]`.
    pub(super) const VIEW_SLOT_BYTES: [[u16; 8]; 32] = {
        const fn slots(s: [u16; 8]) -> [u16; 8] {
            [
                s[0] * 64,
                s[1] * 64,
                s[2] * 64,
                s[3] * 64,
                s[4] * 64,
                s[5] * 64,
                s[6] * 64,
                s[7] * 64,
            ]
        }
        [
            // G0: 0..4 (same=0..4, flip=4..8)
            slots([0, 3, 5, 6, 1, 4, 2, 7]),
            slots([1, 2, 4, 7, 0, 5, 3, 6]),
            slots([2, 4, 7, 1, 6, 3, 0, 5]),
            slots([3, 5, 6, 0, 7, 2, 1, 4]),
            // G1: 4..12
            slots([0, 6, 3, 5, 2, 1, 4, 7]),
            slots([1, 7, 2, 4, 3, 0, 5, 6]),
            slots([2, 4, 1, 7, 0, 3, 6, 5]),
            slots([3, 5, 0, 6, 1, 2, 7, 4]),
            slots([4, 1, 7, 2, 5, 6, 0, 3]),
            slots([5, 0, 6, 3, 4, 7, 1, 2]),
            slots([6, 3, 5, 0, 7, 4, 2, 1]),
            slots([7, 2, 4, 1, 6, 5, 3, 0]),
            // G2: 12..16 (same=0..4, flip=4..8)
            slots([0, 5, 3, 6, 2, 1, 4, 7]),
            slots([1, 7, 2, 4, 3, 0, 6, 5]),
            slots([2, 4, 1, 7, 0, 3, 5, 6]),
            slots([3, 6, 0, 5, 1, 2, 7, 4]),
            // G3: 16..20
            slots([0, 5, 3, 6, 2, 1, 4, 7]),
            slots([1, 7, 2, 4, 3, 0, 6, 5]),
            slots([2, 4, 1, 7, 0, 3, 5, 6]),
            slots([3, 6, 0, 5, 1, 2, 7, 4]),
            // G4: 20..24
            slots([0, 3, 5, 6, 1, 4, 2, 7]),
            slots([1, 2, 4, 7, 0, 5, 3, 6]),
            slots([2, 4, 7, 1, 6, 3, 0, 5]),
            slots([3, 5, 6, 0, 7, 2, 1, 4]),
            // G5: 24..26 (same=0..2, flip=2..4)
            slots([0, 1, 2, 3, 3, 1, 0, 2]),
            slots([1, 2, 3, 0, 2, 0, 3, 1]),
            // G6: 26..28 (I=0..2, H=2..4, V=4..6, R=6..8)
            slots([0, 5, 6, 3, 4, 2, 1, 7]),
            slots([1, 2, 7, 4, 3, 5, 0, 6]),
            // G7: 28..32 (same=0..4, flip=4..8)
            slots([0, 3, 5, 6, 7, 2, 1, 4]),
            slots([1, 2, 4, 7, 6, 3, 0, 5]),
            slots([2, 4, 7, 1, 5, 0, 6, 3]),
            slots([3, 5, 6, 0, 4, 1, 7, 2]),
        ]
    };

    /// Resolves the 32 orbit-block base byte offsets (with canonical flip/sub-orbit bits
    /// folded into the low bits so `base_off[p] ^ VIEW_SLOT_BYTES[p][v]` yields view `v`).
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    #[inline(always)]
    pub(super) unsafe fn compute_base_offsets_unchecked(
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
    ) -> Align64<[u32; 32]> {
        unsafe {
            let mut base_off = Align64([0u32; 32]);
            for p in 0..4 {
                let e = u32::from(
                    *canon
                        .rev_10_edge2x
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G0_BYTE + (e << 8);
            }
            for p in 4..12 {
                base_off.0[p] = G1_BYTE + (u32::from(pattern_feature[p]) << 9);
            }
            for p in 12..16 {
                let e = u32::from(
                    *canon
                        .transpose_3x3
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G2_BYTE + (e << 8);
            }
            for p in 16..20 {
                let e = u32::from(
                    *canon
                        .transpose_3x3
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G3_BYTE + (e << 8);
            }
            for p in 20..24 {
                let e = u32::from(
                    *canon
                        .flip_h_2x4
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G4_BYTE + (e << 8);
            }
            for p in 24..26 {
                let e = u32::from(*canon.rev_8.get_unchecked(usize::from(pattern_feature[p])));
                base_off.0[p] = G5_BYTE + (e << 7);
            }
            for p in 26..28 {
                let e = u32::from(
                    *canon
                        .klein_2x4
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G6_BYTE + (e << 7);
            }
            for p in 28..32 {
                let e = u32::from(*canon.rev_7.get_unchecked(usize::from(pattern_feature[p])));
                base_off.0[p] = G7_BYTE + (e << 8);
            }
            base_off
        }
    }
}

/// Canonical D4-orbit-grouped interleaved 32+32-unit sparse feature transformer table
/// (`[shared[g]: 32 B, phased[g]: 32 B]`, 64 B/row = 1 cache line / 1 ZMM).
///
/// Each D4 pattern orbit packs all 8 symmetry views into a single contiguous 512-byte
/// block (256 bytes for the self-symmetric diagonals `24..26`), cutting random memory
/// lookups per evaluation from 256 to 32 while keeping the table size at ~59.9 MB/phase.
pub(crate) struct CompactD4PairTable {
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    shared_biases: Align64<[i16; Self::UNITS]>,
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    phased_biases: Align64<[i16; Self::UNITS]>,
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    pair_biases_avx512: Align64<[i16; Self::ROW_WIDTH]>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    shared_biases_simd: Align64<[i16; Self::UNITS]>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    phased_biases_simd: Align64<[i16; Self::UNITS]>,
    weights: AlignedBuffer<i8>,
}

impl CompactD4PairTable {
    /// Output channels per view for each of `shared` and `phased` (32 bytes = 1 YMM).
    pub(crate) const UNITS: usize = 32;
    /// Interleaved row width in bytes (`shared` 32 B + `phased` 32 B = 64 B = 1 cache line / 1 ZMM).
    const ROW_WIDTH: usize = Self::UNITS * 2;

    /// Loads one `shared` table followed by `N` `phased` tables from `reader`,
    /// packing `[shared[g], phased[phase][g]]` into D4-orbit-grouped contiguous blocks per phase.
    pub(crate) fn load_phases<const N: usize>(
        reader: &mut NrwReader<'_>,
    ) -> io::Result<Box<[Self; N]>> {
        let mut shared_biases = Align64([0i16; Self::UNITS]);
        reader.read_rice_i16(&mut shared_biases.0)?;

        let mut shared_weights = vec![0i8; INPUT_FEATURE_DIMS * Self::UNITS];
        reader.read_rice_i8(&mut shared_weights)?;

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "avx512bw")
        ))]
        let shared_biases_simd = permute_biases_for_x86(&shared_biases);

        let remaps = D4DigitRemaps::build();
        let mut phased_weights = vec![0i8; INPUT_FEATURE_DIMS * Self::UNITS];
        let mut tables = Vec::with_capacity(N);

        for _ in 0..N {
            let mut phased_biases = Align64([0i16; Self::UNITS]);
            reader.read_rice_i16(&mut phased_biases.0)?;
            reader.read_rice_i8(&mut phased_weights)?;

            let mut weights =
                AlignedBuffer::<i8>::from_elem(0, pair_layout::TOTAL_ROWS * Self::ROW_WIDTH);
            Self::pack_orbit_weights(
                &remaps,
                &shared_weights,
                &phased_weights,
                weights.as_mut_slice(),
            );

            #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
            let pair_biases_avx512 = {
                let mut combined = Align64([0i16; Self::ROW_WIDTH]);
                combined.0[..Self::UNITS].copy_from_slice(&shared_biases.0);
                combined.0[Self::UNITS..].copy_from_slice(&phased_biases.0);
                permute_biases_for_x86(&combined)
            };

            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "avx512bw")
            ))]
            let phased_biases_simd = permute_biases_for_x86(&phased_biases);

            tables.push(Self {
                #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
                shared_biases,
                #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
                phased_biases,
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
                pair_biases_avx512,
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    not(target_feature = "avx512bw")
                ))]
                shared_biases_simd,
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    not(target_feature = "avx512bw")
                ))]
                phased_biases_simd,
                weights,
            });
        }

        let Ok(tables) = Box::try_from(tables) else {
            unreachable!()
        };
        Ok(tables)
    }

    fn pack_orbit_weights(
        remaps: &D4DigitRemaps,
        shared_weights: &[i8],
        phased_weights: &[i8],
        dst: &mut [i8],
    ) {
        let write_row = |dst: &mut [i8], dst_row: usize, pat: usize, val: usize| {
            let src_start = (PATTERN_FEATURE_OFFSETS[pat] + val) * Self::UNITS;
            let dst_start = dst_row * Self::ROW_WIDTH;
            dst[dst_start..dst_start + Self::UNITS]
                .copy_from_slice(&shared_weights[src_start..src_start + Self::UNITS]);
            dst[dst_start + Self::UNITS..dst_start + Self::ROW_WIDTH]
                .copy_from_slice(&phased_weights[src_start..src_start + Self::UNITS]);
        };

        let pack_inv4 = |dst: &mut [i8], group_off: usize, base_pat: usize, remap: &[u32]| {
            let mut pair_id = 0usize;
            for (val, &alt_u32) in remap.iter().enumerate() {
                let alt = alt_u32 as usize;
                if val <= alt {
                    let row = group_off + pair_id * 8;
                    for k in 0..4 {
                        write_row(dst, row + k, base_pat + k, val);
                        write_row(dst, row + 4 + k, base_pat + k, alt);
                    }
                    pair_id += 1;
                }
            }
        };

        // G0: 0..4 (edge + 2X, 10-sq)
        pack_inv4(dst, pair_layout::G0_OFF, 0, &remaps.rev_10_edge2x);

        // G1: 4..12 (edge 2x5, 10-sq, identity digit map)
        for val in 0..POW3_10 {
            let row = pair_layout::G1_OFF + val * 8;
            for k in 0..8 {
                write_row(dst, row + k, 4 + k, val);
            }
        }

        // G2: 12..16 (corner 3x3, 9-sq) and G3: 16..20 (inner 3x3, 9-sq)
        pack_inv4(dst, pair_layout::G2_OFF, 12, &remaps.transpose_3x3);
        pack_inv4(dst, pair_layout::G3_OFF, 16, &remaps.transpose_3x3);

        // G4: 20..24 (inner 2x4, 8-sq)
        pack_inv4(dst, pair_layout::G4_OFF, 20, &remaps.flip_h_2x4);

        // G5: 24..26 (diagonals, 8-sq, 4 rows/block)
        {
            let mut pair_id = 0usize;
            for (val, &alt_u32) in remaps.rev_8.iter().enumerate() {
                let alt = alt_u32 as usize;
                if val <= alt {
                    let row = pair_layout::G5_OFF + pair_id * 4;
                    write_row(dst, row, 24, val);
                    write_row(dst, row + 1, 25, val);
                    write_row(dst, row + 2, 24, alt);
                    write_row(dst, row + 3, 25, alt);
                    pair_id += 1;
                }
            }
        }

        // G6: 26..28 (center 2x4, 8-sq, Klein-4 orbits)
        {
            let mut visited = vec![false; POW3_8];
            let mut orbit_id = 0usize;
            for val in 0..POW3_8 {
                if visited[val] {
                    continue;
                }
                let g = [
                    val,
                    remaps.flip_h_2x4[val] as usize,
                    remaps.flip_v_2x4[val] as usize,
                    remaps.rev_8[val] as usize,
                ];
                let row = pair_layout::G6_OFF + orbit_id * 8;
                for (sub, &v) in g.iter().enumerate() {
                    visited[v] = true;
                    write_row(dst, row + sub * 2, 26, v);
                    write_row(dst, row + sub * 2 + 1, 27, v);
                }
                orbit_id += 1;
            }
        }

        // G7: 28..32 (adjacent diagonals, 7-sq)
        pack_inv4(dst, pair_layout::G7_OFF, 28, &remaps.rev_7);
    }

    /// Evaluates `(shared, phased)` into `output[0..32]` and `output[32..64]`.
    #[cfg(any(
        test,
        not(any(
            all(
                target_arch = "x86_64",
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vnni"
            ),
            all(target_arch = "aarch64", target_feature = "neon")
        ))
    ))]
    #[inline(always)]
    pub(crate) fn forward(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::ROW_WIDTH]>,
    ) {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => {
                // SAFETY: `avx512bw` is statically enabled.
                unsafe { self.forward_avx512(canon, pattern_feature, output) };
            }
            all(target_arch = "x86_64", target_feature = "avx2") => {
                // SAFETY: `avx2` is statically enabled.
                unsafe { self.forward_avx2(canon, pattern_feature, output) };
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                // SAFETY: `neon` is statically enabled.
                unsafe { self.forward_neon(canon, pattern_feature, output) };
            }
            _ => {
                self.forward_scalar(canon, pattern_feature, output);
            }
        }
    }

    /// Scalar fallback evaluating `(shared, phased)` into `output[0..32]` and `output[32..64]`.
    #[cfg(any(
        test,
        not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon")
        ))
    ))]
    pub(crate) fn forward_scalar(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::ROW_WIDTH]>,
    ) {
        let mut base_off = [0u32; 32];
        for p in 0..4 {
            base_off[p] = pair_layout::G0_BYTE
                + (u32::from(canon.rev_10_edge2x[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 4..12 {
            base_off[p] = pair_layout::G1_BYTE + (u32::from(pattern_feature[p]) << 9);
        }
        for p in 12..16 {
            base_off[p] = pair_layout::G2_BYTE
                + (u32::from(canon.transpose_3x3[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 16..20 {
            base_off[p] = pair_layout::G3_BYTE
                + (u32::from(canon.transpose_3x3[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 20..24 {
            base_off[p] = pair_layout::G4_BYTE
                + (u32::from(canon.flip_h_2x4[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 24..26 {
            base_off[p] = pair_layout::G5_BYTE
                + (u32::from(canon.rev_8[usize::from(pattern_feature[p])]) << 7);
        }
        for p in 26..28 {
            base_off[p] = pair_layout::G6_BYTE
                + (u32::from(canon.klein_2x4[usize::from(pattern_feature[p])]) << 7);
        }
        for p in 28..32 {
            base_off[p] = pair_layout::G7_BYTE
                + (u32::from(canon.rev_7[usize::from(pattern_feature[p])]) << 8);
        }

        let mut shared_acc = [[0i16; Self::UNITS]; NUM_D4_VIEWS];
        let mut phased_acc = [[0i16; Self::UNITS]; NUM_D4_VIEWS];
        shared_acc.fill(self.shared_biases.0);
        phased_acc.fill(self.phased_biases.0);

        let weights = self.weights.as_slice();
        for (&b, slots) in base_off.iter().zip(&pair_layout::VIEW_SLOT_BYTES) {
            for v in 0..NUM_D4_VIEWS {
                let off = (b ^ u32::from(slots[v])) as usize;
                let shared_row = &weights[off..off + Self::UNITS];
                let phased_row = &weights[off + Self::UNITS..off + Self::ROW_WIDTH];
                for (sum, &w) in shared_acc[v].iter_mut().zip(shared_row) {
                    *sum = sum.wrapping_add(i16::from(w));
                }
                for (sum, &w) in phased_acc[v].iter_mut().zip(phased_row) {
                    *sum = sum.wrapping_add(i16::from(w));
                }
            }
        }

        for u in 0..Self::UNITS {
            let mut shared_pooled = 0u32;
            let mut phased_pooled = 0u32;
            for v in 0..NUM_D4_VIEWS {
                let sc = shared_acc[v][u].clamp(0, ACTIVATION_MAX) as u32;
                let pc = phased_acc[v][u].clamp(0, ACTIVATION_MAX) as u32;
                shared_pooled += (sc * sc + 4) >> 3;
                phased_pooled += (pc * pc + 4) >> 3;
            }
            output.0[u].write((((shared_pooled + 64) >> 7).min(255)) as u8);
            output.0[Self::UNITS + u].write((((phased_pooled + 64) >> 7).min(255)) as u8);
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        any(
            test,
            not(all(target_feature = "avx512vl", target_feature = "avx512vnni"))
        )
    ))]
    #[target_feature(enable = "avx512bw")]
    pub(crate) unsafe fn forward_avx512(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::ROW_WIDTH]>,
    ) {
        // SAFETY: `avx512bw` is enabled by this function's `target_feature` attribute.
        unsafe { self.forward_avx512_inline(canon, pattern_feature, output) }
    }

    /// Fused two-pass AVX-512 forward pass over D4-orbit-grouped 512 B blocks,
    /// using a compact 16-iteration loop and 8 ZMM accumulators so the entire
    /// kernel stays inside the Op Cache with zero stack spills.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `avx512bw` enabled and `pattern_feature` must
    /// contain valid in-range pattern feature values.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(crate) unsafe fn forward_avx512_inline(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::ROW_WIDTH]>,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let base_off = pair_layout::compute_base_offsets_unchecked(canon, pattern_feature);

            let w_ptr = self.weights.as_ptr();
            let b_ptr = self.pair_biases_avx512.as_ptr().cast::<__m512i>();
            let b_lo = _mm512_load_si512(b_ptr);
            let b_hi = _mm512_load_si512(b_ptr.add(1));
            let ones = _mm512_set1_epi8(1);
            let zero = _mm512_setzero_si512();
            let max_v = _mm512_set1_epi16(ACTIVATION_MAX);
            let round4 = _mm512_set1_epi16(4);
            let round64 = _mm512_set1_epi16(64);

            macro_rules! sq_shr3 {
                ($acc:expr) => {{
                    let c = _mm512_min_epi16(_mm512_max_epi16($acc, zero), max_v);
                    _mm512_srli_epi16::<3>(_mm512_add_epi16(_mm512_mullo_epi16(c, c), round4))
                }};
            }

            macro_rules! accum_view {
                ($b0:expr, $b1:expr, $s0:expr, $s1:expr, $v:expr, $lo:ident, $hi:ident) => {{
                    let a = _mm512_load_si512(
                        w_ptr
                            .add(($b0 ^ u32::from($s0[$v])) as usize)
                            .cast::<__m512i>(),
                    );
                    let b = _mm512_load_si512(
                        w_ptr
                            .add(($b1 ^ u32::from($s1[$v])) as usize)
                            .cast::<__m512i>(),
                    );
                    $lo = _mm512_add_epi16(
                        $lo,
                        _mm512_maddubs_epi16(ones, _mm512_unpacklo_epi8(a, b)),
                    );
                    $hi = _mm512_add_epi16(
                        $hi,
                        _mm512_maddubs_epi16(ones, _mm512_unpackhi_epi8(a, b)),
                    );
                }};
            }

            // Pass 1: views 0..4 (8 ZMM accumulators, zero spills).
            // Split the loop at pair 7 to avoid an inner branch while prefetching 1 line per
            // cold 10-square / 9-square 512 B block (pairs 0..10); the remaining lines are
            // pulled by the L2 spatial/stream prefetcher.
            let (sum_lo0, sum_hi0) = {
                let (mut lo0, mut hi0) = (b_lo, b_hi);
                let (mut lo1, mut hi1) = (b_lo, b_hi);
                let (mut lo2, mut hi2) = (b_lo, b_hi);
                let (mut lo3, mut hi3) = (b_lo, b_hi);

                for prime in 0..6 {
                    let b = *base_off.0.get_unchecked(prime);
                    _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b as usize));
                }

                for pair in 0..7 {
                    let nb0 = *base_off.0.get_unchecked((pair + 3) * 2);
                    let nb1 = *base_off.0.get_unchecked((pair + 3) * 2 + 1);
                    _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(nb0 as usize));
                    _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(nb1 as usize));
                    let b0 = *base_off.0.get_unchecked(pair * 2);
                    let b1 = *base_off.0.get_unchecked(pair * 2 + 1);
                    let s0 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2);
                    let s1 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2 + 1);
                    accum_view!(b0, b1, s0, s1, 0, lo0, hi0);
                    accum_view!(b0, b1, s0, s1, 1, lo1, hi1);
                    accum_view!(b0, b1, s0, s1, 2, lo2, hi2);
                    accum_view!(b0, b1, s0, s1, 3, lo3, hi3);
                }

                for pair in 7..16 {
                    let b0 = *base_off.0.get_unchecked(pair * 2);
                    let b1 = *base_off.0.get_unchecked(pair * 2 + 1);
                    let s0 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2);
                    let s1 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2 + 1);
                    accum_view!(b0, b1, s0, s1, 0, lo0, hi0);
                    accum_view!(b0, b1, s0, s1, 1, lo1, hi1);
                    accum_view!(b0, b1, s0, s1, 2, lo2, hi2);
                    accum_view!(b0, b1, s0, s1, 3, lo3, hi3);
                }

                (
                    _mm512_add_epi16(
                        _mm512_add_epi16(sq_shr3!(lo0), sq_shr3!(lo1)),
                        _mm512_add_epi16(sq_shr3!(lo2), sq_shr3!(lo3)),
                    ),
                    _mm512_add_epi16(
                        _mm512_add_epi16(sq_shr3!(hi0), sq_shr3!(hi1)),
                        _mm512_add_epi16(sq_shr3!(hi2), sq_shr3!(hi3)),
                    ),
                )
            };

            // Pass 2: views 4..8 (all 32 blocks are warm from Pass 1; zero prefetches).
            let (sum_lo1, sum_hi1) = {
                let (mut lo4, mut hi4) = (b_lo, b_hi);
                let (mut lo5, mut hi5) = (b_lo, b_hi);
                let (mut lo6, mut hi6) = (b_lo, b_hi);
                let (mut lo7, mut hi7) = (b_lo, b_hi);

                for pair in 0..16 {
                    let b0 = *base_off.0.get_unchecked(pair * 2);
                    let b1 = *base_off.0.get_unchecked(pair * 2 + 1);
                    let s0 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2);
                    let s1 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2 + 1);
                    accum_view!(b0, b1, s0, s1, 4, lo4, hi4);
                    accum_view!(b0, b1, s0, s1, 5, lo5, hi5);
                    accum_view!(b0, b1, s0, s1, 6, lo6, hi6);
                    accum_view!(b0, b1, s0, s1, 7, lo7, hi7);
                }

                (
                    _mm512_add_epi16(
                        _mm512_add_epi16(sq_shr3!(lo4), sq_shr3!(lo5)),
                        _mm512_add_epi16(sq_shr3!(lo6), sq_shr3!(lo7)),
                    ),
                    _mm512_add_epi16(
                        _mm512_add_epi16(sq_shr3!(hi4), sq_shr3!(hi5)),
                        _mm512_add_epi16(sq_shr3!(hi6), sq_shr3!(hi7)),
                    ),
                )
            };

            let packed = _mm512_packus_epi16(
                _mm512_srli_epi16::<7>(_mm512_add_epi16(
                    _mm512_add_epi16(sum_lo0, sum_lo1),
                    round64,
                )),
                _mm512_srli_epi16::<7>(_mm512_add_epi16(
                    _mm512_add_epi16(sum_hi0, sum_hi1),
                    round64,
                )),
            );
            _mm512_store_si512(output.0.as_mut_ptr().cast::<__m512i>(), packed);
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn forward_avx2(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::ROW_WIDTH]>,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            // Compute the 32 orbit-block offsets once; each 64 B row stores [shared (32 B), phased (32 B)]
            // in the same cache line, so `phased` hits L1D on the second half without prefetching.
            let base_off = pair_layout::compute_base_offsets_unchecked(canon, pattern_feature);
            let out_ptr = output.0.as_mut_ptr().cast::<__m256i>();
            self.forward_avx2_half::<true>(&base_off, &self.shared_biases_simd, 0, out_ptr);
            self.forward_avx2_half::<false>(
                &base_off,
                &self.phased_biases_simd,
                Self::UNITS,
                out_ptr.add(1),
            );
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[inline(always)]
    unsafe fn forward_avx2_half<const PREFETCH: bool>(
        &self,
        base_off: &Align64<[u32; 32]>,
        biases_simd: &Align64<[i16; Self::UNITS]>,
        half_byte_off: usize,
        out_ptr: *mut std::arch::x86_64::__m256i,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let w_ptr = self.weights.as_ptr().add(half_byte_off);
            let bias_ptr = biases_simd.as_ptr().cast::<__m256i>();
            let b_lo = _mm256_load_si256(bias_ptr);
            let b_hi = _mm256_load_si256(bias_ptr.add(1));
            let ones = _mm256_set1_epi8(1);
            let zero = _mm256_setzero_si256();
            let max_v = _mm256_set1_epi16(ACTIVATION_MAX);
            let round4 = _mm256_set1_epi16(4);
            let round64 = _mm256_set1_epi16(64);

            macro_rules! sq_shr3 {
                ($acc:expr) => {{
                    let c = _mm256_min_epi16(_mm256_max_epi16($acc, zero), max_v);
                    _mm256_srli_epi16::<3>(_mm256_add_epi16(_mm256_mullo_epi16(c, c), round4))
                }};
            }

            macro_rules! accum_view {
                ($b0:expr, $b1:expr, $s0:expr, $s1:expr, $v:expr, $lo:ident, $hi:ident) => {{
                    let a = _mm256_load_si256(
                        w_ptr
                            .add(($b0 ^ u32::from($s0[$v])) as usize)
                            .cast::<__m256i>(),
                    );
                    let b = _mm256_load_si256(
                        w_ptr
                            .add(($b1 ^ u32::from($s1[$v])) as usize)
                            .cast::<__m256i>(),
                    );
                    $lo = _mm256_add_epi16(
                        $lo,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a, b)),
                    );
                    $hi = _mm256_add_epi16(
                        $hi,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a, b)),
                    );
                }};
            }

            // Pass 1: views 0..4 (8 YMM accumulators, zero spills).
            let (sum_lo0, sum_hi0) = {
                let (mut lo0, mut hi0) = (b_lo, b_hi);
                let (mut lo1, mut hi1) = (b_lo, b_hi);
                let (mut lo2, mut hi2) = (b_lo, b_hi);
                let (mut lo3, mut hi3) = (b_lo, b_hi);

                if PREFETCH {
                    for prime in 0..6 {
                        let b = *base_off.0.get_unchecked(prime);
                        _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b as usize));
                    }
                    for pair in 0..7 {
                        let nb0 = *base_off.0.get_unchecked((pair + 3) * 2);
                        let nb1 = *base_off.0.get_unchecked((pair + 3) * 2 + 1);
                        _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(nb0 as usize));
                        _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(nb1 as usize));
                        let b0 = *base_off.0.get_unchecked(pair * 2);
                        let b1 = *base_off.0.get_unchecked(pair * 2 + 1);
                        let s0 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2);
                        let s1 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2 + 1);
                        accum_view!(b0, b1, s0, s1, 0, lo0, hi0);
                        accum_view!(b0, b1, s0, s1, 1, lo1, hi1);
                        accum_view!(b0, b1, s0, s1, 2, lo2, hi2);
                        accum_view!(b0, b1, s0, s1, 3, lo3, hi3);
                    }
                    for pair in 7..16 {
                        let b0 = *base_off.0.get_unchecked(pair * 2);
                        let b1 = *base_off.0.get_unchecked(pair * 2 + 1);
                        let s0 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2);
                        let s1 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2 + 1);
                        accum_view!(b0, b1, s0, s1, 0, lo0, hi0);
                        accum_view!(b0, b1, s0, s1, 1, lo1, hi1);
                        accum_view!(b0, b1, s0, s1, 2, lo2, hi2);
                        accum_view!(b0, b1, s0, s1, 3, lo3, hi3);
                    }
                } else {
                    for pair in 0..16 {
                        let b0 = *base_off.0.get_unchecked(pair * 2);
                        let b1 = *base_off.0.get_unchecked(pair * 2 + 1);
                        let s0 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2);
                        let s1 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2 + 1);
                        accum_view!(b0, b1, s0, s1, 0, lo0, hi0);
                        accum_view!(b0, b1, s0, s1, 1, lo1, hi1);
                        accum_view!(b0, b1, s0, s1, 2, lo2, hi2);
                        accum_view!(b0, b1, s0, s1, 3, lo3, hi3);
                    }
                }

                (
                    _mm256_add_epi16(
                        _mm256_add_epi16(sq_shr3!(lo0), sq_shr3!(lo1)),
                        _mm256_add_epi16(sq_shr3!(lo2), sq_shr3!(lo3)),
                    ),
                    _mm256_add_epi16(
                        _mm256_add_epi16(sq_shr3!(hi0), sq_shr3!(hi1)),
                        _mm256_add_epi16(sq_shr3!(hi2), sq_shr3!(hi3)),
                    ),
                )
            };

            // Pass 2: views 4..8.
            let (sum_lo1, sum_hi1) = {
                let (mut lo4, mut hi4) = (b_lo, b_hi);
                let (mut lo5, mut hi5) = (b_lo, b_hi);
                let (mut lo6, mut hi6) = (b_lo, b_hi);
                let (mut lo7, mut hi7) = (b_lo, b_hi);

                for pair in 0..16 {
                    let b0 = *base_off.0.get_unchecked(pair * 2);
                    let b1 = *base_off.0.get_unchecked(pair * 2 + 1);
                    let s0 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2);
                    let s1 = pair_layout::VIEW_SLOT_BYTES.get_unchecked(pair * 2 + 1);
                    accum_view!(b0, b1, s0, s1, 4, lo4, hi4);
                    accum_view!(b0, b1, s0, s1, 5, lo5, hi5);
                    accum_view!(b0, b1, s0, s1, 6, lo6, hi6);
                    accum_view!(b0, b1, s0, s1, 7, lo7, hi7);
                }

                (
                    _mm256_add_epi16(
                        _mm256_add_epi16(sq_shr3!(lo4), sq_shr3!(lo5)),
                        _mm256_add_epi16(sq_shr3!(lo6), sq_shr3!(lo7)),
                    ),
                    _mm256_add_epi16(
                        _mm256_add_epi16(sq_shr3!(hi4), sq_shr3!(hi5)),
                        _mm256_add_epi16(sq_shr3!(hi6), sq_shr3!(hi7)),
                    ),
                )
            };

            let packed = _mm256_packus_epi16(
                _mm256_srli_epi16::<7>(_mm256_add_epi16(
                    _mm256_add_epi16(sum_lo0, sum_lo1),
                    round64,
                )),
                _mm256_srli_epi16::<7>(_mm256_add_epi16(
                    _mm256_add_epi16(sum_hi0, sum_hi1),
                    round64,
                )),
            );
            _mm256_store_si256(out_ptr, packed);
        }
    }

    /// ARM NEON forward pass over D4-orbit-grouped 512 B blocks, returning all
    /// 64 pooled `u8` activations (`[shared[0..16], shared[16..32], phased[0..16], phased[16..32]]`)
    /// directly in four NEON registers so `Network::evaluate` can feed L1 without
    /// a stack round-trip.
    ///
    /// Runs four compact 2-view passes accumulating both `shared` and `phased` from each
    /// 64-byte row in one visit (16 `int16x8_t` accumulators + 8 `uint16x8_t` pooled
    /// sums, zero stack spills).
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(crate) unsafe fn forward_neon_regs(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
    ) -> [std::arch::aarch64::uint8x16_t; 4] {
        use std::arch::aarch64::*;
        use std::hint::{Locality, prefetch_read};

        const VIEW_PAIR_SLOTS_U64: [[u64; 16]; 4] = {
            let mut out = [[0u64; 16]; 4];
            let mut pass = 0;
            while pass < 4 {
                let va = pass * 2;
                let vb = va + 1;
                let mut pair = 0;
                while pair < 16 {
                    let s0a = pair_layout::VIEW_SLOT_BYTES[pair * 2][va] as u64;
                    let s0b = pair_layout::VIEW_SLOT_BYTES[pair * 2][vb] as u64;
                    let s1a = pair_layout::VIEW_SLOT_BYTES[pair * 2 + 1][va] as u64;
                    let s1b = pair_layout::VIEW_SLOT_BYTES[pair * 2 + 1][vb] as u64;
                    out[pass][pair] = s0a | (s0b << 16) | (s1a << 32) | (s1b << 48);
                    pair += 1;
                }
                pass += 1;
            }
            out
        };

        unsafe {
            let base_off = pair_layout::compute_base_offsets_unchecked(canon, pattern_feature);
            let w_ptr = self.weights.as_ptr();
            let shared_bias_ptr = self.shared_biases.as_ptr();
            let phased_bias_ptr = self.phased_biases.as_ptr();

            macro_rules! accum_row64 {
                ($row_ptr:expr, $s_acc:ident, $p_acc:ident) => {{
                    let p = $row_ptr;
                    let s_lo = vld1q_s8(p);
                    let s_hi = vld1q_s8(p.add(16));
                    $s_acc.0 = vaddw_s8($s_acc.0, vget_low_s8(s_lo));
                    $s_acc.1 = vaddw_high_s8($s_acc.1, s_lo);
                    $s_acc.2 = vaddw_s8($s_acc.2, vget_low_s8(s_hi));
                    $s_acc.3 = vaddw_high_s8($s_acc.3, s_hi);

                    let p_lo = vld1q_s8(p.add(32));
                    let p_hi = vld1q_s8(p.add(48));
                    $p_acc.0 = vaddw_s8($p_acc.0, vget_low_s8(p_lo));
                    $p_acc.1 = vaddw_high_s8($p_acc.1, p_lo);
                    $p_acc.2 = vaddw_s8($p_acc.2, vget_low_s8(p_hi));
                    $p_acc.3 = vaddw_high_s8($p_acc.3, p_hi);
                }};
            }

            macro_rules! accum_pair {
                ($pair:expr, $slots_table:expr, $s_va:ident, $p_va:ident, $s_vb:ident, $p_vb:ident) => {{
                    let idx = $pair * 2;
                    let b0 = *base_off.0.get_unchecked(idx);
                    let b1 = *base_off.0.get_unchecked(idx + 1);
                    let packed = *$slots_table.get_unchecked($pair);
                    let r0a = w_ptr.add((b0 ^ (packed as u32 & 0xffff)) as usize);
                    let r0b = w_ptr.add((b0 ^ ((packed >> 16) as u32 & 0xffff)) as usize);
                    accum_row64!(r0a, $s_va, $p_va);
                    accum_row64!(r0b, $s_vb, $p_vb);
                    let r1a = w_ptr.add((b1 ^ ((packed >> 32) as u32 & 0xffff)) as usize);
                    let r1b = w_ptr.add((b1 ^ ((packed >> 48) as u32)) as usize);
                    accum_row64!(r1a, $s_va, $p_va);
                    accum_row64!(r1b, $s_vb, $p_vb);
                }};
            }

            macro_rules! sq_shr3_init {
                ($v:expr) => {{
                    let c01 = vqmovun_high_s16(vqmovun_s16($v.0), $v.1);
                    let c23 = vqmovun_high_s16(vqmovun_s16($v.2), $v.3);
                    (
                        vrshrq_n_u16::<3>(vmull_u8(vget_low_u8(c01), vget_low_u8(c01))),
                        vrshrq_n_u16::<3>(vmull_high_u8(c01, c01)),
                        vrshrq_n_u16::<3>(vmull_u8(vget_low_u8(c23), vget_low_u8(c23))),
                        vrshrq_n_u16::<3>(vmull_high_u8(c23, c23)),
                    )
                }};
            }

            macro_rules! sq_shr3_accum {
                ($s:ident, $v:expr) => {{
                    let c01 = vqmovun_high_s16(vqmovun_s16($v.0), $v.1);
                    let c23 = vqmovun_high_s16(vqmovun_s16($v.2), $v.3);
                    $s.0 = vrsraq_n_u16::<3>($s.0, vmull_u8(vget_low_u8(c01), vget_low_u8(c01)));
                    $s.1 = vrsraq_n_u16::<3>($s.1, vmull_high_u8(c01, c01));
                    $s.2 = vrsraq_n_u16::<3>($s.2, vmull_u8(vget_low_u8(c23), vget_low_u8(c23)));
                    $s.3 = vrsraq_n_u16::<3>($s.3, vmull_high_u8(c23, c23));
                }};
            }

            // Pass 0: views (0, 1). Prefetch 1 line per cold 10-square / 9-square 512 B block
            // (pairs 0..10); the remaining lines are pulled by the L2 spatial/stream prefetcher.
            let (mut sum_shared, mut sum_phased) = {
                let sb0 = vld1q_s16(shared_bias_ptr);
                let sb1 = vld1q_s16(shared_bias_ptr.add(8));
                let sb2 = vld1q_s16(shared_bias_ptr.add(16));
                let sb3 = vld1q_s16(shared_bias_ptr.add(24));
                let mut s_va = (sb0, sb1, sb2, sb3);
                let mut s_vb = (sb0, sb1, sb2, sb3);

                let pb0 = vld1q_s16(phased_bias_ptr);
                let pb1 = vld1q_s16(phased_bias_ptr.add(8));
                let pb2 = vld1q_s16(phased_bias_ptr.add(16));
                let pb3 = vld1q_s16(phased_bias_ptr.add(24));
                let mut p_va = (pb0, pb1, pb2, pb3);
                let mut p_vb = (pb0, pb1, pb2, pb3);

                let slots_table = &VIEW_PAIR_SLOTS_U64[0];
                for prime in 0..6 {
                    let b = *base_off.0.get_unchecked(prime);
                    prefetch_read(w_ptr.add(b as usize), Locality::L1);
                }
                for pair in 0..7 {
                    let nb0 = *base_off.0.get_unchecked((pair + 3) * 2);
                    let nb1 = *base_off.0.get_unchecked((pair + 3) * 2 + 1);
                    prefetch_read(w_ptr.add(nb0 as usize), Locality::L1);
                    prefetch_read(w_ptr.add(nb1 as usize), Locality::L1);
                    accum_pair!(pair, slots_table, s_va, p_va, s_vb, p_vb);
                }
                for pair in 7..16 {
                    accum_pair!(pair, slots_table, s_va, p_va, s_vb, p_vb);
                }

                let mut ss = sq_shr3_init!(s_va);
                sq_shr3_accum!(ss, s_vb);
                let mut sp = sq_shr3_init!(p_va);
                sq_shr3_accum!(sp, p_vb);
                (ss, sp)
            };

            // Passes 1..4: views (2,3), (4,5), (6,7) kept in a runtime loop so LLVM
            // reduces each pass's 16 view accumulators immediately without spilling.
            let mut pass = 1usize;
            while pass < 4 {
                let sb0 = vld1q_s16(shared_bias_ptr);
                let sb1 = vld1q_s16(shared_bias_ptr.add(8));
                let sb2 = vld1q_s16(shared_bias_ptr.add(16));
                let sb3 = vld1q_s16(shared_bias_ptr.add(24));
                let mut s_va = (sb0, sb1, sb2, sb3);
                let mut s_vb = (sb0, sb1, sb2, sb3);

                let pb0 = vld1q_s16(phased_bias_ptr);
                let pb1 = vld1q_s16(phased_bias_ptr.add(8));
                let pb2 = vld1q_s16(phased_bias_ptr.add(16));
                let pb3 = vld1q_s16(phased_bias_ptr.add(24));
                let mut p_va = (pb0, pb1, pb2, pb3);
                let mut p_vb = (pb0, pb1, pb2, pb3);

                let slots_table = VIEW_PAIR_SLOTS_U64.get_unchecked(pass);
                for pair in 0..16 {
                    accum_pair!(pair, slots_table, s_va, p_va, s_vb, p_vb);
                }

                sq_shr3_accum!(sum_shared, s_va);
                sq_shr3_accum!(sum_shared, s_vb);
                sq_shr3_accum!(sum_phased, p_va);
                sq_shr3_accum!(sum_phased, p_vb);
                pass += 1;
            }

            [
                vqrshrn_high_n_u16::<7>(vqrshrn_n_u16::<7>(sum_shared.0), sum_shared.1),
                vqrshrn_high_n_u16::<7>(vqrshrn_n_u16::<7>(sum_shared.2), sum_shared.3),
                vqrshrn_high_n_u16::<7>(vqrshrn_n_u16::<7>(sum_phased.0), sum_phased.1),
                vqrshrn_high_n_u16::<7>(vqrshrn_n_u16::<7>(sum_phased.2), sum_phased.3),
            ]
        }
    }

    #[cfg(all(test, target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn forward_neon(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::ROW_WIDTH]>,
    ) {
        use std::arch::aarch64::*;

        unsafe {
            let [s0, s1, p0, p1] = self.forward_neon_regs(canon, pattern_feature);
            let out_ptr = output.0.as_mut_ptr().cast::<u8>();
            vst1q_u8(out_ptr, s0);
            vst1q_u8(out_ptr.add(16), s1);
            vst1q_u8(out_ptr.add(32), p0);
            vst1q_u8(out_ptr.add(48), p1);
        }
    }
}

// ============================================================================
// Small network: D4-orbit-grouped r^2-paired 16-unit table (~22.5 MB/phase)
// ============================================================================

/// Slot offsets (in 32-byte = 2-view YMM units) of each orbit group in
/// [`OrbitD4SmallTable::weights`].
mod small_layout {
    use super::*;

    pub(super) const G0_SLOT: usize = 0; // 0..4: POW3_10 * 4 slots (128 B/val)
    pub(super) const G1_SLOT: usize = G0_SLOT + POW3_10 * 4; // 4..12: POW3_10 * 4 slots
    pub(super) const G2_SLOT: usize = G1_SLOT + POW3_10 * 4; // 12..16: TRANSPOSE_3X3_LEN * 4 slots
    pub(super) const G3_SLOT: usize = G2_SLOT + TRANSPOSE_3X3_LEN * 4; // 16..20: TRANSPOSE_3X3_LEN * 4 slots
    pub(super) const G4_SLOT: usize = G3_SLOT + TRANSPOSE_3X3_LEN * 4; // 20..24: POW3_8 * 4 slots
    pub(super) const G5_SLOT: usize = G4_SLOT + POW3_8 * 4; // 24..26: POW3_8 * 2 slots (64 B/val)
    pub(super) const G6_SLOT: usize = G5_SLOT + POW3_8 * 2; // 26..28: POW3_8 * 4 slots
    pub(super) const G7_SLOT: usize = G6_SLOT + POW3_8 * 4; // 28..32: REV_7_LEN * 4 slots
    pub(super) const TOTAL_SLOTS: usize = G7_SLOT + REV_7_LEN * 4;
    pub(super) const TOTAL_BYTES: usize = TOTAL_SLOTS * 32;

    /// Per-pattern group byte base offsets for SIMD `base_off` precomputation on AVX2.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    pub(super) const GROUP_BASES: Align64<[u32; 32]> = {
        const G0: u32 = (G0_SLOT * 32) as u32;
        const G1: u32 = (G1_SLOT * 32) as u32;
        const G2: u32 = (G2_SLOT * 32) as u32;
        const G3: u32 = (G3_SLOT * 32) as u32;
        const G4: u32 = (G4_SLOT * 32) as u32;
        const G5: u32 = (G5_SLOT * 32) as u32;
        const G6: u32 = (G6_SLOT * 32) as u32;
        const G7: u32 = (G7_SLOT * 32) as u32;
        Align64([
            G0, G0, G0, G0, G1, G1, G1, G1, G1, G1, G1, G1, G2, G2, G2, G2, G3, G3, G3, G3, G4, G4,
            G4, G4, G5, G5, G6, G6, G7, G7, G7, G7,
        ])
    };
}

/// D4-orbit-grouped `r^2`-paired 16-unit sparse feature transformer table for `NetworkSmall`.
///
/// Stores one 128-byte block per `(orbit, val)` (64 bytes for diagonals `24..26`),
/// pairing views `{v, r^2(v)}` into 32-byte slots (`[lo: 16 B, hi: 16 B]`). Because `r^2`
/// (180-degree rotation) lies in the center of D4, every pattern in an orbit maps each
/// 32-byte slot onto a fixed view pair with compile-time-known orientation (~22.5 MB/phase,
/// zero runtime lookup tables, natural `[0..16]` lane order on every target).
pub(crate) struct OrbitD4SmallTable {
    biases: Align64<[i16; Self::UNITS]>,
    /// Packed `r^2`-paired weights (`small_layout::TOTAL_BYTES` ≈ 22.53 MB).
    weights: AlignedBuffer<i8>,
}

impl OrbitD4SmallTable {
    pub(crate) const UNITS: usize = 16;

    /// Loads a compact single-view `(bias, weight)` pair from `reader` and packs it
    /// into D4-orbit-grouped `r^2`-paired 32-byte slots.
    pub(crate) fn load(reader: &mut NrwReader<'_>) -> io::Result<Self> {
        let mut biases = Align64([0i16; Self::UNITS]);
        reader.read_rice_i16(&mut biases.0)?;

        let mut compact = vec![0i8; INPUT_FEATURE_DIMS * Self::UNITS];
        reader.read_rice_i8(&mut compact)?;

        let remaps = D4DigitRemaps::build();
        let mut weights = AlignedBuffer::<i8>::from_elem(0, small_layout::TOTAL_BYTES);
        Self::pack_weights(&remaps, &compact, weights.as_mut_slice());

        Ok(Self { biases, weights })
    }

    fn pack_weights(remaps: &D4DigitRemaps, compact: &[i8], dst: &mut [i8]) {
        let write_slot = |dst: &mut [i8],
                          slot_idx: usize,
                          lo_pat: usize,
                          lo_val: usize,
                          hi_pat: usize,
                          hi_val: usize| {
            let dst_start = slot_idx * (Self::UNITS * 2);
            let lo_src = (PATTERN_FEATURE_OFFSETS[lo_pat] + lo_val) * Self::UNITS;
            let hi_src = (PATTERN_FEATURE_OFFSETS[hi_pat] + hi_val) * Self::UNITS;
            dst[dst_start..dst_start + Self::UNITS]
                .copy_from_slice(&compact[lo_src..lo_src + Self::UNITS]);
            dst[dst_start + Self::UNITS..dst_start + Self::UNITS * 2]
                .copy_from_slice(&compact[hi_src..hi_src + Self::UNITS]);
        };

        // G0: 0..4 — [0I,1R], [1I,0R], [2I,3R], [3I,2R]
        for (val, &rev) in remaps.rev_10_edge2x.iter().enumerate() {
            let rev = rev as usize;
            let s = small_layout::G0_SLOT + val * 4;
            write_slot(dst, s, 0, val, 1, rev);
            write_slot(dst, s + 1, 1, val, 0, rev);
            write_slot(dst, s + 2, 2, val, 3, rev);
            write_slot(dst, s + 3, 3, val, 2, rev);
        }

        // G1: 4..12 — [4I,7I], [5I,6I], [8I,11I], [9I,10I]
        for val in 0..POW3_10 {
            let s = small_layout::G1_SLOT + val * 4;
            write_slot(dst, s, 4, val, 7, val);
            write_slot(dst, s + 1, 5, val, 6, val);
            write_slot(dst, s + 2, 8, val, 11, val);
            write_slot(dst, s + 3, 9, val, 10, val);
        }

        // G2: 12..16 — [12I,15I], [13I,14I], [12T,15T], [13T,14T]
        // G3: 16..20 — [16I,19I], [17I,18I], [16T,19T], [17T,18T]
        for (val, &tr) in remaps.transpose_3x3.iter().enumerate() {
            let tr = tr as usize;
            let s2 = small_layout::G2_SLOT + val * 4;
            write_slot(dst, s2, 12, val, 15, val);
            write_slot(dst, s2 + 1, 13, val, 14, val);
            write_slot(dst, s2 + 2, 12, tr, 15, tr);
            write_slot(dst, s2 + 3, 13, tr, 14, tr);

            let s3 = small_layout::G3_SLOT + val * 4;
            write_slot(dst, s3, 16, val, 19, val);
            write_slot(dst, s3 + 1, 17, val, 18, val);
            write_slot(dst, s3 + 2, 16, tr, 19, tr);
            write_slot(dst, s3 + 3, 17, tr, 18, tr);
        }

        // G4: 20..24 — [20I,21H], [21I,20H], [22I,23H], [23I,22H]
        for (val, &fh) in remaps.flip_h_2x4.iter().enumerate() {
            let fh = fh as usize;
            let s = small_layout::G4_SLOT + val * 4;
            write_slot(dst, s, 20, val, 21, fh);
            write_slot(dst, s + 1, 21, val, 20, fh);
            write_slot(dst, s + 2, 22, val, 23, fh);
            write_slot(dst, s + 3, 23, val, 22, fh);
        }

        // G5: 24..26 — [24I,24R], [25I,25R] (only 2 slots/val)
        for (val, &rev) in remaps.rev_8.iter().enumerate() {
            let rev = rev as usize;
            let s = small_layout::G5_SLOT + val * 2;
            write_slot(dst, s, 24, val, 24, rev);
            write_slot(dst, s + 1, 25, val, 25, rev);
        }

        // G6: 26..28 — [26I,26R], [26V,26H], [27I,27R], [27V,27H]
        for val in 0..POW3_8 {
            let fh = remaps.flip_h_2x4[val] as usize;
            let fv = remaps.flip_v_2x4[val] as usize;
            let rev = remaps.rev_8[val] as usize;
            let s = small_layout::G6_SLOT + val * 4;
            write_slot(dst, s, 26, val, 26, rev);
            write_slot(dst, s + 1, 26, fv, 26, fh);
            write_slot(dst, s + 2, 27, val, 27, rev);
            write_slot(dst, s + 3, 27, fv, 27, fh);
        }

        // G7: 28..32 — [28I,29R], [29I,28R], [30I,31R], [31I,30R]
        for (val, &rev) in remaps.rev_7.iter().enumerate() {
            let rev = rev as usize;
            let s = small_layout::G7_SLOT + val * 4;
            write_slot(dst, s, 28, val, 29, rev);
            write_slot(dst, s + 1, 29, val, 28, rev);
            write_slot(dst, s + 2, 30, val, 31, rev);
            write_slot(dst, s + 3, 31, val, 30, rev);
        }
    }

    /// Runs the forward pass, initializing all 16 bytes of `output`.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn forward(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::UNITS]>,
    ) {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => {
                // SAFETY: `avx512bw` is statically enabled.
                unsafe { self.forward_avx512(pattern_feature, output) };
            }
            all(target_arch = "x86_64", target_feature = "avx2") => {
                // SAFETY: `avx2` is statically enabled.
                unsafe { self.forward_avx2(pattern_feature, output) };
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                // SAFETY: `neon` is statically enabled.
                unsafe { self.forward_neon(pattern_feature, output) };
            }
            _ => {
                self.forward_scalar(pattern_feature, output);
            }
        }
    }

    /// Scalar fallback using the orbit-grouped `r^2`-paired table.
    #[cfg(any(
        test,
        not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon")
        ))
    ))]
    pub(crate) fn forward_scalar(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::UNITS]>,
    ) {
        // View pairs: vp0=(0,2), vp1=(1,3), vp2=(4,5), vp3=(6,7).
        // Each entry is `(group_slot_off, slot_stride, [(slot, swapped); 4])`.
        type SmallPatternMap = (usize, usize, [(usize, bool); 4]);
        const MAP: [SmallPatternMap; 32] = [
            // G0: 0..4
            (
                small_layout::G0_SLOT,
                4,
                [(0, false), (3, false), (1, false), (2, false)],
            ),
            (
                small_layout::G0_SLOT,
                4,
                [(1, false), (2, false), (0, false), (3, false)],
            ),
            (
                small_layout::G0_SLOT,
                4,
                [(2, false), (1, true), (3, true), (0, false)],
            ),
            (
                small_layout::G0_SLOT,
                4,
                [(3, false), (0, true), (2, true), (1, false)],
            ),
            // G1: 4..12
            (
                small_layout::G1_SLOT,
                4,
                [(0, false), (3, true), (1, true), (2, false)],
            ),
            (
                small_layout::G1_SLOT,
                4,
                [(1, false), (2, true), (0, true), (3, false)],
            ),
            (
                small_layout::G1_SLOT,
                4,
                [(1, true), (2, false), (0, false), (3, true)],
            ),
            (
                small_layout::G1_SLOT,
                4,
                [(0, true), (3, false), (1, false), (2, true)],
            ),
            (
                small_layout::G1_SLOT,
                4,
                [(2, false), (1, false), (3, false), (0, false)],
            ),
            (
                small_layout::G1_SLOT,
                4,
                [(3, false), (0, false), (2, false), (1, false)],
            ),
            (
                small_layout::G1_SLOT,
                4,
                [(3, true), (0, true), (2, true), (1, true)],
            ),
            (
                small_layout::G1_SLOT,
                4,
                [(2, true), (1, true), (3, true), (0, true)],
            ),
            // G2: 12..16
            (
                small_layout::G2_SLOT,
                4,
                [(0, false), (3, false), (1, true), (2, false)],
            ),
            (
                small_layout::G2_SLOT,
                4,
                [(1, false), (2, true), (0, true), (3, true)],
            ),
            (
                small_layout::G2_SLOT,
                4,
                [(1, true), (2, false), (0, false), (3, false)],
            ),
            (
                small_layout::G2_SLOT,
                4,
                [(0, true), (3, true), (1, false), (2, true)],
            ),
            // G3: 16..20
            (
                small_layout::G3_SLOT,
                4,
                [(0, false), (3, false), (1, true), (2, false)],
            ),
            (
                small_layout::G3_SLOT,
                4,
                [(1, false), (2, true), (0, true), (3, true)],
            ),
            (
                small_layout::G3_SLOT,
                4,
                [(1, true), (2, false), (0, false), (3, false)],
            ),
            (
                small_layout::G3_SLOT,
                4,
                [(0, true), (3, true), (1, false), (2, true)],
            ),
            // G4: 20..24
            (
                small_layout::G4_SLOT,
                4,
                [(0, false), (3, false), (1, false), (2, false)],
            ),
            (
                small_layout::G4_SLOT,
                4,
                [(1, false), (2, false), (0, false), (3, false)],
            ),
            (
                small_layout::G4_SLOT,
                4,
                [(2, false), (1, true), (3, true), (0, false)],
            ),
            (
                small_layout::G4_SLOT,
                4,
                [(3, false), (0, true), (2, true), (1, false)],
            ),
            // G5: 24..26
            (
                small_layout::G5_SLOT,
                2,
                [(0, false), (1, false), (1, true), (0, false)],
            ),
            (
                small_layout::G5_SLOT,
                2,
                [(1, false), (0, true), (0, true), (1, true)],
            ),
            // G6: 26..28
            (
                small_layout::G6_SLOT,
                4,
                [(0, false), (3, false), (1, false), (2, false)],
            ),
            (
                small_layout::G6_SLOT,
                4,
                [(2, false), (1, true), (3, true), (0, false)],
            ),
            // G7: 28..32
            (
                small_layout::G7_SLOT,
                4,
                [(0, false), (3, false), (2, true), (1, false)],
            ),
            (
                small_layout::G7_SLOT,
                4,
                [(1, false), (2, false), (3, true), (0, false)],
            ),
            (
                small_layout::G7_SLOT,
                4,
                [(2, false), (1, true), (0, true), (3, true)],
            ),
            (
                small_layout::G7_SLOT,
                4,
                [(3, false), (0, true), (1, true), (2, true)],
            ),
        ];

        let mut acc = [[0i16; Self::UNITS]; NUM_D4_VIEWS];
        acc.fill(self.biases.0);

        let weights = self.weights.as_slice();
        for (p, &(g_off, stride, vps)) in MAP.iter().enumerate() {
            let base_slot = g_off + usize::from(pattern_feature[p]) * stride;
            for (vp, &(slot, swapped)) in vps.iter().enumerate() {
                let slot_off = (base_slot + slot) * (Self::UNITS * 2);
                let lo_row = &weights[slot_off..slot_off + Self::UNITS];
                let hi_row = &weights[slot_off + Self::UNITS..slot_off + Self::UNITS * 2];
                let (v_lo, v_hi) = if swapped {
                    (vp * 2 + 1, vp * 2)
                } else {
                    (vp * 2, vp * 2 + 1)
                };
                for (sum, &w) in acc[v_lo].iter_mut().zip(lo_row) {
                    *sum = sum.wrapping_add(i16::from(w));
                }
                for (sum, &w) in acc[v_hi].iter_mut().zip(hi_row) {
                    *sum = sum.wrapping_add(i16::from(w));
                }
            }
        }

        for u in 0..Self::UNITS {
            let mut pooled = 0u32;
            for view in &acc {
                let c = view[u].clamp(0, ACTIVATION_MAX) as u32;
                pooled += (c * c + 4) >> 3;
            }
            output.0[u].write(((pooled + 128) >> 8) as u8);
        }
    }

    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    pub(crate) unsafe fn forward_avx512(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::UNITS]>,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let out_i16 = self.forward_avx512_16_i16_reg(pattern_feature);
            let packed = _mm_packus_epi16(
                _mm256_castsi256_si128(out_i16),
                _mm256_extracti128_si256::<1>(out_i16),
            );
            _mm_store_si128(output.0.as_mut_ptr().cast::<__m128i>(), packed);
        }
    }

    /// Single-pass AVX-512 path over the orbit-grouped `r^2`-paired 22.5 MB table,
    /// returning the 16 pooled activations in natural `[0..16]` order as a single
    /// 16-lane `i16` YMM register.
    ///
    /// Uses 8 volatile ZMM accumulators (normal and swapped orientations for each of
    /// the 4 `{v, r^2(v)}` view pairs) with zero-instruction scheduling barriers so
    /// every pattern pointer is computed once, all 8 accumulators stay in volatile
    /// registers with zero `savexmm` spills, and only 4 `vshufi64x2` shuffles are
    /// needed to merge the swapped accumulators before pooling.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub(crate) unsafe fn forward_avx512_16_i16_reg(
        &self,
        pattern_feature: &PatternFeature,
    ) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;

        unsafe {
            let w_ptr = self.weights.as_ptr().cast::<__m256i>();
            let b_256 = _mm256_load_si256(self.biases.as_ptr().cast::<__m256i>());
            let bias = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(b_256), b_256);
            let zero = _mm512_setzero_si512();

            let (mut v0_n, mut v1_n, mut v2_n, mut v3_n) = (bias, bias, bias, bias);
            let (mut v0_s, mut v1_s, mut v2_s, mut v3_s) = (zero, zero, zero, zero);

            macro_rules! ptr4 {
                ($g_slot:expr, $pat:literal) => {
                    w_ptr.add($g_slot + usize::from(pattern_feature[$pat]) * 4)
                };
            }

            macro_rules! ptr2 {
                ($g_slot:expr, $pat:literal) => {
                    w_ptr.add($g_slot + usize::from(pattern_feature[$pat]) * 2)
                };
            }

            macro_rules! pf {
                ($p:expr) => {
                    _mm_prefetch::<_MM_HINT_T0>($p as *const i8);
                };
            }

            macro_rules! accum {
                ($p:expr, $s:literal, $acc:ident) => {{
                    $acc =
                        _mm512_add_epi16($acc, _mm512_cvtepi8_epi16(_mm256_load_si256($p.add($s))));
                }};
            }

            macro_rules! sched_barrier {
                () => {{
                    std::arch::asm!(
                        "/* {0} {1} {2} {3} {4} {5} {6} {7} */",
                        inout(zmm_reg) v0_n,
                        inout(zmm_reg) v1_n,
                        inout(zmm_reg) v2_n,
                        inout(zmm_reg) v3_n,
                        inout(zmm_reg) v0_s,
                        inout(zmm_reg) v1_s,
                        inout(zmm_reg) v2_s,
                        inout(zmm_reg) v3_s,
                        options(nomem, nostack),
                    );
                }};
            }

            // Prime coldest upcoming 10-square blocks (G0 & G1).
            pf!(ptr4!(small_layout::G0_SLOT, 2));
            pf!(ptr4!(small_layout::G0_SLOT, 3));
            pf!(ptr4!(small_layout::G1_SLOT, 4));
            pf!(ptr4!(small_layout::G1_SLOT, 5));

            {
                let p0 = ptr4!(small_layout::G0_SLOT, 0);
                let p1 = ptr4!(small_layout::G0_SLOT, 1);
                pf!(ptr4!(small_layout::G1_SLOT, 6));
                pf!(ptr4!(small_layout::G1_SLOT, 7));
                accum!(p0, 0, v0_n);
                accum!(p0, 1, v2_n);
                accum!(p0, 2, v3_n);
                accum!(p0, 3, v1_n);
                accum!(p1, 0, v2_n);
                accum!(p1, 1, v0_n);
                accum!(p1, 2, v1_n);
                accum!(p1, 3, v3_n);
            }
            sched_barrier!();
            {
                let p2 = ptr4!(small_layout::G0_SLOT, 2);
                let p3 = ptr4!(small_layout::G0_SLOT, 3);
                pf!(ptr4!(small_layout::G1_SLOT, 8));
                pf!(ptr4!(small_layout::G1_SLOT, 9));
                accum!(p2, 0, v3_n);
                accum!(p2, 1, v1_s);
                accum!(p2, 2, v0_n);
                accum!(p2, 3, v2_s);
                accum!(p3, 0, v1_s);
                accum!(p3, 1, v3_n);
                accum!(p3, 2, v2_s);
                accum!(p3, 3, v0_n);
            }
            {
                let p4 = ptr4!(small_layout::G1_SLOT, 4);
                let p5 = ptr4!(small_layout::G1_SLOT, 5);
                pf!(ptr4!(small_layout::G1_SLOT, 10));
                pf!(ptr4!(small_layout::G1_SLOT, 11));
                accum!(p4, 0, v0_n);
                accum!(p4, 1, v2_s);
                accum!(p4, 2, v3_n);
                accum!(p4, 3, v1_s);
                accum!(p5, 0, v2_s);
                accum!(p5, 1, v0_n);
                accum!(p5, 2, v1_s);
                accum!(p5, 3, v3_n);
            }
            sched_barrier!();
            {
                let p6 = ptr4!(small_layout::G1_SLOT, 6);
                let p7 = ptr4!(small_layout::G1_SLOT, 7);
                pf!(ptr4!(small_layout::G2_SLOT, 12));
                pf!(ptr4!(small_layout::G3_SLOT, 16));
                accum!(p6, 0, v2_n);
                accum!(p6, 1, v0_s);
                accum!(p6, 2, v1_n);
                accum!(p6, 3, v3_s);
                accum!(p7, 0, v0_s);
                accum!(p7, 1, v2_n);
                accum!(p7, 2, v3_s);
                accum!(p7, 3, v1_n);
            }
            {
                let p8 = ptr4!(small_layout::G1_SLOT, 8);
                let p9 = ptr4!(small_layout::G1_SLOT, 9);
                pf!(ptr4!(small_layout::G2_SLOT, 13));
                pf!(ptr4!(small_layout::G3_SLOT, 17));
                accum!(p8, 0, v3_n);
                accum!(p8, 1, v1_n);
                accum!(p8, 2, v0_n);
                accum!(p8, 3, v2_n);
                accum!(p9, 0, v1_n);
                accum!(p9, 1, v3_n);
                accum!(p9, 2, v2_n);
                accum!(p9, 3, v0_n);
            }
            sched_barrier!();
            {
                let p10 = ptr4!(small_layout::G1_SLOT, 10);
                let p11 = ptr4!(small_layout::G1_SLOT, 11);
                pf!(ptr4!(small_layout::G2_SLOT, 14));
                pf!(ptr4!(small_layout::G3_SLOT, 18));
                accum!(p10, 0, v1_s);
                accum!(p10, 1, v3_s);
                accum!(p10, 2, v2_s);
                accum!(p10, 3, v0_s);
                accum!(p11, 0, v3_s);
                accum!(p11, 1, v1_s);
                accum!(p11, 2, v0_s);
                accum!(p11, 3, v2_s);
            }
            {
                let p12 = ptr4!(small_layout::G2_SLOT, 12);
                let p16 = ptr4!(small_layout::G3_SLOT, 16);
                pf!(ptr4!(small_layout::G2_SLOT, 15));
                pf!(ptr4!(small_layout::G3_SLOT, 19));
                accum!(p12, 0, v0_n);
                accum!(p12, 1, v2_s);
                accum!(p12, 2, v3_n);
                accum!(p12, 3, v1_n);
                accum!(p16, 0, v0_n);
                accum!(p16, 1, v2_s);
                accum!(p16, 2, v3_n);
                accum!(p16, 3, v1_n);
            }
            sched_barrier!();
            {
                let p13 = ptr4!(small_layout::G2_SLOT, 13);
                let p17 = ptr4!(small_layout::G3_SLOT, 17);
                accum!(p13, 0, v2_s);
                accum!(p13, 1, v0_n);
                accum!(p13, 2, v1_s);
                accum!(p13, 3, v3_s);
                accum!(p17, 0, v2_s);
                accum!(p17, 1, v0_n);
                accum!(p17, 2, v1_s);
                accum!(p17, 3, v3_s);
            }
            {
                let p14 = ptr4!(small_layout::G2_SLOT, 14);
                let p18 = ptr4!(small_layout::G3_SLOT, 18);
                accum!(p14, 0, v2_n);
                accum!(p14, 1, v0_s);
                accum!(p14, 2, v1_n);
                accum!(p14, 3, v3_n);
                accum!(p18, 0, v2_n);
                accum!(p18, 1, v0_s);
                accum!(p18, 2, v1_n);
                accum!(p18, 3, v3_n);
            }
            sched_barrier!();
            {
                let p15 = ptr4!(small_layout::G2_SLOT, 15);
                let p19 = ptr4!(small_layout::G3_SLOT, 19);
                accum!(p15, 0, v0_s);
                accum!(p15, 1, v2_n);
                accum!(p15, 2, v3_s);
                accum!(p15, 3, v1_s);
                accum!(p19, 0, v0_s);
                accum!(p19, 1, v2_n);
                accum!(p19, 2, v3_s);
                accum!(p19, 3, v1_s);
            }
            {
                let p20 = ptr4!(small_layout::G4_SLOT, 20);
                let p21 = ptr4!(small_layout::G4_SLOT, 21);
                accum!(p20, 0, v0_n);
                accum!(p20, 1, v2_n);
                accum!(p20, 2, v3_n);
                accum!(p20, 3, v1_n);
                accum!(p21, 0, v2_n);
                accum!(p21, 1, v0_n);
                accum!(p21, 2, v1_n);
                accum!(p21, 3, v3_n);
            }
            sched_barrier!();
            {
                let p22 = ptr4!(small_layout::G4_SLOT, 22);
                let p23 = ptr4!(small_layout::G4_SLOT, 23);
                accum!(p22, 0, v3_n);
                accum!(p22, 1, v1_s);
                accum!(p22, 2, v0_n);
                accum!(p22, 3, v2_s);
                accum!(p23, 0, v1_s);
                accum!(p23, 1, v3_n);
                accum!(p23, 2, v2_s);
                accum!(p23, 3, v0_n);
            }
            {
                let p24 = ptr2!(small_layout::G5_SLOT, 24);
                let p25 = ptr2!(small_layout::G5_SLOT, 25);
                let p26 = ptr4!(small_layout::G6_SLOT, 26);
                let p27 = ptr4!(small_layout::G6_SLOT, 27);
                let w24_0 = _mm512_cvtepi8_epi16(_mm256_load_si256(p24));
                let w24_1 = _mm512_cvtepi8_epi16(_mm256_load_si256(p24.add(1)));
                v0_n = _mm512_add_epi16(v0_n, w24_0);
                v3_n = _mm512_add_epi16(v3_n, w24_0);
                v1_n = _mm512_add_epi16(v1_n, w24_1);
                v2_s = _mm512_add_epi16(v2_s, w24_1);
                let w25_0 = _mm512_cvtepi8_epi16(_mm256_load_si256(p25));
                let w25_1 = _mm512_cvtepi8_epi16(_mm256_load_si256(p25.add(1)));
                v1_s = _mm512_add_epi16(v1_s, w25_0);
                v2_s = _mm512_add_epi16(v2_s, w25_0);
                v0_n = _mm512_add_epi16(v0_n, w25_1);
                v3_s = _mm512_add_epi16(v3_s, w25_1);
                accum!(p26, 0, v0_n);
                accum!(p26, 1, v2_n);
                accum!(p26, 2, v3_n);
                accum!(p26, 3, v1_n);
                accum!(p27, 0, v3_n);
                accum!(p27, 1, v1_s);
                accum!(p27, 2, v0_n);
                accum!(p27, 3, v2_s);
            }
            sched_barrier!();
            {
                let p28 = ptr4!(small_layout::G7_SLOT, 28);
                let p29 = ptr4!(small_layout::G7_SLOT, 29);
                accum!(p28, 0, v0_n);
                accum!(p28, 1, v3_n);
                accum!(p28, 2, v2_s);
                accum!(p28, 3, v1_n);
                accum!(p29, 0, v3_n);
                accum!(p29, 1, v0_n);
                accum!(p29, 2, v1_n);
                accum!(p29, 3, v2_s);
            }
            {
                let p30 = ptr4!(small_layout::G7_SLOT, 30);
                let p31 = ptr4!(small_layout::G7_SLOT, 31);
                accum!(p30, 0, v2_s);
                accum!(p30, 1, v1_s);
                accum!(p30, 2, v0_n);
                accum!(p30, 3, v3_s);
                accum!(p31, 0, v1_s);
                accum!(p31, 1, v2_s);
                accum!(p31, 2, v3_s);
                accum!(p31, 3, v0_n);
            }

            let v0 = _mm512_add_epi16(v0_n, _mm512_shuffle_i64x2::<0x4E>(v0_s, v0_s));
            let v1 = _mm512_add_epi16(v1_n, _mm512_shuffle_i64x2::<0x4E>(v1_s, v1_s));
            let v2 = _mm512_add_epi16(v2_n, _mm512_shuffle_i64x2::<0x4E>(v2_s, v2_s));
            let v3 = _mm512_add_epi16(v3_n, _mm512_shuffle_i64x2::<0x4E>(v3_s, v3_s));

            let max_v = _mm512_set1_epi16(ACTIVATION_MAX);
            let round4 = _mm512_set1_epi16(4);

            macro_rules! sq_shr3 {
                ($acc:expr) => {{
                    let c = _mm512_min_epi16(_mm512_max_epi16($acc, zero), max_v);
                    _mm512_srli_epi16::<3>(_mm512_add_epi16(_mm512_mullo_epi16(c, c), round4))
                }};
            }

            let sum512 = _mm512_add_epi16(
                _mm512_add_epi16(sq_shr3!(v0), sq_shr3!(v1)),
                _mm512_add_epi16(sq_shr3!(v2), sq_shr3!(v3)),
            );
            let sum256 = _mm256_add_epi16(
                _mm512_castsi512_si256(sum512),
                _mm512_extracti64x4_epi64::<1>(sum512),
            );
            _mm256_srli_epi16::<8>(_mm256_add_epi16(sum256, _mm256_set1_epi16(128)))
        }
    }

    /// Two-half AVX2 path over the orbit-grouped `r^2`-paired 22.5 MB table,
    /// returning the 16 pooled activations in natural `[0..16]` order as a single
    /// 16-lane `i16` YMM register.
    ///
    /// Precomputes all 32 pattern byte offsets into a 128-byte stack array with 4 AVX2
    /// iterations, then processes view pairs `(0, 1)` and `(2, 3)` in two 4-YMM halves
    /// using 32-byte `vmovdqa` loads + `vpunpck{l,h}bw` + `vpmaddubsw(1, ...)` + `vpaddw`.
    /// Pooling the first half immediately into one YMM register keeps peak register
    /// pressure well inside 16 YMMs with zero YMM spills and minimal `savexmm` saves.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[inline(always)]
    pub(crate) unsafe fn forward_avx2_16_i16_reg(
        &self,
        pattern_feature: &PatternFeature,
    ) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;

        unsafe {
            let mut base_off = Align64([0u32; 32]);
            let pf_ptr = (&pattern_feature[0] as *const u16).cast::<__m128i>();
            let gb_ptr = small_layout::GROUP_BASES.0.as_ptr().cast::<__m256i>();
            let mut bo_ptr = base_off.0.as_mut_ptr().cast::<__m256i>();
            let g5_shifts = _mm256_setr_epi32(6, 6, 7, 7, 7, 7, 7, 7);
            for blk in 0..4 {
                let p = _mm256_cvtepu16_epi32(_mm_load_si128(pf_ptr.add(blk)));
                let sh = if blk == 3 {
                    _mm256_sllv_epi32(p, g5_shifts)
                } else {
                    _mm256_slli_epi32::<7>(p)
                };
                _mm256_store_si256(
                    bo_ptr.add(blk),
                    _mm256_add_epi32(_mm256_load_si256(gb_ptr.add(blk)), sh),
                );
            }
            // Keep `base_off` as a compact 128-byte stack array instead of letting LLVM
            // SROA and spill 32 separate 64-bit pointers across Half 1 and Half 2.
            std::arch::asm!(
                "/* {0} */",
                inout(reg) bo_ptr,
                options(nostack),
            );
            let bo_u32 = bo_ptr.cast::<u32>();

            let w_ptr = self.weights.as_ptr();
            let b_ptr = self.biases.as_ptr().cast::<__m128i>();
            let ones = _mm256_set1_epi8(1);

            macro_rules! ptr {
                ($pat:literal) => {
                    w_ptr.add(*bo_u32.add($pat) as usize).cast::<__m256i>()
                };
            }

            macro_rules! pf {
                ($pat:literal) => {
                    _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(*bo_u32.add($pat) as usize));
                };
            }

            macro_rules! accum_vecs {
                ($a:expr, $b:expr, $lo:ident, $hi:ident) => {{
                    let a = $a;
                    let b = $b;
                    $lo = _mm256_add_epi16(
                        $lo,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a, b)),
                    );
                    $hi = _mm256_add_epi16(
                        $hi,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a, b)),
                    );
                }};
            }

            macro_rules! accum_pair {
                ($pa:expr, $sa:literal, $pb:expr, $sb:literal, $lo:ident, $hi:ident) => {{
                    accum_vecs!(
                        _mm256_load_si256($pa.add($sa)),
                        _mm256_load_si256($pb.add($sb)),
                        $lo,
                        $hi
                    );
                }};
            }

            macro_rules! barrier4 {
                ($a:ident, $b:ident, $c:ident, $d:ident) => {{
                    std::arch::asm!(
                        "/* {0} {1} {2} {3} */",
                        inout(ymm_reg) $a,
                        inout(ymm_reg) $b,
                        inout(ymm_reg) $c,
                        inout(ymm_reg) $d,
                        options(nomem, nostack),
                    );
                }};
            }

            macro_rules! pool_pair {
                ($lo0:expr, $hi0:expr, $lo1:expr, $hi1:expr) => {{
                    let zero = _mm256_setzero_si256();
                    let max_v = _mm256_set1_epi16(ACTIVATION_MAX);
                    let round4 = _mm256_set1_epi16(4);
                    macro_rules! sq_shr3 {
                        ($acc:expr) => {{
                            let c = _mm256_min_epi16(_mm256_max_epi16($acc, zero), max_v);
                            _mm256_srli_epi16::<3>(_mm256_add_epi16(
                                _mm256_mullo_epi16(c, c),
                                round4,
                            ))
                        }};
                    }
                    let s_lo = _mm256_add_epi16(sq_shr3!($lo0), sq_shr3!($lo1));
                    let s_hi = _mm256_add_epi16(sq_shr3!($hi0), sq_shr3!($hi1));
                    _mm256_add_epi16(
                        _mm256_permute2x128_si256::<0x20>(s_lo, s_hi),
                        _mm256_permute2x128_si256::<0x31>(s_lo, s_hi),
                    )
                }};
            }

            // Half 1: view pairs 0 & 1 (4 YMM accumulators), priming cold G0..G3 blocks.
            let mut sum_01 = {
                let b_lo = _mm256_broadcastsi128_si256(_mm_load_si128(b_ptr));
                let b_hi = _mm256_broadcastsi128_si256(_mm_load_si128(b_ptr.add(1)));
                let (mut lo0, mut hi0) = (b_lo, b_hi);
                let (mut lo1, mut hi1) = (b_lo, b_hi);

                pf!(2);
                pf!(3);
                pf!(4);
                pf!(5);

                // Phase 1: normal orientation (20 pairs).
                {
                    let p0 = ptr!(0);
                    let p1 = ptr!(1);
                    pf!(6);
                    pf!(7);
                    accum_pair!(p0, 0, p1, 1, lo0, hi0);
                    accum_pair!(p0, 3, p1, 2, lo1, hi1);
                }
                {
                    let p2 = ptr!(2);
                    let p3 = ptr!(3);
                    let p4 = ptr!(4);
                    let p5 = ptr!(5);
                    pf!(8);
                    pf!(9);
                    accum_pair!(p2, 2, p3, 3, lo0, hi0);
                    accum_pair!(p4, 0, p5, 1, lo0, hi0);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p6 = ptr!(6);
                    let p7 = ptr!(7);
                    let p8 = ptr!(8);
                    let p9 = ptr!(9);
                    pf!(12);
                    pf!(16);
                    accum_pair!(p6, 2, p7, 3, lo1, hi1);
                    accum_pair!(p8, 2, p9, 3, lo0, hi0);
                    accum_pair!(p8, 1, p9, 0, lo1, hi1);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p12 = ptr!(12);
                    let p16 = ptr!(16);
                    pf!(13);
                    pf!(17);
                    accum_pair!(p12, 0, p16, 0, lo0, hi0);
                    accum_pair!(p12, 3, p16, 3, lo1, hi1);
                }
                {
                    let p13 = ptr!(13);
                    let p17 = ptr!(17);
                    let p14 = ptr!(14);
                    let p18 = ptr!(18);
                    pf!(10);
                    pf!(11);
                    accum_pair!(p13, 1, p17, 1, lo0, hi0);
                    accum_pair!(p14, 2, p18, 2, lo1, hi1);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p20 = ptr!(20);
                    let p21 = ptr!(21);
                    let p22 = ptr!(22);
                    let p23 = ptr!(23);
                    pf!(15);
                    pf!(19);
                    accum_pair!(p20, 0, p21, 1, lo0, hi0);
                    accum_pair!(p20, 3, p21, 2, lo1, hi1);
                    accum_pair!(p22, 2, p23, 3, lo0, hi0);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p24 = ptr!(24);
                    let p25 = ptr!(25);
                    let p26 = ptr!(26);
                    let p27 = ptr!(27);
                    accum_pair!(p24, 0, p25, 1, lo0, hi0);
                    accum_pair!(p26, 0, p27, 2, lo0, hi0);
                    accum_pair!(p24, 1, p26, 3, lo1, hi1);
                }
                {
                    let p28 = ptr!(28);
                    let p29 = ptr!(29);
                    let p30 = ptr!(30);
                    let p31 = ptr!(31);
                    accum_pair!(p28, 0, p29, 1, lo0, hi0);
                    accum_pair!(p30, 2, p31, 3, lo0, hi0);
                    accum_pair!(p28, 3, p29, 2, lo1, hi1);
                }
                barrier4!(lo0, hi0, lo1, hi1);

                lo0 = _mm256_permute2x128_si256::<0x01>(lo0, lo0);
                hi0 = _mm256_permute2x128_si256::<0x01>(hi0, hi0);
                lo1 = _mm256_permute2x128_si256::<0x01>(lo1, lo1);
                hi1 = _mm256_permute2x128_si256::<0x01>(hi1, hi1);

                // Phase 2: swapped orientation (12 pairs).
                {
                    let p10 = ptr!(10);
                    let p11 = ptr!(11);
                    accum_pair!(p10, 3, p11, 2, lo0, hi0);
                    accum_pair!(p10, 0, p11, 1, lo1, hi1);
                }
                {
                    let p2 = ptr!(2);
                    let p3 = ptr!(3);
                    let p4 = ptr!(4);
                    let p5 = ptr!(5);
                    accum_pair!(p2, 1, p3, 0, lo1, hi1);
                    accum_pair!(p4, 3, p5, 2, lo1, hi1);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p6 = ptr!(6);
                    let p7 = ptr!(7);
                    let p13 = ptr!(13);
                    let p17 = ptr!(17);
                    accum_pair!(p6, 1, p7, 0, lo0, hi0);
                    accum_pair!(p13, 2, p17, 2, lo1, hi1);
                }
                {
                    let p14 = ptr!(14);
                    let p18 = ptr!(18);
                    let p15 = ptr!(15);
                    let p19 = ptr!(19);
                    accum_pair!(p14, 1, p18, 1, lo0, hi0);
                    accum_pair!(p15, 0, p19, 0, lo0, hi0);
                    accum_pair!(p15, 3, p19, 3, lo1, hi1);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p22 = ptr!(22);
                    let p23 = ptr!(23);
                    let p25 = ptr!(25);
                    let p27 = ptr!(27);
                    let p30 = ptr!(30);
                    let p31 = ptr!(31);
                    accum_pair!(p22, 1, p23, 0, lo1, hi1);
                    accum_pair!(p25, 0, p27, 1, lo1, hi1);
                    accum_pair!(p30, 1, p31, 0, lo1, hi1);
                }

                pool_pair!(lo0, hi0, lo1, hi1)
            };

            // Force Half 1 pooling to retire before allocating Half 2's 4 accumulators.
            std::arch::asm!(
                "/* {0} */",
                inout(ymm_reg) sum_01,
                options(nomem, nostack),
            );

            // Half 2: view pairs 2 & 3 (4 YMM accumulators, blocks warm from Half 1).
            let sum_23 = {
                let b_lo = _mm256_broadcastsi128_si256(_mm_load_si128(b_ptr));
                let b_hi = _mm256_broadcastsi128_si256(_mm_load_si128(b_ptr.add(1)));
                let (mut lo2, mut hi2) = (b_lo, b_hi);
                let (mut lo3, mut hi3) = (b_lo, b_hi);

                // Phase 1: normal orientation (18 pairs, pre-swapping p24[1] & p25[1]).
                {
                    let p0 = ptr!(0);
                    let p1 = ptr!(1);
                    let p2 = ptr!(2);
                    let p3 = ptr!(3);
                    accum_pair!(p0, 1, p1, 0, lo2, hi2);
                    accum_pair!(p0, 2, p1, 3, lo3, hi3);
                    accum_pair!(p2, 0, p3, 1, lo3, hi3);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p4 = ptr!(4);
                    let p5 = ptr!(5);
                    let p6 = ptr!(6);
                    let p7 = ptr!(7);
                    accum_pair!(p4, 2, p5, 3, lo3, hi3);
                    accum_pair!(p6, 0, p7, 1, lo2, hi2);
                }
                {
                    let p8 = ptr!(8);
                    let p9 = ptr!(9);
                    let p12 = ptr!(12);
                    let p16 = ptr!(16);
                    accum_pair!(p8, 3, p9, 2, lo2, hi2);
                    accum_pair!(p8, 0, p9, 1, lo3, hi3);
                    accum_pair!(p12, 2, p16, 2, lo3, hi3);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p14 = ptr!(14);
                    let p18 = ptr!(18);
                    let p15 = ptr!(15);
                    let p19 = ptr!(19);
                    accum_pair!(p14, 0, p18, 0, lo2, hi2);
                    accum_pair!(p14, 3, p18, 3, lo3, hi3);
                    accum_pair!(p15, 1, p19, 1, lo2, hi2);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p20 = ptr!(20);
                    let p21 = ptr!(21);
                    let p22 = ptr!(22);
                    let p23 = ptr!(23);
                    accum_pair!(p20, 1, p21, 0, lo2, hi2);
                    accum_pair!(p20, 2, p21, 3, lo3, hi3);
                    accum_pair!(p22, 0, p23, 1, lo3, hi3);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p24 = ptr!(24);
                    let p25 = ptr!(25);
                    let p26 = ptr!(26);
                    let p27 = ptr!(27);
                    let w24_1 = _mm256_load_si256(p24.add(1));
                    accum_vecs!(
                        _mm256_load_si256(p26.add(1)),
                        _mm256_permute2x128_si256::<0x01>(w24_1, w24_1),
                        lo2,
                        hi2
                    );
                    accum_pair!(p24, 0, p26, 2, lo3, hi3);
                    let w25_1 = _mm256_load_si256(p25.add(1));
                    accum_vecs!(
                        _mm256_load_si256(p27),
                        _mm256_permute2x128_si256::<0x01>(w25_1, w25_1),
                        lo3,
                        hi3
                    );
                    let p28 = ptr!(28);
                    let p29 = ptr!(29);
                    accum_pair!(p28, 1, p29, 0, lo3, hi3);
                }
                barrier4!(lo2, hi2, lo3, hi3);

                lo2 = _mm256_permute2x128_si256::<0x01>(lo2, lo2);
                hi2 = _mm256_permute2x128_si256::<0x01>(hi2, hi2);
                lo3 = _mm256_permute2x128_si256::<0x01>(lo3, lo3);
                hi3 = _mm256_permute2x128_si256::<0x01>(hi3, hi3);

                // Phase 2: swapped orientation (14 pairs).
                {
                    let p10 = ptr!(10);
                    let p11 = ptr!(11);
                    let p2 = ptr!(2);
                    let p3 = ptr!(3);
                    accum_pair!(p10, 2, p11, 3, lo2, hi2);
                    accum_pair!(p10, 1, p11, 0, lo3, hi3);
                    accum_pair!(p2, 3, p3, 2, lo2, hi2);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p4 = ptr!(4);
                    let p5 = ptr!(5);
                    let p6 = ptr!(6);
                    let p7 = ptr!(7);
                    let p12 = ptr!(12);
                    let p16 = ptr!(16);
                    accum_pair!(p4, 1, p5, 0, lo2, hi2);
                    accum_pair!(p6, 3, p7, 2, lo3, hi3);
                    accum_pair!(p12, 1, p16, 1, lo2, hi2);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p13 = ptr!(13);
                    let p17 = ptr!(17);
                    let p15 = ptr!(15);
                    let p19 = ptr!(19);
                    accum_pair!(p13, 0, p17, 0, lo2, hi2);
                    accum_pair!(p13, 3, p17, 3, lo3, hi3);
                    accum_pair!(p15, 2, p19, 2, lo3, hi3);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p22 = ptr!(22);
                    let p23 = ptr!(23);
                    let p25 = ptr!(25);
                    let p27 = ptr!(27);
                    accum_pair!(p22, 3, p23, 2, lo2, hi2);
                    accum_pair!(p25, 0, p27, 3, lo2, hi2);
                }
                {
                    let p28 = ptr!(28);
                    let p29 = ptr!(29);
                    let p30 = ptr!(30);
                    let p31 = ptr!(31);
                    accum_pair!(p28, 2, p29, 3, lo2, hi2);
                    accum_pair!(p30, 0, p31, 1, lo2, hi2);
                    accum_pair!(p30, 3, p31, 2, lo3, hi3);
                }

                pool_pair!(lo2, hi2, lo3, hi3)
            };

            _mm256_srli_epi16::<8>(_mm256_add_epi16(
                _mm256_add_epi16(sum_01, sum_23),
                _mm256_set1_epi16(128),
            ))
        }
    }

    #[cfg(all(
        test,
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn forward_avx2(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::UNITS]>,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let sum = self.forward_avx2_16_i16_reg(pattern_feature);
            let packed = _mm_packus_epi16(
                _mm256_castsi256_si128(sum),
                _mm256_extracti128_si256::<1>(sum),
            );
            _mm_store_si128(output.0.as_mut_ptr().cast::<__m128i>(), packed);
        }
    }

    /// ARM NEON forward pass over the orbit-grouped `r^2`-paired 22.5 MB table,
    /// returning the 8-view pooled `u16` sums (before rounding `>> 8`) in natural
    /// `[0..16]` order as two `uint16x8_t` registers so `NetworkSmall` can fuse
    /// the final rounding shift and `i16` dot product without touching memory.
    ///
    /// Runs two compact 32-iteration 4-view loops using 8 `int16x8_t` accumulators
    /// so every accumulator stays in NEON registers with zero stack spills.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(crate) unsafe fn forward_neon_16_pooled_u16_regs(
        &self,
        pattern_feature: &PatternFeature,
    ) -> [std::arch::aarch64::uint16x8_t; 2] {
        use std::arch::aarch64::*;
        use std::hint::{Locality, prefetch_read};

        // Per-pattern byte offsets within its 128 B (64 B for G5) block for Pass 1
        // views (0, 1, 4, 6). Pass 2 views (2, 3, 5, 7) are at `off ^ 16`.
        const fn row_offs(entries: [(u8, bool); 4]) -> [u8; 4] {
            [
                entries[0].0 * 32 + if entries[0].1 { 16 } else { 0 },
                entries[1].0 * 32 + if entries[1].1 { 16 } else { 0 },
                entries[2].0 * 32 + if entries[2].1 { 16 } else { 0 },
                entries[3].0 * 32 + if entries[3].1 { 16 } else { 0 },
            ]
        }

        const PASS1_OFFS: [[u8; 4]; 32] = [
            // G0: 0..4
            row_offs([(0, false), (3, false), (1, false), (2, false)]),
            row_offs([(1, false), (2, false), (0, false), (3, false)]),
            row_offs([(2, false), (1, true), (3, true), (0, false)]),
            row_offs([(3, false), (0, true), (2, true), (1, false)]),
            // G1: 4..12
            row_offs([(0, false), (3, true), (1, true), (2, false)]),
            row_offs([(1, false), (2, true), (0, true), (3, false)]),
            row_offs([(1, true), (2, false), (0, false), (3, true)]),
            row_offs([(0, true), (3, false), (1, false), (2, true)]),
            row_offs([(2, false), (1, false), (3, false), (0, false)]),
            row_offs([(3, false), (0, false), (2, false), (1, false)]),
            row_offs([(3, true), (0, true), (2, true), (1, true)]),
            row_offs([(2, true), (1, true), (3, true), (0, true)]),
            // G2: 12..16
            row_offs([(0, false), (3, false), (1, true), (2, false)]),
            row_offs([(1, false), (2, true), (0, true), (3, true)]),
            row_offs([(1, true), (2, false), (0, false), (3, false)]),
            row_offs([(0, true), (3, true), (1, false), (2, true)]),
            // G3: 16..20
            row_offs([(0, false), (3, false), (1, true), (2, false)]),
            row_offs([(1, false), (2, true), (0, true), (3, true)]),
            row_offs([(1, true), (2, false), (0, false), (3, false)]),
            row_offs([(0, true), (3, true), (1, false), (2, true)]),
            // G4: 20..24
            row_offs([(0, false), (3, false), (1, false), (2, false)]),
            row_offs([(1, false), (2, false), (0, false), (3, false)]),
            row_offs([(2, false), (1, true), (3, true), (0, false)]),
            row_offs([(3, false), (0, true), (2, true), (1, false)]),
            // G5: 24..26
            row_offs([(0, false), (1, false), (1, true), (0, false)]),
            row_offs([(1, false), (0, true), (0, true), (1, true)]),
            // G6: 26..28
            row_offs([(0, false), (3, false), (1, false), (2, false)]),
            row_offs([(2, false), (1, true), (3, true), (0, false)]),
            // G7: 28..32
            row_offs([(0, false), (3, false), (2, true), (1, false)]),
            row_offs([(1, false), (2, false), (3, true), (0, false)]),
            row_offs([(2, false), (1, true), (0, true), (3, true)]),
            row_offs([(3, false), (0, true), (1, true), (2, true)]),
        ];

        const PASS2_OFFS: [[u8; 4]; 32] = {
            let mut out = [[0u8; 4]; 32];
            let mut p = 0;
            while p < 32 {
                out[p] = [
                    PASS1_OFFS[p][0] ^ 16,
                    PASS1_OFFS[p][1] ^ 16,
                    PASS1_OFFS[p][2] ^ 16,
                    PASS1_OFFS[p][3] ^ 16,
                ];
                p += 1;
            }
            out
        };

        const G0_BYTE: u32 = (small_layout::G0_SLOT * 32) as u32;
        const G1_BYTE: u32 = (small_layout::G1_SLOT * 32) as u32;
        const G2_BYTE: u32 = (small_layout::G2_SLOT * 32) as u32;
        const G3_BYTE: u32 = (small_layout::G3_SLOT * 32) as u32;
        const G4_BYTE: u32 = (small_layout::G4_SLOT * 32) as u32;
        const G5_BYTE: u32 = (small_layout::G5_SLOT * 32) as u32;
        const G6_BYTE: u32 = (small_layout::G6_SLOT * 32) as u32;
        const G7_BYTE: u32 = (small_layout::G7_SLOT * 32) as u32;
        const GROUP_BASES: Align64<[u32; 32]> = Align64([
            G0_BYTE, G0_BYTE, G0_BYTE, G0_BYTE, G1_BYTE, G1_BYTE, G1_BYTE, G1_BYTE, G1_BYTE,
            G1_BYTE, G1_BYTE, G1_BYTE, G2_BYTE, G2_BYTE, G2_BYTE, G2_BYTE, G3_BYTE, G3_BYTE,
            G3_BYTE, G3_BYTE, G4_BYTE, G4_BYTE, G4_BYTE, G4_BYTE, G5_BYTE, G5_BYTE, G6_BYTE,
            G6_BYTE, G7_BYTE, G7_BYTE, G7_BYTE, G7_BYTE,
        ]);

        unsafe {
            let mut base_off = Align64([0u32; 32]);
            let pf_ptr = &pattern_feature[0] as *const u16;
            let gb_ptr = GROUP_BASES.0.as_ptr();
            let bo_ptr = base_off.0.as_mut_ptr();
            let g5_g6_shifts = vld1q_s32([6i32, 6, 7, 7].as_ptr());
            for blk in 0..4 {
                let pf8 = vld1q_u16(pf_ptr.add(blk * 8));
                let lo = vmovl_u16(vget_low_u16(pf8));
                let hi = vmovl_high_u16(pf8);
                let lo_sh = if blk == 3 {
                    vshlq_u32(lo, g5_g6_shifts)
                } else {
                    vshlq_n_u32::<7>(lo)
                };
                let hi_sh = vshlq_n_u32::<7>(hi);
                vst1q_u32(
                    bo_ptr.add(blk * 8),
                    vaddq_u32(vld1q_u32(gb_ptr.add(blk * 8)), lo_sh),
                );
                vst1q_u32(
                    bo_ptr.add(blk * 8 + 4),
                    vaddq_u32(vld1q_u32(gb_ptr.add(blk * 8 + 4)), hi_sh),
                );
            }

            let w_ptr = self.weights.as_ptr();
            let bias_ptr = self.biases.as_ptr();

            macro_rules! accum_row {
                ($ptr:expr, $acc:ident) => {{
                    let w = vld1q_s8($ptr);
                    $acc.0 = vaddw_s8($acc.0, vget_low_s8(w));
                    $acc.1 = vaddw_high_s8($acc.1, w);
                }};
            }

            macro_rules! sq_shr3_init {
                ($v:expr) => {{
                    let c = vqmovun_high_s16(vqmovun_s16($v.0), $v.1);
                    (
                        vrshrq_n_u16::<3>(vmull_u8(vget_low_u8(c), vget_low_u8(c))),
                        vrshrq_n_u16::<3>(vmull_high_u8(c, c)),
                    )
                }};
            }

            macro_rules! sq_shr3_accum {
                ($s:ident, $v:expr) => {{
                    let c = vqmovun_high_s16(vqmovun_s16($v.0), $v.1);
                    $s.0 = vrsraq_n_u16::<3>($s.0, vmull_u8(vget_low_u8(c), vget_low_u8(c)));
                    $s.1 = vrsraq_n_u16::<3>($s.1, vmull_high_u8(c, c));
                }};
            }

            // Pass 1: views (0, 1, 4, 6). Prefetch 1 line per cold 10-square / 9-square
            // 128 B block (patterns 0..20).
            let mut sum = {
                let b0 = vld1q_s16(bias_ptr);
                let b1 = vld1q_s16(bias_ptr.add(8));
                let mut v0 = (b0, b1);
                let mut v1 = (b0, b1);
                let mut v2 = (b0, b1);
                let mut v3 = (b0, b1);

                for prime in 0..6 {
                    let b = *base_off.0.get_unchecked(prime) as usize;
                    prefetch_read(w_ptr.add(b), Locality::L1);
                }
                for p in 0..14 {
                    let nb = *base_off.0.get_unchecked(p + 6) as usize;
                    prefetch_read(w_ptr.add(nb), Locality::L1);
                    let base = w_ptr.add(*base_off.0.get_unchecked(p) as usize);
                    let offs = PASS1_OFFS.get_unchecked(p);
                    accum_row!(base.add(usize::from(offs[0])), v0);
                    accum_row!(base.add(usize::from(offs[1])), v1);
                    accum_row!(base.add(usize::from(offs[2])), v2);
                    accum_row!(base.add(usize::from(offs[3])), v3);
                }
                for p in 14..32 {
                    let base = w_ptr.add(*base_off.0.get_unchecked(p) as usize);
                    let offs = PASS1_OFFS.get_unchecked(p);
                    accum_row!(base.add(usize::from(offs[0])), v0);
                    accum_row!(base.add(usize::from(offs[1])), v1);
                    accum_row!(base.add(usize::from(offs[2])), v2);
                    accum_row!(base.add(usize::from(offs[3])), v3);
                }

                let mut s = sq_shr3_init!(v0);
                sq_shr3_accum!(s, v1);
                sq_shr3_accum!(s, v2);
                sq_shr3_accum!(s, v3);
                s
            };

            // Pass 2: views (2, 3, 5, 7) (all 32 blocks warm in L1D).
            {
                let b0 = vld1q_s16(bias_ptr);
                let b1 = vld1q_s16(bias_ptr.add(8));
                let mut v4 = (b0, b1);
                let mut v5 = (b0, b1);
                let mut v6 = (b0, b1);
                let mut v7 = (b0, b1);

                for p in 0..32 {
                    let base = w_ptr.add(*base_off.0.get_unchecked(p) as usize);
                    let offs = PASS2_OFFS.get_unchecked(p);
                    accum_row!(base.add(usize::from(offs[0])), v4);
                    accum_row!(base.add(usize::from(offs[1])), v5);
                    accum_row!(base.add(usize::from(offs[2])), v6);
                    accum_row!(base.add(usize::from(offs[3])), v7);
                }

                sq_shr3_accum!(sum, v4);
                sq_shr3_accum!(sum, v5);
                sq_shr3_accum!(sum, v6);
                sq_shr3_accum!(sum, v7);
            }

            [sum.0, sum.1]
        }
    }

    #[cfg(all(test, target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn forward_neon(
        &self,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::UNITS]>,
    ) {
        use std::arch::aarch64::*;

        unsafe {
            let [s0, s1] = self.forward_neon_16_pooled_u16_regs(pattern_feature);
            let out = vrshrn_high_n_u16::<8>(vrshrn_n_u16::<8>(s0), s1);
            vst1q_u8(output.0.as_mut_ptr().cast::<u8>(), out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::nrw1::test_util::NrwWriter;
    use crate::eval::nrw1::{d4_global_perm, d4_orbit_canon};
    use crate::eval::pattern_feature::{NUM_PATTERN_FEATURES, calc_pattern_size};

    fn test_pattern(seed: usize) -> PatternFeature {
        let mut pf = PatternFeature::new();
        for idx in 0..NUM_PATTERN_FEATURES {
            pf.set(idx, ((idx * seed + 17) % calc_pattern_size(idx)) as u16);
        }
        pf
    }

    fn reference_forward<const UNITS: usize, const POOL_SHIFT: u32>(
        compact_bias: &[i16; UNITS],
        compact_weights: &[i8],
        pf: &PatternFeature,
    ) -> [u8; UNITS] {
        let perm = d4_global_perm();
        let round = 1u32 << (POOL_SHIFT - 1);
        let mut out = [0u8; UNITS];
        for u in 0..UNITS {
            let mut pooled = 0u32;
            for sym in 0..NUM_D4_VIEWS {
                let mut acc = compact_bias[u];
                for p in 0..NUM_PATTERN_FEATURES {
                    let row = &perm[pf.row(p)];
                    let src_g = row[sym] as usize;
                    acc = acc.wrapping_add(i16::from(compact_weights[src_g * UNITS + u]));
                }
                let c = acc.clamp(0, ACTIVATION_MAX) as u32;
                pooled += (c * c + 4) >> 3;
            }
            out[u] = (((pooled + round) >> POOL_SHIFT).min(255)) as u8;
        }
        out
    }

    fn build_populated_weights<const UNITS: usize>(pfs: &[PatternFeature], salt: usize) -> Vec<i8> {
        let mut weights = vec![0i8; INPUT_FEATURE_DIMS * UNITS];
        let perm = d4_global_perm();
        for (k, pf) in pfs.iter().enumerate() {
            for p in 0..NUM_PATTERN_FEATURES {
                let g = pf.row(p);
                for (sym, &src_g) in perm[g].iter().enumerate() {
                    let src_g = src_g as usize;
                    for u in 0..UNITS {
                        weights[src_g * UNITS + u] = (((p * 31 + sym * 17 + u * 13 + k * 7 + salt)
                            % 251) as i32
                            - 125) as i8;
                    }
                }
            }
        }
        weights
    }

    #[test]
    fn compact_d4_table_pair_matches_reference_across_kernels() {
        // Include all-zero (palindrome / Klein-4 fixed point) plus varied non-symmetric patterns.
        let mut pfs = vec![PatternFeature::new()];
        for seed in [1, 37, 997, 4099, 65521] {
            pfs.push(test_pattern(seed));
        }

        let canon = d4_orbit_canon();
        let shared_bias: [i16; 32] =
            std::array::from_fn(|u| ((u as i16) * 19 - 120).clamp(-200, 300));
        let phased_bias: [i16; 32] =
            std::array::from_fn(|u| ((u as i16) * 13 - 90).clamp(-200, 300));
        let shared_weights = build_populated_weights::<32>(&pfs, 0);
        let phased_weights = build_populated_weights::<32>(&pfs, 73);

        let mut writer = NrwWriter::new();
        writer.write_i16(&shared_bias);
        writer.write_i8(&shared_weights);
        writer.write_i16(&phased_bias);
        writer.write_i8(&phased_weights);
        let bytes = writer.finish();

        let mut reader = NrwReader::new(&bytes).unwrap();
        let tables = CompactD4PairTable::load_phases::<1>(&mut reader).unwrap();
        let table = &tables[0];
        reader.expect_eof().unwrap();

        for (i, pf) in pfs.iter().enumerate() {
            let mut expected = [0u8; 64];
            expected[..32].copy_from_slice(&reference_forward::<32, 7>(
                &shared_bias,
                &shared_weights,
                pf,
            ));
            expected[32..].copy_from_slice(&reference_forward::<32, 7>(
                &phased_bias,
                &phased_weights,
                pf,
            ));

            let mut scalar_out = Align64::<[MaybeUninit<u8>; 64]>::uninit();
            table.forward_scalar(canon, pf, &mut scalar_out);
            assert_eq!(
                unsafe { scalar_out.assume_init_ref() }.0,
                expected,
                "scalar case {i}"
            );

            let mut dispatch_out = Align64::<[MaybeUninit<u8>; 64]>::uninit();
            table.forward(canon, pf, &mut dispatch_out);
            assert_eq!(
                unsafe { dispatch_out.assume_init_ref() }.0,
                expected,
                "dispatch case {i}"
            );

            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "avx512bw")
            ))]
            {
                let mut avx2_out = Align64::<[MaybeUninit<u8>; 64]>::uninit();
                unsafe { table.forward_avx2(canon, pf, &mut avx2_out) };
                assert_eq!(
                    unsafe { avx2_out.assume_init_ref() }.0,
                    expected,
                    "avx2 case {i}"
                );
            }

            #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
            {
                let mut avx512_out = Align64::<[MaybeUninit<u8>; 64]>::uninit();
                unsafe { table.forward_avx512(canon, pf, &mut avx512_out) };
                assert_eq!(
                    unsafe { avx512_out.assume_init_ref() }.0,
                    expected,
                    "avx512 case {i}"
                );
            }

            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                let mut neon_out = Align64::<[MaybeUninit<u8>; 64]>::uninit();
                unsafe { table.forward_neon(canon, pf, &mut neon_out) };
                assert_eq!(
                    unsafe { neon_out.assume_init_ref() }.0,
                    expected,
                    "neon case {i}"
                );
            }
        }
    }

    #[test]
    fn orbit_d4_small_table_matches_reference_across_kernels() {
        let mut pfs = vec![PatternFeature::new()];
        for seed in [1, 37, 997, 4099, 65521] {
            pfs.push(test_pattern(seed));
        }

        let bias: [i16; OrbitD4SmallTable::UNITS] =
            std::array::from_fn(|u| ((u as i16) * 19 - 120).clamp(-200, 300));
        let weights = build_populated_weights::<{ OrbitD4SmallTable::UNITS }>(&pfs, 0);

        let mut writer = NrwWriter::new();
        writer.write_i16(&bias);
        writer.write_i8(&weights);
        let bytes = writer.finish();
        let mut reader = NrwReader::new(&bytes).unwrap();
        let table = OrbitD4SmallTable::load(&mut reader).unwrap();
        reader.expect_eof().unwrap();

        for (i, pf) in pfs.iter().enumerate() {
            let expected =
                reference_forward::<{ OrbitD4SmallTable::UNITS }, 8>(&bias, &weights, pf);

            let mut scalar_out = Align64::<[MaybeUninit<u8>; OrbitD4SmallTable::UNITS]>::uninit();
            table.forward_scalar(pf, &mut scalar_out);
            assert_eq!(
                unsafe { scalar_out.assume_init_ref() }.0,
                expected,
                "scalar case {i}"
            );

            let mut dispatch_out = Align64::<[MaybeUninit<u8>; OrbitD4SmallTable::UNITS]>::uninit();
            table.forward(pf, &mut dispatch_out);
            assert_eq!(
                unsafe { dispatch_out.assume_init_ref() }.0,
                expected,
                "dispatch case {i}"
            );

            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "avx512bw")
            ))]
            {
                let mut avx2_out = Align64::<[MaybeUninit<u8>; OrbitD4SmallTable::UNITS]>::uninit();
                unsafe { table.forward_avx2(pf, &mut avx2_out) };
                assert_eq!(
                    unsafe { avx2_out.assume_init_ref() }.0,
                    expected,
                    "avx2 case {i}"
                );
            }

            #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
            {
                let mut avx512_out =
                    Align64::<[MaybeUninit<u8>; OrbitD4SmallTable::UNITS]>::uninit();
                unsafe { table.forward_avx512(pf, &mut avx512_out) };
                assert_eq!(
                    unsafe { avx512_out.assume_init_ref() }.0,
                    expected,
                    "avx512 case {i}"
                );
            }

            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                let mut neon_out = Align64::<[MaybeUninit<u8>; OrbitD4SmallTable::UNITS]>::uninit();
                unsafe { table.forward_neon(pf, &mut neon_out) };
                assert_eq!(
                    unsafe { neon_out.assume_init_ref() }.0,
                    expected,
                    "neon case {i}"
                );
            }
        }
    }
}
