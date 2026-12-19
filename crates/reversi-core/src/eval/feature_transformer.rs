//! Shared 8-view D4-equivariant sparse feature transformers (`CompactD4PairTable`, `OrbitD4SmallTable`).
//!
//! Both tables group weights by D4 pattern orbits so all 8 symmetry views of a pattern
//! live in a single contiguous block:
//! - Main network (`CompactD4PairTable`, 32+32 units interleaved = 64 B/row):
//!   canonical orbit-grouped 512 B (256 B for diagonals) blocks (~74.3 MiB/phase, 32 block lookups).
//! - Small network (`OrbitD4SmallTable`, 16 units = 16 B/view, 32 B/pair):
//!   `val`-indexed `r^2`-paired 128 B (64 B for diagonals) blocks (~30.0 MiB shared across plies).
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
    D4DigitRemaps, D4OrbitCanon, FLIP_H10_PAIRS, KLEIN8_ORBITS, NrwReader, POW3_8, POW3_9, POW3_10,
    REV8_PAIRS, REV9_ADJ_PAIRS, REV10_PAIRS, TR9_PAIRS,
};
use crate::eval::pattern_feature::{INPUT_FEATURE_DIMS, PATTERN_FEATURE_OFFSETS, PatternFeature};
use crate::util::align::Align64;
use crate::util::aligned_buffer::AlignedBuffer;

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
const ACTIVATION_MAX: i16 = 255;

/// Permutes 64 `biases` into the AVX-512 lane order accumulated by `unpack + maddubs`
/// so `packus_epi16` restores natural `[0..64]` order without shuffles.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
fn permute_biases_avx512(biases: &Align64<[i16; 64]>) -> Align64<[i16; 64]> {
    let mut out = Align64([0i16; 64]);
    for lane in 0..4 {
        out[lane * 8..lane * 8 + 8].copy_from_slice(&biases[lane * 16..lane * 16 + 8]);
        out[32 + lane * 8..32 + lane * 8 + 8]
            .copy_from_slice(&biases[lane * 16 + 8..lane * 16 + 16]);
    }
    out
}

/// Permutes 32 `biases` into the AVX2 lane order accumulated by `unpack + maddubs`
/// so `packus_epi16` restores natural `[0..32]` order without shuffles.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(target_feature = "avx512bw")
))]
fn permute_biases_avx2(biases: &Align64<[i16; 32]>) -> Align64<[i16; 32]> {
    let mut out = Align64([0i16; 32]);
    out[0..8].copy_from_slice(&biases[0..8]);
    out[8..16].copy_from_slice(&biases[16..24]);
    out[16..24].copy_from_slice(&biases[8..16]);
    out[24..32].copy_from_slice(&biases[24..32]);
    out
}

/// Row offsets (in 64-byte rows) of each D4 orbit group in [`CompactD4PairTable::weights`].
mod pair_layout {
    use super::*;

    pub(super) const G0_OFF: usize = 0; // 0..4: REV10_PAIRS * 8
    pub(super) const G1_OFF: usize = G0_OFF + REV10_PAIRS * 8; // 4..12: POW3_10 * 8
    pub(super) const G2_OFF: usize = G1_OFF + POW3_10 * 8; // 12..16: FLIP_H10_PAIRS * 8
    pub(super) const G3_OFF: usize = G2_OFF + FLIP_H10_PAIRS * 8; // 16..20: TR9_PAIRS * 8
    pub(super) const G4_OFF: usize = G3_OFF + TR9_PAIRS * 8; // 20..24: TR9_PAIRS * 8
    pub(super) const G5_OFF: usize = G4_OFF + TR9_PAIRS * 8; // 24..28: REV9_ADJ_PAIRS * 8
    pub(super) const G6_OFF: usize = G5_OFF + REV9_ADJ_PAIRS * 8; // 28..30: REV8_PAIRS * 4
    // G7 needs 512-byte block offsets so XOR changes only the slot bits.
    pub(super) const G7_OFF: usize = (G6_OFF + REV8_PAIRS * 4).next_multiple_of(8); // 30..32: KLEIN8_ORBITS * 8
    pub(super) const TOTAL_ROWS: usize = G7_OFF + KLEIN8_ORBITS * 8;

    /// Byte offsets of each group's start inside `weights` (each row = 64 B).
    pub(super) const G0_BYTE: u32 = (G0_OFF * 64) as u32;
    pub(super) const G1_BYTE: u32 = (G1_OFF * 64) as u32;
    pub(super) const G2_BYTE: u32 = (G2_OFF * 64) as u32;
    pub(super) const G3_BYTE: u32 = (G3_OFF * 64) as u32;
    pub(super) const G4_BYTE: u32 = (G4_OFF * 64) as u32;
    pub(super) const G5_BYTE: u32 = (G5_OFF * 64) as u32;
    pub(super) const G6_BYTE: u32 = (G6_OFF * 64) as u32;
    pub(super) const G7_BYTE: u32 = (G7_OFF * 64) as u32;

    /// In-block slot permutations (`old_slot -> new_slot`) placing every `r^2` view pair
    /// `(0, 2), (1, 3), (4, 5), (6, 7)` into adjacent 64-byte slots (`{0,1}`, `{2,3}`,
    /// `{4,5}`, `{6,7}`) — i.e., one single 128-byte cache line per pair — while preserving
    /// canonical flip XOR equivariance (`perm[x ^ 4] == perm[x] ^ 4`).
    pub(super) const PERM_G025: [usize; 8] = [0, 5, 2, 7, 4, 1, 6, 3];
    pub(super) const PERM_G134: [usize; 8] = [0, 2, 3, 1, 4, 6, 7, 5];

    /// Per-pattern, per-view byte offset within its 512 B (or 256 B for G6) orbit block.
    ///
    /// Combined with `base_off[p]` via XOR:
    /// `row_byte_off = base_off[p] ^ VIEW_SLOT_BYTES[p][v]`.
    /// For G0..G5 (`p < 28`), every `r^2` pair `(0, 2), (1, 3), (4, 5), (6, 7)` occupies
    /// the two halves (`+0` and `+64`) of a single 128-byte-aligned cache line.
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
        const fn slots_perm(s: [u16; 8], perm: [usize; 8]) -> [u16; 8] {
            slots([
                perm[s[0] as usize] as u16,
                perm[s[1] as usize] as u16,
                perm[s[2] as usize] as u16,
                perm[s[3] as usize] as u16,
                perm[s[4] as usize] as u16,
                perm[s[5] as usize] as u16,
                perm[s[6] as usize] as u16,
                perm[s[7] as usize] as u16,
            ])
        }
        [
            // G0: 0..4 (same=0..4, flip=4..8, permuted by PERM_G025)
            slots_perm([0, 3, 5, 6, 1, 4, 2, 7], PERM_G025),
            slots_perm([1, 2, 4, 7, 0, 5, 3, 6], PERM_G025),
            slots_perm([2, 4, 7, 1, 6, 3, 0, 5], PERM_G025),
            slots_perm([3, 5, 6, 0, 7, 2, 1, 4], PERM_G025),
            // G1: 4..12 (permuted by PERM_G134)
            slots_perm([0, 6, 3, 5, 2, 1, 4, 7], PERM_G134),
            slots_perm([1, 7, 2, 4, 3, 0, 5, 6], PERM_G134),
            slots_perm([2, 4, 1, 7, 0, 3, 6, 5], PERM_G134),
            slots_perm([3, 5, 0, 6, 1, 2, 7, 4], PERM_G134),
            slots_perm([4, 1, 7, 2, 5, 6, 0, 3], PERM_G134),
            slots_perm([5, 0, 6, 3, 4, 7, 1, 2], PERM_G134),
            slots_perm([6, 3, 5, 0, 7, 4, 2, 1], PERM_G134),
            slots_perm([7, 2, 4, 1, 6, 5, 3, 0], PERM_G134),
            // G2: 12..16 (inner 2x4 + edge center, permuted by PERM_G025)
            slots_perm([0, 3, 5, 6, 1, 4, 2, 7], PERM_G025),
            slots_perm([1, 2, 4, 7, 0, 5, 3, 6], PERM_G025),
            slots_perm([2, 4, 7, 1, 6, 3, 0, 5], PERM_G025),
            slots_perm([3, 5, 6, 0, 7, 2, 1, 4], PERM_G025),
            // G3: 16..20 (corner 3x3, permuted by PERM_G134)
            slots_perm([0, 5, 3, 6, 2, 1, 4, 7], PERM_G134),
            slots_perm([1, 7, 2, 4, 3, 0, 6, 5], PERM_G134),
            slots_perm([2, 4, 1, 7, 0, 3, 5, 6], PERM_G134),
            slots_perm([3, 6, 0, 5, 1, 2, 7, 4], PERM_G134),
            // G4: 20..24 (inner 3x3, permuted by PERM_G134)
            slots_perm([0, 5, 3, 6, 2, 1, 4, 7], PERM_G134),
            slots_perm([1, 7, 2, 4, 3, 0, 6, 5], PERM_G134),
            slots_perm([2, 4, 1, 7, 0, 3, 5, 6], PERM_G134),
            slots_perm([3, 6, 0, 5, 1, 2, 7, 4], PERM_G134),
            // G5: 24..28 (adjacent diagonals + edge A-squares, permuted by PERM_G025)
            slots_perm([0, 3, 5, 6, 7, 2, 1, 4], PERM_G025),
            slots_perm([1, 2, 4, 7, 6, 3, 0, 5], PERM_G025),
            slots_perm([2, 4, 7, 1, 5, 0, 6, 3], PERM_G025),
            slots_perm([3, 5, 6, 0, 4, 1, 7, 2], PERM_G025),
            // G6: 28..30 (diagonals, same=0..2, flip=2..4)
            slots([0, 1, 2, 3, 3, 1, 0, 2]),
            slots([1, 2, 3, 0, 2, 0, 3, 1]),
            // G7: 30..32 (center 2x4, I=0..2, H=2..4, V=4..6, R=6..8)
            slots([0, 5, 6, 3, 4, 2, 1, 7]),
            slots([1, 2, 7, 4, 3, 5, 0, 6]),
        ]
    };

    /// Resolves the 32 orbit-block base byte offsets (with canonical flip/sub-orbit bits
    /// folded into the low bits so `base_off[p] ^ VIEW_SLOT_BYTES[p][v]` yields view `v`).
    ///
    /// # Safety
    ///
    /// Every element of `pattern_feature` must be strictly less than its pattern's
    /// base-3 domain size.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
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
                        .rev_10_edge2x()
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
                        .flip_h_10_inner()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G2_BYTE + (e << 8);
            }
            for p in 16..20 {
                let e = u32::from(
                    *canon
                        .transpose_3x3()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G3_BYTE + (e << 8);
            }
            for p in 20..24 {
                let e = u32::from(
                    *canon
                        .transpose_3x3()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G4_BYTE + (e << 8);
            }
            for p in 24..28 {
                let e = u32::from(
                    *canon
                        .rev_9_adj_diag()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G5_BYTE + (e << 8);
            }
            for p in 28..30 {
                let e = u32::from(*canon.rev_8().get_unchecked(usize::from(pattern_feature[p])));
                base_off.0[p] = G6_BYTE + (e << 7);
            }
            for p in 30..32 {
                let e = u32::from(
                    *canon
                        .klein_2x4()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                base_off.0[p] = G7_BYTE + (e << 7);
            }
            base_off
        }
    }
}

/// One main-network phase with `[shared[g], phased[g]]` in each 64-byte row.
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
        let shared_biases_simd = permute_biases_avx2(&shared_biases);

        let remaps = D4DigitRemaps::build();
        let mut phased_weights = vec![0i8; INPUT_FEATURE_DIMS * Self::UNITS];
        let mut tables = Vec::with_capacity(N);

        for _ in 0..N {
            let mut phased_biases = Align64([0i16; Self::UNITS]);
            reader.read_rice_i16(&mut phased_biases.0)?;
            reader.read_rice_i8(&mut phased_weights)?;

            let mut weights =
                AlignedBuffer::<i8>::zeroed(pair_layout::TOTAL_ROWS * Self::ROW_WIDTH);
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
                permute_biases_avx512(&combined)
            };

            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "avx512bw")
            ))]
            let phased_biases_simd = permute_biases_avx2(&phased_biases);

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

        let pack_inv4 =
            |dst: &mut [i8], group_off: usize, base_pat: usize, remap: &[u32], perm: [usize; 8]| {
                let mut pair_id = 0usize;
                for (val, &alt_u32) in remap.iter().enumerate() {
                    let alt = alt_u32 as usize;
                    if val <= alt {
                        let row = group_off + pair_id * 8;
                        for k in 0..4 {
                            write_row(dst, row + perm[k], base_pat + k, val);
                            write_row(dst, row + perm[4 + k], base_pat + k, alt);
                        }
                        pair_id += 1;
                    }
                }
            };

        // G0: 0..4 (edge + 2X, 10-sq)
        pack_inv4(
            dst,
            pair_layout::G0_OFF,
            0,
            &remaps.rev_10_edge2x,
            pair_layout::PERM_G025,
        );

        // G1: 4..12 (edge 2x5, 10-sq, identity digit map)
        for val in 0..POW3_10 {
            let row = pair_layout::G1_OFF + val * 8;
            for k in 0..8 {
                write_row(dst, row + pair_layout::PERM_G134[k], 4 + k, val);
            }
        }

        // G2: 12..16 (inner 2x4 + edge center, 10-sq)
        pack_inv4(
            dst,
            pair_layout::G2_OFF,
            12,
            &remaps.flip_h_10_inner,
            pair_layout::PERM_G025,
        );

        // G3: 16..20 (corner 3x3, 9-sq) and G4: 20..24 (inner 3x3, 9-sq)
        pack_inv4(
            dst,
            pair_layout::G3_OFF,
            16,
            &remaps.transpose_3x3,
            pair_layout::PERM_G134,
        );
        pack_inv4(
            dst,
            pair_layout::G4_OFF,
            20,
            &remaps.transpose_3x3,
            pair_layout::PERM_G134,
        );

        // G5: 24..28 (adjacent diagonals + edge A-squares, 9-sq)
        pack_inv4(
            dst,
            pair_layout::G5_OFF,
            24,
            &remaps.rev_9_adj_diag,
            pair_layout::PERM_G025,
        );

        // G6: 28..30 (diagonals, 8-sq, 4 rows/block)
        {
            let mut pair_id = 0usize;
            for (val, &alt_u32) in remaps.rev_8.iter().enumerate() {
                let alt = alt_u32 as usize;
                if val <= alt {
                    let row = pair_layout::G6_OFF + pair_id * 4;
                    write_row(dst, row, 28, val);
                    write_row(dst, row + 1, 29, val);
                    write_row(dst, row + 2, 28, alt);
                    write_row(dst, row + 3, 29, alt);
                    pair_id += 1;
                }
            }
        }

        // G7: 30..32 (center 2x4, 8-sq, Klein-4 orbits)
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
                let row = pair_layout::G7_OFF + orbit_id * 8;
                for (sub, &v) in g.iter().enumerate() {
                    visited[v] = true;
                    write_row(dst, row + sub * 2, 30, v);
                    write_row(dst, row + sub * 2 + 1, 31, v);
                }
                orbit_id += 1;
            }
        }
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
    ) -> Align64<[u8; Self::ROW_WIDTH]> {
        let mut output = Align64::uninit();
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx512bw") => {
                // SAFETY: `avx512bw` is statically enabled.
                unsafe { self.forward_avx512(canon, pattern_feature, &mut output) };
            }
            all(target_arch = "x86_64", target_feature = "avx2") => {
                // SAFETY: `avx2` is statically enabled.
                unsafe { self.forward_avx2(canon, pattern_feature, &mut output) };
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                // SAFETY: `neon` is statically enabled.
                unsafe { self.forward_neon(canon, pattern_feature, &mut output) };
            }
            _ => {
                self.forward_scalar(canon, pattern_feature, &mut output);
            }
        }
        // SAFETY: Every kernel initializes both 32-byte halves.
        unsafe { *output.assume_init_ref() }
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
                + (u32::from(canon.rev_10_edge2x()[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 4..12 {
            base_off[p] = pair_layout::G1_BYTE + (u32::from(pattern_feature[p]) << 9);
        }
        for p in 12..16 {
            base_off[p] = pair_layout::G2_BYTE
                + (u32::from(canon.flip_h_10_inner()[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 16..20 {
            base_off[p] = pair_layout::G3_BYTE
                + (u32::from(canon.transpose_3x3()[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 20..24 {
            base_off[p] = pair_layout::G4_BYTE
                + (u32::from(canon.transpose_3x3()[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 24..28 {
            base_off[p] = pair_layout::G5_BYTE
                + (u32::from(canon.rev_9_adj_diag()[usize::from(pattern_feature[p])]) << 8);
        }
        for p in 28..30 {
            base_off[p] = pair_layout::G6_BYTE
                + (u32::from(canon.rev_8()[usize::from(pattern_feature[p])]) << 7);
        }
        for p in 30..32 {
            base_off[p] = pair_layout::G7_BYTE
                + (u32::from(canon.klein_2x4()[usize::from(pattern_feature[p])]) << 7);
        }

        let mut biases = [0i16; Self::ROW_WIDTH];
        biases[..Self::UNITS].copy_from_slice(&self.shared_biases.0);
        biases[Self::UNITS..].copy_from_slice(&self.phased_biases.0);
        let (rows, _) = self.weights.as_slice().as_chunks::<{ Self::ROW_WIDTH }>();
        // Eight rounded squares plus the final rounding bias fit in u16 (8 * 8128 + 64).
        let mut pooled = [64u16; Self::ROW_WIDTH];
        for v in 0..NUM_D4_VIEWS {
            let mut acc = biases;
            for (&b, slots) in base_off.iter().zip(&pair_layout::VIEW_SLOT_BYTES) {
                let row = &rows[(b ^ u32::from(slots[v])) as usize / Self::ROW_WIDTH];
                for u in 0..Self::ROW_WIDTH {
                    acc[u] = acc[u].wrapping_add(i16::from(row[u]));
                }
            }
            for (sum, x) in pooled.iter_mut().zip(acc) {
                let c = x.clamp(0, ACTIVATION_MAX) as u16;
                *sum += (c * c + 4) >> 3;
            }
        }
        for (out, sum) in output.0.iter_mut().zip(pooled) {
            out.write((sum >> 7).min(255) as u8);
        }
    }

    /// Evaluates `(shared, phased)` using AVX-512BW into `output[0..32]` and `output[32..64]`.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `avx512bw` enabled and `pattern_feature` must
    /// contain valid in-range pattern feature values.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        any(
            test,
            not(all(target_feature = "avx512vl", target_feature = "avx512vnni"))
        )
    ))]
    #[target_feature(enable = "avx512bw")]
    unsafe fn forward_avx512(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
        output: &mut Align64<[MaybeUninit<u8>; Self::ROW_WIDTH]>,
    ) {
        // SAFETY: `avx512bw` is enabled by this function's `target_feature` attribute.
        unsafe { self.forward_avx512_inline(canon, pattern_feature, output) }
    }

    /// Accumulates all eight D4 views in one pass so each pattern pair's
    /// base offsets and weight blocks are used together.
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
            let w_ptr = self.weights.as_ptr();
            let mut base_off = [0u32; 32];

            // Compute base offsets in scalar GPRs (avoiding LLVM's serial vpinsrw/vpextrd chain)
            // and prefetch the 16 largest orbit blocks (G0..G2: 10-square patterns) in consumption
            // order. Limiting upfront prefetches to 16 keeps them well within the L1D MAB budget;
            // adding 9-square blocks (G3..G5) regresses both single- and multi-threaded throughput.
            for p in 0..4 {
                let e = u32::from(
                    *canon
                        .rev_10_edge2x()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                let off = pair_layout::G0_BYTE + (e << 8);
                *base_off.get_unchecked_mut(p) = off;
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(off as usize));
            }
            for p in 4..12 {
                let off = pair_layout::G1_BYTE + (u32::from(pattern_feature[p]) << 9);
                *base_off.get_unchecked_mut(p) = off;
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(off as usize));
            }
            for p in 12..16 {
                let e = u32::from(
                    *canon
                        .flip_h_10_inner()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                let off = pair_layout::G2_BYTE + (e << 8);
                *base_off.get_unchecked_mut(p) = off;
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(off as usize));
            }
            for p in 16..20 {
                let e = u32::from(
                    *canon
                        .transpose_3x3()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                *base_off.get_unchecked_mut(p) = pair_layout::G3_BYTE + (e << 8);
            }
            for p in 20..24 {
                let e = u32::from(
                    *canon
                        .transpose_3x3()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                *base_off.get_unchecked_mut(p) = pair_layout::G4_BYTE + (e << 8);
            }
            for p in 24..28 {
                let e = u32::from(
                    *canon
                        .rev_9_adj_diag()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                *base_off.get_unchecked_mut(p) = pair_layout::G5_BYTE + (e << 8);
            }
            for p in 28..30 {
                let e = u32::from(*canon.rev_8().get_unchecked(usize::from(pattern_feature[p])));
                *base_off.get_unchecked_mut(p) = pair_layout::G6_BYTE + (e << 7);
            }
            for p in 30..32 {
                let e = u32::from(
                    *canon
                        .klein_2x4()
                        .get_unchecked(usize::from(pattern_feature[p])),
                );
                *base_off.get_unchecked_mut(p) = pair_layout::G7_BYTE + (e << 7);
            }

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

            let (mut lo0, mut hi0) = (b_lo, b_hi);
            let (mut lo1, mut hi1) = (b_lo, b_hi);
            let (mut lo2, mut hi2) = (b_lo, b_hi);
            let (mut lo3, mut hi3) = (b_lo, b_hi);
            let (mut lo4, mut hi4) = (b_lo, b_hi);
            let (mut lo5, mut hi5) = (b_lo, b_hi);
            let (mut lo6, mut hi6) = (b_lo, b_hi);
            let (mut lo7, mut hi7) = (b_lo, b_hi);

            macro_rules! accum_pair {
                ($pair:expr) => {{
                    let b0 = *base_off.get_unchecked($pair * 2);
                    let b1 = *base_off.get_unchecked($pair * 2 + 1);
                    let s0 = pair_layout::VIEW_SLOT_BYTES.get_unchecked($pair * 2);
                    let s1 = pair_layout::VIEW_SLOT_BYTES.get_unchecked($pair * 2 + 1);
                    accum_view!(b0, b1, s0, s1, 0, lo0, hi0);
                    accum_view!(b0, b1, s0, s1, 1, lo1, hi1);
                    accum_view!(b0, b1, s0, s1, 2, lo2, hi2);
                    accum_view!(b0, b1, s0, s1, 3, lo3, hi3);
                    accum_view!(b0, b1, s0, s1, 4, lo4, hi4);
                    accum_view!(b0, b1, s0, s1, 5, lo5, hi5);
                    accum_view!(b0, b1, s0, s1, 6, lo6, hi6);
                    accum_view!(b0, b1, s0, s1, 7, lo7, hi7);
                }};
            }

            // Consume the hot 8-square blocks (G6..G7) first so the upfront G0..G2 prefetches
            // have time to arrive, then roll prefetches for the 9-square blocks (G3..G5).
            for pair in 14..16 {
                accum_pair!(pair);
            }
            for pair in 0..6 {
                let nb0 = *base_off.get_unchecked((pair + 8) * 2);
                let nb1 = *base_off.get_unchecked((pair + 8) * 2 + 1);
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(nb0 as usize));
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(nb1 as usize));
                accum_pair!(pair);
            }
            for pair in 6..14 {
                accum_pair!(pair);
            }

            let sum_lo0 = _mm512_add_epi16(
                _mm512_add_epi16(sq_shr3!(lo0), sq_shr3!(lo1)),
                _mm512_add_epi16(sq_shr3!(lo2), sq_shr3!(lo3)),
            );
            let sum_hi0 = _mm512_add_epi16(
                _mm512_add_epi16(sq_shr3!(hi0), sq_shr3!(hi1)),
                _mm512_add_epi16(sq_shr3!(hi2), sq_shr3!(hi3)),
            );
            let sum_lo1 = _mm512_add_epi16(
                _mm512_add_epi16(sq_shr3!(lo4), sq_shr3!(lo5)),
                _mm512_add_epi16(sq_shr3!(lo6), sq_shr3!(lo7)),
            );
            let sum_hi1 = _mm512_add_epi16(
                _mm512_add_epi16(sq_shr3!(hi4), sq_shr3!(hi5)),
                _mm512_add_epi16(sq_shr3!(hi6), sq_shr3!(hi7)),
            );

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

    /// Evaluates `(shared, phased)` using AVX2 into `output[0..32]` and `output[32..64]`.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `avx2` enabled and `pattern_feature` must
    /// contain valid in-range pattern feature values.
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
            // Prefetch only the shared half because both halves share a cache line.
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
                    for pair in 0..11 {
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
                    for pair in 11..16 {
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

    /// Returns the pooled activations in four NEON registers for L1, in order
    /// `[shared[0..16], shared[16..32], phased[0..16], phased[16..32]]`.
    ///
    /// Pairing `r^2`-related views `(0, 2), (6, 7), (4, 5), (1, 3)` with the
    /// in-block slot layout places both rows of every G0..G5 visit (112 of 128
    /// visits) in a single 128-byte cache line with a shared base pointer and
    /// immediate `ldp` offsets.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `neon` enabled and `pattern_feature` must
    /// contain valid in-range pattern feature values.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(crate) unsafe fn forward_neon_regs(
        &self,
        canon: &D4OrbitCanon,
        pattern_feature: &PatternFeature,
    ) -> [std::arch::aarch64::uint8x16_t; 4] {
        use std::arch::aarch64::*;
        use std::hint::{Locality, prefetch_read};

        const {
            assert!(pair_layout::G0_BYTE % 512 == 0);
            assert!(pair_layout::G1_BYTE % 512 == 0);
            assert!(pair_layout::G2_BYTE % 512 == 0);
            assert!(pair_layout::G3_BYTE % 512 == 0);
            assert!(pair_layout::G4_BYTE % 512 == 0);
            assert!(pair_layout::G5_BYTE % 512 == 0);
            assert!(pair_layout::G6_BYTE % 256 == 0);
            assert!(pair_layout::G7_BYTE % 512 == 0);

            let pairs = [(0usize, 2usize), (6, 7), (4, 5), (1, 3)];
            let mut p = 0;
            while p < 28 {
                let mut i = 0;
                while i < 4 {
                    let (va, vb) = pairs[i];
                    let sa = pair_layout::VIEW_SLOT_BYTES[p][va];
                    let sb = pair_layout::VIEW_SLOT_BYTES[p][vb];
                    assert!((sa ^ sb) == 64);
                    assert!((sa & !127) == (sb & !127));
                    i += 1;
                }
                p += 1;
            }
        }

        unsafe {
            let w_ptr = self.weights.as_ptr();
            let mut base_off = [MaybeUninit::<u32>::uninit(); 32];
            let bo_mut = base_off.as_mut_ptr().cast::<u32>();

            // Compute G0..G2 (10-square) base offsets in scalar GPRs and immediately
            // prefetch each pattern's Pass-0 128-byte cache line (which holds both
            // views 0 and 2 thanks to the r^2-paired slot layout).
            macro_rules! store_and_pf_pass0 {
                ($p:literal, $group_ptr:expr, $group_byte:expr, $rel:expr) => {{
                    const SA: u32 = pair_layout::VIEW_SLOT_BYTES[$p][0] as u32;
                    const HI_MASK: u32 = if $p >= 4 && $p < 12 { 0 } else { 0x100 };
                    const LINE_HI: u32 = SA & HI_MASK;
                    const LINE_LO: usize = (SA & !HI_MASK & !0x7f) as usize;
                    let rel: u32 = $rel;
                    bo_mut.add($p).write($group_byte + rel);
                    prefetch_read(
                        $group_ptr.add((rel ^ LINE_HI) as usize).add(LINE_LO),
                        Locality::L1,
                    );
                }};
            }

            let rev10 = canon.rev_10_edge2x();
            store_and_pf_pass0!(
                0,
                w_ptr,
                pair_layout::G0_BYTE,
                u32::from(*rev10.get_unchecked(usize::from(pattern_feature[0]))) << 8
            );
            store_and_pf_pass0!(
                1,
                w_ptr,
                pair_layout::G0_BYTE,
                u32::from(*rev10.get_unchecked(usize::from(pattern_feature[1]))) << 8
            );
            store_and_pf_pass0!(
                2,
                w_ptr,
                pair_layout::G0_BYTE,
                u32::from(*rev10.get_unchecked(usize::from(pattern_feature[2]))) << 8
            );
            store_and_pf_pass0!(
                3,
                w_ptr,
                pair_layout::G0_BYTE,
                u32::from(*rev10.get_unchecked(usize::from(pattern_feature[3]))) << 8
            );

            let g1_ptr = w_ptr.add(pair_layout::G1_BYTE as usize);
            store_and_pf_pass0!(
                4,
                g1_ptr,
                pair_layout::G1_BYTE,
                u32::from(pattern_feature[4]) << 9
            );
            store_and_pf_pass0!(
                5,
                g1_ptr,
                pair_layout::G1_BYTE,
                u32::from(pattern_feature[5]) << 9
            );
            store_and_pf_pass0!(
                6,
                g1_ptr,
                pair_layout::G1_BYTE,
                u32::from(pattern_feature[6]) << 9
            );
            store_and_pf_pass0!(
                7,
                g1_ptr,
                pair_layout::G1_BYTE,
                u32::from(pattern_feature[7]) << 9
            );
            store_and_pf_pass0!(
                8,
                g1_ptr,
                pair_layout::G1_BYTE,
                u32::from(pattern_feature[8]) << 9
            );
            store_and_pf_pass0!(
                9,
                g1_ptr,
                pair_layout::G1_BYTE,
                u32::from(pattern_feature[9]) << 9
            );
            store_and_pf_pass0!(
                10,
                g1_ptr,
                pair_layout::G1_BYTE,
                u32::from(pattern_feature[10]) << 9
            );
            store_and_pf_pass0!(
                11,
                g1_ptr,
                pair_layout::G1_BYTE,
                u32::from(pattern_feature[11]) << 9
            );

            let fliph10 = canon.flip_h_10_inner();
            let g2_ptr = w_ptr.add(pair_layout::G2_BYTE as usize);
            store_and_pf_pass0!(
                12,
                g2_ptr,
                pair_layout::G2_BYTE,
                u32::from(*fliph10.get_unchecked(usize::from(pattern_feature[12]))) << 8
            );
            store_and_pf_pass0!(
                13,
                g2_ptr,
                pair_layout::G2_BYTE,
                u32::from(*fliph10.get_unchecked(usize::from(pattern_feature[13]))) << 8
            );
            store_and_pf_pass0!(
                14,
                g2_ptr,
                pair_layout::G2_BYTE,
                u32::from(*fliph10.get_unchecked(usize::from(pattern_feature[14]))) << 8
            );
            store_and_pf_pass0!(
                15,
                g2_ptr,
                pair_layout::G2_BYTE,
                u32::from(*fliph10.get_unchecked(usize::from(pattern_feature[15]))) << 8
            );

            // Compute hot 8-square offsets (G6..G7) scalar and keep them in locals for Pass 0
            // so Pass 0 consumes them immediately without a stack store-to-load round-trip.
            let rev8 = canon.rev_8();
            let b28 = pair_layout::G6_BYTE
                + (u32::from(*rev8.get_unchecked(usize::from(pattern_feature[28]))) << 7);
            let b29 = pair_layout::G6_BYTE
                + (u32::from(*rev8.get_unchecked(usize::from(pattern_feature[29]))) << 7);
            let klein = canon.klein_2x4();
            let b30 = pair_layout::G7_BYTE
                + (u32::from(*klein.get_unchecked(usize::from(pattern_feature[30]))) << 7);
            let b31 = pair_layout::G7_BYTE
                + (u32::from(*klein.get_unchecked(usize::from(pattern_feature[31]))) << 7);
            bo_mut.add(28).write(b28);
            bo_mut.add(29).write(b29);
            bo_mut.add(30).write(b30);
            bo_mut.add(31).write(b31);

            // Anchor `bo_ptr` so LLVM keeps `base_off` as a compact 128-byte stack array
            // across passes instead of hoisting and spilling 150+ 64-bit row pointers.
            let mut bo_ptr = bo_mut.cast_const();
            std::arch::asm!(
                "/* {0} */",
                inout(reg) bo_ptr,
                options(nostack),
            );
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

            macro_rules! accum_pat_b {
                ($p:literal, $b:expr, $va:literal, $vb:literal, $next_va:expr, $s_va:ident, $p_va:ident, $s_vb:ident, $p_vb:ident) => {{
                    const SA: u32 = pair_layout::VIEW_SLOT_BYTES[$p][$va] as u32;
                    const SB: u32 = pair_layout::VIEW_SLOT_BYTES[$p][$vb] as u32;
                    const HI_MASK: u32 = if $p >= 4 && $p < 12 {
                        0
                    } else if $p >= 28 {
                        0x180
                    } else {
                        0x100
                    };
                    const SA_HI: u32 = SA & HI_MASK;
                    const SA_LO: usize = (SA & !HI_MASK) as usize;
                    const SB_HI: u32 = SB & HI_MASK;
                    const SB_LO: usize = (SB & !HI_MASK) as usize;

                    let b: u32 = $b;
                    if SA_HI == SB_HI {
                        let base = w_ptr.add((b ^ SA_HI) as usize);
                        if let Some(nva) = $next_va {
                            let nsa = pair_layout::VIEW_SLOT_BYTES[$p][nva] as u32;
                            let nhi = nsa & HI_MASK;
                            let nlo = (nsa & !HI_MASK & !0x7f) as usize;
                            if nhi == SA_HI {
                                prefetch_read(base.add(nlo), Locality::L1);
                            } else {
                                prefetch_read(w_ptr.add((b ^ nhi) as usize).add(nlo), Locality::L1);
                            }
                        }
                        accum_row64!(base.add(SA_LO), $s_va, $p_va);
                        accum_row64!(base.add(SB_LO), $s_vb, $p_vb);
                    } else {
                        let base_a = w_ptr.add((b ^ SA_HI) as usize);
                        let base_b = w_ptr.add((b ^ SB_HI) as usize);
                        accum_row64!(base_a.add(SA_LO), $s_va, $p_va);
                        accum_row64!(base_b.add(SB_LO), $s_vb, $p_vb);
                    }
                }};
            }

            macro_rules! accum_pat {
                ($p:literal, $va:literal, $vb:literal, $next_va:expr, $s_va:ident, $p_va:ident, $s_vb:ident, $p_vb:ident) => {{
                    accum_pat_b!(
                        $p,
                        *bo_ptr.add($p),
                        $va,
                        $vb,
                        $next_va,
                        $s_va,
                        $p_va,
                        $s_vb,
                        $p_vb
                    );
                }};
            }

            macro_rules! sq_shr3_init {
                ($v:expr) => {{
                    let c0 = vqmovun_s16($v.0);
                    let c1 = vqmovun_s16($v.1);
                    let c2 = vqmovun_s16($v.2);
                    let c3 = vqmovun_s16($v.3);
                    (
                        vrshrq_n_u16::<3>(vmull_u8(c0, c0)),
                        vrshrq_n_u16::<3>(vmull_u8(c1, c1)),
                        vrshrq_n_u16::<3>(vmull_u8(c2, c2)),
                        vrshrq_n_u16::<3>(vmull_u8(c3, c3)),
                    )
                }};
            }

            macro_rules! sq_shr3_accum {
                ($s:ident, $v:expr) => {{
                    let c0 = vqmovun_s16($v.0);
                    let c1 = vqmovun_s16($v.1);
                    let c2 = vqmovun_s16($v.2);
                    let c3 = vqmovun_s16($v.3);
                    $s.0 = vrsraq_n_u16::<3>($s.0, vmull_u8(c0, c0));
                    $s.1 = vrsraq_n_u16::<3>($s.1, vmull_u8(c1, c1));
                    $s.2 = vrsraq_n_u16::<3>($s.2, vmull_u8(c2, c2));
                    $s.3 = vrsraq_n_u16::<3>($s.3, vmull_u8(c3, c3));
                }};
            }

            macro_rules! run_pass_body {
                ($va:literal, $vb:literal, $next_va:expr, $s_va:ident, $p_va:ident, $s_vb:ident, $p_vb:ident) => {{
                    accum_pat!(28, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(29, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(30, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(31, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(0, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(1, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(2, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(3, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(4, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(5, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(6, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(7, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(8, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(9, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(10, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(11, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(12, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(13, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(14, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(15, $va, $vb, $next_va, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(16, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(17, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(18, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(19, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(20, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(21, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(22, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(23, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(24, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(25, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(26, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                    accum_pat!(27, $va, $vb, None::<usize>, $s_va, $p_va, $s_vb, $p_vb);
                }};
            }

            macro_rules! init_views {
                () => {{
                    let mut sb_ptr = shared_bias_ptr;
                    let mut pb_ptr = phased_bias_ptr;
                    std::arch::asm!(
                        "/* {0} {1} */",
                        inout(reg) sb_ptr,
                        inout(reg) pb_ptr,
                        options(nostack),
                    );
                    let sb0 = vld1q_s16(sb_ptr);
                    let sb1 = vld1q_s16(sb_ptr.add(8));
                    let sb2 = vld1q_s16(sb_ptr.add(16));
                    let sb3 = vld1q_s16(sb_ptr.add(24));
                    let pb0 = vld1q_s16(pb_ptr);
                    let pb1 = vld1q_s16(pb_ptr.add(8));
                    let pb2 = vld1q_s16(pb_ptr.add(16));
                    let pb3 = vld1q_s16(pb_ptr.add(24));
                    (
                        (sb0, sb1, sb2, sb3),
                        (pb0, pb1, pb2, pb3),
                        (sb0, sb1, sb2, sb3),
                        (pb0, pb1, pb2, pb3),
                    )
                }};
            }

            macro_rules! pass_barrier {
                ($ss:ident, $sp:ident) => {{
                    std::arch::asm!(
                        "/* {0:v} {1:v} {2:v} {3:v} {4:v} {5:v} {6:v} {7:v} {8} */",
                        inout(vreg) $ss.0,
                        inout(vreg) $ss.1,
                        inout(vreg) $ss.2,
                        inout(vreg) $ss.3,
                        inout(vreg) $sp.0,
                        inout(vreg) $sp.1,
                        inout(vreg) $sp.2,
                        inout(vreg) $sp.3,
                        inout(reg) bo_ptr,
                        options(nostack),
                    );
                }};
            }

            // Pass 0: (0, 2). Consume hot G6..G7 first while upfront G0..G2 prefetches
            // arrive, compute and prefetch G3..G5 lazily while consuming G0..G2, and
            // prefetch each G0..G2 block's Pass-1 cache line (views 6, 7) right as we
            // consume Pass 0.
            let (mut sum_shared, mut sum_phased) = {
                let (mut s_va, mut p_va, mut s_vb, mut p_vb) = init_views!();
                accum_pat_b!(28, b28, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat_b!(29, b29, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat_b!(30, b30, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat_b!(31, b31, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);

                let tr3x3 = canon.transpose_3x3();
                let g3_ptr = w_ptr.add(pair_layout::G3_BYTE as usize);
                store_and_pf_pass0!(
                    16,
                    g3_ptr,
                    pair_layout::G3_BYTE,
                    u32::from(*tr3x3.get_unchecked(usize::from(pattern_feature[16]))) << 8
                );
                accum_pat!(0, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    17,
                    g3_ptr,
                    pair_layout::G3_BYTE,
                    u32::from(*tr3x3.get_unchecked(usize::from(pattern_feature[17]))) << 8
                );
                accum_pat!(1, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    18,
                    g3_ptr,
                    pair_layout::G3_BYTE,
                    u32::from(*tr3x3.get_unchecked(usize::from(pattern_feature[18]))) << 8
                );
                accum_pat!(2, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    19,
                    g3_ptr,
                    pair_layout::G3_BYTE,
                    u32::from(*tr3x3.get_unchecked(usize::from(pattern_feature[19]))) << 8
                );
                accum_pat!(3, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);

                let g4_ptr = w_ptr.add(pair_layout::G4_BYTE as usize);
                store_and_pf_pass0!(
                    20,
                    g4_ptr,
                    pair_layout::G4_BYTE,
                    u32::from(*tr3x3.get_unchecked(usize::from(pattern_feature[20]))) << 8
                );
                accum_pat!(4, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    21,
                    g4_ptr,
                    pair_layout::G4_BYTE,
                    u32::from(*tr3x3.get_unchecked(usize::from(pattern_feature[21]))) << 8
                );
                accum_pat!(5, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    22,
                    g4_ptr,
                    pair_layout::G4_BYTE,
                    u32::from(*tr3x3.get_unchecked(usize::from(pattern_feature[22]))) << 8
                );
                accum_pat!(6, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    23,
                    g4_ptr,
                    pair_layout::G4_BYTE,
                    u32::from(*tr3x3.get_unchecked(usize::from(pattern_feature[23]))) << 8
                );
                accum_pat!(7, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);

                let rev9 = canon.rev_9_adj_diag();
                let g5_ptr = w_ptr.add(pair_layout::G5_BYTE as usize);
                store_and_pf_pass0!(
                    24,
                    g5_ptr,
                    pair_layout::G5_BYTE,
                    u32::from(*rev9.get_unchecked(usize::from(pattern_feature[24]))) << 8
                );
                accum_pat!(8, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    25,
                    g5_ptr,
                    pair_layout::G5_BYTE,
                    u32::from(*rev9.get_unchecked(usize::from(pattern_feature[25]))) << 8
                );
                accum_pat!(9, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    26,
                    g5_ptr,
                    pair_layout::G5_BYTE,
                    u32::from(*rev9.get_unchecked(usize::from(pattern_feature[26]))) << 8
                );
                accum_pat!(10, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                store_and_pf_pass0!(
                    27,
                    g5_ptr,
                    pair_layout::G5_BYTE,
                    u32::from(*rev9.get_unchecked(usize::from(pattern_feature[27]))) << 8
                );
                accum_pat!(11, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                accum_pat!(12, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                accum_pat!(13, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                accum_pat!(14, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);
                accum_pat!(15, 0, 2, Some(6usize), s_va, p_va, s_vb, p_vb);

                accum_pat!(16, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(17, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(18, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(19, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(20, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(21, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(22, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(23, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(24, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(25, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(26, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);
                accum_pat!(27, 0, 2, None::<usize>, s_va, p_va, s_vb, p_vb);

                let mut ss = sq_shr3_init!(s_va);
                sq_shr3_accum!(ss, s_vb);
                let mut sp = sq_shr3_init!(p_va);
                sq_shr3_accum!(sp, p_vb);
                (ss, sp)
            };
            pass_barrier!(sum_shared, sum_phased);

            // Pass 1: (6, 7); prefetches G0..G2 for Pass 2 (4, 5).
            {
                let (mut s_va, mut p_va, mut s_vb, mut p_vb) = init_views!();
                run_pass_body!(6, 7, Some(4usize), s_va, p_va, s_vb, p_vb);
                sq_shr3_accum!(sum_shared, s_va);
                sq_shr3_accum!(sum_shared, s_vb);
                sq_shr3_accum!(sum_phased, p_va);
                sq_shr3_accum!(sum_phased, p_vb);
            }
            pass_barrier!(sum_shared, sum_phased);

            // Pass 2: (4, 5); prefetches G0..G2 for Pass 3 (1, 3).
            {
                let (mut s_va, mut p_va, mut s_vb, mut p_vb) = init_views!();
                run_pass_body!(4, 5, Some(1usize), s_va, p_va, s_vb, p_vb);
                sq_shr3_accum!(sum_shared, s_va);
                sq_shr3_accum!(sum_shared, s_vb);
                sq_shr3_accum!(sum_phased, p_va);
                sq_shr3_accum!(sum_phased, p_vb);
            }
            pass_barrier!(sum_shared, sum_phased);

            // Pass 3: (1, 3).
            {
                let (mut s_va, mut p_va, mut s_vb, mut p_vb) = init_views!();
                run_pass_body!(1, 3, None::<usize>, s_va, p_va, s_vb, p_vb);
                sq_shr3_accum!(sum_shared, s_va);
                sq_shr3_accum!(sum_shared, s_vb);
                sq_shr3_accum!(sum_phased, p_va);
                sq_shr3_accum!(sum_phased, p_vb);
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
    unsafe fn forward_neon(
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

/// Slot offsets (in 32-byte = 2-view YMM units) of each orbit group in
/// [`OrbitD4SmallTable::weights`].
mod small_layout {
    use super::*;

    pub(super) const G0_SLOT: usize = 0; // 0..4: POW3_10 * 4 slots (128 B/val)
    pub(super) const G1_SLOT: usize = G0_SLOT + POW3_10 * 4; // 4..12: POW3_10 * 4 slots
    pub(super) const G2_SLOT: usize = G1_SLOT + POW3_10 * 4; // 12..16: POW3_10 * 4 slots
    pub(super) const G3_SLOT: usize = G2_SLOT + POW3_10 * 4; // 16..20: POW3_9 * 4 slots
    pub(super) const G4_SLOT: usize = G3_SLOT + POW3_9 * 4; // 20..24: POW3_9 * 4 slots
    pub(super) const G5_SLOT: usize = G4_SLOT + POW3_9 * 4; // 24..28: POW3_9 * 4 slots
    pub(super) const G6_SLOT: usize = G5_SLOT + POW3_9 * 4; // 28..30: POW3_8 * 2 slots (64 B/val)
    pub(super) const G7_SLOT: usize = G6_SLOT + POW3_8 * 2; // 30..32: POW3_8 * 4 slots
    pub(super) const TOTAL_SLOTS: usize = G7_SLOT + POW3_8 * 4;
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
            G4, G4, G5, G5, G5, G5, G6, G6, G7, G7,
        ])
    };
}

/// D4-orbit-grouped `r^2`-paired 16-unit sparse feature transformer table for `NetworkSmall`.
///
/// Stores one 128-byte block per `(orbit, val)` (64 bytes for diagonals `28..30`),
/// pairing views `{v, r^2(v)}` into 32-byte slots (`[lo: 16 B, hi: 16 B]`). Because `r^2`
/// (180-degree rotation) lies in the center of D4, every pattern in an orbit maps each
/// 32-byte slot onto a fixed view pair with a known orientation.
pub(crate) struct OrbitD4SmallTable {
    biases: Align64<[i16; Self::UNITS]>,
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
        let mut weights = AlignedBuffer::<i8>::zeroed(small_layout::TOTAL_BYTES);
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

        // G2: 12..16 (inner 2x4 + edge center) — [12I,13H], [13I,12H], [14I,15H], [15I,14H]
        for (val, &fh) in remaps.flip_h_10_inner.iter().enumerate() {
            let fh = fh as usize;
            let s = small_layout::G2_SLOT + val * 4;
            write_slot(dst, s, 12, val, 13, fh);
            write_slot(dst, s + 1, 13, val, 12, fh);
            write_slot(dst, s + 2, 14, val, 15, fh);
            write_slot(dst, s + 3, 15, val, 14, fh);
        }

        // G3: 16..20 — [16I,19I], [17I,18I], [16T,19T], [17T,18T]
        // G4: 20..24 — [20I,23I], [21I,22I], [20T,23T], [21T,22T]
        for (val, &tr) in remaps.transpose_3x3.iter().enumerate() {
            let tr = tr as usize;
            let s3 = small_layout::G3_SLOT + val * 4;
            write_slot(dst, s3, 16, val, 19, val);
            write_slot(dst, s3 + 1, 17, val, 18, val);
            write_slot(dst, s3 + 2, 16, tr, 19, tr);
            write_slot(dst, s3 + 3, 17, tr, 18, tr);

            let s4 = small_layout::G4_SLOT + val * 4;
            write_slot(dst, s4, 20, val, 23, val);
            write_slot(dst, s4 + 1, 21, val, 22, val);
            write_slot(dst, s4 + 2, 20, tr, 23, tr);
            write_slot(dst, s4 + 3, 21, tr, 22, tr);
        }

        // G5: 24..28 (adj diag + edge A-squares) — [24I,25R], [25I,24R], [26I,27R], [27I,26R]
        for (val, &rev) in remaps.rev_9_adj_diag.iter().enumerate() {
            let rev = rev as usize;
            let s = small_layout::G5_SLOT + val * 4;
            write_slot(dst, s, 24, val, 25, rev);
            write_slot(dst, s + 1, 25, val, 24, rev);
            write_slot(dst, s + 2, 26, val, 27, rev);
            write_slot(dst, s + 3, 27, val, 26, rev);
        }

        // G6: 28..30 — [28I,28R], [29I,29R] (only 2 slots/val)
        for (val, &rev) in remaps.rev_8.iter().enumerate() {
            let rev = rev as usize;
            let s = small_layout::G6_SLOT + val * 2;
            write_slot(dst, s, 28, val, 28, rev);
            write_slot(dst, s + 1, 29, val, 29, rev);
        }

        // G7: 30..32 — [30I,30R], [30V,30H], [31I,31R], [31V,31H]
        for val in 0..POW3_8 {
            let fh = remaps.flip_h_2x4[val] as usize;
            let fv = remaps.flip_v_2x4[val] as usize;
            let rev = remaps.rev_8[val] as usize;
            let s = small_layout::G7_SLOT + val * 4;
            write_slot(dst, s, 30, val, 30, rev);
            write_slot(dst, s + 1, 30, fv, 30, fh);
            write_slot(dst, s + 2, 31, val, 31, rev);
            write_slot(dst, s + 3, 31, fv, 31, fh);
        }
    }

    /// Runs the forward pass, initializing all 16 bytes of `output`.
    #[cfg(test)]
    #[inline(always)]
    fn forward(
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
                output.0 = self.forward_scalar(pattern_feature).map(MaybeUninit::new);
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
    pub(crate) fn forward_scalar(&self, pattern_feature: &PatternFeature) -> [u8; Self::UNITS] {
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
            // G2: 12..16 (inner 2x4 + edge center)
            (
                small_layout::G2_SLOT,
                4,
                [(0, false), (3, false), (1, false), (2, false)],
            ),
            (
                small_layout::G2_SLOT,
                4,
                [(1, false), (2, false), (0, false), (3, false)],
            ),
            (
                small_layout::G2_SLOT,
                4,
                [(2, false), (1, true), (3, true), (0, false)],
            ),
            (
                small_layout::G2_SLOT,
                4,
                [(3, false), (0, true), (2, true), (1, false)],
            ),
            // G3: 16..20 (corner 3x3)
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
            // G4: 20..24 (inner 3x3)
            (
                small_layout::G4_SLOT,
                4,
                [(0, false), (3, false), (1, true), (2, false)],
            ),
            (
                small_layout::G4_SLOT,
                4,
                [(1, false), (2, true), (0, true), (3, true)],
            ),
            (
                small_layout::G4_SLOT,
                4,
                [(1, true), (2, false), (0, false), (3, false)],
            ),
            (
                small_layout::G4_SLOT,
                4,
                [(0, true), (3, true), (1, false), (2, true)],
            ),
            // G5: 24..28 (adjacent diagonals + edge A-squares)
            (
                small_layout::G5_SLOT,
                4,
                [(0, false), (3, false), (2, true), (1, false)],
            ),
            (
                small_layout::G5_SLOT,
                4,
                [(1, false), (2, false), (3, true), (0, false)],
            ),
            (
                small_layout::G5_SLOT,
                4,
                [(2, false), (1, true), (0, true), (3, true)],
            ),
            (
                small_layout::G5_SLOT,
                4,
                [(3, false), (0, true), (1, true), (2, true)],
            ),
            // G6: 28..30 (diagonals)
            (
                small_layout::G6_SLOT,
                2,
                [(0, false), (1, false), (1, true), (0, false)],
            ),
            (
                small_layout::G6_SLOT,
                2,
                [(1, false), (0, true), (0, true), (1, true)],
            ),
            // G7: 30..32 (center 2x4)
            (
                small_layout::G7_SLOT,
                4,
                [(0, false), (3, false), (1, false), (2, false)],
            ),
            (
                small_layout::G7_SLOT,
                4,
                [(2, false), (1, true), (3, true), (0, false)],
            ),
        ];

        let (slots, _) = self.weights.as_slice().as_chunks::<{ Self::UNITS * 2 }>();
        // Eight rounded squares plus the final rounding bias fit in u16 (8 * 8128 + 128).
        let mut pooled = [128u16; Self::UNITS];
        for vp in 0..NUM_D4_VIEWS / 2 {
            let mut a = self.biases.0;
            let mut b = self.biases.0;
            for (p, (g_off, stride, vps)) in MAP.iter().enumerate() {
                let base_slot = g_off + usize::from(pattern_feature[p]) * stride;
                let (slot, swapped) = vps[vp];
                let (lo, hi) = slots[base_slot + slot].split_at(Self::UNITS);
                let (wa, wb) = if swapped { (hi, lo) } else { (lo, hi) };
                for u in 0..Self::UNITS {
                    a[u] = a[u].wrapping_add(i16::from(wa[u]));
                    b[u] = b[u].wrapping_add(i16::from(wb[u]));
                }
            }
            for view in [a, b] {
                for (sum, x) in pooled.iter_mut().zip(view) {
                    let c = x.clamp(0, ACTIVATION_MAX) as u16;
                    *sum += (c * c + 4) >> 3;
                }
            }
        }
        pooled.map(|sum| (sum >> 8) as u8)
    }

    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx512bw"))]
    #[target_feature(enable = "avx512bw")]
    unsafe fn forward_avx512(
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

    /// Returns the 16 pooled activations in natural order as one `i16` YMM register.
    ///
    /// Separate ZMM accumulators for the two orientations defer swapping until
    /// pooling, so each view pair needs only one `vshufi64x2`.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `avx512bw` enabled and `pattern_feature` must
    /// contain valid in-range pattern feature values.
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

            // Prime coldest upcoming 10-square blocks (G0) and hide their latency behind the
            // hot 8-square blocks (G6 & G7).
            pf!(ptr4!(small_layout::G0_SLOT, 0));
            pf!(ptr4!(small_layout::G0_SLOT, 1));
            pf!(ptr4!(small_layout::G0_SLOT, 2));
            pf!(ptr4!(small_layout::G0_SLOT, 3));

            {
                let p28 = ptr2!(small_layout::G6_SLOT, 28);
                let p29 = ptr2!(small_layout::G6_SLOT, 29);
                let p30 = ptr4!(small_layout::G7_SLOT, 30);
                let p31 = ptr4!(small_layout::G7_SLOT, 31);
                pf!(ptr4!(small_layout::G1_SLOT, 4));
                pf!(ptr4!(small_layout::G1_SLOT, 5));
                let w28_0 = _mm512_cvtepi8_epi16(_mm256_load_si256(p28));
                let w28_1 = _mm512_cvtepi8_epi16(_mm256_load_si256(p28.add(1)));
                v0_n = _mm512_add_epi16(v0_n, w28_0);
                v3_n = _mm512_add_epi16(v3_n, w28_0);
                v1_n = _mm512_add_epi16(v1_n, w28_1);
                v2_s = _mm512_add_epi16(v2_s, w28_1);
                let w29_0 = _mm512_cvtepi8_epi16(_mm256_load_si256(p29));
                let w29_1 = _mm512_cvtepi8_epi16(_mm256_load_si256(p29.add(1)));
                v1_s = _mm512_add_epi16(v1_s, w29_0);
                v2_s = _mm512_add_epi16(v2_s, w29_0);
                v0_n = _mm512_add_epi16(v0_n, w29_1);
                v3_s = _mm512_add_epi16(v3_s, w29_1);
                accum!(p30, 0, v0_n);
                accum!(p30, 1, v2_n);
                accum!(p30, 2, v3_n);
                accum!(p30, 3, v1_n);
                accum!(p31, 0, v3_n);
                accum!(p31, 1, v1_s);
                accum!(p31, 2, v0_n);
                accum!(p31, 3, v2_s);
            }
            sched_barrier!();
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
                pf!(ptr4!(small_layout::G2_SLOT, 13));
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
                pf!(ptr4!(small_layout::G2_SLOT, 14));
                pf!(ptr4!(small_layout::G2_SLOT, 15));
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
                pf!(ptr4!(small_layout::G3_SLOT, 16));
                pf!(ptr4!(small_layout::G4_SLOT, 20));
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
                let p13 = ptr4!(small_layout::G2_SLOT, 13);
                pf!(ptr4!(small_layout::G3_SLOT, 17));
                pf!(ptr4!(small_layout::G4_SLOT, 21));
                accum!(p12, 0, v0_n);
                accum!(p12, 1, v2_n);
                accum!(p12, 2, v3_n);
                accum!(p12, 3, v1_n);
                accum!(p13, 0, v2_n);
                accum!(p13, 1, v0_n);
                accum!(p13, 2, v1_n);
                accum!(p13, 3, v3_n);
            }
            sched_barrier!();
            {
                let p14 = ptr4!(small_layout::G2_SLOT, 14);
                let p15 = ptr4!(small_layout::G2_SLOT, 15);
                pf!(ptr4!(small_layout::G3_SLOT, 18));
                pf!(ptr4!(small_layout::G4_SLOT, 22));
                accum!(p14, 0, v3_n);
                accum!(p14, 1, v1_s);
                accum!(p14, 2, v0_n);
                accum!(p14, 3, v2_s);
                accum!(p15, 0, v1_s);
                accum!(p15, 1, v3_n);
                accum!(p15, 2, v2_s);
                accum!(p15, 3, v0_n);
            }
            {
                let p16 = ptr4!(small_layout::G3_SLOT, 16);
                let p20 = ptr4!(small_layout::G4_SLOT, 20);
                pf!(ptr4!(small_layout::G3_SLOT, 19));
                pf!(ptr4!(small_layout::G4_SLOT, 23));
                accum!(p16, 0, v0_n);
                accum!(p16, 1, v2_s);
                accum!(p16, 2, v3_n);
                accum!(p16, 3, v1_n);
                accum!(p20, 0, v0_n);
                accum!(p20, 1, v2_s);
                accum!(p20, 2, v3_n);
                accum!(p20, 3, v1_n);
            }
            sched_barrier!();
            {
                let p17 = ptr4!(small_layout::G3_SLOT, 17);
                let p21 = ptr4!(small_layout::G4_SLOT, 21);
                pf!(ptr4!(small_layout::G5_SLOT, 24));
                pf!(ptr4!(small_layout::G5_SLOT, 25));
                accum!(p17, 0, v2_s);
                accum!(p17, 1, v0_n);
                accum!(p17, 2, v1_s);
                accum!(p17, 3, v3_s);
                accum!(p21, 0, v2_s);
                accum!(p21, 1, v0_n);
                accum!(p21, 2, v1_s);
                accum!(p21, 3, v3_s);
            }
            {
                let p18 = ptr4!(small_layout::G3_SLOT, 18);
                let p22 = ptr4!(small_layout::G4_SLOT, 22);
                pf!(ptr4!(small_layout::G5_SLOT, 26));
                pf!(ptr4!(small_layout::G5_SLOT, 27));
                accum!(p18, 0, v2_n);
                accum!(p18, 1, v0_s);
                accum!(p18, 2, v1_n);
                accum!(p18, 3, v3_n);
                accum!(p22, 0, v2_n);
                accum!(p22, 1, v0_s);
                accum!(p22, 2, v1_n);
                accum!(p22, 3, v3_n);
            }
            sched_barrier!();
            {
                let p19 = ptr4!(small_layout::G3_SLOT, 19);
                let p23 = ptr4!(small_layout::G4_SLOT, 23);
                accum!(p19, 0, v0_s);
                accum!(p19, 1, v2_n);
                accum!(p19, 2, v3_s);
                accum!(p19, 3, v1_s);
                accum!(p23, 0, v0_s);
                accum!(p23, 1, v2_n);
                accum!(p23, 2, v3_s);
                accum!(p23, 3, v1_s);
            }
            {
                let p24 = ptr4!(small_layout::G5_SLOT, 24);
                let p25 = ptr4!(small_layout::G5_SLOT, 25);
                accum!(p24, 0, v0_n);
                accum!(p24, 1, v3_n);
                accum!(p24, 2, v2_s);
                accum!(p24, 3, v1_n);
                accum!(p25, 0, v3_n);
                accum!(p25, 1, v0_n);
                accum!(p25, 2, v1_n);
                accum!(p25, 3, v2_s);
            }
            sched_barrier!();
            {
                let p26 = ptr4!(small_layout::G5_SLOT, 26);
                let p27 = ptr4!(small_layout::G5_SLOT, 27);
                accum!(p26, 0, v2_s);
                accum!(p26, 1, v1_s);
                accum!(p26, 2, v0_n);
                accum!(p26, 3, v3_s);
                accum!(p27, 0, v1_s);
                accum!(p27, 1, v2_s);
                accum!(p27, 2, v3_s);
                accum!(p27, 3, v0_n);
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

    /// Returns the 16 pooled activations in natural order as one `i16` YMM register.
    ///
    /// Pooling the first two view pairs before processing the other two limits
    /// register pressure on AVX2.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `avx2` enabled and `pattern_feature` must
    /// contain valid in-range pattern feature values.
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
            let pf_ptr = pattern_feature.as_ptr().cast::<__m128i>();
            let gb_ptr = small_layout::GROUP_BASES.0.as_ptr().cast::<__m256i>();
            let mut bo_ptr = base_off.0.as_mut_ptr().cast::<__m256i>();
            let g6_shifts = _mm256_setr_epi32(7, 7, 7, 7, 6, 6, 7, 7);
            for blk in 0..4 {
                let p = _mm256_cvtepu16_epi32(_mm_load_si128(pf_ptr.add(blk)));
                let sh = if blk == 3 {
                    _mm256_sllv_epi32(p, g6_shifts)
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
                    pf!(13);
                    accum_pair!(p6, 2, p7, 3, lo1, hi1);
                    accum_pair!(p8, 2, p9, 3, lo0, hi0);
                    accum_pair!(p8, 1, p9, 0, lo1, hi1);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p12 = ptr!(12);
                    let p13 = ptr!(13);
                    let p14 = ptr!(14);
                    let p15 = ptr!(15);
                    pf!(16);
                    pf!(20);
                    accum_pair!(p12, 0, p13, 1, lo0, hi0);
                    accum_pair!(p12, 3, p13, 2, lo1, hi1);
                    accum_pair!(p14, 2, p15, 3, lo0, hi0);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p16 = ptr!(16);
                    let p20 = ptr!(20);
                    pf!(17);
                    pf!(21);
                    accum_pair!(p16, 0, p20, 0, lo0, hi0);
                    accum_pair!(p16, 3, p20, 3, lo1, hi1);
                }
                {
                    let p17 = ptr!(17);
                    let p21 = ptr!(21);
                    let p18 = ptr!(18);
                    let p22 = ptr!(22);
                    pf!(10);
                    pf!(11);
                    accum_pair!(p17, 1, p21, 1, lo0, hi0);
                    accum_pair!(p18, 2, p22, 2, lo1, hi1);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p24 = ptr!(24);
                    let p25 = ptr!(25);
                    let p26 = ptr!(26);
                    let p27 = ptr!(27);
                    pf!(19);
                    pf!(23);
                    accum_pair!(p24, 0, p25, 1, lo0, hi0);
                    accum_pair!(p26, 2, p27, 3, lo0, hi0);
                    accum_pair!(p24, 3, p25, 2, lo1, hi1);
                }
                {
                    let p28 = ptr!(28);
                    let p29 = ptr!(29);
                    let p30 = ptr!(30);
                    let p31 = ptr!(31);
                    accum_pair!(p28, 0, p29, 1, lo0, hi0);
                    accum_pair!(p30, 0, p31, 2, lo0, hi0);
                    accum_pair!(p28, 1, p30, 3, lo1, hi1);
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
                    let p17 = ptr!(17);
                    let p21 = ptr!(21);
                    accum_pair!(p6, 1, p7, 0, lo0, hi0);
                    accum_pair!(p17, 2, p21, 2, lo1, hi1);
                }
                {
                    let p18 = ptr!(18);
                    let p22 = ptr!(22);
                    let p19 = ptr!(19);
                    let p23 = ptr!(23);
                    accum_pair!(p18, 1, p22, 1, lo0, hi0);
                    accum_pair!(p19, 0, p23, 0, lo0, hi0);
                    accum_pair!(p19, 3, p23, 3, lo1, hi1);
                }
                barrier4!(lo0, hi0, lo1, hi1);
                {
                    let p14 = ptr!(14);
                    let p15 = ptr!(15);
                    let p26 = ptr!(26);
                    let p27 = ptr!(27);
                    let p29 = ptr!(29);
                    let p31 = ptr!(31);
                    accum_pair!(p14, 1, p15, 0, lo1, hi1);
                    accum_pair!(p29, 0, p31, 1, lo1, hi1);
                    accum_pair!(p26, 1, p27, 0, lo1, hi1);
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

                // Phase 1: normal orientation (18 pairs, pre-swapping p28[1] & p29[1]).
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
                    let p16 = ptr!(16);
                    let p20 = ptr!(20);
                    accum_pair!(p8, 3, p9, 2, lo2, hi2);
                    accum_pair!(p8, 0, p9, 1, lo3, hi3);
                    accum_pair!(p16, 2, p20, 2, lo3, hi3);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p18 = ptr!(18);
                    let p22 = ptr!(22);
                    let p19 = ptr!(19);
                    let p23 = ptr!(23);
                    accum_pair!(p18, 0, p22, 0, lo2, hi2);
                    accum_pair!(p18, 3, p22, 3, lo3, hi3);
                    accum_pair!(p19, 1, p23, 1, lo2, hi2);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p12 = ptr!(12);
                    let p13 = ptr!(13);
                    let p14 = ptr!(14);
                    let p15 = ptr!(15);
                    accum_pair!(p12, 1, p13, 0, lo2, hi2);
                    accum_pair!(p12, 2, p13, 3, lo3, hi3);
                    accum_pair!(p14, 0, p15, 1, lo3, hi3);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p28 = ptr!(28);
                    let p29 = ptr!(29);
                    let p30 = ptr!(30);
                    let p31 = ptr!(31);
                    let w28_1 = _mm256_load_si256(p28.add(1));
                    accum_vecs!(
                        _mm256_load_si256(p30.add(1)),
                        _mm256_permute2x128_si256::<0x01>(w28_1, w28_1),
                        lo2,
                        hi2
                    );
                    accum_pair!(p28, 0, p30, 2, lo3, hi3);
                    let w29_1 = _mm256_load_si256(p29.add(1));
                    accum_vecs!(
                        _mm256_load_si256(p31),
                        _mm256_permute2x128_si256::<0x01>(w29_1, w29_1),
                        lo3,
                        hi3
                    );
                    let p24 = ptr!(24);
                    let p25 = ptr!(25);
                    accum_pair!(p24, 1, p25, 0, lo3, hi3);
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
                    let p16 = ptr!(16);
                    let p20 = ptr!(20);
                    accum_pair!(p4, 1, p5, 0, lo2, hi2);
                    accum_pair!(p6, 3, p7, 2, lo3, hi3);
                    accum_pair!(p16, 1, p20, 1, lo2, hi2);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p17 = ptr!(17);
                    let p21 = ptr!(21);
                    let p19 = ptr!(19);
                    let p23 = ptr!(23);
                    accum_pair!(p17, 0, p21, 0, lo2, hi2);
                    accum_pair!(p17, 3, p21, 3, lo3, hi3);
                    accum_pair!(p19, 2, p23, 2, lo3, hi3);
                }
                barrier4!(lo2, hi2, lo3, hi3);
                {
                    let p14 = ptr!(14);
                    let p15 = ptr!(15);
                    let p29 = ptr!(29);
                    let p31 = ptr!(31);
                    accum_pair!(p14, 3, p15, 2, lo2, hi2);
                    accum_pair!(p29, 0, p31, 3, lo2, hi2);
                }
                {
                    let p24 = ptr!(24);
                    let p25 = ptr!(25);
                    let p26 = ptr!(26);
                    let p27 = ptr!(27);
                    accum_pair!(p24, 2, p25, 3, lo2, hi2);
                    accum_pair!(p26, 0, p27, 1, lo2, hi2);
                    accum_pair!(p26, 3, p27, 2, lo3, hi3);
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
    unsafe fn forward_avx2(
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

    /// Returns the eight-view `u16` sums in natural order in two NEON registers.
    /// `NetworkSmall` applies the rounded shift by 8 before its `i16` dot product.
    ///
    /// # Safety
    ///
    /// Caller must run on a CPU with `neon` enabled and `pattern_feature` must
    /// contain valid in-range pattern feature values.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    pub(crate) unsafe fn forward_neon_16_pooled_u16_regs(
        &self,
        pattern_feature: &PatternFeature,
    ) -> [std::arch::aarch64::uint16x8_t; 2] {
        use std::arch::aarch64::*;
        use std::hint::{Locality, prefetch_read};

        unsafe {
            let w_ptr = self.weights.as_ptr();
            let bias_ptr = self.biases.as_ptr();
            let b0 = vld1q_s16(bias_ptr);
            let b1 = vld1q_s16(bias_ptr.add(8));

            // 8 D4 views: pair 0 = (v0, v2), pair 1 = (v1, v3),
            // pair 2 = (v4, v5), pair 3 = (v6, v7).
            let mut v0 = (b0, b1);
            let mut v1 = (b0, b1);
            let mut v2 = (b0, b1);
            let mut v3 = (b0, b1);
            let mut v4 = (b0, b1);
            let mut v5 = (b0, b1);
            let mut v6 = (b0, b1);
            let mut v7 = (b0, b1);

            macro_rules! ptr4 {
                ($g_base:expr, $pat:literal) => {
                    $g_base.add(usize::from(pattern_feature[$pat]) << 7)
                };
            }

            macro_rules! ptr2 {
                ($g_base:expr, $pat:literal) => {
                    $g_base.add(usize::from(pattern_feature[$pat]) << 6)
                };
            }

            macro_rules! pf {
                ($p:expr) => {
                    prefetch_read($p, Locality::L1);
                };
            }

            macro_rules! accum_slot {
                ($p:expr, $slot:literal, $a:ident, $b:ident) => {{
                    let w_lo = vld1q_s8($p.add($slot * 32));
                    let w_hi = vld1q_s8($p.add($slot * 32 + 16));
                    $a.0 = vaddw_s8($a.0, vget_low_s8(w_lo));
                    $a.1 = vaddw_high_s8($a.1, w_lo);
                    $b.0 = vaddw_s8($b.0, vget_low_s8(w_hi));
                    $b.1 = vaddw_high_s8($b.1, w_hi);
                }};
            }

            let g0 = w_ptr.add(small_layout::G0_SLOT * 32);
            let g1 = w_ptr.add(small_layout::G1_SLOT * 32);
            let g2 = w_ptr.add(small_layout::G2_SLOT * 32);

            // Launch prefetches for all 16 cold 10-square blocks (G0..G2, ~15 MiB)
            // immediately, before doing any accumulation. Consuming hot G6..G7 and
            // L2-warm G3..G5 first gives ~80-110 cycles for all 16 lines to land.
            pf!(ptr4!(g0, 0));
            pf!(ptr4!(g0, 1));
            pf!(ptr4!(g0, 2));
            pf!(ptr4!(g0, 3));
            pf!(ptr4!(g1, 4));
            pf!(ptr4!(g1, 5));
            pf!(ptr4!(g1, 6));
            pf!(ptr4!(g1, 7));
            pf!(ptr4!(g1, 8));
            pf!(ptr4!(g1, 9));
            pf!(ptr4!(g1, 10));
            pf!(ptr4!(g1, 11));
            pf!(ptr4!(g2, 12));
            pf!(ptr4!(g2, 13));
            pf!(ptr4!(g2, 14));
            pf!(ptr4!(g2, 15));

            // Prime G3 (first 9-square group) before consuming hot G6..G7.
            let g3 = w_ptr.add(small_layout::G3_SLOT * 32);
            let p16 = ptr4!(g3, 16);
            let p17 = ptr4!(g3, 17);
            let p18 = ptr4!(g3, 18);
            let p19 = ptr4!(g3, 19);
            pf!(p16);
            pf!(p17);
            pf!(p18);
            pf!(p19);

            // G6: 28..30 (hot 8-sq diagonals, 2 slots/val, each reused across two view pairs)
            {
                let g6 = w_ptr.add(small_layout::G6_SLOT * 32);
                let p28 = ptr2!(g6, 28);
                let p29 = ptr2!(g6, 29);

                let w28_0_lo = vld1q_s8(p28);
                let w28_0_hi = vld1q_s8(p28.add(16));
                v0.0 = vaddw_s8(v0.0, vget_low_s8(w28_0_lo));
                v0.1 = vaddw_high_s8(v0.1, w28_0_lo);
                v2.0 = vaddw_s8(v2.0, vget_low_s8(w28_0_hi));
                v2.1 = vaddw_high_s8(v2.1, w28_0_hi);
                v6.0 = vaddw_s8(v6.0, vget_low_s8(w28_0_lo));
                v6.1 = vaddw_high_s8(v6.1, w28_0_lo);
                v7.0 = vaddw_s8(v7.0, vget_low_s8(w28_0_hi));
                v7.1 = vaddw_high_s8(v7.1, w28_0_hi);

                let w28_1_lo = vld1q_s8(p28.add(32));
                let w28_1_hi = vld1q_s8(p28.add(48));
                v1.0 = vaddw_s8(v1.0, vget_low_s8(w28_1_lo));
                v1.1 = vaddw_high_s8(v1.1, w28_1_lo);
                v3.0 = vaddw_s8(v3.0, vget_low_s8(w28_1_hi));
                v3.1 = vaddw_high_s8(v3.1, w28_1_hi);
                v5.0 = vaddw_s8(v5.0, vget_low_s8(w28_1_lo));
                v5.1 = vaddw_high_s8(v5.1, w28_1_lo);
                v4.0 = vaddw_s8(v4.0, vget_low_s8(w28_1_hi));
                v4.1 = vaddw_high_s8(v4.1, w28_1_hi);

                let w29_0_lo = vld1q_s8(p29);
                let w29_0_hi = vld1q_s8(p29.add(16));
                v3.0 = vaddw_s8(v3.0, vget_low_s8(w29_0_lo));
                v3.1 = vaddw_high_s8(v3.1, w29_0_lo);
                v1.0 = vaddw_s8(v1.0, vget_low_s8(w29_0_hi));
                v1.1 = vaddw_high_s8(v1.1, w29_0_hi);
                v5.0 = vaddw_s8(v5.0, vget_low_s8(w29_0_lo));
                v5.1 = vaddw_high_s8(v5.1, w29_0_lo);
                v4.0 = vaddw_s8(v4.0, vget_low_s8(w29_0_hi));
                v4.1 = vaddw_high_s8(v4.1, w29_0_hi);

                let w29_1_lo = vld1q_s8(p29.add(32));
                let w29_1_hi = vld1q_s8(p29.add(48));
                v0.0 = vaddw_s8(v0.0, vget_low_s8(w29_1_lo));
                v0.1 = vaddw_high_s8(v0.1, w29_1_lo);
                v2.0 = vaddw_s8(v2.0, vget_low_s8(w29_1_hi));
                v2.1 = vaddw_high_s8(v2.1, w29_1_hi);
                v7.0 = vaddw_s8(v7.0, vget_low_s8(w29_1_lo));
                v7.1 = vaddw_high_s8(v7.1, w29_1_lo);
                v6.0 = vaddw_s8(v6.0, vget_low_s8(w29_1_hi));
                v6.1 = vaddw_high_s8(v6.1, w29_1_hi);
            }

            // G7: 30..32 (hot 8-sq center 2x4)
            {
                let g7 = w_ptr.add(small_layout::G7_SLOT * 32);
                let p30 = ptr4!(g7, 30);
                let p31 = ptr4!(g7, 31);

                accum_slot!(p30, 0, v0, v2);
                accum_slot!(p30, 1, v4, v5);
                accum_slot!(p30, 2, v6, v7);
                accum_slot!(p30, 3, v1, v3);

                accum_slot!(p31, 0, v6, v7);
                accum_slot!(p31, 1, v3, v1);
                accum_slot!(p31, 2, v0, v2);
                accum_slot!(p31, 3, v5, v4);
            }

            // G3..G5: 16..28 (9-square blocks, rolling prefetches one group ahead)
            {
                let g4 = w_ptr.add(small_layout::G4_SLOT * 32);
                let p20 = ptr4!(g4, 20);
                let p21 = ptr4!(g4, 21);
                let p22 = ptr4!(g4, 22);
                let p23 = ptr4!(g4, 23);
                pf!(p20);
                pf!(p21);
                pf!(p22);
                pf!(p23);

                accum_slot!(p16, 0, v0, v2);
                accum_slot!(p16, 1, v5, v4);
                accum_slot!(p16, 2, v6, v7);
                accum_slot!(p16, 3, v1, v3);

                accum_slot!(p17, 0, v5, v4);
                accum_slot!(p17, 1, v0, v2);
                accum_slot!(p17, 2, v3, v1);
                accum_slot!(p17, 3, v7, v6);

                accum_slot!(p18, 0, v4, v5);
                accum_slot!(p18, 1, v2, v0);
                accum_slot!(p18, 2, v1, v3);
                accum_slot!(p18, 3, v6, v7);

                accum_slot!(p19, 0, v2, v0);
                accum_slot!(p19, 1, v4, v5);
                accum_slot!(p19, 2, v7, v6);
                accum_slot!(p19, 3, v3, v1);

                let g5 = w_ptr.add(small_layout::G5_SLOT * 32);
                let p24 = ptr4!(g5, 24);
                let p25 = ptr4!(g5, 25);
                let p26 = ptr4!(g5, 26);
                let p27 = ptr4!(g5, 27);
                pf!(p24);
                pf!(p25);
                pf!(p26);
                pf!(p27);

                accum_slot!(p20, 0, v0, v2);
                accum_slot!(p20, 1, v5, v4);
                accum_slot!(p20, 2, v6, v7);
                accum_slot!(p20, 3, v1, v3);

                accum_slot!(p21, 0, v5, v4);
                accum_slot!(p21, 1, v0, v2);
                accum_slot!(p21, 2, v3, v1);
                accum_slot!(p21, 3, v7, v6);

                accum_slot!(p22, 0, v4, v5);
                accum_slot!(p22, 1, v2, v0);
                accum_slot!(p22, 2, v1, v3);
                accum_slot!(p22, 3, v6, v7);

                accum_slot!(p23, 0, v2, v0);
                accum_slot!(p23, 1, v4, v5);
                accum_slot!(p23, 2, v7, v6);
                accum_slot!(p23, 3, v3, v1);

                accum_slot!(p24, 0, v0, v2);
                accum_slot!(p24, 1, v6, v7);
                accum_slot!(p24, 2, v5, v4);
                accum_slot!(p24, 3, v1, v3);

                accum_slot!(p25, 0, v6, v7);
                accum_slot!(p25, 1, v0, v2);
                accum_slot!(p25, 2, v1, v3);
                accum_slot!(p25, 3, v5, v4);

                accum_slot!(p26, 0, v5, v4);
                accum_slot!(p26, 1, v3, v1);
                accum_slot!(p26, 2, v0, v2);
                accum_slot!(p26, 3, v7, v6);

                accum_slot!(p27, 0, v3, v1);
                accum_slot!(p27, 1, v5, v4);
                accum_slot!(p27, 2, v7, v6);
                accum_slot!(p27, 3, v0, v2);
            }

            // G0..G2: 0..16 (cold 10-square blocks, prefetched at function entry)
            {
                let p0 = ptr4!(g0, 0);
                accum_slot!(p0, 0, v0, v2);
                accum_slot!(p0, 1, v4, v5);
                accum_slot!(p0, 2, v6, v7);
                accum_slot!(p0, 3, v1, v3);

                let p1 = ptr4!(g0, 1);
                accum_slot!(p1, 0, v4, v5);
                accum_slot!(p1, 1, v0, v2);
                accum_slot!(p1, 2, v1, v3);
                accum_slot!(p1, 3, v6, v7);

                let p2 = ptr4!(g0, 2);
                accum_slot!(p2, 0, v6, v7);
                accum_slot!(p2, 1, v3, v1);
                accum_slot!(p2, 2, v0, v2);
                accum_slot!(p2, 3, v5, v4);

                let p3 = ptr4!(g0, 3);
                accum_slot!(p3, 0, v3, v1);
                accum_slot!(p3, 1, v6, v7);
                accum_slot!(p3, 2, v5, v4);
                accum_slot!(p3, 3, v0, v2);

                let p4 = ptr4!(g1, 4);
                accum_slot!(p4, 0, v0, v2);
                accum_slot!(p4, 1, v5, v4);
                accum_slot!(p4, 2, v6, v7);
                accum_slot!(p4, 3, v3, v1);

                let p5 = ptr4!(g1, 5);
                accum_slot!(p5, 0, v5, v4);
                accum_slot!(p5, 1, v0, v2);
                accum_slot!(p5, 2, v3, v1);
                accum_slot!(p5, 3, v6, v7);

                let p6 = ptr4!(g1, 6);
                accum_slot!(p6, 0, v4, v5);
                accum_slot!(p6, 1, v2, v0);
                accum_slot!(p6, 2, v1, v3);
                accum_slot!(p6, 3, v7, v6);

                let p7 = ptr4!(g1, 7);
                accum_slot!(p7, 0, v2, v0);
                accum_slot!(p7, 1, v4, v5);
                accum_slot!(p7, 2, v7, v6);
                accum_slot!(p7, 3, v1, v3);

                let p8 = ptr4!(g1, 8);
                accum_slot!(p8, 0, v6, v7);
                accum_slot!(p8, 1, v1, v3);
                accum_slot!(p8, 2, v0, v2);
                accum_slot!(p8, 3, v4, v5);

                let p9 = ptr4!(g1, 9);
                accum_slot!(p9, 0, v1, v3);
                accum_slot!(p9, 1, v6, v7);
                accum_slot!(p9, 2, v4, v5);
                accum_slot!(p9, 3, v0, v2);

                let p10 = ptr4!(g1, 10);
                accum_slot!(p10, 0, v3, v1);
                accum_slot!(p10, 1, v7, v6);
                accum_slot!(p10, 2, v5, v4);
                accum_slot!(p10, 3, v2, v0);

                let p11 = ptr4!(g1, 11);
                accum_slot!(p11, 0, v7, v6);
                accum_slot!(p11, 1, v3, v1);
                accum_slot!(p11, 2, v2, v0);
                accum_slot!(p11, 3, v5, v4);

                let p12 = ptr4!(g2, 12);
                accum_slot!(p12, 0, v0, v2);
                accum_slot!(p12, 1, v4, v5);
                accum_slot!(p12, 2, v6, v7);
                accum_slot!(p12, 3, v1, v3);

                let p13 = ptr4!(g2, 13);
                accum_slot!(p13, 0, v4, v5);
                accum_slot!(p13, 1, v0, v2);
                accum_slot!(p13, 2, v1, v3);
                accum_slot!(p13, 3, v6, v7);

                let p14 = ptr4!(g2, 14);
                accum_slot!(p14, 0, v6, v7);
                accum_slot!(p14, 1, v3, v1);
                accum_slot!(p14, 2, v0, v2);
                accum_slot!(p14, 3, v5, v4);

                let p15 = ptr4!(g2, 15);
                accum_slot!(p15, 0, v3, v1);
                accum_slot!(p15, 1, v6, v7);
                accum_slot!(p15, 2, v5, v4);
                accum_slot!(p15, 3, v0, v2);
            }

            // Keep the four pairwise `ursra` sums independent so LLVM does not
            // reassociate them into a 7-deep serial `ursra` dependency chain.
            macro_rules! sq_shr3_pair {
                ($va:expr, $vb:expr) => {{
                    let ca0 = vqmovun_s16($va.0);
                    let ca1 = vqmovun_s16($va.1);
                    let cb0 = vqmovun_s16($vb.0);
                    let cb1 = vqmovun_s16($vb.1);
                    let mut r0 =
                        vrsraq_n_u16::<3>(vrshrq_n_u16::<3>(vmull_u8(ca0, ca0)), vmull_u8(cb0, cb0));
                    let mut r1 =
                        vrsraq_n_u16::<3>(vrshrq_n_u16::<3>(vmull_u8(ca1, ca1)), vmull_u8(cb1, cb1));
                    std::arch::asm!(
                        "/* {0:v} {1:v} */",
                        inout(vreg) r0,
                        inout(vreg) r1,
                        options(pure, nomem, nostack),
                    );
                    (r0, r1)
                }};
            }

            let s01 = sq_shr3_pair!(v0, v1);
            let s23 = sq_shr3_pair!(v2, v3);
            let s45 = sq_shr3_pair!(v4, v5);
            let s67 = sq_shr3_pair!(v6, v7);

            [
                vaddq_u16(vaddq_u16(s01.0, s23.0), vaddq_u16(s45.0, s67.0)),
                vaddq_u16(vaddq_u16(s01.1, s23.1), vaddq_u16(s45.1, s67.1)),
            ]
        }
    }

    #[cfg(all(test, target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    unsafe fn forward_neon(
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

            assert_eq!(table.forward(canon, pf).0, expected, "dispatch case {i}");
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

            assert_eq!(table.forward_scalar(pf), expected, "scalar case {i}");

            let mut dispatch_out = Align64::<[MaybeUninit<u8>; OrbitD4SmallTable::UNITS]>::uninit();
            table.forward(pf, &mut dispatch_out);
            assert_eq!(
                unsafe { dispatch_out.assume_init_ref() }.0,
                expected,
                "dispatch case {i}"
            );
        }
    }

    #[test]
    fn compact_d4_table_pair_boundary_values_and_multi_phase() {
        let pf = test_pattern(997);
        let canon = d4_orbit_canon();

        // Exercise u16 high-bit pooling + 255 saturation (u=0), negative clamp with i8::MIN (u=1),
        // i16 wrapping overflow (u=2), i16 wrapping underflow (u=3), and i8::MIN/MAX pairs (u=4..5).
        let mut shared_bias = [0i16; 32];
        shared_bias[0] = 300;
        shared_bias[1] = -100;
        shared_bias[2] = i16::MAX - 10;
        shared_bias[3] = i16::MIN + 10;
        shared_bias[4] = 4096;
        shared_bias[5] = -3900;

        let mut phased0_bias = [0i16; 32];
        phased0_bias[0] = 255;

        let mut phased1_bias = [0i16; 32];
        phased1_bias[1] = 255;

        let mut shared_weights = vec![0i8; INPUT_FEATURE_DIMS * 32];
        let mut phased0_weights = vec![0i8; INPUT_FEATURE_DIMS * 32];
        let mut phased1_weights = vec![0i8; INPUT_FEATURE_DIMS * 32];
        let perm = d4_global_perm();
        for p in 0..NUM_PATTERN_FEATURES {
            for &src_g in &perm[pf.row(p)] {
                let base = src_g as usize * 32;
                shared_weights[base] = 127;
                shared_weights[base + 1] = i8::MIN;
                shared_weights[base + 2] = 127;
                shared_weights[base + 3] = i8::MIN;
                shared_weights[base + 4] = i8::MIN;
                shared_weights[base + 5] = 127;
                phased0_weights[base] = -3;
                phased1_weights[base + 1] = -4;
            }
        }

        let mut writer = NrwWriter::new();
        writer.write_i16(&shared_bias);
        writer.write_i8(&shared_weights);
        writer.write_i16(&phased0_bias);
        writer.write_i8(&phased0_weights);
        writer.write_i16(&phased1_bias);
        writer.write_i8(&phased1_weights);
        let bytes = writer.finish();

        let mut reader = NrwReader::new(&bytes).unwrap();
        let tables = CompactD4PairTable::load_phases::<2>(&mut reader).unwrap();
        reader.expect_eof().unwrap();

        let shared_expected = reference_forward::<32, 7>(&shared_bias, &shared_weights, &pf);
        assert_eq!(shared_expected[0], 255);
        assert_eq!(shared_expected[1], 0);
        assert_eq!(shared_expected[2], 0);
        assert_eq!(shared_expected[3], 255);

        let phases = [
            (&tables[0], &phased0_bias, &phased0_weights, [198, 0]),
            (&tables[1], &phased1_bias, &phased1_weights, [0, 126]),
        ];
        for (phase, (table, p_bias, p_weights, lanes)) in phases.into_iter().enumerate() {
            let mut expected = [0u8; 64];
            expected[..32].copy_from_slice(&shared_expected);
            expected[32..].copy_from_slice(&reference_forward::<32, 7>(p_bias, p_weights, &pf));
            assert_eq!(expected[32..34], lanes, "reference phase {phase}");

            let mut scalar_out = Align64::<[MaybeUninit<u8>; 64]>::uninit();
            table.forward_scalar(canon, &pf, &mut scalar_out);
            assert_eq!(
                unsafe { scalar_out.assume_init_ref() }.0,
                expected,
                "scalar phase {phase}"
            );
            assert_eq!(
                table.forward(canon, &pf).0,
                expected,
                "dispatch phase {phase}"
            );
        }
    }

    #[test]
    fn orbit_d4_small_table_boundary_values() {
        let pf = test_pattern(997);
        let mut bias = [0i16; OrbitD4SmallTable::UNITS];
        bias[0] = 300;
        bias[1] = -100;
        bias[2] = i16::MAX - 10;
        bias[3] = i16::MIN + 10;
        bias[4] = 4096;
        bias[5] = -3900;

        let mut weights = vec![0i8; INPUT_FEATURE_DIMS * OrbitD4SmallTable::UNITS];
        let perm = d4_global_perm();
        for p in 0..NUM_PATTERN_FEATURES {
            for &src_g in &perm[pf.row(p)] {
                let base = src_g as usize * OrbitD4SmallTable::UNITS;
                weights[base] = 127;
                weights[base + 1] = i8::MIN;
                weights[base + 2] = 127;
                weights[base + 3] = i8::MIN;
                weights[base + 4] = i8::MIN;
                weights[base + 5] = 127;
            }
        }

        let mut writer = NrwWriter::new();
        writer.write_i16(&bias);
        writer.write_i8(&weights);
        let bytes = writer.finish();
        let mut reader = NrwReader::new(&bytes).unwrap();
        let table = OrbitD4SmallTable::load(&mut reader).unwrap();
        reader.expect_eof().unwrap();

        let expected = reference_forward::<{ OrbitD4SmallTable::UNITS }, 8>(&bias, &weights, &pf);
        assert_eq!(expected[0], 254);
        assert_eq!(expected[1], 0);
        assert_eq!(expected[2], 0);
        assert_eq!(expected[3], 254);

        assert_eq!(table.forward_scalar(&pf), expected);
        let mut dispatch_out = Align64::<[MaybeUninit<u8>; OrbitD4SmallTable::UNITS]>::uninit();
        table.forward(&pf, &mut dispatch_out);
        assert_eq!(unsafe { dispatch_out.assume_init_ref() }.0, expected);
    }
}
