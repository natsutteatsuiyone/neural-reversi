//! NEON flip backend for single-square and shared-board batch paths.
//!
//! The kernel uses carry propagation for the LSB-to-MSB directions;
//! MSB-to-LSB directions are bit-reversed and run through the same
//! carry-propagation primitive.
//!
//! Per square, [`NEON_MASK`] holds the eight ray masks as four pairs
//! (right-side masks bit-reversed, the second pair of each side
//! complemented), [`BoardCtx::flip_pairs`] computes the spans and merges them
//! with the ray masks, and [`fold_addp`] reduces the two sides to one bitboard.
//!
//! Reference: <https://github.com/abulmo/edax-reversi/blob/ce77e7a7da45282799e61871882ecac07b3884aa/src/flip_neon_rbit.c>

use super::lrmask::LRMASK;
use crate::constants::BOARD_SQUARES;
use crate::square::Square;
use std::arch::aarch64::*;

#[repr(align(64))]
#[derive(Copy, Clone)]
struct NeonMaskEntry([u64; 8]);

static NEON_MASK: [NeonMaskEntry; BOARD_SQUARES] = build_neon_masks();

const fn build_neon_masks() -> [NeonMaskEntry; BOARD_SQUARES] {
    let mut out = [NeonMaskEntry([0; 8]); BOARD_SQUARES];
    let mut i = 0;
    while i < BOARD_SQUARES {
        let mut j = 0;
        while j < 4 {
            out[i].0[j] = LRMASK[i].0[j];
            // Store right-side masks in bit-reversed form so they can reuse
            // the same lowest-outflank primitive as left-side masks.
            out[i].0[j + 4] = LRMASK[i].0[j + 4].reverse_bits();
            j += 1;
        }
        // The second pair of each side (slots 2-3 and 6-7) is stored
        // COMPLEMENTED: the kernel re-derives `x & mask` as `BIC(x, !mask)`
        // at the same cost. The complemented mask also lets SHA3 builds merge
        // with one `BCAX` instead of an AND plus an OR; non-SHA3 builds use it
        // directly as the `BSL` selector.
        out[i].0[2] = !out[i].0[2];
        out[i].0[3] = !out[i].0[3];
        out[i].0[6] = !out[i].0[6];
        out[i].0[7] = !out[i].0[7];
        i += 1;
    }
    out
}

/// Computes the bitboard of discs flipped by placing a disc at `sq`.
#[inline]
pub fn flip(sq: Square, player: u64, opponent: u64) -> u64 {
    BoardCtx::new(player, opponent).flip1(sq)
}

/// SIMD board context for runtime squares that share the same `(player,
/// opponent)` board.
#[derive(Copy, Clone)]
pub(super) struct BoardCtx {
    pp: uint64x2_t,
    oo: uint64x2_t,
    pp_rev: uint64x2_t,
    oo_rev: uint64x2_t,
    one: uint64x2_t,
}

impl BoardCtx {
    #[inline(always)]
    pub fn new(player: u64, opponent: u64) -> Self {
        // SAFETY: this module is compiled only for NEON targets.
        unsafe {
            Self {
                pp: vdupq_n_u64(player),
                oo: vdupq_n_u64(opponent),
                pp_rev: vdupq_n_u64(player.reverse_bits()),
                oo_rev: vdupq_n_u64(opponent.reverse_bits()),
                one: vdupq_n_u64(1),
            }
        }
    }

    /// One flip, for every arity. Folding both sides with a single pairwise add
    /// ([`fold_addp`]) costs one vector op less than folding each side on its
    /// own, and that holds even for the batched helpers below: the endgame
    /// leaves consume each flip immediately (`is_empty`, `apply_flip`), so the
    /// batched call sites are latency-bound too rather than saturating the
    /// NEON pipes.
    #[inline]
    pub fn flip1(&self, sq: Square) -> u64 {
        // SAFETY: this module is compiled only for NEON targets.
        unsafe {
            let (flip_l, flip_rr) = self.flip_pairs(sq);
            fold_addp(flip_l, flip_rr)
        }
    }

    #[inline(always)]
    pub fn flip3(&self, sq0: Square, sq1: Square, sq2: Square) -> (u64, u64, u64) {
        (self.flip1(sq0), self.flip1(sq1), self.flip1(sq2))
    }

    #[inline(always)]
    pub fn flip4(
        &self,
        sq0: Square,
        sq1: Square,
        sq2: Square,
        sq3: Square,
    ) -> (u64, u64, u64, u64) {
        (
            self.flip1(sq0),
            self.flip1(sq1),
            self.flip1(sq2),
            self.flip1(sq3),
        )
    }

    /// Computes the merged flips for `sq` into a left pair (normal bit-space)
    /// and a right pair (bit-reversed space). Each returned lane is the OR of
    /// disjoint rays from the same side. All four mask pairs are loaded before
    /// the span kernels so the normal and bit-reversed sides can expose
    /// independent arithmetic chains to the scheduler.
    #[target_feature(enable = "neon")]
    #[inline]
    fn flip_pairs(&self, sq: Square) -> (uint64x2_t, uint64x2_t) {
        // SAFETY: Square indices are in 0..64, within 64-byte-aligned NEON_MASK.
        let (mask_l_a, cmask_l_b, mask_rr_a, cmask_rr_b) = unsafe {
            let mask_ptr = NEON_MASK.get_unchecked(sq.index()).0.as_ptr();
            (
                vld1q_u64(mask_ptr),
                vld1q_u64(mask_ptr.add(2)),
                vld1q_u64(mask_ptr.add(4)),
                vld1q_u64(mask_ptr.add(6)),
            )
        };

        let w_l_a = flip_span_pair(mask_l_a, self.pp, self.oo, self.one);
        let w_rr_a = flip_span_pair(mask_rr_a, self.pp_rev, self.oo_rev, self.one);
        let w_l_b = flip_span_pair_inv(cmask_l_b, self.pp, self.oo, self.one);
        let w_rr_b = flip_span_pair_inv(cmask_rr_b, self.pp_rev, self.oo_rev, self.one);

        // SAFETY: the SHA3 variant of `merge_spans` only exists when the build
        // statically enables `sha3`.
        #[cfg(target_feature = "sha3")]
        let flip_l = unsafe { merge_spans(mask_l_a, w_l_a, cmask_l_b, w_l_b) };
        #[cfg(target_feature = "sha3")]
        let flip_rr = unsafe { merge_spans(mask_rr_a, w_rr_a, cmask_rr_b, w_rr_b) };
        #[cfg(not(target_feature = "sha3"))]
        let flip_l = merge_spans(mask_l_a, w_l_a, cmask_l_b, w_l_b);
        #[cfg(not(target_feature = "sha3"))]
        let flip_rr = merge_spans(mask_rr_a, w_rr_a, cmask_rr_b, w_rr_b);
        (flip_l, flip_rr)
    }
}

/// Folds both 2-lane results with a single pairwise add (ADDP). Lane 0 holds
/// the OR of `flip_l`'s two lanes, lane 1 the OR of `flip_rr`'s two lanes. The
/// lanes contain disjoint ray groups, so add matches OR.
///
/// Swapping the operands so the `RBIT` tail hangs off the low-lane `fmov`
/// instead of the high-lane `umov` measured 0.35% slower, so keep this order.
#[target_feature(enable = "neon")]
#[inline]
fn fold_addp(flip_l: uint64x2_t, flip_rr: uint64x2_t) -> u64 {
    let folded = vpaddq_u64(flip_l, flip_rr);
    let left = vgetq_lane_u64::<0>(folded);
    let right = vgetq_lane_u64::<1>(folded);
    left | right.reverse_bits()
}

/// Merges the two pairs of one side: `(mask_a & w_a) | (mask_b & w_b)`,
/// where the `b` mask arrives complemented (`cmask_b == !mask_b`).
///
/// The rays are pairwise disjoint, so the OR can be an XOR, and with SHA3
/// `BCAX` (`x ^ (y & !z)`) the `b`-side AND and the combine fuse into one
/// op: two vector ops per side instead of three.
#[cfg(target_feature = "sha3")]
#[inline]
#[target_feature(enable = "neon,sha3")]
fn merge_spans(
    mask_a: uint64x2_t,
    w_a: uint64x2_t,
    cmask_b: uint64x2_t,
    w_b: uint64x2_t,
) -> uint64x2_t {
    vbcaxq_u64(vandq_u64(mask_a, w_a), w_b, cmask_b)
}

/// Merges the two pairs of one side: `(mask_a & w_a) | (mask_b & w_b)`,
/// where the `b` mask arrives complemented (`cmask_b == !mask_b`).
#[cfg(not(target_feature = "sha3"))]
#[inline]
#[target_feature(enable = "neon")]
fn merge_spans(
    mask_a: uint64x2_t,
    w_a: uint64x2_t,
    cmask_b: uint64x2_t,
    w_b: uint64x2_t,
) -> uint64x2_t {
    vbslq_u64(cmask_b, vandq_u64(mask_a, w_a), w_b)
}

/// Computes the *unmasked* flip span for a pair of LSB-first rays: all bits
/// strictly below the outflank disc (the caller still ANDs with the ray
/// mask, fused into the pair merge in [`merge_spans`]).
///
/// The opponent board stays uncomplemented in [`BoardCtx`]. BIC forms
/// `mask & !oo` without the scalar `MVN` that lengthens context setup.
#[inline]
#[target_feature(enable = "neon")]
fn flip_span_pair(mask: uint64x2_t, pp: uint64x2_t, oo: uint64x2_t, one: uint64x2_t) -> uint64x2_t {
    let non_opponent = vbicq_u64(mask, oo);
    let player_on_ray = vandq_u64(mask, pp);
    let outflank = vandq_u64(neg_u64(non_opponent), player_on_ray);
    vqsubq_u64(outflank, one)
}

/// [`flip_span_pair`] for a pair whose ray mask arrives complemented from the
/// table. The carry seed becomes `oo | cmask`, while `pp & mask` is a BIC.
#[inline]
#[target_feature(enable = "neon")]
fn flip_span_pair_inv(
    cmask: uint64x2_t,
    pp: uint64x2_t,
    oo: uint64x2_t,
    one: uint64x2_t,
) -> uint64x2_t {
    let carry = vaddq_u64(vorrq_u64(oo, cmask), one);
    let player_on_ray = vbicq_u64(pp, cmask);
    let outflank = vandq_u64(carry, player_on_ray);
    vqsubq_u64(outflank, one)
}

#[inline]
#[target_feature(enable = "neon")]
fn neg_u64(x: uint64x2_t) -> uint64x2_t {
    vreinterpretq_u64_s64(vnegq_s64(vreinterpretq_s64_u64(x)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `fold_addp` may only substitute add for OR because the lanes it folds
    /// hold disjoint ray groups; it also has to bit-reverse the right side.
    #[test]
    fn fold_addp_ors_disjoint_lanes_and_reverses_the_right_side() {
        let left = unsafe {
            vsetq_lane_u64::<0>(0x0000_0000_0000_0015, vdupq_n_u64(0x0240_0000_0000_0000))
        };
        let right = unsafe { vsetq_lane_u64::<0>(0x0000_0000_0000_0900, vdupq_n_u64(0x0004_0000)) };
        let expected =
            0x0240_0000_0000_0015u64 | (0x0000_0000_0000_0900u64 | 0x0004_0000).reverse_bits();
        let got = unsafe { fold_addp(left, right) };
        assert_eq!(got, expected);
    }
}
