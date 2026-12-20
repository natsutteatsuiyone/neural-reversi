//! AArch64-specialized last-empty-square scoring for the shared tables.

use crate::score::DISC_SCORE_MAX;
use crate::score::DiscScore;
use crate::square::Square;

use super::solve1_tables::{AARCH64_PARAMS, COUNT_PAIR, META_HAS_D9, MULT_D9};

#[inline(always)]
pub(super) fn solve1(player: u64, alpha: DiscScore, sq: Square) -> DiscScore {
    let alpha = alpha.value();
    // SAFETY: the table has one entry per square.
    let pp = unsafe { AARCH64_PARAMS.get_unchecked(sq.index()) };
    let meta = pp.meta;
    let c0 = ((meta >> 8) & 0xff) as usize;
    let c1 = ((meta >> 16) & 0xff) as usize;
    let c2 = ((meta >> 24) & 0xff) as usize;

    let idx0 = ((player & pp.mask_v).wrapping_mul(pp.mult_v) >> 56) as usize;
    let idx1 = ((player >> (meta as u32 & 0xff)) & 0xff) as usize;
    // Non-addend squares have addend7 = 0 and post_mask7 = !0.
    let idx2 = (((player & pp.mask_d7).wrapping_add(pp.addend7) & pp.post_mask7)
        .wrapping_mul(pp.mult_d7)
        >> 56) as usize;

    // Each entry holds the mover's line count in its low byte and the
    // opponent's in its high byte, so both sides are summed in one pass.
    let pair = &COUNT_PAIR.0;
    // SAFETY: `c0`..`c3` are COUNT_PAIR class numbers packed into `meta` by
    // the const-generated parameter table, and every extractor yields a byte
    // (`>> 56` or `& 0xff`).
    let mut packed = unsafe {
        *pair.get_unchecked(c0).get_unchecked(idx0) as u32
            + *pair.get_unchecked(c1).get_unchecked(idx1) as u32
            + *pair.get_unchecked(c2).get_unchecked(idx2) as u32
    };
    if meta & META_HAS_D9 != 0 {
        let c3 = ((meta >> 32) & 0xff) as usize;
        let idx3 = ((player & pp.mask_d9).wrapping_mul(MULT_D9) >> 56) as usize;
        // SAFETY: as above; `c3` is valid whenever `META_HAS_D9` is set.
        packed += unsafe { *pair.get_unchecked(c3).get_unchecked(idx3) as u32 };
    }
    let nf = (packed & 0xff) as i32;
    let nf2 = (packed >> 8) as i32;

    let score_base = 2 * player.count_ones() as i32 - DISC_SCORE_MAX.value() + 2;
    let sip = if score_base > 0 {
        score_base
    } else {
        score_base - 2
    };

    // Use `&` so the second predicate stays non-short-circuiting.
    let zero_path = if (sip > alpha) & (nf2 > 0) {
        score_base - 2 - nf2
    } else {
        sip
    };

    DiscScore::new(if nf != 0 { score_base + nf } else { zero_path })
}
