//! Late move reductions for midgame NonPV nodes.
//!
//! Moves ordered late are first searched at a reduced depth. The reduction
//! grows with depth and move count and with how far the move's ordering value
//! falls short of alpha.

use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::node_type::NodeType;

pub const LMR_MIN_DEPTH: Depth = 5;

const LMR_FAST_MIN_DEPTH: Depth = 4;

const LMR_FAST_EVAL_MARGIN: i32 = 2 * Score::SCALE;

/// Fraction bits of the fixed-point reduction curve (1/256 ply).
const LMR_FRAC_BITS: u32 = 8;

#[rustfmt::skip]
const LMR_LOG: [u16; 61] = [
       0,    0,  177,  281,  355,  412,  459,  498,  532,  562,
     589,  614,  636,  657,  676,  693,  710,  725,  740,  754,
     767,  779,  791,  803,  814,  824,  834,  844,  853,  862,
     871,  879,  887,  895,  903,  910,  917,  924,  931,  938,
     944,  951,  957,  963,  969,  975,  980,  986,  991,  996,
    1001, 1007, 1012, 1016, 1021, 1026, 1030, 1035, 1039, 1044,
    1048,
];

/// Constant term of the reduction curve, in 1/256 ply.
const LMR_OFFSET: i32 = 128;

const LMR_LOG_DIV: i32 = (5 << LMR_FRAC_BITS) / 2;

const LMR_SHORTFALL_CENTER: i32 = 4 * Score::SCALE;

const _: () = assert!(Score::SCALE == 1 << LMR_FRAC_BITS);
const LMR_MARGIN_SHIFT: u32 = 1;

const LMR_MARGIN_MIN: i32 = -(2 << LMR_FRAC_BITS);

const LMR_MARGIN_MAX: i32 = 6 << LMR_FRAC_BITS;

/// Reduction given back at nodes that have been on a principal variation,
/// in 1/256 ply.
const LMR_TT_PV_CREDIT: i32 = 1 << LMR_FRAC_BITS;

#[expect(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn compute_lmr_reduction<NT: NodeType>(
    selectivity: Selectivity,
    depth: Depth,
    move_count: usize,
    n_moves: usize,
    tt_pv: bool,
    has_tt_move: bool,
    move_value: i32,
    alpha: Score,
    static_eval: Option<Score>,
) -> Depth {
    if NT::PV_NODE || !selectivity.is_enabled() || depth < LMR_FAST_MIN_DEPTH {
        return 0;
    }

    let min_move_count = if has_tt_move { 3 } else { 2 };
    if move_count < min_move_count || n_moves <= min_move_count {
        return 0;
    }

    if depth < LMR_MIN_DEPTH {
        return Depth::from(
            !tt_pv
                && static_eval.is_some_and(|se| se.value() <= alpha.value() + LMR_FAST_EVAL_MARGIN),
        );
    }

    let shortfall = alpha.value() - move_value;
    let margin = ((shortfall - LMR_SHORTFALL_CENTER) >> LMR_MARGIN_SHIFT)
        .clamp(LMR_MARGIN_MIN, LMR_MARGIN_MAX);

    let tt_pv_credit = if tt_pv { LMR_TT_PV_CREDIT } else { 0 };
    let reduction = (lmr_curve(depth, move_count) + margin - tt_pv_credit) >> LMR_FRAC_BITS;

    (reduction.max(0) as Depth).min(lmr_max_reduction(depth))
}

#[inline(always)]
fn lmr_curve(depth: Depth, move_count: usize) -> i32 {
    const LAST: usize = LMR_LOG.len() - 1;
    let log_depth = LMR_LOG[(depth as usize).min(LAST)] as i32;
    let log_move_count = LMR_LOG[move_count.min(LAST)] as i32;

    LMR_OFFSET + log_depth * log_move_count / LMR_LOG_DIV
}

#[inline(always)]
fn lmr_max_reduction(depth: Depth) -> Depth {
    depth - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::DiscScore;
    use crate::search::node_type::{NonPV, PV};

    fn at_neutral_margin<NT: NodeType>(
        selectivity: Selectivity,
        depth: Depth,
        move_count: usize,
        n_moves: usize,
        has_tt_move: bool,
    ) -> Depth {
        compute_lmr_reduction::<NT>(
            selectivity,
            depth,
            move_count,
            n_moves,
            false,
            has_tt_move,
            Score::ZERO.value() - LMR_SHORTFALL_CENTER,
            Score::ZERO,
            Some(Score::ZERO),
        )
    }

    #[test]
    fn no_reduction_below_the_gating_thresholds() {
        assert_eq!(
            at_neutral_margin::<NonPV>(Selectivity::Level1, LMR_FAST_MIN_DEPTH - 1, 10, 10, false),
            0
        );
        assert_eq!(
            at_neutral_margin::<NonPV>(Selectivity::Level1, 8, 2, 10, true),
            0
        );
        assert_eq!(
            at_neutral_margin::<NonPV>(Selectivity::Level1, 8, 2, 2, false),
            0
        );
        assert_eq!(
            at_neutral_margin::<NonPV>(Selectivity::Level1, 8, 6, 3, true),
            0
        );
        assert_eq!(
            at_neutral_margin::<NonPV>(Selectivity::None, 8, 6, 10, false),
            0
        );
    }

    #[test]
    fn fast_depth4_reduction_gates_on_tt_pv_and_static_eval() {
        let fast = |tt_pv: bool, has_tt_move: bool, mc: usize, n: usize, se: Option<Score>| {
            compute_lmr_reduction::<NonPV>(
                Selectivity::Mid,
                LMR_FAST_MIN_DEPTH,
                mc,
                n,
                tt_pv,
                has_tt_move,
                0,
                Score::ZERO,
                se,
            )
        };
        assert_eq!(
            fast(
                false,
                true,
                3,
                4,
                Some(Score::from_raw(LMR_FAST_EVAL_MARGIN))
            ),
            1
        );
        assert_eq!(
            fast(
                false,
                true,
                3,
                4,
                Some(Score::from_raw(LMR_FAST_EVAL_MARGIN + 1))
            ),
            0
        );
        assert_eq!(fast(true, true, 3, 4, Some(Score::ZERO)), 0);
        assert_eq!(fast(false, true, 3, 4, None), 0);
        assert_eq!(fast(false, false, 2, 3, Some(Score::ZERO)), 1);
        assert_eq!(fast(false, true, 2, 10, Some(Score::ZERO)), 0);
    }

    #[test]
    fn curve_grows_monotonically_in_depth_and_move_count() {
        assert_eq!(lmr_curve(LMR_MIN_DEPTH, 3) >> LMR_FRAC_BITS, 1);
        assert_eq!(lmr_curve(8, 6) >> LMR_FRAC_BITS, 1);
        assert_eq!(lmr_curve(16, 11) >> LMR_FRAC_BITS, 3);
        assert_eq!(lmr_curve(24, 21) >> LMR_FRAC_BITS, 4);

        for depth in LMR_MIN_DEPTH..=60 {
            for move_count in 2..34 {
                let curve = lmr_curve(depth, move_count);
                assert!(curve <= lmr_curve(depth + 1, move_count));
                assert!(curve <= lmr_curve(depth, move_count + 1));
            }
        }
    }

    #[test]
    fn ordering_margin_shifts_the_reduction_around_neutral_shortfall() {
        let margin_reduction = |shortfall_discs: i32| {
            compute_lmr_reduction::<NonPV>(
                Selectivity::Level1,
                16,
                6,
                20,
                false,
                true,
                Score::from_disc_diff(DiscScore::new(-shortfall_discs)).value(),
                Score::ZERO,
                Some(Score::ZERO),
            )
        };

        assert_eq!(margin_reduction(4), 2);
        assert_eq!(margin_reduction(2), 1);
        assert_eq!(margin_reduction(0), 0);
        assert_eq!(margin_reduction(-40), 0);
        assert_eq!(margin_reduction(6), 3);
        assert_eq!(margin_reduction(16), 8);
        assert_eq!(margin_reduction(40), 8);
    }

    #[test]
    fn tt_pv_credit_lowers_the_reduction_but_never_below_zero() {
        let reduction = |tt_pv: bool, shortfall_discs: i32| {
            compute_lmr_reduction::<NonPV>(
                Selectivity::Level1,
                16,
                6,
                20,
                tt_pv,
                true,
                Score::from_disc_diff(DiscScore::new(-shortfall_discs)).value(),
                Score::ZERO,
                Some(Score::ZERO),
            )
        };

        assert_eq!(reduction(false, 4), 2);
        assert_eq!(reduction(true, 4), 1);
        assert_eq!(reduction(true, -40), 0);
    }

    #[test]
    fn pv_nodes_are_never_reduced() {
        assert_eq!(
            at_neutral_margin::<PV>(Selectivity::Level1, 8, 6, 10, false),
            0
        );
        assert_eq!(
            at_neutral_margin::<PV>(Selectivity::Level1, 15, 16, 20, false),
            0
        );
    }

    #[test]
    fn reduction_is_capped_by_depth_without_overflow() {
        assert_eq!(
            compute_lmr_reduction::<NonPV>(
                Selectivity::Level1,
                LMR_MIN_DEPTH,
                16,
                20,
                false,
                true,
                Score::from_disc_diff(DiscScore::new(-40)).value(),
                Score::ZERO,
                Some(Score::ZERO),
            ),
            LMR_MIN_DEPTH - 1
        );
        assert_eq!(lmr_max_reduction(30), 29);
        assert_eq!(
            at_neutral_margin::<NonPV>(Selectivity::Level1, u32::MAX, 16, 20, true),
            5
        );
    }
}
