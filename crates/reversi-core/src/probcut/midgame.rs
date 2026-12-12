//! Midgame ProbCut uses an 11-parameter location-scale model at non-PV nodes
//! of depth 4 or greater: the 7 fitted coefficients of [`MidgameVerifyModel`]
//! plus the hand-set `MIDGAME_TAIL_BASE`, `MIDGAME_PARITY_CREDIT` and two
//! `MIDGAME_SCREEN_MARGINS`.
//!
//! The verification threshold is `pc_beta = beta + ceil(margin · Score::SCALE)`,
//! where [`MidgameVerifyModel::margin`] combines the fitted residual scale and
//! mean with a selectivity-dependent tail multiplier. A threshold clamped to
//! [`Score::MAX`] disables the cut.
//!
//! At depths 4 and 5, the corrected static evaluation alone must reach `pc_beta`.
//! At greater depths, it must reach [`MidgameWindow::screen_beta`] to start a
//! non-selective null-window search at [`probcut_depth`]. This search reuses the
//! transposition table and must reach `pc_beta` to cut.
//!
//! The screen rounds `(margin − MIDGAME_SCREEN_MARGINS[cut_node]) · Score::SCALE`
//! down before adding it to `beta`. [`midgame_fast_screen_floor`] can reject
//! nodes before computing the model margin.

use crate::constants::INITIAL_EMPTY_COUNT;
use crate::probcut::{Selectivity, screen_threshold, verification_threshold};
use crate::score::Score;
use crate::search::Depth;

/// Computes the shallow verification search depth for a midgame node at `depth`.
///
/// Returns `0` for `depth = 4..5` (static-evaluation cut only), `2` for
/// `depth = 6..11`, `4` for `depth = 12..17`, `6` for `depth = 18..23`, etc.
#[inline(always)]
pub const fn probcut_depth(depth: Depth) -> Depth {
    2 * (depth / 6)
}

/// Upper-tail probabilities for the `verify − static_eval` quantiles reported
/// by `datagen fit-midgame-probcut`, indexed by `cut_node`.
pub const MIDGAME_SCREEN_RATES: [f64; 2] = [0.1, 0.001];

/// Number of [`MidgameVerifyModel`] linear mean terms.
pub const MIDGAME_NUM_MEAN_FEATURES: usize = 3;

/// Number of [`MidgameVerifyModel`] log-scale terms.
pub const MIDGAME_NUM_SIGMA_FEATURES: usize = 4;

/// Largest `score − beta` the midgame verification model is fitted on, in discs.
pub const MIDGAME_VERIFY_FIT_T_MAX: f64 = 32.0;

/// Maximum ply used in the linear `ply` feature to prevent exponential
/// extrapolation near the endgame.
const MIDGAME_PLY_CAP: usize = 44;

/// Tail multiplier at [`Selectivity::Mid`].
const MIDGAME_TAIL_BASE: f64 = 1.62;

/// Fraction of the fitted odd-depth horizon shift credited when computing cut
/// margins. Crediting the full shift over-prunes odd depths.
const MIDGAME_PARITY_CREDIT: f64 = 0.35;

/// Tail multiplier `w` for midgame ProbCut at `selectivity`.
#[inline(always)]
pub fn midgame_tail_multiplier(selectivity: Selectivity) -> f64 {
    MIDGAME_TAIL_BASE * selectivity.t_value() * (1.0 / 1.5)
}

/// Compact 7-parameter location-scale model of `deep − verify` in midgame search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MidgameVerifyModel {
    /// Linear mean coefficients for `[1, depth mod 2, cut_node]`, in discs.
    pub mean: [f64; MIDGAME_NUM_MEAN_FEATURES],
    /// Log-scale coefficients for
    /// `[1, (pc_depth − 2)/2, (min(ply, 44) − 30)/30, clamp((10 − rem)/10, 0, 1)]`.
    /// `pc_depth` is the [`probcut_depth`] and `rem = 60 − ply − depth` counts
    /// empty squares beyond the search horizon.
    pub ln_sigma: [f64; MIDGAME_NUM_SIGMA_FEATURES],
}

impl MidgameVerifyModel {
    /// Extracts the mean and log-scale feature vectors for a midgame node.
    #[inline(always)]
    pub fn features(
        ply: usize,
        depth: Depth,
        cut_node: bool,
    ) -> (
        [f64; MIDGAME_NUM_MEAN_FEATURES],
        [f64; MIDGAME_NUM_SIGMA_FEATURES],
    ) {
        let pc_depth = probcut_depth(depth);
        let parity = (depth & 1) as f64;
        let cut = f64::from(u8::from(cut_node));
        let sh = (pc_depth as f64 - 2.0) * 0.5;
        let ply_c = (ply.min(MIDGAME_PLY_CAP) as f64 - 30.0) * (1.0 / 30.0);
        let empties = INITIAL_EMPTY_COUNT.saturating_sub(ply);
        let rem = empties.saturating_sub(depth as usize);
        let rem_near = ((10.0 - rem as f64) * 0.1).clamp(0.0, 1.0);
        ([1.0, parity, cut], [1.0, sh, ply_c, rem_near])
    }

    /// Non-negative cut margin `max(w * sigma - mean, 0)` in discs, with
    /// partial credit for the fitted odd-depth shift.
    #[inline(always)]
    pub fn margin(&self, ply: usize, depth: Depth, cut_node: bool, w: f64) -> f64 {
        let (xm, xs) = Self::features(ply, depth, cut_node);
        let mu = self.mean[0] * xm[0]
            + MIDGAME_PARITY_CREDIT * self.mean[1] * xm[1]
            + self.mean[2] * xm[2];
        let ls = self.ln_sigma[0] * xs[0]
            + self.ln_sigma[1] * xs[1]
            + self.ln_sigma[2] * xs[2]
            + self.ln_sigma[3] * xs[3];
        let sig = ls.clamp(-0.5, 2.5).exp();
        (w * sig - mu).max(0.0)
    }
}

/// Raw score bounds of one midgame ProbCut attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MidgameWindow {
    /// The verification passes when its score is at least this.
    pub pc_beta: Score,
    /// The verification runs only when the corrected static evaluation is at least this.
    pub screen_beta: Score,
}

impl MidgameWindow {
    /// Computes `(verification_margin, screen_margin)` scaled by [`Score::SCALE`].
    #[inline(always)]
    pub(crate) fn scaled_margins(
        ply: usize,
        depth: Depth,
        selectivity: Selectivity,
        cut_node: bool,
    ) -> (f64, f64) {
        let scale = Score::SCALE as f64;
        let margin =
            MIDGAME_VERIFY_MODEL.margin(ply, depth, cut_node, midgame_tail_multiplier(selectivity));
        let screen = margin - MIDGAME_SCREEN_MARGINS[usize::from(cut_node)];
        (margin * scale, screen * scale)
    }

    /// Converts scaled margins into clamped raw score thresholds.
    #[inline(always)]
    pub(crate) fn from_scaled_margins(beta: Score, verification: f64, screen: f64) -> Self {
        Self {
            pc_beta: verification_threshold(beta, verification),
            screen_beta: screen_threshold(beta, screen),
        }
    }
}

/// Sound lower bound on `screen_beta` before computing the model margin.
///
/// A zero margin gives the lowest possible threshold after rounding and clamping.
#[inline(always)]
pub fn midgame_fast_screen_floor(cut_node: bool, beta: Score) -> Score {
    screen_threshold(
        beta,
        -MIDGAME_SCREEN_MARGINS[usize::from(cut_node)] * Score::SCALE as f64,
    )
}

/// Returns the midgame ProbCut window of a node.
///
/// `beta` is the null-window beta. The caller skips verification when
/// `pc_beta` reaches [`Score::MAX`].
#[inline(always)]
pub fn midgame_probcut_window(
    ply: usize,
    depth: Depth,
    selectivity: Selectivity,
    cut_node: bool,
    beta: Score,
) -> MidgameWindow {
    let (verification, screen) = MidgameWindow::scaled_margins(ply, depth, selectivity, cut_node);
    MidgameWindow::from_scaled_margins(beta, verification, screen)
}

/// Samples of midgame ProbCut attempts, used to fit and check the model on
/// the positions the search actually visits.
#[cfg(feature = "probcut-trace")]
pub mod trace {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    use crate::board::Board;
    use crate::score::Score;
    use crate::search::Depth;

    /// One midgame ProbCut attempt.
    #[derive(Clone, Copy, Debug)]
    pub struct MidgameTraceRecord {
        /// Position at the node, side to move first.
        pub board: Board,
        /// Deep search depth at the node.
        pub depth: Depth,
        /// Null-window beta at the node.
        pub beta: Score,
        /// Whether the node was searched as an expected cut node.
        pub cut_node: bool,
        /// Corrected static evaluation at the node.
        pub static_eval: Score,
        /// The score ProbCut returned, if it cut.
        pub result: Option<Score>,
    }

    const NUM_DEPTHS: usize = 61;

    static ONE_IN: AtomicU64 = AtomicU64::new(0);
    static MIN_DEPTH: AtomicU32 = AtomicU32::new(4);
    static MAX_DEPTH: AtomicU32 = AtomicU32::new(u32::MAX);

    /// Maximum buffered attempts per depth between drains.
    pub const MAX_RECORDS_PER_DEPTH: usize = 200_000;

    static TRACE: Mutex<(Vec<MidgameTraceRecord>, [usize; NUM_DEPTHS])> =
        Mutex::new((Vec::new(), [0; NUM_DEPTHS]));

    /// Records midgame attempts whose search depth is in `depths` and whose
    /// position hash is divisible by `one_in`. `one_in = 0` disables recording
    /// without draining the buffer or resetting its quotas.
    pub fn set_sampling(one_in: u64, depths: std::ops::RangeInclusive<u32>) {
        MIN_DEPTH.store(*depths.start(), Ordering::Relaxed);
        MAX_DEPTH.store(*depths.end(), Ordering::Relaxed);
        ONE_IN.store(one_in, Ordering::Relaxed);
    }

    /// Drains the buffer and resets the per-depth quotas.
    ///
    /// # Errors
    ///
    /// If any records were dropped, discards the batch and returns the lowest
    /// depth that overflowed.
    pub fn take() -> Result<Vec<MidgameTraceRecord>, usize> {
        let (records, counts) =
            std::mem::replace(&mut *TRACE.lock().unwrap(), (Vec::new(), [0; NUM_DEPTHS]));
        match counts.iter().position(|&n| n > MAX_RECORDS_PER_DEPTH) {
            Some(depth) => Err(depth),
            None => Ok(records),
        }
    }

    pub(crate) fn record(
        board: &Board,
        depth: Depth,
        beta: Score,
        cut_node: bool,
        static_eval: Score,
        result: Option<Score>,
    ) {
        let one_in = ONE_IN.load(Ordering::Relaxed);
        if one_in != 0
            && (MIN_DEPTH.load(Ordering::Relaxed)..=MAX_DEPTH.load(Ordering::Relaxed))
                .contains(&depth)
            && board.hash().is_multiple_of(one_in)
        {
            let mut trace = TRACE.lock().unwrap();
            let (records, counts) = &mut *trace;
            let idx = (depth as usize).min(NUM_DEPTHS - 1);
            let count = &mut counts[idx];
            if *count >= MAX_RECORDS_PER_DEPTH {
                *count = MAX_RECORDS_PER_DEPTH + 1;
                return;
            }
            *count += 1;
            records.push(MidgameTraceRecord {
                board: *board,
                depth,
                beta,
                cut_node,
                static_eval,
                result,
            });
        }
    }
}

// Generated by `datagen fit-midgame-probcut`.
/// Main-network weights the midgame model was fitted against.
pub const MIDGAME_PROBCUT_WEIGHTS: &str = "eval-9c7b9796.nrw";

/// Midgame verification model at `probcut_depth(depth) = 2 * (depth / 6)`.
const MIDGAME_VERIFY_MODEL: MidgameVerifyModel = MidgameVerifyModel {
    mean: [-2.1327, 1.2856, 2.2713],
    ln_sigma: [0.6928, -0.1843, 0.6315, 0.3982],
};

/// Screen margins (`verify − static_eval`) in discs, indexed by `cut_node`: `[all_node, cut_node]`.
///
/// Set by hand: `datagen fit-midgame-probcut` prints the empirical
/// [`MIDGAME_SCREEN_RATES`] quantiles but does not generate these values.
const MIDGAME_SCREEN_MARGINS: [f64; 2] = [3.0, 7.5];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::DiscScore;

    #[test]
    fn model_was_fitted_for_the_engine_main_network() {
        assert_eq!(MIDGAME_PROBCUT_WEIGHTS, crate::eval::EVAL_FILE_NAME);
    }

    #[test]
    fn probcut_depth_scales_in_even_steps_below_depth() {
        assert_eq!(probcut_depth(4), 0);
        assert_eq!(probcut_depth(5), 0);
        assert_eq!(probcut_depth(6), 2);
        assert_eq!(probcut_depth(11), 2);
        assert_eq!(probcut_depth(12), 4);
        assert_eq!(probcut_depth(18), 6);
        assert_eq!(probcut_depth(24), 8);
        for d in 4..=60 {
            let pc = probcut_depth(d);
            assert!(pc < d && pc.is_multiple_of(2));
        }
    }

    #[test]
    fn tail_multiplier_increases_with_selectivity() {
        assert!(midgame_tail_multiplier(Selectivity::Mid) > 0.0);
        assert!(
            midgame_tail_multiplier(Selectivity::Level1)
                < midgame_tail_multiplier(Selectivity::Mid)
        );
        assert!(
            midgame_tail_multiplier(Selectivity::Mid)
                < midgame_tail_multiplier(Selectivity::Level4)
        );
    }

    #[test]
    fn fast_screen_floor_never_exceeds_screen_beta() {
        for ply in [10, 25, 38, 50] {
            for depth in [4, 8, 12, 20, 28] {
                for cut_node in [false, true] {
                    for beta_discs in [-40, -10, 0, 10, 40] {
                        let beta = Score::from_disc_diff(DiscScore::new(beta_discs));
                        let floor = midgame_fast_screen_floor(cut_node, beta);
                        let win =
                            midgame_probcut_window(ply, depth, Selectivity::Mid, cut_node, beta);
                        assert!(
                            floor <= win.screen_beta,
                            "ply={ply} d={depth} cut={cut_node} beta={beta_discs}: floor={floor:?} > screen={:?}",
                            win.screen_beta
                        );
                        assert!(win.pc_beta >= beta);
                        assert!(win.pc_beta <= Score::MAX);
                    }
                }
            }
        }
    }

    #[test]
    fn verification_margin_grows_near_endgame_and_at_all_nodes() {
        let threshold = |ply, depth, cut_node| {
            midgame_probcut_window(ply, depth, Selectivity::Mid, cut_node, Score::ZERO).pc_beta
        };
        // Same ply, parity and verification depth, with 6 vs 10 empties beyond the horizon.
        assert!(threshold(44, 10, false) > threshold(44, 6, false));
        assert!(threshold(30, 10, false) > threshold(30, 10, true));
        // Deeper verification with the near-endgame feature held at zero.
        assert!(threshold(24, 12, false) < threshold(24, 8, false));
    }

    #[test]
    fn odd_depths_receive_only_part_of_the_fitted_parity_shift() {
        let threshold = |depth| {
            midgame_probcut_window(20, depth, Selectivity::Mid, false, Score::ZERO)
                .pc_beta
                .value()
        };
        // Depths 6 and 7 share the verification depth and every scale feature,
        // so the thresholds differ only by the credited parity shift and rounding.
        let full_shift = MIDGAME_VERIFY_MODEL.mean[1] * Score::SCALE as f64;
        let drop = f64::from(threshold(6) - threshold(7));
        assert!(
            (drop - MIDGAME_PARITY_CREDIT * full_shift).abs() <= 1.0,
            "drop={drop} full_shift={full_shift}"
        );
        assert!(
            drop < full_shift - 1.0,
            "drop={drop} full_shift={full_shift}"
        );
    }

    #[test]
    fn window_thresholds_clamp_at_score_max() {
        let win = midgame_probcut_window(20, 8, Selectivity::Mid, true, Score::MAX);
        assert_eq!(win.pc_beta, Score::MAX);
    }

    #[cfg(feature = "probcut-trace")]
    #[test]
    fn trace_drains_reset_depth_quotas_and_report_dropped_attempts() {
        use crate::board::Board;
        use trace::MAX_RECORDS_PER_DEPTH;

        // A real non-root node cannot reach depth 60, even in parallel tests.
        let depth = INITIAL_EMPTY_COUNT as Depth;
        let board = Board::new();
        let record = || trace::record(&board, depth, Score::ZERO, false, Score::ZERO, None);
        trace::set_sampling(1, depth..=depth);
        for _ in 0..MAX_RECORDS_PER_DEPTH {
            record();
        }
        assert_eq!(trace::take().unwrap().len(), MAX_RECORDS_PER_DEPTH);
        record();
        assert_eq!(trace::take().unwrap().len(), 1);

        for _ in 0..=MAX_RECORDS_PER_DEPTH {
            record();
        }
        trace::set_sampling(0, depth..=depth);
        assert_eq!(trace::take().unwrap_err(), depth as usize);
        trace::set_sampling(1, depth..=depth);
        record();
        trace::set_sampling(0, depth..=depth);
        assert_eq!(trace::take().unwrap().len(), 1);
    }
}
