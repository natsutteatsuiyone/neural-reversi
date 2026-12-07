//! Midgame ProbCut: a minimal 11-parameter location-scale model with scaled
//! verification depth.
//!
//! At a NonPV midgame node (`depth >= 4`), verification runs at
//! [`probcut_depth`]`(depth) = 2 * (depth / 6)`:
//!
//! 1. **Static cut (`depth = 4..5`, `pc_depth = 0`)**: cut immediately when the
//!    corrected static evaluation (`static_eval`) reaches `pc_beta`, with no
//!    verification search.
//! 2. **Screen (`depth >= 6`, `pc_depth >= 2`)**: skip verification when
//!    `static_eval` sits more than [`MIDGAME_SCREEN_MARGINS`] below `pc_beta`
//!    (with an exact fast pre-screen before computing the window).
//! 3. **Verification (`depth >= 6`)**: run a null-window non-selective search
//!    at `pc_depth` (reusing the transposition table). Cut when its score
//!    reaches `beta + ceil(max(w · sigma(x) − mean(x), 0) · Score::SCALE)`
//!    (clamped to [`Score::MAX`], which disables the cut).
//!
//! All 11 floating-point parameters decompose cleanly into:
//! - [`MIDGAME_VERIFY_MODEL`] (3 + 4 = 7): residual bias over
//!   `[1, depth mod 2, cut_node]` and log scale `ln sigma` over
//!   `[1, (pc_depth − 2)/2, (min(ply, 44) − 30)/30, clamp((10 − rem)/10, 0, 1)]`,
//!   where `rem = (60 − ply) − depth` is the plies remaining to game end.
//! - [`MIDGAME_TAIL_BASE`] and [`MIDGAME_PARITY_CREDIT`] (2): tail multiplier
//!   at [`Selectivity::Mid`] and partial odd-depth horizon shift credit.
//! - [`MIDGAME_SCREEN_MARGINS`] (2): static-to-verification screen gaps
//!   `[all_node, cut_node]`.

use crate::constants::INITIAL_EMPTY_COUNT;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::types::Depth;

/// Computes the shallow verification search depth for a midgame node at `depth`.
///
/// Returns `0` for `depth = 4..5` (static-evaluation cut only), `2` for
/// `depth = 6..11`, `4` for `depth = 12..17`, `6` for `depth = 18..23`, etc.
#[inline(always)]
pub const fn probcut_depth(depth: Depth) -> Depth {
    2 * (depth / 6)
}

/// Pass probability below which verification is not searched, indexed by
/// `cut_node`: 10% at expected all nodes, 0.1% at expected cut nodes.
pub const MIDGAME_SCREEN_RATES: [f64; 2] = [0.1, 0.001];

/// Number of [`MidgameVerifyModel`] linear mean terms
/// (`[1, depth mod 2, cut_node]`).
pub const MIDGAME_NUM_MEAN_FEATURES: usize = 3;

/// Number of [`MidgameVerifyModel`] log-scale terms
/// (`[1, (pc_depth - 2)/2, (min(ply, 44) - 30)/30, rem_near]`).
pub const MIDGAME_NUM_SIGMA_FEATURES: usize = 4;

/// Largest `score − beta` the midgame verification model is fitted on, in discs.
pub const MIDGAME_VERIFY_FIT_T_MAX: f64 = 32.0;

/// Maximum ply used in the linear `ply` feature to prevent exponential
/// extrapolation near the endgame.
const MIDGAME_PLY_CAP: usize = 44;

/// Tail multiplier at [`Selectivity::Mid`].
const MIDGAME_TAIL_BASE: f64 = 1.62;

/// Fraction of the fitted odd-depth horizon shift credited when computing cut
/// margins. Crediting the full odd-depth shift (`~+1.5` discs) causes ProbCut
/// to over-prune odd depths (`d = 5, 7, 9, ...`) by chasing the horizon effect.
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

    /// Predicted mean of `deep − verify` in discs, applying partial odd-depth
    /// parity credit (`MIDGAME_PARITY_CREDIT`).
    #[inline(always)]
    pub fn mean(&self, depth: Depth, cut_node: bool) -> f64 {
        let parity = (depth & 1) as f64;
        let cut = f64::from(u8::from(cut_node));
        self.mean[0] + MIDGAME_PARITY_CREDIT * self.mean[1] * parity + self.mean[2] * cut
    }

    /// Predicted residual scale `sigma` of `deep − verify` in discs.
    #[inline(always)]
    pub fn sigma(&self, ply: usize, depth: Depth) -> f64 {
        let (_, xs) = Self::features(ply, depth, false);
        let ls = self.ln_sigma[0]
            + self.ln_sigma[1] * xs[1]
            + self.ln_sigma[2] * xs[2]
            + self.ln_sigma[3] * xs[3];
        ls.clamp(-0.5, 2.5).exp()
    }

    /// Non-negative cut margin `max(w * sigma - mean, 0)` in discs.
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
        let max = Score::MAX.value();
        let pc_beta = beta
            .value()
            .saturating_add(verification.ceil() as i32)
            .min(max);
        let screen_beta = beta
            .value()
            .saturating_add(screen.floor() as i32)
            .clamp(-max, max);
        Self {
            pc_beta: Score::from_raw(pc_beta),
            screen_beta: Score::from_raw(screen_beta),
        }
    }
}

/// Sound lower bound on `screen_beta` before computing the model margin.
///
/// Since `margin >= 0`, `screen_beta >= beta + floor(-MIDGAME_SCREEN_MARGINS[cut_node] * Score::SCALE)`.
#[inline(always)]
pub fn midgame_fast_screen_floor(cut_node: bool, beta: Score) -> Score {
    let max = Score::MAX.value();
    let offset =
        (-MIDGAME_SCREEN_MARGINS[usize::from(cut_node)] * Score::SCALE as f64).floor() as i32;
    Score::from_raw(beta.value().saturating_add(offset).clamp(-max, max))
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
    use crate::types::Depth;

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

    const MAX_RECORDS_PER_DEPTH: usize = 200_000;

    static TRACE: Mutex<(Vec<MidgameTraceRecord>, [usize; NUM_DEPTHS])> =
        Mutex::new((Vec::new(), [0; NUM_DEPTHS]));

    /// Records midgame attempts whose search depth is in `depths` and whose
    /// position hash is divisible by `one_in`. `one_in = 0` disables recording.
    pub fn set_sampling(one_in: u64, depths: std::ops::RangeInclusive<u32>) {
        MIN_DEPTH.store(*depths.start(), Ordering::Relaxed);
        MAX_DEPTH.store(*depths.end(), Ordering::Relaxed);
        TRACE.lock().unwrap().1 = [0; NUM_DEPTHS];
        ONE_IN.store(one_in, Ordering::Relaxed);
    }

    /// Returns and clears the midgame records collected so far.
    pub fn take() -> Vec<MidgameTraceRecord> {
        std::mem::take(&mut TRACE.lock().unwrap().0)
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

/// Main-network weights the midgame model was fitted against.
pub const MIDGAME_PROBCUT_WEIGHTS: &str = "eval-e6bbc4f6.zst";

/// Midgame verification model fitted on visited nodes (`0 <= verify - beta <= 32`)
/// at `probcut_depth(depth) = 2 * (depth / 6)`.
const MIDGAME_VERIFY_MODEL: MidgameVerifyModel = MidgameVerifyModel {
    mean: [-2.3243, 1.5183, 2.1963],
    ln_sigma: [0.7601, -0.1903, 0.5924, 0.3274],
};

/// Screen margins (`verify − static_eval`) in discs, indexed by `cut_node`: `[all_node, cut_node]`.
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
        let w = midgame_tail_multiplier(Selectivity::Mid);
        // Remaining plies: ply=30, d=10 -> rem=20 vs ply=46, d=10 -> rem=4
        let far = MIDGAME_VERIFY_MODEL.sigma(30, 10);
        let near = MIDGAME_VERIFY_MODEL.sigma(46, 10);
        assert!(near > far, "near={near} <= far={far}");

        // Expected all nodes have higher cut margin than expected cut nodes.
        let m_all = MIDGAME_VERIFY_MODEL.margin(30, 10, false, w);
        let m_cut = MIDGAME_VERIFY_MODEL.margin(30, 10, true, w);
        assert!(m_all > m_cut, "m_all={m_all} <= m_cut={m_cut}");

        // Deeper verification (pc_depth = 4 vs 2) shrinks residual scale at equal ply/rem.
        assert!(MIDGAME_VERIFY_MODEL.sigma(24, 12) < MIDGAME_VERIFY_MODEL.sigma(24, 8));
    }

    #[test]
    fn window_thresholds_clamp_at_score_max() {
        let win = midgame_probcut_window(20, 8, Selectivity::Mid, true, Score::MAX);
        assert_eq!(win.pc_beta, Score::MAX);
    }
}
