//! Midgame ProbCut: a minimal 15-parameter location-scale model with scaled
//! verification depth and cheap board-volatility features.
//!
//! At a NonPV midgame node (`depth >= 4`), verification runs at
//! [`probcut_depth`]`(depth) = 2 * (depth / 6)`:
//!
//! 1. **Static cut (`depth = 4..5`, `pc_depth = 0`)**: cut immediately when the
//!    corrected static evaluation (`static_eval`) reaches `pc_beta`, with no
//!    verification search.
//! 2. **Screen (`depth >= 6`, `pc_depth >= 2`)**: skip verification when
//!    `static_eval` sits more than [`MIDGAME_SCREEN_MARGINS`] below `pc_beta`
//!    (with an exact fast pre-screen before extracting board features and
//!    computing the window).
//! 3. **Verification (`depth >= 6`)**: run a null-window non-selective search
//!    at `pc_depth` (reusing the transposition table). Cut when
//!    its score reaches `beta + ceil(max(w · sigma(x) − mean(x), 0) · Score::SCALE)`
//!    (clamped to [`Score::MAX`], which disables the cut).
//!
//! All 15 floating-point parameters decompose cleanly into:
//! - [`MIDGAME_VERIFY_MODEL`] (4 + 7 = 11): residual bias over
//!   `[1, depth mod 2, cut_node, clamp((s0 - beta)/16, 0, 1)]` and log scale
//!   `ln sigma` over `[1, (pc_depth - 2)/2, bucket_gap,
//!   (min(ply, 44) - 30)/30, clamp((10 - rem)/10, 0, 1),
//!   total_mobility / 20, empty_corners / 4]`, where `bucket_gap = ((depth % 6) - 2.5) * 0.2`
//!   for `pc_depth > 0` (`0` otherwise) and `rem = (60 - ply) - depth`
//!   is the plies remaining to game end.
//! - [`MIDGAME_TAIL_BASE`] and [`MIDGAME_PARITY_CREDIT`] (2): tail multiplier
//!   at [`Selectivity::Mid`] and partial odd-depth horizon shift credit.
//! - [`MIDGAME_SCREEN_MARGINS`] (2): static-to-verification screen gaps
//!   `[all_node, cut_node]`.

use crate::bitboard::Bitboard;
use crate::constants::INITIAL_EMPTY_COUNT;
use crate::probcut::{Selectivity, screen_threshold, verification_threshold};
use crate::score::Score;
use crate::search::Depth;

/// Cheap board features governing midgame evaluation volatility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MidgameNodeFeatures {
    /// Sum of legal moves of both players (`player_moves + opponent_moves`).
    pub total_mobility: u32,
    /// Number of empty corners (`0..=4`).
    pub empty_corners: u32,
    /// Number of occupied X-squares (`B2`, `G2`, `B7`, `G7`) adjacent to an empty corner (`0..=4`).
    pub exposed_x: u32,
}

impl MidgameNodeFeatures {
    const CORNERS: u64 = 0x8100_0000_0000_0081;
    const A1: u64 = 1u64 << 0;
    const H1: u64 = 1u64 << 7;
    const A8: u64 = 1u64 << 56;
    const H8: u64 = 1u64 << 63;

    /// Extracts volatility features from player/opponent bitboards and `player_moves`.
    #[inline(always)]
    pub fn from_bitboards(player: Bitboard, opponent: Bitboard, player_moves: u32) -> Self {
        let opponent_moves = opponent.legal_moves(player).count();
        let occupied = (player | opponent).bits();
        let empty_corners_bb = !occupied & Self::CORNERS;
        let adjacent_x = ((empty_corners_bb & Self::A1) << 9)
            | ((empty_corners_bb & Self::H1) << 7)
            | ((empty_corners_bb & Self::A8) >> 7)
            | ((empty_corners_bb & Self::H8) >> 9);
        Self {
            total_mobility: player_moves + opponent_moves,
            empty_corners: empty_corners_bb.count_ones(),
            exposed_x: (occupied & adjacent_x).count_ones(),
        }
    }
}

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

/// Number of [`MidgameVerifyModel`] linear mean terms
/// (`[1, depth mod 2, cut_node, clamp((s0 - beta)/16, 0, 1)]`).
pub const MIDGAME_NUM_MEAN_FEATURES: usize = 4;

/// Number of [`MidgameVerifyModel`] log-scale terms
/// (`[1, (pc_depth - 2)/2, bucket_gap, (min(ply, 44) - 30)/30, rem_near, total_mobility/20, empty_corners/4]`).
pub const MIDGAME_NUM_SIGMA_FEATURES: usize = 7;

/// Largest `score − beta` the midgame verification model is fitted on, in discs.
pub const MIDGAME_VERIFY_FIT_T_MAX: f64 = 32.0;

/// Maximum ply used in the linear `ply` feature to prevent exponential
/// extrapolation near the endgame.
const MIDGAME_PLY_CAP: usize = 44;

/// Tail multiplier at [`Selectivity::Mid`].
const MIDGAME_TAIL_BASE: f64 = 1.46;

/// Fraction of the fitted odd-depth horizon shift credited when computing cut
/// margins. Crediting the full shift over-prunes odd depths.
const MIDGAME_PARITY_CREDIT: f64 = 0.35;

/// Tail multiplier `w` for midgame ProbCut at `selectivity`.
#[inline(always)]
pub fn midgame_tail_multiplier(selectivity: Selectivity) -> f64 {
    MIDGAME_TAIL_BASE * selectivity.t_value() * (1.0 / 1.5)
}

/// Compact 11-parameter location-scale model of `deep − verify` in midgame search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MidgameVerifyModel {
    /// Linear mean coefficients for `[1, depth mod 2, cut_node, clamp((s0 - beta)/16, 0, 1)]`, in discs.
    pub mean: [f64; MIDGAME_NUM_MEAN_FEATURES],
    /// Log-scale coefficients for
    /// `[1, (pc_depth - 2)/2, bucket_gap, (min(ply, 44) - 30)/30, clamp((10 - rem)/10, 0, 1), total_mobility/20, empty_corners/4]`.
    pub ln_sigma: [f64; MIDGAME_NUM_SIGMA_FEATURES],
}

impl MidgameVerifyModel {
    /// Extracts the mean and log-scale feature vectors for a midgame node.
    #[inline(always)]
    pub fn features(
        ply: usize,
        depth: Depth,
        cut_node: bool,
        beta_discs: f64,
        s0_discs: f64,
        features: MidgameNodeFeatures,
    ) -> (
        [f64; MIDGAME_NUM_MEAN_FEATURES],
        [f64; MIDGAME_NUM_SIGMA_FEATURES],
    ) {
        let pc_depth = probcut_depth(depth);
        let parity = (depth & 1) as f64;
        let cut = f64::from(u8::from(cut_node));
        let d0_pos = ((s0_discs - beta_discs) * (1.0 / 16.0)).clamp(0.0, 1.0);
        let sh = (pc_depth as f64 - 2.0) * 0.5;
        let gap = if pc_depth == 0 {
            0.0
        } else {
            ((depth % 6) as f64 - 2.5) * 0.2
        };
        let ply_c = (ply.min(MIDGAME_PLY_CAP) as f64 - 30.0) * (1.0 / 30.0);
        let empties = INITIAL_EMPTY_COUNT.saturating_sub(ply);
        let rem = empties.saturating_sub(depth as usize);
        let rem_near = ((10.0 - rem as f64) * 0.1).clamp(0.0, 1.0);
        let mob = features.total_mobility as f64 * 0.05;
        let ecorn = features.empty_corners as f64 * 0.25;
        (
            [1.0, parity, cut, d0_pos],
            [1.0, sh, gap, ply_c, rem_near, mob, ecorn],
        )
    }

    /// Predicted mean of `deep − verify` in discs, applying partial odd-depth
    /// parity credit (`MIDGAME_PARITY_CREDIT`).
    #[inline(always)]
    pub fn mean(&self, depth: Depth, cut_node: bool, beta_discs: f64, s0_discs: f64) -> f64 {
        let parity = (depth & 1) as f64;
        let cut = f64::from(u8::from(cut_node));
        let d0_pos = ((s0_discs - beta_discs) * (1.0 / 16.0)).clamp(0.0, 1.0);
        self.mean[0]
            + MIDGAME_PARITY_CREDIT * self.mean[1] * parity
            + self.mean[2] * cut
            + self.mean[3] * d0_pos
    }

    /// Predicted residual scale `sigma` of `deep − verify` in discs.
    #[inline(always)]
    pub fn sigma(&self, ply: usize, depth: Depth, features: MidgameNodeFeatures) -> f64 {
        let (_, xs) = Self::features(ply, depth, false, 0.0, 0.0, features);
        let ls = self.ln_sigma[0] * xs[0]
            + self.ln_sigma[1] * xs[1]
            + self.ln_sigma[2] * xs[2]
            + self.ln_sigma[3] * xs[3]
            + self.ln_sigma[4] * xs[4]
            + self.ln_sigma[5] * xs[5]
            + self.ln_sigma[6] * xs[6];
        ls.clamp(-0.5, 2.5).exp()
    }

    /// Non-negative cut margin `max(w * sigma - mean, 0)` in discs, with
    /// partial credit for the fitted odd-depth shift.
    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    pub fn margin(
        &self,
        ply: usize,
        depth: Depth,
        cut_node: bool,
        beta_discs: f64,
        s0_discs: f64,
        features: MidgameNodeFeatures,
        w: f64,
    ) -> f64 {
        let (xm, xs) = Self::features(ply, depth, cut_node, beta_discs, s0_discs, features);
        let mu = self.mean[0] * xm[0]
            + MIDGAME_PARITY_CREDIT * self.mean[1] * xm[1]
            + self.mean[2] * xm[2]
            + self.mean[3] * xm[3];
        let ls = self.ln_sigma[0] * xs[0]
            + self.ln_sigma[1] * xs[1]
            + self.ln_sigma[2] * xs[2]
            + self.ln_sigma[3] * xs[3]
            + self.ln_sigma[4] * xs[4]
            + self.ln_sigma[5] * xs[5]
            + self.ln_sigma[6] * xs[6];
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
    /// Computes `(verification_margin, screen_margin)` scaled by [`Score::SCALE`]
    /// for the given score and board features.
    #[inline(always)]
    pub(crate) fn scaled_margins_with_features(
        ply: usize,
        depth: Depth,
        selectivity: Selectivity,
        cut_node: bool,
        beta: Score,
        s0: Score,
        features: MidgameNodeFeatures,
    ) -> (f64, f64) {
        let scale = Score::SCALE as f64;
        let inv_scale = 1.0 / scale;
        let margin = MIDGAME_VERIFY_MODEL.margin(
            ply,
            depth,
            cut_node,
            beta.value() as f64 * inv_scale,
            s0.value() as f64 * inv_scale,
            features,
            midgame_tail_multiplier(selectivity),
        );
        let screen = margin - MIDGAME_SCREEN_MARGINS[usize::from(cut_node)];
        (margin * scale, screen * scale)
    }

    /// Computes `(verification_margin, screen_margin)` scaled by [`Score::SCALE`]
    /// at neutral score offset and board features.
    #[inline(always)]
    pub(crate) fn scaled_margins(
        ply: usize,
        depth: Depth,
        selectivity: Selectivity,
        cut_node: bool,
    ) -> (f64, f64) {
        Self::scaled_margins_with_features(
            ply,
            depth,
            selectivity,
            cut_node,
            Score::ZERO,
            Score::ZERO,
            MidgameNodeFeatures::default(),
        )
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

/// Returns the midgame ProbCut window of a node with its static evaluation
/// and board features.
///
/// `beta` is the null-window beta. The caller skips verification when
/// `pc_beta` reaches [`Score::MAX`].
#[inline(always)]
pub fn midgame_probcut_window_with_features(
    ply: usize,
    depth: Depth,
    selectivity: Selectivity,
    cut_node: bool,
    beta: Score,
    s0: Score,
    features: MidgameNodeFeatures,
) -> MidgameWindow {
    let (verification, screen) = MidgameWindow::scaled_margins_with_features(
        ply,
        depth,
        selectivity,
        cut_node,
        beta,
        s0,
        features,
    );
    MidgameWindow::from_scaled_margins(beta, verification, screen)
}

/// Returns the midgame ProbCut window of a node at neutral score offset and
/// board features.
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
    mean: [-1.828131, 1.295903, 1.622262, 0.400157],
    ln_sigma: [
        0.908876, -0.234673, 0.099616, 0.512297, 0.342113, -0.592344, 0.434522,
    ],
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
        let features = [
            MidgameNodeFeatures::default(),
            MidgameNodeFeatures {
                total_mobility: 18,
                empty_corners: 2,
                exposed_x: 1,
            },
            MidgameNodeFeatures {
                total_mobility: 4,
                empty_corners: 4,
                exposed_x: 4,
            },
        ];
        for ply in [10, 25, 38, 50] {
            for depth in [4, 8, 12, 20, 28] {
                for cut_node in [false, true] {
                    for beta_discs in [-40, -10, 0, 10, 40] {
                        let beta = Score::from_disc_diff(DiscScore::new(beta_discs));
                        let floor = midgame_fast_screen_floor(cut_node, beta);
                        for &nf in &features {
                            for delta in [-12, 0, 12] {
                                let s0 = beta + Score::from_disc_diff(DiscScore::new(delta));
                                let win = midgame_probcut_window_with_features(
                                    ply,
                                    depth,
                                    Selectivity::Mid,
                                    cut_node,
                                    beta,
                                    s0,
                                    nf,
                                );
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
        }
    }

    #[test]
    fn pc_beta_is_monotonic_in_beta() {
        const {
            assert!(
                MIDGAME_VERIFY_MODEL.mean[3] >= 0.0,
                "negative d0_pos coefficient risks non-monotonic pc_beta"
            );
        }
        let features = [
            MidgameNodeFeatures::default(),
            MidgameNodeFeatures {
                total_mobility: 18,
                empty_corners: 2,
                exposed_x: 0,
            },
            MidgameNodeFeatures {
                total_mobility: 6,
                empty_corners: 4,
                exposed_x: 2,
            },
        ];
        for ply in [10, 25, 38, 48] {
            for depth in [4, 8, 12, 16] {
                for selectivity in [Selectivity::Level1, Selectivity::Mid, Selectivity::Level4] {
                    for cut_node in [false, true] {
                        for &nf in &features {
                            for s0_discs in [-24, 0, 24] {
                                let s0 = Score::from_disc_diff(DiscScore::new(s0_discs));
                                let mut prev = Score::MIN;
                                for b in (-48..=48).step_by(4) {
                                    let beta = Score::from_disc_diff(DiscScore::new(b));
                                    let win = midgame_probcut_window_with_features(
                                        ply,
                                        depth,
                                        selectivity,
                                        cut_node,
                                        beta,
                                        s0,
                                        nf,
                                    );
                                    assert!(
                                        win.pc_beta >= prev,
                                        "non-monotonic pc_beta at ply={ply} d={depth} b={b}: {:?} < {prev:?}",
                                        win.pc_beta
                                    );
                                    prev = win.pc_beta;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn verification_margin_grows_near_endgame_and_at_all_nodes() {
        let w = midgame_tail_multiplier(Selectivity::Mid);
        let nf = MidgameNodeFeatures {
            total_mobility: 12,
            empty_corners: 2,
            exposed_x: 0,
        };
        // Remaining plies: ply=30, d=10 -> rem=20 vs ply=46, d=10 -> rem=4
        let far = MIDGAME_VERIFY_MODEL.sigma(30, 10, nf);
        let near = MIDGAME_VERIFY_MODEL.sigma(46, 10, nf);
        assert!(near > far, "near={near} <= far={far}");

        // Expected all nodes have higher cut margin than expected cut nodes.
        let m_all = MIDGAME_VERIFY_MODEL.margin(30, 10, false, 0.0, 0.0, nf, w);
        let m_cut = MIDGAME_VERIFY_MODEL.margin(30, 10, true, 0.0, 0.0, nf, w);
        assert!(m_all > m_cut, "m_all={m_all} <= m_cut={m_cut}");

        // Deeper verification (pc_depth = 4 vs 2) shrinks residual scale at equal ply/rem.
        assert!(MIDGAME_VERIFY_MODEL.sigma(24, 12, nf) < MIDGAME_VERIFY_MODEL.sigma(24, 8, nf));

        // Within pc_depth = 2, larger extrapolation gap increases sigma.
        assert!(MIDGAME_VERIFY_MODEL.sigma(20, 6, nf) < MIDGAME_VERIFY_MODEL.sigma(20, 8, nf));
        assert!(MIDGAME_VERIFY_MODEL.sigma(20, 8, nf) < MIDGAME_VERIFY_MODEL.sigma(20, 11, nf));

        // Board volatility: more empty corners increases sigma, higher mobility decreases sigma.
        let low_mob = MidgameNodeFeatures {
            total_mobility: 6,
            empty_corners: 2,
            exposed_x: 0,
        };
        let high_mob = MidgameNodeFeatures {
            total_mobility: 20,
            empty_corners: 2,
            exposed_x: 0,
        };
        let more_corners = MidgameNodeFeatures {
            total_mobility: 12,
            empty_corners: 4,
            exposed_x: 0,
        };
        assert!(
            MIDGAME_VERIFY_MODEL.sigma(24, 8, low_mob)
                > MIDGAME_VERIFY_MODEL.sigma(24, 8, high_mob)
        );
        assert!(
            MIDGAME_VERIFY_MODEL.sigma(24, 8, more_corners) > MIDGAME_VERIFY_MODEL.sigma(24, 8, nf)
        );
    }

    #[test]
    fn odd_depths_receive_only_part_of_the_fitted_parity_shift() {
        let threshold = |depth| {
            midgame_probcut_window(20, depth, Selectivity::Mid, false, Score::ZERO)
                .pc_beta
                .value()
        };
        // Depths 6 and 7 share the verification depth and most scale features;
        // account for any difference in scale features using explicit calls or check mean parity shift.
        let full_shift = MIDGAME_VERIFY_MODEL.mean[1];
        let drop = MIDGAME_VERIFY_MODEL.mean(7, false, 0.0, 0.0)
            - MIDGAME_VERIFY_MODEL.mean(6, false, 0.0, 0.0);
        assert!(
            (drop - MIDGAME_PARITY_CREDIT * full_shift).abs() <= 1e-12,
            "drop={drop} full_shift={full_shift}"
        );
        assert!(drop < full_shift);
        assert!(threshold(6) >= 0);
    }

    #[test]
    fn window_thresholds_clamp_at_score_max() {
        let win = midgame_probcut_window(20, 8, Selectivity::Mid, true, Score::MAX);
        assert_eq!(win.pc_beta, Score::MAX);
    }

    #[test]
    fn node_features_extract_mobility_empty_corners_and_exposed_x() {
        use crate::board::Board;
        use crate::square::Square;

        let initial = Board::new();
        let nf = MidgameNodeFeatures::from_bitboards(initial.player(), initial.opponent(), 4);
        assert_eq!(
            nf,
            MidgameNodeFeatures {
                total_mobility: 8,
                empty_corners: 4,
                exposed_x: 0,
            }
        );

        // Occupy A1 (so B2 is NOT exposed), leave H1/A8/H8 empty; occupy B2, G2, and B7 (only G2 and B7 are exposed).
        let player = Square::A1.bitboard() | Square::B2.bitboard() | Square::G2.bitboard();
        let opponent = Square::B7.bitboard();
        let board = Board::from_bitboards(player, opponent);
        let player_moves = board.legal_moves().count();
        let opp_moves = opponent.legal_moves(player).count();
        let nf = MidgameNodeFeatures::from_bitboards(player, opponent, player_moves);
        assert_eq!(nf.total_mobility, player_moves + opp_moves);
        assert_eq!(nf.empty_corners, 3);
        assert_eq!(nf.exposed_x, 2);

        // Occupy H8 too; leave H8's X-square G7 occupied while H8 is empty in another board.
        let player2 = Square::G7.bitboard();
        let opponent2 = Square::H8.bitboard();
        let nf2 = MidgameNodeFeatures::from_bitboards(player2, opponent2, 0);
        assert_eq!(nf2.empty_corners, 3);
        assert_eq!(nf2.exposed_x, 0);

        let board3 = Board::from_bitboards(
            Square::B2.bitboard() | Square::G7.bitboard(),
            Square::G2.bitboard() | Square::B7.bitboard(),
        );
        let nf3 = MidgameNodeFeatures::from_bitboards(board3.player(), board3.opponent(), 0);
        assert_eq!(nf3.empty_corners, 4);
        assert_eq!(nf3.exposed_x, 4);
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
