//! Endgame ProbCut: a minimal 20-parameter location-scale model and cut window.
//!
//! A cut takes two steps at a NonPV endgame node:
//!
//! 1. **Screen**: evaluate the node with the small network (`s0`). Skip
//!    verification when `s0` is more than [`SCREEN_MARGINS`] below the
//!    verification threshold (with an exact fast pre-screen before feature
//!    extraction).
//! 2. **Verification**: run a depth-[`VERIFY_DEPTH`] search using the small
//!    network up to [`SMALL_NETWORK_MAX_EMPTIES`] empties and the main network
//!    above it. Cut when its score reaches
//!    `beta + ceil(max(w · sigma0 · vol(x) − mean(x), 0) · Score::SCALE)`
//!    (clamped to [`Score::MAX`], which disables the cut).
//!
//! All 20 floating-point parameters decompose cleanly into:
//! - [`VOLATILITY`] (3): shared board-volatility factor in `ln sigma` over
//!   total mobility, empty corners, and `u²`.
//! - [`ENDGAME_VERIFY_MODEL`] / [`ENDGAME_VERIFY_MODEL_SMALL`] (4 + 4):
//!   per-network residual bias `[1, u, clamp((s0 − beta)/16, 0, 1)]` and base
//!   scale `sigma0`.
//! - [`TAIL_LEVELS`], [`TAIL_EMPTY_SLOPE_LOW`], [`TAIL_EMPTY_SLOPE_HIGH`],
//!   [`TAIL_PARITY_BUMP`] (4 + 2 + 1): factored tail multiplier
//!   `w(level, E) = z[level] · (1 + k_E · (E − 20) + k_par · (E mod 2))`.
//! - [`SCREEN_MARGINS`] (2): static-to-depth-2 screen gaps `[all_node, cut_node]`.

use crate::bitboard::Bitboard;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::types::Depth;

/// Depth of the verification search.
pub const VERIFY_DEPTH: Depth = 2;

/// Largest empty count at which the verification search uses the small network.
pub const SMALL_NETWORK_MAX_EMPTIES: u32 = 12;

/// Returns whether the verification search uses the small network at `empties`.
#[inline(always)]
pub fn uses_small_network(empties: u32) -> bool {
    empties <= SMALL_NETWORK_MAX_EMPTIES
}

/// Pass probability below which the verification is not searched, indexed
/// by `cut_node`: 10% at expected all nodes, 0.1% at expected cut nodes.
pub const SCREEN_RATES: [f64; 2] = [0.1, 0.001];

/// The selectivity levels endgame ProbCut runs at: [`Selectivity::ENDGAME_LADDER`]
/// without its final exact step.
pub const ENDGAME_LEVELS: [Selectivity; 4] = {
    let [levels @ .., Selectivity::None] = Selectivity::ENDGAME_LADDER else {
        panic!("the endgame selectivity ladder must end at Selectivity::None");
    };
    levels
};

/// Base tail multipliers at 20 empties for Level1 (`73%`) through Level4 (`99%`).
///
/// Level4 sits above its bare 99% calibration point so the exact solve reuses
/// its transposition-table work and avoids aspiration re-searches on deep
/// positions.
const TAIL_LEVELS: [f64; 4] = [1.35, 2.08, 3.18, 5.50];

/// Relative decrease of the tail multiplier per empty square below 20.
const TAIL_EMPTY_SLOPE_LOW: f64 = 0.045;

/// Relative increase of the tail multiplier per empty square above 20.
const TAIL_EMPTY_SLOPE_HIGH: f64 = 0.095;

/// Relative odd-empty parity bump on the tail multiplier.
const TAIL_PARITY_BUMP: f64 = 0.09;

/// Minimum factor applied to [`TAIL_LEVELS`] at very small empty counts.
const MIN_TAIL_FACTOR: f64 = 0.25;

/// Tail multiplier `w` of a selectivity level at `empties`.
#[inline(always)]
pub fn endgame_tail_multiplier(selectivity: Selectivity, empties: u32) -> f64 {
    let level = selectivity as usize - 1;
    let delta = empties as f64 - 20.0;
    let slope = if delta > 0.0 {
        TAIL_EMPTY_SLOPE_HIGH
    } else {
        TAIL_EMPTY_SLOPE_LOW
    };
    let factor =
        (1.0 + slope * delta + TAIL_PARITY_BUMP * (empties & 1) as f64).max(MIN_TAIL_FACTOR);
    TAIL_LEVELS[level] * factor
}

/// Cheap board features governing endgame evaluation volatility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EndgameNodeFeatures {
    /// Sum of legal moves of both players (`player_moves + opponent_moves`).
    pub total_mobility: u32,
    /// Number of empty corners (`0..=4`).
    pub empty_corners: u32,
}

impl EndgameNodeFeatures {
    const CORNERS: u64 = 0x8100_0000_0000_0081;

    /// Extracts volatility features from player/opponent bitboards and `player_moves`.
    #[inline(always)]
    pub fn from_bitboards(player: Bitboard, opponent: Bitboard, player_moves: u32) -> Self {
        let opponent_moves = opponent.legal_moves(player).count();
        let empty_corners = (!(player | opponent).bits() & Self::CORNERS).count_ones();
        Self {
            total_mobility: player_moves + opponent_moves,
            empty_corners,
        }
    }
}

/// Number of [`VerifyModel`] linear mean terms (`[1, u, d0_pos]`).
pub const NUM_MEAN_FEATURES: usize = 3;

/// Number of shared volatility terms (`[total_mobility/20, empty_corners/4, u²]`).
pub const NUM_VOLATILITY_FEATURES: usize = 3;

/// Largest `score − beta` the verification model is fitted on, in discs.
pub const VERIFY_FIT_T_MAX: f64 = 32.0;

/// Shared board-volatility slopes in `ln sigma`:
/// `[total_mobility / 20, empty_corners / 4, (beta / 32)²]`.
///
/// Jointly fitted across both networks with hybrid asymmetric Student-t
/// (`nu = 6`) + tail-weighted binary cross-entropy loss.
pub const VOLATILITY: [f64; NUM_VOLATILITY_FEATURES] = [-0.494431, 0.402559, -0.077784];

/// Compact 4-parameter location-scale model of `exact − score` for one network.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyModel {
    /// Linear mean coefficients for `[1, u, clamp((s0 − beta)/16, 0, 1)]`, in discs.
    pub mean: [f64; NUM_MEAN_FEATURES],
    /// Base residual scale `sigma0` (in discs) before multiplying by [`volatility`].
    pub sigma0: f64,
}

/// Returns the shared board-volatility multiplier for `(u, features)`.
#[inline(always)]
pub fn volatility(u: f64, features: EndgameNodeFeatures) -> f64 {
    let mob = features.total_mobility as f64 * 0.05;
    let ecorn = features.empty_corners as f64 * 0.25;
    (VOLATILITY[0] * mob + VOLATILITY[1] * ecorn + VOLATILITY[2] * u * u)
        .clamp(-1.5, 1.5)
        .exp()
}

impl VerifyModel {
    /// Predicted mean of `exact − score` in discs.
    #[inline(always)]
    pub fn mean(&self, beta: f64, s0: f64) -> f64 {
        let u = (beta * (1.0 / 32.0)).clamp(-2.0, 2.0);
        let d0_pos = ((s0 - beta) * (1.0 / 16.0)).clamp(0.0, 1.0);
        self.mean[0] + self.mean[1] * u + self.mean[2] * d0_pos
    }

    /// Predicted residual scale `sigma0 * volatility(u, features)` in discs.
    #[inline(always)]
    pub fn sigma(&self, beta: f64, features: EndgameNodeFeatures) -> f64 {
        let u = (beta * (1.0 / 32.0)).clamp(-2.0, 2.0);
        self.sigma0 * volatility(u, features)
    }

    /// Non-negative cut margin `max(w * sigma - mean, 0)` in discs.
    #[inline(always)]
    pub fn margin(&self, beta: f64, s0: f64, features: EndgameNodeFeatures, w: f64) -> f64 {
        let u = (beta * (1.0 / 32.0)).clamp(-2.0, 2.0);
        let d0_pos = ((s0 - beta) * (1.0 / 16.0)).clamp(0.0, 1.0);
        let mu = self.mean[0] + self.mean[1] * u + self.mean[2] * d0_pos;
        let sig = self.sigma0 * volatility(u, features);
        (w * sig - mu).max(0.0)
    }
}

/// Raw score bounds of one endgame ProbCut attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndgameWindow {
    /// The verification passes when its score is at least this.
    pub pc_beta: Score,
    /// The verification runs only when the static evaluation is at least this.
    pub screen_beta: Score,
}

impl EndgameWindow {
    /// Computes `(verification_margin, screen_margin)` scaled by [`Score::SCALE`]
    /// for the given board features.
    #[inline(always)]
    pub(crate) fn scaled_margins_with_features(
        empties: Depth,
        selectivity: Selectivity,
        cut_node: bool,
        beta: Score,
        s0: Score,
        features: EndgameNodeFeatures,
    ) -> (f64, f64) {
        let scale = Score::SCALE as f64;
        let inv_scale = 1.0 / scale;
        let model = if uses_small_network(empties) {
            &ENDGAME_VERIFY_MODEL_SMALL
        } else {
            &ENDGAME_VERIFY_MODEL
        };
        let margin = model.margin(
            beta.value() as f64 * inv_scale,
            s0.value() as f64 * inv_scale,
            features,
            endgame_tail_multiplier(selectivity, empties),
        );
        let screen = margin - SCREEN_MARGINS[usize::from(cut_node)];
        (margin * scale, screen * scale)
    }

    /// Computes `(verification_margin, screen_margin)` at neutral board features.
    pub(crate) fn scaled_margins(
        empties: Depth,
        selectivity: Selectivity,
        cut_node: bool,
        beta: Score,
        eval: Score,
    ) -> (f64, f64) {
        Self::scaled_margins_with_features(
            empties,
            selectivity,
            cut_node,
            beta,
            eval,
            EndgameNodeFeatures::default(),
        )
    }

    /// Converts scaled margins into clamped raw score thresholds.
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

/// Sound lower bound on `screen_beta` before extracting board features.
///
/// Since `margin >= 0`, `screen_beta >= beta + floor(-SCREEN_MARGINS[cut_node] * Score::SCALE)`.
#[inline(always)]
pub fn endgame_fast_screen_floor(cut_node: bool, beta: Score) -> Score {
    let max = Score::MAX.value();
    let offset = (-SCREEN_MARGINS[usize::from(cut_node)] * Score::SCALE as f64).floor() as i32;
    Score::from_raw(beta.value().saturating_add(offset).clamp(-max, max))
}

/// Returns the ProbCut window of a node with its board features.
///
/// `beta` is the null-window beta and `s0` is the small-network static evaluation.
/// The caller skips verification when `pc_beta` reaches [`Score::MAX`].
#[inline(always)]
pub fn endgame_probcut_window_with_features(
    empties: Depth,
    selectivity: Selectivity,
    cut_node: bool,
    beta: Score,
    s0: Score,
    features: EndgameNodeFeatures,
) -> EndgameWindow {
    let (verification, screen) = EndgameWindow::scaled_margins_with_features(
        empties,
        selectivity,
        cut_node,
        beta,
        s0,
        features,
    );
    EndgameWindow::from_scaled_margins(beta, verification, screen)
}

/// Returns the ProbCut window of a node at neutral board features.
#[inline]
pub fn endgame_probcut_window(
    empties: Depth,
    selectivity: Selectivity,
    cut_node: bool,
    beta: Score,
    eval: Score,
) -> EndgameWindow {
    let (verification, screen) =
        EndgameWindow::scaled_margins(empties, selectivity, cut_node, beta, eval);
    EndgameWindow::from_scaled_margins(beta, verification, screen)
}

/// Samples of endgame ProbCut attempts, used to fit and check the models on
/// the positions the search actually visits.
#[cfg(feature = "probcut-trace")]
pub mod trace {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    use crate::board::Board;
    use crate::probcut::Selectivity;
    use crate::score::Score;

    /// One endgame ProbCut attempt.
    #[derive(Clone, Copy, Debug)]
    pub struct TraceRecord {
        /// Position at the node, side to move first.
        pub board: Board,
        /// Null-window beta at the node.
        pub beta: Score,
        /// Selectivity the attempt ran at.
        pub selectivity: Selectivity,
        /// Whether the node was searched as an expected cut node.
        pub cut_node: bool,
        /// The score ProbCut returned, if it cut.
        pub result: Option<Score>,
    }

    const NUM_EMPTIES: usize = 61;

    static ONE_IN: AtomicU64 = AtomicU64::new(0);
    static MIN_EMPTIES: AtomicU32 = AtomicU32::new(0);
    static MAX_EMPTIES: AtomicU32 = AtomicU32::new(u32::MAX);

    const MAX_RECORDS_PER_EMPTIES: usize = 200_000;

    static TRACE: Mutex<(Vec<TraceRecord>, [usize; NUM_EMPTIES])> =
        Mutex::new((Vec::new(), [0; NUM_EMPTIES]));

    /// Records attempts whose empty count is in `empties` and whose position
    /// hash is divisible by `one_in`. `one_in = 0` disables recording.
    pub fn set_sampling(one_in: u64, empties: std::ops::RangeInclusive<u32>) {
        MIN_EMPTIES.store(*empties.start(), Ordering::Relaxed);
        MAX_EMPTIES.store(*empties.end(), Ordering::Relaxed);
        TRACE.lock().unwrap().1 = [0; NUM_EMPTIES];
        ONE_IN.store(one_in, Ordering::Relaxed);
    }

    /// Returns and clears the records collected so far.
    pub fn take() -> Vec<TraceRecord> {
        std::mem::take(&mut TRACE.lock().unwrap().0)
    }

    pub(crate) fn record(
        board: &Board,
        beta: Score,
        selectivity: Selectivity,
        cut_node: bool,
        result: Option<Score>,
    ) {
        let one_in = ONE_IN.load(Ordering::Relaxed);
        let empties = board.empty_count();
        if one_in != 0
            && (MIN_EMPTIES.load(Ordering::Relaxed)..=MAX_EMPTIES.load(Ordering::Relaxed))
                .contains(&empties)
            && board.hash().is_multiple_of(one_in)
        {
            let mut trace = TRACE.lock().unwrap();
            let (records, counts) = &mut *trace;
            let count = &mut counts[empties as usize];
            if *count >= MAX_RECORDS_PER_EMPTIES {
                return;
            }
            *count += 1;
            records.push(TraceRecord {
                board: *board,
                beta,
                selectivity,
                cut_node,
                result,
            });
        }
    }
}

/// Small-network weights the endgame model was fitted against.
pub const ENDGAME_PROBCUT_SMALL_WEIGHTS: &str = "eval_sm-9c7b9796.nrw";

/// Main-network depth-2 verification model (`empties > SMALL_NETWORK_MAX_EMPTIES`).
const ENDGAME_VERIFY_MODEL: VerifyModel = VerifyModel {
    mean: [0.085103, 0.613878, 1.867550],
    sigma0: 3.624621,
};

/// Small-network depth-2 verification model (`empties <= SMALL_NETWORK_MAX_EMPTIES`).
const ENDGAME_VERIFY_MODEL_SMALL: VerifyModel = VerifyModel {
    mean: [-1.066175, 0.668821, 3.625797],
    sigma0: 4.499807,
};

/// Screen margins (`s2 − s0`) in discs, indexed by `cut_node`: `[all_node, cut_node]`.
const SCREEN_MARGINS: [f64; 2] = [5.5, 15.0];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::score::DiscScore;
    use crate::square::Square;

    #[test]
    fn small_model_was_fitted_for_the_engine_small_network() {
        assert_eq!(
            ENDGAME_PROBCUT_SMALL_WEIGHTS,
            crate::eval::EVAL_SM_FILE_NAME
        );
    }

    #[test]
    fn node_features_match_board_geometry() {
        let initial = Board::new();
        let nf = EndgameNodeFeatures::from_bitboards(initial.player(), initial.opponent(), 4);
        assert_eq!(
            nf,
            EndgameNodeFeatures {
                total_mobility: 8,
                empty_corners: 4,
            }
        );

        let player = Square::A1.bitboard() | Square::H1.bitboard();
        let opponent = Square::B2.bitboard();
        let board = Board::from_bitboards(player, opponent);
        let nf = EndgameNodeFeatures::from_bitboards(board.player(), board.opponent(), 2);
        assert_eq!(nf.empty_corners, 2);
    }

    #[test]
    fn fast_screen_floor_is_a_sound_lower_bound() {
        let features = [
            EndgameNodeFeatures::default(),
            EndgameNodeFeatures {
                total_mobility: 18,
                empty_corners: 2,
            },
            EndgameNodeFeatures {
                total_mobility: 4,
                empty_corners: 4,
            },
        ];
        for empties in 13..=36 {
            for level in ENDGAME_LEVELS {
                for cut_node in [false, true] {
                    for b in [-40, -12, 0, 12, 40] {
                        let beta = Score::from_disc_diff(DiscScore::new(b));
                        let floor = endgame_fast_screen_floor(cut_node, beta);
                        for &nf in &features {
                            for delta in [-12, 0, 12] {
                                let s0 = beta + Score::from_disc_diff(DiscScore::new(delta));
                                let win = endgame_probcut_window_with_features(
                                    empties, level, cut_node, beta, s0, nf,
                                );
                                assert!(
                                    floor <= win.screen_beta,
                                    "fast screen rejected valid candidate at E={empties} {level:?} cut={cut_node}: {} > {}",
                                    floor.value(),
                                    win.screen_beta.value()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn windows_at_extreme_empty_counts_reach_the_upper_clamp() {
        for cut_node in [false, true] {
            let window = endgame_probcut_window(
                u32::MAX,
                Selectivity::Level4,
                cut_node,
                Score::from_raw(1),
                Score::ZERO,
            );
            assert_eq!(
                window,
                EndgameWindow {
                    pc_beta: Score::MAX,
                    screen_beta: Score::MAX,
                }
            );
        }
    }

    #[test]
    fn tail_multipliers_are_strictly_monotonic_across_levels() {
        for empties in 0..=40 {
            let ws: Vec<f64> = ENDGAME_LEVELS
                .into_iter()
                .map(|lvl| endgame_tail_multiplier(lvl, empties))
                .collect();
            for pair in ws.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "non-monotonic tail multiplier at E={empties}: {ws:?}"
                );
            }
        }
    }

    #[test]
    fn tail_multipliers_use_steeper_slope_above_20_empties() {
        for level in ENDGAME_LEVELS {
            let w18 = endgame_tail_multiplier(level, 18);
            let w20 = endgame_tail_multiplier(level, 20);
            let w22 = endgame_tail_multiplier(level, 22);
            let drop_below = w20 - w18;
            let rise_above = w22 - w20;
            assert!(drop_below > 0.0);
            assert!(
                rise_above > drop_below,
                "expected steeper slope above 20 empties for {level:?}: below={drop_below}, above={rise_above}"
            );
        }
    }

    #[test]
    fn extreme_scores_stay_within_score_bounds() {
        let scores = [
            -Score::INF + 1,
            Score::MIN,
            Score::ZERO,
            Score::MAX,
            Score::INF,
        ];
        for empties in [0, 12, 13, 20, 30, 64, u32::MAX] {
            for level in ENDGAME_LEVELS {
                for cut_node in [false, true] {
                    for &beta in &scores {
                        let win =
                            endgame_probcut_window(empties, level, cut_node, beta, Score::ZERO);
                        assert!(win.screen_beta >= -Score::MAX && win.screen_beta <= Score::MAX);
                        assert!(win.pc_beta <= Score::MAX);
                    }
                }
            }
        }
    }
}
