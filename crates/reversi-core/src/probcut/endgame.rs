//! Endgame ProbCut screening and depth-2 verification at non-PV nodes.
//!
//! The screen uses the static evaluation `s0` in [`crate::eval::EvalMode::Small`]
//! together with the complexity risk multiplier from [`EndgameComplexity`].
//! [`endgame_fast_screen`] can reject a node before extracting board features.
//! Otherwise, `s0` must reach [`EndgameWindow::screen_beta`] (from
//! [`endgame_probcut_window_with_risk`]) to start verification.
//!
//! The main network's depth-2 verification score must reach
//! `beta + ceil(max(w · sigma0 · vol(x) − mean(x), 0) · risk_mult · Score::SCALE)`.
//! A threshold clamped to [`Score::MAX`] disables the cut.

use crate::bitboard::Bitboard;
use crate::probcut::{Selectivity, screen_threshold, verification_threshold};
use crate::score::Score;
use crate::search::Depth;
use crate::util::align::Align64;

/// Depth of the verification search.
pub const VERIFY_DEPTH: Depth = 2;

/// Upper-tail probabilities of the `s2 − s0` quantiles that
/// `datagen fit-endgame-probcut` prints as a reference for `SCREEN_MARGINS`,
/// indexed by `cut_node`.
pub const SCREEN_RATES: [f64; 2] = [0.1, 0.001];

/// The selectivity levels endgame ProbCut runs at: [`Selectivity::ENDGAME_LADDER`]
/// without its final exact step.
pub const ENDGAME_LEVELS: [Selectivity; 4] = {
    let [levels @ .., Selectivity::None] = Selectivity::ENDGAME_LADDER else {
        panic!("the endgame selectivity ladder must end at Selectivity::None");
    };
    levels
};

/// Base tail multipliers at 20 empties, indexed by [`Selectivity`].
/// Infinite margins saturate both window thresholds at [`Score::MAX`].
///
/// Level4 sits above its bare 99% calibration point so the exact solve reuses
/// its transposition-table work and avoids aspiration re-searches on deep
/// positions.
const TAIL_LEVELS: [f64; 6] = [f64::INFINITY, 1.18, 1.94, 2.98, 5.40, f64::INFINITY];

/// Relative decrease of the tail multiplier per empty square below 20.
const TAIL_EMPTY_SLOPE_LOW: f64 = 0.045;

/// Relative increase of the tail multiplier per empty square above 20.
const TAIL_EMPTY_SLOPE_HIGH: f64 = 0.095;

/// Relative odd-empty parity adjustment on the tail multiplier.
///
/// Odd-empty nodes (where the side to move holds last-move parity) have lower
/// `exact − s2` residual variance than even-empty nodes, so this term is negative.
const TAIL_PARITY_BUMP: f64 = -0.06;

/// Minimum factor applied to [`TAIL_LEVELS`] at very small empty counts.
const MIN_TAIL_FACTOR: f64 = 0.25;

/// Tail multiplier `w` of a selectivity level at `empties`.
/// Returns positive infinity for [`Selectivity::Mid`] and [`Selectivity::None`].
#[inline(always)]
pub fn endgame_tail_multiplier(selectivity: Selectivity, empties: u32) -> f64 {
    let delta = empties as f64 - 20.0;
    let slope = if delta > 0.0 {
        TAIL_EMPTY_SLOPE_HIGH
    } else {
        TAIL_EMPTY_SLOPE_LOW
    };
    let factor =
        (1.0 + slope * delta + TAIL_PARITY_BUMP * (empties & 1) as f64).max(MIN_TAIL_FACTOR);
    TAIL_LEVELS[selectivity as usize] * factor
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

/// Number of volatility terms (`[total_mobility/20, empty_corners/4, u²]`).
pub const NUM_VOLATILITY_FEATURES: usize = 3;

/// Largest `score − beta` the verification model is fitted on, in discs.
pub const VERIFY_FIT_T_MAX: f64 = 32.0;

/// Board-volatility slopes in `ln sigma`:
/// `[total_mobility / 20, empty_corners / 4, (beta / 32)²]`.
///
/// A fixed prior that `datagen fit-endgame-probcut` does not refit. The values
/// come from a joint fit of main- and small-network verification models with
/// hybrid asymmetric Student-t (`nu = 6`) + tail-weighted binary cross-entropy loss.
pub const VOLATILITY: [f64; NUM_VOLATILITY_FEATURES] = [-0.494431, 0.402559, -0.077784];

/// Compact 4-parameter location-scale model of `exact − score`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyModel {
    /// Linear mean coefficients for `[1, u, clamp((s0 − beta)/16, 0, 1)]`, in discs.
    pub mean: [f64; NUM_MEAN_FEATURES],
    /// Base residual scale `sigma0` (in discs) before multiplying by [`volatility`].
    pub sigma0: f64,
}

/// Returns the board-volatility multiplier of `sigma` for `(u, features)`.
#[inline(always)]
pub fn volatility(u: f64, features: EndgameNodeFeatures) -> f64 {
    let mob = features.total_mobility as f64 * 0.05;
    let ecorn = features.empty_corners as f64 * 0.25;
    (VOLATILITY[0] * mob + VOLATILITY[1] * ecorn + VOLATILITY[2] * u * u)
        .clamp(-1.5, 1.5)
        .exp()
}

impl VerifyModel {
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

/// Quantized linear risk adjustment derived from [`crate::eval::NetworkSmall`]'s
/// 16 pooled hidden activations.
///
/// Positive outputs widen the verification margin on tactically volatile
/// positions; negative outputs tighten it on quiet positions.
pub(crate) struct EndgameComplexity {
    /// Quantized weights scaled by `1 / SCALE_DENOM`.
    pub(crate) weights: Align64<[i16; 16]>,
    /// Quantized bias scaled by `1 / SCALE_DENOM`.
    pub(crate) bias: i32,
}

impl EndgameComplexity {
    /// Fixed-point denominator for `weights` and `bias`.
    const SCALE_DENOM: f64 = 16384.0;

    /// Maximum fractional margin adjustment (`±37.5%`).
    pub(crate) const MAX_ADJ: f64 = 0.375;

    /// Converts a raw `dot(x16, weights) + bias` sum into a bounded margin multiplier.
    #[inline(always)]
    pub(crate) fn multiplier(raw: i32) -> f64 {
        1.0 + (raw as f64 * (1.0 / Self::SCALE_DENOM)).clamp(-Self::MAX_ADJ, Self::MAX_ADJ)
    }
}

/// Fitted 16-unit risk weights for `eval_sm-9c7b9796.nrw` (`0.125 / sd` per unit,
/// `SCALE_DENOM = 16384`).
pub(crate) const ENDGAME_COMPLEXITY: EndgameComplexity = EndgameComplexity {
    weights: Align64([
        48, -8, -1, -14, -2, 4, 37, 24, 18, -1, -2, 80, 20, -1, 43, 15,
    ]),
    bias: -5602,
};

impl EndgameWindow {
    /// Computes `(verification_margin, screen_margin)` scaled by [`Score::SCALE`]
    /// for the given board features and risk multiplier.
    #[inline(always)]
    pub(crate) fn scaled_margins_with_risk(
        empties: Depth,
        selectivity: Selectivity,
        cut_node: bool,
        beta: Score,
        s0: Score,
        features: EndgameNodeFeatures,
        risk_mult: f64,
    ) -> (f64, f64) {
        let scale = Score::SCALE as f64;
        let inv_scale = 1.0 / scale;
        let base_margin = ENDGAME_VERIFY_MODEL.margin(
            beta.value() as f64 * inv_scale,
            s0.value() as f64 * inv_scale,
            features,
            endgame_tail_multiplier(selectivity, empties),
        );
        let margin = base_margin * risk_mult;
        let screen = margin - SCREEN_MARGINS[usize::from(cut_node)];
        (margin * scale, screen * scale)
    }

    /// Computes `(verification_margin, screen_margin)` scaled by [`Score::SCALE`]
    /// for the given board features without complexity risk adjustment.
    #[inline(always)]
    pub(crate) fn scaled_margins_with_features(
        empties: Depth,
        selectivity: Selectivity,
        cut_node: bool,
        beta: Score,
        s0: Score,
        features: EndgameNodeFeatures,
    ) -> (f64, f64) {
        Self::scaled_margins_with_risk(empties, selectivity, cut_node, beta, s0, features, 1.0)
    }

    /// Converts scaled margins into clamped raw score thresholds.
    pub(crate) fn from_scaled_margins(beta: Score, verification: f64, screen: f64) -> Self {
        Self {
            pc_beta: verification_threshold(beta, verification),
            screen_beta: screen_threshold(beta, screen),
        }
    }
}

/// Sound pre-screen for [`endgame_probcut_window_with_risk`] before
/// evaluating `s0` or computing opponent legal moves.
///
/// Uses `opponent_moves <= board_empties` (every legal move occupies an empty
/// square), the exact `empty_corners` count, and the minimum complexity risk
/// multiplier (`1 - MAX_ADJ`) to bound `margin` from below. Returns `None` when
/// `pc_beta >= Score::MAX` is guaranteed, or `Some(floor)` with
/// `floor <= window.screen_beta`.
#[inline(always)]
pub(crate) fn endgame_fast_screen(
    empties: Depth,
    selectivity: Selectivity,
    cut_node: bool,
    beta: Score,
    max_total_mobility: u32,
    empty_corners: u32,
) -> Option<Score> {
    const _: () = assert!(ENDGAME_VERIFY_MODEL.sigma0 >= 0.0);
    const _: () = assert!(ENDGAME_VERIFY_MODEL.mean[2] >= 0.0);
    const _: () = assert!(VOLATILITY[0] <= 0.0);

    let scale = Score::SCALE as f64;
    let u = (beta.value() as f64 * (1.0 / (scale * 32.0))).clamp(-2.0, 2.0);
    let mu_max = ENDGAME_VERIFY_MODEL.mean[0]
        + ENDGAME_VERIFY_MODEL.mean[1] * u
        + ENDGAME_VERIFY_MODEL.mean[2];
    let vol_min = volatility(
        u,
        EndgameNodeFeatures {
            total_mobility: max_total_mobility,
            empty_corners,
        },
    );
    let w = endgame_tail_multiplier(selectivity, empties);
    let min_margin = (w * ENDGAME_VERIFY_MODEL.sigma0 * vol_min - mu_max).max(0.0)
        * (1.0 - EndgameComplexity::MAX_ADJ);

    if verification_threshold(beta, min_margin * scale) >= Score::MAX {
        return None;
    }

    Some(screen_threshold(
        beta,
        (min_margin - SCREEN_MARGINS[usize::from(cut_node)]) * scale,
    ))
}

/// Sound lower bound on `screen_beta` before extracting board features.
///
/// A zero verification margin gives the lowest possible clamped screen threshold.
#[inline(always)]
pub fn endgame_fast_screen_floor(cut_node: bool, beta: Score) -> Score {
    screen_threshold(
        beta,
        -SCREEN_MARGINS[usize::from(cut_node)] * Score::SCALE as f64,
    )
}

/// Returns the ProbCut window of a node with its board features and
/// complexity risk multiplier.
#[inline(always)]
pub(crate) fn endgame_probcut_window_with_risk(
    empties: Depth,
    selectivity: Selectivity,
    cut_node: bool,
    beta: Score,
    s0: Score,
    features: EndgameNodeFeatures,
    risk_mult: f64,
) -> EndgameWindow {
    let (verification, screen) = EndgameWindow::scaled_margins_with_risk(
        empties,
        selectivity,
        cut_node,
        beta,
        s0,
        features,
        risk_mult,
    );
    EndgameWindow::from_scaled_margins(beta, verification, screen)
}

/// Returns the ProbCut window of a node with its board features.
///
/// `beta` is the null-window beta and `s0` is the static evaluation in [`crate::eval::EvalMode::Small`].
/// The caller skips verification when `pc_beta` reaches [`Score::MAX`].
/// [`Selectivity::Mid`] and [`Selectivity::None`] always yield this disabled window.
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
        /// A transposition table bound ruled out a fail-high before screening.
        pub tt_skipped: bool,
        /// ETC removed moves before the depth-2 verification.
        pub moves_filtered: bool,
        /// The score ProbCut returned, if it cut.
        pub result: Option<Score>,
    }

    const NUM_EMPTIES: usize = 61;

    static ONE_IN: AtomicU64 = AtomicU64::new(0);
    static MIN_EMPTIES: AtomicU32 = AtomicU32::new(0);
    static MAX_EMPTIES: AtomicU32 = AtomicU32::new(u32::MAX);

    /// Maximum buffered attempts per empty count between drains.
    pub const MAX_RECORDS_PER_EMPTIES: usize = 200_000;

    static TRACE: Mutex<(Vec<TraceRecord>, [usize; NUM_EMPTIES])> =
        Mutex::new((Vec::new(), [0; NUM_EMPTIES]));

    /// Serializes tests that share the process-wide trace state.
    #[cfg(test)]
    pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Samples positions in `empties` whose hash is divisible by `one_in`.
    /// `one_in = 0` disables recording without draining buffered records.
    pub fn set_sampling(one_in: u64, empties: std::ops::RangeInclusive<u32>) {
        MIN_EMPTIES.store(*empties.start(), Ordering::Relaxed);
        MAX_EMPTIES.store(*empties.end(), Ordering::Relaxed);
        ONE_IN.store(one_in, Ordering::Relaxed);
    }

    /// Drains the records buffered since the last drain and resets the
    /// per-empties quotas.
    ///
    /// # Errors
    ///
    /// Returns the first empty count with dropped samples if the buffer overflowed.
    pub fn take() -> Result<Vec<TraceRecord>, usize> {
        let (records, counts) =
            std::mem::replace(&mut *TRACE.lock().unwrap(), (Vec::new(), [0; NUM_EMPTIES]));
        match counts.iter().position(|&n| n > MAX_RECORDS_PER_EMPTIES) {
            Some(empties) => Err(empties),
            None => Ok(records),
        }
    }

    pub(crate) fn record(
        board: &Board,
        beta: Score,
        selectivity: Selectivity,
        cut_node: bool,
        tt_skipped: bool,
        moves_filtered: bool,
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
            *count += 1;
            if *count > MAX_RECORDS_PER_EMPTIES {
                return;
            }
            records.push(TraceRecord {
                board: *board,
                beta,
                selectivity,
                cut_node,
                tt_skipped,
                moves_filtered,
                result,
            });
        }
    }
}

// Generated by `datagen fit-endgame-probcut`.
/// Main-network weights used for depth-2 verification.
pub const ENDGAME_PROBCUT_WEIGHTS: &str = "eval-9c7b9796.nrw";

/// Small-network weights used for the static screen.
pub const ENDGAME_PROBCUT_SMALL_WEIGHTS: &str = "eval_sm-9c7b9796.nrw";

/// Main-network depth-2 verification model.
const ENDGAME_VERIFY_MODEL: VerifyModel = VerifyModel {
    mean: [-0.654536, 0.577528, 2.330261],
    sigma0: 3.622076,
};

/// Screen margins (`s2 − s0`) in discs, indexed by `cut_node`: `[all_node, cut_node]`.
///
/// Set by hand: `datagen fit-endgame-probcut` prints the empirical
/// [`SCREEN_RATES`] quantiles but does not generate these values.
const SCREEN_MARGINS: [f64; 2] = [5.5, 15.0];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::score::DiscScore;
    use crate::square::Square;

    #[test]
    fn model_was_fitted_for_the_engine_networks() {
        assert_eq!(ENDGAME_PROBCUT_WEIGHTS, crate::eval::EVAL_FILE_NAME);
        assert_eq!(
            ENDGAME_PROBCUT_SMALL_WEIGHTS,
            crate::eval::EVAL_SM_FILE_NAME
        );
    }

    #[test]
    fn neutral_windows_use_the_main_verification_model() {
        for empties in [12, 13, 20] {
            let level = Selectivity::Level2;
            let window = endgame_probcut_window_with_features(
                empties,
                level,
                false,
                Score::ZERO,
                Score::ZERO,
                EndgameNodeFeatures::default(),
            );
            // With zero features and scores, volatility is one and only the intercept remains.
            let margin = endgame_tail_multiplier(level, empties) * ENDGAME_VERIFY_MODEL.sigma0
                - ENDGAME_VERIFY_MODEL.mean[0];
            let scale = Score::SCALE as f64;
            assert_eq!(window.pc_beta.value(), (margin * scale).ceil() as i32);
            assert_eq!(
                window.screen_beta.value(),
                ((margin - SCREEN_MARGINS[0]) * scale).floor() as i32
            );
        }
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
            EndgameNodeFeatures {
                total_mobility: 70,
                empty_corners: 0,
            },
        ];
        for empties in 13..=36 {
            for level in ENDGAME_LEVELS {
                for cut_node in [false, true] {
                    for b in [-63, -40, -12, 0, 12, 40, 58, 63] {
                        let beta = Score::from_disc_diff(DiscScore::new(b));
                        let floor = endgame_fast_screen_floor(cut_node, beta);
                        for &nf in &features {
                            let tight = endgame_fast_screen(
                                empties,
                                level,
                                cut_node,
                                beta,
                                nf.total_mobility + empties,
                                nf.empty_corners,
                            );
                            for delta in [-12, 0, 12, 24] {
                                let s0 = (beta + Score::from_disc_diff(DiscScore::new(delta)))
                                    .clamp(Score::MIN, Score::MAX);
                                for risk_mult in [
                                    1.0 - EndgameComplexity::MAX_ADJ,
                                    1.0,
                                    1.0 + EndgameComplexity::MAX_ADJ,
                                ] {
                                    let win = endgame_probcut_window_with_risk(
                                        empties, level, cut_node, beta, s0, nf, risk_mult,
                                    );
                                    assert!(
                                        floor <= win.screen_beta,
                                        "fast screen rejected valid candidate at E={empties} {level:?} cut={cut_node}: {} > {}",
                                        floor.value(),
                                        win.screen_beta.value()
                                    );
                                    match tight {
                                        None => assert!(
                                            win.pc_beta >= Score::MAX,
                                            "fast pre-screen skipped live candidate at E={empties} {level:?} b={b}: pc_beta={}",
                                            win.pc_beta.value()
                                        ),
                                        Some(tight_floor) => assert!(
                                            tight_floor <= win.screen_beta,
                                            "tight fast screen rejected valid candidate at E={empties} {level:?} cut={cut_node} b={b}: {} > {}",
                                            tight_floor.value(),
                                            win.screen_beta.value()
                                        ),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mid_and_none_disable_endgame_probcut() {
        let disabled = EndgameWindow {
            pc_beta: Score::MAX,
            screen_beta: Score::MAX,
        };
        let features = EndgameNodeFeatures {
            total_mobility: 18,
            empty_corners: 2,
        };
        let beta = -Score::INF + 1;
        for level in [Selectivity::Mid, Selectivity::None] {
            assert_eq!(endgame_tail_multiplier(level, 20), f64::INFINITY);
            assert_eq!(
                endgame_probcut_window_with_features(
                    12,
                    level,
                    false,
                    beta,
                    Score::ZERO,
                    EndgameNodeFeatures::default()
                ),
                disabled
            );
            assert_eq!(
                endgame_probcut_window_with_features(13, level, true, beta, Score::MAX, features),
                disabled
            );
        }
    }

    #[test]
    fn windows_at_extreme_empty_counts_reach_the_upper_clamp() {
        for cut_node in [false, true] {
            let window = endgame_probcut_window_with_features(
                u32::MAX,
                Selectivity::Level4,
                cut_node,
                Score::from_raw(1),
                Score::ZERO,
                EndgameNodeFeatures::default(),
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
                        let win = endgame_probcut_window_with_features(
                            empties,
                            level,
                            cut_node,
                            beta,
                            Score::ZERO,
                            EndgameNodeFeatures::default(),
                        );
                        assert!(win.screen_beta >= -Score::MAX && win.screen_beta <= Score::MAX);
                        assert!(win.pc_beta <= Score::MAX);
                    }
                }
            }
        }
    }

    #[cfg(feature = "probcut-trace")]
    #[test]
    fn trace_take_reports_overflow_only_past_the_per_empties_limit() {
        use trace::MAX_RECORDS_PER_EMPTIES;

        let _guard = trace::TEST_LOCK.lock().unwrap();
        let board = Board::new();
        let empties = board.empty_count();
        let record = |attempts: usize| {
            for _ in 0..attempts {
                trace::record(
                    &board,
                    Score::ZERO,
                    Selectivity::Level1,
                    false,
                    false,
                    false,
                    None,
                );
            }
        };
        trace::set_sampling(1, empties..=empties);

        record(MAX_RECORDS_PER_EMPTIES);
        assert_eq!(trace::take().unwrap().len(), MAX_RECORDS_PER_EMPTIES);

        record(MAX_RECORDS_PER_EMPTIES + 1);
        assert_eq!(trace::take().unwrap_err(), empties as usize);

        // The failed drain discarded the truncated batch and reset the quota.
        record(1);
        assert_eq!(trace::take().unwrap().len(), 1);
        trace::set_sampling(0, 0..=0);
    }
}
