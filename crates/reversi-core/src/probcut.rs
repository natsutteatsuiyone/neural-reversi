//! ProbCut forward pruning implementation.

use std::fmt;

use crate::score::Score;

mod endgame;
mod midgame;

#[cfg(feature = "probcut-trace")]
pub use endgame::trace;
pub(crate) use endgame::{
    ENDGAME_COMPLEXITY, EndgameComplexity, endgame_fast_screen, endgame_probcut_window_with_risk,
};
pub use endgame::{
    ENDGAME_LEVELS, ENDGAME_PROBCUT_SMALL_WEIGHTS, ENDGAME_PROBCUT_WEIGHTS, EndgameNodeFeatures,
    EndgameWindow, SCREEN_RATES, VERIFY_DEPTH, VERIFY_FIT_T_MAX, VOLATILITY, VerifyModel,
    endgame_fast_screen_floor, endgame_probcut_window_with_features, endgame_tail_multiplier,
    volatility,
};
#[cfg(feature = "probcut-trace")]
pub use midgame::trace as midgame_trace;
pub use midgame::{
    MIDGAME_NUM_MEAN_FEATURES, MIDGAME_NUM_SIGMA_FEATURES, MIDGAME_PROBCUT_WEIGHTS,
    MIDGAME_SCREEN_RATES, MIDGAME_VERIFY_FIT_T_MAX, MidgameNodeFeatures, MidgameVerifyModel,
    MidgameWindow, midgame_fast_screen_floor, midgame_probcut_window,
    midgame_probcut_window_with_features, midgame_tail_multiplier, probcut_depth,
};

/// Number of steps in [`Selectivity::ENDGAME_LADDER`].
pub const ENDGAME_STEPS: usize = 5;

/// ProbCut pruning level.
///
/// Midgame search uses [`midgame_tail_multiplier`]. On the endgame ladder,
/// [`endgame_tail_multiplier`] makes pruning more conservative from `Level1`
/// through `Level4`.
///
/// Ordering follows declaration order, which the endgame ladder and
/// transposition-table cutoffs compare. `Mid` ranks below `Level1` despite its
/// higher nominal confidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Selectivity {
    /// Midgame only (t = 1.5, nominal 86%).
    Mid = 0,
    /// 73% confidence.
    Level1 = 1,
    /// 86% confidence.
    Level2 = 2,
    /// 95% confidence.
    Level3 = 3,
    /// 99% confidence.
    Level4 = 4,
    /// ProbCut disabled.
    None = 5,
}

impl Selectivity {
    /// Selectivity steps of an endgame solve in the order they run, from the
    /// most aggressive pruning to the exact solve.
    pub const ENDGAME_LADDER: [Selectivity; ENDGAME_STEPS] = [
        Selectivity::Level1,
        Selectivity::Level2,
        Selectivity::Level3,
        Selectivity::Level4,
        Selectivity::None,
    ];

    /// Returns the t-value used by [`midgame_tail_multiplier`].
    #[inline]
    pub fn t_value(self) -> f64 {
        match self {
            Selectivity::Mid => 1.5,
            Selectivity::Level1 => 1.1,
            Selectivity::Level2 => 1.5,
            Selectivity::Level3 => 2.0,
            Selectivity::Level4 => 3.3,
            Selectivity::None => 999.0,
        }
    }

    /// Returns the nominal confidence percentage. On the endgame ladder,
    /// this refers to the root score matching the exact score.
    #[inline]
    pub fn probability(self) -> i32 {
        match self {
            Selectivity::Mid => 86,
            Selectivity::Level1 => 73,
            Selectivity::Level2 => 86,
            Selectivity::Level3 => 95,
            Selectivity::Level4 => 99,
            Selectivity::None => 100,
        }
    }

    /// Returns the rank stored in the transposition table.
    #[inline]
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a stored rank, mapping values above 5 to [`Selectivity::None`].
    #[inline]
    pub fn from_u8(value: u8) -> Self {
        match value {
            0 => Selectivity::Mid,
            1 => Selectivity::Level1,
            2 => Selectivity::Level2,
            3 => Selectivity::Level3,
            4 => Selectivity::Level4,
            _ => Selectivity::None,
        }
    }

    /// Returns `true` if ProbCut is enabled at this selectivity level.
    #[inline]
    pub fn is_enabled(self) -> bool {
        self != Selectivity::None
    }
}

/// Displays `Mid` instead of its nominal percentage to distinguish it from `Level2`.
impl fmt::Display for Selectivity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Selectivity::Mid => f.write_str("Mid"),
            level => write!(f, "{}%", level.probability()),
        }
    }
}

/// Returns `beta + ceil(scaled_margin)` in raw score units, capped at [`Score::MAX`].
///
/// The cast saturates and maps NaN to zero.
#[inline(always)]
fn verification_threshold(beta: Score, scaled_margin: f64) -> Score {
    let raw = beta.value().saturating_add(scaled_margin.ceil() as i32);
    Score::from_raw(raw.min(Score::MAX.value()))
}

/// Returns `beta + floor(scaled_margin)` in raw score units, clamped to `±Score::MAX`.
///
/// The cast saturates and maps NaN to zero.
#[inline(always)]
fn screen_threshold(beta: Score, scaled_margin: f64) -> Score {
    let max = Score::MAX.value();
    let raw = beta.value().saturating_add(scaled_margin.floor() as i32);
    Score::from_raw(raw.clamp(-max, max))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_u8_maps_to_the_six_supported_selectivities() {
        assert_eq!(Selectivity::from_u8(0), Selectivity::Mid);
        assert_eq!(Selectivity::from_u8(1), Selectivity::Level1);
        assert_eq!(Selectivity::from_u8(2), Selectivity::Level2);
        assert_eq!(Selectivity::from_u8(3), Selectivity::Level3);
        assert_eq!(Selectivity::from_u8(4), Selectivity::Level4);
        assert_eq!(Selectivity::from_u8(5), Selectivity::None);
        assert_eq!(Selectivity::from_u8(6), Selectivity::None);
    }
}
