//! ProbCut forward pruning implementation.

use std::fmt;

mod endgame;
mod midgame;

#[cfg(feature = "probcut-trace")]
pub use endgame::trace;
pub use endgame::{
    ENDGAME_LEVELS, ENDGAME_PROBCUT_SMALL_WEIGHTS, ENDGAME_PROBCUT_WEIGHTS, EndgameNodeFeatures,
    EndgameWindow, NUM_MEAN_FEATURES, NUM_VOLATILITY_FEATURES, SCREEN_RATES,
    SMALL_NETWORK_MAX_EMPTIES, VERIFY_DEPTH, VERIFY_FIT_T_MAX, VOLATILITY, VerifyModel,
    endgame_fast_screen_floor, endgame_probcut_window, endgame_probcut_window_with_features,
    endgame_tail_multiplier, uses_small_network, volatility,
};
#[cfg(feature = "probcut-trace")]
pub use midgame::trace as midgame_trace;
pub use midgame::{
    MIDGAME_NUM_MEAN_FEATURES, MIDGAME_NUM_SIGMA_FEATURES, MIDGAME_PROBCUT_WEIGHTS,
    MIDGAME_SCREEN_RATES, MIDGAME_VERIFY_FIT_T_MAX, MidgameVerifyModel, MidgameWindow,
    midgame_fast_screen_floor, midgame_probcut_window, midgame_tail_multiplier, probcut_depth,
};

/// Number of steps in [`Selectivity::ENDGAME_LADDER`].
pub const ENDGAME_STEPS: usize = 5;

/// Selectivity level for search pruning (ProbCut confidence levels).
///
/// `Mid` is used for midgame search; on the endgame ladder
/// (`Level1`..`Level4`), lower levels are more aggressive (prune more) and
/// higher levels are more conservative. `None` disables ProbCut entirely.
///
/// Midgame ProbCut scales its tail multiplier by [`midgame_tail_multiplier`].
/// Endgame ProbCut uses [`endgame_tail_multiplier`] instead, calibrated so the
/// root score is exact with [`Selectivity::probability`].
///
/// The order is the declaration order, not the confidence order: `Mid`
/// compares below `Level1` although its confidence is higher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(u8)]
pub enum Selectivity {
    /// Midgame-only level (t=1.5), displayed as `Mid`: its 86% is nominal,
    /// not calibrated like the ladder levels. Never part of the endgame
    /// selectivity ladder.
    Mid = 0,
    /// Most aggressive endgame-ladder level: 73% confidence (t=1.1)
    #[default]
    Level1 = 1,
    /// 86% confidence
    Level2 = 2,
    /// 95% confidence
    Level3 = 3,
    /// Most conservative: 99% confidence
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

    /// Returns the statistical confidence multiplier (t-value).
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

    /// Returns the probability percentage for this level.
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

    /// Converts to [`u8`].
    #[inline]
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Creates a [`Selectivity`] from a [`u8`] value, clamping to valid range.
    ///
    /// Values > 5 are clamped to [`Selectivity::None`].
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

/// Formats the level as shown next to a search depth: `Mid` for the midgame
/// level, otherwise the probability percentage, e.g. `73%`.
impl fmt::Display for Selectivity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Selectivity::Mid => f.write_str("Mid"),
            level => write!(f, "{}%", level.probability()),
        }
    }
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
