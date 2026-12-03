//! Public time-control modes and GTP time-settings conversion.

use std::num::NonZeroU32;

/// Time control mode for a game.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimeControlMode {
    /// No time limit.
    #[default]
    Infinite,

    /// Exact time limit per move, with no safety buffer or scaling.
    /// `time_per_move_ms` is the search deadline in milliseconds.
    Fixed { time_per_move_ms: u64 },

    /// Fixed time per move.
    /// `time_per_move_ms` is the time allowed for each move in milliseconds.
    Byoyomi { time_per_move_ms: u64 },

    /// Fischer time control (increment per move).
    /// `main_time_ms` is the remaining time bank.
    /// `increment_ms` is the time added after each move.
    Fischer {
        main_time_ms: u64,
        increment_ms: u64,
    },

    /// Japanese byoyomi.
    /// `main_time_ms` is the remaining time bank (0 once in byoyomi).
    /// `time_per_move_ms` is the fixed time per move after main time expires.
    JapaneseByo {
        main_time_ms: u64,
        time_per_move_ms: u64,
    },
}

/// Match-level time control configuration parsed from GTP `time_settings`.
///
/// Unlike [`TimeControlMode`], [`Self::JapaneseByo`] retains the full overtime
/// period budget and stone count so callers can track multi-stone periods and
/// derive per-move budgets from `time_left` updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimeSettings {
    /// No time limit.
    #[default]
    Infinite,

    /// Fixed time per move (`time_settings 0 N 0`).
    Byoyomi {
        /// Time allowed per move in milliseconds.
        time_per_move_ms: u64,
    },

    /// Main time bank plus per-move increment (`time_settings M N 0` or sudden death `M 0 S`).
    Fischer {
        /// Initial main time bank in milliseconds.
        main_time_ms: u64,
        /// Time added after each move in milliseconds (`0` for sudden death).
        increment_ms: u64,
    },

    /// Japanese or Canadian overtime (`time_settings M N S` with `N > 0` and `S > 0`).
    JapaneseByo {
        /// Initial main time bank in milliseconds (`0` starts directly in overtime).
        main_time_ms: u64,
        /// Time budget for each overtime period in milliseconds.
        byoyomi_time_ms: u64,
        /// Number of moves required per overtime period.
        byoyomi_stones: NonZeroU32,
    },
}

impl TimeSettings {
    /// Classifies GTP `time_settings` parameters (in seconds and stones) into a [`TimeSettings`].
    ///
    /// Stone counts outside Japanese overtime (`byoyomi_time_secs == 0`) carry no
    /// meaning in GTP and are discarded.
    #[must_use]
    pub const fn from_gtp_secs(
        main_time_secs: u64,
        byoyomi_time_secs: u64,
        byoyomi_stones: u32,
    ) -> Self {
        let main_time_ms = main_time_secs.saturating_mul(1000);
        let byoyomi_time_ms = byoyomi_time_secs.saturating_mul(1000);
        match (
            main_time_ms,
            byoyomi_time_ms,
            NonZeroU32::new(byoyomi_stones),
        ) {
            (0, 0, _) => Self::Infinite,
            (0, byoyomi_time_ms, None) => Self::Byoyomi {
                time_per_move_ms: byoyomi_time_ms,
            },
            (main_time_ms, byoyomi_time_ms, Some(byoyomi_stones)) if byoyomi_time_ms > 0 => {
                Self::JapaneseByo {
                    main_time_ms,
                    byoyomi_time_ms,
                    byoyomi_stones,
                }
            }
            (main_time_ms, increment_ms, _) => Self::Fischer {
                main_time_ms,
                increment_ms,
            },
        }
    }

    /// Returns whether a time limit is active (anything other than [`Self::Infinite`]).
    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Infinite)
    }

    /// Returns the main time setting in whole seconds for GTP `time_settings`.
    #[inline]
    #[must_use]
    pub const fn main_time_secs(self) -> u64 {
        match self {
            Self::Infinite | Self::Byoyomi { .. } => 0,
            Self::Fischer { main_time_ms, .. } | Self::JapaneseByo { main_time_ms, .. } => {
                main_time_ms / 1000
            }
        }
    }

    /// Returns the overtime or increment setting in whole seconds for GTP `time_settings`.
    #[inline]
    #[must_use]
    pub const fn byoyomi_time_secs(self) -> u64 {
        match self {
            Self::Infinite => 0,
            Self::Byoyomi { time_per_move_ms } => time_per_move_ms / 1000,
            Self::Fischer { increment_ms, .. } => increment_ms / 1000,
            Self::JapaneseByo {
                byoyomi_time_ms, ..
            } => byoyomi_time_ms / 1000,
        }
    }

    /// Returns the overtime stone count for GTP `time_settings` (`0` outside [`Self::JapaneseByo`]).
    #[inline]
    #[must_use]
    pub const fn byoyomi_stones(self) -> u32 {
        match self {
            Self::JapaneseByo { byoyomi_stones, .. } => byoyomi_stones.get(),
            Self::Infinite | Self::Byoyomi { .. } | Self::Fischer { .. } => 0,
        }
    }

    /// Returns the initial [`TimeControlMode`] before any `time_left` update is received.
    #[must_use]
    pub const fn initial_time_control(self) -> TimeControlMode {
        let main_time_ms = match self {
            Self::Fischer { main_time_ms, .. } | Self::JapaneseByo { main_time_ms, .. } => {
                main_time_ms
            }
            Self::Infinite | Self::Byoyomi { .. } => 0,
        };
        self.move_time_control(main_time_ms, 0)
    }

    /// Returns the single-move [`TimeControlMode`] for a player given their latest `time_left` state.
    ///
    /// In [`Self::JapaneseByo`], `byo_stones_left > 0` indicates an active overtime
    /// period and divides `remaining_time_ms` evenly across the remaining stones;
    /// `byo_stones_left == 0` indicates main time.
    #[must_use]
    pub const fn move_time_control(
        self,
        remaining_time_ms: u64,
        byo_stones_left: u32,
    ) -> TimeControlMode {
        match self {
            Self::Infinite => TimeControlMode::Infinite,
            Self::Byoyomi { time_per_move_ms } => TimeControlMode::Byoyomi { time_per_move_ms },
            Self::Fischer { increment_ms, .. } => TimeControlMode::Fischer {
                main_time_ms: remaining_time_ms,
                increment_ms,
            },
            Self::JapaneseByo {
                byoyomi_time_ms,
                byoyomi_stones,
                ..
            } => match NonZeroU32::new(byo_stones_left) {
                Some(stones_left) => TimeControlMode::JapaneseByo {
                    main_time_ms: 0,
                    time_per_move_ms: remaining_time_ms / stones_left.get() as u64,
                },
                None => TimeControlMode::JapaneseByo {
                    main_time_ms: remaining_time_ms,
                    time_per_move_ms: byoyomi_time_ms / byoyomi_stones.get() as u64,
                },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_gtp_secs_classifies_all_eight_sign_combinations() {
        let two = NonZeroU32::new(2).unwrap();
        let cases = [
            (
                (0, 0, 0),
                TimeSettings::Infinite,
                false,
                (0, 0, 0),
                TimeControlMode::Infinite,
            ),
            (
                (0, 0, 3),
                TimeSettings::Infinite,
                false,
                (0, 0, 0),
                TimeControlMode::Infinite,
            ),
            (
                (0, 5, 0),
                TimeSettings::Byoyomi {
                    time_per_move_ms: 5_000,
                },
                true,
                (0, 5, 0),
                TimeControlMode::Byoyomi {
                    time_per_move_ms: 5_000,
                },
            ),
            (
                (0, 10, 2),
                TimeSettings::JapaneseByo {
                    main_time_ms: 0,
                    byoyomi_time_ms: 10_000,
                    byoyomi_stones: two,
                },
                true,
                (0, 10, 2),
                TimeControlMode::JapaneseByo {
                    main_time_ms: 0,
                    time_per_move_ms: 5_000,
                },
            ),
            (
                (60, 0, 0),
                TimeSettings::Fischer {
                    main_time_ms: 60_000,
                    increment_ms: 0,
                },
                true,
                (60, 0, 0),
                TimeControlMode::Fischer {
                    main_time_ms: 60_000,
                    increment_ms: 0,
                },
            ),
            (
                (60, 0, 3),
                TimeSettings::Fischer {
                    main_time_ms: 60_000,
                    increment_ms: 0,
                },
                true,
                (60, 0, 0),
                TimeControlMode::Fischer {
                    main_time_ms: 60_000,
                    increment_ms: 0,
                },
            ),
            (
                (60, 5, 0),
                TimeSettings::Fischer {
                    main_time_ms: 60_000,
                    increment_ms: 5_000,
                },
                true,
                (60, 5, 0),
                TimeControlMode::Fischer {
                    main_time_ms: 60_000,
                    increment_ms: 5_000,
                },
            ),
            (
                (60, 10, 2),
                TimeSettings::JapaneseByo {
                    main_time_ms: 60_000,
                    byoyomi_time_ms: 10_000,
                    byoyomi_stones: two,
                },
                true,
                (60, 10, 2),
                TimeControlMode::JapaneseByo {
                    main_time_ms: 60_000,
                    time_per_move_ms: 5_000,
                },
            ),
        ];

        for ((main, byo, stones), expected, enabled, fields, initial) in cases {
            let settings = TimeSettings::from_gtp_secs(main, byo, stones);
            assert_eq!(settings, expected);
            assert_eq!(settings.is_enabled(), enabled);
            assert_eq!(
                (
                    settings.main_time_secs(),
                    settings.byoyomi_time_secs(),
                    settings.byoyomi_stones(),
                ),
                fields
            );
            assert_eq!(settings.initial_time_control(), initial);
        }
    }

    #[test]
    fn from_gtp_secs_saturates_on_u64_max() {
        assert_eq!(
            TimeSettings::from_gtp_secs(u64::MAX, 0, 0),
            TimeSettings::Fischer {
                main_time_ms: u64::MAX,
                increment_ms: 0,
            }
        );
        assert_eq!(
            TimeSettings::from_gtp_secs(0, u64::MAX, 0),
            TimeSettings::Byoyomi {
                time_per_move_ms: u64::MAX,
            }
        );
        assert_eq!(
            TimeSettings::from_gtp_secs(u64::MAX, u64::MAX, 2),
            TimeSettings::JapaneseByo {
                main_time_ms: u64::MAX,
                byoyomi_time_ms: u64::MAX,
                byoyomi_stones: NonZeroU32::new(2).unwrap(),
            }
        );
    }

    #[test]
    fn move_time_control_handles_main_time_and_overtime_periods() {
        assert_eq!(
            TimeSettings::Infinite.move_time_control(45_000, 3),
            TimeControlMode::Infinite
        );
        assert_eq!(
            TimeSettings::from_gtp_secs(0, 5, 0).move_time_control(99_000, 4),
            TimeControlMode::Byoyomi {
                time_per_move_ms: 5_000,
            }
        );
        assert_eq!(
            TimeSettings::from_gtp_secs(60, 5, 0).move_time_control(42_000, 4),
            TimeControlMode::Fischer {
                main_time_ms: 42_000,
                increment_ms: 5_000,
            }
        );

        let jp_byo = TimeSettings::from_gtp_secs(60, 10, 2);
        assert_eq!(
            jp_byo.move_time_control(25_000, 0),
            TimeControlMode::JapaneseByo {
                main_time_ms: 25_000,
                time_per_move_ms: 5_000,
            }
        );
        assert_eq!(
            jp_byo.move_time_control(8_000, 2),
            TimeControlMode::JapaneseByo {
                main_time_ms: 0,
                time_per_move_ms: 4_000,
            }
        );
        assert_eq!(
            jp_byo.move_time_control(3_000, 1),
            TimeControlMode::JapaneseByo {
                main_time_ms: 0,
                time_per_move_ms: 3_000,
            }
        );
    }
}
