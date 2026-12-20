//! Sequential Probability Ratio Test (SPRT) for early match termination.
//!
//! Implements a constrained multinomial GSPRT over paired game results,
//! using pentanomial scores or GGS synchro win/draw/loss scores.
//! After every completed opening pair the accumulated log-likelihood ratio
//! (LLR) of H1 (`elo1`) versus H0 (`elo0`) is compared against decision
//! bounds derived from the configured error rates, tightened by Fishtest's
//! dynamic overshoot estimate (Siegmund, Sequential Analysis, Corollary
//! 8.33); crossing either bound ends the match early.

use crate::statistics::{PentanomialFrequencies, elo_to_expected_score};

/// SPRT hypothesis test parameters.
#[derive(Debug, Clone, Copy)]
pub struct SprtConfig {
    /// Elo difference (engine 1 minus engine 2) under the null hypothesis H0.
    pub elo0: f64,
    /// Elo difference (engine 1 minus engine 2) under the alternative hypothesis H1.
    pub elo1: f64,
    /// Type I error rate (probability of accepting H1 when H0 is true).
    pub alpha: f64,
    /// Type II error rate (probability of accepting H0 when H1 is true).
    pub beta: f64,
}

/// Outcome of an SPRT evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SprtStatus {
    /// Neither bound crossed; keep playing.
    Continue,
    /// Upper bound crossed: accept the configured numerical H1 hypothesis.
    AcceptH1,
    /// Lower bound crossed: accept the configured numerical H0 hypothesis.
    AcceptH0,
}

/// LLR value, decision bounds, and resulting status of one SPRT evaluation.
#[derive(Debug, Clone, Copy)]
pub struct SprtResult {
    /// Accumulated log-likelihood ratio of H1 versus H0.
    pub llr: f64,
    /// Lower decision bound `ln(beta / (1 - alpha))`.
    pub lower: f64,
    /// Upper decision bound `ln((1 - beta) / alpha)`.
    pub upper: f64,
    /// Lower bound tightened by the estimated downward overshoot.
    pub adjusted_lower: f64,
    /// Upper bound tightened by the estimated upward overshoot.
    pub adjusted_upper: f64,
    /// Crossing an adjusted bound can stop the test while the LLR is
    /// still strictly inside `(lower, upper)`.
    pub status: SprtStatus,
}

impl SprtConfig {
    /// Compute the SPRT decision bounds `(lower, upper)` from the error rates.
    pub fn bounds(&self) -> (f64, f64) {
        let lower = (self.beta / (1.0 - self.alpha)).ln();
        let upper = ((1.0 - self.beta) / self.alpha).ln();
        (lower, upper)
    }
}

/// Running SPRT state: the hypothesis parameters plus the dynamic overshoot
/// estimate of the LLR jump sizes at both decision bounds.
#[derive(Debug, Clone)]
pub struct Sprt {
    pub config: SprtConfig,
    /// Number of completed pairs seen by the last overshoot update.
    last_update: u32,
    ref0: f64,
    m0: f64,
    sq0: f64,
    ref1: f64,
    m1: f64,
    sq1: f64,
}

impl Sprt {
    pub fn new(config: SprtConfig) -> Self {
        Self {
            config,
            last_update: 0,
            ref0: 0.0,
            m0: 0.0,
            sq0: 0.0,
            ref1: 0.0,
            m1: 0.0,
            sq1: 0.0,
        }
    }

    /// Recompute the LLR from the observed pair frequencies and evaluate the
    /// stop decision.
    ///
    /// Safe to call repeatedly with unchanged frequencies: the overshoot
    /// estimate only accumulates when exactly one new pair has completed
    /// since the previous call, and resets its excursion references when
    /// updates were skipped.
    pub fn update(&mut self, freq: &PentanomialFrequencies) -> SprtResult {
        let llr = llr_pentanomial(freq, self.config.elo0, self.config.elo1);
        self.update_llr(llr, freq.total_pairs())
    }

    pub(crate) fn update_trinomial(&mut self, wins: u32, losses: u32, draws: u32) -> SprtResult {
        let llr = llr_multinomial(
            [losses, draws, wins],
            &[0.0, 0.5, 1.0],
            self.config.elo0,
            self.config.elo1,
        );
        self.update_llr(llr, wins + losses + draws)
    }

    fn update_llr(&mut self, llr: f64, pairs: u32) -> SprtResult {
        let (lower, upper) = self.config.bounds();
        if pairs == self.last_update + 1 {
            if llr < self.ref0 {
                let delta = llr - self.ref0;
                self.m0 += delta;
                self.sq0 += delta * delta;
                self.ref0 = llr;
            }
            if llr > self.ref1 {
                let delta = llr - self.ref1;
                self.m1 += delta;
                self.sq1 += delta * delta;
                self.ref1 = llr;
            }
        } else if pairs != self.last_update {
            self.ref0 = llr;
            self.ref1 = llr;
        }
        self.last_update = pairs;

        let o0 = if self.m0 != 0.0 {
            -self.sq0 / self.m0 / 2.0
        } else {
            0.0
        };
        let o1 = if self.m1 != 0.0 {
            self.sq1 / self.m1 / 2.0
        } else {
            0.0
        };

        let adjusted_lower = lower + o0;
        let adjusted_upper = upper - o1;
        let status = if llr < adjusted_lower {
            SprtStatus::AcceptH0
        } else if llr > adjusted_upper {
            SprtStatus::AcceptH1
        } else {
            SprtStatus::Continue
        };

        SprtResult {
            llr,
            lower,
            upper,
            adjusted_lower,
            adjusted_upper,
            status,
        }
    }
}

/// Compute the generalized log-likelihood ratio of H1 (`elo1`) versus H0
/// (`elo0`) for the observed pentanomial pair distribution.
fn llr_pentanomial(freq: &PentanomialFrequencies, elo0: f64, elo1: f64) -> f64 {
    // Pair scores normalized to [0, 1]; DD and WL both score 0.5 and are merged.
    const SCORES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
    let raw = [freq.ll, freq.ld, freq.dd + freq.wl, freq.wd, freq.ww];
    llr_multinomial(raw, &SCORES, elo0, elo1)
}

pub(crate) fn hypothesis_score(elo: f64) -> f64 {
    // Scores at 0 or 1 would put the secular root at infinity.
    elo_to_expected_score(elo).clamp(f64::EPSILON, 1.0 - f64::EPSILON)
}

fn llr_multinomial<const N: usize>(raw: [u32; N], scores: &[f64; N], elo0: f64, elo1: f64) -> f64 {
    // Match Fishtest's regularization so every empirical category has support
    // in both constrained likelihood maximizations.
    const EPSILON: f64 = 1e-3;

    if raw.iter().all(|&count| count == 0) {
        return 0.0;
    }
    let counts = raw.map(|count| {
        if count == 0 {
            EPSILON
        } else {
            f64::from(count)
        }
    });

    let s0 = hypothesis_score(elo0);
    let s1 = hypothesis_score(elo1);
    let root0 = constrained_mle_root(&counts, scores, s0);
    let root1 = constrained_mle_root(&counts, scores, s1);

    counts
        .iter()
        .zip(scores)
        .map(|(count, score)| {
            let denominator0 = 1.0 + root0 * (score - s0);
            let denominator1 = 1.0 + root1 * (score - s1);
            count * (denominator0 / denominator1).ln()
        })
        .sum()
}

/// Find the Lagrange multiplier for the multinomial MLE constrained to
/// `expected_score`.
fn constrained_mle_root(counts: &[f64], scores: &[f64], expected_score: f64) -> f64 {
    // The secular function is strictly decreasing between these poles. All
    // bisection midpoints remain in the open interval, so every denominator
    // is positive without an arbitrary root tolerance near either pole.
    let mut lower = -1.0 / (1.0 - expected_score);
    let mut upper = 1.0 / expected_score;

    for _ in 0..100 {
        let root = lower * 0.5 + upper * 0.5;
        let value = counts
            .iter()
            .zip(scores)
            .map(|(count, score)| {
                let centered_score = score - expected_score;
                count * centered_score / (1.0 + root * centered_score)
            })
            .sum::<f64>();

        if value > 0.0 {
            lower = root;
        } else {
            upper = root;
        }
    }

    lower * 0.5 + upper * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYMMETRIC: SprtConfig = SprtConfig {
        elo0: -10.0,
        elo1: 10.0,
        alpha: 0.05,
        beta: 0.05,
    };

    /// One-shot evaluation on fresh state; the overshoot estimate stays
    /// zeroed, so the decision uses the raw bounds.
    fn one_shot(config: SprtConfig, freq: &PentanomialFrequencies) -> SprtResult {
        Sprt::new(config).update(freq)
    }

    #[test]
    fn bounds_match_error_rates() {
        let (lower, upper) = SYMMETRIC.bounds();

        assert!((lower - (-2.9444389791664403)).abs() < 1e-12);
        assert!((upper - 2.9444389791664403).abs() < 1e-12);
    }

    #[test]
    fn no_pairs_yield_zero_llr_and_continue() {
        let result = one_shot(SYMMETRIC, &PentanomialFrequencies::default());

        assert_eq!(result.llr, 0.0);
        assert_eq!(result.status, SprtStatus::Continue);
    }

    #[test]
    fn trinomial_llr_matches_closed_form_mle() {
        // The three-category MLE's secular equation reduces to a quadratic.
        let result = Sprt::new(SYMMETRIC).update_trinomial(30, 10, 5);
        assert!((result.llr - 1.2951622140625676).abs() < 1e-12);
        assert_eq!(result.status, SprtStatus::Continue);
        let mirrored = Sprt::new(SYMMETRIC).update_trinomial(10, 30, 5);
        assert!((result.llr + mirrored.llr).abs() < 1e-12);
    }

    #[test]
    fn balanced_results_continue_under_symmetric_bounds() {
        let freq = PentanomialFrequencies {
            ll: 20,
            ld: 10,
            wl: 40,
            wd: 10,
            ww: 20,
            ..PentanomialFrequencies::default()
        };
        let result = one_shot(SYMMETRIC, &freq);

        assert!(result.llr.abs() < 1e-9);
        assert_eq!(result.status, SprtStatus::Continue);
    }

    #[test]
    fn engine1_dominance_accepts_h1() {
        let freq = PentanomialFrequencies {
            dd: 20,
            wd: 30,
            ww: 30,
            ..PentanomialFrequencies::default()
        };
        let result = one_shot(SYMMETRIC, &freq);

        assert!(result.llr > result.upper);
        assert_eq!(result.status, SprtStatus::AcceptH1);
    }

    #[test]
    fn engine2_dominance_accepts_h0() {
        let freq = PentanomialFrequencies {
            ll: 30,
            ld: 30,
            dd: 20,
            ..PentanomialFrequencies::default()
        };
        let result = one_shot(SYMMETRIC, &freq);

        assert!(result.llr < result.lower);
        assert_eq!(result.status, SprtStatus::AcceptH0);
    }

    #[test]
    fn mirrored_results_negate_llr_under_symmetric_bounds() {
        let freq = PentanomialFrequencies {
            ll: 5,
            ld: 10,
            dd: 15,
            wl: 20,
            wd: 25,
            ww: 30,
        };
        let mirrored = PentanomialFrequencies {
            ll: 30,
            ld: 25,
            dd: 15,
            wl: 20,
            wd: 10,
            ww: 5,
        };

        let llr = one_shot(SYMMETRIC, &freq).llr;
        let mirrored_llr = one_shot(SYMMETRIC, &mirrored).llr;

        assert!((llr + mirrored_llr).abs() < 1e-9);
    }

    #[test]
    fn fishtest_style_bounds_reject_regression() {
        // elo0=0, elo1=10: an even match should eventually accept H0.
        let config = SprtConfig {
            elo0: 0.0,
            elo1: 10.0,
            alpha: 0.05,
            beta: 0.05,
        };
        let freq = PentanomialFrequencies {
            ll: 800,
            ld: 400,
            dd: 800,
            wl: 800,
            wd: 400,
            ww: 800,
        };
        let result = one_shot(config, &freq);

        assert_eq!(result.status, SprtStatus::AcceptH0);
    }

    #[test]
    fn overshoot_correction_stops_inside_raw_bounds() {
        let mut wins = Sprt::new(SYMMETRIC);
        let mut losses = Sprt::new(SYMMETRIC);
        for pairs in 1..=51 {
            let win = wins.update(&PentanomialFrequencies {
                ww: pairs,
                ..Default::default()
            });
            let loss = losses.update(&PentanomialFrequencies {
                ll: pairs,
                ..Default::default()
            });
            assert_eq!(win.adjusted_lower, win.lower);
            assert_eq!(loss.adjusted_upper, loss.upper);
            if pairs < 51 {
                assert_eq!(win.status, SprtStatus::Continue);
                assert_eq!(loss.status, SprtStatus::Continue);
            } else {
                assert_eq!(win.status, SprtStatus::AcceptH1);
                assert!((win.adjusted_upper - 2.915655535).abs() < 1e-9);
                assert!(win.adjusted_upper < win.llr && win.llr < win.upper);
                assert_eq!(loss.status, SprtStatus::AcceptH0);
                assert!((loss.adjusted_lower + 2.915655535).abs() < 1e-9);
                assert!(loss.lower < loss.llr && loss.llr < loss.adjusted_lower);
            }
        }
    }

    #[test]
    fn repeated_same_data_updates_do_not_change_the_decision() {
        let run = |updates_per_pair: usize| {
            let mut sprt = Sprt::new(SYMMETRIC);
            let mut freq = PentanomialFrequencies::default();
            for pair in 1..=200u32 {
                if pair % 3 == 0 {
                    freq.wl += 1;
                } else {
                    freq.ww += 1;
                }
                let mut last = sprt.update(&freq);
                for _ in 1..updates_per_pair {
                    last = sprt.update(&freq);
                }
                if last.status != SprtStatus::Continue {
                    return (pair, last.llr);
                }
            }
            panic!("dominant stream must reach a decision");
        };

        assert_eq!(run(1), run(3));
    }
}
