use crate::colors::ThemeColor;
use crate::sprt::{Sprt, SprtConfig, SprtResult, SprtStatus};
use colored::Colorize;
use reversi_core::player_color::PlayerColor;
use std::io::{self, IsTerminal};

const ELO_K: f64 = 400.0;

/// Expected score in [0, 1] for a given logistic Elo difference.
pub(crate) fn elo_to_expected_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10.0_f64.powf(-elo / ELO_K))
}

#[derive(Debug, Clone, Default)]
pub struct MatchStatistics {
    pub engine1_wins: u32,
    pub engine2_wins: u32,
    pub draws: u32,
    pub total_score: i64,
    pub recent_results: Vec<GameHistory>,
    pub(crate) random_seed: Option<u64>,
    /// GGS synchro mode: W/L/D, Elo, and SPRT count matches (game pairs)
    /// instead of games.
    pub(crate) synchro: bool,
    completed_games: u64,
    rating_sum: f64,
    paired_frequencies: PentanomialFrequencies,
}

#[derive(Debug, Clone)]
pub struct GameHistory {
    pub winner: MatchWinner,
    pub score: i32,
    pub opening: String,
    pub engine1_color: Option<PlayerColor>,
}

impl MatchStatistics {
    /// Records one finished game. Disc margins always count per game; in
    /// synchro mode the outcome waits for [`Self::add_pair`].
    pub fn add_game(
        &mut self,
        winner: MatchWinner,
        score: i32,
        opening: String,
        engine1_is_black: bool,
    ) {
        self.completed_games += 1;
        self.total_score += i64::from(score);
        if self.synchro {
            return;
        }
        let color = if engine1_is_black {
            PlayerColor::Black
        } else {
            PlayerColor::White
        };
        self.record_outcome(winner, score, opening, Some(color));
    }

    /// Records both games of one opening, each as `(winner, engine1 margin)`,
    /// after both were passed to [`Self::add_game`].
    pub fn add_pair(
        &mut self,
        first: (MatchWinner, i32),
        second: (MatchWinner, i32),
        opening: String,
    ) {
        if !self.synchro {
            self.paired_frequencies.add_pair(first.0, second.0);
            return;
        }
        let sum = first.1 + second.1;
        let winner = match sum.cmp(&0) {
            std::cmp::Ordering::Greater => MatchWinner::Engine1,
            std::cmp::Ordering::Less => MatchWinner::Engine2,
            std::cmp::Ordering::Equal => MatchWinner::Draw,
        };
        let margin = f64::from(sum) / 2.0;
        self.rating_sum += 0.5 + 0.375 * margin / (1.0 + 0.75 * margin.abs());
        self.record_outcome(winner, sum, opening, None);
    }

    fn record_outcome(
        &mut self,
        winner: MatchWinner,
        score: i32,
        opening: String,
        engine1_color: Option<PlayerColor>,
    ) {
        match winner {
            MatchWinner::Engine1 => self.engine1_wins += 1,
            MatchWinner::Engine2 => self.engine2_wins += 1,
            MatchWinner::Draw => self.draws += 1,
        }
        self.recent_results.push(GameHistory {
            winner,
            score,
            opening,
            engine1_color,
        });
        if self.recent_results.len() > 5 {
            self.recent_results.remove(0);
        }
    }

    /// Finished games, including the first game of an unfinished pair.
    pub fn total_games(&self) -> u64 {
        self.completed_games
    }

    /// Scored W/L/D outcomes: games, or synchro matches in synchro mode.
    pub(crate) fn total_results(&self) -> u32 {
        self.engine1_wins + self.engine2_wins + self.draws
    }

    pub(crate) fn update_sprt(&self, sprt: &mut Sprt) -> SprtResult {
        if self.synchro {
            sprt.update_trinomial(self.engine1_wins, self.engine2_wins, self.draws)
        } else {
            sprt.update(&self.paired_frequencies)
        }
    }

    pub fn print_final_results(
        &self,
        engine1_name: &str,
        engine2_name: &str,
        sprt: Option<(SprtConfig, SprtResult)>,
    ) -> io::Result<()> {
        let stdout = io::stdout();
        let is_terminal = stdout.is_terminal();
        let mut output = stdout.lock();
        match self.write_final_results(&mut output, engine1_name, engine2_name, sprt, is_terminal) {
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
            result => result,
        }
    }

    fn write_final_results(
        &self,
        output: &mut impl io::Write,
        engine1_name: &str,
        engine2_name: &str,
        sprt: Option<(SprtConfig, SprtResult)>,
        is_terminal: bool,
    ) -> io::Result<()> {
        let total_games = self.total_games();

        if let Some(seed) = self.random_seed {
            writeln!(output, "GGS random openings seed {seed}")?;
        }

        if total_games == 0 {
            writeln!(output, "{}", "No games played yet.".info())?;
            return Ok(());
        }

        if is_terminal {
            writeln!(output, "\r\x1B[2K")?;
        }
        writeln!(output, "{}", "═".repeat(80).info().bold())?;
        let header = format!("{} vs {}", engine1_name, engine2_name);
        writeln!(output, "{:^80}", header.primary().bold())?;
        writeln!(output, "{}", "═".repeat(80).info().bold())?;
        writeln!(output)?;

        self.write_summary(output, sprt.is_some())?;

        if let Some((config, result)) = sprt {
            writeln!(output)?;
            self.write_sprt_summary(output, engine1_name, engine2_name, &config, &result)?;
        }
        writeln!(output)?;

        writeln!(output, "{}", "═".repeat(80).info().bold())
    }

    fn write_sprt_summary(
        &self,
        output: &mut impl io::Write,
        engine1_name: &str,
        engine2_name: &str,
        config: &SprtConfig,
        result: &SprtResult,
    ) -> io::Result<()> {
        let llr_str = match result.status {
            SprtStatus::AcceptH1 => format!("{:.2}", result.llr).success().bold(),
            SprtStatus::AcceptH0 => format!("{:.2}", result.llr).failure().bold(),
            SprtStatus::Continue => format!("{:.2}", result.llr).info(),
        };

        writeln!(
            output,
            "{} LLR {} ({:.2}, {:.2}) {} {}",
            "SPRT:".text().bold(),
            llr_str,
            result.lower,
            result.upper,
            format!("[{:.2}, {:.2}]", config.elo0, config.elo1).subtext(),
            format!("α={} β={}", config.alpha, config.beta).subtext()
        )?;
        writeln!(
            output,
            "{} {}",
            "SPRT bounds:".text().bold(),
            format_adjusted_bounds(result)
        )?;

        let verdict = sprt_verdict(engine1_name, engine2_name, config, result.status);
        let verdict = match result.status {
            SprtStatus::AcceptH1 => verdict.success().bold(),
            SprtStatus::AcceptH0 => verdict.failure().bold(),
            SprtStatus::Continue => verdict.warning(),
        };
        writeln!(output, "{} {}", "Verdict:".text().bold(), verdict)
    }

    fn write_summary(&self, output: &mut impl io::Write, has_sprt: bool) -> io::Result<()> {
        let is_ggs = self.synchro;
        // Calculate pentanomial frequencies
        let freq = self.paired_frequencies;

        // Combine DD and WL for pentanomial representation (0-2 format)
        let ptnml = [
            freq.ll,           // 0: Both losses
            freq.ld,           // 1: Loss-Draw
            freq.dd + freq.wl, // 2: Draw-Draw or Win-Loss
            freq.wd,           // 3: Win-Draw
            freq.ww,           // 4: Both wins
        ];

        if is_ggs {
            writeln!(output, "Completed games: {}", self.total_games())?;
        }
        let label = if is_ggs {
            "GGS synchro matches:"
        } else {
            "Games:"
        };
        writeln!(
            output,
            "{} {} {} {} {} {} {} {}",
            label.text().bold(),
            self.total_results().to_string().warning(),
            "W:".text().bold(),
            self.engine1_wins.to_string().success(),
            "L:".text().bold(),
            self.engine2_wins.to_string().failure(),
            "D:".text().bold(),
            self.draws.to_string().info()
        )?;

        if !is_ggs {
            let pairs = u64::from(freq.total_pairs());
            let games = self.total_games();
            if pairs * 2 < games {
                let metrics = if has_sprt {
                    "Elo, score rate, LOS and SPRT"
                } else {
                    "Elo, score rate and LOS"
                };
                let unit = if games == 1 { "game" } else { "games" };
                writeln!(
                    output,
                    "Complete pairs for {metrics}: {pairs} ({} of {games} {unit})",
                    pairs * 2
                )?;
            }
            writeln!(
                output,
                "{} {}, {}, {}, {}, {}",
                "Ptnml(0-2):".text().bold(),
                ptnml[0].to_string().subtext(),
                ptnml[1].to_string().subtext(),
                ptnml[2].to_string().subtext(),
                ptnml[3].to_string().subtext(),
                ptnml[4].to_string().subtext()
            )?;
        }

        // Calculate and display Elo and LOS
        let stats = if is_ggs {
            (self.total_results() > 0).then(|| {
                calculate_trinomial_stats(self.engine1_wins, self.engine2_wins, self.draws)
            })
        } else {
            calculate_pentanomial_stats(&freq)
        };
        if let Some(stats) = stats {
            // Format Elo
            let elo = format!("{:+.1}", stats.elo_diff);
            let elo_colored = if stats.elo_diff == f64::INFINITY {
                "∞".success().bold()
            } else if stats.elo_diff == f64::NEG_INFINITY {
                "-∞".failure().bold()
            } else if stats.elo_diff >= 10.0 {
                elo.success().bold()
            } else if stats.elo_diff > 0.0 {
                elo.success()
            } else if stats.elo_diff == 0.0 {
                elo.subtext()
            } else if stats.elo_diff >= -10.0 {
                elo.failure()
            } else {
                elo.failure().bold()
            };
            let elo_str = match stats.confidence_interval {
                Some(ci) => format!("{} ± {}", elo_colored, format!("{ci:.1}").subtext()),
                None => format!("{} {}", elo_colored, "(95% CI: N/A)".subtext()),
            };

            let unit = if is_ggs { " (per match)" } else { "" };
            writeln!(
                output,
                "{} {}",
                format!("Elo{unit}:").text().bold(),
                elo_str
            )?;

            let score_rate_pct = stats.score_rate * 100.0;
            let rate = format!("{score_rate_pct:.1}%");
            let score_rate_str = if score_rate_pct >= 55.0 {
                rate.success().bold()
            } else if score_rate_pct > 50.0 {
                rate.success()
            } else if score_rate_pct == 50.0 {
                rate.subtext()
            } else if score_rate_pct >= 45.0 {
                rate.failure()
            } else {
                rate.failure().bold()
            };
            writeln!(
                output,
                "{} {}",
                format!("Score rate{unit}:").text().bold(),
                score_rate_str
            )?;

            let los_str = match stats.calculate_los().map(|los| los * 100.0) {
                Some(pct) if pct >= 99.0 => format!("{pct:.2}%").success().bold(),
                Some(pct) if pct >= 95.0 => format!("{pct:.1}%").success(),
                Some(pct) if pct >= 80.0 => format!("{pct:.1}%").info(),
                Some(pct) if pct >= 60.0 => format!("{pct:.1}%").warning(),
                Some(pct) if pct >= 40.0 => format!("{pct:.1}%").danger(),
                Some(pct) => format!("{pct:.1}%").failure().bold(),
                None => "N/A".subtext(),
            };

            writeln!(output, "{} {}", "LOS:".text().bold(), los_str)?;
        }

        if is_ggs && self.total_results() > 0 {
            writeln!(
                output,
                "{} {:.6}",
                "GGS average rating score:".text().bold(),
                self.rating_sum / f64::from(self.total_results())
            )?;
        }

        // Display Disc diff
        let avg_score = if self.total_games() > 0 {
            self.total_score as f64 / self.total_games() as f64
        } else {
            0.0
        };

        let disc_diff_str = if self.total_score >= 10 {
            format!(
                "{} ({})",
                format!("+{}", self.total_score).success().bold(),
                format!("{:+.2}/game", avg_score).subtext()
            )
        } else if self.total_score > 0 {
            format!(
                "{} ({})",
                format!("+{}", self.total_score).success(),
                format!("{:+.2}/game", avg_score).subtext()
            )
        } else if self.total_score == 0 {
            format!(
                "{} ({})",
                self.total_score.to_string().subtext(),
                format!("{:+.2}/game", avg_score).subtext()
            )
        } else if self.total_score >= -10 {
            format!(
                "{} ({})",
                self.total_score.to_string().failure(),
                format!("{:+.2}/game", avg_score).subtext()
            )
        } else {
            format!(
                "{} ({})",
                self.total_score.to_string().failure().bold(),
                format!("{:+.2}/game", avg_score).subtext()
            )
        };

        writeln!(output, "{} {}", "Disc diff:".text().bold(), disc_diff_str)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchWinner {
    Engine1,
    Engine2,
    Draw,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PentanomialFrequencies {
    pub ll: u32, // 0-2
    pub ld: u32, // 0.5-1.5
    pub dd: u32, // 1-1 (draw-draw)
    pub wl: u32, // 1-1 (win-loss)
    pub wd: u32, // 1.5-0.5
    pub ww: u32, // 2-0
}

impl PentanomialFrequencies {
    pub(crate) fn add_pair(&mut self, game1: MatchWinner, game2: MatchWinner) {
        match (game1, game2) {
            (MatchWinner::Engine2, MatchWinner::Engine2) => self.ll += 1,
            (MatchWinner::Engine2, MatchWinner::Draw)
            | (MatchWinner::Draw, MatchWinner::Engine2) => {
                self.ld += 1;
            }
            (MatchWinner::Draw, MatchWinner::Draw) => self.dd += 1,
            (MatchWinner::Engine1, MatchWinner::Engine2)
            | (MatchWinner::Engine2, MatchWinner::Engine1) => {
                self.wl += 1;
            }
            (MatchWinner::Engine1, MatchWinner::Draw)
            | (MatchWinner::Draw, MatchWinner::Engine1) => {
                self.wd += 1;
            }
            (MatchWinner::Engine1, MatchWinner::Engine1) => self.ww += 1,
        }
    }

    /// Total number of completed opening pairs.
    pub fn total_pairs(&self) -> u32 {
        self.ll + self.ld + self.dd + self.wl + self.wd + self.ww
    }
}

pub(crate) fn format_adjusted_bounds(result: &SprtResult) -> String {
    format!(
        "adjusted ({:.2}, {:.2})",
        result.adjusted_lower, result.adjusted_upper
    )
}

fn sprt_verdict(
    engine1_name: &str,
    engine2_name: &str,
    config: &SprtConfig,
    status: SprtStatus,
) -> String {
    match status {
        SprtStatus::AcceptH1 => format!(
            "H1 accepted — hypothesis: {engine1_name} - {engine2_name} Elo = {:+.2}",
            config.elo1
        ),
        SprtStatus::AcceptH0 => format!(
            "H0 accepted — hypothesis: {engine1_name} - {engine2_name} Elo = {:+.2}",
            config.elo0
        ),
        SprtStatus::Continue => "Inconclusive — LLR did not reach either bound".to_string(),
    }
}

pub struct RatingStats {
    pub elo_diff: f64,
    pub score_rate: f64,
    pub confidence_interval: Option<f64>,
}

impl RatingStats {
    pub fn calculate_los(&self) -> Option<f64> {
        // Using normal approximation
        let z = self.elo_diff / (self.confidence_interval? / 1.96);
        Some(0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2)))
    }
}

fn calculate_pentanomial_stats(freq: &PentanomialFrequencies) -> Option<RatingStats> {
    let n_pairs = f64::from(freq.total_pairs());
    if n_pairs == 0.0 {
        return None;
    }

    let p_half = freq.ld as f64 / n_pairs; // 0.5 points per pair
    let p1 = f64::from(freq.dd + freq.wl) / n_pairs;
    let p_three_half = freq.wd as f64 / n_pairs; // 1.5 points per pair
    let p2 = freq.ww as f64 / n_pairs; // 2 points per pair

    let score = 0.5 * p_half + p1 + 1.5 * p_three_half + 2.0 * p2;
    let mu = score / 2.0; // Per game
    let e_t_squared = 0.25 * p_half + p1 + 2.25 * p_three_half + 4.0 * p2;
    let var_pair = e_t_squared - score * score;

    Some(calculate_rating_stats(n_pairs, mu, var_pair / 4.0))
}

fn calculate_trinomial_stats(wins: u32, losses: u32, draws: u32) -> RatingStats {
    let n = f64::from(wins + losses + draws);
    let mean = (f64::from(wins) + 0.5 * f64::from(draws)) / n;
    let variance = (f64::from(wins) + 0.25 * f64::from(draws)) / n - mean * mean;
    calculate_rating_stats(n, mean, variance)
}

fn calculate_rating_stats(samples: f64, mu: f64, variance: f64) -> RatingStats {
    // Calculate ELO difference
    let elo_diff = if mu == 0.0 || mu == 1.0 {
        if mu > 0.5 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        -ELO_K * (-(mu / (1.0 - mu)).ln()) / std::f64::consts::LN_10
    };

    let confidence_interval =
        (samples >= 2.0 && variance > 0.0 && elo_diff.is_finite()).then(|| {
            let se_mu = (variance / samples).sqrt();
            let se_elo = (ELO_K / std::f64::consts::LN_10) * se_mu / (mu * (1.0 - mu));
            1.96 * se_elo
        });

    RatingStats {
        elo_diff,
        score_rate: mu,
        confidence_interval,
    }
}

// Error function approximation for LOS calculation
fn erf(x: f64) -> f64 {
    // Abramowitz and Stegun approximation
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let p = 0.3275911;

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();

    let t = 1.0 / (1.0 + p * x);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();

    sign * y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_report_keeps_estimates_without_claiming_certainty_for_identical_scores() {
        use MatchWinner::{Draw, Engine2};

        for (synchro, pairs, elo, rate) in [
            (false, 1, "Elo: -190.8", "Score rate: 25.0%"),
            (false, 3, "Elo: -190.8", "Score rate: 25.0%"),
            (
                true,
                3,
                "Elo (per match): -∞",
                "Score rate (per match): 0.0%",
            ),
        ] {
            let mut stats = MatchStatistics {
                synchro,
                ..MatchStatistics::default()
            };
            for _ in 0..pairs {
                play_pair(&mut stats, (Draw, 0), (Engine2, -2));
            }
            let mut output = Vec::new();
            stats
                .write_final_results(&mut output, "A", "B", None, false)
                .unwrap();
            let report = without_ansi(&String::from_utf8(output).unwrap());
            assert!(report.contains(&format!("{elo} (95% CI: N/A)")), "{report}");
            assert!(report.contains(rate), "{report}");
            assert!(report.contains("LOS: N/A"), "{report}");
        }
    }

    #[test]
    fn final_report_distinguishes_paired_statistics_from_all_finished_games() {
        let config = SprtConfig {
            elo0: -10.0,
            elo1: 10.0,
            alpha: 0.05,
            beta: 0.05,
        };
        for (pairs, counts, sample) in [
            (0, "Games: 1 W: 0 L: 1 D: 0", "0 (0 of 1 game)"),
            (1, "Games: 3 W: 1 L: 2 D: 0", "1 (2 of 3 games)"),
        ] {
            let mut stats = MatchStatistics::default();
            if pairs == 1 {
                play_pair(
                    &mut stats,
                    (MatchWinner::Engine2, -4),
                    (MatchWinner::Engine1, 10),
                );
            }
            stats.add_game(MatchWinner::Engine2, -12, String::new(), true);
            let result = stats.update_sprt(&mut Sprt::new(config));
            let mut output = Vec::new();
            stats
                .write_final_results(&mut output, "A", "B", Some((config, result)), false)
                .unwrap();
            let report = without_ansi(&String::from_utf8(output).unwrap());
            assert!(report.contains(counts), "{report}");
            assert!(
                report.contains(&format!(
                    "Complete pairs for Elo, score rate, LOS and SPRT: {sample}"
                )),
                "{report}"
            );
            assert!(report.contains("SPRT: LLR"), "{report}");
            if pairs == 1 {
                assert!(report.contains("Score rate: 50.0%"), "{report}");
                assert!(report.contains("Disc diff: -6 (-2.00/game)"), "{report}");
            } else {
                assert!(!report.contains("Score rate:"), "{report}");
            }
        }
    }

    #[test]
    fn final_report_preserves_result_units_and_random_seed() {
        for (case, has_games, seed) in [
            ("completed", true, Some(20261004_u64)),
            ("partial", true, Some(20261004)),
            ("partial_after_pair", true, Some(20261004)),
            ("empty", false, Some(20261004)),
            ("ordinary", true, None),
            ("ordinary_draws", true, None),
            ("synchro_draws", true, Some(20261004)),
        ] {
            let ordinary = matches!(case, "ordinary" | "ordinary_draws");
            let mut statistics = MatchStatistics {
                random_seed: seed,
                synchro: !ordinary,
                ..MatchStatistics::default()
            };
            match case {
                "empty" => {}
                "partial" => statistics.add_game(MatchWinner::Engine1, 20, String::new(), true),
                "ordinary_draws" | "synchro_draws" => play_pair(
                    &mut statistics,
                    (MatchWinner::Draw, 0),
                    (MatchWinner::Draw, 0),
                ),
                _ => play_pair(
                    &mut statistics,
                    (MatchWinner::Engine1, 20),
                    (MatchWinner::Engine2, -2),
                ),
            }
            if case == "partial_after_pair" {
                statistics.add_game(MatchWinner::Engine2, -64, String::new(), true);
            }
            let mut output = Vec::new();
            statistics
                .write_final_results(&mut output, "engine1", "engine2", None, false)
                .unwrap();
            let report = without_ansi(&String::from_utf8(output).unwrap());
            if let Some(seed) = seed {
                assert!(
                    report.contains(&format!("GGS random openings seed {seed}")),
                    "{report}"
                );
            } else {
                assert!(!report.contains("GGS random openings seed"), "{report}");
            }
            assert_eq!(
                report.contains("No games played yet."),
                !has_games,
                "{report}"
            );
            assert_eq!(report.contains("Games:"), ordinary, "{report}");
            assert_eq!(report.contains("Ptnml(0-2):"), ordinary, "{report}");
            if case == "completed" || case == "partial_after_pair" {
                assert!(
                    report.contains("GGS synchro matches: 1 W: 1 L: 0 D: 0"),
                    "{report}"
                );
                assert!(report.contains("Elo (per match):"), "{report}");
                assert!(
                    report.contains("GGS average rating score: 0.935484"),
                    "{report}"
                );
            }
            match case {
                "ordinary_draws" => {
                    assert!(report.contains("Games: 2 W: 0 L: 0 D: 2"), "{report}");
                    assert!(report.contains("Score rate: 50.0%"), "{report}");
                    assert!(!report.contains("Win rate"), "{report}");
                }
                "synchro_draws" => {
                    assert!(
                        report.contains("GGS synchro matches: 1 W: 0 L: 0 D: 1"),
                        "{report}"
                    );
                    assert!(report.contains("Score rate (per match): 50.0%"), "{report}");
                    assert!(!report.contains("Win rate"), "{report}");
                }
                "completed" => {
                    assert!(report.contains("Disc diff: +18 (+9.00/game)"), "{report}");
                }
                "partial_after_pair" => {
                    assert!(report.contains("Disc diff: -46 (-15.33/game)"), "{report}");
                }
                "partial" => {
                    assert!(
                        report.contains("GGS synchro matches: 0 W: 0 L: 0 D: 0"),
                        "{report}"
                    );
                    assert!(!report.contains("Elo"), "{report}");
                    assert!(report.contains("Disc diff: +20 (+20.00/game)"), "{report}");
                }
                _ => {}
            }
        }
    }

    fn without_ansi(text: &str) -> String {
        let mut plain = String::new();
        let mut chars = text.chars();
        while let Some(character) = chars.next() {
            if character == '\x1b' && chars.next() == Some('[') {
                for character in chars.by_ref() {
                    if ('@'..='~').contains(&character) {
                        break;
                    }
                }
            } else {
                plain.push(character);
            }
        }
        plain
    }

    #[test]
    fn final_report_clears_terminal_line_after_seed_only_with_games() {
        let mut statistics = MatchStatistics {
            random_seed: Some(20261004),
            ..MatchStatistics::default()
        };
        for has_games in [false, true] {
            if has_games {
                statistics.add_game(MatchWinner::Draw, 0, String::new(), true);
            }
            for is_terminal in [false, true] {
                let mut output = Vec::new();
                statistics
                    .write_final_results(&mut output, "engine1", "engine2", None, is_terminal)
                    .unwrap();
                let report = String::from_utf8(output).unwrap();
                assert_eq!(
                    report.contains("\r\x1B[2K\n"),
                    has_games && is_terminal,
                    "{report}"
                );
                if has_games && is_terminal {
                    assert!(
                        report.starts_with("GGS random openings seed 20261004\n\r\x1B[2K\n"),
                        "{report}"
                    );
                    assert_eq!(report.matches("\r\x1B[2K\n").count(), 1, "{report}");
                    assert!(
                        without_ansi(&report).starts_with(&format!(
                            "GGS random openings seed 20261004\n\r\n{}\n",
                            "═".repeat(80)
                        )),
                        "{report}"
                    );
                } else if !has_games {
                    assert_eq!(
                        without_ansi(&report),
                        "GGS random openings seed 20261004\nNo games played yet.\n"
                    );
                }
            }
        }
    }

    #[test]
    fn final_report_renders_sprt_summary_and_verdict() {
        let config = SprtConfig {
            elo0: -10.0,
            elo1: 10.0,
            alpha: 0.05,
            beta: 0.05,
        };
        let mut statistics = MatchStatistics::default();
        play_pair(
            &mut statistics,
            (MatchWinner::Draw, 0),
            (MatchWinner::Draw, 0),
        );
        for (status, llr, expected_summary, expected_verdict) in [
            (
                SprtStatus::AcceptH0,
                -3.0,
                "SPRT: LLR -3.00 (-2.94, 2.94) [-10.00, 10.00] α=0.05 β=0.05",
                "Verdict: H0 accepted — hypothesis: Engine A - Engine B Elo = -10.00",
            ),
            (
                SprtStatus::AcceptH1,
                3.0,
                "SPRT: LLR 3.00 (-2.94, 2.94) [-10.00, 10.00] α=0.05 β=0.05",
                "Verdict: H1 accepted — hypothesis: Engine A - Engine B Elo = +10.00",
            ),
            (
                SprtStatus::Continue,
                0.0,
                "SPRT: LLR 0.00 (-2.94, 2.94) [-10.00, 10.00] α=0.05 β=0.05",
                "Verdict: Inconclusive — LLR did not reach either bound",
            ),
        ] {
            let (lower, upper) = config.bounds();
            let result = SprtResult {
                llr,
                lower,
                upper,
                adjusted_lower: -2.91,
                adjusted_upper: 2.87,
                status,
            };
            let mut output = Vec::new();
            statistics
                .write_final_results(
                    &mut output,
                    "Engine A",
                    "Engine B",
                    Some((config, result)),
                    false,
                )
                .unwrap();
            let report = without_ansi(&String::from_utf8(output).unwrap());
            assert!(
                report.contains(&format!(
                    "\n{expected_summary}\nSPRT bounds: adjusted (-2.91, 2.87)\n{expected_verdict}\n\n{}\n",
                    "═".repeat(80)
                )),
                "{report}"
            );
        }
    }

    fn play_pair(
        stats: &mut MatchStatistics,
        first: (MatchWinner, i32),
        second: (MatchWinner, i32),
    ) {
        stats.add_game(first.0, first.1, String::new(), true);
        stats.add_game(second.0, second.1, String::new(), false);
        stats.add_pair(first, second, String::new());
    }

    #[test]
    fn synchro_counts_one_outcome_from_the_combined_disc_margin() {
        use MatchWinner::{Draw, Engine1, Engine2};

        let mut stats = MatchStatistics {
            synchro: true,
            ..MatchStatistics::default()
        };
        for (first_winner, first, second_winner, second, expected) in [
            (Engine1, 20, Engine2, -2, Engine1),
            (Engine1, 2, Engine2, -20, Engine2),
            (Engine1, 20, Engine2, -20, Draw),
            (Engine1, 20, Engine1, 2, Engine1),
            (Engine2, -20, Engine2, -2, Engine2),
            (Draw, 0, Draw, 0, Draw),
        ] {
            let results = stats.total_results();
            play_pair(&mut stats, (first_winner, first), (second_winner, second));
            assert_eq!(stats.total_results(), results + 1);
            let history = stats.recent_results.last().unwrap();
            assert_eq!(history.winner, expected);
            assert_eq!(history.score, first + second);
            assert_eq!(history.engine1_color, None);
        }
        assert_eq!(stats.total_games(), 12);
        assert_eq!(
            (stats.engine1_wins, stats.engine2_wins, stats.draws),
            (2, 2, 2)
        );
        assert_eq!(stats.paired_frequencies.total_pairs(), 0);
    }

    #[test]
    fn ordinary_mode_keeps_game_outcomes_and_pentanomial_pairs() {
        let mut stats = MatchStatistics::default();
        play_pair(
            &mut stats,
            (MatchWinner::Engine1, 20),
            (MatchWinner::Engine2, -2),
        );
        assert_eq!(
            (stats.engine1_wins, stats.engine2_wins, stats.draws),
            (1, 1, 0)
        );
        assert_eq!(stats.total_games(), 2);
        assert_eq!(stats.total_score, 18);
        assert_eq!(stats.paired_frequencies.wl, 1);
        assert_eq!(stats.recent_results.len(), 2);
        assert_eq!(
            stats.recent_results[0].engine1_color,
            Some(PlayerColor::Black)
        );
        assert_eq!(
            stats.recent_results[1].engine1_color,
            Some(PlayerColor::White)
        );
    }

    #[test]
    fn synchro_sprt_uses_match_outcomes_and_ignores_unfinished_pairs() {
        let config = SprtConfig {
            elo0: -10.0,
            elo1: 10.0,
            alpha: 0.05,
            beta: 0.05,
        };
        let mut stats = MatchStatistics {
            synchro: true,
            ..MatchStatistics::default()
        };
        let mut sprt = Sprt::new(config);
        let mut reference = Sprt::new(config);
        let mut previous = stats.update_sprt(&mut sprt);
        for pair in 1..=100 {
            stats.add_game(MatchWinner::Engine1, 20, String::new(), true);
            let partial = stats.update_sprt(&mut sprt);
            assert_eq!(partial.llr, previous.llr);
            assert_eq!(partial.status, previous.status);
            stats.add_game(MatchWinner::Engine2, -2, String::new(), false);
            stats.add_pair(
                (MatchWinner::Engine1, 20),
                (MatchWinner::Engine2, -2),
                String::new(),
            );
            let actual = stats.update_sprt(&mut sprt);
            let expected = reference.update_trinomial(pair, 0, 0);
            assert_eq!(actual.llr, expected.llr);
            assert_eq!(actual.status, expected.status);
            if actual.status == SprtStatus::AcceptH1 {
                return;
            }
            previous = actual;
        }
        panic!("positive synchro margins must eventually accept H1");
    }

    #[test]
    fn synchro_elo_and_uncertainty_count_each_match_once() {
        let stats = calculate_trinomial_stats(40, 20, 40);
        let mean: f64 = 0.6;
        let variance: f64 = 0.14;
        let expected_ci = 1.96 * 400.0 / std::f64::consts::LN_10 * (variance / 100.0).sqrt()
            / (mean * (1.0 - mean));
        assert!((stats.elo_diff - 70.4365).abs() < 0.01);
        assert!((stats.confidence_interval.unwrap() - expected_ci).abs() < 1e-10);
    }

    #[test]
    fn add_pair_updates_pentanomial_frequencies() {
        let mut frequencies = PentanomialFrequencies::default();
        frequencies.add_pair(MatchWinner::Engine2, MatchWinner::Engine2);
        frequencies.add_pair(MatchWinner::Engine2, MatchWinner::Draw);
        frequencies.add_pair(MatchWinner::Draw, MatchWinner::Draw);
        frequencies.add_pair(MatchWinner::Engine1, MatchWinner::Engine2);
        frequencies.add_pair(MatchWinner::Engine1, MatchWinner::Draw);
        frequencies.add_pair(MatchWinner::Engine1, MatchWinner::Engine1);

        assert_eq!(
            frequencies,
            PentanomialFrequencies {
                ll: 1,
                ld: 1,
                dd: 1,
                wl: 1,
                wd: 1,
                ww: 1,
            }
        );
    }

    #[test]
    fn sprt_verdict_names_the_configured_hypothesis() {
        let positive = SprtConfig {
            elo0: 10.0,
            elo1: 20.0,
            alpha: 0.05,
            beta: 0.05,
        };
        let negative = SprtConfig {
            elo0: -20.0,
            elo1: -10.0,
            alpha: 0.05,
            beta: 0.05,
        };
        let one_sided = SprtConfig {
            elo0: 0.0,
            elo1: 10.0,
            alpha: 0.05,
            beta: 0.05,
        };

        assert_eq!(
            sprt_verdict("Engine A", "Engine B", &positive, SprtStatus::AcceptH0),
            "H0 accepted — hypothesis: Engine A - Engine B Elo = +10.00"
        );
        assert_eq!(
            sprt_verdict("Engine A", "Engine B", &negative, SprtStatus::AcceptH1),
            "H1 accepted — hypothesis: Engine A - Engine B Elo = -10.00"
        );
        assert_eq!(
            sprt_verdict("Engine A", "Engine B", &one_sided, SprtStatus::AcceptH0),
            "H0 accepted — hypothesis: Engine A - Engine B Elo = +0.00"
        );
    }

    #[test]
    fn equal_pair_scores_do_not_estimate_uncertainty() {
        for (dd, wl) in [(50, 0), (3, 7)] {
            let stats = calculate_pentanomial_stats(&PentanomialFrequencies {
                dd,
                wl,
                ..PentanomialFrequencies::default()
            })
            .unwrap();
            assert_eq!(stats.elo_diff, 0.0);
            assert_eq!(stats.confidence_interval, None);
            assert_eq!(stats.calculate_los(), None);
        }
    }

    #[test]
    fn decisive_pairs_have_infinite_elo_without_los() {
        let all_wins = calculate_pentanomial_stats(&PentanomialFrequencies {
            ww: 50,
            ..PentanomialFrequencies::default()
        })
        .unwrap();
        let all_losses = calculate_pentanomial_stats(&PentanomialFrequencies {
            ll: 50,
            ..PentanomialFrequencies::default()
        })
        .unwrap();

        assert!(all_wins.elo_diff.is_infinite() && all_wins.elo_diff > 0.0);
        assert_eq!(all_wins.calculate_los(), None);
        assert!(all_losses.elo_diff.is_infinite() && all_losses.elo_diff < 0.0);
        assert_eq!(all_losses.calculate_los(), None);
    }

    #[test]
    fn symmetric_decisive_and_draw_pairs_are_even() {
        let frequencies = PentanomialFrequencies {
            ww: 30,
            dd: 40,
            ll: 30,
            ..PentanomialFrequencies::default()
        };
        let stats = calculate_pentanomial_stats(&frequencies).unwrap();

        assert_eq!(stats.elo_diff, 0.0);
        assert!((stats.calculate_los().unwrap() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn asymmetric_pairs_match_hand_computed_elo() {
        let frequencies = PentanomialFrequencies {
            ww: 40,
            dd: 40,
            ll: 20,
            ..PentanomialFrequencies::default()
        };
        let stats = calculate_pentanomial_stats(&frequencies).unwrap();

        assert!((stats.elo_diff - 70.4365).abs() < 0.01);
        assert!(stats.calculate_los().unwrap() > 0.99);
    }

    #[test]
    fn erf_matches_known_values() {
        assert!(erf(0.0).abs() < 1e-6);
        assert!((erf(1.0) - 0.8427).abs() < 1e-3);
    }
}
