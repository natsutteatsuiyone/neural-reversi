use colored::Colorize;
use num_format::{Locale, ToFormattedString};
use reversi_core::{
    board::Board, player_color::PlayerColor, probcut::Selectivity, search::Depth, square::Square,
};

use crate::{
    args::Args,
    runner::{IterationData, TestResult},
    stats::{
        MoveAccuracy, SCORE_TOLERANCE_ACCEPTABLE, SCORE_TOLERANCE_GOOD, SCORE_TOLERANCE_PERFECT,
        SearchStats, mae_rmse, nodes_per_second, rounded_score,
    },
    test_case::TestCase,
};

/// Performance thresholds for color coding
const PERFORMANCE_EXCELLENT: f64 = 80.0;
const PERFORMANCE_GOOD: f64 = 60.0;

/// Format a ratio as "XX.X% (n/total)", or "N/A" when total is zero
fn format_ratio(count: usize, total: usize) -> String {
    if total > 0 {
        format!(
            "{:.1}% ({}/{})",
            (count as f64 / total as f64) * 100.0,
            count,
            total
        )
    } else {
        "N/A".to_string()
    }
}

impl SearchStats {
    fn print_levels(&self, solve_reference: bool) {
        if solve_reference {
            println!("\n### Endgame Levels (vs exact solve):");
            println!(
                "- Incomplete exact solves: {}/{}",
                self.incomplete_exact_solves(),
                self.total_count
            );
            println!();
        } else if !self.levels.is_empty() {
            println!("\n### Endgame Levels:");
        }
        if self.levels.is_empty() {
            return;
        }
        println!(
            "| level | cases | exact | MAE | W/D/L flips | best move | move loss | nodes | time |"
        );
        println!(
            "| ----- | ----: | ----: | --: | ----------: | --------: | --------: | ----: | ---: |"
        );
        for (probability, level) in &self.levels {
            let (best_move, move_loss) = if level.moves_judged > 0 {
                (
                    format_ratio(level.optimal_moves, level.moves_judged),
                    format!("{:.3}", level.move_loss_sum / level.moves_judged as f64),
                )
            } else {
                ("-".to_string(), "-".to_string())
            };
            println!(
                "| {probability}% | {} | {} | {:.3} | {} | {best_move} | {move_loss} | {} | {:.4}s |",
                level.cases,
                format_ratio(level.exact, level.cases),
                level.abs_error_sum / level.cases as f64,
                level.wdl_flips,
                level.nodes.to_formatted_string(&Locale::en),
                level.time.as_secs_f64(),
            );
        }
    }

    /// Print formatted statistics summary with color coding
    pub(crate) fn print(&self, args: &Args) {
        if self.total_count == 0 {
            println!("\n### No test cases were run");
            return;
        }

        let (mae, rmse) = self.calculate_statistics();
        let nps = nodes_per_second(self.total_nodes, self.total_time);
        let move_count = self.move_count();

        let stats = [
            (
                "Total time",
                format!("{:.4}s", self.total_time.as_secs_f64()),
            ),
            (
                "Total nodes",
                self.total_nodes.to_formatted_string(&Locale::en),
            ),
            ("NPS", nps.to_formatted_string(&Locale::en)),
            ("Best move", format_ratio(self.best_move_count, move_count)),
            ("Top 2 move", format_ratio(self.top2_move_count, move_count)),
            ("Top 3 move", format_ratio(self.top3_move_count, move_count)),
            (
                "Score ±3",
                format_ratio(self.perfect_score_count, self.total_count),
            ),
            (
                "Score ±6",
                format_ratio(self.good_score_count, self.total_count),
            ),
            (
                "Score ±9",
                format_ratio(self.acceptable_score_count, self.total_count),
            ),
            ("MAE", format!("{mae:.2}")),
            ("RMSE", format!("{rmse:.2}")),
        ];

        let max_label_len = stats
            .iter()
            .map(|(label, _)| label.len())
            .max()
            .unwrap_or(0);

        if args.solve_reference {
            println!("\n### Statistics (vs OBF):");
        } else {
            println!("\n### Statistics:");
        }
        for (label, value) in stats {
            let formatted_value = match label {
                "Best move" | "Top 2 move" | "Top 3 move" | "Score ±3" | "Score ±6"
                | "Score ±9" => Self::colorize_percentage(&value),
                _ => value.normal(),
            };
            println!("- {label:<max_label_len$}: {formatted_value}");
        }

        self.print_levels(args.solve_reference);

        if args.verbose {
            let c = &self.total_counters;
            let counter_stats = [
                (
                    "TT hit rate",
                    format_rate_with_counts(c.tt_hits, c.tt_probes),
                ),
                (
                    "TT penalize",
                    format_rate_with_counts(c.tt_penalizes, c.tt_probes),
                ),
                (
                    "ProbCut rate",
                    format_rate_with_counts(c.probcut_cuts, c.probcut_attempts),
                ),
                (
                    "TT ProbCut",
                    format_rate_with_counts(c.tt_probcut_cuts, c.tt_probcut_attempts),
                ),
                (
                    "ETC rate",
                    format_rate_with_counts(c.etc_cuts, c.etc_attempts),
                ),
                (
                    "Stability cuts",
                    c.stability_cuts.to_formatted_string(&Locale::en),
                ),
            ];
            println!("\n### Search Counters:");
            for (label, value) in counter_stats {
                println!("- {label:<14}: {value}");
            }
        }

        let mpv_count = self.mpv_score_differences.len();
        if args.multipv {
            let move_mae = if mpv_count > 0 {
                format!("{:.2}", mae_rmse(&self.mpv_score_differences).0)
            } else {
                "N/A".to_string()
            };
            let mpv_stats = [
                (
                    "Positions completed",
                    format!("{}/{}", self.mpv_completed_cases, move_count),
                ),
                ("Moves compared", mpv_count.to_formatted_string(&Locale::en)),
                ("Move MAE", move_mae),
                ("Move ±3", format_ratio(self.mpv_perfect_count, mpv_count)),
                ("Move ±6", format_ratio(self.mpv_good_count, mpv_count)),
                (
                    "Move ±9",
                    format_ratio(self.mpv_acceptable_count, mpv_count),
                ),
            ];
            let max_label_len = mpv_stats
                .iter()
                .map(|(label, _)| label.len())
                .max()
                .unwrap_or(0);
            println!("\n### Multi-PV Statistics:");
            for (label, value) in mpv_stats {
                let formatted_value = match label {
                    "Move ±3" | "Move ±6" | "Move ±9" => Self::colorize_percentage(&value),
                    _ => value.normal(),
                };
                println!("- {label:<max_label_len$}: {formatted_value}");
            }
        }
    }

    /// Apply color coding to percentage values
    fn colorize_percentage(value: &str) -> colored::ColoredString {
        if let Some(percentage_str) = value.split('%').next()
            && let Ok(percentage) = percentage_str.parse::<f64>()
        {
            if percentage >= PERFORMANCE_EXCELLENT {
                return value.bright_green();
            } else if percentage >= PERFORMANCE_GOOD {
                return value.bright_yellow();
            } else {
                return value.bright_red();
            }
        }
        value.normal()
    }
}

/// Print the table header for test results
pub(crate) fn print_header(num_width: usize) {
    println!(
        "| {:^num_width$} | {:^6} | {:^9} | {:^15} | {:^13} | {:^8} | {:^6} | {:<32} |",
        "#", "Depth", "Time(s)", "Nodes", "NPS", "Line", "Score", "Expected"
    );
    let dashes = "-".repeat(num_width);
    println!(
        "|{dashes}-:|-------:|----------:|----------------:|--------------:|:---------|-------:|:---------------------------------|"
    );
}

/// Format depth information including the selectivity unless exact
fn format_depth(depth: Depth, selectivity: Selectivity) -> String {
    if selectivity == Selectivity::None {
        format!("{depth}")
    } else {
        format!("{depth}@{selectivity}")
    }
}

/// Format principal variation line (top 3 moves)
fn format_pv_line(pv_line: &[Square], max_moves: usize) -> String {
    pv_line
        .iter()
        .take(max_moves)
        .map(|sq| format!("{sq:?}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Apply color coding to score based on accuracy
fn colorize_score(score: f32, difference: f32) -> colored::ColoredString {
    let score_str = format!("{:.1}", rounded_score(score));
    if difference <= SCORE_TOLERANCE_PERFECT {
        score_str.bright_green()
    } else if difference <= SCORE_TOLERANCE_GOOD {
        score_str.bright_yellow()
    } else if difference <= SCORE_TOLERANCE_ACCEPTABLE {
        score_str.bright_cyan()
    } else {
        score_str.bright_red()
    }
}

/// Apply color coding to move based on accuracy
fn colorize_move(move_str: String, accuracy: MoveAccuracy) -> colored::ColoredString {
    match accuracy {
        MoveAccuracy::Pass => move_str.normal(),
        MoveAccuracy::Best => move_str.bright_green(),
        MoveAccuracy::SecondBest => move_str.bright_yellow(),
        MoveAccuracy::ThirdBest => move_str.bright_cyan(),
        MoveAccuracy::Other => move_str.bright_red(),
    }
}

/// Compute common display metrics from a test result.
fn compute_result_metrics(
    test_case: &TestCase,
    result: &TestResult,
) -> (f64, u64, colored::ColoredString, colored::ColoredString) {
    let elapsed_secs = result.elapsed.as_secs_f64();
    let nps = nodes_per_second(result.nodes, result.elapsed);
    let pv_line_str = if test_case.is_pass() {
        "PS".to_string()
    } else {
        format_pv_line(&result.pv_line, 3)
    };
    let pv_colored = colorize_move(pv_line_str, result.move_accuracy);
    let score_colored = colorize_score(result.score, result.score_difference);
    (elapsed_secs, nps, pv_colored, score_colored)
}

/// Print a single test result row
pub(crate) fn print_test_result(test_case: &TestCase, result: &TestResult, num_width: usize) {
    let (elapsed_secs, nps, pv_line_colored, score_colored) =
        compute_result_metrics(test_case, result);
    let nodes_formatted = result.nodes.to_formatted_string(&Locale::en);
    let nps_formatted = nps.to_formatted_string(&Locale::en);
    let depth_str = format_depth(result.depth, result.selectivity);
    let expected = format!(
        "{:>3} : {}",
        test_case.expected_score(),
        test_case.expected_moves_str()
    );

    println!(
        "| {:>num_width$} | {:^6} | {:>9.4} | {:>15} | {:>13} | {:<8} | {:>6} | {:<32} |",
        test_case.line_number,
        depth_str,
        elapsed_secs,
        nodes_formatted,
        nps_formatted,
        pv_line_colored,
        score_colored,
        expected
    );
}

/// Format a rate as "X.Y%" or "-" if the denominator is zero.
fn format_rate(numerator: u64, denominator: u64) -> String {
    if denominator > 0 {
        format!("{:.1}%", numerator as f64 / denominator as f64 * 100.0)
    } else {
        "-".to_string()
    }
}

/// Format a rate as "X.Y% (num/denom)" with thousand-separated counts, or "-" if zero.
fn format_rate_with_counts(numerator: u64, denominator: u64) -> String {
    if denominator > 0 {
        format!(
            "{} ({}/{})",
            format_rate(numerator, denominator),
            numerator.to_formatted_string(&Locale::en),
            denominator.to_formatted_string(&Locale::en),
        )
    } else {
        "-".to_string()
    }
}

/// A pre-formatted row for the verbose markdown iteration table.
struct IterationRow {
    depth: String,
    score: String,
    best: String,
    nodes: String,
    time: String,
    tt_rate: String,
    pc_rate: String,
    etc_rate: String,
    stab: String,
}

impl IterationRow {
    /// Format this row as a markdown table row with the given column widths.
    fn format(&self, w: &ColWidths) -> String {
        format!(
            "| {:<dw$} | {:>scw$} | {:>bw$} | {:>nw$} | {:>tiw$} | {:>tw$} | {:>pw$} | {:>ew$} | {:>sw$} |",
            self.depth,
            self.score,
            self.best,
            self.nodes,
            self.time,
            self.tt_rate,
            self.pc_rate,
            self.etc_rate,
            self.stab,
            dw = w.depth,
            scw = w.score,
            bw = w.best,
            nw = w.nodes,
            tiw = w.time,
            tw = w.tt_rate,
            pw = w.pc_rate,
            ew = w.etc_rate,
            sw = w.stab,
        )
    }
}

/// Column widths for the markdown iteration table.
struct ColWidths {
    depth: usize,
    score: usize,
    best: usize,
    nodes: usize,
    time: usize,
    tt_rate: usize,
    pc_rate: usize,
    etc_rate: usize,
    stab: usize,
}

impl ColWidths {
    fn compute(header: &IterationRow, rows: &[IterationRow], total: &IterationRow) -> Self {
        let max_of = |f: fn(&IterationRow) -> usize| -> usize {
            rows.iter()
                .map(f)
                .max()
                .unwrap_or(0)
                .max(f(total))
                .max(f(header))
        };
        ColWidths {
            depth: max_of(|r| r.depth.len()),
            score: max_of(|r| r.score.len()),
            best: max_of(|r| r.best.len()),
            nodes: max_of(|r| r.nodes.len()),
            time: max_of(|r| r.time.len()),
            tt_rate: max_of(|r| r.tt_rate.len()),
            pc_rate: max_of(|r| r.pc_rate.len()),
            etc_rate: max_of(|r| r.etc_rate.len()),
            stab: max_of(|r| r.stab.len()),
        }
    }

    /// Format the markdown separator row.
    fn separator(&self) -> String {
        let sep = |w: usize| format!("{:-<w$}:", "", w = w - 1);
        format!(
            "| {:-<dw$} | {} | {} | {} | {} | {} | {} | {} | {} |",
            "",
            sep(self.score),
            sep(self.best),
            sep(self.nodes),
            sep(self.time),
            sep(self.tt_rate),
            sep(self.pc_rate),
            sep(self.etc_rate),
            sep(self.stab),
            dw = self.depth,
        )
    }
}

/// Print verbose iteration progress for a test case as a markdown table.
///
/// Each row shows per-iteration deltas (not cumulative totals).
/// A final "total" row shows cumulative values for the entire search.
fn print_verbose_iterations(iterations: &[IterationData], result: &TestResult) {
    let rows: Vec<IterationRow> = iterations
        .iter()
        .map(|iter| {
            let counters = &iter.counters;
            let depth = format_depth(iter.depth, iter.selectivity);
            IterationRow {
                depth,
                score: format!("{:>+.1}", iter.score.to_disc_diff_f32()),
                best: format!("{:?}", iter.best_move),
                nodes: iter.nodes.to_formatted_string(&Locale::en),
                time: format!("{:.4}s", iter.elapsed.as_secs_f64()),
                tt_rate: format_rate(counters.tt_hits, counters.tt_probes),
                pc_rate: format_rate(counters.probcut_cuts, counters.probcut_attempts),
                etc_rate: format_rate(counters.etc_cuts, counters.etc_attempts),
                stab: counters.stability_cuts.to_formatted_string(&Locale::en),
            }
        })
        .collect();

    let total_row = IterationRow {
        depth: "total".to_string(),
        score: String::new(),
        best: String::new(),
        nodes: result.nodes.to_formatted_string(&Locale::en),
        time: format!("{:.4}s", result.elapsed.as_secs_f64()),
        tt_rate: format_rate(result.counters.tt_hits, result.counters.tt_probes),
        pc_rate: format_rate(
            result.counters.probcut_cuts,
            result.counters.probcut_attempts,
        ),
        etc_rate: format_rate(result.counters.etc_cuts, result.counters.etc_attempts),
        stab: result
            .counters
            .stability_cuts
            .to_formatted_string(&Locale::en),
    };

    let header = IterationRow {
        depth: "depth".into(),
        score: "score".into(),
        best: "best".into(),
        nodes: "nodes".into(),
        time: "time".into(),
        tt_rate: "TT%".into(),
        pc_rate: "ProbCut%".into(),
        etc_rate: "ETC%".into(),
        stab: "Stab".into(),
    };
    let w = ColWidths::compute(&header, &rows, &total_row);
    println!("{}", header.format(&w));
    println!("{}", w.separator());

    for row in &rows {
        println!("{}", row.format(&w));
    }

    println!("{}", total_row.format(&w));
}

/// Format a board with coordinates for verbose display.
fn format_board_with_coords(board: &Board, current_player: PlayerColor) -> String {
    let board_str = board.to_grid_string(current_player);
    let mut out = String::new();
    out.push_str("    A B C D E F G H\n");
    for (i, line) in board_str.lines().enumerate() {
        out.push_str(&format!("  {} ", i + 1));
        for (j, ch) in line.chars().enumerate() {
            if j > 0 {
                out.push(' ');
            }
            out.push(ch);
        }
        out.push('\n');
    }
    out
}

/// Print a verbose test case: header, board, iterations, result, expected.
pub(crate) fn print_verbose_test_case(
    test_case: &TestCase,
    result: &TestResult,
    iterations: &[IterationData],
) {
    println!("--- #{} ---", test_case.line_number);

    let board = test_case.board();
    print!(
        "{}",
        format_board_with_coords(&board, test_case.side_to_move())
    );

    print_verbose_iterations(iterations, result);

    let (elapsed_secs, nps, pv_colored, score_colored) = compute_result_metrics(test_case, result);

    let tt_fill = format!("{:.1}%", result.tt_fill * 100.0);

    let expect_moves = test_case.expected_moves_str();

    println!(
        "- score: {} (expected: {:>+.1})",
        score_colored,
        test_case.expected_score() as f32
    );
    println!("- move: {} (expected: {})", pv_colored, expect_moves);
    println!(
        "- nodes: {}  time: {:.4}s  NPS: {}",
        result.nodes.to_formatted_string(&Locale::en),
        elapsed_secs,
        nps.to_formatted_string(&Locale::en),
    );
    println!("- TT fill: {}", tt_fill);
    println!();
}

/// Print a per-case Multi-PV comparison table joining the engine's per-move
/// scores against the OBF-listed expected scores.
///
/// Moves that the OBF entry did not enumerate render their Expected and Δ
/// cells as `-` and are excluded from the aggregate statistics.
pub(crate) fn print_multipv_test_result(test_case: &TestCase, result: &TestResult) {
    if test_case.is_pass() {
        println!(
            "### #{} (PS, expected: {:+})",
            test_case.line_number,
            test_case.expected_score()
        );
        println!();
        return;
    }
    if result.pv_moves.is_empty() {
        println!(
            "### #{} (Multi-PV incomplete, expected: {:+})\n",
            test_case.line_number,
            test_case.expected_score()
        );
        return;
    }

    let best_diff = result.score_difference;
    let best_score_colored = colorize_score(result.score, best_diff);
    println!(
        "### #{} (searched: {}, expected: {:+}, Δ: {:.1})",
        test_case.line_number,
        best_score_colored,
        test_case.expected_score(),
        best_diff,
    );

    struct Row {
        move_str: String,
        searched_plain: String,
        searched_colored: colored::ColoredString,
        expected: String,
        delta: String,
    }

    let rows: Vec<Row> = result
        .pv_moves
        .iter()
        .map(|pv| {
            let move_str = format!("{:?}", pv.sq);
            let rounded = rounded_score(pv.score.to_disc_diff_f32());
            // Match `colorize_score`'s `{:.1}` format so plain length matches
            // the colored display width (ANSI escapes aside) used for padding.
            let searched_plain = format!("{rounded:.1}");
            let expected_score = test_case.expected_score_for_move(pv.sq);
            let (expected, delta, searched_colored) = match expected_score {
                Some(exp) => {
                    let diff = (rounded - exp as f32).abs();
                    (
                        format!("{exp:+}"),
                        format!("{diff:.1}"),
                        colorize_score(rounded, diff),
                    )
                }
                None => ("-".to_string(), "-".to_string(), searched_plain.normal()),
            };
            Row {
                move_str,
                searched_plain,
                searched_colored,
                expected,
                delta,
            }
        })
        .collect();

    let move_w = rows
        .iter()
        .map(|r| r.move_str.len())
        .max()
        .unwrap_or(0)
        .max("Move".len());
    let searched_w = rows
        .iter()
        .map(|r| r.searched_plain.len())
        .max()
        .unwrap_or(0)
        .max("Searched".len());
    let expected_w = rows
        .iter()
        .map(|r| r.expected.len())
        .max()
        .unwrap_or(0)
        .max("Expected".len());
    let delta_w = rows
        .iter()
        .map(|r| r.delta.len())
        .max()
        .unwrap_or(0)
        .max("Δ".chars().count());

    println!(
        "| {:<mw$} | {:>sw$} | {:>ew$} | {:>dw$} |",
        "Move",
        "Searched",
        "Expected",
        "Δ",
        mw = move_w,
        sw = searched_w,
        ew = expected_w,
        dw = delta_w,
    );
    println!(
        "|{:-<mw$}|{:->sw$}:|{:->ew$}:|{:->dw$}:|",
        "",
        "",
        "",
        "",
        mw = move_w + 2,
        sw = searched_w + 1,
        ew = expected_w + 1,
        dw = delta_w + 1,
    );
    // The colored cell embeds ANSI escapes so its char width differs from the
    // plain form. Pad using the plain width first, then swap in the colored
    // version for display.
    for row in &rows {
        let searched_pad = " ".repeat(searched_w.saturating_sub(row.searched_plain.len()));
        println!(
            "| {:<mw$} | {pad}{searched} | {:>ew$} | {:>dw$} |",
            row.move_str,
            row.expected,
            row.delta,
            mw = move_w,
            ew = expected_w,
            dw = delta_w,
            pad = searched_pad,
            searched = row.searched_colored,
        );
    }
    println!();
}
