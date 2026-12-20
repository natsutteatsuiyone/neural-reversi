use std::time::Duration;

use reversi_core::{
    probcut::Selectivity,
    score::{DiscScore, Score},
    search::{
        counters::SearchCounters,
        result::{PvMove, SearchResult},
    },
    square::Square,
};

use crate::{
    runner::{IterationData, TestResult},
    test_case::TestCase,
};

/// Score tolerance levels for evaluation
pub(crate) const SCORE_TOLERANCE_PERFECT: f32 = 3.0;
pub(crate) const SCORE_TOLERANCE_GOOD: f32 = 6.0;
pub(crate) const SCORE_TOLERANCE_ACCEPTABLE: f32 = 9.0;

/// Accuracy and cost of one endgame selectivity level, accumulated over test cases.
///
/// Nodes and time count only the work spent on this level.
#[derive(Default, Clone, Copy)]
pub(crate) struct LevelStats {
    pub(crate) cases: usize,
    pub(crate) exact: usize,
    pub(crate) wdl_flips: usize,
    pub(crate) abs_error_sum: f64,
    pub(crate) nodes: u64,
    pub(crate) time: Duration,
    pub(crate) moves_judged: usize,
    pub(crate) optimal_moves: usize,
    pub(crate) move_loss_sum: f64,
}

impl LevelStats {
    fn merge(&mut self, other: &LevelStats) {
        self.moves_judged += other.moves_judged;
        self.optimal_moves += other.optimal_moves;
        self.move_loss_sum += other.move_loss_sum;
        self.cases += other.cases;
        self.exact += other.exact;
        self.wdl_flips += other.wdl_flips;
        self.abs_error_sum += other.abs_error_sum;
        self.nodes += other.nodes;
        self.time += other.time;
    }
}

/// Move accuracy classification
#[derive(Debug, Clone, Copy)]
pub(crate) enum MoveAccuracy {
    Pass,
    Best,
    SecondBest,
    ThirdBest,
    Other,
}

/// Statistics collector for aggregating search results across all test cases
#[derive(Default)]
pub(crate) struct SearchStats {
    pub(crate) total_time: Duration,
    pub(crate) total_nodes: u64,
    pub(crate) total_count: usize,
    pass_count: usize,
    score_differences: Vec<f32>,
    pub(crate) best_move_count: usize,
    pub(crate) top2_move_count: usize,
    pub(crate) top3_move_count: usize,
    pub(crate) perfect_score_count: usize,
    pub(crate) good_score_count: usize,
    pub(crate) acceptable_score_count: usize,
    pub(crate) total_counters: SearchCounters,
    pub(crate) mpv_completed_cases: usize,
    pub(crate) mpv_score_differences: Vec<f32>,
    pub(crate) mpv_perfect_count: usize,
    pub(crate) mpv_good_count: usize,
    pub(crate) mpv_acceptable_count: usize,
    /// Endgame levels keyed by their probability percentage (100 = exact).
    pub(crate) levels: std::collections::BTreeMap<i32, LevelStats>,
}

/// Mean absolute error and root mean squared error of a slice of absolute
/// error samples. Returns `(0.0, 0.0)` for an empty slice.
pub(crate) fn mae_rmse(samples: &[f32]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let n = samples.len() as f64;
    let mae = samples.iter().map(|&d| d as f64).sum::<f64>() / n;
    let mse = samples
        .iter()
        .map(|&d| (d as f64) * (d as f64))
        .sum::<f64>()
        / n;
    (mae, mse.sqrt())
}

pub(crate) fn nodes_per_second(nodes: u64, elapsed: Duration) -> u64 {
    if elapsed.is_zero() {
        return 0;
    }
    (nodes as f64 / elapsed.as_secs_f64()).round() as u64
}

pub(crate) fn rounded_score(score: f32) -> f32 {
    (score * 10.0).round() / 10.0
}

impl SearchStats {
    /// Passes have a score but no move choice.
    pub(crate) fn move_count(&self) -> usize {
        self.total_count - self.pass_count
    }

    pub(crate) fn incomplete_exact_solves(&self) -> usize {
        let completed = self
            .levels
            .get(&Selectivity::None.probability())
            .map_or(0, |level| level.cases);
        self.total_count - completed
    }

    /// Update statistics with results from a single test case
    pub(crate) fn update(&mut self, result: &TestResult) {
        self.total_time += result.elapsed;
        self.total_nodes += result.nodes;
        self.total_count += 1;

        self.score_differences.push(result.score_difference);

        if result.score_difference <= SCORE_TOLERANCE_PERFECT {
            self.perfect_score_count += 1;
        }
        if result.score_difference <= SCORE_TOLERANCE_GOOD {
            self.good_score_count += 1;
        }
        if result.score_difference <= SCORE_TOLERANCE_ACCEPTABLE {
            self.acceptable_score_count += 1;
        }

        match result.move_accuracy {
            MoveAccuracy::Pass => self.pass_count += 1,
            MoveAccuracy::Best => {
                self.best_move_count += 1;
                self.top2_move_count += 1;
                self.top3_move_count += 1;
            }
            MoveAccuracy::SecondBest => {
                self.top2_move_count += 1;
                self.top3_move_count += 1;
            }
            MoveAccuracy::ThirdBest => {
                self.top3_move_count += 1;
            }
            MoveAccuracy::Other => {}
        }

        self.total_counters.merge(&result.counters);
    }

    /// Accumulate per-move error statistics against OBF-listed expected scores.
    pub(crate) fn update_multipv(&mut self, pv_moves: &[PvMove], test_case: &TestCase) {
        if test_case.is_pass() || pv_moves.is_empty() {
            return;
        }
        self.mpv_completed_cases += 1;
        for pv in pv_moves {
            let Some(expected) = test_case.expected_score_for_move(pv.sq) else {
                continue;
            };
            let rounded = rounded_score(pv.score.to_disc_diff_f32());
            let diff = (rounded - expected as f32).abs();
            self.mpv_score_differences.push(diff);
            if diff <= SCORE_TOLERANCE_PERFECT {
                self.mpv_perfect_count += 1;
            }
            if diff <= SCORE_TOLERANCE_GOOD {
                self.mpv_good_count += 1;
            }
            if diff <= SCORE_TOLERANCE_ACCEPTABLE {
                self.mpv_acceptable_count += 1;
            }
        }
    }

    /// Classify the move accuracy based on the search result
    pub(crate) fn classify_move(result: &SearchResult, test_case: &TestCase) -> MoveAccuracy {
        if test_case.is_pass() {
            return MoveAccuracy::Pass;
        }
        let Some(&first_pv) = result.pv_line().first() else {
            return MoveAccuracy::Other;
        };
        match test_case.rank_of(first_pv) {
            Some(0) => MoveAccuracy::Best,
            Some(1) => MoveAccuracy::SecondBest,
            Some(2) => MoveAccuracy::ThirdBest,
            _ => MoveAccuracy::Other,
        }
    }

    /// Calculate MAE and RMSE of score differences
    pub(crate) fn calculate_statistics(&self) -> (f64, f64) {
        mae_rmse(&self.score_differences)
    }

    /// Merge another SearchStats into this one
    pub(crate) fn merge(&mut self, other: &SearchStats) {
        self.total_time += other.total_time;
        self.total_nodes += other.total_nodes;
        self.total_count += other.total_count;
        self.pass_count += other.pass_count;
        self.score_differences.extend(&other.score_differences);
        self.best_move_count += other.best_move_count;
        self.top2_move_count += other.top2_move_count;
        self.top3_move_count += other.top3_move_count;
        self.perfect_score_count += other.perfect_score_count;
        self.good_score_count += other.good_score_count;
        self.acceptable_score_count += other.acceptable_score_count;
        self.total_counters.merge(&other.total_counters);
        self.mpv_completed_cases += other.mpv_completed_cases;
        self.mpv_score_differences
            .extend(&other.mpv_score_differences);
        self.mpv_perfect_count += other.mpv_perfect_count;
        self.mpv_good_count += other.mpv_good_count;
        self.mpv_acceptable_count += other.mpv_acceptable_count;
        for (&probability, level) in &other.levels {
            self.levels.entry(probability).or_default().merge(level);
        }
    }

    /// Accumulate per-level accuracy and cost. `move_values` holds the exact
    /// value of each chosen move, used for the move loss.
    ///
    /// Levels are judged against the OBF score, or, if given, `reference`
    /// (the run's own exact solve) for positions without exact scores.
    pub(crate) fn update_levels(
        &mut self,
        iterations: &[IterationData],
        test_case: &TestCase,
        move_values: &std::collections::HashMap<Square, Score>,
        reference: Option<&IterationData>,
    ) {
        let n_empties = test_case.board().empty_count();
        let orient = |score: Score| if test_case.is_pass() { -score } else { score };
        let expected = reference.map_or(
            Score::from_disc_diff(DiscScore::new(test_case.expected_score())),
            |exact| orient(exact.score),
        );
        for iter in iterations {
            if !iter.is_endgame || iter.depth != n_empties {
                continue;
            }
            let score = orient(iter.score);
            let error =
                (rounded_score(score.to_disc_diff_f32()) - expected.to_disc_diff_f32()).abs();
            let level = self
                .levels
                .entry(iter.selectivity.probability())
                .or_default();
            level.cases += 1;
            level.exact += usize::from(error < 0.05);
            level.wdl_flips += usize::from(score.cmp(&Score::ZERO) != expected.cmp(&Score::ZERO));
            level.abs_error_sum += error as f64;
            level.nodes += iter.nodes;
            level.time += iter.elapsed;
            if let Some(&value) = move_values.get(&iter.best_move) {
                let loss = (expected - value).max(Score::ZERO).to_disc_diff_f32();
                level.moves_judged += 1;
                level.optimal_moves += usize::from(loss < 0.05);
                level.move_loss_sum += loss as f64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use reversi_core::obf::ObfPosition;

    use super::*;

    fn result(move_accuracy: MoveAccuracy) -> TestResult {
        TestResult {
            elapsed: Duration::from_micros(40),
            nodes: 4,
            score: 0.0,
            depth: 1,
            selectivity: Selectivity::None,
            pv_line: vec![],
            score_difference: 0.0,
            move_accuracy,
            counters: SearchCounters::default(),
            tt_fill: 0.0,
            pv_moves: vec![],
        }
    }

    #[test]
    fn short_searches_retain_unrounded_time() {
        let mut stats = SearchStats::default();
        stats.update(&result(MoveAccuracy::Best));
        stats.update(&result(MoveAccuracy::Other));
        assert_eq!(stats.total_time, Duration::from_micros(80));
        assert_eq!(
            nodes_per_second(stats.total_nodes, stats.total_time),
            100_000
        );
        assert_eq!(nodes_per_second(4, Duration::ZERO), 0);
    }

    #[test]
    fn incomplete_exact_solves_include_cases_without_endgame_iterations() {
        let mut overall = SearchStats::default();
        overall.update(&result(MoveAccuracy::Best));
        assert_eq!(overall.incomplete_exact_solves(), 1);
        let mut section = SearchStats::default();
        section.update(&result(MoveAccuracy::Best));
        section.levels.entry(100).or_default().cases = 1;
        overall.merge(&section);
        assert_eq!(overall.incomplete_exact_solves(), 1);
    }

    #[test]
    fn multipv_coverage_counts_incomplete_cases_and_excludes_passes_across_sections() {
        let position = "-OXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX";
        let case = |labels: &str| {
            let obf = ObfPosition::parse(&format!("{position} {labels}"))
                .unwrap()
                .unwrap();
            TestCase::new(1, obf).unwrap()
        };
        let playable = case("X; A1:+64;");
        let pass = case("O; PS:-64;");
        let moves = [PvMove {
            sq: Square::A1,
            score: Score::from_disc_diff(DiscScore::new(64)),
            pv_line: vec![Square::A1],
        }];

        let mut overall = SearchStats::default();
        overall.update(&result(MoveAccuracy::Other));
        overall.update_multipv(&[], &playable);
        let mut section = SearchStats::default();
        section.update(&result(MoveAccuracy::Best));
        section.update_multipv(&moves, &playable);
        section.update(&result(MoveAccuracy::Pass));
        section.update_multipv(&moves, &pass);
        overall.merge(&section);

        assert_eq!(overall.mpv_completed_cases, 1);
        assert_eq!(overall.total_count, 3);
        assert_eq!(overall.move_count(), 2);
        assert_eq!(overall.best_move_count, 1);
        assert_eq!(overall.top2_move_count, 1);
        assert_eq!(overall.top3_move_count, 1);
        assert_eq!(overall.perfect_score_count, 3);
        assert_eq!(overall.mpv_score_differences, [0.0]);
    }
}
