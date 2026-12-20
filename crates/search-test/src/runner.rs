use std::sync::{Arc, Mutex};
use std::time::Instant;

use reversi_core::{
    board::Board,
    engine::{Engine, GameId},
    level::Level,
    probcut::Selectivity,
    score::{DiscScore, Score},
    search::{
        Depth, SearchConstraint, SearchProgress, SearchRunOptions, counters::SearchCounters,
        result::PvMove,
    },
    square::Square,
};

use crate::{
    args::Args,
    baseline::Baseline,
    report::{print_header, print_multipv_test_result, print_test_result, print_verbose_test_case},
    stats::{MoveAccuracy, SearchStats, rounded_score},
    test_case::{ProblemSet, TestCase},
};

/// Completed iteration with its own counters and wall time.
#[derive(Debug)]
pub(crate) struct IterationData {
    pub(crate) depth: Depth,
    pub(crate) score: Score,
    pub(crate) best_move: Square,
    pub(crate) selectivity: Selectivity,
    pub(crate) nodes: u64,
    pub(crate) counters: SearchCounters,
    pub(crate) is_endgame: bool,
    pub(crate) elapsed: std::time::Duration,
}

struct IterationLog {
    iterations: Vec<IterationData>,
    last_report: (Instant, SearchCounters),
    last_nodes: u64,
}

impl IterationLog {
    fn record(&mut self, progress: SearchProgress, now: Instant) {
        let Some(best_move) = progress.best_move else {
            return;
        };
        let counters = progress.counters;
        let (start, baseline) = progress.endgame_start.as_ref().unwrap_or(&self.last_report);
        let delta = counters.delta_since(baseline);
        let nodes = if progress.is_endgame {
            delta.n_nodes
        } else {
            progress.nodes.saturating_sub(self.last_nodes)
        };
        self.iterations.push(IterationData {
            depth: progress.depth,
            score: progress.score,
            best_move,
            selectivity: progress.selectivity,
            nodes,
            counters: delta,
            is_endgame: progress.is_endgame,
            elapsed: now.duration_since(*start),
        });
        self.last_report = (now, counters);
        self.last_nodes = progress.nodes;
    }
}

/// Result of a single test case execution
#[derive(Debug)]
pub(crate) struct TestResult {
    pub(crate) elapsed: std::time::Duration,
    pub(crate) nodes: u64,
    pub(crate) score: f32,
    pub(crate) depth: Depth,
    pub(crate) selectivity: Selectivity,
    pub(crate) pv_line: Vec<Square>,
    pub(crate) score_difference: f32,
    pub(crate) move_accuracy: MoveAccuracy,
    pub(crate) counters: SearchCounters,
    pub(crate) tt_fill: f64,
    pub(crate) pv_moves: Vec<PvMove>,
}

/// Execute a single test case and return the result
fn execute_test_case(
    test_case: &TestCase,
    engine: &Engine,
    game: GameId,
    constraint: &SearchConstraint,
    verbose: bool,
    multipv: bool,
) -> (TestResult, Vec<IterationData>) {
    let board = test_case.board();
    // For pass positions, switch sides and search from the opponent's perspective
    let search_board = if test_case.is_pass() {
        board.switch_players()
    } else {
        board
    };
    engine.reset(game);

    let start = Instant::now();
    let log = Arc::new(Mutex::new(IterationLog {
        iterations: Vec::new(),
        last_report: (start, SearchCounters::default()),
        last_nodes: 0,
    }));
    let callback_log = log.clone();
    let base_options = match *constraint {
        SearchConstraint::Level(level) => SearchRunOptions::with_level(level),
        SearchConstraint::Time(mode) => SearchRunOptions::with_time(mode),
    };
    let options = base_options
        .multi_pv(multipv)
        .callback(move |progress: SearchProgress| {
            callback_log
                .lock()
                .unwrap()
                .record(progress, Instant::now());
        });

    let result = engine.search(game, &search_board, &options);
    let elapsed = start.elapsed();
    // Usage scans the table, so only verbose output pays for it.
    let tt_fill = if verbose {
        engine.tt_usage_rate(game)
    } else {
        0.0
    };

    // For pass positions, negate the score back to the original player's perspective.
    let raw_score = result.score().expect("search returned no legal move");
    let score = if test_case.is_pass() {
        -raw_score
    } else {
        raw_score
    };
    let score = score.to_disc_diff_f32();
    let score_difference = (rounded_score(score) - test_case.expected_score() as f32).abs();

    let test_result = TestResult {
        elapsed,
        nodes: result.n_nodes(),
        score,
        depth: result.depth(),
        selectivity: result.selectivity(),
        pv_line: result.pv_line().to_vec(),
        score_difference,
        move_accuracy: SearchStats::classify_move(&result, test_case),
        counters: result.counters(),
        tt_fill,
        pv_moves: result.pv_moves().to_vec(),
    };

    let mut iterations = std::mem::take(&mut log.lock().unwrap().iterations);
    // `Engine::search` appends a final summary callback from `SearchResult` after
    // the search finishes; drop it so `iterations` holds only completed iterations.
    iterations.pop();
    (test_result, iterations)
}

/// Exact value, for the side to move, of each move an endgame level chose.
///
/// The best move's value is already known (the OBF score, or `reference`
/// if given). Other moves are solved exactly after the timed search.
fn exact_move_values(
    engine: &Engine,
    game: GameId,
    test_case: &TestCase,
    iterations: &[IterationData],
    reference: Option<&IterationData>,
) -> std::collections::HashMap<Square, Score> {
    let board = test_case.board();
    let n_empties = board.empty_count();
    let full_depth = |it: &&IterationData| it.is_endgame && it.depth == n_empties;
    // A move whose value needs no solve: the reference's best move.
    let known = |sq: Square| match reference {
        Some(exact) => (sq == exact.best_move).then_some(exact.score),
        None => (test_case.rank_of(sq) == Some(0))
            .then(|| Score::from_disc_diff(DiscScore::new(test_case.expected_score()))),
    };
    let mut values = std::collections::HashMap::new();
    for iter in iterations.iter().filter(full_depth) {
        if values.contains_key(&iter.best_move) {
            continue;
        }
        let value = if let Some(value) = known(iter.best_move) {
            value
        } else {
            let child = board.make_move(iter.best_move);
            let opponent = if child.has_legal_moves() {
                Some(child)
            } else {
                Some(child.switch_players()).filter(Board::has_legal_moves)
            };
            match opponent {
                Some(position) => {
                    engine.reset(game);
                    let score = engine
                        .search(
                            game,
                            &position,
                            &SearchRunOptions::with_level(Level::perfect()),
                        )
                        .score()
                        .expect("position has a legal move");
                    if position == child { -score } else { score }
                }
                None => -child.terminal_score(child.empty_count()),
            }
        };
        values.insert(iter.best_move, value);
    }
    values
}

/// Execute a section of test cases and return aggregated statistics
pub(crate) fn execute_section(
    section: &ProblemSet,
    engine: &Engine,
    game: GameId,
    constraint: &SearchConstraint,
    args: &Args,
    mut baseline: Option<&mut Baseline>,
) -> SearchStats {
    let ProblemSet {
        name: section_name,
        cases: test_cases,
    } = section;
    let Args {
        verbose,
        multipv,
        move_loss,
        solve_reference,
        ..
    } = *args;
    println!("\n## {section_name} ({} cases)\n", test_cases.len());

    let mut stats = SearchStats::default();

    let num_width = if verbose || multipv {
        0
    } else {
        let max_num = test_cases
            .iter()
            .map(|tc| tc.line_number)
            .max()
            .unwrap_or(0);
        let nw = max_num.to_string().len().max(3);
        print_header(nw);
        nw
    };

    for test_case in test_cases {
        let (result, iterations) =
            execute_test_case(test_case, engine, game, constraint, verbose, multipv);
        stats.update(&result);
        if let Some(baseline) = baseline.as_deref_mut() {
            baseline.record(section_name, test_case, &result);
        }
        if multipv {
            stats.update_multipv(&result.pv_moves, test_case);
            print_multipv_test_result(test_case, &result);
            continue;
        }
        // Per-level stats skip multi-PV: it reports each PV line as its own
        // iteration, which would mix lines in one level.
        let n_empties = test_case.board().empty_count();
        let reference = if solve_reference {
            iterations.iter().rfind(|it| {
                it.is_endgame && it.depth == n_empties && it.selectivity == Selectivity::None
            })
        } else {
            None
        };
        // Without the run's own exact solve there is nothing to judge against.
        if !solve_reference || reference.is_some() {
            let move_values = if move_loss && !test_case.is_pass() {
                exact_move_values(engine, game, test_case, &iterations, reference)
            } else {
                std::collections::HashMap::new()
            };
            stats.update_levels(&iterations, test_case, &move_values, reference);
        }
        if verbose {
            print_verbose_test_case(test_case, &result, &iterations);
        } else {
            print_test_result(test_case, &result, num_width);
        }
    }

    stats.print(args);
    stats
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::OnceLock;
    use std::time::Duration;

    use reversi_core::eval::Eval;
    use reversi_core::obf::ObfPosition;
    use reversi_core::search::time_control::TimeControlMode;

    use super::*;

    fn test_engine(n_threads: usize) -> Engine {
        static EVAL: OnceLock<Arc<Eval>> = OnceLock::new();
        let eval = EVAL
            .get_or_init(|| {
                Arc::new(
                    Eval::with_weight_files(None, None)
                        .expect("embedded evaluation weights must load"),
                )
            })
            .clone();
        Engine::from_eval(eval, 1, Some(n_threads))
    }

    #[test]
    fn endgame_iteration_costs_exclude_merged_midgame_work() {
        let position = ObfPosition::parse(
            "---X-X--X-XXXX--XXXXOXXXXXXOOOOOXXOXXXO-XOXXXXO-XOOXXX--XOOXXO-- O; E1:+8;",
        )
        .unwrap()
        .unwrap();
        let case = TestCase::new(1, position).unwrap();
        let engine = test_engine(4);
        let game = engine.open();
        let reports = Arc::new(Mutex::new(Vec::new()));
        let callback_reports = reports.clone();
        let options =
            SearchRunOptions::with_time(TimeControlMode::Infinite).callback(move |progress| {
                callback_reports
                    .lock()
                    .unwrap()
                    .push((Instant::now(), progress));
            });
        let start = Instant::now();
        let result = engine.search(game, &case.board(), &options);
        let mut reports = reports.lock().unwrap();
        reports.pop().unwrap();
        let mut log = IterationLog {
            iterations: Vec::new(),
            last_report: (start, SearchCounters::default()),
            last_nodes: 0,
        };
        let mut handoff = None;
        for (now, progress) in reports.drain(..) {
            if let Some(baseline) = &progress.endgame_start {
                assert!(handoff.is_none());
                handoff = Some(baseline.clone());
            }
            log.record(progress, now);
        }
        let (endgame_start, mut counters) = handoff.expect("expected a midgame handoff");
        assert!(counters.n_nodes > 0);
        let mut elapsed = Duration::ZERO;
        for iter in log.iterations.iter().filter(|iter| iter.is_endgame) {
            counters.merge(&iter.counters);
            elapsed += iter.elapsed;
        }
        assert_eq!(counters.n_nodes, result.n_nodes());
        assert_eq!(counters.tt_probes, result.counters().tt_probes);
        assert_eq!(elapsed, log.last_report.0.duration_since(endgame_start));
    }

    #[test]
    fn timed_search_aborts_cleanly_and_counts_completed_endgame_levels_once() {
        let engine = test_engine(1);
        let game = engine.open();

        let midgame_pos = ObfPosition::parse(
            "--OOOO----OOOO---XOXXXX-XOXXOXXXOOOOXOX---OOOOO----------------- X; A6:+8;",
        )
        .unwrap()
        .unwrap();
        let midgame_tc = TestCase::new(1, midgame_pos).unwrap();
        let midgame_constraint = SearchConstraint::Time(TimeControlMode::Fixed {
            time_per_move_ms: 50,
        });
        let (mid_res, mid_iters) =
            execute_test_case(&midgame_tc, &engine, game, &midgame_constraint, true, false);
        assert!(
            engine.timed_out(game) || mid_res.depth < midgame_tc.board().empty_count(),
            "expected timed search to stop before reaching full depth"
        );
        assert!(mid_res.nodes > 0);
        assert!(mid_res.elapsed < Duration::from_secs(5));
        let mut seen = HashSet::new();
        for iter in &mid_iters {
            assert!(
                seen.insert((iter.depth, iter.selectivity.as_u8(), iter.is_endgame)),
                "duplicate iteration recorded: {iter:?}"
            );
        }

        // White (O) has no legal moves and passes; Black (X) plays A1 to wipe out White (+64).
        let pass_obf =
            "-OXXXXXX-XXXXXXX-XXXXXXX-XXXXXXX-XXXXXXX-XXXXXXX-XXXXXXX-X--XXXX O; PS:-64;";
        let pass_pos = ObfPosition::parse(pass_obf).unwrap().unwrap();
        let pass_tc = TestCase::new(2, pass_pos).unwrap();
        assert!(pass_tc.is_pass());

        let pass_constraint = SearchConstraint::Time(TimeControlMode::Fixed {
            time_per_move_ms: 500,
        });
        let (pass_res, pass_iters) =
            execute_test_case(&pass_tc, &engine, game, &pass_constraint, false, false);
        assert!(
            pass_res.score_difference < 0.05,
            "unexpected pass score difference: {} (score {})",
            pass_res.score_difference,
            pass_res.score
        );

        let mut stats = SearchStats::default();
        stats.update(&pass_res);
        assert_eq!(stats.move_count(), 0);
        assert_eq!(stats.best_move_count, 0);
        assert_eq!(stats.perfect_score_count, 1);
        stats.update_levels(&pass_iters, &pass_tc, &HashMap::new(), None);
        assert!(!stats.levels.is_empty());
        for (&probability, level) in &stats.levels {
            assert_eq!(
                level.cases, 1,
                "probability {probability}% counted {} times",
                level.cases
            );
        }
    }
}
