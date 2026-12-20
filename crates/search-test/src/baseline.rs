//! Save and compare complete runs. File names and line numbers are for display only.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use reversi_core::{
    eval::{EVAL_FILE_NAME, EVAL_SM_FILE_NAME},
    square::Square,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    args::Args,
    runner::TestResult,
    stats::rounded_score,
    test_case::{ProblemSet, TestCase},
};

const SCHEMA_VERSION: u32 = 1;

#[derive(Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
struct CaseKey {
    position: String,
    labels: BTreeMap<String, i32>,
}

impl CaseKey {
    fn new(case: &TestCase) -> Self {
        let side = case.side_to_move();
        let cells: String = Square::iter()
            .map(|sq| case.board().disc_at(sq, side).to_char())
            .collect();
        let labels = if case.is_pass() {
            BTreeMap::from([("PS".to_string(), case.expected_score())])
        } else {
            Square::iter()
                .filter_map(|sq| {
                    case.expected_score_for_move(sq)
                        .map(|score| (format!("{sq:?}"), score))
                })
                .collect()
        };
        Self {
            position: format!("{cells} {}", side.to_char()),
            labels,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Case {
    set: String,
    line: usize,
    #[serde(flatten)]
    key: CaseKey,
    elapsed_ns: u64,
    nodes: u64,
    depth: u32,
    selectivity: String,
    pv: Vec<String>,
    score: f32,
    counters: Value,
}

#[derive(Serialize, Deserialize)]
struct Run {
    schema_version: u32,
    git_commit: Option<String>,
    settings: Value,
    cases: Vec<Case>,
}

impl Run {
    fn read(path: &Path, settings: &Value, sets: &[ProblemSet]) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("Cannot read baseline {}: {e}", path.display()))?;
        let mut run: Self = serde_json::from_slice(&bytes)
            .map_err(|e| format!("Invalid baseline {}: {e}", path.display()))?;
        if run.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "Unsupported baseline schema version {}",
                run.schema_version
            ));
        }
        if let Value::Object(fields) = settings
            && let Some((name, value)) = fields.iter().find(|(k, v)| run.settings.get(k) != Some(v))
        {
            return Err(format!(
                "Baseline settings mismatch for {name}: saved {}, current {value}",
                run.settings[name]
            ));
        }
        if run.settings != *settings {
            return Err("Unexpected fields in baseline settings".into());
        }

        // Stable sorting pairs repeated positions in occurrence order.
        run.cases.sort_by(|a, b| a.key.cmp(&b.key));
        let mut keys: Vec<_> = sets
            .iter()
            .flat_map(|s| &s.cases)
            .map(CaseKey::new)
            .collect();
        keys.sort();
        if !run.cases.iter().map(|c| &c.key).eq(&keys) {
            return Err("Baseline cases differ in position, OBF scores or occurrence count".into());
        }
        Ok(run)
    }

    fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut file = BufWriter::new(File::create_new(path)?);
        serde_json::to_writer_pretty(&mut file, self)?;
        writeln!(file)?;
        file.flush()
    }
}

enum Action {
    Save(PathBuf),
    Compare(Run),
}

pub(super) struct Baseline {
    action: Action,
    current: Run,
}

impl Baseline {
    pub(super) fn start(
        args: &Args,
        threads: usize,
        pinned: bool,
        sets: &[ProblemSet],
    ) -> Result<Option<Self>, String> {
        let Some(path) = args.save.as_ref().or(args.compare.as_ref()) else {
            return Ok(None);
        };
        let settings = json!({
            "eval": EVAL_FILE_NAME,
            "eval_sm": EVAL_SM_FILE_NAME,
            "threads": threads,
            "hash_size": args.hash_size,
            "pin_threads": pinned,
            "depth": args.time.is_none().then_some(args.depth),
            "time_ms": args.time,
            "multipv": args.multipv,
            "selective_only": args.selective_only,
            "solve_reference": args.solve_reference,
            "move_loss": args.move_loss,
        });
        let action = if args.save.is_some() {
            if path.exists() {
                return Err(format!(
                    "Cannot save baseline: {} already exists",
                    path.display()
                ));
            }
            Action::Save(path.clone())
        } else {
            Action::Compare(Run::read(path, &settings, sets)?)
        };
        Ok(Some(Self {
            action,
            current: Run {
                schema_version: SCHEMA_VERSION,
                git_commit: option_env!("SEARCH_TEST_GIT_COMMIT").map(str::to_owned),
                settings,
                cases: Vec::new(),
            },
        }))
    }

    pub(super) fn record(&mut self, set: &str, case: &TestCase, result: &TestResult) {
        let c = &result.counters;
        let mut pv: Vec<_> = result.pv_line.iter().map(|sq| format!("{sq:?}")).collect();
        if case.is_pass() {
            pv.insert(0, "PS".to_string());
        }
        self.current.cases.push(Case {
            set: set.to_string(),
            line: case.line_number,
            key: CaseKey::new(case),
            elapsed_ns: result.elapsed.as_nanos() as u64,
            nodes: result.nodes,
            depth: result.depth,
            selectivity: result.selectivity.to_string(),
            pv,
            score: result.score,
            counters: json!({
                "tt_probes": c.tt_probes,
                "tt_hits": c.tt_hits,
                "tt_penalizes": c.tt_penalizes,
                "probcut_attempts": c.probcut_attempts,
                "probcut_cuts": c.probcut_cuts,
                "tt_probcut_attempts": c.tt_probcut_attempts,
                "tt_probcut_cuts": c.tt_probcut_cuts,
                "etc_attempts": c.etc_attempts,
                "etc_cuts": c.etc_cuts,
                "stability_cuts": c.stability_cuts,
            }),
        });
    }

    pub(super) fn finish(mut self) -> Result<(), String> {
        match self.action {
            Action::Save(path) => self
                .current
                .save(&path)
                .map_err(|e| format!("Cannot save baseline {}: {e}", path.display())),
            Action::Compare(previous) => {
                self.current.cases.sort_by(|a, b| a.key.cmp(&b.key));
                print_comparison(&previous.cases, &self.current.cases);
                Ok(())
            }
        }
    }
}

fn ratio(n: f64, d: f64) -> Option<f64> {
    if d == 0.0 { None } else { Some(n / d) }
}

fn percent_change(before: f64, after: f64) -> String {
    ratio(100.0 * (after - before), before)
        .map_or_else(|| "N/A".to_string(), |change| format!("{change:+.2}%"))
}

fn row(
    label: &str,
    [before, after]: [Option<f64>; 2],
    format: impl Fn(f64) -> String,
    delta: impl Fn(f64, f64) -> String,
) {
    let change = before
        .zip(after)
        .map_or_else(|| "N/A".to_string(), |(b, a)| delta(b, a));
    let value = |x: Option<f64>| x.map_or_else(|| "N/A".to_string(), &format);
    println!(
        "| {label:<11} | {:>15} | {:>15} | {change:>11} |",
        value(before),
        value(after)
    );
}

#[derive(Default)]
struct Totals {
    time: f64,
    nodes: f64,
    best: usize,
    error: f64,
    flips: usize,
    loss: f64,
}

impl Totals {
    fn add(&mut self, case: &Case, expected: i32) -> Option<f64> {
        self.time += case.elapsed_ns as f64 * 1e-9;
        self.nodes += case.nodes as f64;
        self.error += (rounded_score(case.score) - expected as f32).abs() as f64;
        self.flips += usize::from(case.score.partial_cmp(&0.0) != Some(expected.cmp(&0)));
        if case.key.labels.contains_key("PS") {
            return None;
        }
        let score = *case.key.labels.get(case.pv.first()?)?;
        self.best += usize::from(score == expected);
        Some(expected as f64 - score as f64)
    }
}

fn print_comparison(previous: &[Case], current: &[Case]) {
    let mut old = Totals::default();
    let mut new = Totals::default();
    let mut moves = 0;
    let mut covered = 0;
    let mut regressions = Vec::new();
    for (before, after) in previous.iter().zip(current) {
        let expected = *after
            .key
            .labels
            .values()
            .max()
            .expect("each test case has an OBF score");
        moves += usize::from(!after.key.labels.contains_key("PS"));
        if let (Some(b), Some(a)) = (old.add(before, expected), new.add(after, expected)) {
            old.loss += b;
            new.loss += a;
            covered += 1;
        }
        if after.nodes > before.nodes {
            regressions.push((before, after));
        }
    }
    let totals = [&old, &new];
    let count = current.len() as f64;
    let integer = |x: f64| format!("{x:.0}");
    let decimal = |x: f64| format!("{x:.3}");

    println!("\n## Baseline comparison (OBF scores)\n");
    println!("| Metric      |        Baseline |         Current |      Change |");
    println!("| ----------- | --------------: | --------------: | ----------: |");
    row(
        "Time (s)",
        totals.map(|t| Some(t.time)),
        |x| format!("{x:.6}"),
        percent_change,
    );
    row(
        "Nodes",
        totals.map(|t| Some(t.nodes)),
        integer,
        percent_change,
    );
    row(
        "NPS",
        totals.map(|t| ratio(t.nodes, t.time)),
        integer,
        percent_change,
    );
    row(
        "Best move",
        totals.map(|t| ratio(100.0 * t.best as f64, moves as f64)),
        |x| format!("{x:.2}%"),
        |b, a| format!("{:+.2} pp", a - b),
    );
    row(
        "MAE",
        totals.map(|t| Some(t.error / count)),
        decimal,
        percent_change,
    );
    row(
        "Move loss",
        totals.map(|t| ratio(t.loss, covered as f64)),
        decimal,
        percent_change,
    );
    row(
        "W/D/L flips",
        totals.map(|t| Some(t.flips as f64)),
        integer,
        |b, a| format!("{:+.0}", a - b),
    );
    println!("\nMove loss coverage: {covered}/{moves} non-pass positions");

    print_regressions(regressions);
}

fn print_regressions(mut regressions: Vec<(&Case, &Case)>) {
    println!("\n### Largest node regressions\n");
    if regressions.is_empty() {
        println!("None");
        return;
    }
    // Compare ratios by cross multiplication. Increases from zero sort first.
    regressions.sort_by(|(b1, a1), (b2, a2)| {
        (a2.nodes as u128 * b1.nodes as u128).cmp(&(a1.nodes as u128 * b2.nodes as u128))
    });
    println!("| Case | Baseline | Current | Change |");
    println!("| ---- | -------: | ------: | -----: |");
    for (before, after) in regressions.into_iter().take(10) {
        println!(
            "| {} #{} | {} | {} | {} |",
            after.set,
            after.line,
            before.nodes,
            after.nodes,
            percent_change(before.nodes as f64, after.nodes as f64)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_change_uses_the_baseline_and_handles_zero() {
        assert_eq!(percent_change(20.0, 35.0), "+75.00%");
        assert_eq!(percent_change(20.0, 0.0), "-100.00%");
        assert_eq!(percent_change(0.0, 35.0), "N/A");
        assert_eq!(ratio(100.0, 0.0), None);
    }
}
