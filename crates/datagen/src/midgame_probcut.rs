//! Midgame ProbCut tracing and CSV I/O.
//!
//! Games are split by [`game_fold`]. Fold [`HOLDOUT_FOLD`] is kept for
//! validation and evaluation; the other folds are used for fitting. Traced
//! nodes are labeled with verification scores at [`probcut_depth`] (`verify`)
//! and target deep search scores (`deep`).

use std::fs::File;
use std::io::{BufRead, BufReader};
#[cfg(any(feature = "trace", test))]
use std::io::{BufWriter, Write};
#[cfg(feature = "trace")]
use std::ops::RangeInclusive;
use std::path::Path;
#[cfg(feature = "trace")]
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

use anyhow::Context;
#[cfg(any(feature = "trace", test))]
use reversi_core::score::Score;
#[cfg(feature = "trace")]
use reversi_core::{
    board::Board,
    engine::{Engine, GameId},
    eval::EvalMode,
    level::Level,
    probcut::{self, Selectivity, midgame_trace::MidgameTraceRecord, probcut_depth},
    search::{SearchRunOptions, options::SearchOptions},
};
use reversi_core::{constants::INITIAL_EMPTY_COUNT, eval::EVAL_FILE_NAME, search::Depth};

#[cfg(feature = "trace")]
use crate::probcut::{AttemptSample, HOLDOUT_FOLD, for_each_game_line, game_fold, replay};

const WEIGHTS_HEADER_PREFIX: &str = "# weights=";

/// Per-worker transposition table for midgame labeling.
#[cfg(feature = "trace")]
const WORKER_TT_MB: usize = 32;

/// Transposition table of the root tracing search.
#[cfg(feature = "trace")]
const SEARCH_TT_MB: usize = 256;

/// One traced midgame ProbCut attempt. Scores are in discs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MidgameTraceRow {
    pub game: u64,
    pub ply: usize,
    pub depth: Depth,
    /// Corrected static evaluation (`s0`).
    pub eval: f64,
    /// Verification score at `probcut_depth(depth)` (equals `eval` when `pc_depth == 0`).
    pub score: f64,
    /// Target deep search score.
    pub deep: f64,
    pub beta: f64,
    pub cut_node: bool,
}

#[cfg(any(feature = "trace", test))]
struct MidgameTraceWriteRow {
    game: usize,
    ply: usize,
    depth: Depth,
    eval: Score,
    score: Score,
    deep: Score,
    beta: Score,
    cut_node: bool,
    engine_cut: bool,
    replayed_cut: bool,
}

#[cfg(any(feature = "trace", test))]
struct MidgameTraceCsvWriter<W> {
    writer: W,
}

#[cfg(any(feature = "trace", test))]
impl MidgameTraceCsvWriter<BufWriter<File>> {
    fn create(path: &Path) -> anyhow::Result<Self> {
        let file = File::create(path)
            .with_context(|| format!("failed to create output file '{}'", path.display()))?;
        Self::new(BufWriter::new(file))
    }
}

#[cfg(any(feature = "trace", test))]
impl<W: Write> MidgameTraceCsvWriter<W> {
    fn new(mut writer: W) -> anyhow::Result<Self> {
        writeln!(writer, "{WEIGHTS_HEADER_PREFIX}{EVAL_FILE_NAME}")?;
        writeln!(writer, "{}", trace_header())?;
        Ok(Self { writer })
    }

    fn write_row(&mut self, row: &MidgameTraceWriteRow) -> std::io::Result<()> {
        writeln!(
            self.writer,
            "{},{},{},{},{},{},{},{},{},{}",
            row.game,
            row.ply,
            row.depth,
            row.eval.to_disc_diff_f32(),
            row.score.to_disc_diff_f32(),
            row.deep.to_disc_diff_f32(),
            row.beta.to_disc_diff_f32(),
            u8::from(row.cut_node),
            u8::from(row.engine_cut),
            u8::from(row.replayed_cut),
        )
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

fn trace_header() -> &'static str {
    "game,ply,depth,s0,verify,deep,beta,cut_node,engine_cut,replayed_cut"
}

pub(crate) fn read_trace_rows(path: &Path) -> anyhow::Result<Vec<MidgameTraceRow>> {
    let file = File::open(path).with_context(|| format!("failed to open '{}'", path.display()))?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let weights_line = lines
        .next()
        .ok_or_else(|| anyhow::anyhow!("empty input"))??;
    let weights = weights_line
        .strip_prefix(WEIGHTS_HEADER_PREFIX)
        .ok_or_else(|| anyhow::anyhow!("missing weights header: '{weights_line}'"))?;
    anyhow::ensure!(
        weights == EVAL_FILE_NAME,
        "samples were generated with {weights}, but the engine uses {EVAL_FILE_NAME}"
    );

    let header = lines
        .next()
        .ok_or_else(|| anyhow::anyhow!("missing CSV header"))??;
    let expected_header = trace_header();
    anyhow::ensure!(
        header == expected_header,
        "'{header}' is not the midgame-trace header '{expected_header}'"
    );

    let mut rows = Vec::new();
    for (line_no, line) in lines.enumerate() {
        let line_number = line_no + 3;
        let line = line.with_context(|| format!("failed to read line {line_number}"))?;
        rows.push(parse_trace_row(&line, line_number)?);
    }
    Ok(rows)
}

fn parse_flag(value: &str, name: &str, line_number: usize) -> anyhow::Result<bool> {
    match value {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => anyhow::bail!("line {line_number}: invalid {name} flag '{value}' (expected 0 or 1)"),
    }
}

fn parse_trace_row(line: &str, line_number: usize) -> anyhow::Result<MidgameTraceRow> {
    let fields: Vec<&str> = line.split(',').collect();
    anyhow::ensure!(
        fields.len() == 10,
        "line {line_number}: expected 10 columns, got {}",
        fields.len()
    );
    let parse_f64 = |index: usize, name: &str| -> anyhow::Result<f64> {
        let value: f64 = fields[index]
            .parse()
            .with_context(|| format!("line {line_number}: bad field {index} ({name})"))?;
        anyhow::ensure!(
            value.is_finite(),
            "line {line_number}: non-finite field {index} ({name})"
        );
        Ok(value)
    };
    let parse_u32 = |index: usize, name: &str| -> anyhow::Result<u32> {
        fields[index]
            .parse()
            .with_context(|| format!("line {line_number}: bad field {index} ({name})"))
    };

    let game: u64 = fields[0]
        .parse()
        .with_context(|| format!("line {line_number}: bad field 0 (game)"))?;
    let ply: usize = fields[1]
        .parse()
        .with_context(|| format!("line {line_number}: bad field 1 (ply)"))?;
    anyhow::ensure!(
        ply < INITIAL_EMPTY_COUNT,
        "line {line_number}: ply {ply} out of range (expected < {INITIAL_EMPTY_COUNT})"
    );
    let depth = parse_u32(2, "depth")?;
    anyhow::ensure!(
        depth >= 4,
        "line {line_number}: depth {depth} out of range (expected >= 4)"
    );
    let eval = parse_f64(3, "s0")?;
    let score = parse_f64(4, "verify")?;
    let deep = parse_f64(5, "deep")?;
    let beta = parse_f64(6, "beta")?;
    let cut_node = parse_flag(fields[7], "cut_node", line_number)?;
    let _engine_cut = parse_flag(fields[8], "engine_cut", line_number)?;
    let _replayed_cut = parse_flag(fields[9], "replayed_cut", line_number)?;

    Ok(MidgameTraceRow {
        game,
        ply,
        depth,
        eval,
        score,
        deep,
        beta,
        cut_node,
    })
}

/// Which roots `midgame-trace` searches and how attempts are sampled and labeled.
#[cfg(feature = "trace")]
pub(crate) struct MidgameTraceOptions {
    /// Number of roots to search.
    pub roots: usize,
    /// Search depth for root tracing.
    pub root_depth: Depth,
    /// Plies the roots are drawn from, cycled by game id.
    pub root_plies: RangeInclusive<usize>,
    /// Draw roots from the fitting folds instead of the holdout fold.
    pub fit_folds: bool,
    /// Keep attempts whose position hash is divisible by this.
    pub one_in: u64,
    /// Keep attempts whose deep search depth is in this range.
    pub sample_depths: RangeInclusive<u32>,
    /// Keep at most this many distinct `(board, depth)` positions per depth.
    pub max_per_depth: usize,
    /// Worker threads.
    pub threads: usize,
}

#[cfg(feature = "trace")]
fn pick_midgame_roots(
    input: &Path,
    plies: RangeInclusive<usize>,
    root_depth: Depth,
    fit_folds: bool,
    max_roots: usize,
) -> anyhow::Result<Vec<(usize, Board)>> {
    use std::collections::HashSet;

    let span = plies.end() - plies.start() + 1;
    let mut roots = Vec::new();
    let mut seen: HashSet<Board> = HashSet::new();

    for_each_game_line(input, |game, moves| {
        if roots.len() >= max_roots {
            return Ok(());
        }
        if (game_fold(game as u64) == HOLDOUT_FOLD) == fit_folds {
            return Ok(());
        }
        let target_ply = plies.start() + game % span;
        let mut picked = None;
        let _ = replay(moves, |board, _side, _sq| {
            let ply = INITIAL_EMPTY_COUNT - board.empty_count() as usize;
            if picked.is_none()
                && ply == target_ply
                && board.empty_count() > root_depth + 2
                && board.has_legal_moves()
            {
                picked = Some(*board);
            }
        })?;
        if let Some(board) = picked
            && seen.insert(board)
        {
            roots.push((game, board));
        }
        Ok(())
    })?;
    Ok(roots)
}

/// Returns `(verify_score, deep)` for `(board, depth)`. Both are non-selective
/// fixed-depth searches.
///
/// When `probcut_depth(depth) == 0`, returns `None` for the verification score
/// so the caller uses the node's corrected static evaluation (`s0`).
#[cfg(feature = "trace")]
fn label(engine: &Engine, search: GameId, board: &Board, depth: Depth) -> (Option<Score>, Score) {
    let pc_depth = probcut_depth(depth);
    let verify = (pc_depth > 0).then(|| {
        engine.reset(search);
        let verify_opts = SearchRunOptions::with_level(Level::uniform(pc_depth, pc_depth))
            .disable_probcut()
            .with_eval_mode(EvalMode::Main);
        engine
            .search(search, board, &verify_opts)
            .score()
            .expect("sampled positions have a legal move")
    });

    engine.reset(search);
    let deep_opts = SearchRunOptions::with_level(Level::uniform(depth, depth))
        .disable_probcut()
        .with_eval_mode(EvalMode::Main);
    let deep = engine
        .search(search, board, &deep_opts)
        .score()
        .expect("sampled positions have a legal move");
    (verify, deep)
}

/// Traces midgame ProbCut attempts from game roots and labels each sampled
/// `(board, depth)` with verification and deep scores.
#[cfg(feature = "trace")]
pub(crate) fn trace(
    input: &Path,
    output: &Path,
    options: &MidgameTraceOptions,
) -> anyhow::Result<()> {
    use std::collections::{BTreeMap, HashMap, HashSet};

    use probcut::midgame_trace::MAX_RECORDS_PER_DEPTH;
    use rand::{SeedableRng, rngs::SmallRng};

    let root_boards = pick_midgame_roots(
        input,
        options.root_plies.clone(),
        options.root_depth,
        options.fit_folds,
        options.roots,
    )?;

    probcut::midgame_trace::set_sampling(options.one_in, options.sample_depths.clone());
    let engine =
        Engine::new(&SearchOptions::new(SEARCH_TT_MB).with_threads(Some(options.threads.max(1))));
    let search = engine.open();
    let mut samples = BTreeMap::<Depth, AttemptSample<(usize, usize, MidgameTraceRecord)>>::new();
    let mut rng = SmallRng::seed_from_u64(0);
    let mut sequence = 0;
    let level = Level::uniform(options.root_depth, options.root_depth);
    for (index, &(game, board)) in root_boards.iter().enumerate() {
        engine.reset(search);
        engine.search(search, &board, &SearchRunOptions::with_level(level));
        let batch = probcut::midgame_trace::take().map_err(|depth| {
            probcut::midgame_trace::set_sampling(0, 0..=0);
            anyhow::anyhow!(
                "game {game} exceeded {MAX_RECORDS_PER_DEPTH} attempts at depth {depth}; increase --one-in"
            )
        })?;
        for record in batch {
            samples.entry(record.depth).or_default().add(
                (sequence, game, record),
                MAX_RECORDS_PER_DEPTH,
                &mut rng,
            );
            sequence += 1;
        }
        if index.is_multiple_of(50) {
            eprintln!("Traced {index}/{} roots", root_boards.len());
        }
    }
    probcut::midgame_trace::set_sampling(0, 0..=0);
    let mut traced = Vec::new();
    for (depth, sample) in samples {
        if sample.seen > sample.records.len() {
            eprintln!(
                "depth {depth}: sampled {} of {} attempts across roots",
                sample.records.len(),
                sample.seen
            );
        }
        traced.extend(sample.records);
    }
    eprintln!(
        "Traced {} midgame ProbCut attempts from {} roots",
        traced.len(),
        root_boards.len()
    );

    // Keep strictly midgame nodes where the deep target stays before game end.
    traced.retain(|(_, _, r)| r.board.empty_count() > r.depth + 1 && r.board.has_legal_moves());

    let mut unique: Vec<(Board, Depth)> =
        traced.iter().map(|(_, _, r)| (r.board, r.depth)).collect();
    unique.sort_unstable_by_key(|&(b, d)| (d, b.hash(), b.player().bits(), b.opponent().bits()));
    unique.dedup();
    let unique: Vec<(Board, Depth)> = unique
        .chunk_by(|a, b| a.1 == b.1)
        .flat_map(|items| items.iter().take(options.max_per_depth).copied())
        .collect();
    let kept: HashSet<(Board, Depth)> = unique.iter().copied().collect();
    traced.retain(|(_, _, r)| kept.contains(&(r.board, r.depth)));
    traced.sort_unstable_by_key(|&(sequence, ..)| sequence);

    type LabelMap = HashMap<(Board, Depth), (Option<Score>, Score)>;
    let eval = engine.eval().clone();
    drop(engine);
    let labels: Mutex<LabelMap> = Mutex::new(HashMap::new());
    let next = AtomicUsize::new(0);
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..options.threads.max(1) {
            scope.spawn(|| {
                let engine = Engine::from_eval(eval.clone(), WORKER_TT_MB, Some(1));
                let search = engine.open();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(board, depth)) = unique.get(index) else {
                        break;
                    };
                    let scores = label(&engine, search, &board, depth);
                    labels.lock().unwrap().insert((board, depth), scores);
                    if index.is_multiple_of(1000) {
                        eprintln!(
                            "Labeled {index}/{} midgame nodes (depth {depth}, {:.0}s)",
                            unique.len(),
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });
    let labels = labels.into_inner().unwrap();

    let mut writer = MidgameTraceCsvWriter::create(output)?;
    let mut mismatches = 0;
    for (_, game, record) in &traced {
        let (verify, deep) = labels[&(record.board, record.depth)];
        let score = verify.unwrap_or(record.static_eval);
        let ply = INITIAL_EMPTY_COUNT - record.board.empty_count() as usize;
        let replayed_cut = {
            let window = probcut::midgame_probcut_window(
                ply,
                record.depth,
                Selectivity::Mid,
                record.cut_node,
                record.beta,
            );
            if window.pc_beta >= Score::MAX {
                false
            } else if probcut_depth(record.depth) == 0 {
                record.static_eval >= window.pc_beta
            } else {
                record.static_eval >= window.screen_beta && score >= window.pc_beta
            }
        };
        let engine_cut = record.result.is_some();
        mismatches += usize::from(engine_cut != replayed_cut);
        writer.write_row(&MidgameTraceWriteRow {
            game: *game,
            ply,
            depth: record.depth,
            eval: record.static_eval,
            score,
            deep,
            beta: record.beta,
            cut_node: record.cut_node,
            engine_cut,
            replayed_cut,
        })?;
    }
    writer.flush()?;
    eprintln!(
        "Engine and replayed decisions disagree on {mismatches} of {} attempts (note: midgame verification uses correction history and TT)",
        traced.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(name: &str) -> Self {
            let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "neural-reversi-midgame-trace-{name}-{}-{id}.csv",
                std::process::id()
            ));
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    #[test]
    fn midgame_trace_csv_writer_round_trips_through_reader() -> anyhow::Result<()> {
        let file = TempFile::new("round-trip");
        {
            let mut writer = MidgameTraceCsvWriter::create(file.path())?;
            writer.write_row(&MidgameTraceWriteRow {
                game: 7,
                ply: 28,
                depth: 8,
                eval: Score::from_raw(384),
                score: Score::from_raw(512),
                deep: Score::from_raw(640),
                beta: Score::from_raw(256),
                cut_node: true,
                engine_cut: true,
                replayed_cut: true,
            })?;
            writer.flush()?;
        }

        let rows = read_trace_rows(file.path())?;
        assert_eq!(
            rows,
            [MidgameTraceRow {
                game: 7,
                ply: 28,
                depth: 8,
                eval: 1.5,
                score: 2.0,
                deep: 2.5,
                beta: 1.0,
                cut_node: true,
            }]
        );
        Ok(())
    }

    #[test]
    fn midgame_trace_reader_rejects_mismatched_weights_and_bad_rows() {
        let file = TempFile::new("bad-weights");
        fs::write(
            file.path(),
            format!("# weights=other.zst\n{}\n", trace_header()),
        )
        .unwrap();
        let err = read_trace_rows(file.path()).unwrap_err();
        assert!(err.to_string().contains("other.zst"), "{err}");

        let bad_depth = TempFile::new("bad-depth");
        fs::write(
            bad_depth.path(),
            format!(
                "# weights={EVAL_FILE_NAME}\n{}\n1,20,3,0.0,1.0,1.0,0.0,1,0,0\n",
                trace_header()
            ),
        )
        .unwrap();
        let err = read_trace_rows(bad_depth.path()).unwrap_err();
        assert!(err.to_string().contains("depth 3 out of range"), "{err}");
    }
}
