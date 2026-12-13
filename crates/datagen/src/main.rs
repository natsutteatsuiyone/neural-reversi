mod endgame_probcut;
mod fit_endgame_probcut;
mod fit_midgame_probcut;
mod fit_probcut;
mod least_squares;
mod midgame_probcut;
mod opening;
mod overwrite_scores;
mod probcut;
mod record;
mod score_openings;
mod selfplay;
mod shuffle;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Context;
use clap::{Parser, Subcommand};
use reversi_core::level::Level;
use reversi_core::probcut::ENDGAME_STEPS;
use reversi_core::search::Depth;

use crate::shuffle::FilterConfig;

#[derive(Parser, Debug)]
struct Cli {
    #[command(subcommand)]
    command: SubCommands,
}

/// Which endgame ProbCut attempts `endgame-trace` keeps.
#[derive(Debug, clap::Args)]
struct TraceSampling {
    /// Keep attempts whose position hash is divisible by this.
    #[arg(long, default_value_t = 64)]
    one_in: u64,

    /// Keep attempts with at most this many empties.
    #[arg(long, default_value_t = 60)]
    sample_max_empties: u32,

    /// Keep at most this many distinct positions per empty count.
    #[arg(long, default_value_t = usize::MAX)]
    max_per_empties: usize,
}

#[derive(Debug, clap::Args)]
struct MidgameTraceArgs {
    #[arg(short, long)]
    input: PathBuf,

    #[arg(short, long)]
    output: PathBuf,

    #[arg(long, default_value_t = 300)]
    roots: usize,

    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(6..=30))]
    root_depth: Depth,

    #[arg(long, default_value_t = 8)]
    root_min_ply: usize,

    #[arg(long, default_value_t = 44)]
    root_max_ply: usize,

    /// Draw roots from the fitting folds instead of the holdout fold.
    #[arg(long)]
    fit_folds: bool,

    /// Keep attempts whose position hash is divisible by this.
    #[arg(long, default_value_t = 64)]
    one_in: u64,

    /// Keep attempts with at most this search depth.
    #[arg(long, default_value_t = 14)]
    sample_max_depth: u32,

    /// Keep at most this many distinct `(board, depth)` positions per depth.
    #[arg(long, default_value_t = usize::MAX)]
    max_per_depth: usize,

    #[arg(long, default_value_t = std::thread::available_parallelism().map_or(1, |n| n.get()))]
    threads: usize,
}

#[derive(Debug, clap::Args)]
struct MidgameGamesArgs {
    #[arg(short, long)]
    output: PathBuf,

    #[arg(long, default_value_t = 1000)]
    games: usize,

    #[arg(long, default_value_t = 20261213)]
    seed: u64,

    #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u32).range(1..=60))]
    depth: Depth,

    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u8).range(0..=60))]
    uniform_moves: u8,

    #[arg(long, default_value_t = std::thread::available_parallelism().map_or(1, |n| n.get()))]
    threads: usize,
}

#[derive(Debug, clap::Args)]
struct EndgameTraceArgs {
    #[arg(short, long)]
    input: PathBuf,

    #[arg(short, long)]
    output: PathBuf,

    #[arg(long, default_value_t = 400)]
    roots: usize,

    #[arg(long, default_value_t = 20)]
    root_min_empties: u32,

    #[arg(long, default_value_t = 24)]
    root_max_empties: u32,

    /// Draw roots from the fitting folds instead of the holdout fold.
    #[arg(long)]
    fit_folds: bool,

    #[command(flatten)]
    sampling: TraceSampling,

    #[arg(long, default_value_t = std::thread::available_parallelism().map_or(1, |n| n.get()))]
    threads: usize,
}

#[derive(Debug, Subcommand)]
enum SubCommands {
    Selfplay {
        #[arg(long, default_value = "100000000")]
        games: u32,

        #[arg(long, default_value = "10000", value_parser = clap::value_parser!(u32).range(1..=65535))]
        games_per_file: u32,

        #[arg(long, default_value = "512")]
        hash_size: usize,

        #[arg(long, default_value = "12", value_parser = clap::value_parser!(u32).range(1..=60),
            help = "Midgame search depth")]
        mid_depth: u32,

        #[arg(long, default_value = "21", value_parser = parse_end_depth,
            help = "Endgame search depth. Single value for all selectivities, or 5 comma-separated values (Level1,Level2,Level3,Level4,None)")]
        end_depth: [Depth; ENDGAME_STEPS],

        #[arg(long, help = "Output file prefix [default: hostname]")]
        prefix: Option<String>,

        #[arg(short, long)]
        output_dir: PathBuf,

        #[arg(long)]
        openings: Option<PathBuf>,

        #[arg(long, default_value = "false", requires = "openings")]
        resume: bool,

        #[arg(long, default_value = "6", value_parser = clap::value_parser!(u32).range(1..=60),
            help = "Depth of the Multi-PV search that scores the candidates for random moves")]
        random_depth: Depth,

        #[arg(long, default_value = "3",
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..),
            help = "Draw each random move from at most this many best moves")]
        random_top: usize,

        #[arg(long, default_value = "3", value_parser = parse_score_diff_threshold,
            help = "Draw each random move from moves scoring within this many discs of the best move")]
        random_margin: f32,

        #[arg(long, default_value = "8", value_parser = clap::value_parser!(u8).range(0..=60),
            help = "Number of leading random moves drawn uniformly from all legal moves")]
        uniform_moves: u8,
    },
    Opening {
        #[arg(short, long, value_parser = clap::value_parser!(u32).range(1..=20))]
        depth: Depth,
    },
    Probcut {
        #[arg(short, long)]
        input: PathBuf,

        #[arg(short, long)]
        output: PathBuf,
    },
    /// Writes one endgame position per held-out game as OBF, for search-test.
    EndgameHoldout {
        #[arg(short, long)]
        input: PathBuf,

        #[arg(short, long)]
        output: PathBuf,

        #[arg(long, default_value_t = 400)]
        count: usize,

        #[arg(long, default_value_t = 20)]
        min_empties: u32,

        #[arg(long, default_value_t = 26)]
        max_empties: u32,

        /// Draw positions from the fitting folds instead of the holdout fold.
        #[arg(long)]
        fit_folds: bool,
    },
    /// Traces endgame ProbCut attempts from game positions and labels them
    /// with exact scores (requires the `trace` feature).
    EndgameTrace(Box<EndgameTraceArgs>),
    /// Traces midgame ProbCut attempts from game positions and labels them
    /// with depth-2 and target-depth scores (requires the `trace` feature).
    MidgameTrace(Box<MidgameTraceArgs>),
    /// Generates a deterministic corpus of self-play move sequences for midgame tracing.
    MidgameGames(Box<MidgameGamesArgs>),
    FitProbcut {
        #[arg(short, long)]
        input: PathBuf,
    },
    /// Fits the midgame ProbCut model from `midgame-trace` samples and prints
    /// the Rust block to stdout; diagnostics go to stderr.
    FitMidgameProbcut {
        #[arg(short, long)]
        input: PathBuf,

        /// `midgame-trace` output to check the fitted model against.
        #[arg(long)]
        validate: Option<PathBuf>,
    },
    /// Fits the endgame ProbCut verification model from `endgame-trace` samples.
    /// The Rust block goes to stdout and diagnostics go to stderr.
    FitEndgameProbcut {
        #[arg(short, long)]
        input: PathBuf,

        /// `endgame-trace` output to check the fitted model against.
        #[arg(long)]
        validate: Option<PathBuf>,
    },
    Shuffle {
        #[arg(short, long)]
        input_dir: PathBuf,

        #[arg(short, long)]
        output_dir: PathBuf,

        #[arg(short = 'p', long, default_value = "*.bin")]
        pattern: String,

        #[arg(short = 'c', long, default_value_t = 10,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        files_per_chunk: usize,

        #[arg(short = 'n', long)]
        num_output_files: Option<usize>,

        #[arg(
            long,
            default_value_t = false,
            help = "Validate existing shuffled_*.bin shards and append new records instead of refusing to reuse the output directory."
        )]
        append: bool,

        #[arg(short = 'm', long, default_value_t = 0)]
        min_ply: u8,

        #[arg(
            long,
            value_parser = parse_score_diff_threshold,
            help = "Drop records where |score - game_score| exceeds this threshold (in discs). Records with unavailable game_score are kept."
        )]
        max_score_diff: Option<f32>,

        #[arg(
            long,
            default_value_t = false,
            help = "Drop records whose move was chosen randomly (is_random = true)."
        )]
        drop_random: bool,

        #[arg(
            long,
            value_parser = clap::value_parser!(u8).range(0..=60),
            help = "Keep all records with ply >= this value, bypassing --drop-random and --max-score-diff filters."
        )]
        keep_above_ply: Option<u8>,
    },
    ScoreOpenings {
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=20),
            help = "Number of plies to enumerate from the initial position")]
        depth: u8,

        #[arg(long, default_value = "512")]
        hash_size: usize,

        #[arg(long, default_value = "16", value_parser = clap::value_parser!(u32).range(1..=60),
            help = "Midgame search depth")]
        mid_depth: u32,

        #[arg(long, default_value = "24", value_parser = parse_end_depth,
            help = "Endgame search depth. Single value for all selectivities, or 5 comma-separated values")]
        end_depth: [Depth; ENDGAME_STEPS],

        #[arg(short, long)]
        output: PathBuf,
    },
    OverwriteScores {
        #[arg(
            short,
            long,
            help = "Source binary file whose scores overwrite the targets"
        )]
        source: PathBuf,

        #[arg(short = 't', long, help = "Directory containing files to be updated")]
        target_dir: PathBuf,

        #[arg(short = 'p', long, default_value = "*.bin")]
        pattern: String,
    },
}

fn parse_score_diff_threshold(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("invalid f32 '{s}': {e}"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!("expected a non-negative finite number, got {v}"));
    }
    Ok(v)
}

fn parse_end_depth(s: &str) -> Result<[Depth; ENDGAME_STEPS], String> {
    let values: Vec<Depth> = s
        .split(',')
        .map(|v| {
            v.trim()
                .parse::<Depth>()
                .map_err(|e| format!("invalid value '{v}': {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    for &v in &values {
        if !(1..=60).contains(&v) {
            return Err(format!("value {v} out of range, expected 1..=60"));
        }
    }

    match values.len() {
        1 => Ok([values[0]; ENDGAME_STEPS]),
        ENDGAME_STEPS => Ok(values.try_into().unwrap()),
        n => Err(format!("expected 1 or {ENDGAME_STEPS} values, got {n}")),
    }
}

fn run(cli: Cli) -> anyhow::Result<()> {
    match cli.command {
        SubCommands::Selfplay {
            games,
            games_per_file,
            hash_size,
            mid_depth,
            end_depth,
            prefix,
            output_dir,
            openings,
            resume,
            random_depth,
            random_top,
            random_margin,
            uniform_moves,
        } => {
            let prefix =
                prefix.unwrap_or_else(|| gethostname::gethostname().to_string_lossy().into_owned());
            let level = Level::with_depths(mid_depth, end_depth);
            if let Some(openings_path) = openings {
                selfplay::execute_with_openings(
                    &openings_path,
                    resume,
                    games_per_file,
                    hash_size,
                    level,
                    &prefix,
                    &output_dir,
                )
                .context("failed to execute selfplay with openings")
            } else {
                let random_choice = selfplay::RandomMoveChoice {
                    depth: random_depth,
                    top: random_top,
                    margin: random_margin,
                    uniform_moves,
                };
                selfplay::execute(
                    games,
                    games_per_file,
                    hash_size,
                    level,
                    random_choice,
                    &prefix,
                    &output_dir,
                )
                .context("failed to execute selfplay")
            }
        }
        SubCommands::Opening { depth } => {
            opening::generate(depth).context("failed to execute opening")
        }
        SubCommands::Probcut { input, output } => {
            probcut::execute(&input, &output).context("failed to execute probcut")
        }
        SubCommands::EndgameHoldout {
            input,
            output,
            count,
            min_empties,
            max_empties,
            fit_folds,
        } => endgame_probcut::export_holdout(
            &input,
            &output,
            count,
            min_empties..=max_empties,
            fit_folds,
        )
        .context("failed to execute endgame-holdout"),
        #[cfg(feature = "trace")]
        SubCommands::EndgameTrace(args) => {
            let EndgameTraceArgs {
                input,
                output,
                roots,
                root_min_empties,
                root_max_empties,
                fit_folds,
                sampling,
                threads,
            } = *args;
            endgame_probcut::trace(
                &input,
                &output,
                &endgame_probcut::TraceOptions {
                    roots,
                    root_empties: root_min_empties..=root_max_empties,
                    fit_folds,
                    one_in: sampling.one_in,
                    sample_empties: 0..=sampling.sample_max_empties,
                    max_per_empties: sampling.max_per_empties,
                    threads,
                },
            )
            .context("failed to execute endgame-trace")
        }
        #[cfg(not(feature = "trace"))]
        SubCommands::EndgameTrace(_) => {
            anyhow::bail!("endgame-trace needs datagen built with `--features trace`")
        }
        #[cfg(feature = "trace")]
        SubCommands::MidgameTrace(args) => {
            let MidgameTraceArgs {
                input,
                output,
                roots,
                root_depth,
                root_min_ply,
                root_max_ply,
                fit_folds,
                one_in,
                sample_max_depth,
                max_per_depth,
                threads,
            } = *args;
            midgame_probcut::trace(
                &input,
                &output,
                &midgame_probcut::MidgameTraceOptions {
                    roots,
                    root_depth,
                    root_plies: root_min_ply..=root_max_ply,
                    fit_folds,
                    one_in,
                    sample_depths: 4..=sample_max_depth,
                    max_per_depth,
                    threads,
                },
            )
            .context("failed to execute midgame-trace")
        }
        #[cfg(not(feature = "trace"))]
        SubCommands::MidgameTrace(_) => {
            anyhow::bail!("midgame-trace needs datagen built with `--features trace`")
        }
        SubCommands::MidgameGames(args) => midgame_probcut::generate_games(
            &args.output,
            &midgame_probcut::MidgameGamesOptions {
                games: args.games,
                seed: args.seed,
                depth: args.depth,
                uniform_moves: args.uniform_moves,
                threads: args.threads,
            },
        )
        .context("failed to execute midgame-games"),
        SubCommands::FitProbcut { input } => {
            fit_probcut::execute(&input).context("failed to execute fit-probcut")
        }
        SubCommands::FitMidgameProbcut { input, validate } => {
            fit_midgame_probcut::execute(&input, validate.as_deref())
                .context("failed to execute fit-midgame-probcut")
        }
        SubCommands::FitEndgameProbcut { input, validate } => {
            fit_endgame_probcut::execute(&input, validate.as_deref())
                .context("failed to execute fit-endgame-probcut")
        }
        SubCommands::Shuffle {
            input_dir,
            output_dir,
            pattern,
            files_per_chunk,
            num_output_files,
            append,
            min_ply,
            max_score_diff,
            drop_random,
            keep_above_ply,
        } => {
            let filter = FilterConfig {
                min_ply,
                max_score_diff,
                drop_random,
                keep_above_ply,
            };
            shuffle::execute(
                &input_dir,
                &output_dir,
                &pattern,
                files_per_chunk,
                num_output_files,
                append,
                filter,
            )
            .context("failed to execute shuffle")
        }
        SubCommands::ScoreOpenings {
            depth,
            hash_size,
            mid_depth,
            end_depth,
            output,
        } => {
            let level = Level::with_depths(mid_depth, end_depth);
            score_openings::execute(depth, hash_size, level, &output)
                .context("failed to execute score-openings")
        }
        SubCommands::OverwriteScores {
            source,
            target_dir,
            pattern,
        } => overwrite_scores::execute(&source, &target_dir, &pattern)
            .context("failed to execute overwrite-scores"),
    }
}

fn main() -> ExitCode {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("Error: {error:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selfplay_resume_requires_openings() {
        let error =
            Cli::try_parse_from(["datagen", "selfplay", "--output-dir", "data", "--resume"])
                .unwrap_err();
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
        assert!(error.to_string().contains("--openings"));

        for options in [
            vec![],
            vec!["--openings", "openings.txt"],
            vec!["--resume", "--openings", "openings.txt"],
        ] {
            let args = ["datagen", "selfplay", "--output-dir", "data"];
            Cli::try_parse_from(args.into_iter().chain(options)).unwrap();
        }
    }
}
