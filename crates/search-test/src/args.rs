use std::{num::NonZeroUsize, path::PathBuf};

use clap::Parser;
use reversi_core::{
    level::Level,
    probcut::Selectivity,
    search::{Depth, SearchConstraint, time_control::TimeControlMode},
};

/// Command line arguments for the search test runner
#[derive(Debug, Parser)]
#[command(version, about = "Search Test Suite Runner for Reversi AI")]
pub(crate) struct Args {
    /// Maximum search depth in plies
    #[arg(short, long, default_value = "60")]
    pub(crate) depth: Depth,

    /// Search time limit per position in milliseconds
    #[arg(
        short,
        long,
        value_name = "MS",
        value_parser = clap::value_parser!(u64).range(1..),
        conflicts_with_all = ["depth", "selective_only"]
    )]
    pub(crate) time: Option<u64>,

    /// Transposition table size in MB
    #[arg(long, default_value = "1024", value_parser = clap::value_parser!(u16).range(1..))]
    pub(crate) hash_size: u16,

    /// Number of parallel search threads
    #[arg(long)]
    pub(crate) threads: Option<NonZeroUsize>,

    /// Bind each search thread to its own CPU: one per core, largest L3 cache first (Windows only)
    #[arg(long)]
    pub(crate) pin_threads: bool,

    /// Problem set to run (preset: `fforum`; problem name such as `hard-20`; or `.obf` file path).
    /// Can be specified multiple times. Default: all `.obf` files in problem directory.
    #[arg(long)]
    pub(crate) problem: Vec<String>,

    /// Path to the problem directory containing .obf files
    #[arg(long)]
    pub(crate) problem_dir: Option<String>,

    /// Enable verbose output with iterative deepening progress and search statistics
    #[arg(short, long)]
    pub(crate) verbose: bool,

    /// Multi-PV: score every legal move and compare against the OBF per-move
    /// expected scores. Prints a per-case comparison table and an aggregate
    /// Multi-PV Statistics block. Overrides verbose per-case formatting when
    /// both are set.
    #[arg(long, conflicts_with_all = ["move_loss", "solve_reference"])]
    pub(crate) multipv: bool,

    /// Solve each move an endgame level chooses, and report per level how
    /// often it is optimal and how many discs it loses on average. Each
    /// non-optimal move costs an exact solve, outside the timed search.
    #[arg(long)]
    pub(crate) move_loss: bool,

    /// Judge each endgame level against the run's own exact solve instead of
    /// the OBF score, for positions without exact labels.
    #[arg(long)]
    pub(crate) solve_reference: bool,

    /// Skip the exact solve at the end of the endgame ladder; judge the levels
    /// against the OBF score.
    #[arg(long, conflicts_with = "solve_reference")]
    pub(crate) selective_only: bool,

    /// Save settings and per-position results to a new JSON file.
    #[arg(long, value_name = "FILE", conflicts_with = "compare")]
    pub(crate) save: Option<PathBuf>,

    /// Compare this run with a JSON baseline saved with --save.
    #[arg(long, value_name = "FILE")]
    pub(crate) compare: Option<PathBuf>,
}

/// Builds the [`SearchConstraint`] selected by command-line arguments.
pub(crate) fn build_constraint(args: &Args) -> SearchConstraint {
    if let Some(time_per_move_ms) = args.time {
        SearchConstraint::Time(TimeControlMode::Fixed { time_per_move_ms })
    } else if args.selective_only {
        let level = Level::uniform(args.depth, args.depth).stopping_at(Selectivity::Level4);
        SearchConstraint::Level(level)
    } else {
        SearchConstraint::Level(Level::uniform(args.depth, args.depth))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_threads_and_incompatible_flags() {
        assert!(Args::try_parse_from(["search-test", "--threads", "0"]).is_err());
        for flag in ["--move-loss", "--solve-reference"] {
            assert!(Args::try_parse_from(["search-test", "--multipv", flag]).is_err());
        }
        Args::try_parse_from(["search-test", "--multipv", "--selective-only", "-v"]).unwrap();
        assert!(
            Args::try_parse_from(["search-test", "--save", "a.json", "--compare", "b.json"])
                .is_err()
        );
    }

    #[test]
    fn validates_time_cli_arguments_and_conflicts() {
        for (cli_args, expected_ms) in [
            (vec!["search-test", "--time", "1000"], 1_000),
            (vec!["search-test", "-t", "500"], 500),
            (vec!["search-test", "-t", "1"], 1),
        ] {
            let parsed = Args::try_parse_from(cli_args).unwrap();
            assert_eq!(parsed.time, Some(expected_ms));
            match build_constraint(&parsed) {
                SearchConstraint::Time(TimeControlMode::Fixed { time_per_move_ms }) => {
                    assert_eq!(time_per_move_ms, expected_ms);
                }
                _ => panic!("expected Fixed time constraint"),
            }
        }

        let default_args = Args::try_parse_from(["search-test"]).unwrap();
        assert_eq!(default_args.time, None);
        match build_constraint(&default_args) {
            SearchConstraint::Level(level) => {
                assert_eq!(level, Level::perfect());
            }
            SearchConstraint::Time(_) => panic!("expected default Level constraint"),
        }

        for invalid in ["0", "-1", "0.5", "abc"] {
            assert!(
                Args::try_parse_from(["search-test", "--time", invalid]).is_err(),
                "expected invalid time {invalid:?} to fail"
            );
        }

        for conflicting in [
            vec!["search-test", "--time", "1000", "--depth", "15"],
            vec!["search-test", "-t", "1000", "-d", "60"],
            vec!["search-test", "--time", "1000", "--selective-only"],
        ] {
            assert!(
                Args::try_parse_from(conflicting.clone()).is_err(),
                "expected conflicting args {conflicting:?} to fail"
            );
        }
    }
}
