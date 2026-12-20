//! Search Test Suite Runner for Reversi AI Engines
//!
//! This program runs search test suites loaded from OBF (Othello Board Format) files,
//! containing challenging positions used to evaluate the solving capabilities
//! of Reversi/Othello engines.
//!
//! The test runner measures:
//! - Solving accuracy (correct score and best move)
//! - Search performance (time and nodes)
//! - Move selection quality (best move percentage)

mod args;
mod baseline;
mod report;
mod runner;
mod stats;
mod test_case;

use clap::Parser;
use reversi_core::{engine::Engine, search::options::SearchOptions};

use args::{Args, build_constraint};
use baseline::Baseline;
use runner::execute_section;
use stats::SearchStats;
use test_case::{find_problem_dir, load_all_problems, load_problems};

fn main() {
    if let Err(error) = run(Args::parse()) {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<(), String> {
    let problem_dir = if let Some(ref dir) = args.problem_dir {
        let path = std::path::PathBuf::from(dir);
        if !path.is_dir() {
            return Err(format!("Problem directory not found: {dir}"));
        }
        path
    } else {
        find_problem_dir().ok_or("Cannot find problem directory. Use --problem-dir to specify.")?
    };

    let problem_sets = if args.problem.is_empty() {
        load_all_problems(&problem_dir)
    } else {
        load_problems(&args.problem, &problem_dir)?
    };

    if problem_sets.is_empty() {
        return Err("No test cases found".into());
    }

    let search_options = SearchOptions::new(args.hash_size as usize)
        .with_threads(args.threads.map(std::num::NonZeroUsize::get));
    let engine = Engine::new(&search_options).map_err(|err| err.to_string())?;
    let pinned = args.pin_threads && engine.pin_threads();
    if args.pin_threads && !pinned {
        eprintln!("Warning: --pin-threads had no effect: cannot bind threads on this system");
    }
    let mut baseline = Baseline::start(&args, engine.n_threads(), pinned, &problem_sets)?;
    let game = engine.open();
    let constraint = build_constraint(&args);

    let mut overall_stats = SearchStats::default();

    for problem_set in &problem_sets {
        let stats = execute_section(
            problem_set,
            &engine,
            game,
            &constraint,
            &args,
            baseline.as_mut(),
        );
        overall_stats.merge(&stats);
    }

    if problem_sets.len() > 1 {
        println!("\n## Overall ({} cases)", overall_stats.total_count);
        overall_stats.print(&args);
    }
    if let Some(baseline) = baseline {
        baseline.finish()?;
    }
    Ok(())
}
