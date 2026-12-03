use std::io::{self, Write};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

use reversi_core::board::Board;
use reversi_core::engine::{Engine, GameId};
use reversi_core::eval::Eval;
use reversi_core::level::Level;
use reversi_core::player_color::PlayerColor;
use reversi_core::search::result::SearchResult;
use reversi_core::search::time_control::TimeControlMode;
use reversi_core::search::{SearchRunOptions, StopToken};
use reversi_core::square::Square;

const BOARD_20_EMPTIES: &str = "-XXXXX-----OXX---OOOOOO-XXOOXOO-XXXOXOO-XXXXXOOO--XXXO----OXXO--";
const BOARD_16_EMPTIES: &str = "--OXXO--XOXXXX--XOOOOXXXXOOOXXXXX-OOOXXX--OOOOXX--XXOOO----XXOO-";
const TEST_TT_MB_SIZE: usize = 8;

// Aborts the whole test process if `run` outlives 30 seconds. Create engines
// before calling it: loading the weights in a debug build can take that long.
fn with_watchdog(name: &'static str, run: impl FnOnce()) {
    let (_done, deadline) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        if deadline.recv_timeout(Duration::from_secs(30)) == Err(mpsc::RecvTimeoutError::Timeout) {
            // libtest captures this thread's `eprintln!`, which abort would discard.
            let _ = writeln!(io::stderr(), "{name} exceeded the 30-second deadline");
            std::process::abort();
        }
    });
    run();
}

fn shared_eval() -> Arc<Eval> {
    static EVAL: OnceLock<Arc<Eval>> = OnceLock::new();
    EVAL.get_or_init(|| {
        Arc::new(
            Eval::with_weight_files(None, None).expect("embedded evaluation weights must load"),
        )
    })
    .clone()
}

fn engine(n_threads: usize) -> Engine {
    Engine::from_eval(shared_eval(), TEST_TT_MB_SIZE, Some(n_threads))
}

fn open_game(n_threads: usize) -> (Engine, GameId) {
    let engine = engine(n_threads);
    let game = engine.open();
    (engine, game)
}

fn score(result: &SearchResult) -> i32 {
    result
        .score()
        .expect("expected best move")
        .to_disc_diff()
        .value()
}

/// Solves `board_str` with `n_threads` and asserts the exact score.
fn assert_parallel_solve(board_str: &str, side: PlayerColor, n_threads: usize, expected: i32) {
    let (engine, game) = open_game(n_threads);
    let board = Board::from_string(board_str, side).unwrap();
    let options = SearchRunOptions::with_level(Level::perfect());
    let result = engine.search(game, &board, &options);
    assert_eq!(score(&result), expected, "threads={n_threads}");
}

#[test]
fn parallel_solve_matches_known_score_20_empties() {
    assert_parallel_solve(BOARD_20_EMPTIES, PlayerColor::Black, 4, 6);
}

#[test]
fn parallel_solve_with_more_threads_than_moves_matches_known_scores() {
    for n_threads in [16, 32] {
        assert_parallel_solve(BOARD_20_EMPTIES, PlayerColor::Black, n_threads, 6);
        assert_parallel_solve(BOARD_16_EMPTIES, PlayerColor::Black, n_threads, 8);
    }
}

#[test]
fn parallel_solve_reused_search_instance_is_consistent() {
    let (engine, game) = open_game(4);
    let board = Board::from_string(BOARD_16_EMPTIES, PlayerColor::Black).unwrap();
    assert_eq!(board.empty_count(), 16);
    let options = SearchRunOptions::with_level(Level::perfect());

    // The second run hits a warm transposition table.
    for run in 0..2 {
        let result = engine.search(game, &board, &options);
        assert_eq!(score(&result), 8, "run={run}");
    }
}

#[test]
fn timed_search_terminates_within_deadline_margin() {
    let (engine, game) = open_game(4);
    with_watchdog(
        "timed_search_terminates_within_deadline_margin",
        move || {
            let board = Board::new().make_move(Square::F5);
            let options = SearchRunOptions::with_time(TimeControlMode::Byoyomi {
                time_per_move_ms: 200,
            });

            let start = Instant::now();
            let result = engine.search(game, &board, &options);
            let elapsed = start.elapsed();

            // Generous margin: this guards against a hung abort/timer, not
            // time-management precision.
            assert!(
                elapsed < Duration::from_secs(5),
                "timed search took {elapsed:?}"
            );
            assert!(result.score().is_some(), "expected a best move");
            assert!(result.n_nodes() > 0);
        },
    );
}

/// Full-width midgame search must return the same score for any thread count:
/// with ProbCut disabled, LMR is disabled too, and aspiration windows
/// re-search until the score is strictly inside the window, so the root score
/// at the final depth is the exact minimax value.
#[test]
fn parallel_midgame_score_matches_single_threaded() {
    const DEPTH: u32 = 8;
    let options = SearchRunOptions::with_level(Level::uniform(DEPTH, 0)).disable_probcut();
    let (single_engine, single) = open_game(1);
    let (parallel_engine, parallel) = open_game(4);

    for moves in ["f5", "f5d6", "f5f6", "f5f6e6"] {
        let board = Square::parse_sequence(moves)
            .unwrap()
            .into_iter()
            .fold(Board::new(), |board, sq| board.make_move(sq));

        let expected = single_engine.search(single, &board, &options);
        let actual = parallel_engine.search(parallel, &board, &options);

        for result in [&expected, &actual] {
            assert_eq!(result.depth(), DEPTH, "moves={moves}");
            assert!(result.n_nodes() > 0, "moves={moves}");
        }
        assert_eq!(actual.score(), expected.score(), "moves={moves}");
    }
}

/// An infinite search (GGS ponder) has no time to bank, so a forced move must
/// keep deepening until stopped.
#[test]
fn infinite_search_keeps_deepening_a_forced_move() {
    let (engine, game) = open_game(4);
    let stop = StopToken::new();
    let callback_stop = stop.clone();
    let board = Square::parse_sequence("d3e3f6c2d2c3f2f3b2g1g2d1e1f1f4h3")
        .unwrap()
        .into_iter()
        .fold(Board::new(), |board, sq| board.make_move(sq));
    assert_eq!(board.legal_moves().count(), 1);

    let options = SearchRunOptions::with_time(TimeControlMode::Infinite)
        .stop_token(stop)
        .callback(move |progress| {
            if progress.depth > 4 {
                callback_stop.stop();
            }
        });
    let result = engine.search(game, &board, &options);

    assert!(result.depth() > 4, "stopped at depth {}", result.depth());
}

#[test]
fn fixed_depth_search_reuses_pool_after_stopping_midgame_helpers() {
    let shared = engine(4);
    let timed = shared.open();
    let parallel = shared.open();
    let (single_engine, single) = open_game(1);
    with_watchdog(
        "fixed_depth_search_reuses_pool_after_stopping_midgame_helpers",
        move || {
            let board = Board::new().make_move(Square::F5);
            let stop = StopToken::new();
            let callback_stop = stop.clone();
            let options = SearchRunOptions::with_time(TimeControlMode::Infinite)
                .stop_token(stop)
                .callback(move |progress| {
                    if progress.depth >= 5 {
                        callback_stop.stop();
                    }
                });
            let stopped = shared.search(timed, &board, &options);
            let best_move = stopped.best_move().unwrap();
            assert!(board.legal_moves().contains(best_move));

            let next = board.make_move(best_move);
            let fixed = SearchRunOptions::with_level(Level::uniform(5, 0)).disable_probcut();
            let reused = shared.search(parallel, &next, &fixed);
            assert_eq!(reused.depth(), 5);
            assert_eq!(
                reused.score(),
                single_engine.search(single, &next, &fixed).score()
            );
        },
    );
}

/// Two engines over one copy of the networks search concurrently; both
/// solves must stay exact.
#[test]
fn concurrent_engines_over_one_eval_solve_correctly() {
    let options = SearchRunOptions::with_level(Level::perfect());

    std::thread::scope(|s| {
        let first = s.spawn(|| {
            let (engine, game) = open_game(2);
            let board = Board::from_string(BOARD_20_EMPTIES, PlayerColor::Black).unwrap();
            score(&engine.search(game, &board, &options))
        });
        let second = s.spawn(|| {
            let (engine, game) = open_game(2);
            let board = Board::from_string(BOARD_16_EMPTIES, PlayerColor::Black).unwrap();
            score(&engine.search(game, &board, &options))
        });
        assert_eq!(first.join().unwrap(), 6);
        assert_eq!(second.join().unwrap(), 8);
    });
}

/// Two games of one engine searched from two threads take turns on its
/// pool; both solves must stay exact.
#[test]
fn concurrent_games_of_one_engine_take_turns() {
    let shared = engine(2);
    let first = shared.open();
    let second = shared.open();
    with_watchdog("concurrent_games_of_one_engine_take_turns", move || {
        let options = SearchRunOptions::with_level(Level::perfect());
        std::thread::scope(|s| {
            let first = s.spawn(|| {
                let board = Board::from_string(BOARD_20_EMPTIES, PlayerColor::Black).unwrap();
                score(&shared.search(first, &board, &options))
            });
            let second = s.spawn(|| {
                let board = Board::from_string(BOARD_16_EMPTIES, PlayerColor::Black).unwrap();
                score(&shared.search(second, &board, &options))
            });
            assert_eq!(first.join().unwrap(), 6);
            assert_eq!(second.join().unwrap(), 8);
        });
    });
}

/// Games of one engine share its pool but keep their own transposition
/// tables, so searches taking turns on the pool stay exact.
#[test]
fn games_of_one_engine_search_in_turn() {
    let shared = engine(2);
    let first = shared.open();
    let second = shared.open();

    let options = SearchRunOptions::with_level(Level::perfect());
    let board_20 = Board::from_string(BOARD_20_EMPTIES, PlayerColor::Black).unwrap();
    let board_16 = Board::from_string(BOARD_16_EMPTIES, PlayerColor::Black).unwrap();
    for _ in 0..2 {
        assert_eq!(score(&shared.search(first, &board_20, &options)), 6);
        assert_eq!(score(&shared.search(second, &board_16, &options)), 8);
    }
}
