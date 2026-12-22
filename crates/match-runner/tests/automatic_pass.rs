use std::fs;
use std::io;
use std::process::Command;

use reversi_core::{game_state::GameState, player_color::PlayerColor, square::Square};

const ENGINE_ENV: &str = "MATCH_RUNNER_TEST_PASS_ENGINE";

/// Minimal GTP engine driven by this test binary to exercise `match-runner`'s
/// forced-pass synchronization across engine conventions:
/// - `explicit`: does not auto-pass; requires `play <color> pass` on a forced pass.
/// - `legacy_v5`: auto-passes in `make_move` and rejects `play <color> pass` with
///   `? pass not allowed when legal moves exist` (Neural Reversi v3..v5).
/// - `legacy_v6`: auto-passes in `make_move` and rejects `play <color> pass` with
///   `? wrong color, expected <b|w>` (Neural Reversi v6.0..v6.3).
/// - `broken`: rejects `play <color> pass` with an unrelated `? internal error`.
fn run_fake_engine(mode: &str) {
    let mut game = GameState::new();
    let mut explicit_board = *game.board();
    let mut explicit_side = game.side_to_move();
    let mut genmoves_in_game = 0usize;
    println!();

    for line in io::stdin().lines() {
        let line = line.unwrap();
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        let response = match parts[0] {
            "name" => format!("= fake-{mode}"),
            "version" => "= 1.0".to_string(),
            "clear_board" => {
                game = GameState::new();
                explicit_board = *game.board();
                explicit_side = game.side_to_move();
                genmoves_in_game = 0;
                "=".to_string()
            }
            "play" => {
                let color = parse_color(parts[1]);
                let mv = parts[2];
                match mode {
                    "explicit" => {
                        if color != explicit_side {
                            format!("? wrong color, expected {}", short_color(explicit_side))
                        } else if mv.eq_ignore_ascii_case("pass") {
                            if explicit_board.has_legal_moves() {
                                "? pass not allowed when legal moves exist".to_string()
                            } else {
                                explicit_board = explicit_board.switch_players();
                                explicit_side = explicit_side.opposite();
                                "=".to_string()
                            }
                        } else {
                            let sq: Square = mv.parse().unwrap();
                            if !explicit_board.is_legal_move(sq) {
                                "? illegal move".to_string()
                            } else {
                                explicit_board = explicit_board.make_move(sq);
                                explicit_side = explicit_side.opposite();
                                "=".to_string()
                            }
                        }
                    }
                    "legacy_v5" => {
                        if mv.eq_ignore_ascii_case("pass") {
                            if !game.board().has_legal_moves() {
                                game.make_pass().unwrap();
                                "=".to_string()
                            } else {
                                "? pass not allowed when legal moves exist".to_string()
                            }
                        } else if color != game.side_to_move() {
                            format!(
                                "? wrong color, expected {}",
                                short_color(game.side_to_move())
                            )
                        } else {
                            let sq: Square = mv.parse().unwrap();
                            game.make_move(sq).unwrap();
                            "=".to_string()
                        }
                    }
                    "legacy_v6" => {
                        if color != game.side_to_move() {
                            format!(
                                "? wrong color, expected {}",
                                short_color(game.side_to_move())
                            )
                        } else if mv.eq_ignore_ascii_case("pass") {
                            if game.board().has_legal_moves() {
                                "? pass not allowed when legal moves exist".to_string()
                            } else {
                                game.make_pass().unwrap();
                                "=".to_string()
                            }
                        } else {
                            let sq: Square = mv.parse().unwrap();
                            game.make_move(sq).unwrap();
                            "=".to_string()
                        }
                    }
                    "broken" => {
                        if mv.eq_ignore_ascii_case("pass") {
                            "? internal error".to_string()
                        } else {
                            let sq: Square = mv.parse().unwrap();
                            game.make_move(sq).unwrap();
                            "=".to_string()
                        }
                    }
                    other => panic!("unknown mode: {other}"),
                }
            }
            "genmove" => {
                let color = parse_color(parts[1]);
                let (board, current_side) = if mode == "explicit" {
                    (&explicit_board, explicit_side)
                } else {
                    (game.board(), game.side_to_move())
                };
                if color != current_side {
                    format!("? wrong color, expected {}", short_color(current_side))
                } else if board.is_legal_move(Square::C1) {
                    // From `d3c3b3b2f5a3a1`, playing `c1` triggers a forced pass on the
                    // opponent so `execute_move` -> `sync_automatic_pass` is exercised too.
                    if mode == "explicit" {
                        explicit_board = explicit_board.make_move(Square::C1);
                        explicit_side = explicit_side.opposite();
                    } else {
                        game.make_move(Square::C1).unwrap();
                    }
                    "= c1".to_string()
                } else if genmoves_in_game == 0
                    && let Some(sq) = board.legal_moves().iter().next()
                {
                    // Play one real move after the forced pass so the opponent also
                    // validates it via `play`, proving both engines stayed in sync.
                    genmoves_in_game += 1;
                    if mode == "explicit" {
                        explicit_board = explicit_board.make_move(sq);
                        explicit_side = explicit_side.opposite();
                    } else {
                        game.make_move(sq).unwrap();
                    }
                    format!("= {sq}")
                } else {
                    "= resign".to_string()
                }
            }
            "quit" => {
                println!("=\n");
                break;
            }
            _ => "?".to_string(),
        };
        println!("{response}\n");
    }
}

fn parse_color(token: &str) -> PlayerColor {
    match token.to_ascii_lowercase().as_str() {
        "b" | "black" => PlayerColor::Black,
        "w" | "white" => PlayerColor::White,
        other => panic!("unexpected color: {other}"),
    }
}

fn short_color(color: PlayerColor) -> &'static str {
    match color {
        PlayerColor::Black => "b",
        PlayerColor::White => "w",
    }
}

#[test]
#[ignore]
fn fake_explicit_engine() {
    if std::env::var(ENGINE_ENV).is_ok() {
        run_fake_engine("explicit");
    }
}

#[test]
#[ignore]
fn fake_legacy_v5_engine() {
    if std::env::var(ENGINE_ENV).is_ok() {
        run_fake_engine("legacy_v5");
    }
}

#[test]
#[ignore]
fn fake_legacy_v6_engine() {
    if std::env::var(ENGINE_ENV).is_ok() {
        run_fake_engine("legacy_v6");
    }
}

#[test]
#[ignore]
fn fake_broken_engine() {
    if std::env::var(ENGINE_ENV).is_ok() {
        run_fake_engine("broken");
    }
}

fn engine_command(helper_test: &str) -> String {
    format!(
        "\"{}\" --exact {helper_test} --nocapture --ignored",
        std::env::current_exe().unwrap().display()
    )
}

#[test]
fn forced_pass_syncs_explicit_and_legacy_auto_pass_engines() {
    // Opening 1 triggers a forced pass inside `apply_opening_moves` (after `c1`).
    // Opening 2 lets `genmove` play `c1`, triggering a forced pass inside `execute_move`.
    let opening_path = std::env::temp_dir().join(format!(
        "match-runner-forced-pass-{}.txt",
        rand::random::<u64>()
    ));
    fs::write(&opening_path, "d3c3b3b2f5a3a1c1\nd3c3b3b2f5a3a1\n").unwrap();

    for (engine1, engine2) in [
        ("fake_explicit_engine", "fake_legacy_v5_engine"),
        ("fake_explicit_engine", "fake_legacy_v6_engine"),
        ("fake_legacy_v5_engine", "fake_legacy_v6_engine"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_match-runner"))
            .args([
                "--engine1",
                &engine_command(engine1),
                "--engine2",
                &engine_command(engine2),
                "--opening-file",
            ])
            .arg(&opening_path)
            .args(["--move-timeout", "5"])
            .env(ENGINE_ENV, "1")
            .env("NO_COLOR", "1")
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{engine1} vs {engine2} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("Games: 4"), "{stdout}");
    }

    let broken = Command::new(env!("CARGO_BIN_EXE_match-runner"))
        .args([
            "--engine1",
            &engine_command("fake_explicit_engine"),
            "--engine2",
            &engine_command("fake_broken_engine"),
            "--opening-file",
        ])
        .arg(&opening_path)
        .args(["--move-timeout", "5"])
        .env(ENGINE_ENV, "1")
        .env("NO_COLOR", "1")
        .output()
        .unwrap();

    assert!(!broken.status.success(), "unrelated pass error must fail");
    let stderr = String::from_utf8_lossy(&broken.stderr);
    assert!(stderr.contains("? internal error"), "{stderr}");

    let _ = fs::remove_file(&opening_path);
}
