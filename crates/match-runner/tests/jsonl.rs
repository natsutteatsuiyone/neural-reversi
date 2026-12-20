use std::fs;
use std::io;
use std::process::Command;

use serde_json::Value;

const STOP: &str = "MATCH_RUNNER_TEST_STOP_AT";

// Run this test binary as both GTP engines. Each black player resigns, so
// each completed synchro match is a draw regardless of the generated board.
fn resigning_engine(stop_at: usize) {
    assert_ne!(stop_at, 0, "a completed match started an engine");
    let mut game = 0;
    println!();
    for line in io::stdin().lines() {
        let line = line.unwrap();
        let response = match line.split_whitespace().next().unwrap() {
            "name" => "= resigning",
            "version" if stop_at == 1 => "= changed",
            "known_command" => "= true",
            "clear_board" => {
                game += 1;
                if game == stop_at {
                    "? interrupted"
                } else {
                    "="
                }
            }
            "genmove" => "= resign",
            _ => "=",
        };
        println!("{response}\n");
    }
}

fn match_command(stop: &str) -> Command {
    let engine = format!(
        "\"{}\" --exact resume_preserves_pending_game_seed_and_sprt_stop --nocapture",
        std::env::current_exe().unwrap().display()
    );
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_match-runner"));
    cmd.args(["--engine1", &engine, "--engine2", &engine])
        .args(["--move-timeout", "5"])
        .env(STOP, stop)
        .env("NO_COLOR", "1");
    cmd
}

#[test]
fn resume_preserves_pending_game_seed_and_sprt_stop() {
    if let Ok(value) = std::env::var(STOP) {
        return resigning_engine(value.parse().unwrap());
    }

    let log = std::env::temp_dir().join(format!("match-{}.jsonl", rand::random::<u64>()));
    let run = |flag: &str, stop: &str, extra: &[&str]| {
        match_command(stop)
            .args(["--ggs-random-discs", "4", "--pairs", "16"])
            .args(["--sprt", "--sprt-elo0", "0", "--sprt-elo1", "200"])
            .args(["--sprt-alpha", "0.011000000000000001"])
            .arg(flag)
            .arg(&log)
            .args(extra)
            .output()
            .unwrap()
    };
    let interrupted = run("--jsonl", "4", &[]);
    let error = String::from_utf8_lossy(&interrupted.stderr);
    assert!(error.contains("interrupted"), "{error}");
    let prefix = fs::read_to_string(&log).unwrap();
    assert_eq!(prefix.lines().count(), 4);
    assert!(!run("--jsonl", "0", &[]).status.success());
    assert_eq!(fs::read_to_string(&log).unwrap(), prefix);

    let torn = format!(r#"{prefix}{{"type":"game","game":4,"pair":2,"score":-"#);
    fs::write(&log, &torn).unwrap();
    let changed = run("--resume", "0", &["--main-time", "10"]);
    assert!(String::from_utf8_lossy(&changed.stderr).contains("do not match"));
    assert_eq!(fs::read_to_string(&log).unwrap(), torn);
    let replaced = run("--resume", "1", &[]);
    assert!(String::from_utf8_lossy(&replaced.stderr).contains("names or versions"));
    assert_eq!(fs::read_to_string(&log).unwrap(), torn);
    let resumed = run("--resume", "6", &[]);
    assert!(resumed.status.success(), "{resumed:?}");
    let report = String::from_utf8(resumed.stdout).unwrap();
    assert!(
        report.contains("GGS synchro matches: 4 W: 0 L: 0 D: 4"),
        "{report}"
    );
    assert!(report.contains("Verdict: H0 accepted"), "{report}");
    let saved = fs::read_to_string(&log).unwrap();
    assert!(saved.starts_with(&prefix));
    let records: Vec<Value> = saved
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 9);
    assert_eq!(records[0]["version"], 2);
    assert!(records[0].get("openings").is_none());
    let seed = records[0]["seed"].as_u64().unwrap();
    assert!(report.contains(&format!("GGS random openings seed {seed}")));
    let bounds = report
        .lines()
        .find_map(|line| line.strip_prefix("SPRT bounds: "))
        .unwrap();
    assert!(bounds.starts_with("adjusted ("));
    assert!(
        report
            .lines()
            .any(|line| line.starts_with("games 8 ") && line.ends_with(bounds))
    );
    assert_eq!(records[3]["opening"], records[4]["opening"]);
    assert_eq!(records[4]["engine1_color"], "white");
    assert_eq!(records[4]["score"], 64);
    assert_eq!(records[4]["termination"], "resign");

    let replay = run("--resume", "0", &[]);
    assert!(replay.status.success(), "{replay:?}");
    assert!(String::from_utf8_lossy(&replay.stdout).contains("Verdict: H0 accepted"));
    assert_eq!(fs::read_to_string(&log).unwrap(), saved);

    let invalid = saved.replacen(r#""score":-64"#, r#""score":-62"#, 1);
    fs::write(&log, &invalid).unwrap();
    let replay = run("--resume", "0", &[]);
    assert!(String::from_utf8_lossy(&replay.stderr).contains("Invalid JSONL game 1"));
    assert_eq!(fs::read_to_string(&log).unwrap(), invalid);
    fs::remove_file(&log).unwrap();

    let unbroken = run("--jsonl", "9", &["--seed", &seed.to_string()]);
    assert!(unbroken.status.success(), "{unbroken:?}");
    assert_eq!(fs::read_to_string(&log).unwrap(), saved);
    fs::remove_file(log).unwrap();
}

#[test]
fn legacy_ggs_resume_checks_even_unplayed_positions() {
    // Version 1 stored all three positions for seed 7 before the first game.
    let openings = [
        "--X-X-----X-X-----XXXXX--OXOOOO---XXX-----OX-------------------- B",
        "-------------X----XOXO---XXOXXO---XOOOO---XXOX------------------ B",
        "-----------X------XXXO----XXOOO---XOXOX--OOOO-----X------------- B",
    ];
    let log = std::env::temp_dir().join(format!("match-{}.jsonl", rand::random::<u64>()));
    let run = |flag: &str, stop: &str| {
        match_command(stop)
            .args([
                "--ggs-random-discs",
                "20",
                "--pairs",
                "3",
                "--seed",
                "7",
                flag,
            ])
            .arg(&log)
            .output()
            .unwrap()
    };
    let interrupted = run("--jsonl", "2");
    assert!(String::from_utf8_lossy(&interrupted.stderr).contains("interrupted"));
    let saved = fs::read_to_string(&log).unwrap();
    let (header, first_game) = saved.split_once('\n').unwrap();
    let mut header: Value = serde_json::from_str(header).unwrap();
    header["version"] = 1.into();
    header["openings"] = serde_json::json!(openings);
    let legacy = format!("{header}\n{first_game}");
    let invalid = legacy.replace(openings[2], openings[0]);
    fs::write(&log, &invalid).unwrap();
    let rejected = run("--resume", "0");
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("openings do not match"));
    assert_eq!(fs::read_to_string(&log).unwrap(), invalid);

    fs::write(&log, &legacy).unwrap();
    let resumed = run("--resume", "6");
    assert!(resumed.status.success(), "{resumed:?}");
    let completed = fs::read_to_string(&log).unwrap();
    assert!(completed.starts_with(&legacy));
    assert_eq!(completed.lines().count(), 7);
    for (index, line) in completed.lines().skip(1).enumerate() {
        let record: Value = serde_json::from_str(line).unwrap();
        assert_eq!(record["opening"], openings[index / 2]);
    }
    fs::remove_file(log).unwrap();
}
