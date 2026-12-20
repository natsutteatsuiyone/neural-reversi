use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

fn search(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_search-test"))
        .current_dir(dir)
        .args(["--problem-dir", ".", "--threads", "1", "--hash-size", "1"])
        .args(args)
        .output()
        .unwrap()
}

fn stdout(result: Output) -> String {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap()
}

#[test]
fn explicit_missing_problem_fails_even_if_another_set_exists() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let result = search(
        &fixtures,
        &[
            "--problem",
            "initial",
            "--problem",
            "missing",
            "--depth",
            "1",
        ],
    );
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("missing"));
    assert!(result.stdout.is_empty());
}

#[test]
fn compare_matches_reordered_positions_and_rejects_incompatible_runs() {
    let dir = std::env::temp_dir().join(format!("search-test-baseline-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let input = dir.join("sample.obf");
    let file = dir.join("baseline.json");
    let white = "---X-X--X-XXXX--XXXXOXXXXXXOOOOOXXOXXXO-XOXXXXO-XOOXXX--XOOXXO-- O; E1:+8; H2:+4;";
    let pass = "-------O----X--O---XXXXO--XOXXOOXXXOOXOOXXXOXOXO-XXXXXOO-OOOOOOO X; PS:-50;";
    fs::write(&input, format!("{white}\n{pass}\n")).unwrap();
    let saved = stdout(search(
        &dir,
        &[
            "--depth",
            "2",
            "--solve-reference",
            "--save",
            "baseline.json",
        ],
    ));
    assert!(!saved.contains("Baseline comparison"));
    assert!(saved.contains("Statistics (vs OBF)"));
    assert!(saved.contains("Endgame Levels (vs exact solve)"));
    assert!(saved.contains("Incomplete exact solves: 2/2"));
    let mut data: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    assert_eq!(data["schema_version"], 1);
    assert_eq!(data["settings"]["threads"], 1);
    assert_eq!(data["settings"]["depth"], 2);
    let cases = data["cases"].as_array_mut().unwrap();
    assert_eq!(cases.len(), 2);
    assert_eq!(cases[0]["position"], &white[..66]);
    assert_eq!(cases[0]["labels"]["E1"], 8);
    assert!(cases[0]["counters"]["tt_probes"].is_u64());
    assert_eq!(cases[1]["pv"][0], "PS");

    // Force a node regression on the white position, now at line 3.
    cases[0]["nodes"] = 1.into();
    cases[0]["pv"][0] = "H2".into();
    cases[0]["score"] = (1.0 / 256.0).into();
    cases[1]["score"] = (-1.0 / 256.0).into();
    fs::write(&file, serde_json::to_vec(&data).unwrap()).unwrap();
    fs::write(&input, format!("{pass}\n\n{white}\n")).unwrap();
    let compare = |depth| {
        search(
            &dir,
            &[
                "--depth",
                depth,
                "--solve-reference",
                "--compare",
                "baseline.json",
            ],
        )
    };
    let report = stdout(compare("2"));
    let (_, table) = report.split_once("Baseline comparison").unwrap();
    let baseline = |metric: &str| {
        table
            .lines()
            .find(|line| line.starts_with(metric))
            .unwrap()
            .split('|')
            .nth(2)
            .unwrap()
            .trim()
    };
    assert_eq!(baseline("| Best move"), "0.00%");
    assert_eq!(baseline("| MAE"), "29.000");
    assert_eq!(baseline("| W/D/L flips"), "0");
    let (_, regressions) = table.split_once("Largest node regressions").unwrap();
    assert!(regressions.contains("sample #3"), "{regressions}");
    let mismatch = compare("3");
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("depth"));
    fs::write(&input, format!("{pass}\n{pass}\n")).unwrap();
    assert!(!compare("2").status.success());
    fs::remove_dir_all(dir).unwrap();
}
