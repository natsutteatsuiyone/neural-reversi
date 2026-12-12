use std::fs;
use std::process::{Command, Output};

use reversi_core::eval::{EVAL_FILE_NAME, EVAL_SM_FILE_NAME};
use reversi_core::probcut::VERIFY_DEPTH;

fn run_fit(name: &str, rows: &str) -> Output {
    let path = std::env::temp_dir().join(format!(
        "neural-reversi-endgame-fit-{name}-{}.csv",
        std::process::id()
    ));
    fs::write(
        &path,
        format!(
            "# weights={EVAL_FILE_NAME},{EVAL_SM_FILE_NAME}\n\
             game,empties,s0,s{VERIFY_DEPTH},exact,beta,selectivity,cut_node,total_mobility,empty_corners,engine_cut,replayed_cut\n{rows}"
        ),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_datagen"))
        .arg("fit-endgame-probcut")
        .arg("--input")
        .arg(&path)
        .output()
        .unwrap();
    fs::remove_file(path).unwrap();
    output
}

#[test]
fn empty_fit_exits_with_an_input_error_without_panicking() {
    let output = run_fit("empty", "");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("no samples in the fitting folds"),
        "{stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
}

#[test]
fn fit_emits_both_weight_names_and_ignores_rows_below_the_probcut_threshold() {
    let rows = "1,13,0,1,2,0,1,0,12,2,0,0\n\
                1,13,2,3,-2,1,1,1,10,3,0,0\n\
                2,14,1,2,4,0,1,0,16,2,0,0\n\
                2,15,3,4,2,1,1,1,14,1,0,0\n";
    let output = run_fit("current", rows);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let block = String::from_utf8(output.stdout).unwrap();
    assert!(block.contains(&format!(
        "pub const ENDGAME_PROBCUT_WEIGHTS: &str = \"{EVAL_FILE_NAME}\";"
    )));
    assert!(block.contains(&format!(
        "pub const ENDGAME_PROBCUT_SMALL_WEIGHTS: &str = \"{EVAL_SM_FILE_NAME}\";"
    )));
    assert!(block.contains("const ENDGAME_VERIFY_MODEL: VerifyModel"));

    let mixed = run_fit("mixed", &format!("{rows}3,12,-20,12,-20,0,1,1,8,1,1,1\n"));
    assert!(
        mixed.status.success(),
        "{}",
        String::from_utf8_lossy(&mixed.stderr)
    );
    assert_eq!(mixed.stdout, block.as_bytes());
}
