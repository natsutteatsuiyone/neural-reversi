use std::process::Command;

#[cfg(unix)]
#[test]
fn relative_engine_path_is_resolved_before_changing_working_directory() {
    let engine = r#"bin/sh -c 'read -r cmd && [ . -ef /bin ] && printf "? reached engine\n\n"'"#;
    let output = Command::new(env!("CARGO_BIN_EXE_match-runner"))
        .current_dir("/")
        .args(["--engine1", engine, "--engine2", engine])
        .args([
            "--ggs-random-discs",
            "4",
            "--pairs",
            "1",
            "--move-timeout",
            "5",
        ])
        .output()
        .unwrap();

    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("? reached engine"), "{stderr}");
}

#[test]
fn missing_engine_reports_io_error_without_debug_formatting() {
    let missing_engine = std::env::temp_dir().join(format!(
        "neural-reversi-missing-engine-{}",
        std::process::id()
    ));
    assert!(!missing_engine.exists());
    let engine_command = format!("\"{}\"", missing_engine.display());
    let output = Command::new(env!("CARGO_BIN_EXE_match-runner"))
        .args(["--engine1", &engine_command, "--engine2", &engine_command])
        .args(["--ggs-random-discs", "4", "--pairs", "1", "--seed", "1"])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.starts_with("Error: IO error: "), "{stderr}");
    assert!(!stderr.contains("Os {"), "{stderr}");
}

#[test]
fn invalid_sprt_config_fails_before_spawning_engines() {
    let missing_engine = std::env::temp_dir().join(format!(
        "neural-reversi-missing-engine-sprt-{}",
        std::process::id()
    ));
    let engine_command = format!("\"{}\"", missing_engine.display());
    let output = Command::new(env!("CARGO_BIN_EXE_match-runner"))
        .args(["--engine1", &engine_command, "--engine2", &engine_command])
        .args(["--ggs-random-discs", "4", "--pairs", "1", "--seed", "1"])
        .args(["--sprt", "--sprt-elo0", "10", "--sprt-elo1", "5"])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.starts_with("Error: Configuration error: "),
        "{stderr}"
    );
}
