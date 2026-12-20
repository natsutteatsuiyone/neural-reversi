//! Test cases and OBF (Othello Board Format) file loading.
//!
//! Per-line parsing lives in [`reversi_core::obf`]; this module wraps the
//! parsed [`ObfPosition`] in a [`TestCase`] (line number + invariant that
//! test data is present), and handles file/directory/preset discovery.

use std::path::{Path, PathBuf};

use reversi_core::{board::Board, obf::ObfPosition, player_color::PlayerColor, square::Square};

/// A single test case: an [`ObfPosition`] tagged with its source line number.
#[derive(Debug, Clone)]
pub struct TestCase {
    pub line_number: usize,
    position: ObfPosition,
    expected_score: i32,
}

impl TestCase {
    /// Wrap an [`ObfPosition`] as a test case. Errors if the position carries
    /// no test data.
    pub(crate) fn new(line_number: usize, position: ObfPosition) -> Result<Self, String> {
        let expected_score = position
            .expected_score()
            .ok_or_else(|| "No valid moves found".to_string())?;
        Ok(Self {
            line_number,
            position,
            expected_score,
        })
    }

    pub fn is_pass(&self) -> bool {
        self.position.is_pass()
    }

    pub fn board(&self) -> Board {
        self.position.board
    }

    pub fn side_to_move(&self) -> PlayerColor {
        self.position.side_to_move
    }

    pub fn expected_score(&self) -> i32 {
        self.expected_score
    }

    pub fn rank_of(&self, sq: Square) -> Option<usize> {
        self.position.rank_of(sq)
    }

    pub fn expected_score_for_move(&self, sq: Square) -> Option<i32> {
        self.position.score_of(sq)
    }

    /// Comma-separated list of best moves (those tied with the highest score).
    ///
    /// Uses `Debug` formatting (uppercase, e.g. `E6`) to match the PV
    /// output produced elsewhere in `search-test`.
    pub fn best_moves_str(&self) -> String {
        self.position
            .best_moves()
            .map(|sq| format!("{sq:?}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Expected-move column string: `"PS"` for pass positions, otherwise
    /// [`best_moves_str`](Self::best_moves_str).
    pub fn expected_moves_str(&self) -> String {
        if self.is_pass() {
            "PS".to_string()
        } else {
            self.best_moves_str()
        }
    }
}

/// A named collection of test cases loaded from a single OBF file.
pub struct ProblemSet {
    pub name: String,
    pub cases: Vec<TestCase>,
}

/// Load `.obf` files matching the given specifiers. Each specifier is either
/// a preset name (`fforum`, `hard-20`, ...) or a file path ending in `.obf`.
pub fn load_problems(specifiers: &[String], problem_dir: &Path) -> Result<Vec<ProblemSet>, String> {
    specifiers
        .iter()
        .flat_map(|spec| resolve_specifier(spec, problem_dir))
        .map(|path| load_problem_set(&path))
        .collect()
}

/// Load every `.obf` file in `problem_dir`, sorted by filename.
pub fn load_all_problems(problem_dir: &Path) -> Vec<ProblemSet> {
    let read_dir = match std::fs::read_dir(problem_dir) {
        Ok(rd) => rd,
        Err(e) => {
            eprintln!(
                "Warning: Cannot read problem directory {}: {e}",
                problem_dir.display()
            );
            return Vec::new();
        }
    };
    let mut entries: Vec<_> = read_dir
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.extension().and_then(|e| e.to_str()) == Some("obf")).then_some(path)
        })
        .collect();
    entries.sort();

    entries
        .iter()
        .filter_map(|path| match load_problem_set(path) {
            Ok(set) => Some(set),
            Err(e) => {
                eprintln!("Warning: {e}");
                None
            }
        })
        .collect()
}

fn load_problem_set(path: &Path) -> Result<ProblemSet, String> {
    let cases = parse_obf_file(path)?;
    if cases.is_empty() {
        return Err(format!("No test cases found in {}", path.display()));
    }
    Ok(ProblemSet {
        name: path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        cases,
    })
}

fn resolve_specifier(spec: &str, problem_dir: &Path) -> Vec<PathBuf> {
    if spec.ends_with(".obf") {
        let direct = Path::new(spec);
        if direct.exists() {
            return vec![direct.to_path_buf()];
        }
        return vec![problem_dir.join(spec)];
    }

    if spec == "fforum" {
        return [
            "fforum-1-19.obf",
            "fforum-20-39.obf",
            "fforum-40-59.obf",
            "fforum-60-79.obf",
        ]
        .iter()
        .map(|name| problem_dir.join(name))
        .collect();
    }

    vec![problem_dir.join(format!("{spec}.obf"))]
}

fn parse_obf_file(path: &Path) -> Result<Vec<TestCase>, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;

    let mut cases = Vec::new();
    for (line_idx, line) in content.lines().enumerate() {
        let line_number = line_idx + 1;
        let report = |e: String| format!("{}:{line_number}: {e}", path.display());
        let Some(pos) = ObfPosition::parse(line).map_err(|e| report(e.to_string()))? else {
            continue;
        };
        let case = TestCase::new(line_number, pos).map_err(report)?;
        if case.board().is_game_over() {
            eprintln!(
                "Warning: {}:{line_number}: skipping finished game",
                path.display()
            );
            continue;
        }
        cases.push(case);
    }
    Ok(cases)
}

/// Find the problem directory by searching, in order:
/// 1. `<exe-dir>/problem`
/// 2. `./problem`
/// 3. `$SEARCH_TEST_PROBLEM_DIR`
pub fn find_problem_dir() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent().map(|p| p.join("problem"))
        && dir.is_dir()
    {
        return Some(dir);
    }

    let cwd = PathBuf::from("problem");
    if cwd.is_dir() {
        return Some(cwd);
    }

    if let Ok(dir) = std::env::var("SEARCH_TEST_PROBLEM_DIR") {
        let path = PathBuf::from(dir);
        if path.is_dir() {
            return Some(path);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "neural-reversi-search-test-{name}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn write(&self, file_name: &str, contents: &str) -> PathBuf {
            let path = self.path.join(file_name);
            fs::write(&path, contents).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    const INITIAL_OBF_SCORED: &str =
        "---------------------------OX------XO--------------------------- X; D3:+2; C4:+2; E6:-4;";
    const INITIAL_OBF_NO_MOVES: &str =
        "---------------------------OX------XO--------------------------- X;";
    const PASS_OBF: &str =
        "-OXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX O; PS:-64;";

    #[test]
    fn test_case_new_rejects_positions_without_scores_and_formats_ties_and_pass() {
        let empty = ObfPosition::parse(INITIAL_OBF_NO_MOVES).unwrap().unwrap();
        assert!(TestCase::new(1, empty).is_err());

        let pos = ObfPosition::parse(INITIAL_OBF_SCORED).unwrap().unwrap();
        let case = TestCase::new(7, pos).unwrap();
        assert_eq!(case.line_number, 7);
        assert!(!case.is_pass());
        assert_eq!(case.side_to_move(), PlayerColor::Black);
        assert_eq!(case.expected_score(), 2);
        assert_eq!(case.expected_score_for_move(Square::D3), Some(2));
        assert_eq!(case.expected_score_for_move(Square::E6), Some(-4));
        assert_eq!(case.rank_of(Square::D3), Some(0));
        assert_eq!(case.rank_of(Square::C4), Some(0));
        assert_eq!(case.best_moves_str(), "D3,C4");
        assert_eq!(case.expected_moves_str(), "D3,C4");

        let pass_pos = ObfPosition::parse(PASS_OBF).unwrap().unwrap();
        let pass_case = TestCase::new(3, pass_pos).unwrap();
        assert!(pass_case.is_pass());
        assert_eq!(pass_case.expected_score(), -64);
        assert_eq!(pass_case.expected_moves_str(), "PS");
    }

    #[test]
    fn parse_obf_file_skips_blank_lines_and_reports_line_numbers_on_error() {
        let dir = TempDir::new("parse-obf");
        let terminal = "-X--------X---XX---XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX O; -64;";
        let valid = dir.write(
            "valid.obf",
            &format!("\n% comment\n{INITIAL_OBF_SCORED}\n{terminal}\n{PASS_OBF}\n"),
        );
        let cases = parse_obf_file(&valid).unwrap();
        assert_eq!(cases.len(), 2);
        assert_eq!(cases[0].line_number, 3);
        assert_eq!(cases[1].line_number, 5);

        let missing_scores = dir.write("missing.obf", &format!("\n{INITIAL_OBF_NO_MOVES}\n"));
        let err = parse_obf_file(&missing_scores).unwrap_err();
        assert!(err.contains(":2:"), "expected line number in error: {err}");
        assert!(err.contains("No valid moves found"), "{err}");
    }

    #[test]
    fn load_problems_and_load_all_problems_resolve_presets_paths_and_sort() {
        let dir = TempDir::new("load-problems");
        let direct = dir.write("direct.obf", INITIAL_OBF_SCORED);
        dir.write("fforum-1-19.obf", INITIAL_OBF_SCORED);
        dir.write("fforum-20-39.obf", PASS_OBF);
        dir.write("alpha.obf", INITIAL_OBF_SCORED);
        dir.write("ignored.txt", "not an obf");
        dir.write("broken.obf", INITIAL_OBF_NO_MOVES);

        // Explicit requests must never silently drop part of the suite.
        for invalid in ["fforum", "broken", "nonexistent.obf"] {
            assert!(load_problems(&["alpha".into(), invalid.into()], &dir.path).is_err());
        }
        dir.write("fforum-40-59.obf", INITIAL_OBF_SCORED);
        dir.write("fforum-60-79.obf", INITIAL_OBF_SCORED);
        let loaded = load_problems(
            &[
                "fforum".to_string(),
                "alpha".to_string(),
                direct.to_string_lossy().into_owned(),
            ],
            &dir.path,
        )
        .unwrap();
        let names: Vec<_> = loaded.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "fforum-1-19",
                "fforum-20-39",
                "fforum-40-59",
                "fforum-60-79",
                "alpha",
                "direct"
            ]
        );

        // `load_all_problems` sorts `.obf` files, ignores non-`.obf` files, and skips invalid ones.
        let all = load_all_problems(&dir.path);
        let all_names: Vec<_> = all.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            all_names,
            vec![
                "alpha",
                "direct",
                "fforum-1-19",
                "fforum-20-39",
                "fforum-40-59",
                "fforum-60-79"
            ]
        );

        // Unreadable directory returns empty list without panicking.
        assert!(load_all_problems(&dir.path.join("no-such-dir")).is_empty());
    }
}
