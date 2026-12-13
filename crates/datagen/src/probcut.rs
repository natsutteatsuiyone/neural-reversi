//! Shared ProbCut game-fold assignment, move replay, and reservoir sampling.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::Context;
use reversi_core::{
    board::Board, game_state::GameState, player_color::PlayerColor, square::Square,
};

pub(crate) const NUM_FOLDS: usize = 5;

/// Game fold kept out of every fit.
pub(crate) const HOLDOUT_FOLD: usize = NUM_FOLDS - 1;

/// Reservoir sampling across roots keeps late games eligible after the buffer fills.
#[cfg(feature = "trace")]
pub(crate) struct AttemptSample<T> {
    pub(crate) seen: usize,
    pub(crate) records: Vec<T>,
}

#[cfg(feature = "trace")]
impl<T> Default for AttemptSample<T> {
    fn default() -> Self {
        Self {
            seen: 0,
            records: Vec::new(),
        }
    }
}

#[cfg(feature = "trace")]
impl<T> AttemptSample<T> {
    pub(crate) fn add(&mut self, record: T, limit: usize, rng: &mut impl rand::Rng) {
        use rand::RngExt;

        self.seen += 1;
        if self.records.len() < limit {
            self.records.push(record);
        } else if let Some(slot) = self.records.get_mut(rng.random_range(0..self.seen)) {
            *slot = record;
        }
    }
}

#[must_use]
pub(crate) fn game_fold(game: u64) -> usize {
    // SplitMix64 gives stable, well-mixed folds even when game ids are
    // consecutive input line numbers.
    let mut value = game.wrapping_add(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((value ^ (value >> 31)) % NUM_FOLDS as u64) as usize
}

fn open_game_input(path: &Path) -> anyhow::Result<BufReader<File>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open input file '{}'", path.display()))?;
    Ok(BufReader::new(file))
}

fn read_game_lines(
    reader: impl BufRead,
    path: &Path,
    mut visit: impl FnMut(usize, &[Square]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for (line_index, line_result) in reader.lines().enumerate() {
        let game = line_index + 1;
        let line = line_result
            .with_context(|| format!("failed to read line {game} of '{}'", path.display()))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let moves =
            Square::parse_sequence(line).map_err(|e| anyhow::anyhow!("Line {game}: {e}"))?;
        visit(game, &moves).with_context(|| format!("Line {game}"))?;
    }
    Ok(())
}

pub(crate) fn for_each_game_line(
    path: &Path,
    visit: impl FnMut(usize, &[Square]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    read_game_lines(open_game_input(path)?, path, visit)
}

/// Replays `moves` from the initial position, passing every reached position
/// and move to `visit` before playing it, and returns the final position and
/// side to move.
///
/// Moves left over after the game has ended are ignored.
///
/// # Errors
///
/// Returns an error if a move is illegal when reached.
pub(crate) fn replay(
    moves: &[Square],
    mut visit: impl FnMut(&Board, PlayerColor, Square),
) -> anyhow::Result<(Board, PlayerColor)> {
    let mut game = GameState::new();

    for &sq in moves {
        if game.is_game_over() {
            break;
        }

        visit(game.board(), game.side_to_move(), sq);
        game.make_move(sq)?;
    }

    Ok((*game.board(), game.side_to_move()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(name: &str) -> Self {
            let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "neural-reversi-probcut-{name}-{}-{id}.txt",
                std::process::id()
            ));
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    #[test]
    fn for_each_game_line_preserves_one_based_ids_across_blank_lines() -> anyhow::Result<()> {
        let games_file = TempFile::new("game-lines");
        fs::write(games_file.path(), "\nf5d6\n   \nf5f6\n")?;

        let mut seen = Vec::new();
        for_each_game_line(games_file.path(), |game, moves| {
            seen.push((game, moves.to_vec()));
            Ok(())
        })?;

        assert_eq!(
            seen,
            vec![
                (2, vec![Square::F5, Square::D6]),
                (4, vec![Square::F5, Square::F6]),
            ]
        );
        Ok(())
    }

    #[test]
    fn game_folds_are_stable_and_non_degenerate() {
        // Pinned values guard the cross-run stability that game-blocked splits
        // rely on.
        assert_eq!(
            (1..=8).map(game_fold).collect::<Vec<_>>(),
            [0, 0, 3, 3, 3, 2, 2, 2]
        );
        let assignments: Vec<_> = (1..=100).map(game_fold).collect();
        for fold in 0..NUM_FOLDS {
            assert!(assignments.contains(&fold));
        }
    }

    #[test]
    fn replay_rejects_illegal_move() {
        let moves = Square::parse_sequence("f5f5").unwrap();

        assert!(replay(&moves, |_, _, _| {}).is_err());
    }
}
