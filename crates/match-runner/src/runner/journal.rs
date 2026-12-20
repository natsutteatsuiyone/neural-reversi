//! Versioned match setup followed by one durable record per finished game.

use std::{
    fs::{File, OpenOptions},
    io::{self, BufRead, BufReader, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    Config, GameState, HistoryAction, MatchRunnerError, Opening, Openings, Progress, Result,
    Square, black_score, check_interrupted, engine1_result, forfeit_black_score,
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    r#type: String,
    version: u32,
    seed: Option<u64>,
    config: Value,
    cwd: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    openings: Option<Vec<String>>,
    engine_names: (String, String),
}

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Termination {
    Normal,
    Resign,
    TimeLoss,
}

impl Termination {
    pub(super) fn score(self, state: &GameState) -> i32 {
        match self {
            Self::Normal => {
                let (black, white) = state.score();
                black_score(black, white)
            }
            Self::Resign | Self::TimeLoss => forfeit_black_score(state.side_to_move()),
        }
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct GameRecord {
    r#type: String,
    game: u64,
    pair: u64,
    opening: String,
    engine1_color: String,
    score: i32,
    termination: Termination,
    moves: Vec<String>,
}

impl GameRecord {
    pub(super) fn new(
        index: u64,
        opening: &Opening,
        state: &GameState,
        termination: Termination,
    ) -> Self {
        let black = index.is_multiple_of(2);
        Self {
            r#type: "game".into(),
            game: index + 1,
            pair: index / 2 + 1,
            opening: opening.description(),
            engine1_color: if black { "black" } else { "white" }.into(),
            score: engine1_result(termination.score(state), black).1,
            termination,
            moves: state
                .move_history()
                .iter()
                .filter_map(|entry| match entry.action {
                    HistoryAction::Play(square) => Some(square.to_string()),
                    HistoryAction::ExplicitPass => Some("pass".into()),
                    HistoryAction::AutomaticPass => None,
                })
                .collect(),
        }
    }

    fn replay(&self, index: u64, opening: &Opening, config: &Config) -> Result<i32> {
        let mut state = match opening {
            Opening::Sequence(sequence) => {
                let moves = Square::parse_sequence(sequence)
                    .map_err(|e| MatchRunnerError::Config(e.to_string()))?;
                let initial = GameState::from_moves(&moves)?;
                GameState::from_board(*initial.board(), initial.side_to_move())
            }
            Opening::Position(state) => state.clone(),
        };
        for mv in &self.moves {
            if mv == "pass" {
                state.make_pass()?;
            } else {
                let square = mv
                    .parse::<Square>()
                    .map_err(|e| MatchRunnerError::Game(e.to_string()))?;
                state.make_move(square)?;
            }
        }
        if state.is_game_over() != (self.termination == Termination::Normal)
            || (self.termination == Termination::TimeLoss
                && config.main_time == 0
                && config.byoyomi_time == 0)
            || *self != Self::new(index, opening, &state, self.termination)
        {
            return Err(MatchRunnerError::Game(
                "record does not match the opening, moves or outcome".into(),
            ));
        }
        Ok(self.termination.score(&state))
    }
}

fn open(path: &Path, new: bool) -> Result<File> {
    let mut options = OpenOptions::new();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1); // FILE_SHARE_READ lets other processes follow the log.
    }
    let file = options.read(true).write(true).create_new(new).open(path)?;
    #[cfg(not(windows))]
    file.try_lock().map_err(io::Error::from)?;
    Ok(file)
}

pub(super) fn append(file: &mut File, record: &impl Serialize) -> Result<()> {
    let mut bytes = serde_json::to_vec(record).map_err(io::Error::from)?;
    bytes.push(b'\n');
    file.write_all(&bytes)?;
    file.sync_data()?;
    Ok(())
}

pub(super) fn create(
    path: &Path,
    config: &Config,
    openings: &Openings,
    names: &(String, String),
) -> Result<File> {
    let (version, sequences) = match openings {
        Openings::File(sequences) => (1, Some(sequences.clone())),
        Openings::Ggs { .. } => (2, None),
    };
    let header = Header {
        r#type: "match".into(),
        version,
        seed: openings.seed(),
        config: serde_json::to_value(config).map_err(io::Error::from)?,
        cwd: std::env::current_dir()?,
        openings: sequences,
        engine_names: names.clone(),
    };
    let mut file = open(path, true)?;
    append(&mut file, &header)?;
    Ok(file)
}

pub(super) struct Resume {
    header: Header,
    reader: BufReader<File>,
    tail: Tail,
}

enum Tail {
    Complete,
    MissingNewline,
    Partial(u64),
}

impl Resume {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let mut reader = BufReader::new(open(path, false)?);
        let mut line = Vec::new();
        reader.read_until(b'\n', &mut line)?;
        let header: Header = serde_json::from_slice(&line)
            .map_err(|e| MatchRunnerError::Config(format!("Invalid JSONL header: {e}")))?;
        if header.r#type != "match"
            || !matches!(
                (header.version, &header.openings, header.seed),
                (1, Some(_), _) | (2, None, Some(_))
            )
        {
            return Err(MatchRunnerError::Config("Unsupported JSONL header".into()));
        }
        Ok(Self {
            header,
            reader,
            tail: if line.ends_with(b"\n") {
                Tail::Complete
            } else {
                Tail::MissingNewline
            },
        })
    }

    pub(super) fn seed(&self) -> Option<u64> {
        self.header.seed
    }

    pub(super) fn engine_names(&self) -> &(String, String) {
        &self.header.engine_names
    }

    pub(super) fn restore(
        &mut self,
        config: &Config,
        openings: &Openings,
        games: &mut impl Iterator<Item = Opening>,
        progress: &mut Progress,
    ) -> Result<()> {
        let Self {
            header,
            reader,
            tail,
        } = self;
        if header.config != serde_json::to_value(config).map_err(io::Error::from)?
            || header.cwd != std::env::current_dir()?
            || header.seed != openings.seed()
            || header.openings.take().is_some_and(|saved| {
                saved
                    .into_iter()
                    .ne(openings.pairs().map(|o| o.description()))
            })
        {
            return Err(MatchRunnerError::Config(
                "JSONL settings or openings do not match".into(),
            ));
        }
        let mut line = Vec::new();
        loop {
            check_interrupted()?;
            line.clear();
            if reader.read_until(b'\n', &mut line)? == 0 {
                break;
            }
            let index = progress.statistics.total_games();
            let game: GameRecord = match serde_json::from_slice(&line) {
                Ok(game) => game,
                Err(error) if error.is_eof() && !line.ends_with(b"\n") => {
                    *tail = Tail::Partial(reader.stream_position()? - line.len() as u64);
                    break;
                }
                Err(error) => {
                    return Err(MatchRunnerError::Config(format!(
                        "Invalid JSONL line {}: {error}",
                        index + 2
                    )));
                }
            };
            let opening = if progress.stopped() {
                None
            } else {
                games.next()
            };
            let opening = &opening.ok_or_else(|| {
                MatchRunnerError::Config("Unexpected game after match completion".into())
            })?;
            let score = game.replay(index, opening, config).map_err(|error| {
                MatchRunnerError::Config(format!("Invalid JSONL game {}: {error}", index + 1))
            })?;
            progress.record(opening, score);
            if !line.ends_with(b"\n") {
                *tail = Tail::MissingNewline;
            }
        }
        Ok(())
    }

    // Defer repairs until the caller has validated any engines it started.
    pub(super) fn into_file(self) -> Result<File> {
        let mut file = self.reader.into_inner();
        match self.tail {
            Tail::Complete => return Ok(file),
            Tail::MissingNewline => file.write_all(b"\n")?,
            Tail::Partial(end) => {
                file.set_len(end)?;
                file.seek(SeekFrom::Start(end))?;
            }
        }
        file.sync_data()?;
        Ok(file)
    }
}
