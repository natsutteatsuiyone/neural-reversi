//! Game analysis: replays a game's moves, scores each position, and reports
//! per-move score loss.
//!
//! Search, cancellation, and progress reporting are injected as callbacks so
//! the replay and backward score-loss propagation can be tested without the
//! neural-network engine.

use std::fmt;

use crate::board::Board;
use crate::score::Score;
use crate::square::Square;

/// Error returned by [`analyze_game`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnalysisError {
    /// An illegal square appeared in the move list.
    IllegalMove(Square),
    /// A pass appeared after the game had already ended.
    PassAfterGameOver,
    /// A pass appeared while legal moves were still available.
    PassWithLegalMoves,
    /// The injected search callback returned an error.
    Search(String),
    /// The search callback returned a score outside the finite search range.
    InvalidSearchScore(Score),
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AnalysisError::IllegalMove(square) => {
                write!(f, "Illegal move '{square}' in move list")
            }
            AnalysisError::PassAfterGameOver => f.write_str("Cannot pass after the game is over"),
            AnalysisError::PassWithLegalMoves => {
                f.write_str("Cannot pass when legal moves are available")
            }
            AnalysisError::Search(message) => f.write_str(message),
            AnalysisError::InvalidSearchScore(score) => {
                write!(f, "Search returned an invalid score ({})", score.value())
            }
        }
    }
}

impl std::error::Error for AnalysisError {}

/// Result returned by the injected search callback for one position with legal moves.
pub struct Analysis {
    /// Engine principal variation for the scored position, best move first.
    pub pv: Vec<Square>,
    /// Best move selected for the scored position.
    pub best_move: Square,
    /// Evaluation score of the scored position from the side to move's perspective.
    pub score: Score,
}

impl Analysis {
    fn checked_score(&self) -> Result<Score, AnalysisError> {
        if self.score.is_finite() {
            Ok(self.score)
        } else {
            Err(AnalysisError::InvalidSearchScore(self.score))
        }
    }
}

/// Per-move analysis result emitted by [`analyze_game`].
pub struct GameAnalysisProgress {
    /// Zero-based index of the move in the input slice.
    pub move_index: usize,
    /// Engine principal variation for the scored position, best move first.
    pub pv: Vec<Square>,
    /// Best move selected for the position before the played move.
    pub best_move: Square,
    /// Score of the best move from the side to move's perspective.
    pub best_score: Score,
    /// Score of the actually played move from the side to move's perspective.
    pub played_score: Score,
    /// Non-negative score loss (`best_score - played_score`, floored at zero).
    pub score_loss: Score,
}

/// Move entry in a game analyzed by [`analyze_game`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GameAnalysisMove {
    /// Explicit pass when the side to move has no legal moves.
    Pass,
    /// Disc placement on the given square.
    Play(Square),
}

/// Analyzes `moves` applied from `initial`, emitting one [`GameAnalysisProgress`]
/// per non-pass move, newest move first.
///
/// - `search` scores a position that has legal moves with a finite score.
/// - `is_cancelled` is polled to bail when the run is superseded; on cancel
///   the analysis stops and returns `Ok(())`.
/// - `on_progress` receives each per-move result.
///
/// The seed and each [`Analysis::score`] are propagated verbatim, so
/// [`GameAnalysisProgress::played_score`] and [`GameAnalysisProgress::score_loss`]
/// carry the search's sub-disc precision; callers that display them round each
/// value on its own.
///
/// # Errors
///
/// Returns [`AnalysisError`] if the move list is illegal, or if `search` fails
/// or provides a score outside the finite search range.
pub fn analyze_game(
    initial: Board,
    moves: &[GameAnalysisMove],
    mut search: impl FnMut(&Board) -> Result<Analysis, String>,
    is_cancelled: impl Fn() -> bool,
    mut on_progress: impl FnMut(GameAnalysisProgress),
) -> Result<(), AnalysisError> {
    let Replay { steps, final_board } = replay(initial, moves)?;

    if is_cancelled() {
        return Ok(());
    }

    let mut score: Score = match classify_seed(&final_board) {
        SeedPosition::Searchable => {
            let analysis = search(&final_board).map_err(AnalysisError::Search)?;
            if is_cancelled() {
                return Ok(());
            }
            analysis.checked_score()?
        }
        SeedPosition::Pass => {
            // Side to move has no legal moves but the opponent does — a forced
            // pass the move list did not record. Score the post-pass position
            // and flip perspective.
            let analysis = search(&final_board.switch_players()).map_err(AnalysisError::Search)?;
            if is_cancelled() {
                return Ok(());
            }
            -analysis.checked_score()?
        }
        SeedPosition::Terminal => final_board.terminal_score(final_board.empty_count()),
    };

    for (move_index, step) in steps.iter().enumerate().rev() {
        if is_cancelled() {
            return Ok(());
        }

        let before = match step {
            Step::Pass => {
                score = -score;
                continue;
            }
            Step::Play { before } => before,
        };

        let analysis = search(before).map_err(AnalysisError::Search)?;
        if is_cancelled() {
            return Ok(());
        }

        let best_score = analysis.checked_score()?;
        let (played_score, score_loss, next_score) = propagate_step(best_score, score);
        on_progress(GameAnalysisProgress {
            move_index,
            pv: analysis.pv,
            best_move: analysis.best_move,
            best_score,
            played_score,
            score_loss,
        });
        score = next_score;
    }

    Ok(())
}

/// Decoded outcome of replaying one move from the move list.
#[derive(Debug)]
enum Step {
    /// Pass: no position is scored — only the carried score's sign flips.
    Pass,
    /// Played move paired with the board it was played from.
    Play { before: Board },
}

/// Replayed game: one [`Step`] per move (in play order) plus the board
/// after the final move, used as the seed position for the backward pass.
#[derive(Debug)]
struct Replay {
    steps: Vec<Step>,
    final_board: Board,
}

/// Replays `moves` from `initial`, validating pass and move legality.
fn replay(initial: Board, moves: &[GameAnalysisMove]) -> Result<Replay, AnalysisError> {
    let mut steps = Vec::with_capacity(moves.len());
    let mut current = initial;

    for &move_input in moves {
        match move_input {
            GameAnalysisMove::Pass => {
                if current.has_legal_moves() {
                    return Err(AnalysisError::PassWithLegalMoves);
                }
                let next = current.switch_players();
                if !next.has_legal_moves() {
                    return Err(AnalysisError::PassAfterGameOver);
                }
                steps.push(Step::Pass);
                current = next;
            }
            GameAnalysisMove::Play(square) => {
                // Validate legality here: Board::make_move only debug-asserts, so an
                // illegal move in `moves` would silently corrupt
                // the Board in release.
                if !current.is_legal_move(square) {
                    return Err(AnalysisError::IllegalMove(square));
                }
                steps.push(Step::Play { before: current });
                current = current.make_move(square);
            }
        }
    }

    Ok(Replay {
        steps,
        final_board: current,
    })
}

/// How the seed position (the board after the final move) must be scored for
/// the backward pass.
enum SeedPosition {
    /// The side to move has legal moves and is scored by the search callback.
    Searchable,
    /// The side to move has no legal moves but the opponent does — a forced
    /// pass the move list did not record.
    Pass,
    /// Neither side can move: the game is over and is scored exactly.
    Terminal,
}

/// Classifies how to score `board` as the backward pass's seed.
fn classify_seed(board: &Board) -> SeedPosition {
    if board.has_legal_moves() {
        SeedPosition::Searchable
    } else if board.switch_players().has_legal_moves() {
        SeedPosition::Pass
    } else {
        SeedPosition::Terminal
    }
}

/// Negamax step converting a position's best score and the resulting position's
/// score (`prev`, from the next ply's side to move) into `(played_score, score_loss, next_score)`.
fn propagate_step(best: Score, prev: Score) -> (Score, Score, Score) {
    let played = -prev;
    let loss = (best - played).max(Score::ZERO);
    let next = best.max(played);
    (played, loss, next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player_color::PlayerColor;
    use crate::score::DiscScore;
    use std::cell::Cell;

    fn play(square: Square) -> GameAnalysisMove {
        GameAnalysisMove::Play(square)
    }

    fn pass() -> GameAnalysisMove {
        GameAnalysisMove::Pass
    }

    fn analysis(best_move: Square, score: Score) -> Analysis {
        Analysis {
            pv: Vec::new(),
            best_move,
            score,
        }
    }

    #[test]
    fn propagate_step_handles_score_relations() {
        for (best, prev, expected) in [
            (
                Score::from_disc_diff(DiscScore::new(3)),
                Score::from_disc_diff(DiscScore::new(2)),
                (
                    Score::from_disc_diff(DiscScore::new(-2)),
                    Score::from_disc_diff(DiscScore::new(5)),
                    Score::from_disc_diff(DiscScore::new(3)),
                ),
            ),
            (
                Score::from_disc_diff(DiscScore::new(1)),
                Score::from_disc_diff(DiscScore::new(-5)),
                (
                    Score::from_disc_diff(DiscScore::new(5)),
                    Score::from_disc_diff(DiscScore::new(0)),
                    Score::from_disc_diff(DiscScore::new(5)),
                ),
            ),
            (
                Score::from_disc_diff(DiscScore::new(4)),
                Score::from_disc_diff(DiscScore::new(-1)),
                (
                    Score::from_disc_diff(DiscScore::new(1)),
                    Score::from_disc_diff(DiscScore::new(3)),
                    Score::from_disc_diff(DiscScore::new(4)),
                ),
            ),
        ] {
            assert_eq!(propagate_step(best, prev), expected);
        }
    }

    #[test]
    fn replay_yields_one_play_step_per_move_with_its_before_board() {
        let moves = vec![play(Square::D3), play(Square::C3)];
        let replayed = replay(Board::new(), &moves).unwrap();
        assert_eq!(replayed.steps.len(), 2);
        // Fixed bitboards keep the replay oracle independent of make_move.
        let after_d3 =
            Board::from_bitboards(1 << 36, (1 << 19) | (1 << 27) | (1 << 28) | (1 << 35));
        for (step, expected) in replayed.steps.iter().zip([Board::new(), after_d3]) {
            let Step::Play { before } = step else {
                panic!("expected a play step");
            };
            assert_eq!(*before, expected);
        }
        assert_eq!(
            replayed.final_board,
            Board::from_bitboards(
                (1 << 19) | (1 << 28) | (1 << 35),
                (1 << 18) | (1 << 27) | (1 << 36)
            )
        );
    }

    #[test]
    fn replay_handles_a_pass() {
        let moves = vec![pass()];
        let must_pass = forced_pass_board();
        let replayed = replay(must_pass, &moves).unwrap();
        assert_eq!(replayed.steps.len(), 1);
        assert!(matches!(replayed.steps[0], Step::Pass));
        assert_eq!(replayed.final_board, must_pass.switch_players());
    }

    #[test]
    fn replay_rejects_invalid_moves() {
        let full = Board::from_string(&"X".repeat(64), PlayerColor::Black).unwrap();
        // Black's own a1 brackets b1 against c1, though a1 is occupied.
        let occupied =
            Board::from_string(&format!("XOX{}", "-".repeat(61)), PlayerColor::Black).unwrap();
        for (board, move_input, expected_err, expected_msg) in [
            (
                Board::new(),
                play(Square::A1),
                AnalysisError::IllegalMove(Square::A1),
                "Illegal move",
            ),
            (
                occupied,
                play(Square::A1),
                AnalysisError::IllegalMove(Square::A1),
                "Illegal move",
            ),
            (
                Board::new(),
                pass(),
                AnalysisError::PassWithLegalMoves,
                "Cannot pass when legal moves are available",
            ),
            (
                full,
                pass(),
                AnalysisError::PassAfterGameOver,
                "Cannot pass after the game is over",
            ),
        ] {
            let err = replay(board, &[move_input]).unwrap_err();
            assert_eq!(err, expected_err);
            assert!(err.to_string().contains(expected_msg), "got: {err}");
        }
    }

    /// a1=White, b1=Black, rest empty: Black has no Legal Move, but White can
    /// play c1 (flipping b1), so the Game is not over — a forced-Pass Position.
    fn forced_pass_board() -> Board {
        Board::from_string(&format!("OX{}", "-".repeat(62)), PlayerColor::Black).unwrap()
    }

    /// H6=Black, H7/G8=White: Black can play H8, which leaves White with no
    /// Legal Moves while Black still has one, so the next move is a forced Pass.
    fn move_then_forced_pass_board() -> Board {
        Board::from_string(
            "-----------------------------------------------X-------O------O-",
            PlayerColor::Black,
        )
        .unwrap()
    }

    #[test]
    fn analyze_game_emits_per_move_progress_newest_first() {
        // d3 (Black) then c3 (White); the final board still has Legal Moves,
        // so search is called for the seed, then once per move backward.
        let moves = vec![play(Square::D3), play(Square::C3)];
        let mut call = 0usize;
        let search = |_b: &Board| {
            let i = call;
            call += 1;
            // call 0: final board (seed); call 1: boards[1] (i=1); call 2: boards[0] (i=0)
            Ok(match i {
                0 => analysis(Square::A1, Score::from_disc_diff(DiscScore::new(2))),
                1 => Analysis {
                    pv: vec![Square::G8, Square::H8],
                    ..analysis(Square::D3, Score::from_disc_diff(DiscScore::new(3)))
                },
                _ => analysis(Square::C4, Score::from_disc_diff(DiscScore::new(1))),
            })
        };

        let mut emitted: Vec<GameAnalysisProgress> = Vec::new();
        analyze_game(Board::new(), &moves, search, || false, |p| emitted.push(p)).unwrap();

        assert_eq!(emitted.len(), 2);

        // seed score = 2.0; i=1: played=-2.0, loss=max(3-(-2),0)=5.0, next=max(3,-2)=3.0
        assert_eq!(emitted[0].move_index, 1);
        assert_eq!(emitted[0].best_move, Square::D3);
        assert_eq!(
            emitted[0].best_score,
            Score::from_disc_diff(DiscScore::new(3))
        );
        assert_eq!(
            emitted[0].played_score,
            Score::from_disc_diff(DiscScore::new(-2))
        );
        assert_eq!(
            emitted[0].score_loss,
            Score::from_disc_diff(DiscScore::new(5))
        );
        assert_eq!(emitted[0].pv, vec![Square::G8, Square::H8]);

        // score now 3.0; i=0: played=-3.0, loss=max(1-(-3),0)=4.0
        assert_eq!(emitted[1].move_index, 0);
        assert_eq!(
            emitted[1].best_score,
            Score::from_disc_diff(DiscScore::new(1))
        );
        assert_eq!(
            emitted[1].played_score,
            Score::from_disc_diff(DiscScore::new(-3))
        );
        assert_eq!(
            emitted[1].score_loss,
            Score::from_disc_diff(DiscScore::new(4))
        );
    }

    #[test]
    fn analyze_game_negates_score_across_a_pass() {
        // H8 is a real move that forces the opponent to pass. The pass flips
        // the carried score sign and emits nothing; only H8 (index 0) emits.
        let moves = vec![play(Square::H8), pass()];
        let call = Cell::new(0usize);
        let search = |_b: &Board| {
            let i = call.get();
            call.set(i + 1);
            // call 0: final board (seed) = 4.0; call 1: boards[0] (i=0)
            Ok(match i {
                0 => analysis(Square::A1, Score::from_disc_diff(DiscScore::new(4))),
                _ => analysis(Square::C1, Score::from_disc_diff(DiscScore::new(0))),
            })
        };
        let mut emitted: Vec<GameAnalysisProgress> = Vec::new();
        analyze_game(
            move_then_forced_pass_board(),
            &moves,
            search,
            || false,
            |p| emitted.push(p),
        )
        .unwrap();

        // Only the real move at index 0 emits; the pass at index 1 does not.
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].move_index, 0);
        // seed 4.0 -> pass flips to -4.0 -> played = -(-4.0) = 4.0 (pass negation observed).
        assert_eq!(
            emitted[0].played_score,
            Score::from_disc_diff(DiscScore::new(4))
        );
    }

    #[test]
    fn analyze_game_negates_an_unrecorded_forced_pass_seed() {
        // H8 (Black) leaves White with no Legal Moves while Black still has one,
        // and this move list does NOT record the resulting forced Pass. The seed
        // is then scored from the switched (post-pass) Position and negated; that
        // seed negation is what this pins — dropping the sign inverts the reported
        // Played Score and Score Loss for the move.
        let moves = vec![play(Square::H8)];
        let call = Cell::new(0usize);
        let search = |b: &Board| {
            let i = call.get();
            call.set(i + 1);
            assert!(
                !b.legal_moves().is_empty(),
                "search must only run on a Position with Legal Moves"
            );
            // call 0: forced-pass seed, scored on the switched Position = 2.0;
            // call 1: the board H8 was played from = 5.0.
            Ok(match i {
                0 => analysis(Square::A1, Score::from_disc_diff(DiscScore::new(2))),
                _ => analysis(Square::D3, Score::from_disc_diff(DiscScore::new(5))),
            })
        };

        let mut emitted: Vec<GameAnalysisProgress> = Vec::new();
        analyze_game(
            move_then_forced_pass_board(),
            &moves,
            search,
            || false,
            |p| emitted.push(p),
        )
        .unwrap();

        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].move_index, 0);
        // seed = -2.0 (negated switched-Position score); played = -seed = 2.0;
        // loss = max(best 5.0 - played 2.0, 0) = 3.0.
        assert_eq!(
            emitted[0].best_score,
            Score::from_disc_diff(DiscScore::new(5))
        );
        assert_eq!(
            emitted[0].played_score,
            Score::from_disc_diff(DiscScore::new(2))
        );
        assert_eq!(
            emitted[0].score_loss,
            Score::from_disc_diff(DiscScore::new(3))
        );
    }

    #[test]
    fn analyze_game_scores_a_terminal_final_board_without_search() {
        // C1 flips the last white disc; the terminal seed scores -64 from
        // White's perspective, including unoccupied squares in the winner's score.
        let initial = Board::from_bitboards(1, 2);
        let calls = Cell::new(0);
        let search = |board: &Board| -> Result<Analysis, String> {
            assert_eq!(*board, initial, "terminal seed must not be searched");
            calls.set(calls.get() + 1);
            Ok(analysis(
                Square::C1,
                Score::from_disc_diff(DiscScore::new(64)),
            ))
        };
        let mut emitted = Vec::new();
        analyze_game(
            initial,
            &[play(Square::C1)],
            search,
            || false,
            |p| emitted.push(p),
        )
        .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(emitted.len(), 1);
        assert_eq!(
            emitted[0].played_score,
            Score::from_disc_diff(DiscScore::new(64))
        );
        assert_eq!(
            emitted[0].score_loss,
            Score::from_disc_diff(DiscScore::new(0))
        );
    }

    #[test]
    fn analyze_game_rejects_scores_outside_the_search_range() {
        let invalid = Score::ZERO + i32::MIN;
        for (initial, moves) in [
            (Board::new(), vec![play(Square::D3)]),
            (forced_pass_board(), vec![]),
            (Board::from_bitboards(1, 2), vec![play(Square::C1)]),
        ] {
            let result = analyze_game(
                initial,
                &moves,
                |_| Ok(analysis(Square::A1, invalid)),
                || false,
                |_| panic!("an invalid score must not be reported"),
            );
            assert_eq!(result, Err(AnalysisError::InvalidSearchScore(invalid)));
        }
    }

    #[test]
    fn analyze_game_honors_each_cancellation_boundary() {
        for (initial, moves, expected_searches, expected_progress) in [
            (
                Board::new(),
                vec![play(Square::D3), play(Square::C3)],
                vec![0, 1, 1, 2, 2, 3],
                vec![0, 0, 0, 0, 1, 1],
            ),
            (
                move_then_forced_pass_board(),
                vec![play(Square::H8)],
                vec![0, 1, 1, 2],
                vec![0, 0, 0, 0],
            ),
            (
                move_then_forced_pass_board(),
                vec![play(Square::H8), pass()],
                vec![0, 1, 1, 1, 2],
                vec![0, 0, 0, 0, 0],
            ),
        ] {
            for (cancel_at_poll, (&search_count, &progress_count)) in
                expected_searches.iter().zip(&expected_progress).enumerate()
            {
                let polls = Cell::new(0usize);
                let searches = Cell::new(0);
                let is_cancelled = || {
                    let n = polls.get();
                    polls.set(n + 1);
                    n >= cancel_at_poll
                };
                let mut emitted = 0;
                analyze_game(
                    initial,
                    &moves,
                    |_b| {
                        searches.set(searches.get() + 1);
                        Ok(analysis(
                            Square::A1,
                            Score::from_disc_diff(DiscScore::new(1)),
                        ))
                    },
                    is_cancelled,
                    |_p| emitted += 1,
                )
                .unwrap();
                assert_eq!(
                    searches.get(),
                    search_count,
                    "poll {cancel_at_poll}, moves={moves:?}"
                );
                assert_eq!(
                    emitted, progress_count,
                    "poll {cancel_at_poll}, moves={moves:?}"
                );
                assert_eq!(polls.get(), cancel_at_poll + 1);
            }
        }
    }
}
