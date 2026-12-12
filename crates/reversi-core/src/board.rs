//! Reversi board representation using bitboards.

use std::cmp::Ordering;
use std::fmt;
use std::hash::Hash;

use crate::bitboard::Bitboard;
use crate::disc::Disc;
use crate::flip;
use crate::legal_moves::LegalMoves;
use crate::player_color::PlayerColor;
use crate::score::DISC_SCORE_MAX;
use crate::score::{DiscScore, Score};
use crate::square::Square;

/// A Reversi board represented as player/opponent [`Bitboard`] pairs.
///
/// The two bitboards never overlap, in release builds too: every constructor
/// and every method that returns a [`Board`] keeps them disjoint. The bound
/// of [`LegalMoves`] depends on it.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Board {
    /// Bitboard representing the player's discs.
    player: Bitboard,
    /// Bitboard representing the opponent's discs.
    opponent: Bitboard,
}

impl Default for Board {
    /// Creates a board with the standard Reversi starting position.
    ///
    /// The initial position has:
    /// - Black discs on D5 and E4
    /// - White discs on D4 and E5
    fn default() -> Self {
        Board {
            player: Square::D5.bitboard() | Square::E4.bitboard(),
            opponent: Square::D4.bitboard() | Square::E5.bitboard(),
        }
    }
}

impl Board {
    /// Creates a new [`Board`] with the standard initial position.
    pub fn new() -> Board {
        Default::default()
    }

    /// Returns the bitboard representing the current player's discs.
    #[inline(always)]
    pub fn player(&self) -> Bitboard {
        self.player
    }

    /// Returns the bitboard representing the opponent's discs.
    #[inline(always)]
    pub fn opponent(&self) -> Bitboard {
        self.opponent
    }

    /// Creates a [`Board`] from given bitboards.
    ///
    /// # Panics
    ///
    /// Panics if `player` and `opponent` overlap.
    pub fn from_bitboards(player: impl Into<Bitboard>, opponent: impl Into<Bitboard>) -> Board {
        let player = player.into();
        let opponent = opponent.into();
        assert!(
            (player & opponent).is_empty(),
            "player and opponent bitboards must not overlap"
        );
        Board { player, opponent }
    }

    /// Parses a [`Board`] from a 64-character string (`'X'`/`'O'`/`'-'`).
    ///
    /// `current_player` determines which character maps to `player`:
    /// if [`PlayerColor::Black`], `'X'` → player and `'O'` → opponent;
    /// if [`PlayerColor::White`], `'O'` → player and `'X'` → opponent.
    ///
    /// # Errors
    ///
    /// - [`BoardError::TooShort`] if the string has fewer than 64 characters.
    /// - [`BoardError::TooLong`] if the string has more than 64 characters.
    /// - [`BoardError::InvalidChar`] if the string contains an invalid character.
    pub fn from_string(
        board_string: &str,
        current_player: PlayerColor,
    ) -> Result<Board, BoardError> {
        let char_count = board_string.chars().count();

        if char_count < 64 {
            return Err(BoardError::TooShort {
                expected: 64,
                actual: char_count,
            });
        }
        if char_count > 64 {
            return Err(BoardError::TooLong {
                expected: 64,
                actual: char_count,
            });
        }

        let player_char = current_player.to_char();
        let opponent_char = current_player.opposite().to_char();

        let mut player = Bitboard::new(0);
        let mut opponent = Bitboard::new(0);

        for (square, c) in Square::iter().zip(board_string.chars()) {
            if c == player_char {
                player = player.with_square(square);
            } else if c == opponent_char {
                opponent = opponent.with_square(square);
            } else if c != '-' {
                return Err(BoardError::InvalidChar {
                    char: c,
                    position: square.index(),
                });
            }
        }

        Ok(Board { player, opponent })
    }

    /// Returns the disc at `sq` from the perspective of `side_to_move`.
    #[inline]
    pub fn disc_at(&self, sq: Square, side_to_move: PlayerColor) -> Disc {
        if self.player.contains(sq) {
            side_to_move.into()
        } else if self.opponent.contains(sq) {
            side_to_move.opposite().into()
        } else {
            Disc::Empty
        }
    }

    /// Returns whether the game is over (neither player can move).
    #[inline]
    pub fn is_game_over(&self) -> bool {
        if self.has_legal_moves() {
            return false;
        }

        let switched = self.switch_players();
        !switched.has_legal_moves()
    }

    /// Returns a [`Bitboard`] of empty squares.
    #[inline(always)]
    pub fn empty_squares(&self) -> Bitboard {
        !(self.player | self.opponent)
    }

    /// Returns the number of discs the current player has on the board.
    #[inline(always)]
    pub fn player_count(&self) -> u32 {
        self.player.count()
    }

    /// Returns the number of discs the opponent has on the board.
    #[inline(always)]
    pub fn opponent_count(&self) -> u32 {
        self.opponent.count()
    }

    /// Returns the number of empty squares on the board.
    #[inline(always)]
    pub fn empty_count(&self) -> u32 {
        self.empty_squares().count()
    }

    /// Returns `2 * player_count - 64` without any assertions.
    ///
    /// This equals the disc difference only when the board has no empty squares.
    #[inline(always)]
    fn disc_score(&self) -> DiscScore {
        DiscScore::new(self.player_count() as i32 * 2 - DISC_SCORE_MAX.value())
    }

    /// Returns the final score (disc difference) from the current player's perspective.
    ///
    /// # Panics
    ///
    /// In debug builds only, panics if the board has empty squares.
    /// In release builds, empty squares produce an incorrect score without panicking.
    /// Use [`solve_disc_diff`](Self::solve_disc_diff) if the board may have empty squares.
    #[inline(always)]
    pub fn final_disc_diff(&self) -> DiscScore {
        debug_assert!(
            self.empty_squares().is_empty(),
            "final_disc_diff requires no empty squares; use solve_disc_diff() for boards with empties"
        );
        self.disc_score()
    }

    /// Returns the final score as a [`Score`].
    ///
    /// This is equivalent to `Score::from_disc_diff(self.final_disc_diff())`.
    #[inline(always)]
    pub fn final_score(&self) -> Score {
        Score::from_disc_diff(self.final_disc_diff())
    }

    /// Calculates the final score when both players have passed.
    ///
    /// Unlike [`final_disc_diff`](Self::final_disc_diff), handles positions with remaining
    /// empties by awarding them to the player with more discs.
    ///
    /// # Panics
    ///
    /// In debug builds only, panics if `n_empties` is not the actual empty count.
    /// In release builds, a wrong count produces an incorrect score without panicking.
    #[inline(always)]
    pub fn solve_disc_diff(&self, n_empties: u32) -> DiscScore {
        debug_assert!(
            n_empties == self.empty_count(),
            "n_empties ({n_empties}) does not match actual empty count ({})",
            self.empty_count()
        );
        let score = self.disc_score().value();
        let diff = score + n_empties as i32;

        DiscScore::new(match diff.cmp(&0) {
            Ordering::Equal => diff,
            Ordering::Greater => diff + n_empties as i32,
            Ordering::Less => score,
        })
    }

    /// Calculates the final score as a [`Score`] when both players have passed.
    ///
    /// This is equivalent to `Score::from_disc_diff(self.solve_disc_diff(n_empties))`.
    #[inline(always)]
    pub fn solve(&self, n_empties: u32) -> Score {
        Score::from_disc_diff(self.solve_disc_diff(n_empties))
    }

    /// Returns a new [`Board`] with the player and opponent swapped.
    #[inline(always)]
    pub fn switch_players(&self) -> Board {
        Board {
            player: self.opponent,
            opponent: self.player,
        }
    }

    /// Returns the board after `flipped` discs change sides and a disc is
    /// placed at `sq`, from the opponent's perspective.
    #[inline(always)]
    fn place(&self, flipped: Bitboard, sq: Square) -> Board {
        let placed = sq.bitboard() & !self.opponent;
        Board {
            player: self.opponent & !flipped,
            opponent: (self.player | placed) | flipped,
        }
    }

    /// Makes a move at `sq` for the current player.
    ///
    /// # Panics
    ///
    /// In debug builds only, panics if `sq` is not a valid move.
    /// In release builds, invalid moves produce an incorrect board state without panicking.
    /// Use [`is_legal_move`](Self::is_legal_move) if validity is uncertain.
    #[inline(always)]
    pub fn make_move(&self, sq: Square) -> Board {
        debug_assert!(
            self.empty_squares().contains(sq),
            "sq must be an empty square"
        );
        let flipped = flip::flip(sq, self.player, self.opponent);
        debug_assert!(!flipped.is_empty());
        self.place(flipped, sq)
    }

    /// Makes a move at `sq` using pre-computed `flipped` discs.
    ///
    /// # Panics
    ///
    /// In debug builds only, panics if:
    /// - `flipped` is empty
    /// - `sq` is not empty
    /// - `flipped` contains discs not belonging to the opponent
    ///
    /// In release builds, invalid inputs produce an incorrect board state without panicking.
    #[inline(always)]
    pub fn make_move_with_flipped(&self, flipped: Bitboard, sq: Square) -> Board {
        debug_assert!(!flipped.is_empty(), "flipped must not be empty");
        debug_assert!(
            self.empty_squares().contains(sq),
            "sq must be an empty square"
        );
        debug_assert!(
            (flipped & !self.opponent).is_empty(),
            "flipped must be a subset of opponent's discs"
        );
        self.place(flipped, sq)
    }

    /// Returns the legal moves for the current player.
    #[inline(always)]
    pub fn legal_moves(&self) -> LegalMoves {
        LegalMoves::new(self)
    }

    /// Returns whether the current player has any legal moves.
    #[inline(always)]
    pub fn has_legal_moves(&self) -> bool {
        !self.legal_moves().is_empty()
    }

    /// Returns whether placing a disc at `sq` is a legal move.
    #[inline(always)]
    pub fn is_legal_move(&self, sq: Square) -> bool {
        self.legal_moves().contains(sq)
    }

    /// Returns `(legal_moves, potential_moves)` for the current player.
    #[inline(always)]
    pub fn legal_moves_and_potential(&self) -> (Bitboard, Bitboard) {
        self.player.legal_moves_and_potential(self.opponent)
    }

    /// Calculates a hash of the current board position.
    #[inline]
    pub fn hash(&self) -> u64 {
        use rapidhash::v3;
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&self.player.bits().to_ne_bytes());
        bytes[8..].copy_from_slice(&self.opponent.bits().to_ne_bytes());
        v3::rapidhash_v3_nano_inline::<false, false>(&bytes, &v3::DEFAULT_RAPID_SECRETS)
    }

    /// Applies a [`Bitboard`] transformation to both player and opponent.
    #[inline(always)]
    fn transform(&self, f: fn(Bitboard) -> Bitboard) -> Board {
        Board {
            player: f(self.player),
            opponent: f(self.opponent),
        }
    }

    /// Rotates the board 90 degrees clockwise.
    #[inline]
    pub fn rotate_90_clockwise(&self) -> Board {
        self.transform(Bitboard::rotate_90_clockwise)
    }

    /// Rotates the board 180 degrees.
    #[inline]
    pub fn rotate_180_clockwise(&self) -> Board {
        self.transform(Bitboard::rotate_180_clockwise)
    }

    /// Rotates the board 270 degrees clockwise.
    #[inline]
    pub fn rotate_270_clockwise(&self) -> Board {
        self.transform(Bitboard::rotate_270_clockwise)
    }

    /// Flips the board vertically (top to bottom).
    #[inline]
    pub fn flip_vertical(&self) -> Board {
        self.transform(Bitboard::flip_vertical)
    }

    /// Flips the board horizontally (left to right).
    #[inline]
    pub fn flip_horizontal(&self) -> Board {
        self.transform(Bitboard::flip_horizontal)
    }

    /// Flips the board along the main diagonal (A1-H8).
    #[inline]
    pub fn flip_diag_a1h8(&self) -> Board {
        self.transform(Bitboard::flip_diag_a1h8)
    }

    /// Flips the board along the anti-diagonal (A8-H1).
    #[inline]
    pub fn flip_diag_a8h1(&self) -> Board {
        self.transform(Bitboard::flip_diag_a8h1)
    }

    /// Returns the canonical (unique) form of this board.
    ///
    /// The canonical form is the [`Board`] with the lexicographically smallest
    /// `(player.bits(), opponent.bits())` tuple among all 8 symmetric variants
    /// (original, 3 rotations, and 4 reflections).
    #[inline]
    pub fn unique(&self) -> Board {
        let candidates = [
            self.rotate_90_clockwise(),
            self.rotate_180_clockwise(),
            self.rotate_270_clockwise(),
            self.flip_horizontal(),
            self.flip_vertical(),
            self.flip_diag_a1h8(),
            self.flip_diag_a8h1(),
        ];

        let mut result = *self;
        for candidate in candidates {
            if (candidate.player.bits(), candidate.opponent.bits())
                < (result.player.bits(), result.opponent.bits())
            {
                result = candidate;
            }
        }

        result
    }

    /// Converts the board to an 8x8 string representation (`'X'`/`'O'`/`'-'`).
    pub fn to_string_as_board(&self, current_player: PlayerColor) -> String {
        let mut s = String::with_capacity(64 + 8);
        for (i, sq) in Square::iter().enumerate() {
            if i > 0 && i % 8 == 0 {
                s.push('\n');
            }
            s.push(self.disc_at(sq, current_player).to_char());
        }
        s
    }
}

impl fmt::Display for Board {
    /// Formats the board for display, showing Black as the current player.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_string_as_board(PlayerColor::Black))
    }
}

/// Error type for [`Board::from_string`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoardError {
    /// String is too short (less than 64 characters).
    TooShort {
        /// Expected number of characters.
        expected: usize,
        /// Actual number of characters.
        actual: usize,
    },
    /// String is too long (more than 64 characters).
    TooLong {
        /// Expected number of characters.
        expected: usize,
        /// Actual number of characters.
        actual: usize,
    },
    /// Invalid character at position.
    InvalidChar {
        /// The invalid character.
        char: char,
        /// Position in the string (0-indexed).
        position: usize,
    },
}

impl fmt::Display for BoardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoardError::TooShort { expected, actual } => {
                write!(
                    f,
                    "Board string too short: expected {expected} characters, got {actual}"
                )
            }
            BoardError::TooLong { expected, actual } => {
                write!(
                    f,
                    "Board string too long: expected {expected} characters, got {actual}"
                )
            }
            BoardError::InvalidChar { char, position } => {
                write!(
                    f,
                    "Invalid character '{char}' at position {position}: must be 'X', 'O', or '-'"
                )
            }
        }
    }
}

impl std::error::Error for BoardError {}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    fn reference_place(board: &Board, flipped: Bitboard, sq: Square) -> Board {
        let placed = 1u64 << sq.index();
        Board {
            player: Bitboard::new(board.opponent.bits() ^ flipped.bits()),
            opponent: Bitboard::new(board.player.bits() ^ flipped.bits() ^ placed),
        }
    }

    #[test]
    fn place_matches_reference_on_legal_moves() {
        let mut rng = StdRng::seed_from_u64(0x9e37_79b9_7f4a_7c15);
        let mut checked = 0;

        for _ in 0..200 {
            let mut board = Board::new();
            loop {
                let moves = board.legal_moves();
                if moves.is_empty() {
                    board = board.switch_players();
                    if !board.has_legal_moves() {
                        break;
                    }
                    continue;
                }

                for sq in moves.iter() {
                    let flipped = flip::flip(sq, board.player, board.opponent);
                    assert_eq!(
                        board.place(flipped, sq),
                        reference_place(&board, flipped, sq),
                        "{sq:?} on {board:?}"
                    );
                    checked += 1;
                }

                let index = rng.random_range(0..moves.count()) as usize;
                board = board.make_move(moves.iter().nth(index).unwrap());
            }
        }

        assert!(checked > 10_000);
    }

    #[test]
    fn place_keeps_sides_disjoint_for_any_input() {
        let mut rng = StdRng::seed_from_u64(0x2545_f491_4f6c_dd1d);

        for _ in 0..10_000 {
            let (a, b): (u64, u64) = (rng.random(), rng.random());
            let board = Board::from_bitboards(a & !b, b & !a & rng.random::<u64>());
            let flipped = Bitboard::new(rng.random());

            for sq in Square::iter() {
                let next = board.place(flipped, sq);
                assert!(
                    (next.player & next.opponent).is_empty(),
                    "{sq:?} flipping {flipped:?} on {board:?}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "player and opponent bitboards must not overlap")]
    fn test_from_bitboards_rejects_overlap() {
        Board::from_bitboards(Square::A1.bitboard(), Square::A1.bitboard());
    }

    #[test]
    fn test_from_string() {
        let board_string = "--------\
                            --------\
                            --------\
                            ---OX---\
                            ---XO---\
                            --------\
                            --------\
                            --------";
        let board = Board::from_string(board_string, PlayerColor::Black).unwrap();
        assert!(board.player().contains(Square::D5));
        assert!(board.player().contains(Square::E4));
        assert!(board.opponent().contains(Square::D4));
        assert!(board.opponent().contains(Square::E5));
    }

    #[test]
    fn test_from_string_white_perspective() {
        let board_string = "--------\
                            --------\
                            --------\
                            ---XO---\
                            ---OX---\
                            --------\
                            --------\
                            --------";
        let board = Board::from_string(board_string, PlayerColor::White).unwrap();
        // From White's perspective, O discs are the player
        assert!(board.player().contains(Square::E4));
        assert!(board.player().contains(Square::D5));
        assert!(board.opponent().contains(Square::D4));
        assert!(board.opponent().contains(Square::E5));
    }

    #[test]
    fn test_get_disc_at() {
        let board = Board::new();

        // Check discs from Black's perspective (Black is the first player)
        assert_eq!(board.disc_at(Square::D5, PlayerColor::Black), Disc::Black);
        assert_eq!(board.disc_at(Square::E4, PlayerColor::Black), Disc::Black);
        assert_eq!(board.disc_at(Square::D4, PlayerColor::Black), Disc::White);
        assert_eq!(board.disc_at(Square::E5, PlayerColor::Black), Disc::White);
        assert_eq!(board.disc_at(Square::A1, PlayerColor::Black), Disc::Empty);

        // Switch to White's perspective
        let white_board = board.switch_players();
        assert_eq!(
            white_board.disc_at(Square::D5, PlayerColor::White),
            Disc::Black
        );
        assert_eq!(
            white_board.disc_at(Square::E4, PlayerColor::White),
            Disc::Black
        );
        assert_eq!(
            white_board.disc_at(Square::D4, PlayerColor::White),
            Disc::White
        );
        assert_eq!(
            white_board.disc_at(Square::E5, PlayerColor::White),
            Disc::White
        );
    }

    #[test]
    fn test_is_game_over() {
        // Initial position - not over
        let board = Board::new();
        assert!(!board.is_game_over());

        // Full board - game over
        let full_board = Board::from_bitboards(u64::MAX, 0);
        assert!(full_board.is_game_over());

        // Player must pass but opponent can move - not over
        let pass_board = Board::from_bitboards(0x000000000000ff00, 0x00000000000000ff);
        assert!(!pass_board.is_game_over());
    }

    #[test]
    fn test_hash() {
        let board1 = Board::new();
        let board2 = Board::new();
        let board3 = Board::from_bitboards(1, 2);

        // Same boards should have same hash
        assert_eq!(board1.hash(), board2.hash());

        // Different boards should (likely) have different hashes
        assert_ne!(board1.hash(), board3.hash());

        // Switched boards should have different hashes
        let switched = board1.switch_players();
        assert_ne!(board1.hash(), switched.hash());
    }

    #[test]
    fn symmetry_transforms_apply_to_both_sides() {
        let board = Board::from_bitboards(
            Square::A2.bitboard() | Square::C4.bitboard(),
            Square::B1.bitboard() | Square::H7.bitboard(),
        );
        let board_transforms: [fn(&Board) -> Board; 7] = [
            Board::rotate_90_clockwise,
            Board::rotate_180_clockwise,
            Board::rotate_270_clockwise,
            Board::flip_vertical,
            Board::flip_horizontal,
            Board::flip_diag_a1h8,
            Board::flip_diag_a8h1,
        ];
        let bitboard_transforms: [fn(Bitboard) -> Bitboard; 7] = [
            Bitboard::rotate_90_clockwise,
            Bitboard::rotate_180_clockwise,
            Bitboard::rotate_270_clockwise,
            Bitboard::flip_vertical,
            Bitboard::flip_horizontal,
            Bitboard::flip_diag_a1h8,
            Bitboard::flip_diag_a8h1,
        ];

        for (transform_board, transform_bitboard) in
            board_transforms.into_iter().zip(bitboard_transforms)
        {
            let transformed = transform_board(&board);
            assert_eq!(transformed.player, transform_bitboard(board.player));
            assert_eq!(transformed.opponent, transform_bitboard(board.opponent));
        }
    }

    #[test]
    fn test_display() {
        let board = Board::new();
        let board_display = format!("{board}");
        let expected_display = "--------\n\
                                      --------\n\
                                      --------\n\
                                      ---OX---\n\
                                      ---XO---\n\
                                      --------\n\
                                      --------\n\
                                      --------";
        assert_eq!(board_display, expected_display);
    }

    #[test]
    fn test_final_disc_diff() {
        // Player wins 64-0
        let board = Board::from_bitboards(u64::MAX, 0);
        assert_eq!(board.final_disc_diff().value(), 64);

        // Opponent wins 0-64
        let board = Board::from_bitboards(0, u64::MAX);
        assert_eq!(board.final_disc_diff().value(), -64);

        // Draw 32-32
        let board = Board::from_bitboards(0x00000000FFFFFFFF, 0xFFFFFFFF00000000);
        assert_eq!(board.final_disc_diff().value(), 0);
    }

    #[test]
    fn test_solve_player_ahead() {
        // Player has 40 discs (bits 0-39), opponent has 20 discs (bits 40-59), 4 empties (bits 60-63)
        // Score = 40 * 2 - 64 = 16
        // diff = 16 + 4 = 20 > 0, so player gets all empties
        // Result = 20 + 4 = 24
        let board = Board::from_bitboards(0x000000FFFFFFFFFFu64, 0x0FFFFF0000000000u64);
        let player_count = board.player_count();
        let opponent_count = board.opponent_count();
        let n_empties = 64 - player_count - opponent_count;
        let score = board.solve_disc_diff(n_empties);
        // Player ahead: gets all empty squares (diff 20 + 4 empties).
        assert_eq!(score.value(), 24);
    }

    #[test]
    fn test_solve_opponent_ahead() {
        // Player has 20 discs (bits 0-19), opponent has 40 discs (bits 20-59), 4 empties (bits 60-63)
        // Score = 20 * 2 - 64 = -24
        // diff = -24 + 4 = -20 < 0, so player gets no empties
        // Result = -24
        let board = Board::from_bitboards(0x00000000000FFFFFu64, 0x0FFFFFFFFFF00000u64);
        let player_count = board.player_count();
        let opponent_count = board.opponent_count();
        let n_empties = 64 - player_count - opponent_count;
        let score = board.solve_disc_diff(n_empties);
        // Opponent ahead: player gets no empty squares.
        assert_eq!(score.value(), -24);
    }

    #[test]
    fn test_solve_tied() {
        // For diff == 0, we need: score + n_empties == 0
        // score = player_count * 2 - 64
        // So: player_count * 2 - 64 + n_empties == 0
        // Example: player_count = 30, n_empties = 4
        // 30 * 2 - 64 + 4 = 0

        // Create board with 30 player discs, 30 opponent discs, 4 empties
        // Player: bits 0-29 (30 bits)
        let player = 0x000000003FFFFFFFu64;
        // Opponent: bits 30-59 (30 bits)
        let opponent = 0x0FFFFFFFC0000000u64;

        let board = Board::from_bitboards(player, opponent);
        let n_empties = 64 - 30 - 30;

        // When diff == 0, empties are split, score is 0
        let score = board.solve_disc_diff(n_empties);
        assert_eq!(score.value(), 0);
    }

    #[test]
    fn test_from_string_too_short() {
        let result = Board::from_string("XXXXXXXX", PlayerColor::Black);
        assert!(result.is_err());
        match result.unwrap_err() {
            BoardError::TooShort { expected, actual } => {
                assert_eq!(expected, 64);
                assert_eq!(actual, 8);
            }
            _ => panic!("Expected TooShort error"),
        }
    }

    #[test]
    fn test_from_string_too_long() {
        let board_string = "-".repeat(65);
        let result = Board::from_string(&board_string, PlayerColor::Black);
        assert!(result.is_err());
        match result.unwrap_err() {
            BoardError::TooLong { expected, actual } => {
                assert_eq!(expected, 64);
                assert_eq!(actual, 65);
            }
            _ => panic!("Expected TooLong error"),
        }
    }

    #[test]
    fn test_from_string_invalid_char() {
        // Valid start but invalid character 'Z' at position 10
        let board_string = "----------Z".to_string() + &"-".repeat(53);
        let result = Board::from_string(&board_string, PlayerColor::Black);
        assert!(result.is_err());
        match result.unwrap_err() {
            BoardError::InvalidChar { char, position } => {
                assert_eq!(char, 'Z');
                assert_eq!(position, 10);
            }
            _ => panic!("Expected InvalidChar error"),
        }
    }

    #[test]
    fn test_unique_symmetric_boards_same_result() {
        // All symmetric variants should produce the same unique board
        let board = Board::from_bitboards(Square::A1.bitboard(), Square::H8.bitboard());

        let unique_original = board.unique();
        let unique_rot90 = board.rotate_90_clockwise().unique();
        let unique_rot180 = board.rotate_180_clockwise().unique();
        let unique_rot270 = board.rotate_270_clockwise().unique();
        let unique_flip_h = board.flip_horizontal().unique();
        let unique_flip_v = board.flip_vertical().unique();
        let unique_diag1 = board.flip_diag_a1h8().unique();
        let unique_diag2 = board.flip_diag_a8h1().unique();

        assert_eq!(unique_original.player.count(), board.player.count());
        assert_eq!(unique_original.opponent.count(), board.opponent.count());
        assert_eq!(unique_original, unique_rot90);
        assert_eq!(unique_original, unique_rot180);
        assert_eq!(unique_original, unique_rot270);
        assert_eq!(unique_original, unique_flip_h);
        assert_eq!(unique_original, unique_flip_v);
        assert_eq!(unique_original, unique_diag1);
        assert_eq!(unique_original, unique_diag2);
    }

    #[test]
    fn test_unique_selects_smallest() {
        // Create a board where we can verify the smallest is selected
        let board = Board::from_bitboards(Square::A1.bitboard(), Square::B2.bitboard());

        let unique = board.unique();

        // Verify that unique has the smallest (player, opponent) tuple
        let candidates = [
            board,
            board.rotate_90_clockwise(),
            board.rotate_180_clockwise(),
            board.rotate_270_clockwise(),
            board.flip_horizontal(),
            board.flip_vertical(),
            board.flip_diag_a1h8(),
            board.flip_diag_a8h1(),
        ];

        let expected = candidates
            .into_iter()
            .min_by_key(|b| (b.player.bits(), b.opponent.bits()))
            .unwrap();
        assert_eq!(unique, expected);
    }

    #[test]
    fn test_legal_moves_and_potential() {
        let board = Board::new();
        let (legal, potential) = board.legal_moves_and_potential();

        assert_eq!(legal.bits(), board.legal_moves().bits());
        assert_eq!(legal.count(), 4);
        assert_eq!(
            potential,
            board.player.legal_moves_and_potential(board.opponent).1
        );
        assert!(!potential.is_empty());
    }

    #[test]
    fn test_board_error_display() {
        assert_eq!(
            format!(
                "{}",
                BoardError::TooShort {
                    expected: 64,
                    actual: 8
                }
            ),
            "Board string too short: expected 64 characters, got 8"
        );
        assert_eq!(
            format!(
                "{}",
                BoardError::TooLong {
                    expected: 64,
                    actual: 65
                }
            ),
            "Board string too long: expected 64 characters, got 65"
        );
        assert_eq!(
            format!(
                "{}",
                BoardError::InvalidChar {
                    char: 'Z',
                    position: 10
                }
            ),
            "Invalid character 'Z' at position 10: must be 'X', 'O', or '-'"
        );
    }
}
