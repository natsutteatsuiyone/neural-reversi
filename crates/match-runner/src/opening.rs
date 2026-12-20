use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use reversi_core::{
    board::Board, disc::Disc, game_state::GameState, player_color::PlayerColor, square::Square,
};

pub(crate) enum Openings {
    File(Vec<String>),
    Ggs { discs: u8, pairs: u32, seed: u64 },
}

impl Openings {
    pub(crate) fn seed(&self) -> Option<u64> {
        match self {
            Self::File(_) => None,
            Self::Ggs { seed, .. } => Some(*seed),
        }
    }

    pub(crate) fn pairs(&self) -> Box<dyn ExactSizeIterator<Item = Opening> + '_> {
        match self {
            Self::File(sequences) => Box::new(sequences.iter().cloned().map(Opening::Sequence)),
            &Self::Ggs { discs, pairs, seed } => {
                // JSONL v2 identifies this exact generator and seeded RNG stream.
                let mut rng = StdRng::seed_from_u64(seed);
                Box::new(
                    (0..pairs).map(move |_| Opening::Position(random_position(discs, &mut rng))),
                )
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum Opening {
    Sequence(String),
    Position(GameState),
}

impl Opening {
    pub(crate) fn description(&self) -> String {
        match self {
            Self::Sequence(moves) => moves.clone(),
            Self::Position(state) => {
                let side = match state.side_to_move() {
                    PlayerColor::Black => 'B',
                    PlayerColor::White => 'W',
                };
                format!("{} {side}", board_string(state))
            }
        }
    }
}

pub(crate) fn board_string(state: &GameState) -> String {
    Square::iter()
        .map(|sq| state.board().disc_at(sq, state.side_to_move()).to_char())
        .collect()
}

fn allowed(sq: Square) -> bool {
    let index = sq.index();
    !((index % 8 < 2 || index % 8 >= 6) && (index / 8 < 2 || index / 8 >= 6))
}

fn scattered(discs: u8, rng: &mut impl RngExt) -> GameState {
    let mut squares = Vec::new();
    for ring in 0..4 {
        let mut members: Vec<_> = Square::iter()
            .filter(|&sq| {
                let index = sq.index() as i32;
                allowed(sq)
                    && ((2 * (index % 8) - 7).abs().max((2 * (index / 8) - 7).abs()) - 1) / 2
                        == ring
            })
            .collect();
        members.shuffle(rng);
        squares.extend(members);
    }
    let squares = &mut squares[..discs as usize];
    squares.shuffle(rng);
    let mut whites = discs / 2;
    if discs % 2 == 1 && rng.random_bool(0.5) {
        whites += 1;
    }
    let imbalance = whites / 3;
    whites = (i16::from(whites) + rng.random_range(0..=2 * imbalance) as i16 - i16::from(imbalance))
        as u8;
    let mut colors: Vec<_> = (0..discs)
        .map(|n| if n < whites { Disc::White } else { Disc::Black })
        .collect();
    colors.shuffle(rng);
    let mut text = ['-'; 64];
    for (&sq, disc) in squares.iter().zip(colors) {
        text[sq.index()] = disc.to_char();
    }
    let side = if discs.is_multiple_of(2) {
        PlayerColor::Black
    } else {
        PlayerColor::White
    };
    let board = Board::from_string(&text.iter().collect::<String>(), side).unwrap();
    GameState::from_board(board, side)
}

fn random_position(discs: u8, rng: &mut impl RngExt) -> GameState {
    if discs >= 10 && rng.random_bool(0.5) {
        for _ in 0..5 {
            let initial = scattered(5, rng);
            let mut board = *initial.board();
            let mut side = initial.side_to_move();
            let mut completed = true;
            for _ in 5..discs {
                let moves: Vec<_> = Square::iter()
                    .filter(|&sq| allowed(sq) && board.is_legal_move(sq))
                    .collect();
                if moves.is_empty() {
                    completed = false;
                    break;
                }
                board = board.make_move(moves[rng.random_range(0..moves.len())]);
                side = side.opposite();
            }
            let minimum = u32::from(discs / 4).max(3);
            if completed && board.player_count() > minimum && board.opponent_count() > minimum {
                return GameState::from_board(board, side);
            }
        }
    }
    scattered(discs, rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_positions_preserve_server_invariants_and_seed() {
        let mut one = StdRng::seed_from_u64(42);
        let mut two = StdRng::seed_from_u64(42);
        for discs in 4..=48 {
            for _ in 0..20 {
                let state = random_position(discs, &mut one);
                assert_eq!(
                    board_string(&state),
                    board_string(&random_position(discs, &mut two))
                );
                assert_eq!(
                    state.board().player_count() + state.board().opponent_count(),
                    u32::from(discs)
                );
                assert_eq!(
                    state.side_to_move(),
                    if discs.is_multiple_of(2) {
                        PlayerColor::Black
                    } else {
                        PlayerColor::White
                    }
                );
                // GGS excludes the four 2x2 corners. This literal is independent
                // of the generator's allowed() predicate.
                const FORBIDDEN_CORNERS: u64 = 0xc3c3_0000_0000_c3c3;
                let occupied = state.board().player().bits() | state.board().opponent().bits();
                assert_eq!(occupied & FORBIDDEN_CORNERS, 0);
                if discs == 48 {
                    assert_eq!(occupied, !FORBIDDEN_CORNERS);
                }
            }
        }
    }
}
