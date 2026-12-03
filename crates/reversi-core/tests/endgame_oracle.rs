use std::sync::Arc;

use reversi_core::board::Board;
use reversi_core::engine::Engine;
use reversi_core::eval::Eval;
use reversi_core::level::Level;
use reversi_core::probcut::Selectivity;
use reversi_core::score::{DiscScore, Score};
use reversi_core::search::SearchRunOptions;
use reversi_core::square::Square;

// An independent rules and scoring oracle. The border ends every ray. On the
// playable squares, 0 is empty and +/-1 are the two players.
#[derive(Clone, Copy)]
struct Mailbox([i8; 100]);

fn cell(sq: Square) -> usize {
    11 + sq.index() / 8 * 10 + sq.index() % 8
}

impl Mailbox {
    fn from_board(board: &Board) -> Self {
        let mut cells = [2; 100];
        for sq in Square::iter() {
            cells[cell(sq)] =
                i8::from(board.player().contains(sq)) - i8::from(board.opponent().contains(sq));
        }
        Self(cells)
    }

    fn play(&self, square: usize, side: i8) -> Option<Self> {
        if self.0[square] != 0 {
            return None;
        }
        let mut next = *self;
        let mut legal = false;
        for step in [-11, -10, -9, -1, 1, 9, 10, 11] {
            let adjacent = square.wrapping_add_signed(step);
            let mut end = adjacent;
            while self.0[end] == -side {
                end = end.wrapping_add_signed(step);
            }
            if end != adjacent && self.0[end] == side {
                legal = true;
                while end != square {
                    end = end.wrapping_add_signed(-step);
                    next.0[end] = side;
                }
            }
        }
        legal.then_some(next)
    }

    fn terminal(&self, side: i8) -> i32 {
        let mut diff = 0_i32;
        let mut empty = 0;
        for &disc in &self.0 {
            match disc {
                -1 | 1 => diff += i32::from(side * disc),
                0 => empty += 1,
                _ => (),
            }
        }
        diff + diff.signum() * empty
    }

    // Plain alpha-beta to two passes. No TT, selectivity, endgame shortcuts,
    // shared move generator, or dependence on the engine's move ordering.
    fn solve(&self, side: i8, mut alpha: i32, beta: i32, passed: bool) -> i32 {
        let mut best = -65;
        for square in 11..=88 {
            if let Some(next) = self.play(square, side) {
                best = best.max(-next.solve(-side, -beta, -alpha, false));
                if best >= beta {
                    break;
                }
                alpha = alpha.max(best);
            }
        }
        if best > -65 {
            best
        } else if passed {
            self.terminal(side)
        } else {
            -self.solve(-side, -beta, -alpha, true)
        }
    }
}

fn replay(record: &str) -> Board {
    let mut board = Board::new();
    for sq in Square::parse_sequence(record).unwrap() {
        if !board.has_legal_moves() {
            board = board.switch_players();
        }
        assert!(board.is_legal_move(sq), "illegal fixture move {sq}");
        board = board.make_move(sq);
    }
    board
}

#[test]
fn abdada_exact_scores_match_independent_rules_and_search() {
    // Positions reached from the standard opening. The 13-empty root has
    // tied best moves, the 14-empty root is drawn, the 16-empty root can force a pass, and
    // the 19-empty root reaches the deep in-flight claim threshold.
    let positions = [
        (
            13,
            "d3c3c4e3f3d6c6c5e6e7f6c7e8g3e2f1b6b7c8d7a7d8e1d1d2c2b3b8a8a6b5a5a4b4a3f5g5b2b1c1f2f4g1g2h2g7h8",
        ),
        (
            14,
            "d3c3c4c5c6f4b3b7e6c2d1f7g8d6e3f3g4g3g5f5b5b4c7b8f6b2a1d2d7c1b1a2c8h4g2d8e8a5a6a7a8b6a4a3e1e2",
        ),
        (
            16,
            "d3c3c4e3e2b4f5e6f3g3g4h3h5g2g1d1c6c5e1h1c1f1b3b7a5a3d2b2b1a1f2c2d7a4a2a6c7f7a7b5a8c8h4h2",
        ),
        (
            19,
            "e6f6f5d6c3g4g6f4g7e3d7b2g5d8e7e8h3h6h7g8h5h4d3h8f7f8b3f3a1h2g3f2a3b4c5b5a5b6c7b7a7",
        ),
    ];

    let eval = Arc::new(Eval::with_weight_files(None, None).unwrap());
    for (empties, record) in positions {
        let board = replay(record);
        assert_eq!(board.empty_count(), empties);
        let oracle = Mailbox::from_board(&board);
        let expected: Vec<_> = Square::iter()
            .filter_map(|sq| {
                let child = oracle.play(cell(sq), 1)?;
                let discs = -child.solve(-1, -65, 65, false);
                Some((sq, Score::from_disc_diff(DiscScore::new(discs))))
            })
            .collect();
        let best = expected.iter().map(|&(_, score)| score).max().unwrap();
        for threads in [1, 4, 8] {
            let engine = Engine::from_eval(eval.clone(), 8, Some(threads));
            let game = engine.open();
            for multi_pv in [true, false] {
                let options = SearchRunOptions::with_level(Level::perfect()).multi_pv(multi_pv);
                let result = engine.search(game, &board, &options);
                let context = format!("{empties} empties, {threads} threads, multi_pv={multi_pv}");
                assert!(result.is_endgame(), "{context}");
                assert_eq!(result.selectivity(), Selectivity::None, "{context}");
                assert_eq!(result.score(), Some(best), "{context}");
                assert!(
                    expected.contains(&(result.best_move().unwrap(), best)),
                    "{context}"
                );
                if multi_pv {
                    let mut scores: Vec<_> =
                        result.pv_moves().iter().map(|m| (m.sq, m.score)).collect();
                    scores.sort_by_key(|(sq, _)| sq.index());
                    assert_eq!(scores, expected, "{context}");
                }
            }
        }
    }
}
