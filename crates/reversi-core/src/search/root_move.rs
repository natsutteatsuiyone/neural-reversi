//! Root move management.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::constants::MAX_PLY;
use crate::move_list::MoveList;
use crate::score::Score;
use crate::square::Square;

/// A root move with its search results and statistics.
#[derive(Clone, Debug)]
pub struct RootMove {
    /// The move square.
    pub sq: Square,
    /// Current best score for this move in the current iteration.
    pub score: Score,
    /// Running average score across iterations, used to center the aspiration
    /// window.
    pub average_score: Score,
    /// Running average of score × |score| across iterations, used to size
    /// the aspiration window.
    pub mean_squared_score: i64,
    /// Principal variation line starting from this move.
    pub pv: Vec<Square>,
}

impl RootMove {
    /// Creates a new root move for the given square.
    pub fn new(sq: Square) -> Self {
        Self {
            sq,
            score: -Score::INF,
            average_score: -Score::INF,
            mean_squared_score: 0,
            pv: Vec::new(),
        }
    }
}

/// Thread-safe container for root moves during search.
///
/// This struct manages the list of moves being searched at the root position,
/// along with Multi-PV state, shared by reference across search threads.
pub struct RootMoves {
    /// Shared list of root moves being searched.
    moves: Mutex<Vec<RootMove>>,
    /// Current PV index for Multi-PV search.
    /// Moves at indices < pv_idx are already part of earlier PV lines.
    pv_idx: AtomicUsize,
}

impl RootMoves {
    /// Creates a new root moves container from the current board position.
    pub fn new(board: &Board) -> Self {
        let move_list = MoveList::new(board);
        let mut moves = Vec::<RootMove>::with_capacity(move_list.count());
        for m in move_list.iter() {
            moves.push(RootMove::new(m.sq));
        }
        Self {
            moves: Mutex::new(moves),
            pv_idx: AtomicUsize::new(0),
        }
    }

    /// Updates a root move with its search results.
    ///
    /// # Panics
    ///
    /// Panics if `sq` is not found in the root move list.
    pub fn update(&self, sq: Square, score: Score, is_pv: bool, pv: &[Option<Square>; MAX_PLY]) {
        let mut moves = self.moves.lock().unwrap();
        let rm = moves.iter_mut().find(|rm| rm.sq == sq).unwrap();
        let squared = i64::from(score.value()) * i64::from(score.value().abs());
        if rm.average_score == -Score::INF {
            rm.average_score = score;
            rm.mean_squared_score = squared;
        } else {
            rm.average_score = (rm.average_score + score) / 2;
            rm.mean_squared_score = (rm.mean_squared_score + squared) / 2;
        }

        if is_pv {
            rm.score = score;
            rm.pv.clear();
            rm.pv.extend(pv.iter().map_while(|&sq| sq));
        } else {
            rm.score = -Score::INF;
        }
    }

    /// Returns the root move at the current PV index, or [`None`] if out of bounds.
    pub fn current_pv(&self) -> Option<RootMove> {
        let moves = self.moves.lock().unwrap();
        moves.get(self.pv_idx()).cloned()
    }

    /// Returns the root move at `idx`, or [`None`] if out of bounds.
    pub fn get(&self, idx: usize) -> Option<RootMove> {
        let moves = self.moves.lock().unwrap();
        moves.get(idx).cloned()
    }

    /// Sets the current PV index for Multi-PV search.
    pub fn set_pv_idx(&self, idx: usize) {
        self.pv_idx.store(idx, Ordering::Relaxed);
    }

    /// Returns the current PV index.
    #[inline]
    pub fn pv_idx(&self) -> usize {
        self.pv_idx.load(Ordering::Relaxed)
    }

    /// Returns a detached snapshot of the current root move order and scores.
    pub fn snapshot(&self) -> Vec<RootMove> {
        self.moves.lock().unwrap().clone()
    }

    /// Resets scores from `pv_idx` to end to `-Score::INF` before searching.
    pub fn reset_scores_from_pv_idx(&self) {
        let pv_idx = self.pv_idx();
        let mut moves = self.moves.lock().unwrap();
        for rm in moves.iter_mut().skip(pv_idx) {
            rm.score = -Score::INF;
        }
    }

    /// Sorts root moves from pv_idx to end by score (stable sort).
    pub fn sort_from_pv_idx(&self) {
        let pv_idx = self.pv_idx();
        let mut moves = self.moves.lock().unwrap();
        if pv_idx < moves.len() {
            moves[pv_idx..].sort_by_key(|m| std::cmp::Reverse(m.score));
        }
    }

    /// Sorts all root moves by score for final result ordering.
    pub fn sort_all(&self) {
        let mut moves = self.moves.lock().unwrap();
        moves.sort_by_key(|m| std::cmp::Reverse(m.score));
    }

    /// Returns the number of root moves available.
    pub fn count(&self) -> usize {
        self.moves.lock().unwrap().len()
    }

    /// Returns the bitboard of the moves remaining for the current PV line
    /// (`root_moves[pv_idx..]`).
    pub fn moves_bb_from_pv_idx(&self) -> Bitboard {
        let pv_idx = self.pv_idx();
        let moves = self.moves.lock().unwrap();
        moves[pv_idx.min(moves.len())..]
            .iter()
            .fold(Bitboard::new(0), |bb, rm| bb | rm.sq.bitboard())
    }

    /// Sets the PV index to `pv_idx` and moves the root moves outside
    /// `moves_mask` to the front, so that `root_moves[pv_idx..]` are the
    /// moves in the mask.
    ///
    /// `moves_mask` must exclude exactly `pv_idx` root moves.
    pub(in crate::search) fn prepare_for_mask(&self, pv_idx: usize, moves_mask: Bitboard) {
        self.pv_idx.store(pv_idx, Ordering::Relaxed);
        if pv_idx == 0 {
            return;
        }
        let mut moves = self.moves.lock().unwrap();
        let mut excluded_end = 0;
        for i in 0..moves.len() {
            if !moves_mask.contains(moves[i].sq) {
                moves.swap(excluded_end, i);
                excluded_end += 1;
            }
        }
        debug_assert_eq!(excluded_end, pv_idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::DiscScore;

    fn pv_array(line: &[Square]) -> [Option<Square>; MAX_PLY] {
        let mut pv = [None; MAX_PLY];
        for (slot, &sq) in pv.iter_mut().zip(line) {
            *slot = Some(sq);
        }
        pv
    }

    fn find<T>(rms: &RootMoves, sq: Square, f: impl Fn(&RootMove) -> T) -> T {
        rms.snapshot()
            .iter()
            .find(|rm| rm.sq == sq)
            .map(f)
            .expect("square should be present in the root moves")
    }

    fn squares(rms: &RootMoves) -> Vec<Square> {
        rms.snapshot().iter().map(|rm| rm.sq).collect()
    }

    #[test]
    fn update_seeds_then_halves_the_running_average() {
        let rms = RootMoves::new(&Board::new());
        let sq = rms.get(0).unwrap().sq;
        let pv = pv_array(&[sq]);

        rms.update(sq, Score::from_disc_diff(DiscScore::new(4)), true, &pv);
        assert_eq!(
            find(&rms, sq, |rm| rm.score),
            Score::from_disc_diff(DiscScore::new(4))
        );
        // Seeded from the -INF sentinel, the average takes the first score verbatim.
        assert_eq!(
            find(&rms, sq, |rm| rm.average_score),
            Score::from_disc_diff(DiscScore::new(4))
        );
        // 4 discs = 1024 scaled, squared: 1024 * 1024
        assert_eq!(find(&rms, sq, |rm| rm.mean_squared_score), 1_048_576);

        rms.update(sq, Score::from_disc_diff(DiscScore::new(8)), true, &pv);
        assert_eq!(
            find(&rms, sq, |rm| rm.score),
            Score::from_disc_diff(DiscScore::new(8))
        );
        // (4 + 8) / 2 == 6
        assert_eq!(
            find(&rms, sq, |rm| rm.average_score),
            Score::from_disc_diff(DiscScore::new(6))
        );
        // (1024² + 2048²) / 2
        assert_eq!(find(&rms, sq, |rm| rm.mean_squared_score), 2_621_440);
    }

    #[test]
    fn update_non_pv_resets_score_but_still_folds_the_average() {
        let rms = RootMoves::new(&Board::new());
        let sq = rms.get(0).unwrap().sq;
        let pv = pv_array(&[sq]);

        rms.update(sq, Score::from_disc_diff(DiscScore::new(4)), true, &pv);
        rms.update(sq, Score::from_disc_diff(DiscScore::new(8)), false, &pv);

        assert_eq!(find(&rms, sq, |rm| rm.score), -Score::INF);
        assert_eq!(
            find(&rms, sq, |rm| rm.average_score),
            Score::from_disc_diff(DiscScore::new(6))
        );
    }

    #[test]
    fn score_history_rounds_toward_zero_and_survives_reset_and_sort() {
        let roots = RootMoves::new(&Board::new());
        let sq = roots.get(1).unwrap().sq;
        let pv = pv_array(&[sq]);

        roots.update(sq, Score::from_raw(-3), true, &pv);
        roots.update(sq, Score::from_raw(2), false, &pv);
        roots.reset_scores_from_pv_idx();
        assert_eq!(find(&roots, sq, |rm| rm.average_score), Score::ZERO);
        assert_eq!(find(&roots, sq, |rm| rm.mean_squared_score), -2);

        roots.update(sq, Score::from_raw(-3), true, &pv);
        roots.sort_from_pv_idx();
        let root = roots.current_pv().unwrap();
        assert_eq!(root.sq, sq);
        assert_eq!(root.average_score, Score::from_raw(-1));
        assert_eq!(root.mean_squared_score, -5);
    }

    #[test]
    fn update_copies_the_pv_until_the_none_sentinel() {
        let rms = RootMoves::new(&Board::new());
        let sq = rms.get(0).unwrap().sq;
        let pv = pv_array(&[sq, Square::C3, Square::H8]); // trailing entries stay None

        rms.update(sq, Score::from_disc_diff(DiscScore::new(1)), true, &pv);

        assert_eq!(
            find(&rms, sq, |rm| rm.pv.clone()),
            vec![sq, Square::C3, Square::H8]
        );
    }

    #[test]
    #[should_panic(expected = "on a `None` value")]
    fn update_panics_for_a_square_not_in_the_root_list() {
        // The expected message pins the missing-square `Option::unwrap()` panic,
        // distinguishing it from the lock's `Result::unwrap()` (an `Err` value).
        let rms = RootMoves::new(&Board::new());
        // A1 is never a legal opening move, so it is absent from the root list.
        rms.update(Square::A1, Score::ZERO, true, &pv_array(&[Square::A1]));
    }

    #[test]
    fn sort_from_pv_idx_orders_the_tail_by_descending_score() {
        let rms = RootMoves::new(&Board::new());
        let sqs = squares(&rms);
        for (i, &sq) in sqs.iter().enumerate() {
            rms.update(
                sq,
                Score::from_disc_diff(DiscScore::new(i as i32)),
                true,
                &pv_array(&[sq]),
            );
        }

        rms.set_pv_idx(1);
        rms.sort_from_pv_idx();

        let mut expected_tail = sqs[1..].to_vec();
        expected_tail.reverse();
        assert_eq!(squares(&rms)[0], sqs[0]);
        assert_eq!(squares(&rms)[1..], expected_tail);
    }

    #[test]
    fn moves_bb_from_pv_idx_respects_the_pv_window() {
        let board = Board::new();
        let rms = RootMoves::new(&board);
        let sqs = squares(&rms);

        assert_eq!(rms.moves_bb_from_pv_idx(), board.legal_moves().bitboard());

        rms.set_pv_idx(1);
        assert_eq!(
            rms.moves_bb_from_pv_idx(),
            board.legal_moves().bitboard() & !sqs[0].bitboard()
        );
    }

    #[test]
    fn reset_scores_from_pv_idx_resets_only_tail_scores() {
        let rms = RootMoves::new(&Board::new());
        let sqs = squares(&rms);
        for (i, &sq) in sqs.iter().enumerate() {
            rms.update(
                sq,
                Score::from_disc_diff(DiscScore::new((i + 1) as i32)),
                true,
                &pv_array(&[sq]),
            );
        }

        rms.set_pv_idx(1);
        rms.reset_scores_from_pv_idx();

        assert_eq!(
            rms.get(0).unwrap().score,
            Score::from_disc_diff(DiscScore::new(1))
        );
        for i in 1..sqs.len() {
            assert_eq!(rms.get(i).unwrap().score, -Score::INF);
        }
    }

    #[test]
    fn prepare_for_mask_preserves_rows_for_every_published_opening_subset() {
        let board = Board::new();
        let main = RootMoves::new(&board);
        let helper = RootMoves::new(&board);
        let sqs = squares(&main);
        assert_eq!(sqs.len(), 4);

        for (i, &sq) in sqs.iter().enumerate() {
            let pv = pv_array(&[sq, Square::H8]);
            helper.update(sq, Score::from_raw(10 + i as i32), true, &pv);
            helper.update(sq, Score::from_raw(i as i32), true, &pv);
        }
        helper.sort_all(); // Each helper keeps its own order across root jobs.
        assert_eq!(
            squares(&helper),
            sqs.iter().rev().copied().collect::<Vec<_>>()
        );
        let original = helper.snapshot();

        for subset in 0u32..(1 << sqs.len()) {
            let mut expected = Bitboard::new(0);
            for (i, &sq) in sqs.iter().enumerate() {
                let active = subset & (1 << i) != 0;
                if active {
                    expected |= sq.bitboard();
                }
                // Sorting puts the previously selected PV moves first.
                let score = Score::from_raw(if active { 0 } else { 1 });
                main.update(sq, score, true, &pv_array(&[sq]));
            }
            main.sort_all();
            main.set_pv_idx(sqs.len() - subset.count_ones() as usize);
            let published = main.moves_bb_from_pv_idx();
            assert_eq!(published, expected, "subset {subset:#06b}");

            helper.prepare_for_mask(main.pv_idx(), published);
            let rows = helper.snapshot();
            assert_eq!(helper.pv_idx(), main.pv_idx());
            assert_eq!(helper.moves_bb_from_pv_idx(), expected);
            assert_eq!(rows.len(), original.len());
            for row in &original {
                let i = rows.iter().position(|r| r.sq == row.sq).unwrap();
                assert_eq!(i >= helper.pv_idx(), expected.contains(row.sq));
                assert_eq!(rows[i].score, row.score);
                assert_eq!(rows[i].average_score, row.average_score);
                assert_eq!(rows[i].mean_squared_score, row.mean_squared_score);
                assert_eq!(rows[i].pv, row.pv);
            }
        }
    }
}
