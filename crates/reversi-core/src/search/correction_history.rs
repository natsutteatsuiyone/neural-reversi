//! Corrections to the main network's evaluation, learned during midgame search.

use std::sync::Mutex;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::score::{DiscScore, Score};
use crate::search::Depth;
use crate::transposition_table::Bound;

/// Index bits of [`CorrectionHistory`].
const CORRECTION_BITS: u32 = 16;

/// Squares whose discs key [`CorrectionHistory`]: the outer ring of the board
/// and the X-squares.
///
/// ```text
///   A B C D E F G H
/// 1 # # # # # # # #
/// 2 # # . . . . # #
/// 3 # . . . . . . #
/// 4 # . . . . . . #
/// 5 # . . . . . . #
/// 6 # . . . . . . #
/// 7 # # . . . . # #
/// 8 # # # # # # # #
/// ```
const CORRECTION_KEY_MASK: Bitboard = Bitboard::new(0xFFC3_8181_8181_C3FF);

/// Largest correction, and largest gap between a search score and the
/// corrected evaluation that one update takes in.
const CORRECTION_LIMIT: Score = Score::from_disc_diff(DiscScore::new(8));

/// Search depth from which an update takes the full step.
const CORRECTION_FULL_STEP_DEPTH: Depth = 16;

/// Divisor of the update step; a full step moves an entry by
/// `CORRECTION_FULL_STEP_DEPTH / CORRECTION_STEP_DIV` of the gap.
const CORRECTION_STEP_DIV: i32 = 64;

const _: () = assert!(CORRECTION_LIMIT.value() <= i16::MAX as i32);

/// Corrections to the main network's evaluation, learned by one search thread
/// from how far search scores land from it.
pub(in crate::search) struct CorrectionHistory(Box<[i16; 1 << CORRECTION_BITS]>);

const _: () =
    assert!(std::mem::size_of::<Option<CorrectionHistory>>() == std::mem::size_of::<usize>());

/// The [`CorrectionHistory`] of every search thread, kept across the searches
/// of one game.
#[derive(Default)]
pub(crate) struct CorrectionHistories(Mutex<Vec<Option<CorrectionHistory>>>);

impl CorrectionHistories {
    /// Takes thread `idx`'s history for a search, or allocates a zeroed one
    /// outside the mutex if it has none.
    pub(in crate::search) fn take(&self, idx: usize) -> CorrectionHistory {
        let existing = self.0.lock().unwrap().get_mut(idx).and_then(Option::take);
        existing.unwrap_or_else(CorrectionHistory::new)
    }

    /// Keeps thread `idx`'s history for its next search.
    pub(in crate::search) fn put(&self, idx: usize, history: CorrectionHistory) {
        let mut slots = self.0.lock().unwrap();
        if slots.len() <= idx {
            slots.resize_with(idx + 1, || None);
        }
        slots[idx] = Some(history);
    }

    /// Drops every history.
    pub(crate) fn clear(&self) {
        self.0.lock().unwrap().clear();
    }
}

impl CorrectionHistory {
    /// Allocates a zeroed table directly on the heap without a 128 KiB stack
    /// temporary.
    fn new() -> Self {
        let entries: Box<[i16; 1 << CORRECTION_BITS]> = vec![0; 1 << CORRECTION_BITS]
            .into_boxed_slice()
            .try_into()
            .expect("correction history length matches table size");
        Self(entries)
    }

    #[inline(always)]
    fn index(board: &Board) -> usize {
        let player = (board.player() & CORRECTION_KEY_MASK).bits();
        let opponent = (board.opponent() & CORRECTION_KEY_MASK).bits();
        let product = u128::from(player ^ 0x9E37_79B9_7F4A_7C15)
            * u128::from(opponent ^ 0xC2B2_AE3D_27D4_EB4F);
        let hash = product as u64 ^ (product >> 64) as u64;
        (hash >> (u64::BITS - CORRECTION_BITS)) as usize
    }

    #[inline(always)]
    fn correct_at(&self, idx: usize, eval: Score) -> Score {
        (eval + i32::from(self.0[idx])).clamp(Score::MIN + 1, Score::MAX - 1)
    }

    /// Returns `eval` corrected for positions sharing `board`'s key squares.
    #[inline(always)]
    pub(in crate::search) fn correct(&self, board: &Board, eval: Score) -> Score {
        self.correct_at(Self::index(board), eval)
    }

    /// Moves the correction for `board`'s key squares by part of the gap between a
    /// search `score` and the main network's `raw_eval` corrected with the
    /// current table.
    ///
    /// A bound counts only when it shows the gap's sign.
    pub(in crate::search) fn update(
        &mut self,
        board: &Board,
        raw_eval: Score,
        score: Score,
        bound: Bound,
        depth: Depth,
    ) {
        let idx = Self::index(board);
        let eval = self.correct_at(idx, raw_eval);
        let shows_gap = match bound {
            Bound::Lower => score > eval,
            Bound::Upper => score < eval,
            Bound::Exact => true,
            Bound::None => false,
        };
        if !shows_gap {
            return;
        }

        let limit = CORRECTION_LIMIT.value();
        let gap = (score - eval).value().clamp(-limit, limit);
        let step = depth.min(CORRECTION_FULL_STEP_DEPTH) as i32;
        let entry = &mut self.0[idx];
        *entry = (i32::from(*entry) + gap * step / CORRECTION_STEP_DIV).clamp(-limit, limit) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_measures_gap_against_current_correction() {
        let mut history = CorrectionHistory::new();
        let board = Board::new();
        let score = Score::from_disc_diff(DiscScore::new(4));

        // A full step moves the entry by a quarter of the gap: 4 → 1 disc, then
        // by a quarter of the remaining 3 discs, not of the original 4.
        history.update(
            &board,
            Score::ZERO,
            score,
            Bound::Exact,
            CORRECTION_FULL_STEP_DEPTH,
        );
        history.update(
            &board,
            Score::ZERO,
            score,
            Bound::Exact,
            CORRECTION_FULL_STEP_DEPTH,
        );

        let expected = Score::from_raw(Score::SCALE + 3 * Score::SCALE / 4);
        assert_eq!(history.correct(&board, Score::ZERO), expected);
    }

    #[test]
    fn bound_filters_updates_by_gap_sign() {
        let mut history = CorrectionHistory::new();
        let board = Board::new();
        let high = Score::from_disc_diff(DiscScore::new(4));
        let low = Score::from_disc_diff(DiscScore::new(-4));

        // Bound::None never updates; Lower ignores score <= eval; Upper ignores score >= eval.
        history.update(&board, Score::ZERO, high, Bound::None, 16);
        history.update(&board, Score::ZERO, low, Bound::Lower, 16);
        history.update(&board, Score::ZERO, Score::ZERO, Bound::Lower, 16);
        history.update(&board, Score::ZERO, high, Bound::Upper, 16);
        history.update(&board, Score::ZERO, Score::ZERO, Bound::Upper, 16);
        assert_eq!(history.correct(&board, Score::ZERO), Score::ZERO);

        // Lower updates when score > eval, and Upper updates when score < eval.
        history.update(&board, Score::ZERO, high, Bound::Lower, 16);
        assert!(history.correct(&board, Score::ZERO) > Score::ZERO);

        history.update(&board, Score::ZERO, low, Bound::Upper, 16);
        assert!(history.correct(&board, Score::ZERO) < Score::from_disc_diff(DiscScore::new(1)));
    }

    #[test]
    fn correction_and_corrected_eval_clamp_to_limits() {
        let mut history = CorrectionHistory::new();
        let board = Board::new();
        let huge = Score::from_disc_diff(DiscScore::new(40));

        for _ in 0..64 {
            history.update(&board, Score::ZERO, huge, Bound::Exact, 32);
        }
        assert_eq!(history.correct(&board, Score::ZERO), CORRECTION_LIMIT);
        assert_eq!(history.correct(&board, Score::MAX - 1), Score::MAX - 1);

        for _ in 0..128 {
            history.update(&board, Score::ZERO, -huge, Bound::Exact, 32);
        }
        assert_eq!(history.correct(&board, Score::ZERO), -CORRECTION_LIMIT);
        assert_eq!(history.correct(&board, Score::MIN + 1), Score::MIN + 1);
    }

    #[test]
    fn depth_scales_step_linearly_and_caps_at_full_step_depth() {
        let board = Board::new();
        let target = Score::from_disc_diff(DiscScore::new(4));

        let mut shallow = CorrectionHistory::new();
        shallow.update(&board, Score::ZERO, target, Bound::Exact, 4);
        assert_eq!(
            shallow.correct(&board, Score::ZERO),
            Score::from_raw(target.value() * 4 / CORRECTION_STEP_DIV)
        );

        let mut at_cap = CorrectionHistory::new();
        let mut above_cap = CorrectionHistory::new();
        at_cap.update(
            &board,
            Score::ZERO,
            target,
            Bound::Exact,
            CORRECTION_FULL_STEP_DEPTH,
        );
        above_cap.update(
            &board,
            Score::ZERO,
            target,
            Bound::Exact,
            CORRECTION_FULL_STEP_DEPTH + 10,
        );
        assert_eq!(
            at_cap.correct(&board, Score::ZERO),
            above_cap.correct(&board, Score::ZERO)
        );
    }

    #[test]
    fn key_ignores_interior_squares_and_tracks_outer_ring_and_x_squares() {
        use crate::square::Square;

        let base = Board::new();
        // D3 is interior (outside CORRECTION_KEY_MASK); A1 and B2 are inside the mask.
        let interior_changed =
            Board::from_bitboards(base.player() | Square::D3.bitboard(), base.opponent());
        let corner_changed =
            Board::from_bitboards(base.player() | Square::A1.bitboard(), base.opponent());
        let x_sq_changed =
            Board::from_bitboards(base.player() | Square::B2.bitboard(), base.opponent());

        assert_eq!(
            CorrectionHistory::index(&base),
            CorrectionHistory::index(&interior_changed)
        );
        assert_ne!(
            CorrectionHistory::index(&base),
            CorrectionHistory::index(&corner_changed)
        );
        assert_ne!(
            CorrectionHistory::index(&base),
            CorrectionHistory::index(&x_sq_changed)
        );
    }

    #[test]
    fn correction_histories_persist_per_thread_and_clear_resets_them() {
        let store = CorrectionHistories::default();
        let board = Board::new();
        let mut h = store.take(2);
        h.update(
            &board,
            Score::ZERO,
            Score::from_disc_diff(DiscScore::new(4)),
            Bound::Exact,
            16,
        );
        let saved = h.correct(&board, Score::ZERO);
        assert!(saved > Score::ZERO);

        store.put(2, h);
        // Taking slot 0 does not disturb slot 2.
        assert_eq!(store.take(0).correct(&board, Score::ZERO), Score::ZERO);
        let restored = store.take(2);
        assert_eq!(restored.correct(&board, Score::ZERO), saved);

        store.put(2, restored);
        store.clear();
        assert_eq!(store.take(2).correct(&board, Score::ZERO), Score::ZERO);
    }
}
