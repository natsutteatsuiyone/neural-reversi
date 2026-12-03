//! Ancestors of the current endgame node that a TT entry may cut.
//!
//! Another thread searching the same subtree can store a result that cuts
//! one of this thread's ancestors. The stack records the NonPV ancestors deep
//! enough to matter and probes the TT for them at intervals. On a hit the
//! search unwinds to the hit nearest the root, which returns the stored
//! score; the frames in between return without storing anything.

use std::num::NonZeroU8;

use crate::board::Board;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::transposition_table::TranspositionTable;
use crate::types::Depth;

/// Capacity of the stack; frames beyond it go untracked.
const MAX_ANCESTORS: usize = 32;

/// Nodes a thread searches between TT probes of its tracked ancestors.
const ANCESTOR_CHECK_INTERVAL: u64 = 1024;

/// Minimum depth at which a node is tracked as an ancestor.
pub(in crate::search) const ANCESTOR_MIN_DEPTH: Depth = 16;

/// Position of a tracked frame in the stack, returned by
/// [`AncestorStack::push`] and handed back to [`AncestorStack::pop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::search) struct AncestorMark(NonZeroU8);

/// Sentinel mark used to unwind a speculative PV sibling search without
/// matching any real ancestor frame (`1..=MAX_ANCESTORS`).
const SPECULATION_UNWIND_MARK: AncestorMark =
    AncestorMark(NonZeroU8::new(u8::MAX).expect("u8::MAX is non-zero"));

const _: () = assert!(MAX_ANCESTORS < u8::MAX as usize);

impl AncestorMark {
    #[inline(always)]
    fn from_index(idx: usize) -> Self {
        debug_assert!(idx < MAX_ANCESTORS);
        Self(NonZeroU8::new((idx + 1) as u8).expect("ancestor index + 1 is non-zero"))
    }

    #[inline(always)]
    fn index(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

#[derive(Clone, Copy)]
struct AncestorEntry {
    board: Board,
    hash: u64,
    depth: Depth,
    beta: Score,
}

impl Default for AncestorEntry {
    fn default() -> Self {
        Self {
            board: Board::from_bitboards(0, 0),
            hash: 0,
            depth: 0,
            beta: Score::ZERO,
        }
    }
}

#[derive(Clone, Copy)]
struct AncestorCutoff {
    mark: AncestorMark,
    score: Score,
}

/// Tracked ancestors of the current node and the cutoff the search is
/// unwinding to, if any.
pub(in crate::search) struct AncestorStack {
    entries: [AncestorEntry; MAX_ANCESTORS],
    len: usize,
    next_check_nodes: u64,
    cutoff: Option<AncestorCutoff>,
}

impl Default for AncestorStack {
    fn default() -> Self {
        Self {
            entries: [AncestorEntry::default(); MAX_ANCESTORS],
            len: 0,
            next_check_nodes: ANCESTOR_CHECK_INTERVAL,
            cutoff: None,
        }
    }
}

impl AncestorStack {
    /// Returns `true` while the search is returning to a cut ancestor.
    #[inline(always)]
    pub(in crate::search) fn is_unwinding(&self) -> bool {
        self.cutoff.is_some()
    }

    /// Tracks a node and returns its mark, or `None` when the stack is full.
    #[inline(always)]
    pub(in crate::search) fn push(
        &mut self,
        board: Board,
        hash: u64,
        depth: Depth,
        beta: Score,
    ) -> Option<AncestorMark> {
        let idx = self.len;
        if idx < MAX_ANCESTORS {
            self.entries[idx] = AncestorEntry {
                board,
                hash,
                depth,
                beta,
            };
            self.len = idx + 1;
            Some(AncestorMark::from_index(idx))
        } else {
            None
        }
    }

    /// Removes the frame `mark` names; `None` names an untracked frame.
    ///
    /// Returns the stored score when the frame is the cut ancestor, which
    /// ends the unwinding.
    #[inline(always)]
    pub(in crate::search) fn pop(&mut self, mark: Option<AncestorMark>) -> Option<Score> {
        let mark = mark?;
        self.len = mark.index();
        if let Some(cutoff) = self.cutoff
            && cutoff.mark == mark
        {
            self.cutoff = None;
            return Some(cutoff.score);
        }
        None
    }

    /// Empties the stack and schedules the next probe
    /// [`ANCESTOR_CHECK_INTERVAL`] nodes after `n_nodes`.
    #[inline(always)]
    pub(in crate::search) fn clear(&mut self, n_nodes: u64) {
        self.len = 0;
        self.cutoff = None;
        self.next_check_nodes = n_nodes + ANCESTOR_CHECK_INTERVAL;
    }

    /// Returns `true` when `n_nodes` has reached the next periodic check
    /// threshold.
    #[inline(always)]
    pub(in crate::search) fn is_check_due(&self, n_nodes: u64) -> bool {
        n_nodes >= self.next_check_nodes
    }

    /// Visits the TT hash of every tracked ancestor, for batch prefetching
    /// before probing.
    #[inline(always)]
    pub(in crate::search) fn for_each_hash(&self, mut f: impl FnMut(u64)) {
        for entry in &self.entries[..self.len] {
            f(entry.hash);
        }
    }

    /// Probes the TT for any tracked ancestors immediately, advancing the
    /// next check threshold whether or not the stack is empty.
    ///
    /// Deep stacks (`len >= 8`) double the interval to bound DRAM TT probe
    /// traffic on deep endgame trees.
    #[inline(always)]
    pub(in crate::search) fn check_tt_due(
        &mut self,
        n_nodes: u64,
        tt: &TranspositionTable,
        selectivity: Selectivity,
    ) -> bool {
        if self.len == 0 {
            self.next_check_nodes = n_nodes + ANCESTOR_CHECK_INTERVAL;
            return false;
        }
        let cut = self.check_tt_slow(n_nodes, tt, selectivity);
        if self.len >= 8 {
            self.next_check_nodes = n_nodes + ANCESTOR_CHECK_INTERVAL * 2;
        }
        cut
    }

    /// Marks the stack as unwinding due to an aborted PV sibling speculation.
    #[inline(always)]
    pub(in crate::search) fn trigger_speculation_unwind(&mut self) {
        if self.cutoff.is_none() {
            self.cutoff = Some(AncestorCutoff {
                mark: SPECULATION_UNWIND_MARK,
                score: Score::ZERO,
            });
        }
    }

    /// Clears a speculation-induced unwind mark once the speculative call returns.
    #[inline(always)]
    pub(in crate::search) fn clear_speculation_unwind(&mut self) {
        if self
            .cutoff
            .is_some_and(|cutoff| cutoff.mark == SPECULATION_UNWIND_MARK)
        {
            self.cutoff = None;
        }
    }

    /// Probes the TT for the tracked ancestors once `n_nodes` is due.
    ///
    /// Returns `true` when an ancestor can be cut; the search then unwinds
    /// to the one nearest the root.
    #[allow(dead_code)]
    #[inline(always)]
    pub(in crate::search) fn check_tt(
        &mut self,
        n_nodes: u64,
        tt: &TranspositionTable,
        selectivity: Selectivity,
    ) -> bool {
        if self.len == 0 || n_nodes < self.next_check_nodes {
            return false;
        }
        self.check_tt_slow(n_nodes, tt, selectivity)
    }

    #[cold]
    fn check_tt_slow(
        &mut self,
        n_nodes: u64,
        tt: &TranspositionTable,
        selectivity: Selectivity,
    ) -> bool {
        self.next_check_nodes = n_nodes + ANCESTOR_CHECK_INTERVAL;
        for (i, entry) in self.entries[..self.len].iter().enumerate() {
            if let Some(tt_data) = tt.lookup(&entry.board, entry.hash)
                && tt_data.can_cut(entry.beta, entry.depth, selectivity, true)
            {
                self.cutoff = Some(AncestorCutoff {
                    mark: AncestorMark::from_index(i),
                    score: tt_data.score(),
                });
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::DiscScore;
    use crate::square::Square;
    use crate::transposition_table::Bound;

    #[test]
    fn ancestor_stack_unwinds_to_highest_cut_ancestor_and_ignores_lower_pops() {
        let tt = TranspositionTable::new(1);
        let a = Board::new();
        let b = a.make_move(Square::D3);
        let c = b.make_move(Square::C5);
        let mut stack = AncestorStack::default();

        let beta_a = Score::from_disc_diff(DiscScore::new(4));
        let beta_b = Score::from_disc_diff(DiscScore::new(-2));
        let beta_c = Score::from_disc_diff(DiscScore::new(6));

        let idx_a = stack.push(a, a.hash(), 20, beta_a);
        let idx_b = stack.push(b, b.hash(), 19, beta_b);
        let idx_c = stack.push(c, c.hash(), 18, beta_c);
        assert!(idx_a.is_some() && idx_b.is_some() && idx_c.is_some());

        let score_a = Score::from_disc_diff(DiscScore::new(6));
        let score_b = Score::from_disc_diff(DiscScore::new(-4));
        let slot_a = tt.probe(&a, a.hash()).slot();
        tt.store(
            slot_a,
            &a,
            score_a,
            Bound::Lower,
            20,
            None,
            Selectivity::None,
            true,
            false,
        );
        let slot_b = tt.probe(&b, b.hash()).slot();
        tt.store(
            slot_b,
            &b,
            score_b,
            Bound::Upper,
            19,
            None,
            Selectivity::None,
            true,
            false,
        );

        assert!(!stack.check_tt(ANCESTOR_CHECK_INTERVAL - 1, &tt, Selectivity::None));
        assert!(!stack.is_unwinding());

        assert!(stack.check_tt(ANCESTOR_CHECK_INTERVAL, &tt, Selectivity::None));
        assert!(stack.is_unwinding());

        assert_eq!(stack.pop(None), None);
        assert!(stack.is_unwinding());
        assert_eq!(stack.pop(idx_c), None);
        assert!(stack.is_unwinding());
        assert_eq!(stack.pop(idx_b), None);
        assert!(stack.is_unwinding());

        assert_eq!(stack.pop(idx_a), Some(score_a));
        assert!(!stack.is_unwinding());
    }

    #[test]
    fn push_returns_none_at_capacity_and_clear_resets_state() {
        let board = Board::new();
        let mut stack = AncestorStack::default();

        let marks: Vec<_> = (0..MAX_ANCESTORS)
            .map(|depth| stack.push(board, board.hash(), depth as Depth, Score::ZERO))
            .collect();
        assert!(marks.iter().all(Option::is_some));
        assert!(stack.push(board, board.hash(), 99, Score::ZERO).is_none());
        assert_eq!(stack.pop(None), None);
        assert_eq!(stack.len, MAX_ANCESTORS);

        stack.clear(500);
        assert!(!stack.is_unwinding());
        assert!(stack.push(board, board.hash(), 20, Score::ZERO).is_some());
    }
}
