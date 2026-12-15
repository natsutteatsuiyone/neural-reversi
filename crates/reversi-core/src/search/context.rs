//! Search context for maintaining state during game tree search.

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::constants::{INITIAL_EMPTY_COUNT, MAX_PLY};
use crate::eval::Eval;
use crate::eval::EvalMode;
use crate::eval::pattern_feature::{PatternFeature, PatternFeatures};
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::correction_history::{CorrectionHistories, CorrectionHistory};
use crate::search::counters::{SearchCounters, SearchStats};
use crate::search::pvs::AbdadaState;
use crate::search::root_move::RootMoves;
use crate::search::side_to_move::SideToMove;
use crate::search::stack::SearchStack;
use crate::square::Square;
use crate::transposition_table::TranspositionTable;

/// The search context that maintains all state during search operations.
// The field order is the layout: `n_nodes`, `correction_history`, `tt`, `eval`,
// the three scalars after it and `n_empties` share the 64-byte cache line
// immediately after `pattern_features`. Cold fields (`stats`, `root_moves`,
// `abdada`) live after `stack`.
#[repr(C)]
pub struct SearchContext<'a> {
    /// Pattern features for efficient neural network input.
    pattern_features: PatternFeatures,
    /// Number of nodes visited by this context.
    pub(in crate::search) n_nodes: u64,
    /// Corrections applied to main-network evaluations; set only while a
    /// midgame root search or a Lazy SMP helper search runs.
    pub(in crate::search) correction_history: Option<CorrectionHistory>,
    /// Shared transposition table for storing search results.
    pub(in crate::search) tt: &'a TranspositionTable,
    /// Neural network evaluator for position assessment.
    pub(in crate::search) eval: &'a Eval,
    /// Selectivity level.
    pub(crate) selectivity: Selectivity,
    /// Current side to move.
    pub(in crate::search) side_to_move: SideToMove,
    /// Current evaluation mode (midgame vs endgame).
    pub eval_mode: EvalMode,
    /// Number of empty squares. The null-window endgame search does not update
    /// it while it runs.
    pub n_empties: u32,
    /// Search stack for maintaining PV and search state at each ply.
    stack: SearchStack,
    /// Diagnostic counters other than `n_nodes`; after the fields above so
    /// that the `search-stats` feature leaves their offsets unchanged.
    pub(crate) stats: SearchStats,
    /// Container for root moves and Multi-PV state.
    pub(in crate::search) root_moves: RootMoves,
    /// Per-thread endgame ABDADA state (ancestors, depth thresholds, split and
    /// speculation tracking).
    pub(in crate::search) abdada: AbdadaState,
    /// Monotonic counter incremented whenever a selective endgame approximation
    /// (ProbCut or a non-exact TT/ETC entry) contributes to a score.
    pub(in crate::search) selective_events: u64,
}

const _: () = assert!(
    std::mem::offset_of!(SearchContext<'_>, n_empties)
        - std::mem::offset_of!(SearchContext<'_>, n_nodes)
        + std::mem::size_of::<u32>()
        <= 64
);
const _: () = assert!(
    std::mem::offset_of!(SearchContext<'_>, n_empties)
        < std::mem::offset_of!(SearchContext<'_>, stats)
);

impl<'a> SearchContext<'a> {
    /// Creates a new search context for the given board position.
    ///
    /// # Panics
    ///
    /// Panics if `board` has fewer than four discs.
    pub fn new(
        board: &Board,
        selectivity: Selectivity,
        root_moves: RootMoves,
        tt: &'a TranspositionTable,
        eval: &'a Eval,
    ) -> SearchContext<'a> {
        let n_empties = board.empty_count();
        let ply = INITIAL_EMPTY_COUNT - n_empties as usize;
        SearchContext {
            n_nodes: 0,
            side_to_move: SideToMove::Player,
            selectivity,
            n_empties,
            tt,
            root_moves,
            eval,
            pattern_features: PatternFeatures::new(board, ply),
            stack: SearchStack::new(),
            eval_mode: EvalMode::Main,
            correction_history: None,
            stats: SearchStats::default(),
            abdada: AbdadaState::new(),
            selective_events: 0,
        }
    }

    /// Switches the side to move in this context.
    #[inline]
    fn switch_players(&mut self) {
        self.side_to_move = self.side_to_move.switch();
    }

    /// Updates the search context after making a move in midgame search.
    ///
    /// `sq` and `flipped` must describe the legal move from the current position.
    ///
    /// # Panics
    ///
    /// Panics if `flipped` is empty or there is no successor pattern slot.
    #[inline]
    pub fn update(&mut self, sq: Square, flipped: Bitboard) {
        self.increment_nodes();
        self.pattern_features
            .update(sq, flipped, self.ply(), self.side_to_move);
        self.switch_players();
        self.n_empties -= 1;
    }

    /// Updates the search context without advancing pattern features.
    ///
    /// Caller must ensure neither the child nor any descendant reads
    /// [`pattern_feature`](Self::pattern_feature).
    #[inline(always)]
    pub(in crate::search) fn update_without_features(&mut self) {
        self.increment_nodes();
        self.switch_players();
        self.n_empties -= 1;
    }

    /// Updates the search context for a child move, skipping pattern-feature
    /// updates when `skip_features` is true.
    #[inline(always)]
    pub(in crate::search) fn update_for_child(
        &mut self,
        sq: Square,
        flipped: Bitboard,
        skip_features: bool,
    ) {
        if skip_features {
            self.update_without_features();
        } else {
            self.update(sq, flipped);
        }
    }

    /// Evaluates the position after `(sq, flipped)` with the small network
    /// without mutating `pattern_features` or board-side state.
    #[inline(always)]
    pub fn evaluate_child_small(&mut self, sq: Square, flipped: Bitboard) -> Score {
        self.increment_nodes();
        let ply = self.ply();
        let feature = self
            .pattern_features
            .child_feature(sq, flipped, ply, self.side_to_move);
        self.eval.evaluate_small(&feature, ply + 1)
    }

    /// Evaluates the child position `next` after `(sq, flipped)` with the main
    /// network without mutating `pattern_features` or board-side state.
    #[inline(always)]
    pub fn evaluate_child_main(&mut self, next: &Board, sq: Square, flipped: Bitboard) -> Score {
        self.evaluate_child_main_inner::<false>(next, sq, flipped)
    }

    /// Like [`evaluate_child_main`](Self::evaluate_child_main), prefetching the
    /// eval-cache line for `next` before computing its pattern feature.
    #[inline(always)]
    pub fn evaluate_child_main_prefetched(
        &mut self,
        next: &Board,
        sq: Square,
        flipped: Bitboard,
    ) -> Score {
        self.evaluate_child_main_inner::<true>(next, sq, flipped)
    }

    #[inline(always)]
    fn evaluate_child_main_inner<const PREFETCH: bool>(
        &mut self,
        next: &Board,
        sq: Square,
        flipped: Bitboard,
    ) -> Score {
        self.increment_nodes();
        let key = if PREFETCH {
            self.prefetch_eval_cache(next)
        } else {
            next.hash()
        };
        let ply = self.ply();
        let feature = self
            .pattern_features
            .child_feature(sq, flipped, ply, self.side_to_move);
        let eval = self.eval.evaluate_main(&feature, ply + 1, key);
        self.correct_eval(next, eval)
    }

    /// Undoes the most recent midgame move after its descendant updates are undone.
    #[inline]
    pub fn undo(&mut self) {
        self.n_empties += 1;
        self.switch_players();
    }

    /// Updates the context when a pass move is made.
    #[inline]
    pub fn update_pass(&mut self) {
        self.increment_nodes();
        self.switch_players();
    }

    /// Undoes a pass move by switching back the side to move.
    #[inline]
    pub fn undo_pass(&mut self) {
        self.switch_players();
    }

    /// Returns the current ply in the search tree.
    ///
    /// The ply is calculated from the number of empty squares remaining,
    /// representing how far we are from the start of the game.
    #[inline]
    pub fn ply(&self) -> usize {
        INITIAL_EMPTY_COUNT - self.n_empties as usize
    }

    /// Increments the node counter for search statistics.
    #[inline(always)]
    pub fn increment_nodes(&mut self) {
        self.n_nodes += 1;
    }

    /// Records that a selective endgame approximation contributed to the
    /// current subtree's result.
    #[inline(always)]
    pub(in crate::search) fn mark_selective_event(&mut self) {
        self.selective_events = self.selective_events.wrapping_add(1);
    }

    /// Returns a snapshot of the search counters.
    pub fn counters(&self) -> SearchCounters {
        self.stats.with_nodes(self.n_nodes)
    }

    /// Returns the counters accumulated so far and resets them.
    pub(in crate::search) fn take_counters(&mut self) -> SearchCounters {
        let n_nodes = std::mem::take(&mut self.n_nodes);
        let stats = std::mem::take(&mut self.stats);
        stats.with_nodes(n_nodes)
    }

    /// Adds `other`, counted by another search, to this context's counters.
    pub fn merge_counters(&mut self, other: &SearchCounters) {
        self.n_nodes += other.n_nodes;
        self.stats.merge(other);
    }

    /// Returns the current pattern feature for neural network evaluation.
    #[inline]
    pub fn pattern_feature(&self) -> &PatternFeature {
        let ply = self.ply();
        if self.side_to_move == SideToMove::Player {
            self.pattern_features.p_feature(ply)
        } else {
            self.pattern_features.o_feature(ply)
        }
    }

    /// Computes the eval-cache key for `board` and prefetches its cache line.
    ///
    /// Call before [`update`](Self::update) so the prefetched load overlaps
    /// the pattern-feature SIMD update, then hand the returned key to
    /// [`evaluate_main_with_key`](Self::evaluate_main_with_key) for the same
    /// board.
    #[inline(always)]
    pub fn prefetch_eval_cache(&self, board: &Board) -> u64 {
        let key = board.hash();
        self.eval.prefetch(key);
        key
    }

    /// Evaluates `board` with the main network, probing the eval cache with
    /// `key`, and applies the search's corrections.
    ///
    /// `key` must equal `board.hash()`, as returned by
    /// [`prefetch_eval_cache`](Self::prefetch_eval_cache). Apply the move with
    /// [`update`](Self::update) before evaluating the child.
    #[inline(always)]
    pub fn evaluate_main_with_key(&self, board: &Board, key: u64) -> Score {
        let eval = self
            .eval
            .evaluate_main(self.pattern_feature(), self.ply(), key);
        self.correct_eval(board, eval)
    }

    /// Applies the search's corrections to a main-network evaluation of `board`.
    #[inline(always)]
    pub fn correct_eval(&self, board: &Board, eval: Score) -> Score {
        match &self.correction_history {
            Some(history) => history.correct(board, eval),
            None => eval,
        }
    }

    /// Updates a root move with its search results.
    pub fn update_root_move(&mut self, sq: Square, score: Score, is_pv: bool) {
        if is_pv {
            self.update_pv(sq);
        }

        let pv = *self.pv();
        self.root_moves.update(sq, score, is_pv, &pv);
    }

    /// Updates the principal variation at the current ply.
    #[inline]
    pub fn update_pv(&mut self, sq: Square) {
        self.stack.update_pv(sq, self.ply());
    }

    /// Clears the principal variation at the current ply.
    #[inline]
    pub fn clear_pv(&mut self) {
        self.stack.clear_pv(self.ply());
    }

    /// Clears the PV buffers at the current ply and its child ply.
    #[inline]
    pub fn prepare_pv(&mut self) {
        self.stack.prepare_pv(self.ply());
    }

    /// Returns the principal variation at the current ply.
    #[inline]
    pub fn pv(&self) -> &[Option<Square>; MAX_PLY] {
        self.stack.pv(self.ply())
    }

    /// Runs `f` with thread `idx`'s [`CorrectionHistory`] installed in this
    /// context and always returns it to `histories` when `f` exits.
    pub(in crate::search) fn with_correction_history<R>(
        &mut self,
        histories: &CorrectionHistories,
        idx: usize,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        debug_assert!(self.correction_history.is_none());
        self.correction_history = Some(histories.take(idx));
        let guard = CorrectionHistoryGuard {
            ctx: self,
            histories,
            idx,
        };
        f(guard.ctx)
    }

    /// Sets the principal variation at `ply`.
    #[inline]
    pub(in crate::search) fn set_pv_at(&mut self, ply: usize, pv: &[Option<Square>; MAX_PLY]) {
        self.stack.set_pv(ply, pv);
    }
}

struct CorrectionHistoryGuard<'c, 'a> {
    ctx: &'c mut SearchContext<'a>,
    histories: &'c CorrectionHistories,
    idx: usize,
}

impl Drop for CorrectionHistoryGuard<'_, '_> {
    fn drop(&mut self) {
        if let Some(history) = self.ctx.correction_history.take() {
            self.histories.put(self.idx, history);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::pattern_feature::NUM_PATTERN_FEATURES;

    #[test]
    fn pattern_selection_matches_rebuild_through_pass_move_and_undo() {
        let root = Board::from_bitboards(
            Square::D1.bitboard(),
            Square::A1.bitboard() | Square::B1.bitboard() | Square::C1.bitboard(),
        );
        let after_pass = root.switch_players();
        let sq = Square::E1;
        assert!(!root.has_legal_moves());
        assert!(after_pass.is_legal_move(sq));
        let flipped = crate::flip::flip(sq, after_pass.player(), after_pass.opponent());
        let after_move = after_pass.make_move_with_flipped(flipped, sq);
        let roots = RootMoves::new(&root);
        let tt = TranspositionTable::new(1);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(&root, Selectivity::None, roots, &tt, &eval);

        let check = |ctx: &SearchContext<'_>, board: &Board, ply| {
            assert_eq!(ctx.ply(), ply);
            let rebuilt = PatternFeatures::new(board, ply);
            for lane in 0..NUM_PATTERN_FEATURES {
                assert_eq!(ctx.pattern_feature()[lane], rebuilt.p_feature(ply)[lane]);
            }
        };
        check(&ctx, &root, 0);
        ctx.update_pass();
        check(&ctx, &after_pass, 0);
        ctx.update(sq, flipped);
        check(&ctx, &after_move, 1);
        ctx.undo();
        check(&ctx, &after_pass, 0);
        ctx.undo_pass();
        check(&ctx, &root, 0);
    }
}
