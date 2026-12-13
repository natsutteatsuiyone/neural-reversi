//! Search result types.

use crate::{
    board::Board,
    eval::{Eval, EvalMode},
    player_color::PlayerColor,
    probcut::Selectivity,
    score::Score,
    search::Depth,
    search::context::SearchContext,
    search::counters::{SearchCounters, SearchStats},
    search::root_move::RootMove,
    square::Square,
    transposition_table::{Bound, TranspositionTable},
};

/// A single move with its evaluation score for Multi-PV results.
#[derive(Clone, Debug)]
pub struct PvMove {
    pub sq: Square,
    pub score: Score,
    pub pv_line: Vec<Square>,
}

/// Result of a search operation.
pub enum SearchResult {
    /// Search completed with a playable move.
    BestMove {
        sq: Square,
        score: Score,
        n_nodes: u64,
        pv_line: Vec<Square>,
        depth: Depth,
        selectivity: Selectivity,
        is_endgame: bool,
        /// Root moves of the reported iteration; only Multi-PV mode scores every move.
        pv_moves: Vec<PvMove>,
        /// Diagnostic counters accumulated during search.
        counters: SearchCounters,
    },
    /// No legal root move is available.
    NoLegalMove,
}

/// Snapshot of a completed root iteration.
pub(super) struct Iteration {
    pub(super) root_moves: Vec<RootMove>,
    pub(super) depth: Depth,
    pub(super) selectivity: Selectivity,
    pub(super) is_endgame: bool,
}

impl Iteration {
    /// Captures a copy of the root moves of `ctx`, sorted by score, as an
    /// iteration of `depth` at the context's selectivity.
    pub(super) fn capture(ctx: &SearchContext, depth: Depth, is_endgame: bool) -> Self {
        let mut root_moves = ctx.root_moves.snapshot();
        root_moves.sort_by_key(|rm| std::cmp::Reverse(rm.score));
        Iteration {
            root_moves,
            depth,
            selectivity: ctx.selectivity,
            is_endgame,
        }
    }

    /// Returns the best root move.
    pub(super) fn best_move(&self) -> &RootMove {
        self.root_moves
            .first()
            .expect("internal error: no completed root moves after search")
    }
}

/// The result a root search reports when it stops: the most recently
/// completed iteration, or an exact TT result or [`quick_move`] when none completed.
///
/// An iteration completes once every PV line has been searched at the same
/// depth and selectivity; aborted iterations leave root-move scores mixed
/// across levels and must not be reported as reached.
/// [`iteration_completed`](Self::iteration_completed) saves one without that
/// check.
pub(super) struct CompletedState {
    lines: Vec<Option<(Depth, Selectivity)>>,
    pub(super) last: Option<Iteration>,
}

impl CompletedState {
    /// Creates a state with no completed iteration for `pv_count` PV lines.
    pub(super) fn new(pv_count: usize) -> Self {
        CompletedState {
            lines: vec![None; pv_count],
            last: None,
        }
    }

    pub(super) fn begin_phase(&mut self) {
        self.lines.fill(None);
    }

    /// Records that the current PV line of `ctx` finished `depth` at the
    /// context's selectivity. Returns the best move if this completed the
    /// iteration.
    pub(super) fn line_completed(
        &mut self,
        ctx: &SearchContext,
        depth: Depth,
        is_endgame: bool,
    ) -> Option<&RootMove> {
        let level = Some((depth, ctx.selectivity));
        self.lines[ctx.root_moves.pv_idx()] = level;
        if self.lines.iter().all(|&line| line == level) {
            Some(self.iteration_completed(ctx, depth, is_endgame))
        } else {
            None
        }
    }

    /// Saves the current root moves as the completed iteration and returns
    /// its best move.
    ///
    /// Every PV line must have finished at a level no lower than `depth` and
    /// the context's selectivity.
    pub(super) fn iteration_completed(
        &mut self,
        ctx: &SearchContext,
        depth: Depth,
        is_endgame: bool,
    ) -> &RootMove {
        self.last
            .insert(Iteration::capture(ctx, depth, is_endgame))
            .best_move()
    }

    /// Builds the reported [`SearchResult`] for the root `board` of `ctx`.
    pub(super) fn into_result(self, ctx: &SearchContext, board: &Board) -> SearchResult {
        match self.last {
            Some(it) => SearchResult::from_root_move_snapshot(
                &it.root_moves,
                it.best_move(),
                it.depth,
                it.selectivity,
                it.is_endgame,
                ctx.counters(),
            ),
            None => {
                let mut result =
                    tt_move(board, ctx.tt).unwrap_or_else(|| quick_move(board, ctx.eval));
                if let SearchResult::BestMove {
                    n_nodes, counters, ..
                } = &mut result
                {
                    let mut searched = ctx.counters();
                    searched.n_nodes += *n_nodes;
                    *n_nodes = searched.n_nodes;
                    *counters = searched;
                }
                result
            }
        }
    }
}

/// Returns the TT's exact result for `board` if the cached move is legal.
fn tt_move(board: &Board, tt: &TranspositionTable) -> Option<SearchResult> {
    let data = tt.lookup(board, board.hash())?;
    if data.bound() != Bound::Exact {
        return None;
    }
    let sq = data.best_move()?;
    board.is_legal_move(sq).then(|| SearchResult::BestMove {
        sq,
        score: data.score(),
        n_nodes: 0,
        pv_line: vec![sq],
        depth: data.depth(),
        selectivity: data.selectivity(),
        is_endgame: data.is_endgame(),
        pv_moves: vec![],
        counters: SearchCounters::default(),
    })
}

/// Selects a move by a shallow 1-ply search, for when there is no time or
/// no completed iteration to report.
pub(crate) fn quick_move(board: &Board, eval: &Eval) -> SearchResult {
    let moves = board.legal_moves();
    let Some((best_move, best_score)) = moves
        .iter()
        .map(|sq| {
            (
                sq,
                -eval.evaluate_simple(&board.make_move(sq), EvalMode::Main),
            )
        })
        .reduce(|best, cur| if cur.1 > best.1 { cur } else { best })
    else {
        return SearchResult::NoLegalMove;
    };

    let n_nodes = moves.count() as u64;
    SearchResult::BestMove {
        sq: best_move,
        score: best_score,
        n_nodes,
        pv_line: vec![best_move],
        depth: 1,
        selectivity: Selectivity::None,
        is_endgame: false,
        pv_moves: vec![],
        counters: SearchStats::default().with_nodes(n_nodes),
    }
}

impl SearchResult {
    /// Creates a result for a random move in the opening position.
    pub fn new_random_move(mv: Square) -> Self {
        Self::BestMove {
            sq: mv,
            score: Score::ZERO,
            n_nodes: 0,
            pv_line: vec![],
            depth: 0,
            selectivity: Selectivity::None,
            is_endgame: false,
            pv_moves: vec![],
            counters: SearchCounters::default(),
        }
    }

    fn from_root_move_snapshot(
        root_moves: &[RootMove],
        best_move: &RootMove,
        depth: Depth,
        selectivity: Selectivity,
        is_endgame: bool,
        counters: SearchCounters,
    ) -> Self {
        let pv_moves: Vec<PvMove> = root_moves
            .iter()
            .map(|rm| PvMove {
                sq: rm.sq,
                score: rm.score,
                pv_line: rm.pv.clone(),
            })
            .collect();

        Self::BestMove {
            sq: best_move.sq,
            score: best_move.score,
            n_nodes: counters.n_nodes,
            pv_line: best_move.pv.clone(),
            depth,
            selectivity,
            is_endgame,
            pv_moves,
            counters,
        }
    }

    /// Returns the best move square, if the search produced one.
    #[inline]
    pub fn best_move(&self) -> Option<Square> {
        match self {
            SearchResult::BestMove { sq, .. } => Some(*sq),
            SearchResult::NoLegalMove => None,
        }
    }

    /// Returns the best move score, if the search produced one.
    #[inline]
    pub fn score(&self) -> Option<Score> {
        match self {
            SearchResult::BestMove { score, .. } => Some(*score),
            SearchResult::NoLegalMove => None,
        }
    }

    /// Returns the searched node count.
    #[inline]
    pub fn n_nodes(&self) -> u64 {
        match self {
            SearchResult::BestMove { n_nodes, .. } => *n_nodes,
            SearchResult::NoLegalMove => 0,
        }
    }

    /// Returns the principal variation line.
    #[inline]
    pub fn pv_line(&self) -> &[Square] {
        match self {
            SearchResult::BestMove { pv_line, .. } => pv_line,
            SearchResult::NoLegalMove => &[],
        }
    }

    /// Returns the completed search depth.
    #[inline]
    pub fn depth(&self) -> Depth {
        match self {
            SearchResult::BestMove { depth, .. } => *depth,
            SearchResult::NoLegalMove => 0,
        }
    }

    /// Returns the selectivity used by the result.
    #[inline]
    pub fn selectivity(&self) -> Selectivity {
        match self {
            SearchResult::BestMove { selectivity, .. } => *selectivity,
            SearchResult::NoLegalMove => Selectivity::None,
        }
    }

    /// Returns whether this result came from endgame search.
    #[inline]
    pub fn is_endgame(&self) -> bool {
        match self {
            SearchResult::BestMove { is_endgame, .. } => *is_endgame,
            SearchResult::NoLegalMove => false,
        }
    }

    /// Returns the root moves of the reported iteration (exact scores only in Multi-PV mode).
    #[inline]
    pub fn pv_moves(&self) -> &[PvMove] {
        match self {
            SearchResult::BestMove { pv_moves, .. } => pv_moves,
            SearchResult::NoLegalMove => &[],
        }
    }

    /// Returns diagnostic counters accumulated during search.
    #[inline]
    pub fn counters(&self) -> SearchCounters {
        match self {
            SearchResult::BestMove { counters, .. } => counters.clone(),
            SearchResult::NoLegalMove => SearchCounters::default(),
        }
    }

    /// Returns the probability percentage based on selectivity.
    #[inline]
    pub fn probability(&self) -> i32 {
        self.selectivity().probability()
    }
}

/// One step replayed from a principal variation, with forced passes inserted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PvStep {
    /// A legal move played at the given square.
    Move(Square),
    /// A forced pass when the side to move has no legal moves.
    Pass,
}

/// Iterator replaying a principal variation from a starting board, inserting
/// forced passes and stopping at the first illegal move or terminal position.
#[derive(Clone, Debug)]
pub struct PvReplay<'a> {
    board: Board,
    side_to_move: PlayerColor,
    remaining: &'a [Square],
}

impl Iterator for PvReplay<'_> {
    type Item = (PlayerColor, PvStep);

    fn next(&mut self) -> Option<Self::Item> {
        let &sq = self.remaining.first()?;
        if !self.board.has_legal_moves() {
            let switched = self.board.switch_players();
            if !switched.has_legal_moves() {
                self.remaining = &[];
                return None;
            }
            let side = self.side_to_move;
            self.board = switched;
            self.side_to_move = side.opposite();
            return Some((side, PvStep::Pass));
        }
        if !self.board.is_legal_move(sq) {
            self.remaining = &[];
            return None;
        }
        let side = self.side_to_move;
        self.board = self.board.make_move(sq);
        self.side_to_move = side.opposite();
        self.remaining = &self.remaining[1..];
        Some((side, PvStep::Move(sq)))
    }
}

/// Replays `pv` from `board`, inserting forced passes where the side to move
/// has no legal moves and stopping if an illegal move is encountered.
pub fn replay_pv<'a>(board: &Board, side_to_move: PlayerColor, pv: &'a [Square]) -> PvReplay<'a> {
    PvReplay {
        board: *board,
        side_to_move,
        remaining: pv,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::constants::MAX_PLY;
    use crate::score::{DiscScore, Score};
    use crate::search::root_move::RootMoves;

    #[test]
    fn quick_move_reports_the_same_node_count_in_both_views() {
        let result = quick_move(&Board::new(), &Eval::shared_for_tests());

        assert_eq!(result.n_nodes(), 4);
        assert_eq!(result.counters().n_nodes, result.n_nodes());
    }

    struct TestResources {
        tt: TranspositionTable,
        eval: Arc<Eval>,
    }

    impl TestResources {
        fn new() -> Self {
            Self {
                tt: TranspositionTable::new(0),
                eval: Eval::shared_for_tests(),
            }
        }

        fn context(&self, board: &Board) -> SearchContext<'_> {
            SearchContext::new(
                board,
                Selectivity::None,
                RootMoves::new(board),
                &self.tt,
                &self.eval,
            )
        }
    }

    #[test]
    fn without_a_completed_iteration_reports_the_tt_move_then_the_quick_move() {
        let board = Board::new();
        let res = TestResources::new();
        let ctx = res.context(&board);
        let quick = quick_move(&board, ctx.eval).best_move().unwrap();
        let tt_sq = board.legal_moves().iter().find(|&sq| sq != quick).unwrap();
        let probe = ctx.tt.probe(&board, board.hash());
        ctx.tt.store(
            probe.slot(),
            &board,
            Score::from_disc_diff(DiscScore::new(3)),
            Bound::Exact,
            20,
            Some(tt_sq),
            Selectivity::None,
            false,
            false,
        );

        let result = CompletedState::new(1).into_result(&ctx, &board);
        assert_eq!(result.best_move(), Some(tt_sq));
        assert_eq!(result.depth(), 20);

        ctx.tt.clear_shared();
        let result = CompletedState::new(1).into_result(&ctx, &board);
        assert_eq!(result.best_move(), Some(quick));
    }

    #[test]
    fn without_a_completed_iteration_reports_only_an_exact_cached_endgame_score() {
        let board = Board::from_bitboards(0xde52_7100_7814_a8a2_u64, 0x21ad_0eff_87eb_175d_u64);
        let res = TestResources::new();
        let ctx = res.context(&board);
        let quick = quick_move(&board, ctx.eval);
        let tt_sq = Square::H6;
        let tt_score = Score::from_disc_diff(DiscScore::new(-4));
        let quick_report = (quick.best_move(), quick.score(), false);
        let exact_report = (Some(tt_sq), Some(tt_score), true);

        for (bound, expected) in [
            (Bound::Lower, quick_report),
            (Bound::Upper, quick_report),
            (Bound::Exact, exact_report),
        ] {
            ctx.tt.clear_shared();
            let probe = ctx.tt.probe(&board, board.hash());
            ctx.tt.store(
                probe.slot(),
                &board,
                tt_score,
                bound,
                2,
                Some(tt_sq),
                Selectivity::None,
                true,
                false,
            );

            let result = CompletedState::new(1).into_result(&ctx, &board);
            assert_eq!(
                (result.best_move(), result.score(), result.is_endgame()),
                expected,
                "{bound:?}",
            );
        }
    }

    #[test]
    fn without_a_completed_iteration_the_searched_nodes_are_still_reported() {
        let board = Board::new();
        let res = TestResources::new();
        let mut ctx = res.context(&board);
        ctx.n_nodes = 1_000;
        let quick_nodes = quick_move(&board, ctx.eval).n_nodes();

        let result = CompletedState::new(1).into_result(&ctx, &board);
        assert_eq!(result.n_nodes(), 1_000 + quick_nodes);

        let probe = ctx.tt.probe(&board, board.hash());
        ctx.tt.store(
            probe.slot(),
            &board,
            Score::ZERO,
            Bound::Exact,
            20,
            board.legal_moves().iter().next(),
            Selectivity::None,
            false,
            false,
        );
        let result = CompletedState::new(1).into_result(&ctx, &board);
        assert_eq!(result.n_nodes(), 1_000);
        let SearchResult::BestMove { counters, .. } = result else {
            panic!("the start position has legal moves");
        };
        assert_eq!(counters.n_nodes, 1_000);
    }

    #[test]
    fn completing_an_iteration_leaves_the_searched_line_order_in_place() {
        let board = Board::new();
        let res = TestResources::new();
        let mut ctx = res.context(&board);
        let order: Vec<Square> = ctx.root_moves.snapshot().iter().map(|rm| rm.sq).collect();
        let mut completed = CompletedState::new(2);
        let pv = [None; MAX_PLY];
        for (pv_idx, discs) in [(0, -2), (1, 6)] {
            ctx.root_moves.set_pv_idx(pv_idx);
            ctx.root_moves.update(
                order[pv_idx],
                Score::from_disc_diff(DiscScore::new(discs)),
                true,
                &pv,
            );
            completed.line_completed(&ctx, 10, true);
        }

        assert_eq!(ctx.root_moves.current_pv().unwrap().sq, order[1]);
        let reported: Vec<Square> = completed
            .last
            .unwrap()
            .root_moves
            .iter()
            .map(|rm| rm.sq)
            .collect();
        assert_eq!(reported[..2], [order[1], order[0]]);
    }

    #[test]
    fn interrupted_iteration_reports_saved_scores_pv_and_level_with_live_nodes() {
        let board = Board::from_bitboards(0xde52_7100_7814_a8a2_u64, 0x21ad_0eff_87eb_175d_u64);
        let resources = TestResources::new();
        let mut ctx = resources.context(&board);
        ctx.selectivity = Selectivity::Level2;
        let mut completed = CompletedState::new(2);
        let score = |discs| Score::from_disc_diff(DiscScore::new(discs));

        let scores = [(Square::G2, -16), (Square::H6, -4)];
        for (idx, (square, discs)) in scores.into_iter().enumerate() {
            let mut pv = [None; MAX_PLY];
            pv[0] = Some(square);
            ctx.root_moves.set_pv_idx(idx);
            ctx.root_moves.update(square, score(discs), true, &pv);
            completed.line_completed(&ctx, 2, true);
        }

        ctx.selectivity = Selectivity::Level3;
        ctx.root_moves.set_pv_idx(0);
        let empty_pv = [None; MAX_PLY];
        ctx.root_moves.update(Square::G2, score(3), true, &empty_pv);
        assert!(completed.line_completed(&ctx, 2, true).is_none());
        ctx.root_moves.update(Square::H6, score(8), true, &empty_pv);
        ctx.n_nodes = 37;

        let result = completed.into_result(&ctx, &board);
        assert_eq!(result.best_move(), Some(Square::H6));
        assert_eq!(result.score(), Some(score(-4)));
        assert_eq!(result.pv_line(), &[Square::H6]);
        assert_eq!(result.depth(), 2);
        assert_eq!(result.selectivity(), Selectivity::Level2);
        assert_eq!(result.n_nodes(), 37);
        let rows: Vec<_> = result
            .pv_moves()
            .iter()
            .map(|row| (row.sq, row.score, row.pv_line.as_slice()))
            .collect();
        assert_eq!(
            rows,
            [
                (Square::H6, score(-4), &[Square::H6][..]),
                (Square::G2, score(-16), &[Square::G2][..]),
            ]
        );
    }

    #[test]
    fn quick_move_returns_legal_one_ply_result_or_no_legal_move() {
        let board = Board::new();
        let res = TestResources::new();
        let ctx = res.context(&board);

        let best_move = quick_move(&board, ctx.eval)
            .best_move()
            .expect("initial board has legal moves");
        assert!(board.is_legal_move(best_move));

        let no_move_board = Board::from_bitboards(Square::A1.bitboard(), 0);
        assert!(matches!(
            quick_move(&no_move_board, ctx.eval),
            SearchResult::NoLegalMove
        ));
    }

    #[test]
    fn replay_pv_inserts_forced_passes_and_stops_on_illegal_or_terminal_moves() {
        // After Black plays C1 (flipping only B1), White at B2 has no legal moves
        // and must pass before Black plays C3 (flipping B2 along A1-B2-C3).
        let board = Board::from_bitboards(
            Square::A1.bitboard() | Square::A2.bitboard(),
            Square::B1.bitboard() | Square::B2.bitboard(),
        );
        let steps: Vec<_> =
            replay_pv(&board, PlayerColor::Black, &[Square::C1, Square::C3]).collect();
        assert_eq!(
            steps,
            vec![
                (PlayerColor::Black, PvStep::Move(Square::C1)),
                (PlayerColor::White, PvStep::Pass),
                (PlayerColor::Black, PvStep::Move(Square::C3)),
            ]
        );

        // Leading forced pass when the initial side to move has no legal move.
        let after_c1 = board.make_move(Square::C1);
        let leading: Vec<_> = replay_pv(&after_c1, PlayerColor::White, &[Square::C3]).collect();
        assert_eq!(
            leading,
            vec![
                (PlayerColor::White, PvStep::Pass),
                (PlayerColor::Black, PvStep::Move(Square::C3)),
            ]
        );

        // An illegal move when the side to move HAS legal moves stops immediately
        // without emitting a bogus pass.
        let illegal: Vec<_> =
            replay_pv(&Board::new(), PlayerColor::Black, &[Square::A1, Square::D3]).collect();
        assert!(illegal.is_empty());

        // A game-over board emits nothing even if stray moves remain in the slice.
        let terminal = Board::from_bitboards(Square::A1.bitboard(), 0);
        let ended: Vec<_> = replay_pv(&terminal, PlayerColor::Black, &[Square::A2]).collect();
        assert!(ended.is_empty());
    }
}
