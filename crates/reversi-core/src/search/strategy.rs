//! Search strategy trait and implementations for midgame and endgame specialization.

use crate::board::Board;
use crate::move_list::MoveList;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::endgame;
use crate::search::midgame;
use crate::search::node_type::NodeType;
use crate::search::threading::SearchThread;
use crate::square::Square;
use crate::transposition_table::TTEntryData;

/// Marker trait for search strategy specialization.
pub(crate) trait SearchStrategy: 'static {
    /// Whether this is an endgame search (used for TT storage flag).
    const IS_ENDGAME: bool;

    /// Minimum depth for Enhanced Transposition Cutoff (0 = always apply).
    const MIN_ETC_DEPTH: Depth;

    /// Minimum depth for ProbCut (0 = always apply).
    const MIN_PROBCUT_DEPTH: Depth;

    /// Maximum depth for shallow search specialization.
    const DEPTH_TO_SHALLOW: Depth;

    /// Whether a NonPV node prefetches the TT entries of all its children
    /// before probing its own.
    const PREFETCH_CHILDREN_BEFORE_PROBE: bool;

    /// Evaluates a PV leaf node position (depth == 0).
    fn evaluate(ctx: &SearchContext, board: &Board) -> Score;

    /// Shallow-depth specialized search for NonPV nodes.
    ///
    /// Called when `depth <= DEPTH_TO_SHALLOW`.
    fn shallow_search(
        ctx: &mut SearchContext,
        board: &Board,
        depth: Depth,
        alpha: Score,
        beta: Score,
        thread: &mut SearchThread<'_>,
    ) -> Score;

    /// Calls the phase-specific probcut implementation.
    ///
    /// `static_eval` is the corrected static evaluation, present only where
    /// midgame ProbCut can run.
    #[expect(clippy::too_many_arguments)]
    fn try_probcut(
        ctx: &mut SearchContext,
        board: &Board,
        depth: Depth,
        beta: Score,
        cut_node: bool,
        static_eval: Option<Score>,
        player_moves: u32,
        move_list: &MoveList,
        tt_data: Option<TTEntryData>,
        tt_move: Option<Square>,
        thread: &mut SearchThread<'_>,
    ) -> Option<Score>;

    /// Returns the selectivity a node's result is stored with, given the
    /// selectivity of the search.
    fn result_selectivity<NT: NodeType>(depth: Depth, selectivity: Selectivity) -> Selectivity;
}

/// Midgame search strategy marker.
pub struct MidGameStrategy;

/// Endgame search strategy marker.
pub struct EndGameStrategy;

impl SearchStrategy for MidGameStrategy {
    const IS_ENDGAME: bool = false;
    const MIN_ETC_DEPTH: Depth = 5;
    const MIN_PROBCUT_DEPTH: Depth = 4;
    const DEPTH_TO_SHALLOW: Depth = 3;
    const PREFETCH_CHILDREN_BEFORE_PROBE: bool = true;

    #[inline(always)]
    fn evaluate(ctx: &SearchContext, board: &Board) -> Score {
        midgame::evaluate(ctx, board)
    }

    #[inline(always)]
    fn shallow_search(
        ctx: &mut SearchContext,
        board: &Board,
        depth: Depth,
        alpha: Score,
        beta: Score,
        _thread: &mut SearchThread<'_>,
    ) -> Score {
        match depth {
            0 => midgame::evaluate(ctx, board),
            1 => midgame::evaluate_depth1(ctx, board, alpha, beta),
            _ => midgame::evaluate_shallow_with_tt(ctx, board, depth, alpha, beta),
        }
    }

    #[inline(always)]
    fn try_probcut(
        ctx: &mut SearchContext,
        board: &Board,
        depth: Depth,
        beta: Score,
        cut_node: bool,
        static_eval: Option<Score>,
        player_moves: u32,
        _move_list: &MoveList,
        tt_data: Option<TTEntryData>,
        _tt_move: Option<Square>,
        thread: &mut SearchThread<'_>,
    ) -> Option<Score> {
        midgame::try_probcut(
            ctx,
            board,
            depth,
            beta,
            cut_node,
            static_eval?,
            player_moves,
            tt_data,
            thread,
        )
    }

    #[inline(always)]
    fn result_selectivity<NT: NodeType>(_depth: Depth, selectivity: Selectivity) -> Selectivity {
        selectivity
    }
}

impl SearchStrategy for EndGameStrategy {
    const IS_ENDGAME: bool = true;
    const MIN_ETC_DEPTH: Depth = endgame::DEPTH_TO_NWS + 2;
    const MIN_PROBCUT_DEPTH: Depth = endgame::DEPTH_TO_NWS + 1;
    const DEPTH_TO_SHALLOW: Depth = endgame::DEPTH_TO_NWS;
    const PREFETCH_CHILDREN_BEFORE_PROBE: bool = false;

    #[inline(always)]
    fn evaluate(_ctx: &SearchContext, board: &Board) -> Score {
        board.full_board_score()
    }

    #[inline(always)]
    fn shallow_search(
        ctx: &mut SearchContext,
        board: &Board,
        depth: Depth,
        alpha: Score,
        beta: Score,
        thread: &mut SearchThread<'_>,
    ) -> Score {
        endgame::evaluate_shallow(ctx, board, depth, alpha, beta, thread)
    }

    #[inline(always)]
    fn try_probcut(
        ctx: &mut SearchContext,
        board: &Board,
        depth: Depth,
        beta: Score,
        cut_node: bool,
        _static_eval: Option<Score>,
        player_moves: u32,
        move_list: &MoveList,
        tt_data: Option<TTEntryData>,
        tt_move: Option<Square>,
        _thread: &mut SearchThread<'_>,
    ) -> Option<Score> {
        endgame::try_probcut(
            ctx,
            board,
            depth,
            beta,
            cut_node,
            player_moves,
            move_list,
            tt_data,
            tt_move,
        )
    }

    #[inline(always)]
    fn result_selectivity<NT: NodeType>(depth: Depth, selectivity: Selectivity) -> Selectivity {
        const _: () =
            assert!(EndGameStrategy::DEPTH_TO_SHALLOW < EndGameStrategy::MIN_PROBCUT_DEPTH);
        // ProbCut never runs below this depth, so the result does not depend
        // on the selectivity and can be shared at Selectivity::None.
        if !NT::PV_NODE && depth < Self::MIN_PROBCUT_DEPTH {
            Selectivity::None
        } else {
            selectivity
        }
    }
}
