//! Midgame principal variation search.

mod etc;
mod lmr;
mod ordering;

use std::ops::ControlFlow;

use crate::board::Board;
use crate::flip;
use crate::move_list::{Move, MoveList};
use crate::score::{DiscScore, Score};
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::endgame;
use crate::search::midgame::probcut::try_probcut;
use crate::search::midgame::shallow;
use crate::search::node_type::{NodeType, NonPV, PV};
use crate::search::threading::SearchThread;
use crate::square::Square;
use crate::stability::stability_cutoff;
use crate::transposition_table::Bound;

use self::etc::enhanced_transposition_cutoff;
use self::lmr::compute_lmr_reduction;
use self::ordering::evaluate_moves;

/// Maximum depth at which NonPV nodes use the shallow searches.
const DEPTH_TO_SHALLOW: Depth = 3;

/// Minimum depth for ProbCut.
const MIN_PROBCUT_DEPTH: Depth = 4;

/// Minimum depth for enhanced transposition cutoffs.
const MIN_ETC_DEPTH: Depth = 5;

const IIR_MIN_DEPTH: Depth = 6;

/// Plies a TT lower bound may fall short of the node depth and still cut.
const TT_PROBCUT_DEPTH_SLACK: Depth = 4;

/// Margin a shallower TT lower bound must clear above beta to cut.
const TT_PROBCUT_MARGIN: Score = Score::from_disc_diff(DiscScore::new(4));

/// Minimum node depth at which a TT entry whose bound cannot cut is penalized.
const TT_PENALIZE_MIN_DEPTH: Depth = 6;

/// Searches a midgame position using Principal Variation Search.
pub(super) fn search<NT: NodeType>(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    alpha: Score,
    beta: Score,
    thread: &mut SearchThread<'_>,
    cut_node: bool,
) -> Score {
    let all_node = !NT::PV_NODE && !cut_node;

    if NT::PV_NODE {
        if depth == 0 {
            ctx.clear_pv();
            return shallow::evaluate(ctx, board);
        }
        ctx.prepare_pv();
    } else {
        let n_empties = ctx.n_empties;
        if depth >= n_empties && n_empties <= endgame::DEPTH_TO_NWS {
            debug_assert_eq!(beta.value(), alpha.value() + 1);
            return endgame::nws::evaluate_shallow(ctx, board, n_empties, alpha, beta, thread);
        }

        if depth <= DEPTH_TO_SHALLOW {
            return match depth {
                0 => shallow::evaluate(ctx, board),
                1 => shallow::evaluate_depth1(ctx, board, alpha, beta),
                _ => shallow::evaluate_shallow_with_tt(ctx, board, depth, alpha, beta),
            };
        }

        if let Some(score) = stability_cutoff(board, n_empties, alpha.to_disc_diff()) {
            ctx.stats.increment_stability_cut();
            return Score::from_disc_diff(score);
        }
    }

    let tt_key = board.hash();
    ctx.tt.prefetch(tt_key);

    let mut move_list = if NT::ROOT_NODE {
        ctx.root_moves.reset_scores_from_pv_idx();
        let moves = board.legal_moves() & ctx.root_moves.moves_bb_from_pv_idx();
        assert!(!moves.is_empty(), "pv_idx must leave a root move");
        MoveList::with_moves(board, moves)
    } else {
        MoveList::new(board)
    };
    if move_list.count() == 0 {
        let next = board.switch_players();
        if next.has_legal_moves() {
            ctx.update_pass();
            // The child of an all node is a cut node.
            let score = -search::<NT>(ctx, &next, depth, -beta, -alpha, thread, all_node);
            ctx.undo_pass();
            return score;
        } else {
            return board.terminal_score(ctx.n_empties);
        }
    }

    if let Some(sq) = move_list.wipeout_move() {
        if NT::ROOT_NODE {
            ctx.update_root_move(sq, Score::MAX, true);
        } else if NT::PV_NODE {
            ctx.update_pv(sq);
        }
        return Score::MAX;
    }

    if !NT::PV_NODE {
        // Hide child TT latency behind the parent TT probe. Use L2 so bulk
        // speculative child fetches (many cut by TT/ProbCut or separated from
        // their probe by neural-network evals) do not evict hot L1D lines.
        for mv in move_list.iter() {
            let next = board.make_move_with_flipped(mv.flipped, mv.sq);
            ctx.tt.prefetch_l2(next.hash());
        }
    }

    let tt_probe_result = ctx.tt.probe(board, tt_key);
    ctx.stats.increment_tt_probe();
    let tt_move = tt_probe_result.best_move();
    let tt_pv = NT::PV_NODE || tt_probe_result.data().is_some_and(|data| data.is_pv());

    let mut frame = NodeFrame {
        board,
        depth,
        beta,
        cut_node,
    };

    if !NT::PV_NODE {
        if let Some(tt_data) = tt_probe_result.data() {
            if tt_data.can_cut(beta, frame.depth, ctx.selectivity, false) {
                ctx.stats.increment_tt_hit();
                return tt_data.score();
            }

            // Deep and selective enough, so only the bound pointing away from
            // beta blocked the cut. Endgame entries keep `depth == empties`:
            // one decrement would stop them cutting at this position for good,
            // and same-board endgame stores already replace at equal depth.
            if !tt_data.is_endgame()
                && frame.depth >= TT_PENALIZE_MIN_DEPTH
                && tt_data.depth() >= frame.depth
                && tt_data.selectivity() >= ctx.selectivity
            {
                ctx.stats.increment_tt_penalize();
                ctx.tt.penalize(tt_probe_result.slot(), board, tt_data);
            }
        }

        if frame.depth >= MIN_ETC_DEPTH {
            ctx.stats.increment_etc_attempt();
            if let Some(score) = enhanced_transposition_cutoff(
                ctx,
                frame,
                &move_list,
                alpha,
                tt_probe_result.slot(),
                tt_pv,
            ) {
                ctx.stats.increment_etc_cut();
                return score;
            }
        }
    }

    // Internal iterative reductions for PV/Cut nodes without a TT move.
    if !NT::ROOT_NODE
        && !all_node
        && ctx.selectivity.is_enabled()
        && frame.depth >= IIR_MIN_DEPTH
        && tt_move.is_none()
    {
        frame.depth -= 1;
    }

    // ProbCut and correction history are calibrated for the main network.
    let probcut_enabled = !NT::ROOT_NODE
        && ctx.selectivity.is_enabled()
        && frame.depth >= MIN_PROBCUT_DEPTH
        && ctx.eval_mode.uses_main_network(ctx.ply());
    // The correction history is updated against `raw_eval` corrected with the
    // table at update time: descendants may have moved the same entry.
    let raw_eval = probcut_enabled.then(|| {
        ctx.eval
            .evaluate_main(ctx.pattern_feature(), ctx.ply(), board.hash())
    });
    let static_eval = raw_eval.map(|eval| ctx.correct_eval(board, eval));

    if !NT::PV_NODE
        && let Some(static_eval) = static_eval
    {
        ctx.stats.increment_probcut_attempt();
        if let Some(score) = try_probcut(
            ctx,
            board,
            frame.depth,
            beta,
            cut_node,
            static_eval,
            move_list.count() as u32,
            tt_probe_result.data(),
            thread,
        ) {
            ctx.stats.increment_probcut_cut();
            return score;
        }
    }

    if !NT::PV_NODE && !tt_pv && ctx.selectivity.is_enabled() {
        ctx.stats.increment_tt_probcut_attempt();
        let pc_beta = beta + TT_PROBCUT_MARGIN;
        if let Some(tt_data) = tt_probe_result.data()
            && matches!(tt_data.bound(), Bound::Lower | Bound::Exact)
            && tt_data.depth() + TT_PROBCUT_DEPTH_SLACK >= frame.depth
            && tt_data.selectivity() >= ctx.selectivity
            && tt_data.score() >= pc_beta
        {
            ctx.stats.increment_tt_probcut_cut();
            return pc_beta;
        }
    }

    let Some(best) = search_moves::<NT>(
        ctx,
        frame,
        alpha,
        &mut move_list,
        tt_move,
        tt_pv,
        static_eval,
        thread,
    ) else {
        return Score::ZERO;
    };

    let bound = Bound::classify::<NT>(best.score, alpha, beta);
    if let Some(eval) = raw_eval
        && let Some(history) = &mut ctx.correction_history
    {
        history.update(board, eval, best.score, bound, frame.depth);
    }

    if !NT::ROOT_NODE || ctx.root_moves.pv_idx() == 0 {
        ctx.tt.store(
            tt_probe_result.slot(),
            board,
            best.score,
            bound,
            frame.depth,
            best.best_move,
            ctx.selectivity,
            false,
            tt_pv,
        );
    }

    best.score
}

#[derive(Clone, Copy)]
struct NodeFrame<'a> {
    board: &'a Board,
    depth: Depth,
    beta: Score,
    cut_node: bool,
}

struct NodeBest {
    score: Score,
    best_move: Option<Square>,
    alpha: Score,
}

impl NodeBest {
    #[inline(always)]
    fn new(alpha: Score) -> Self {
        Self {
            score: -Score::INF,
            best_move: None,
            alpha,
        }
    }

    #[inline(always)]
    fn record<NT: NodeType>(
        &mut self,
        ctx: &mut SearchContext,
        sq: Square,
        score: Score,
        beta: Score,
        is_first_pv: bool,
    ) -> ControlFlow<()> {
        if NT::ROOT_NODE {
            ctx.update_root_move(sq, score, is_first_pv || score > self.alpha);
        }

        if score > self.score {
            self.score = score;

            if score > self.alpha {
                self.best_move = Some(sq);

                if NT::PV_NODE && !NT::ROOT_NODE {
                    ctx.update_pv(sq);
                }

                if NT::PV_NODE && score < beta {
                    self.alpha = score;
                    if self.alpha >= Score::MAX {
                        return ControlFlow::Break(());
                    }
                } else {
                    return ControlFlow::Break(());
                }
            }
        }
        ControlFlow::Continue(())
    }
}

/// Searches the moves of a node, or returns `None` if the search was stopped.
#[expect(clippy::too_many_arguments)]
#[inline(always)]
fn search_moves<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
    tt_pv: bool,
    static_eval: Option<Score>,
    thread: &mut SearchThread<'_>,
) -> Option<NodeBest> {
    let n_moves = move_list.count();
    let mut best = NodeBest::new(alpha);
    let mut n_searched = 0;

    // The TT move often cuts, so try it before paying for move ordering.
    if !NT::PV_NODE && (n_moves == 1 || tt_move.is_some()) {
        debug_assert_eq!(frame.beta.value(), alpha.value() + 1);
        let mv = match tt_move {
            Some(sq) => Move::new(
                sq,
                flip::flip(sq, frame.board.player(), frame.board.opponent()),
            ),
            None => move_list[0],
        };
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);

        ctx.update(mv.sq, mv.flipped);
        let score = -search::<NonPV>(
            ctx,
            &next,
            frame.depth - 1,
            -(alpha + 1),
            -alpha,
            thread,
            !frame.cut_node,
        );
        ctx.undo();

        if thread.should_stop() {
            return None;
        }
        if best
            .record::<NT>(ctx, mv.sq, score, frame.beta, false)
            .is_break()
        {
            return Some(best);
        }
        n_searched = 1;
    }

    // Ordering must leave an already searched TT move at index 0, which the
    // loop skips.
    if n_moves - n_searched > 1 {
        evaluate_moves(ctx, frame, move_list, tt_move);
        move_list.sort();
    } else if n_moves == 2 && Some(move_list[0].sq) != tt_move {
        move_list.swap_moves(0, 1);
    }
    debug_assert!(n_searched == 0 || tt_move.is_none() || Some(move_list[0].sq) == tt_move);

    for idx in n_searched..n_moves {
        let mv = move_list[idx];
        let move_count = idx + 1;
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);

        ctx.update(mv.sq, mv.flipped);
        let mut score = -Score::INF;

        // Null-window search, reduced for late moves.
        if !NT::PV_NODE || move_count > 1 {
            let reduction = compute_lmr_reduction::<NT>(
                ctx.selectivity,
                frame.depth,
                move_count,
                n_moves,
                tt_pv,
                tt_move.is_some(),
                mv.value,
                best.alpha,
                static_eval,
            );

            // A reduced move is expected to fail low, making its child a cut node.
            score = -search::<NonPV>(
                ctx,
                &next,
                frame.depth - 1 - reduction,
                -(best.alpha + 1),
                -best.alpha,
                thread,
                reduction > 0 || !frame.cut_node,
            );

            // A reduced search cannot be trusted to raise alpha.
            if reduction > 0 && score > best.alpha {
                score = -search::<NonPV>(
                    ctx,
                    &next,
                    frame.depth - 1,
                    -(best.alpha + 1),
                    -best.alpha,
                    thread,
                    !frame.cut_node,
                );
            }
        }

        // Only the first move and moves that beat alpha need an exact score.
        if NT::PV_NODE && (move_count == 1 || score > best.alpha) {
            score = -search::<PV>(
                ctx,
                &next,
                frame.depth - 1,
                -frame.beta,
                -best.alpha,
                thread,
                false,
            );
        }
        ctx.undo();

        if thread.should_stop() {
            return None;
        }
        if best
            .record::<NT>(ctx, mv.sq, score, frame.beta, move_count == 1)
            .is_break()
        {
            break;
        }
    }

    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Eval;
    use crate::probcut::Selectivity;

    #[test]
    fn small_network_midgame_skips_main_network_probcut() {
        use crate::engine::Engine;
        use crate::eval::EvalMode;
        use crate::level::Level;
        use crate::search::SearchRunOptions;

        let board = Board::from_bitboards(0x804f_2b22_6314_1e1a, 0x3f10_9418_1c2a_4120);
        let engine = Engine::from_eval(Eval::shared_for_tests(), 4, Some(1));
        let options =
            SearchRunOptions::with_level(Level::preset(5)).with_eval_mode(EvalMode::Small);
        let result = engine.search(engine.open(), &board, &options);

        assert_eq!(result.depth(), 5);
        assert_eq!(result.selectivity(), Selectivity::Mid);
        #[cfg(feature = "search-stats")]
        assert_eq!(result.counters().probcut_attempts, 0);
    }

    #[test]
    fn root_search_resets_unsearched_sibling_scores_on_wipeout() {
        use crate::constants::MAX_PLY;
        use crate::search::node_type::Root;
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::square::Square;
        use crate::transposition_table::TranspositionTable;

        let board = Board::from_bitboards(
            Square::E4.bitboard() | Square::D5.bitboard(),
            Square::D4.bitboard() | Square::C4.bitboard(),
        );
        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        let mut root_moves = RootMoves::new(&board);
        let stale_pv = [None; MAX_PLY];
        root_moves.update(Square::D3, Score::MAX, true, &stale_pv);
        root_moves.update(Square::B4, Score::ZERO, true, &stale_pv);

        let pool = ThreadPool::new(1);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let score = pool.main().with_caches(|t| {
            search::<Root>(&mut ctx, &board, 4, -Score::INF, Score::INF, t, false)
        });
        ctx.root_moves.sort_from_pv_idx();

        assert_eq!(score, Score::MAX);
        assert_eq!(ctx.root_moves.get(0).unwrap().sq, Square::B4);
        assert_eq!(ctx.root_moves.get(0).unwrap().score, Score::MAX);
        for i in 1..ctx.root_moves.count() {
            assert_eq!(ctx.root_moves.get(i).unwrap().score, -Score::INF);
        }
        assert!(
            ctx.root_moves
                .snapshot()
                .iter()
                .any(|rm| rm.sq == Square::D3 && rm.score == -Score::INF)
        );
    }
}
