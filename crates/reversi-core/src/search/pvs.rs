//! Shared principal variation search core.
//!
//! Node-level alpha-beta search used by both the midgame and endgame phases,
//! specialized at compile time by [`NodeType`] and [`SearchStrategy`].

mod abdada;
mod ancestors;
mod pre_leaf;

use std::mem::MaybeUninit;
use std::ops::ControlFlow;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::flip;
use crate::legal_moves::LegalMoves;
use crate::move_list::{Move, MoveList};
use crate::probcut::Selectivity;
use crate::score::{DiscScore, Score};
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::node_type::{NodeType, NonPV, PV};
use crate::search::strategy::{EndGameStrategy, SearchStrategy};
use crate::search::threading::{Claim, FreshClaim, SearchThread, Thread};
use crate::square::Square;
use crate::stability::stability_cutoff;
use crate::transposition_table::{Bound, TTSlot};

pub(in crate::search) use self::abdada::AbdadaState;
use self::abdada::{
    DeferredMoves, EldestClaim, SELECTIVE_CUT_DEFER_MAX_DEPTH, SPECULATIVE_DEFER_MAX_DEPTH,
    check_periodic_unwind, eldest_tt_resolved, parent_tt_cutoff, populate_pv_from_tt,
    prefill_pv_sibling_tt, pv_eldest_cap, search_deferred_moves, skip_endgame_features,
    unique_even_disc_score, wait_and_claim_eldest, with_contended_split,
};
use self::ancestors::{ANCESTOR_MIN_DEPTH, AncestorMark};
use self::pre_leaf::search_pre_leaf;

const IIR_MIN_DEPTH: Depth = 6;

/// Plies a TT lower bound may fall short of the node depth and still cut.
const TT_PROBCUT_DEPTH_SLACK: Depth = 4;

/// Margin a shallower TT lower bound must clear above beta to cut.
const TT_PROBCUT_MARGIN: Score = Score::from_disc_diff(DiscScore::new(4));

/// Minimum node depth at which a TT entry whose bound cannot cut is penalized.
const TT_PENALIZE_MIN_DEPTH: Depth = 6;

/// Minimum depth at which a parallel endgame node re-probes the parent TT
/// after spending work ordering its remaining moves.
const POST_ORDER_PARENT_CUTOFF_DEPTH: Depth = 20;

/// Searches both midgame and endgame positions using Principal Variation Search.
pub fn search<NT: NodeType, SS: SearchStrategy>(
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
            return SS::evaluate(ctx, board);
        }
        ctx.prepare_pv();
    } else {
        let n_empties = ctx.n_empties;
        if !SS::IS_ENDGAME && depth >= n_empties && n_empties <= EndGameStrategy::DEPTH_TO_SHALLOW {
            debug_assert_eq!(beta.value(), alpha.value() + 1);
            return EndGameStrategy::shallow_search(ctx, board, n_empties, alpha, beta, thread);
        }

        let shallow_depth = if SS::IS_ENDGAME {
            ctx.abdada.leaf_depth
        } else {
            SS::DEPTH_TO_SHALLOW
        };
        if depth <= shallow_depth {
            return SS::shallow_search(ctx, board, depth, alpha, beta, thread);
        }

        if let Some(score) = stability_cutoff(board, n_empties, alpha.to_disc_diff()) {
            ctx.stats.increment_stability_cut();
            return Score::from_disc_diff(score);
        }

        if SS::IS_ENDGAME
            && thread.is_parallel_pool()
            && ctx.abdada.ancestors.is_check_due(ctx.n_nodes)
            && check_periodic_unwind(ctx, thread)
        {
            return Score::ZERO;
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
            let score = -search::<NT, SS>(ctx, &next, depth, -beta, -alpha, thread, all_node);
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

    if !NT::PV_NODE && SS::PREFETCH_CHILDREN_BEFORE_PROBE {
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
        tt_key,
        depth,
        beta,
        cut_node,
    };

    let mut etc_hints = EtcHints::empty();
    let events_before = ctx.selective_events;

    if NT::PV_NODE {
        if SS::IS_ENDGAME
            && !NT::ROOT_NODE
            && thread.is_parallel_pool()
            && let Some(tt_data) = tt_probe_result.data()
            && tt_data.is_endgame()
            && tt_data.bound() == Bound::Exact
            && tt_data.depth() >= frame.depth
            && tt_data.selectivity() >= ctx.selectivity
        {
            if tt_data.selectivity() != Selectivity::None {
                ctx.mark_selective_event();
            }
            populate_pv_from_tt(ctx, board, ctx.ply(), tt_data);
            ctx.stats.increment_tt_hit();
            return tt_data.score();
        }
    } else {
        if let Some(tt_data) = tt_probe_result.data() {
            if tt_data.can_cut(beta, frame.depth, ctx.selectivity, SS::IS_ENDGAME) {
                if SS::IS_ENDGAME && tt_data.selectivity() != Selectivity::None {
                    ctx.mark_selective_event();
                }
                ctx.stats.increment_tt_hit();
                return tt_data.score();
            }

            // Deep and selective enough, so only the bound pointing away from
            // beta blocked the cut. Endgame entries keep `depth == empties`:
            // one decrement would stop them cutting at this position for good,
            // and same-board endgame stores already replace at equal depth.
            if !SS::IS_ENDGAME
                && !tt_data.is_endgame()
                && frame.depth >= TT_PENALIZE_MIN_DEPTH
                && tt_data.depth() >= frame.depth
                && tt_data.selectivity() >= ctx.selectivity
            {
                ctx.stats.increment_tt_penalize();
                ctx.tt.penalize(tt_probe_result.slot(), board, tt_data);
            }
        }

        if frame.depth >= SS::MIN_ETC_DEPTH {
            ctx.stats.increment_etc_attempt();
            match enhanced_transposition_cutoff::<SS>(
                ctx,
                frame,
                &move_list,
                alpha,
                tt_probe_result.slot(),
                tt_pv,
            ) {
                EtcOutcome::Cutoff(score) => {
                    ctx.stats.increment_etc_cut();
                    return score;
                }
                EtcOutcome::Hints(hints) => etc_hints = hints,
            }
        } else if SS::IS_ENDGAME && frame.depth == ctx.abdada.leaf_depth + 1 {
            return search_pre_leaf(
                ctx,
                frame,
                alpha,
                &move_list,
                tt_probe_result.data(),
                tt_move,
                tt_probe_result.slot(),
                tt_pv,
                thread,
            );
        }
    }

    // Internal iterative reductions for PV/Cut nodes without a TT move.
    if !SS::IS_ENDGAME
        && !NT::ROOT_NODE
        && !all_node
        && ctx.selectivity.is_enabled()
        && frame.depth >= IIR_MIN_DEPTH
        && tt_move.is_none()
    {
        frame.depth -= 1;
    }

    // Midgame ProbCut and correction history are calibrated for the main network.
    let probcut_enabled = !NT::ROOT_NODE
        && ctx.selectivity.is_enabled()
        && frame.depth >= SS::MIN_PROBCUT_DEPTH
        && (SS::IS_ENDGAME || ctx.eval_mode.uses_main_network(ctx.ply()));
    // The correction history is updated against `raw_eval` corrected with the
    // table at update time: descendants may have moved the same entry.
    let raw_eval = (!SS::IS_ENDGAME && probcut_enabled).then(|| {
        ctx.eval
            .evaluate_main(ctx.pattern_feature(), ctx.ply(), board.hash())
    });
    let static_eval = raw_eval.map(|eval| ctx.correct_eval(board, eval));

    let orig_move_count = move_list.count() as u32;
    let mut tt_move = tt_move;
    let mut initial_best_score = -Score::INF;
    if SS::IS_ENDGAME && !etc_hints.proven_fail_low.is_empty() {
        move_list.retain(board, |mv| !etc_hints.proven_fail_low.contains(mv.sq));
        debug_assert!(move_list.count() >= 1);
        initial_best_score = etc_hints.proven_best;
        if let Some(sq) = tt_move
            && etc_hints.proven_fail_low.contains(sq)
        {
            tt_move = None;
        }
    }
    if SS::IS_ENDGAME && tt_move.is_none() {
        tt_move = etc_hints.prior_cut_move;
    }

    if !NT::PV_NODE && probcut_enabled {
        ctx.stats.increment_probcut_attempt();
        if let Some(score) = SS::try_probcut(
            ctx,
            board,
            frame.depth,
            beta,
            cut_node,
            static_eval,
            orig_move_count,
            &move_list,
            tt_probe_result.data(),
            tt_move,
            thread,
        ) {
            ctx.stats.increment_probcut_cut();
            if SS::IS_ENDGAME {
                ctx.mark_selective_event();
            }
            // Without the entry every thread that reaches this node repeats
            // the ProbCut search.
            if SS::IS_ENDGAME && thread.is_parallel_pool() {
                ctx.tt.store(
                    tt_probe_result.slot(),
                    board,
                    score,
                    Bound::Lower,
                    frame.depth,
                    tt_move,
                    ctx.selectivity,
                    true,
                    tt_pv,
                );
            }
            return score;
        }
    }

    if !SS::IS_ENDGAME && !NT::PV_NODE && !tt_pv && ctx.selectivity.is_enabled() {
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

    let store_selectivity = SS::result_selectivity::<NT>(frame.depth, ctx.selectivity);

    let saved_anc = if SS::IS_ENDGAME
        && !NT::PV_NODE
        && frame.depth >= ANCESTOR_MIN_DEPTH.max(ctx.abdada.defer_depth)
        && move_list.count() > 1
        && thread.is_parallel_pool()
    {
        ctx.abdada.ancestors.push(*board, tt_key, frame.depth, beta)
    } else {
        None
    };

    let best = match search_moves::<NT, SS>(
        ctx,
        frame,
        alpha,
        initial_best_score,
        &mut move_list,
        tt_move,
        tt_pv,
        static_eval,
        thread,
    ) {
        Ok(best) => {
            ctx.abdada.ancestors.pop(saved_anc);
            best
        }
        Err(exit) => return exit_early(ctx, saved_anc, exit),
    };

    let bound = Bound::classify::<NT>(best.score, alpha, beta);
    let store_selectivity = if SS::IS_ENDGAME && ctx.selectivity.is_enabled() {
        if ctx.selective_events == events_before {
            Selectivity::None
        } else if bound == Bound::Lower && best.exact_cutoff {
            ctx.selective_events = events_before;
            Selectivity::None
        } else {
            store_selectivity
        }
    } else {
        store_selectivity
    };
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
            store_selectivity,
            SS::IS_ENDGAME,
            tt_pv,
        );
    }

    best.score
}

#[derive(Clone, Copy)]
struct NodeFrame<'a> {
    board: &'a Board,
    tt_key: u64,
    depth: Depth,
    beta: Score,
    cut_node: bool,
}

struct NodeBest {
    score: Score,
    best_move: Option<Square>,
    alpha: Score,
    exact_cutoff: bool,
}

impl NodeBest {
    #[inline(always)]
    fn new(alpha: Score) -> Self {
        Self::with_floor(alpha, -Score::INF)
    }

    #[inline(always)]
    fn with_floor(alpha: Score, initial_score: Score) -> Self {
        Self {
            score: initial_score,
            best_move: None,
            alpha,
            exact_cutoff: false,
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

/// Why a node returns without a result of its own.
enum EarlyExit {
    /// The search was stopped; the score is meaningless.
    Stopped,
    /// A TT entry cuts an ancestor or a PV sibling speculation was cancelled.
    AncestorUnwind,
    /// Another thread stored a result that cuts this node.
    ParentCutoff(Score),
}

/// Returns the reason to abandon the node after a child search, if any.
#[inline(always)]
fn check_child_exit<SS: SearchStrategy>(
    ctx: &SearchContext,
    thread: &Thread,
) -> Result<(), EarlyExit> {
    if thread.should_stop() {
        Err(EarlyExit::Stopped)
    } else if SS::IS_ENDGAME && ctx.abdada.ancestors.is_unwinding() {
        Err(EarlyExit::AncestorUnwind)
    } else {
        Ok(())
    }
}

/// Leaves a node that produced no result: pops its ancestor frame and
/// returns the score `exit` carries, a dummy when it carries none.
#[inline(always)]
fn exit_early(ctx: &mut SearchContext, saved_anc: Option<AncestorMark>, exit: EarlyExit) -> Score {
    let ancestor_score = ctx.abdada.ancestors.pop(saved_anc);
    match exit {
        EarlyExit::Stopped => Score::ZERO,
        EarlyExit::AncestorUnwind => {
            if ancestor_score.is_some() && ctx.selectivity.is_enabled() {
                ctx.mark_selective_event();
            }
            ancestor_score.unwrap_or(Score::ZERO)
        }
        EarlyExit::ParentCutoff(score) => score,
    }
}

#[inline(always)]
fn order_remaining_moves<NT: NodeType, SS: SearchStrategy>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
    alpha: Score,
    move_count: usize,
    lazy_order: bool,
) {
    let n_moves = move_list.count();
    if n_moves - move_count > 1 {
        move_list.evaluate_moves::<NT, SS>(
            ctx,
            frame.board,
            frame.depth,
            tt_move,
            alpha,
            frame.cut_node,
        );
        if !lazy_order {
            move_list.sort();
        } else if move_count != 0
            && let Some(tt_move) = tt_move
            && let Some(tt_idx) = move_list.iter().position(|mv| mv.sq == tt_move)
        {
            move_list.swap_moves(0, tt_idx);
        }
    } else if n_moves == 2 && Some(move_list[0].sq) != tt_move {
        move_list.swap_moves(0, 1);
    }
    debug_assert!(move_count == 0 || tt_move.is_none() || Some(move_list[0].sq) == tt_move);
}

#[expect(clippy::too_many_arguments)]
#[inline(always)]
fn search_moves<NT: NodeType, SS: SearchStrategy>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    initial_best_score: Score,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
    tt_pv: bool,
    static_eval: Option<Score>,
    thread: &mut SearchThread<'_>,
) -> Result<NodeBest, EarlyExit> {
    let n_moves = move_list.count();
    let use_abdada =
        SS::IS_ENDGAME && frame.depth >= ctx.abdada.defer_depth && thread.is_parallel_pool();
    let all_node = !NT::PV_NODE && !frame.cut_node;
    let joined_contended =
        SS::IS_ENDGAME && !NT::PV_NODE && ctx.abdada.take_defer_first_once() && all_node;
    let skip_features = skip_endgame_features::<NT, SS>(ctx, frame.depth);
    let defer_all_tt_move = use_abdada
        && all_node
        && frame.depth >= EndGameStrategy::MIN_ETC_DEPTH
        && frame.depth <= SPECULATIVE_DEFER_MAX_DEPTH;
    let mut best = NodeBest::with_floor(alpha, initial_best_score);
    let mut move_count: usize = 0;

    if !NT::PV_NODE && (n_moves == 1 || (tt_move.is_some() && !joined_contended)) {
        debug_assert_eq!(frame.beta.value(), alpha.value() + 1);
        let (sq, flipped) = if let Some(tt_move) = tt_move {
            (
                tt_move,
                flip::flip(tt_move, frame.board.player(), frame.board.opponent()),
            )
        } else {
            let mv = move_list[0];
            (mv.sq, mv.flipped)
        };

        let next = frame.board.make_move_with_flipped(flipped, sq);
        let child_events = ctx.selective_events;
        let claim_result = if use_abdada {
            if n_moves > 1 && defer_all_tt_move {
                match thread.as_thread().claim_fresh_hash(next.hash()) {
                    FreshClaim::Acquired(claim) => Some(EldestClaim::Claimed {
                        claim,
                        contended: false,
                    }),
                    FreshClaim::Busy => None,
                }
            } else {
                Some(wait_and_claim_eldest::<NT>(
                    ctx,
                    frame,
                    &next,
                    next.hash(),
                    alpha,
                    thread.as_thread(),
                )?)
            }
        } else {
            Some(EldestClaim::Claimed {
                claim: Claim::untracked(),
                contended: false,
            })
        };

        if let Some(eldest_claim) = claim_result {
            move_count = 1;
            let score = match eldest_claim {
                EldestClaim::Cutoff(score) => score,
                EldestClaim::Claimed {
                    claim: _claim,
                    contended,
                } => {
                    let split_contended = SS::IS_ENDGAME && frame.cut_node && contended;
                    let score =
                        with_contended_split(ctx, split_contended, frame.depth - 1, |ctx| {
                            ctx.update_for_child(sq, flipped, skip_features);
                            let score = -search::<NonPV, SS>(
                                ctx,
                                &next,
                                frame.depth - 1,
                                -(alpha + 1),
                                -alpha,
                                thread,
                                !frame.cut_node,
                            );
                            ctx.undo();
                            score
                        });
                    check_child_exit::<SS>(ctx, thread)?;
                    score
                }
            };

            if best
                .record::<NT>(ctx, sq, score, frame.beta, false)
                .is_break()
            {
                best.exact_cutoff = ctx.selective_events == child_events;
                return Ok(best);
            }
        }
    }

    let lazy_order = SS::IS_ENDGAME && !NT::PV_NODE && frame.cut_node;
    order_remaining_moves::<NT, SS>(
        ctx, frame, move_list, tt_move, best.alpha, move_count, lazy_order,
    );

    if SS::IS_ENDGAME
        && !NT::PV_NODE
        && frame.depth >= POST_ORDER_PARENT_CUTOFF_DEPTH
        && thread.is_parallel_pool()
        && let Some(score) = parent_tt_cutoff::<NT>(ctx, frame)
    {
        return Err(EarlyExit::ParentCutoff(score));
    }

    let pv_guess = if NT::PV_NODE && use_abdada {
        unique_even_disc_score(best.alpha, frame.beta)
    } else {
        None
    };
    let pv_eldest_cap = pv_eldest_cap(frame.depth, thread.pool_size());
    let cut_speculation = use_abdada
        && frame.cut_node
        && ctx.selectivity.is_enabled()
        && frame.depth <= SELECTIVE_CUT_DEFER_MAX_DEPTH;
    let mut deferred = DeferredMoves::new();

    let start_idx = move_count;
    let reverse_contended = joined_contended && n_moves - start_idx > 1;
    debug_assert!(!(lazy_order && reverse_contended));
    let iter_len = n_moves - start_idx;
    for step in 0..iter_len {
        let idx = if reverse_contended {
            n_moves - 1 - step
        } else {
            start_idx + step
        };
        let mv = if lazy_order {
            select_best_move(move_list, idx)
        } else {
            move_list[idx]
        };
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);

        if let Some((eldest_board, eldest_hash)) = deferred.eldest_info::<NT>() {
            let next_hash = next.hash();
            deferred.push_sibling(idx, next_hash);
            let child_depth = frame.depth - 1;
            if let Some(guess) = pv_guess
                && thread.active_count_hash(eldest_hash) != 0
                && !eldest_tt_resolved(
                    ctx.tt,
                    &eldest_board,
                    eldest_hash,
                    child_depth,
                    -frame.beta,
                    -best.alpha,
                    ctx.selectivity,
                )
                && let FreshClaim::Acquired(claim) = thread.as_thread().claim_fresh_hash(next_hash)
            {
                let res = prefill_pv_sibling_tt::<SS>(
                    ctx,
                    &next,
                    mv,
                    child_depth,
                    guess,
                    eldest_board,
                    eldest_hash,
                    -frame.beta,
                    -best.alpha,
                    thread,
                );
                drop(claim);
                res?;
            }
            continue;
        }

        let child_events = ctx.selective_events;
        let can_defer = idx > 0
            || (all_node && frame.depth <= SPECULATIVE_DEFER_MAX_DEPTH)
            || pv_guess.is_some()
            || cut_speculation;
        let (mut claim, contended_eldest) = if use_abdada {
            if NT::PV_NODE && idx == 0 && pv_guess.is_some() && pv_eldest_cap > 1 {
                let next_hash = next.hash();
                if thread.active_count_hash(next_hash) >= pv_eldest_cap {
                    deferred.push_eldest(idx, next_hash, next);
                    continue;
                }
                (thread.as_thread().enter_hash(next_hash), false)
            } else if can_defer {
                let next_hash = next.hash();
                match thread.as_thread().claim_fresh_hash(next_hash) {
                    FreshClaim::Acquired(claim) => (claim, false),
                    FreshClaim::Busy => {
                        if NT::PV_NODE && idx == 0 {
                            deferred.push_eldest(idx, next_hash, next);
                        } else {
                            deferred.push_sibling(idx, next_hash);
                        }
                        continue;
                    }
                }
            } else {
                match wait_and_claim_eldest::<NT>(
                    ctx,
                    frame,
                    &next,
                    next.hash(),
                    best.alpha,
                    thread.as_thread(),
                )? {
                    EldestClaim::Cutoff(score) => {
                        move_count += 1;
                        if best
                            .record::<NT>(ctx, mv.sq, score, frame.beta, move_count == 1)
                            .is_break()
                        {
                            best.exact_cutoff = ctx.selective_events == child_events;
                            return Ok(best);
                        }
                        continue;
                    }
                    EldestClaim::Claimed { claim, contended } => (claim, contended),
                }
            }
        } else {
            (Claim::untracked(), false)
        };

        move_count += 1;
        let split_contended = SS::IS_ENDGAME && !NT::PV_NODE && frame.cut_node && contended_eldest;
        let score = with_contended_split(ctx, split_contended, frame.depth - 1, |ctx| {
            ctx.update_for_child(mv.sq, mv.flipped, skip_features);

            let mut score = -Score::INF;

            if !NT::PV_NODE || move_count > 1 {
                let reduction = compute_lmr_reduction::<NT, SS>(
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

                score = -search::<NonPV, SS>(
                    ctx,
                    &next,
                    frame.depth - 1 - reduction,
                    -(best.alpha + 1),
                    -best.alpha,
                    thread,
                    reduction > 0 || !frame.cut_node,
                );

                if reduction > 0 && score > best.alpha {
                    score = -search::<NonPV, SS>(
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

            if NT::PV_NODE && (move_count == 1 || score > best.alpha) {
                let keep_eldest_claimed_for_speculation = move_count == 1 && pv_guess.is_some();
                if !keep_eldest_claimed_for_speculation {
                    claim.release();
                }
                score = -search::<PV, SS>(
                    ctx,
                    &next,
                    frame.depth - 1,
                    -frame.beta,
                    -best.alpha,
                    thread,
                    false,
                );
            }

            drop(claim);
            ctx.undo();
            score
        });

        check_child_exit::<SS>(ctx, thread)?;
        if best
            .record::<NT>(ctx, mv.sq, score, frame.beta, move_count == 1)
            .is_break()
        {
            best.exact_cutoff = ctx.selective_events == child_events;
            return Ok(best);
        }
    }

    if SS::IS_ENDGAME && !deferred.is_empty::<NT>() {
        search_deferred_moves::<NT, SS>(ctx, frame, move_list, &mut deferred, &mut best, thread)?;
    }

    Ok(best)
}

/// Swaps the highest-valued move in `idx..` into `idx` and returns it.
#[inline(always)]
fn select_best_move(move_list: &mut MoveList, idx: usize) -> Move {
    let n_moves = move_list.count();
    let mut max_idx = idx;
    let mut max_value = move_list[idx].value;
    for j in idx + 1..n_moves {
        let value = move_list[j].value;
        if value > max_value {
            max_idx = j;
            max_value = value;
        }
    }
    if max_idx != idx {
        move_list.swap_moves(idx, max_idx);
    }
    move_list[idx]
}

#[derive(Clone, Copy)]
struct ChildPosition {
    next: Board,
    hash: u64,
    sq: Square,
}

#[derive(Clone, Copy)]
struct EtcHints {
    proven_fail_low: Bitboard,
    proven_best: Score,
    prior_cut_move: Option<Square>,
}

impl EtcHints {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            proven_fail_low: Bitboard::new(0),
            proven_best: Score::from_raw(-Score::INF.value()),
            prior_cut_move: None,
        }
    }
}

enum EtcOutcome {
    Cutoff(Score),
    Hints(EtcHints),
}

#[inline(always)]
fn try_etc_child<SS: SearchStrategy>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    child: &ChildPosition,
    etc_depth: Depth,
    alpha: Score,
    tt_slot: TTSlot<'_>,
    tt_pv: bool,
) -> Option<Score> {
    ctx.increment_nodes();
    let etc_tt_data = ctx.tt.lookup(&child.next, child.hash)?;
    if (!SS::IS_ENDGAME || etc_tt_data.is_endgame())
        && etc_tt_data.depth() >= etc_depth
        && etc_tt_data.selectivity() >= ctx.selectivity
    {
        let score = -etc_tt_data.score();
        if (etc_tt_data.bound() == Bound::Exact || etc_tt_data.bound() == Bound::Upper)
            && score > alpha
        {
            ctx.tt.store(
                tt_slot,
                frame.board,
                score,
                Bound::Lower,
                frame.depth,
                Some(child.sq),
                ctx.selectivity,
                SS::IS_ENDGAME,
                tt_pv,
            );
            return Some(score);
        }
    }
    None
}

/// Performs enhanced transposition cutoff (ETC) by probing child positions.
///
/// For each move in the move list, checks the transposition table for the resulting
/// position. If a child entry with `Bound::Exact | Bound::Upper` (and
/// `is_endgame()` during endgame search) produces a score above alpha with
/// sufficient depth and selectivity, stores a lower-bound entry at the parent
/// and returns the cutoff score.
fn enhanced_transposition_cutoff<SS: SearchStrategy>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &MoveList,
    alpha: Score,
    tt_slot: TTSlot<'_>,
    tt_pv: bool,
) -> EtcOutcome {
    let etc_depth = frame.depth - 1;

    if SS::IS_ENDGAME {
        let n_moves = move_list.count();
        debug_assert!(n_moves <= LegalMoves::MAX_COUNT);
        let mut children: [MaybeUninit<ChildPosition>; LegalMoves::MAX_COUNT] =
            [const { MaybeUninit::uninit() }; LegalMoves::MAX_COUNT];
        for (idx, mv) in move_list.iter().enumerate() {
            let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
            let hash = next.hash();
            ctx.tt.prefetch(hash);
            children[idx].write(ChildPosition {
                next,
                hash,
                sq: mv.sq,
            });
        }

        let mut proven_fail_low = Bitboard::new(0);
        let mut proven_best = -Score::INF;
        let mut proven_min_sel = Selectivity::None;
        let mut proven_count = 0usize;
        let mut prior_cut: Option<(Square, Selectivity, Score)> = None;

        for slot in &children[..n_moves] {
            // SAFETY: `0..n_moves` were initialized in the loop above.
            let child = unsafe { slot.assume_init() };
            ctx.increment_nodes();
            let Some(etc_tt_data) = ctx.tt.lookup(&child.next, child.hash) else {
                continue;
            };
            if etc_tt_data.is_endgame() && etc_tt_data.depth() >= etc_depth {
                let score = -etc_tt_data.score();
                let bound = etc_tt_data.bound();
                let sel = etc_tt_data.selectivity();
                if sel >= ctx.selectivity {
                    if matches!(bound, Bound::Exact | Bound::Upper) && score > alpha {
                        if sel != Selectivity::None {
                            ctx.mark_selective_event();
                        }
                        ctx.tt.store(
                            tt_slot,
                            frame.board,
                            score,
                            Bound::Lower,
                            frame.depth,
                            Some(child.sq),
                            sel,
                            true,
                            tt_pv,
                        );
                        return EtcOutcome::Cutoff(score);
                    }
                    if matches!(bound, Bound::Exact | Bound::Lower) && score <= alpha {
                        proven_fail_low = proven_fail_low.with_square(child.sq);
                        proven_best = proven_best.max(score);
                        proven_min_sel = proven_min_sel.min(sel);
                        proven_count += 1;
                    }
                } else if matches!(bound, Bound::Exact | Bound::Upper) && score > alpha {
                    let better = match prior_cut {
                        None => true,
                        Some((_, best_sel, best_score)) => {
                            sel > best_sel || (sel == best_sel && score > best_score)
                        }
                    };
                    if better {
                        prior_cut = Some((child.sq, sel, score));
                    }
                }
            }
        }

        if proven_count == n_moves {
            if proven_min_sel != Selectivity::None {
                ctx.mark_selective_event();
            }
            ctx.tt.store(
                tt_slot,
                frame.board,
                proven_best,
                Bound::Upper,
                frame.depth,
                None,
                proven_min_sel,
                true,
                tt_pv,
            );
            return EtcOutcome::Cutoff(proven_best);
        }

        if proven_min_sel != Selectivity::None {
            ctx.mark_selective_event();
        }
        return EtcOutcome::Hints(EtcHints {
            proven_fail_low,
            proven_best,
            prior_cut_move: prior_cut.map(|(sq, _, _)| sq),
        });
    }

    for mv in move_list.iter() {
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        let child = ChildPosition {
            hash: next.hash(),
            next,
            sq: mv.sq,
        };
        if let Some(score) =
            try_etc_child::<SS>(ctx, frame, &child, etc_depth, alpha, tt_slot, tt_pv)
        {
            return EtcOutcome::Cutoff(score);
        }
    }
    EtcOutcome::Hints(EtcHints::empty())
}

pub const LMR_MIN_DEPTH: Depth = 5;

const LMR_FAST_MIN_DEPTH: Depth = 4;

const LMR_FAST_EVAL_MARGIN: i32 = 2 * Score::SCALE;

/// Fraction bits of the fixed-point reduction curve (1/256 ply).
const LMR_FRAC_BITS: u32 = 8;

#[rustfmt::skip]
const LMR_LOG: [u16; 61] = [
       0,    0,  177,  281,  355,  412,  459,  498,  532,  562,
     589,  614,  636,  657,  676,  693,  710,  725,  740,  754,
     767,  779,  791,  803,  814,  824,  834,  844,  853,  862,
     871,  879,  887,  895,  903,  910,  917,  924,  931,  938,
     944,  951,  957,  963,  969,  975,  980,  986,  991,  996,
    1001, 1007, 1012, 1016, 1021, 1026, 1030, 1035, 1039, 1044,
    1048,
];

/// Constant term of the reduction curve, in 1/256 ply.
const LMR_OFFSET: i32 = 128;

const LMR_LOG_DIV: i32 = (5 << LMR_FRAC_BITS) / 2;

const LMR_SHORTFALL_CENTER: i32 = 4 * Score::SCALE;

const _: () = assert!(Score::SCALE == 1 << LMR_FRAC_BITS);
const LMR_MARGIN_SHIFT: u32 = 1;

const LMR_MARGIN_MIN: i32 = -(2 << LMR_FRAC_BITS);

const LMR_MARGIN_MAX: i32 = 6 << LMR_FRAC_BITS;

/// Reduction given back at nodes that have been on a principal variation,
/// in 1/256 ply.
const LMR_TT_PV_CREDIT: i32 = 1 << LMR_FRAC_BITS;

#[expect(clippy::too_many_arguments)]
#[inline(always)]
fn compute_lmr_reduction<NT: NodeType, SS: SearchStrategy>(
    selectivity: Selectivity,
    depth: Depth,
    move_count: usize,
    n_moves: usize,
    tt_pv: bool,
    has_tt_move: bool,
    move_value: i32,
    alpha: Score,
    static_eval: Option<Score>,
) -> Depth {
    if SS::IS_ENDGAME || NT::PV_NODE || !selectivity.is_enabled() || depth < LMR_FAST_MIN_DEPTH {
        return 0;
    }

    let min_move_count = if has_tt_move { 3 } else { 2 };
    if move_count < min_move_count || n_moves <= min_move_count {
        return 0;
    }

    if depth < LMR_MIN_DEPTH {
        return Depth::from(
            !tt_pv
                && static_eval.is_some_and(|se| se.value() <= alpha.value() + LMR_FAST_EVAL_MARGIN),
        );
    }

    let shortfall = alpha.value() - move_value;
    let margin = ((shortfall - LMR_SHORTFALL_CENTER) >> LMR_MARGIN_SHIFT)
        .clamp(LMR_MARGIN_MIN, LMR_MARGIN_MAX);

    let tt_pv_credit = if tt_pv { LMR_TT_PV_CREDIT } else { 0 };
    let reduction = (lmr_curve(depth, move_count) + margin - tt_pv_credit) >> LMR_FRAC_BITS;

    (reduction.max(0) as Depth).min(lmr_max_reduction(depth))
}

#[inline(always)]
fn lmr_curve(depth: Depth, move_count: usize) -> i32 {
    const LAST: usize = LMR_LOG.len() - 1;
    let log_depth = LMR_LOG[(depth as usize).min(LAST)] as i32;
    let log_move_count = LMR_LOG[move_count.min(LAST)] as i32;

    LMR_OFFSET + log_depth * log_move_count / LMR_LOG_DIV
}

#[inline(always)]
fn lmr_max_reduction(depth: Depth) -> Depth {
    depth - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Eval;
    use crate::probcut::Selectivity;
    use crate::search::node_type::{NonPV, PV};
    use crate::search::strategy::MidGameStrategy;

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
    fn enhanced_cutoff_stores_the_first_child_bound_that_beats_alpha() {
        use crate::search::root_move::RootMoves;
        use crate::transposition_table::TranspositionTable;

        let board = Board::new();
        let moves = MoveList::new(&board);
        let children = [
            (Bound::Lower, -6),
            (Bound::Exact, 2),
            (Bound::Upper, 1),
            (Bound::Exact, -3),
        ];
        assert_eq!(moves.count(), children.len());
        let tt = TranspositionTable::new(1);
        let depth = 7;
        for (mv, (bound, raw)) in moves.iter().zip(children) {
            let child = board.make_move_with_flipped(mv.flipped, mv.sq);
            let slot = tt.probe(&child, child.hash()).slot();
            tt.store(
                slot,
                &child,
                Score::from_raw(raw),
                bound,
                depth - 1,
                None,
                Selectivity::None,
                false,
                false,
            );
        }

        let root_moves = RootMoves::new(&board);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let parent = tt.probe(&board, board.hash()).slot();
        let frame = NodeFrame {
            board: &board,
            tt_key: board.hash(),
            depth,
            beta: Score::from_raw(-1),
            cut_node: false,
        };
        let score = match enhanced_transposition_cutoff::<MidGameStrategy>(
            &mut ctx,
            frame,
            &moves,
            Score::from_raw(-2),
            parent,
            false,
        ) {
            EtcOutcome::Cutoff(score) => Some(score),
            EtcOutcome::Hints(_) => None,
        };
        assert_eq!(score, Some(Score::from_raw(-1)));
        let stored = tt.lookup(&board, board.hash()).unwrap();
        assert_eq!(stored.bound(), Bound::Lower);
        assert_eq!(Some(stored.score()), score);
        assert_eq!(stored.best_move(), Some(moves[2].sq));
    }

    fn store_endgame_child_bound(
        tt: &crate::transposition_table::TranspositionTable,
        board: &Board,
        mv: &Move,
        score: Score,
        bound: Bound,
        child_depth: Depth,
        selectivity: Selectivity,
    ) {
        let child = board.make_move_with_flipped(mv.flipped, mv.sq);
        let slot = tt.probe(&child, child.hash()).slot();
        tt.store(
            slot,
            &child,
            score,
            bound,
            child_depth,
            None,
            selectivity,
            true,
            false,
        );
    }

    #[test]
    fn endgame_etc_returns_all_node_upper_bound_when_all_children_fail_low() {
        use crate::search::root_move::RootMoves;
        use crate::transposition_table::TranspositionTable;

        let board = Board::new();
        let moves = MoveList::new(&board);
        let children = [
            (Bound::Lower, 8),
            (Bound::Exact, 4),
            (Bound::Lower, 6),
            (Bound::Exact, 10),
        ];
        assert_eq!(moves.count(), children.len());
        let tt = TranspositionTable::new(1);
        let depth = EndGameStrategy::MIN_ETC_DEPTH;
        for (mv, (bound, raw)) in moves.iter().zip(children) {
            store_endgame_child_bound(
                &tt,
                &board,
                mv,
                Score::from_raw(raw),
                bound,
                depth - 1,
                Selectivity::None,
            );
        }

        let root_moves = RootMoves::new(&board);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let parent = tt.probe(&board, board.hash()).slot();
        let alpha = Score::from_raw(-2);
        let frame = NodeFrame {
            board: &board,
            tt_key: board.hash(),
            depth,
            beta: alpha + 1,
            cut_node: false,
        };
        let outcome = enhanced_transposition_cutoff::<EndGameStrategy>(
            &mut ctx, frame, &moves, alpha, parent, false,
        );
        let EtcOutcome::Cutoff(score) = outcome else {
            panic!("expected All-node ETC cutoff");
        };
        assert_eq!(score, Score::from_raw(-4));
        let stored = tt.lookup(&board, board.hash()).unwrap();
        assert_eq!(stored.bound(), Bound::Upper);
        assert_eq!(stored.score(), Score::from_raw(-4));
        assert_eq!(stored.best_move(), None);
        assert_eq!(stored.selectivity(), Selectivity::None);
        assert!(stored.is_endgame());
    }

    #[test]
    fn endgame_etc_collects_proven_fail_low_and_best_prior_cut_move() {
        use crate::search::root_move::RootMoves;
        use crate::transposition_table::TranspositionTable;

        let board = Board::new();
        let moves = MoveList::new(&board);
        assert_eq!(moves.count(), 4);
        let tt = TranspositionTable::new(1);
        let depth = EndGameStrategy::MIN_ETC_DEPTH;
        let entries = [
            Some((Bound::Lower, 6, Selectivity::None)),
            Some((Bound::Upper, -10, Selectivity::Level1)),
            Some((Bound::Exact, -2, Selectivity::Level2)),
            None,
        ];
        for (mv, entry) in moves.iter().zip(entries) {
            if let Some((bound, raw, sel)) = entry {
                store_endgame_child_bound(
                    &tt,
                    &board,
                    mv,
                    Score::from_raw(raw),
                    bound,
                    depth - 1,
                    sel,
                );
            }
        }

        let root_moves = RootMoves::new(&board);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let parent = tt.probe(&board, board.hash()).slot();
        let frame = NodeFrame {
            board: &board,
            tt_key: board.hash(),
            depth,
            beta: Score::from_raw(1),
            cut_node: true,
        };
        let EtcOutcome::Hints(hints) = enhanced_transposition_cutoff::<EndGameStrategy>(
            &mut ctx,
            frame,
            &moves,
            Score::ZERO,
            parent,
            false,
        ) else {
            panic!("expected ETC hints without cutoff");
        };
        assert_eq!(hints.proven_fail_low, moves[0].sq.bitboard());
        assert_eq!(hints.proven_best, Score::from_raw(-6));
        assert_eq!(hints.prior_cut_move, Some(moves[2].sq));
        assert!(tt.lookup(&board, board.hash()).is_none());
    }

    #[test]
    fn endgame_search_preserves_fail_soft_floor_from_skipped_etc_fail_low_children() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::transposition_table::TranspositionTable;

        let mut board = Board::new();
        while board.empty_count() > EndGameStrategy::MIN_ETC_DEPTH {
            let legal = board.legal_moves();
            if legal.is_empty() {
                board = board.switch_players();
            } else {
                let idx = (13 * board.empty_count() % legal.count()) as usize;
                board = board.make_move(legal.iter().nth(idx).unwrap());
            }
        }
        let moves = MoveList::new(&board);
        assert!(moves.count() >= 2);
        assert!(moves.wipeout_move().is_none());

        let depth = board.empty_count();
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(1);

        let remaining = moves[moves.count() - 1];
        let remaining_child = board.make_move_with_flipped(remaining.flipped, remaining.sq);
        let probe_tt = TranspositionTable::new(1);
        let mut probe_ctx = SearchContext::new(
            &remaining_child,
            Selectivity::None,
            RootMoves::new(&remaining_child),
            &probe_tt,
            &eval,
        );
        pool.main().with_caches(|thread| {
            let remaining_score = -search::<PV, EndGameStrategy>(
                &mut probe_ctx,
                &remaining_child,
                depth - 1,
                -Score::MAX,
                Score::MAX,
                thread,
                false,
            );

            let floor = remaining_score + Score::from_disc_diff(DiscScore::new(4));
            let alpha = floor + Score::from_disc_diff(DiscScore::new(2));
            assert!(stability_cutoff(&board, depth, alpha.to_disc_diff()).is_none());
            let nws_tt = TranspositionTable::new(1);
            let mut nws_ctx = SearchContext::new(
                &remaining_child,
                Selectivity::None,
                RootMoves::new(&remaining_child),
                &nws_tt,
                &eval,
            );
            let remaining_nws = -search::<NonPV, EndGameStrategy>(
                &mut nws_ctx,
                &remaining_child,
                depth - 1,
                -(alpha + 1),
                -alpha,
                thread,
                true,
            );
            assert!(remaining_nws < floor);

            let tt = TranspositionTable::new(1);
            store_endgame_child_bound(
                &tt,
                &board,
                &moves[0],
                -floor,
                Bound::Lower,
                depth - 1,
                Selectivity::None,
            );
            for mv in moves.iter().skip(1).take(moves.count() - 2) {
                store_endgame_child_bound(
                    &tt,
                    &board,
                    mv,
                    Score::MAX,
                    Bound::Lower,
                    depth - 1,
                    Selectivity::None,
                );
            }

            let root_moves = RootMoves::new(&board);
            let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
            let score = search::<NonPV, EndGameStrategy>(
                &mut ctx,
                &board,
                depth,
                alpha,
                alpha + 1,
                thread,
                false,
            );
            assert_eq!(score, floor);
            let stored = tt.lookup(&board, board.hash()).unwrap();
            assert_eq!(stored.bound(), Bound::Upper);
            assert_eq!(stored.score(), floor);
        });
    }

    #[test]
    fn endgame_non_pv_ordering_penalizes_below_alpha_and_keeps_tt_move_first() {
        use crate::search::root_move::RootMoves;
        use crate::transposition_table::TranspositionTable;

        let mut board = Board::new();
        while board.empty_count() > 16 {
            let legal = board.legal_moves();
            if legal.is_empty() {
                board = board.switch_players();
            } else {
                board = board.make_move(legal.iter().next().unwrap());
            }
        }
        let moves_ref = MoveList::new(&board);
        assert!(moves_ref.count() >= 2);
        let tt_sq = moves_ref[moves_ref.count() - 1].sq;
        let depth = board.empty_count();

        let tt = TranspositionTable::new(1);
        let eval = Eval::shared_for_tests();
        let mut ctx = SearchContext::new(
            &board,
            Selectivity::None,
            RootMoves::new(&board),
            &tt,
            &eval,
        );

        let mut pv_moves = moves_ref.clone();
        pv_moves.evaluate_moves::<PV, EndGameStrategy>(
            &mut ctx,
            &board,
            depth,
            Some(tt_sq),
            Score::MAX,
            true,
        );

        let mut non_pv_moves = moves_ref.clone();
        non_pv_moves.evaluate_moves::<NonPV, EndGameStrategy>(
            &mut ctx,
            &board,
            depth,
            Some(tt_sq),
            Score::MAX,
            true,
        );

        let mut penalized_any = false;
        for (pv, non_pv) in pv_moves.iter().zip(non_pv_moves.iter()) {
            assert_eq!(pv.sq, non_pv.sq);
            if pv.sq == tt_sq {
                assert_eq!(non_pv.value, pv.value);
            } else {
                assert!(non_pv.value < pv.value);
                penalized_any = true;
            }
        }
        assert!(penalized_any);

        non_pv_moves.sort();
        assert_eq!(non_pv_moves[0].sq, tt_sq);
    }

    fn at_neutral_margin<NT: NodeType, SS: SearchStrategy>(
        selectivity: Selectivity,
        depth: Depth,
        move_count: usize,
        n_moves: usize,
        has_tt_move: bool,
    ) -> Depth {
        compute_lmr_reduction::<NT, SS>(
            selectivity,
            depth,
            move_count,
            n_moves,
            false,
            has_tt_move,
            Score::ZERO.value() - LMR_SHORTFALL_CENTER,
            Score::ZERO,
            Some(Score::ZERO),
        )
    }

    #[test]
    fn no_reduction_below_the_gating_thresholds() {
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(
                Selectivity::Level1,
                LMR_FAST_MIN_DEPTH - 1,
                10,
                10,
                false
            ),
            0
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 2, 10, true),
            0
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 2, 2, false),
            0
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 6, 3, true),
            0
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::None, 8, 6, 10, false),
            0
        );
    }

    #[test]
    fn midgame_lmr_reduces_at_minimum_depth_and_move2_without_tt_move() {
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level1, 5, 3, 4, true),
            1
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 2, 3, false),
            1
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 3, 3, false),
            1
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 2, 10, true),
            0
        );
    }

    #[test]
    fn fast_depth4_reduction_gates_on_tt_pv_and_static_eval() {
        let fast = |tt_pv: bool, has_tt_move: bool, mc: usize, n: usize, se: Option<Score>| {
            compute_lmr_reduction::<NonPV, MidGameStrategy>(
                Selectivity::Mid,
                LMR_FAST_MIN_DEPTH,
                mc,
                n,
                tt_pv,
                has_tt_move,
                0,
                Score::ZERO,
                se,
            )
        };
        assert_eq!(
            fast(
                false,
                true,
                3,
                4,
                Some(Score::from_raw(LMR_FAST_EVAL_MARGIN))
            ),
            1
        );
        assert_eq!(
            fast(
                false,
                true,
                3,
                4,
                Some(Score::from_raw(LMR_FAST_EVAL_MARGIN + 1))
            ),
            0
        );
        assert_eq!(fast(true, true, 3, 4, Some(Score::ZERO)), 0);
        assert_eq!(fast(false, true, 3, 4, None), 0);
        assert_eq!(fast(false, false, 2, 3, Some(Score::ZERO)), 1);
        assert_eq!(fast(false, true, 2, 10, Some(Score::ZERO)), 0);
    }

    #[test]
    fn curve_grows_monotonically_in_depth_and_move_count() {
        assert_eq!(lmr_curve(LMR_MIN_DEPTH, 3) >> LMR_FRAC_BITS, 1);
        assert_eq!(lmr_curve(8, 6) >> LMR_FRAC_BITS, 1);
        assert_eq!(lmr_curve(16, 11) >> LMR_FRAC_BITS, 3);
        assert_eq!(lmr_curve(24, 21) >> LMR_FRAC_BITS, 4);

        for depth in LMR_MIN_DEPTH..=60 {
            for move_count in 2..34 {
                let curve = lmr_curve(depth, move_count);
                assert!(curve <= lmr_curve(depth + 1, move_count));
                assert!(curve <= lmr_curve(depth, move_count + 1));
            }
        }
    }

    #[test]
    fn ordering_margin_shifts_the_reduction_around_neutral_shortfall() {
        let margin_reduction = |shortfall_discs: i32| {
            compute_lmr_reduction::<NonPV, MidGameStrategy>(
                Selectivity::Level1,
                16,
                6,
                20,
                false,
                true,
                Score::from_disc_diff(DiscScore::new(-shortfall_discs)).value(),
                Score::ZERO,
                Some(Score::ZERO),
            )
        };

        assert_eq!(margin_reduction(4), 2);
        assert_eq!(margin_reduction(2), 1);
        assert_eq!(margin_reduction(0), 0);
        assert_eq!(margin_reduction(-40), 0);
        assert_eq!(margin_reduction(6), 3);
        assert_eq!(margin_reduction(16), 8);
        assert_eq!(margin_reduction(40), 8);
    }

    #[test]
    fn enabled_selectivity_levels_share_schedule() {
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level1, 16, 12, 20, true),
            3
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level2, 16, 12, 20, true),
            3
        );
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(Selectivity::Level3, 16, 12, 20, true),
            3
        );
    }

    #[test]
    fn pv_nodes_are_never_reduced() {
        assert_eq!(
            at_neutral_margin::<PV, MidGameStrategy>(Selectivity::Level1, 8, 6, 10, false),
            0
        );
        assert_eq!(
            at_neutral_margin::<PV, MidGameStrategy>(Selectivity::Level1, 15, 16, 20, false),
            0
        );
    }

    #[test]
    fn endgame_nodes_are_never_reduced() {
        assert_eq!(
            at_neutral_margin::<NonPV, EndGameStrategy>(Selectivity::Level1, 30, 16, 20, true),
            0
        );
    }

    #[test]
    fn reduction_is_capped_by_depth_without_overflow() {
        assert_eq!(
            compute_lmr_reduction::<NonPV, MidGameStrategy>(
                Selectivity::Level1,
                LMR_MIN_DEPTH,
                16,
                20,
                false,
                true,
                Score::from_disc_diff(DiscScore::new(-40)).value(),
                Score::ZERO,
                Some(Score::ZERO),
            ),
            LMR_MIN_DEPTH - 1
        );
        assert_eq!(lmr_max_reduction(30), 29);
        assert_eq!(
            at_neutral_margin::<NonPV, MidGameStrategy>(
                Selectivity::Level1,
                u32::MAX,
                16,
                20,
                true
            ),
            5
        );
    }

    #[test]
    fn stored_fail_high_can_cut_at_its_bound_but_not_above_it() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::square::Square;
        use crate::transposition_table::TranspositionTable;

        let board = Board::from_bitboards(0x5a22_718a_3461_5654_u64, 0xa5dd_8e75_cb9e_a92a_u64);
        let a1_score = board
            .make_move(Square::A1)
            .make_move(Square::H1)
            .full_board_score();
        let h1_score = board
            .make_move(Square::H1)
            .make_move(Square::A1)
            .full_board_score();
        assert!(a1_score < h1_score);

        let tt = TranspositionTable::new(0);
        let key = board.hash();
        tt.store(
            tt.probe(&board, key).slot(),
            &board,
            Score::MAX,
            Bound::Upper,
            0,
            Some(Square::A1),
            Selectivity::None,
            true,
            false,
        );
        let root_moves = RootMoves::new(&board);
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(1);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let returned = pool.main().with_caches(|t| {
            search::<PV, EndGameStrategy>(&mut ctx, &board, 2, a1_score - 2, a1_score - 1, t, false)
        });

        let stored = tt.lookup(&board, key).unwrap();
        assert_eq!(returned, a1_score);
        assert_eq!(stored.score(), returned);
        assert_eq!(stored.bound(), Bound::Lower);
        assert!(stored.can_cut(a1_score, 2, Selectivity::None, true));
        assert!(!stored.can_cut(a1_score + 1, 2, Selectivity::None, true));
    }

    pub(super) fn exact_endgame_score(board: Board) -> Score {
        fn alphabeta(board: Board, mut alpha: Score, beta: Score) -> Score {
            let moves = board.legal_moves();
            if moves.is_empty() {
                let opponent = board.switch_players();
                return if opponent.has_legal_moves() {
                    -alphabeta(opponent, -beta, -alpha)
                } else {
                    board.terminal_score(board.empty_count())
                };
            }
            let mut best = -Score::INF;
            for sq in moves.iter() {
                let score = -alphabeta(board.make_move(sq), -beta, -alpha);
                if score > best {
                    best = score;
                    if best >= beta {
                        break;
                    }
                    alpha = alpha.max(best);
                }
            }
            best
        }

        alphabeta(board, -Score::INF, Score::INF)
    }

    fn assert_fail_soft(score: Score, alpha: Score, beta: Score, exact: Score) {
        assert!(score > -Score::INF && score < Score::INF);
        if score <= alpha {
            assert!(
                exact <= score,
                "{score:?} is below the exact score {exact:?}"
            );
        } else if score >= beta {
            assert!(
                score <= exact,
                "{score:?} is above the exact score {exact:?}"
            );
        } else {
            assert_eq!(score, exact);
        }
    }

    pub(super) fn sample_endgame_board(seed: u32, empties: u32) -> Board {
        let mut board = Board::new();
        while board.empty_count() > empties {
            let moves = board.legal_moves();
            if moves.is_empty() {
                board = board.switch_players();
                assert!(board.has_legal_moves());
            } else {
                let index = ((seed * 17 + board.empty_count() * 13) % moves.count()) as usize;
                board = board.make_move(moves.iter().nth(index).unwrap());
            }
        }
        board
    }

    #[test]
    fn stability_cutoffs_bound_exhaustive_endgame_scores() {
        let mut strict_cutoff = false;
        for seed in 0..6 {
            let board = sample_endgame_board(seed, 7);
            let exact = exact_endgame_score(board);
            for threshold in 12..=64 {
                let alpha = DiscScore::new(threshold);
                if let Some(cutoff) = stability_cutoff(&board, board.empty_count(), alpha) {
                    assert!(exact <= Score::from_disc_diff(cutoff));
                    assert!(cutoff <= alpha);
                    strict_cutoff |= cutoff < alpha;
                }
            }
        }
        assert!(strict_cutoff);
    }

    #[test]
    fn exact_pvs_windows_match_exhaustive_endgame_scores() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::transposition_table::TranspositionTable;

        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(1);

        for seed in 0..6 {
            let board = sample_endgame_board(seed, 7);
            assert!(board.legal_moves().count() > 1);
            let exact = exact_endgame_score(board);
            for (alpha, beta) in [
                (-Score::INF, Score::INF),
                (exact - 3, exact - 1),
                (exact - 2, exact),
                (exact - 1, exact + 1),
                (exact, exact + 2),
                (exact + 1, exact + 3),
            ] {
                let tt = TranspositionTable::new(0);
                let mut ctx = SearchContext::new(
                    &board,
                    Selectivity::None,
                    RootMoves::new(&board),
                    &tt,
                    &eval,
                );
                let score = pool.main().with_caches(|t| {
                    search::<PV, EndGameStrategy>(
                        &mut ctx,
                        &board,
                        board.empty_count(),
                        alpha,
                        beta,
                        t,
                        false,
                    )
                });
                assert_fail_soft(score, alpha, beta, exact);
                assert_eq!(ctx.n_empties, board.empty_count());
            }
        }
    }

    #[test]
    fn exact_nonpv_loop_matches_exhaustive_endgame_score() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::transposition_table::TranspositionTable;

        let depth = EndGameStrategy::DEPTH_TO_SHALLOW + 1;
        let board = sample_endgame_board(0, depth);
        let move_list = MoveList::new(&board);
        assert!(move_list.count() > 1);
        assert!(move_list.wipeout_move().is_none());

        let exact = exact_endgame_score(board);
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(1);
        let first_move = board.legal_moves().iter().next().unwrap();
        let key = board.hash();
        for tt_move in [None, Some(first_move)] {
            for alpha in [exact - 1, exact] {
                let tt = TranspositionTable::new(0);
                if let Some(sq) = tt_move {
                    tt.store(
                        tt.probe(&board, key).slot(),
                        &board,
                        Score::MAX,
                        Bound::Upper,
                        0,
                        Some(sq),
                        Selectivity::None,
                        true,
                        false,
                    );
                }
                let mut ctx = SearchContext::new(
                    &board,
                    Selectivity::None,
                    RootMoves::new(&board),
                    &tt,
                    &eval,
                );
                let beta = alpha + 1;
                let score = pool.main().with_caches(|t| {
                    search::<NonPV, EndGameStrategy>(&mut ctx, &board, depth, alpha, beta, t, false)
                });
                assert_fail_soft(score, alpha, beta, exact);
                let stored = tt.lookup(&board, key).unwrap();
                assert_eq!(stored.bound(), Bound::classify::<NonPV>(score, alpha, beta));
                assert_eq!(stored.score(), score);
                assert_eq!(stored.depth(), depth);
            }
        }
    }

    #[test]
    fn forced_pass_preserves_depth_and_reflects_the_pv_window() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::square::Square;
        use crate::transposition_table::TranspositionTable;

        let player = 0xfffe_u64;
        let board = Board::from_bitboards(player, !(player | 1));
        let child = board.switch_players();
        assert!(!board.has_legal_moves());
        assert!(child.is_legal_move(Square::A1));
        let exact = child.make_move(Square::A1).full_board_score();
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(1);

        for (alpha, beta, child_bound) in [
            (exact - 3, exact + 1, Bound::Exact),
            (exact, exact + 4, Bound::Lower),
            (exact - 4, exact, Bound::Upper),
        ] {
            let tt = TranspositionTable::new(0);
            let mut ctx = SearchContext::new(
                &board,
                Selectivity::None,
                RootMoves::new(&board),
                &tt,
                &eval,
            );
            let side = ctx.side_to_move;
            let score = pool.main().with_caches(|t| {
                search::<PV, EndGameStrategy>(&mut ctx, &board, 1, alpha, beta, t, false)
            });
            assert_eq!(score, exact);
            let stored = tt.lookup(&child, child.hash()).unwrap();
            assert_eq!(stored.score(), -exact);
            assert_eq!(stored.depth(), 1);
            assert_eq!(stored.bound(), child_bound);
            assert!(ctx.side_to_move == side);
            assert_eq!(ctx.n_empties, 1);
        }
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
            search::<Root, MidGameStrategy>(&mut ctx, &board, 4, -Score::INF, Score::INF, t, false)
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

    #[test]
    fn ancestor_cutoff_unwinds_intermediate_frames_without_storing_to_tt() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::transposition_table::TranspositionTable;

        let board = Board::from_string(
            "XXXXXXXXXXXXXXXXOOOXXXOXXOXXXXOX-OOXXOOX--OOOXXX--OOXXXX----XXXX",
            crate::player_color::PlayerColor::Black,
        )
        .unwrap();
        let ancestor = Board::new();
        let ancestor_beta = Score::from_disc_diff(DiscScore::new(2));
        let ancestor_score = Score::from_disc_diff(DiscScore::new(4));

        let tt = TranspositionTable::new(1);
        let slot = tt.probe(&ancestor, ancestor.hash()).slot();
        tt.store(
            slot,
            &ancestor,
            ancestor_score,
            Bound::Lower,
            20,
            None,
            Selectivity::None,
            true,
            false,
        );

        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let pool = ThreadPool::new(2);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        let saved = ctx
            .abdada
            .ancestors
            .push(ancestor, ancestor.hash(), 20, ancestor_beta);
        ctx.n_nodes = 10_000;

        let alpha = Score::ZERO;
        let beta = alpha + 1;
        let depth = EndGameStrategy::DEPTH_TO_SHALLOW + 2;
        let ret = pool.main().with_caches(|t| {
            search::<NonPV, EndGameStrategy>(&mut ctx, &board, depth, alpha, beta, t, false)
        });

        assert_eq!(ret, Score::ZERO);
        assert!(ctx.abdada.ancestors.is_unwinding());
        assert_eq!(ctx.abdada.ancestors.pop(saved), Some(ancestor_score));
        assert!(!ctx.abdada.ancestors.is_unwinding());
        assert!(
            tt.lookup(&board, board.hash()).is_none(),
            "unwinding intermediate node must not write a dummy score to TT"
        );
    }

    #[test]
    fn selective_endgame_exact_tt_promotions_match_exact_minimax() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::transposition_table::TranspositionTable;

        let eval = Eval::shared_for_tests();
        let depth = EndGameStrategy::DEPTH_TO_SHALLOW + 2;
        let mut saw_exact_promotion = false;

        for seed in 0..8 {
            let board = sample_endgame_board(seed, depth);
            let move_list = MoveList::new(&board);
            if move_list.count() == 0 || move_list.wipeout_move().is_some() {
                continue;
            }
            let exact = exact_endgame_score(board);
            for selectivity in [Selectivity::Level1, Selectivity::Level4] {
                for alpha in [exact - 1, exact] {
                    let beta = alpha + 1;
                    let tt = TranspositionTable::new(1);
                    let pool = ThreadPool::new(1);
                    let mut ctx =
                        SearchContext::new(&board, selectivity, RootMoves::new(&board), &tt, &eval);
                    let score = pool.main().with_caches(|t| {
                        search::<NonPV, EndGameStrategy>(
                            &mut ctx, &board, depth, alpha, beta, t, false,
                        )
                    });
                    if let Some(entry) = tt.lookup(&board, board.hash())
                        && entry.selectivity() == Selectivity::None
                    {
                        saw_exact_promotion = true;
                        match entry.bound() {
                            Bound::Lower => {
                                assert!(
                                    exact >= entry.score() && entry.score() >= beta,
                                    "unsound exact Lower promotion: exact={exact}, entry={}, beta={beta}",
                                    entry.score()
                                );
                            }
                            Bound::Upper => {
                                assert!(
                                    exact <= entry.score() && entry.score() <= alpha,
                                    "unsound exact Upper promotion: exact={exact}, entry={}, alpha={alpha}",
                                    entry.score()
                                );
                            }
                            Bound::Exact => assert_eq!(exact, entry.score()),
                            Bound::None => panic!("unexpected Bound::None"),
                        }
                        assert_eq!(score, entry.score());
                    }
                }
            }
        }
        assert!(
            saw_exact_promotion,
            "expected at least one selective search to promote an exact TT entry"
        );
    }
}
