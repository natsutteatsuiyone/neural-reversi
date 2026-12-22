//! Endgame principal variation search.

mod abdada;
mod ancestors;
mod etc;
mod ordering;
mod pre_leaf;

use std::ops::ControlFlow;

use crate::board::Board;
use crate::flip;
use crate::move_list::{Move, MoveList};
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::endgame;
use crate::search::endgame::nws::evaluate_shallow;
use crate::search::endgame::probcut::{MIN_PROBCUT_DEPTH, result_selectivity, try_probcut};
use crate::search::node_type::NodeType;
use crate::search::threading::{FreshClaim, SearchThread, Thread};
use crate::square::Square;
use crate::stability::stability_cutoff;
use crate::transposition_table::Bound;

pub(in crate::search) use self::abdada::AbdadaState;
use self::abdada::{
    ChildClaim, ClaimMode, DeferredMoves, SELECTIVE_CUT_DEFER_MAX_DEPTH,
    SPECULATIVE_DEFER_MAX_DEPTH, check_periodic_unwind, claim_child, eldest_tt_resolved,
    parent_tt_cutoff, populate_pv_from_tt, prefill_pv_sibling_tt, pv_eldest_cap,
    search_claimed_child, search_deferred_moves, unique_even_disc_score,
};
use self::ancestors::{ANCESTOR_MIN_DEPTH, AncestorMark};
use self::etc::{EtcOutcome, enhanced_transposition_cutoff};
use self::ordering::{order_remaining_moves, select_best_move};
use self::pre_leaf::search_pre_leaf;

/// Minimum depth for enhanced transposition cutoffs.
const MIN_ETC_DEPTH: Depth = endgame::DEPTH_TO_NWS + 2;

/// Minimum depth at which a parallel endgame node re-probes the parent TT
/// after spending work ordering its remaining moves.
const POST_ORDER_PARENT_CUTOFF_DEPTH: Depth = 20;

/// Searches an endgame position using Principal Variation Search.
pub(in crate::search) fn search<NT: NodeType>(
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
            return board.full_board_score();
        }
        ctx.prepare_pv();
    } else {
        if depth <= ctx.abdada.leaf_depth {
            return evaluate_shallow(ctx, board, depth, alpha, beta, thread);
        }

        if let Some(score) = stability_cutoff(board, ctx.n_empties, alpha.to_disc_diff()) {
            ctx.stats.increment_stability_cut();
            return Score::from_disc_diff(score);
        }

        if thread.is_parallel_pool()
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

    let tt_probe_result = ctx.tt.probe(board, tt_key);
    ctx.stats.increment_tt_probe();
    let mut tt_move = tt_probe_result.best_move();
    let tt_pv = NT::PV_NODE || tt_probe_result.data().is_some_and(|data| data.is_pv());

    let frame = NodeFrame {
        board,
        tt_key,
        depth,
        beta,
        cut_node,
    };
    let events_before = ctx.selective_events;
    let mut initial_best_score = -Score::INF;

    if NT::PV_NODE {
        if !NT::ROOT_NODE
            && thread.is_parallel_pool()
            && let Some(tt_data) = tt_probe_result.data()
            && tt_data.is_endgame()
            && tt_data.bound() == Bound::Exact
            && tt_data.depth() >= depth
            && tt_data.selectivity() >= ctx.selectivity
        {
            ctx.mark_if_selective(tt_data.selectivity());
            populate_pv_from_tt(ctx, board, ctx.ply(), tt_data);
            ctx.stats.increment_tt_hit();
            return tt_data.score();
        }
    } else {
        if let Some(tt_data) = tt_probe_result.data()
            && tt_data.can_cut(beta, depth, ctx.selectivity, true)
        {
            ctx.mark_if_selective(tt_data.selectivity());
            ctx.stats.increment_tt_hit();
            return tt_data.score();
        }

        let player_moves = move_list.count() as u32;
        if depth >= MIN_ETC_DEPTH {
            ctx.stats.increment_etc_attempt();
            match enhanced_transposition_cutoff(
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
                EtcOutcome::Hints(hints) => {
                    if !hints.proven_fail_low.is_empty() {
                        move_list.retain(board, |mv| !hints.proven_fail_low.contains(mv.sq));
                        debug_assert!(move_list.count() >= 1);
                        initial_best_score = hints.proven_best;
                        tt_move = tt_move.filter(|&sq| !hints.proven_fail_low.contains(sq));
                    }
                    tt_move = tt_move.or(hints.prior_cut_move);
                }
            }
        } else if depth == ctx.abdada.leaf_depth + 1 {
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

        if ctx.selectivity.is_enabled() && depth >= MIN_PROBCUT_DEPTH {
            ctx.stats.increment_probcut_attempt();
            if let Some(score) = try_probcut(
                ctx,
                board,
                depth,
                beta,
                cut_node,
                player_moves,
                &move_list,
                tt_probe_result.data(),
                tt_move,
            ) {
                ctx.stats.increment_probcut_cut();
                ctx.mark_selective_event();
                // Without the entry every thread that reaches this node repeats
                // the ProbCut search.
                if thread.is_parallel_pool() {
                    ctx.tt.store(
                        tt_probe_result.slot(),
                        board,
                        score,
                        Bound::Lower,
                        depth,
                        tt_move,
                        ctx.selectivity,
                        true,
                        tt_pv,
                    );
                }
                return score;
            }
        }
    }

    let saved_anc = if !NT::PV_NODE
        && depth >= ANCESTOR_MIN_DEPTH.max(ctx.abdada.defer_depth)
        && move_list.count() > 1
        && thread.is_parallel_pool()
    {
        ctx.abdada.ancestors.push(*board, tt_key, depth, beta)
    } else {
        None
    };

    let best = match search_moves::<NT>(
        ctx,
        frame,
        alpha,
        initial_best_score,
        &mut move_list,
        tt_move,
        thread,
    ) {
        Ok(best) => {
            ctx.abdada.ancestors.pop(saved_anc);
            best
        }
        Err(exit) => return exit_early(ctx, saved_anc, exit),
    };

    let bound = Bound::classify::<NT>(best.score, alpha, beta);
    let store_selectivity =
        if !ctx.selectivity.is_enabled() || ctx.selective_events == events_before {
            Selectivity::None
        } else if bound == Bound::Lower && best.exact_cutoff {
            ctx.selective_events = events_before;
            Selectivity::None
        } else {
            result_selectivity::<NT>(depth, ctx.selectivity)
        };

    if !NT::ROOT_NODE || ctx.root_moves.pv_idx() == 0 {
        ctx.tt.store(
            tt_probe_result.slot(),
            board,
            best.score,
            bound,
            depth,
            best.best_move,
            store_selectivity,
            true,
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

#[derive(Clone, Copy)]
struct ChildPosition {
    next: Board,
    hash: u64,
    sq: Square,
}

/// Searches the moves of a node, sharing them with the other threads.
///
/// Children that other threads are already searching are deferred until the
/// remaining moves are done, by which time the TT may hold their results.
#[inline(always)]
fn search_moves<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    initial_best_score: Score,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
    thread: &mut SearchThread<'_>,
) -> Result<NodeBest, EarlyExit> {
    let n_moves = move_list.count();
    let use_abdada = frame.depth >= ctx.abdada.defer_depth && thread.is_parallel_pool();
    let all_node = !NT::PV_NODE && !frame.cut_node;
    let joined_contended = !NT::PV_NODE && ctx.abdada.take_defer_first_once() && all_node;
    // An All node needs every move, so it can start with another one while its
    // TT move is busy. A Cut node joins the TT move instead: a cutoff there
    // makes the siblings wasted work.
    let defer_all_tt_move = use_abdada
        && all_node
        && frame.depth >= MIN_ETC_DEPTH
        && frame.depth <= SPECULATIVE_DEFER_MAX_DEPTH;
    let mut best = NodeBest::with_floor(alpha, initial_best_score);
    let mut n_searched = 0;

    // Try the TT move before paying for move ordering. If it is busy,
    // `n_searched` stays 0 and the loop below tries to claim it again.
    if !NT::PV_NODE && (n_moves == 1 || (tt_move.is_some() && !joined_contended)) {
        debug_assert_eq!(frame.beta.value(), alpha.value() + 1);
        let mv = match tt_move {
            Some(sq) => Move::new(
                sq,
                flip::flip(sq, frame.board.player(), frame.board.opponent()),
            ),
            None => move_list[0],
        };
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        // If the count has not moved after the child search, its score does not
        // depend on selective pruning.
        let child_events = ctx.selective_events;
        let claim_mode = if !use_abdada {
            ClaimMode::Untracked
        } else if n_moves > 1 && defer_all_tt_move {
            ClaimMode::Exclusive
        } else {
            ClaimMode::Always
        };

        if let Some(claim) =
            claim_child::<NT>(ctx, frame, &next, alpha, claim_mode, thread.as_thread())?
        {
            let score = match claim {
                ChildClaim::Cutoff(score) => score,
                ChildClaim::Claimed { claim, contended } => search_claimed_child::<NT>(
                    ctx, frame, mv, &next, claim, contended, alpha, false, thread,
                )?,
            };
            if best
                .record::<NT>(ctx, mv.sq, score, frame.beta, false)
                .is_break()
            {
                best.exact_cutoff = ctx.selective_events == child_events;
                return Ok(best);
            }
            n_searched = 1;
        }
    }

    // A Cut node usually stops after a few moves, so it selects them one by one
    // instead of sorting the whole list.
    let lazy_order = !NT::PV_NODE && frame.cut_node;
    order_remaining_moves::<NT>(
        ctx, frame, move_list, tt_move, best.alpha, n_searched, lazy_order,
    );

    if !NT::PV_NODE
        && frame.depth >= POST_ORDER_PARENT_CUTOFF_DEPTH
        && thread.is_parallel_pool()
        && let Some(score) = parent_tt_cutoff::<NT>(ctx, frame)
    {
        return Err(EarlyExit::ParentCutoff(score));
    }

    // When the window holds a single possible score, siblings can be searched
    // against it before the first child has set alpha.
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

    let n_remaining = n_moves - n_searched;
    // The thread already in this node works from the front of the list.
    let reverse_contended = joined_contended && n_remaining > 1;
    debug_assert!(!(lazy_order && reverse_contended));
    for step in 0..n_remaining {
        let idx = if reverse_contended {
            n_moves - 1 - step
        } else {
            n_searched + step
        };
        let mv = if lazy_order {
            select_best_move(move_list, idx)
        } else {
            move_list[idx]
        };
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);

        // Other threads are searching the first child, so alpha is not settled
        // yet: defer the siblings as well, filling the TT for them meanwhile.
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
                let res = prefill_pv_sibling_tt(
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

        let is_pv_eldest = NT::PV_NODE && idx == 0;
        let child_events = ctx.selective_events;
        // The first move is deferred only where its siblings are worth searching
        // without its result.
        let claim_mode = if !use_abdada {
            ClaimMode::Untracked
        } else if is_pv_eldest && pv_guess.is_some() && pv_eldest_cap > 1 {
            ClaimMode::Capped(pv_eldest_cap)
        } else if idx > 0
            || (all_node && frame.depth <= SPECULATIVE_DEFER_MAX_DEPTH)
            || pv_guess.is_some()
            || cut_speculation
        {
            ClaimMode::Exclusive
        } else {
            ClaimMode::Always
        };

        let Some(claim) = claim_child::<NT>(
            ctx,
            frame,
            &next,
            best.alpha,
            claim_mode,
            thread.as_thread(),
        )?
        else {
            if is_pv_eldest {
                deferred.push_eldest(idx, next.hash(), next);
            } else {
                deferred.push_sibling(idx, next.hash());
            }
            continue;
        };

        let score = match claim {
            ChildClaim::Cutoff(score) => score,
            ChildClaim::Claimed {
                mut claim,
                contended,
            } => {
                // Only sibling speculation needs to see the first child claimed.
                if is_pv_eldest && pv_guess.is_none() {
                    claim.release();
                }
                search_claimed_child::<NT>(
                    ctx,
                    frame,
                    mv,
                    &next,
                    claim,
                    contended,
                    best.alpha,
                    is_pv_eldest,
                    thread,
                )?
            }
        };
        if best
            .record::<NT>(ctx, mv.sq, score, frame.beta, is_pv_eldest)
            .is_break()
        {
            best.exact_cutoff = ctx.selective_events == child_events;
            return Ok(best);
        }
    }

    if !deferred.is_empty::<NT>() {
        search_deferred_moves::<NT>(ctx, frame, move_list, &mut deferred, &mut best, thread)?;
    }

    Ok(best)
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
fn check_child_exit(ctx: &SearchContext, thread: &Thread) -> Result<(), EarlyExit> {
    if thread.should_stop() {
        Err(EarlyExit::Stopped)
    } else if ctx.abdada.ancestors.is_unwinding() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Eval;
    use crate::score::DiscScore;
    use crate::search::node_type::{NonPV, PV};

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
            search::<PV>(&mut ctx, &board, 2, a1_score - 2, a1_score - 1, t, false)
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
                    search::<PV>(&mut ctx, &board, board.empty_count(), alpha, beta, t, false)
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

        let depth = endgame::DEPTH_TO_NWS + 1;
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
                    search::<NonPV>(&mut ctx, &board, depth, alpha, beta, t, false)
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
            let score = pool
                .main()
                .with_caches(|t| search::<PV>(&mut ctx, &board, 1, alpha, beta, t, false));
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
        let depth = endgame::DEPTH_TO_NWS + 2;
        let ret = pool
            .main()
            .with_caches(|t| search::<NonPV>(&mut ctx, &board, depth, alpha, beta, t, false));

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
        let depth = endgame::DEPTH_TO_NWS + 2;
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
                        search::<NonPV>(&mut ctx, &board, depth, alpha, beta, t, false)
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
