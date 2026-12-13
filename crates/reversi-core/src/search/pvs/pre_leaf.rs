//! Specialized NonPV endgame search one ply above the null-window leaf depth.
//!
//! Fuses child board/hash generation, TT prefetching, endgame-cache ETC,
//! optional selective ProbCut, and leaf dispatch so each child board and hash
//! is computed once instead of multiple times, while keeping the stack buffers
//! out of `pvs::search`'s recursive frame.

use std::mem::MaybeUninit;

use crate::board::Board;
use crate::legal_moves::LegalMoves;
use crate::move_list::{MoveList, fast_move_value};
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::context::SearchContext;
use crate::search::endgame;
use crate::search::node_type::NonPV;
use crate::search::strategy::{EndGameStrategy, SearchStrategy};
use crate::search::threading::{Claim, FreshClaim, SearchThread};
use crate::square::Square;
use crate::transposition_table::{Bound, TTEntryData, TTSlot, TranspositionTable};

use super::abdada::{
    DeferredMoves, EldestClaim, SELECTIVE_CUT_DEFER_MAX_DEPTH, claim_or_wait_single_leaf,
    parent_tt_cutoff, wait_and_claim_eldest, wait_for_deferred_move,
};
use super::ancestors::ANCESTOR_MIN_DEPTH;
use super::{ChildPosition, EarlyExit, NodeBest, NodeFrame, check_child_exit, exit_early};

/// Maximum legal moves at `depth == ctx.abdada.leaf_depth + 1` (at most `DEPTH_TO_NWS + 1` empties).
const MAX_PRE_LEAF_MOVES: usize = endgame::DEPTH_TO_NWS as usize + 1;

#[derive(Clone, Copy)]
struct PreLeafMove {
    next: Board,
    hash: u64,
    next_moves: LegalMoves,
    value: i32,
    sq: Square,
}

#[inline(always)]
fn take_best_pre_leaf(
    buf: &mut [MaybeUninit<PreLeafMove>; MAX_PRE_LEAF_MOVES],
    from: usize,
    len: usize,
) -> PreLeafMove {
    debug_assert!(from < len && len <= MAX_PRE_LEAF_MOVES);
    // SAFETY: `0..len` are initialized in the pre-leaf move loop.
    unsafe {
        let first: *mut PreLeafMove = buf.as_mut_ptr().add(from).cast();
        let end = first.add(len - from);
        let mut best = first;
        let mut best_value = (*first).value;
        let mut ptr = first.add(1);
        while ptr < end {
            let value = (*ptr).value;
            if value > best_value {
                best_value = value;
                best = ptr;
            }
            ptr = ptr.add(1);
        }
        let mv = *best;
        *best = *first;
        mv
    }
}

#[inline(always)]
fn eval_pre_leaf_child(
    ctx: &mut SearchContext,
    next: &Board,
    hash: u64,
    precomputed_moves: Option<LegalMoves>,
    alpha: Score,
    thread: &mut SearchThread<'_>,
) -> Result<Score, EarlyExit> {
    ctx.update_without_features();
    let score =
        -endgame::evaluate_shallow_leaf(ctx, next, hash, -(alpha + 1), precomputed_moves, thread);
    ctx.undo();
    check_child_exit::<EndGameStrategy>(ctx, thread)?;
    Ok(score)
}

#[inline(always)]
fn resolve_pre_leaf_claim(
    ctx: &mut SearchContext,
    child: &ChildPosition,
    claim: EldestClaim<'_>,
    alpha: Score,
    thread: &mut SearchThread<'_>,
) -> Result<Score, EarlyExit> {
    match claim {
        EldestClaim::Cutoff(score) => Ok(score),
        EldestClaim::Claimed { claim: _claim, .. } => {
            eval_pre_leaf_child(ctx, &child.next, child.hash, None, alpha, thread)
        }
    }
}

struct PreLeafTt<'a> {
    tt: &'a TranspositionTable,
    slot: TTSlot<'a>,
    best_move: Option<Square>,
    is_pv: bool,
}

/// Generates pre-leaf children, prefetches their TT slots, and checks the
/// thread-local endgame cache for an immediate lower-bound cutoff.
///
/// Returns `Ok(tt_idx)` when no child cuts, or `Err(score)` after storing the
/// proven lower bound into `tt.slot`.
#[inline(always)]
fn prepare_pre_leaf_children(
    tt: PreLeafTt<'_>,
    frame: NodeFrame<'_>,
    move_list: &MoveList,
    caches: &endgame::EndGameCaches,
    children: &mut [MaybeUninit<ChildPosition>; MAX_PRE_LEAF_MOVES],
) -> Result<Option<usize>, Score> {
    let child_alpha = (-frame.beta).to_disc_diff();
    let mut tt_idx: Option<usize> = None;

    for (idx, mv) in move_list.iter().enumerate() {
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        let hash = next.hash();
        // Prefetch into L2 so sibling entries survive earlier NWS subtrees
        // without polluting L1D.
        tt.tt.prefetch_l2(hash);
        if let Some(child_score) = caches.fail_low_score_with_hash(&next, hash, child_alpha) {
            let score = Score::from_disc_diff(-child_score);
            tt.tt.store(
                tt.slot,
                frame.board,
                score,
                Bound::Lower,
                frame.depth,
                Some(mv.sq),
                endgame::EndGameCaches::SELECTIVITY,
                true,
                tt.is_pv,
            );
            return Err(score);
        }
        if Some(mv.sq) == tt.best_move {
            tt_idx = Some(idx);
        }
        children[idx].write(ChildPosition {
            next,
            hash,
            sq: mv.sq,
        });
    }

    Ok(tt_idx)
}

/// NonPV endgame search at `depth == ctx.abdada.leaf_depth + 1` for both exact
/// and selective levels.
#[expect(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn search_pre_leaf(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    move_list: &MoveList,
    tt_data: Option<TTEntryData>,
    tt_move: Option<Square>,
    tt_slot: TTSlot<'_>,
    tt_pv: bool,
    thread: &mut SearchThread<'_>,
) -> Score {
    debug_assert_eq!(frame.depth, ctx.abdada.leaf_depth + 1);
    debug_assert_eq!(frame.beta.value(), alpha.value() + 1);
    const _: () = assert!(endgame::DEPTH_TO_NWS + 1 < ANCESTOR_MIN_DEPTH);

    let n_moves = move_list.count();
    debug_assert!(n_moves <= MAX_PRE_LEAF_MOVES);

    ctx.stats.increment_etc_attempt();
    let mut children: [MaybeUninit<ChildPosition>; MAX_PRE_LEAF_MOVES] =
        [const { MaybeUninit::uninit() }; MAX_PRE_LEAF_MOVES];
    let tt_idx = match prepare_pre_leaf_children(
        PreLeafTt {
            tt: ctx.tt,
            slot: tt_slot,
            best_move: tt_move,
            is_pv: tt_pv,
        },
        frame,
        move_list,
        thread.endgame_caches(),
        &mut children,
    ) {
        Ok(tt_idx) => tt_idx,
        Err(score) => {
            ctx.stats.increment_etc_cut();
            return score;
        }
    };

    if ctx.selectivity.is_enabled() && frame.depth >= EndGameStrategy::MIN_PROBCUT_DEPTH {
        ctx.stats.increment_probcut_attempt();
        if let Some(score) = endgame::try_probcut(
            ctx,
            frame.board,
            frame.depth,
            frame.beta,
            frame.cut_node,
            n_moves as u32,
            move_list,
            tt_data,
            tt_move,
        ) {
            ctx.stats.increment_probcut_cut();
            ctx.mark_selective_event();
            if thread.is_parallel_pool() {
                ctx.tt.store(
                    tt_slot,
                    frame.board,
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

    let best = match search_pre_leaf_children(ctx, frame, alpha, &children, n_moves, tt_idx, thread)
    {
        Ok(best) => best,
        Err(exit) => return exit_early(ctx, None, exit),
    };

    let bound = Bound::classify::<NonPV>(best.score, alpha, frame.beta);
    // ProbCut did not cut and every child sits at `leaf_depth < MIN_PROBCUT_DEPTH`,
    // so the result is exact regardless of `ctx.selectivity`.
    ctx.tt.store(
        tt_slot,
        frame.board,
        best.score,
        bound,
        frame.depth,
        best.best_move,
        Selectivity::None,
        true,
        tt_pv,
    );
    best.score
}

#[inline(always)]
fn search_pre_leaf_children(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    children: &[MaybeUninit<ChildPosition>; MAX_PRE_LEAF_MOVES],
    n_moves: usize,
    tt_idx: Option<usize>,
    thread: &mut SearchThread<'_>,
) -> Result<NodeBest, EarlyExit> {
    let use_abdada = frame.depth >= ctx.abdada.defer_depth && thread.is_parallel_pool();
    let mut best = NodeBest::new(alpha);
    let mut searched_idx: Option<usize> = None;

    if n_moves == 1 || tt_idx.is_some() {
        let idx = tt_idx.unwrap_or(0);
        // SAFETY: `0..n_moves` are initialized by `prepare_pre_leaf_children`.
        let child = unsafe { children[idx].assume_init() };
        searched_idx = Some(idx);

        let claim = if use_abdada {
            wait_and_claim_eldest::<NonPV>(
                ctx,
                frame,
                &child.next,
                child.hash,
                alpha,
                thread.as_thread(),
            )?
        } else {
            EldestClaim::Claimed {
                claim: Claim::untracked(),
                contended: false,
            }
        };
        let score = resolve_pre_leaf_claim(ctx, &child, claim, alpha, thread)?;

        if best
            .record::<NonPV>(ctx, child.sq, score, frame.beta, false)
            .is_break()
            || n_moves == 1
        {
            return Ok(best);
        }
    }

    if n_moves == 2
        && let Some(done) = searched_idx
    {
        // SAFETY: `1 - done < 2 == n_moves`, initialized above.
        let child = unsafe { children[1 - done].assume_init() };
        let claim = if use_abdada {
            claim_or_wait_single_leaf(
                ctx,
                frame,
                &child.next,
                child.hash,
                alpha,
                thread.as_thread(),
            )?
        } else {
            EldestClaim::Claimed {
                claim: Claim::untracked(),
                contended: false,
            }
        };
        let score = resolve_pre_leaf_claim(ctx, &child, claim, alpha, thread)?;

        let _ = best.record::<NonPV>(ctx, child.sq, score, frame.beta, false);
        return Ok(best);
    }

    let mut buf: [MaybeUninit<PreLeafMove>; MAX_PRE_LEAF_MOVES] =
        [const { MaybeUninit::uninit() }; MAX_PRE_LEAF_MOVES];
    let mut len = 0usize;
    for (idx, slot) in children[..n_moves].iter().enumerate() {
        if searched_idx == Some(idx) {
            continue;
        }
        // SAFETY: `0..n_moves` are initialized above.
        let child = unsafe { slot.assume_init() };
        ctx.increment_nodes();
        let next_moves = child.next.legal_moves();
        let value = fast_move_value(child.sq, &child.next, next_moves);
        buf[len].write(PreLeafMove {
            next: child.next,
            hash: child.hash,
            next_moves,
            value,
            sq: child.sq,
        });
        len += 1;
    }

    search_pre_leaf_scored(
        ctx,
        frame,
        alpha,
        &mut buf,
        len,
        searched_idx.is_some(),
        use_abdada,
        &mut best,
        thread,
    )?;
    Ok(best)
}

#[expect(clippy::too_many_arguments)]
#[inline(always)]
fn search_pre_leaf_scored(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    buf: &mut [MaybeUninit<PreLeafMove>; MAX_PRE_LEAF_MOVES],
    len: usize,
    searched_tt: bool,
    use_abdada: bool,
    best: &mut NodeBest,
    thread: &mut SearchThread<'_>,
) -> Result<(), EarlyExit> {
    if !use_abdada {
        for from in 0..len {
            let mv = take_best_pre_leaf(buf, from, len);
            let score =
                eval_pre_leaf_child(ctx, &mv.next, mv.hash, Some(mv.next_moves), alpha, thread)?;
            if best
                .record::<NonPV>(ctx, mv.sq, score, frame.beta, false)
                .is_break()
            {
                return Ok(());
            }
        }
        return Ok(());
    }

    const _: () = assert!(endgame::DEPTH_TO_NWS < SELECTIVE_CUT_DEFER_MAX_DEPTH);
    debug_assert!(frame.depth <= SELECTIVE_CUT_DEFER_MAX_DEPTH);
    let all_node = !frame.cut_node;
    let cut_speculation = frame.cut_node && ctx.selectivity.is_enabled();
    let mut deferred = DeferredMoves::new();
    let mut deferred_moves: [MaybeUninit<PreLeafMove>; MAX_PRE_LEAF_MOVES] =
        [const { MaybeUninit::uninit() }; MAX_PRE_LEAF_MOVES];
    let mut deferred_count = 0usize;

    for from in 0..len {
        let mv = take_best_pre_leaf(buf, from, len);
        let can_defer = searched_tt || from > 0 || all_node || cut_speculation;
        let _claim = if can_defer {
            match thread.as_thread().claim_fresh_hash(mv.hash) {
                FreshClaim::Acquired(claim) => claim,
                FreshClaim::Busy => {
                    deferred_moves[deferred_count].write(mv);
                    deferred.push_sibling(deferred_count, mv.hash);
                    deferred_count += 1;
                    continue;
                }
            }
        } else {
            match wait_and_claim_eldest::<NonPV>(
                ctx,
                frame,
                &mv.next,
                mv.hash,
                alpha,
                thread.as_thread(),
            )? {
                EldestClaim::Cutoff(score) => {
                    if best
                        .record::<NonPV>(ctx, mv.sq, score, frame.beta, false)
                        .is_break()
                    {
                        return Ok(());
                    }
                    continue;
                }
                EldestClaim::Claimed { claim, .. } => claim,
            }
        };

        let score =
            eval_pre_leaf_child(ctx, &mv.next, mv.hash, Some(mv.next_moves), alpha, thread)?;
        if best
            .record::<NonPV>(ctx, mv.sq, score, frame.beta, false)
            .is_break()
        {
            return Ok(());
        }
    }

    if !deferred.is_empty::<NonPV>() {
        if let Some(score) = parent_tt_cutoff::<NonPV>(ctx, frame) {
            return Err(EarlyExit::ParentCutoff(score));
        }
        let child_depth = ctx.abdada.leaf_depth;
        while !deferred.is_empty::<NonPV>() {
            let entry = wait_for_deferred_move::<NonPV>(ctx, frame, &mut deferred, thread)?;
            // SAFETY: `entry.move_idx < deferred_count`, initialized above.
            let mv = unsafe { deferred_moves[entry.move_idx].assume_init() };
            let score = if let Some(tt_data) = ctx.tt.lookup(&mv.next, entry.hash)
                && tt_data.can_cut(-best.alpha, child_depth, ctx.selectivity, true)
            {
                if tt_data.selectivity() != Selectivity::None {
                    ctx.mark_selective_event();
                }
                ctx.increment_nodes();
                ctx.stats.increment_tt_hit();
                -tt_data.score()
            } else {
                let _claim = thread.as_thread().enter_hash(entry.hash);
                eval_pre_leaf_child(
                    ctx,
                    &mv.next,
                    entry.hash,
                    Some(mv.next_moves),
                    best.alpha,
                    thread,
                )?
            };

            if best
                .record::<NonPV>(ctx, mv.sq, score, frame.beta, false)
                .is_break()
            {
                break;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Eval;
    use crate::probcut::Selectivity;
    use crate::search::node_type::NonPV;
    use crate::search::root_move::RootMoves;
    use crate::search::threading::ThreadPool;

    fn exact_endgame_score(board: Board) -> Score {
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

    fn sample_endgame_board(seed: u32, empties: u32) -> Board {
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
    fn pre_leaf_cache_cutoff_returns_only_proven_lower_bounds() {
        let depth = endgame::DEPTH_TO_NWS + 1;
        let eval = Eval::shared_for_tests();
        let mut saw_cutoff = false;
        for seed in 0..4 {
            let board = sample_endgame_board(seed, depth);
            let move_list = MoveList::new(&board);
            if move_list.count() == 0 || move_list.wipeout_move().is_some() {
                continue;
            }
            let exact = exact_endgame_score(board);
            let key = board.hash();
            for alpha in [exact - 1, exact] {
                let beta = alpha + 1;
                let pool = ThreadPool::new(1);
                let search_tt = TranspositionTable::new(0);
                let mut ctx = SearchContext::new(
                    &board,
                    Selectivity::None,
                    RootMoves::new(&board),
                    &search_tt,
                    &eval,
                );
                let tt = TranspositionTable::new(0);
                let frame = NodeFrame {
                    board: &board,
                    tt_key: key,
                    depth,
                    beta,
                    cut_node: false,
                };
                let mut children: [MaybeUninit<ChildPosition>; MAX_PRE_LEAF_MOVES] =
                    [const { MaybeUninit::uninit() }; MAX_PRE_LEAF_MOVES];
                let cutoff = pool.main().with_caches(|thread| {
                    super::super::search::<NonPV, EndGameStrategy>(
                        &mut ctx, &board, depth, alpha, beta, thread, false,
                    );
                    prepare_pre_leaf_children(
                        PreLeafTt {
                            tt: &tt,
                            slot: tt.probe(&board, key).slot(),
                            best_move: None,
                            is_pv: false,
                        },
                        frame,
                        &move_list,
                        thread.endgame_caches(),
                        &mut children,
                    )
                    .err()
                });
                let Some(score) = cutoff else {
                    assert!(tt.lookup(&board, key).is_none());
                    continue;
                };
                assert!(beta <= score && score <= exact);
                let stored = tt.lookup(&board, key).unwrap();
                assert_eq!(stored.bound(), Bound::Lower);
                assert_eq!(stored.score(), score);
                assert_eq!(stored.depth(), depth);
                assert!(stored.is_endgame());
                saw_cutoff = true;
            }
        }
        assert!(saw_cutoff);
    }
}
