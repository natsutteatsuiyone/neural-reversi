//! Shared principal variation search core.
//!
//! Node-level alpha-beta search used by both the midgame and endgame phases,
//! specialized at compile time by [`NodeType`] and [`SearchStrategy`].

use std::mem::MaybeUninit;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::board::Board;
use crate::eval::Eval;
use crate::flip;
use crate::legal_moves::LegalMoves;
use crate::move_list::{Move, MoveList, fast_move_value};
use crate::probcut::Selectivity;
use crate::score::{DiscScore, Score};
use crate::search::context::SearchContext;
use crate::search::endgame::{self, AncestorMark};
use crate::search::node_type::{NodeType, NonPV, PV};
use crate::search::strategy::{EndGameStrategy, SearchStrategy};
use crate::search::threading::{Claim, FreshClaim, Thread};
use crate::square::Square;
use crate::stability::stability_cutoff;
use crate::transposition_table::{Bound, TTSlot, TranspositionTable};
use crate::types::Depth;

const IIR_MIN_DEPTH: Depth = 6;

/// Plies a TT lower bound may fall short of the node depth and still cut.
const TT_PROBCUT_DEPTH_SLACK: Depth = 4;

/// Margin a shallower TT lower bound must clear above beta to cut.
const TT_PROBCUT_MARGIN: Score = Score::from_disc_diff(DiscScore::new(4));

/// Minimum node depth at which a TT entry whose bound cannot cut is penalized.
const TT_PENALIZE_MIN_DEPTH: Depth = 6;

/// Maximum depth at which an All node may defer its first child while
/// another thread searches it.
///
/// A deeper first child takes long enough that the siblings searched ahead
/// of it waste more work than they share.
const SPECULATIVE_DEFER_MAX_DEPTH: Depth = 24;

/// Minimum depth at which a first child that cannot be deferred is still
/// advertised in the in-flight table.
///
/// Below it the write to the shared table costs more than the duplicate
/// searches it prevents.
const DEEP_ELDEST_CLAIM_DEPTH: Depth = 19;

/// Maximum depth at which a Cut node without a TT move may defer its first
/// child at a selective level.
const SELECTIVE_CUT_DEFER_MAX_DEPTH: Depth = 20;

/// Spins between the stop, parent TT and time limit checks of a thread
/// waiting for a leaf.
const LEAF_WAIT_CHECK_INTERVAL: u32 = 64;

/// Longest wait for a leaf searched elsewhere before searching it anyway.
///
/// Most leaves finish within microseconds. Without a limit, a searcher the OS
/// has descheduled stalls every thread waiting for its leaf for a scheduling
/// quantum.
const LEAF_WAIT_LIMIT: Duration = Duration::from_micros(10);

/// Depth up to which a single thread searches a PV node's first child while
/// other threads speculate on siblings. Deeper PV nodes allocate half the pool
/// up to [`PV_HALF_ELDEST_MAX_DEPTH`] and three-quarters above it so huge
/// critical-path subtrees finish quickly without stalling siblings.
const PV_SINGLE_ELDEST_MAX_DEPTH: Depth = 26;

/// Depth up to which PV nodes allocate half the pool to the first child before
/// speculating on siblings; deeper roots allocate three-quarters.
const PV_HALF_ELDEST_MAX_DEPTH: Depth = 30;

/// Cold target metadata for an active PV sibling speculation.
#[derive(Clone, Copy)]
pub(in crate::search) struct SpeculationTarget {
    eldest_board: Board,
    eldest_hash: u64,
    eldest_depth: Depth,
    eldest_alpha: Score,
    eldest_beta: Score,
}

impl Default for SpeculationTarget {
    fn default() -> Self {
        Self {
            eldest_board: Board::from_bitboards(0, 0),
            eldest_hash: 0,
            eldest_depth: 0,
            eldest_alpha: Score::ZERO,
            eldest_beta: Score::ZERO,
        }
    }
}

#[cold]
#[inline(never)]
fn check_periodic_unwind(ctx: &mut SearchContext, thread: &Thread) -> bool {
    // Issue all ancestor TT prefetches before the first lookup so deep stacks
    // overlap their DRAM latency instead of stalling serially.
    ctx.ancestors.for_each_hash(|hash| ctx.tt.prefetch(hash));
    if ctx.speculation_active {
        ctx.tt.prefetch(ctx.speculation_target.eldest_hash);
    }
    if ctx
        .ancestors
        .check_tt_due(ctx.n_nodes, ctx.tt, ctx.selectivity)
    {
        return true;
    }
    if ctx.speculation_active {
        let target = ctx.speculation_target;
        if thread.active_count_hash(target.eldest_hash) == 0
            || eldest_tt_resolved(
                ctx.tt,
                &target.eldest_board,
                target.eldest_hash,
                target.eldest_depth,
                target.eldest_alpha,
                target.eldest_beta,
                ctx.selectivity,
            )
        {
            ctx.ancestors.trigger_speculation_unwind();
            return true;
        }
    }
    false
}

#[inline(always)]
fn eldest_tt_resolved(
    tt: &TranspositionTable,
    eldest_board: &Board,
    eldest_hash: u64,
    eldest_depth: Depth,
    eldest_alpha: Score,
    eldest_beta: Score,
    selectivity: Selectivity,
) -> bool {
    let Some(tt_data) = tt.lookup(eldest_board, eldest_hash) else {
        return false;
    };
    if !tt_data.is_endgame()
        || tt_data.depth() < eldest_depth
        || tt_data.selectivity() < selectivity
    {
        return false;
    }
    let score = tt_data.score();
    match tt_data.bound() {
        Bound::Exact => true,
        Bound::Lower => score >= eldest_beta,
        Bound::Upper => score <= eldest_alpha,
        Bound::None => false,
    }
}

/// Searches both midgame and endgame positions using Principal Variation Search.
pub fn search<NT: NodeType, SS: SearchStrategy>(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    alpha: Score,
    beta: Score,
    thread: &Arc<Thread>,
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
            ctx.leaf_depth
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
            && ctx.ancestors.is_check_due(ctx.n_nodes)
            && check_periodic_unwind(ctx, thread)
        {
            return Score::ZERO;
        }
    }

    let tt_key = board.hash();
    ctx.tt.prefetch(tt_key);

    // Move generation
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
            return board.solve(ctx.n_empties);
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

    if !NT::PV_NODE && SS::prefetch_children_before_probe(depth) {
        // Hide child TT latency behind the parent TT probe.
        for mv in move_list.iter() {
            let next = board.make_move_with_flipped(mv.flipped, mv.sq);
            ctx.tt.prefetch(next.hash());
        }
    }

    // Transposition table probe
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

    // NonPV cutoffs (and exact TT hits on non-root parallel endgame PV nodes,
    // reconstructing the PV line from TT without re-searching the subtree).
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
            populate_pv_from_tt(ctx, board, ctx.ply());
            ctx.stats.increment_tt_hit();
            return tt_data.score();
        }
    } else {
        if let Some(tt_data) = tt_probe_result.data() {
            if tt_data.can_cut(beta, frame.depth, ctx.selectivity, SS::IS_ENDGAME) {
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

        // Enhanced Transposition Cutoff
        if frame.depth >= SS::MIN_ETC_DEPTH {
            ctx.stats.increment_etc_attempt();
            if let Some(score) = enhanced_transposition_cutoff::<SS>(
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
        } else if SS::IS_ENDGAME && frame.depth == ctx.leaf_depth + 1 {
            if !ctx.selectivity.is_enabled() {
                return search_exact_pre_leaf(
                    ctx,
                    frame,
                    alpha,
                    &move_list,
                    tt_move,
                    tt_probe_result.slot(),
                    tt_pv,
                    thread,
                );
            }
            ctx.stats.increment_etc_attempt();
            if let Some(score) = endgame_cache_cutoff(
                ctx.tt,
                frame,
                &move_list,
                tt_probe_result.slot(),
                tt_pv,
                thread.endgame_caches(),
            ) {
                ctx.stats.increment_etc_cut();
                return score;
            }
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

    // The correction history is updated against `raw_eval` corrected with the
    // table at update time: descendants may have moved the same entry.
    let raw_eval = (!SS::IS_ENDGAME
        && !NT::ROOT_NODE
        && ctx.selectivity.is_enabled()
        && frame.depth >= SS::MIN_PROBCUT_DEPTH)
        .then(|| {
            debug_assert!(Eval::should_use_main_network(ctx.eval_mode, ctx.ply()));
            ctx.eval
                .evaluate_main(ctx.pattern_feature(), board, ctx.ply(), board.hash())
        });
    let static_eval = raw_eval.map(|eval| ctx.correct_eval(board, eval));

    // ProbCut
    if !NT::PV_NODE && frame.depth >= SS::MIN_PROBCUT_DEPTH {
        ctx.stats.increment_probcut_attempt();
        if let Some(score) =
            SS::try_probcut(ctx, board, frame.depth, beta, cut_node, static_eval, thread)
        {
            ctx.stats.increment_probcut_cut();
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

    if !SS::IS_ENDGAME && !NT::PV_NODE && ctx.selectivity.is_enabled() {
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
        && frame.depth >= endgame::ANCESTOR_MIN_DEPTH.max(ctx.defer_depth)
        && move_list.count() > 1
        && thread.is_parallel_pool()
    {
        ctx.ancestors.push(*board, tt_key, frame.depth, beta)
    } else {
        None
    };

    let best = match if SS::IS_ENDGAME && !NT::PV_NODE && frame.depth == ctx.leaf_depth + 1 {
        search_pre_leaf_moves(ctx, frame, alpha, &move_list, tt_move, thread)
    } else {
        search_moves::<NT, SS>(ctx, frame, alpha, &mut move_list, tt_move, tt_pv, thread)
    } {
        Ok(best) => {
            ctx.ancestors.pop(saved_anc);
            best
        }
        Err(exit) => return exit_early(ctx, saved_anc, exit),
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

/// Why a node returns without a result of its own.
enum EarlyExit {
    /// The search was stopped; the score is meaningless.
    Stopped,
    /// A TT entry cuts an ancestor and the search is unwinding to it.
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
    } else if SS::IS_ENDGAME && ctx.ancestors.is_unwinding() {
        Err(EarlyExit::AncestorUnwind)
    } else {
        Ok(())
    }
}

/// Leaves a node that produced no result: pops its ancestor frame and
/// returns the score `exit` carries, a dummy when it carries none.
#[inline(always)]
fn exit_early(ctx: &mut SearchContext, saved_anc: Option<AncestorMark>, exit: EarlyExit) -> Score {
    let ancestor_score = ctx.ancestors.pop(saved_anc);
    match exit {
        EarlyExit::Stopped => Score::ZERO,
        EarlyExit::AncestorUnwind => ancestor_score.unwrap_or(Score::ZERO),
        EarlyExit::ParentCutoff(score) => score,
    }
}

#[derive(Clone, Copy)]
struct DeferredMove {
    move_idx: u8,
    hash: u64,
    board: Board,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeferredSlot {
    Eldest,
    Sibling(usize),
}

#[derive(Clone, Copy)]
struct DeferredEntry {
    move_idx: usize,
    hash: u64,
    is_eldest: bool,
}

/// Moves a node skipped while another thread was searching them, kept to be
/// searched after the fresh ones.
struct DeferredMoves {
    eldest: Option<DeferredMove>,
    indices: [u8; LegalMoves::MAX_COUNT],
    hashes: [u64; LegalMoves::MAX_COUNT],
    len: u8,
}

impl DeferredMoves {
    #[inline(always)]
    fn new() -> Self {
        const _: () = assert!(LegalMoves::MAX_COUNT <= u8::MAX as usize);
        Self {
            eldest: None,
            indices: [0; LegalMoves::MAX_COUNT],
            hashes: [0; LegalMoves::MAX_COUNT],
            len: 0,
        }
    }

    #[inline(always)]
    fn is_empty<NT: NodeType>(&self) -> bool {
        (!NT::PV_NODE || self.eldest.is_none()) && self.len == 0
    }

    #[inline(always)]
    fn eldest_info<NT: NodeType>(&self) -> Option<(Board, u64)> {
        if NT::PV_NODE {
            self.eldest.map(|eldest| (eldest.board, eldest.hash))
        } else {
            None
        }
    }

    #[inline(always)]
    fn push_sibling(&mut self, move_idx: usize, hash: u64) {
        let len = self.len as usize;
        debug_assert!(len < LegalMoves::MAX_COUNT);
        self.indices[len] = move_idx as u8;
        self.hashes[len] = hash;
        self.len += 1;
    }

    #[inline(always)]
    fn push_eldest(&mut self, move_idx: usize, hash: u64, board: Board) {
        debug_assert!(self.eldest.is_none() && self.len == 0);
        self.eldest = Some(DeferredMove {
            move_idx: move_idx as u8,
            hash,
            board,
        });
    }

    /// Returns the deferred move to search next and its searcher count: the
    /// first child of a PV node if pending, otherwise the sibling with the
    /// fewest searchers, the earliest in move order among equals.
    #[inline(always)]
    fn select_next<NT: NodeType>(&self, thread: &Thread) -> (DeferredSlot, u8) {
        if NT::PV_NODE
            && let Some(eldest) = self.eldest
        {
            return (DeferredSlot::Eldest, thread.active_count_hash(eldest.hash));
        }
        let mut best_slot = 0;
        let mut min_cnt = u8::MAX;
        for (k, &hash) in self.hashes[..self.len as usize].iter().enumerate() {
            let cnt = thread.active_count_hash(hash);
            if cnt < min_cnt {
                min_cnt = cnt;
                best_slot = k;
                if cnt == 0 {
                    break;
                }
            }
        }
        (DeferredSlot::Sibling(best_slot), min_cnt)
    }

    #[inline(always)]
    fn take<NT: NodeType>(&mut self, slot: DeferredSlot) -> DeferredEntry {
        match slot {
            DeferredSlot::Eldest if NT::PV_NODE => {
                let eldest = self.eldest.take().expect("pending eldest");
                DeferredEntry {
                    move_idx: eldest.move_idx as usize,
                    hash: eldest.hash,
                    is_eldest: true,
                }
            }
            DeferredSlot::Eldest => unreachable!(),
            DeferredSlot::Sibling(slot) => {
                let move_idx = self.indices[slot] as usize;
                let hash = self.hashes[slot];
                self.len -= 1;
                let new_len = self.len as usize;
                self.indices.copy_within((slot + 1)..=new_len, slot);
                self.hashes.copy_within((slot + 1)..=new_len, slot);
                DeferredEntry {
                    move_idx,
                    hash,
                    is_eldest: false,
                }
            }
        }
    }
}

/// Bounded wait for a leaf that another thread is searching.
struct LeafWaiter {
    spins: u32,
    start: Option<Instant>,
}

impl LeafWaiter {
    #[inline(always)]
    fn new() -> Self {
        Self {
            spins: 0,
            start: None,
        }
    }

    #[inline(always)]
    fn should_poll(&mut self) -> bool {
        self.spins += 1;
        self.spins.is_multiple_of(LEAF_WAIT_CHECK_INTERVAL)
    }

    #[inline(always)]
    fn is_expired(&mut self) -> bool {
        self.start.get_or_insert_with(Instant::now).elapsed() > LEAF_WAIT_LIMIT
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

/// Searches a sibling of a PV node against `guess` to fill the TT while
/// another thread searches the first child.
///
/// The score is discarded: the node searches the move again in its normal
/// order, so a wrong guess costs time but cannot change the result.
#[expect(clippy::too_many_arguments)]
#[inline(always)]
fn prefill_pv_sibling_tt<SS: SearchStrategy>(
    ctx: &mut SearchContext,
    next: &Board,
    mv: Move,
    child_depth: Depth,
    guess: Score,
    eldest_board: Board,
    eldest_hash: u64,
    eldest_alpha: Score,
    eldest_beta: Score,
    thread: &Arc<Thread>,
) -> Result<(), EarlyExit> {
    let saved_active = ctx.speculation_active;
    let saved_target = ctx.speculation_target;
    ctx.speculation_target = SpeculationTarget {
        eldest_board,
        eldest_hash,
        eldest_depth: child_depth,
        eldest_alpha,
        eldest_beta,
    };
    ctx.speculation_active = true;
    ctx.update(mv.sq, mv.flipped);
    let _ = search::<NonPV, SS>(ctx, next, child_depth, -(guess + 1), -guess, thread, true);
    ctx.undo();
    ctx.ancestors.clear_speculation_unwind();
    ctx.speculation_active = saved_active;
    ctx.speculation_target = saved_target;
    if thread.should_stop() {
        Err(EarlyExit::Stopped)
    } else {
        Ok(())
    }
}

#[inline(always)]
fn search_moves<NT: NodeType, SS: SearchStrategy>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    move_list: &mut MoveList,
    tt_move: Option<Square>,
    tt_pv: bool,
    thread: &Arc<Thread>,
) -> Result<NodeBest, EarlyExit> {
    let n_moves = move_list.count();
    let use_abdada = SS::IS_ENDGAME && frame.depth >= ctx.defer_depth && thread.is_parallel_pool();
    let all_node = !NT::PV_NODE && !frame.cut_node;
    let joined_contended = SS::IS_ENDGAME
        && !NT::PV_NODE
        && std::mem::replace(&mut ctx.defer_first_once, false)
        && all_node;
    let skip_features = SS::IS_ENDGAME
        && !ctx.selectivity.is_enabled()
        && frame.depth <= endgame::DEPTH_TO_NWS + 2
        && ctx.n_empties <= endgame::DEPTH_TO_NWS + 2;
    let defer_all_tt_move = use_abdada
        && all_node
        && frame.depth >= EndGameStrategy::MIN_ETC_DEPTH
        && frame.depth <= SPECULATIVE_DEFER_MAX_DEPTH;
    let mut best = NodeBest::new(alpha);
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
        let claim_result = if use_abdada {
            if n_moves > 1 && defer_all_tt_move {
                match thread.claim_fresh_hash(next.hash()) {
                    FreshClaim::Acquired(claim) => Some(EldestClaim::Claimed(claim, false)),
                    FreshClaim::Busy => None,
                }
            } else {
                Some(wait_and_claim_eldest::<NT>(
                    ctx,
                    frame,
                    &next,
                    next.hash(),
                    alpha,
                    thread,
                )?)
            }
        } else {
            Some(EldestClaim::Claimed(Claim::untracked(), false))
        };

        if let Some(eldest_claim) = claim_result {
            move_count = 1;
            let score = match eldest_claim {
                EldestClaim::Cutoff(score) => score,
                EldestClaim::Claimed(_claim, contended) => {
                    let split_contended = SS::IS_ENDGAME && frame.cut_node && contended;
                    let saved_defer = ctx.defer_depth;
                    let saved_defer_first = ctx.defer_first_once;
                    if split_contended {
                        ctx.defer_depth = frame.depth - 1;
                        ctx.defer_first_once = true;
                    }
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
                    if split_contended {
                        ctx.defer_depth = saved_defer;
                        ctx.defer_first_once = saved_defer_first;
                    }
                    check_child_exit::<SS>(ctx, thread)?;
                    score
                }
            };

            if best
                .record::<NT>(ctx, sq, score, frame.beta, false)
                .is_break()
            {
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
        && frame.depth >= 20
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
    let pv_eldest_cap = if frame.depth <= PV_SINGLE_ELDEST_MAX_DEPTH {
        1u8
    } else if frame.depth <= PV_HALF_ELDEST_MAX_DEPTH {
        (thread.pool_size() / 2).clamp(2, u8::MAX as usize) as u8
    } else {
        (thread.pool_size() * 3 / 4).clamp(2, u8::MAX as usize) as u8
    };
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
        if lazy_order {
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
        }
        let mv = move_list[idx];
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
                && let FreshClaim::Acquired(claim) = thread.claim_fresh_hash(next_hash)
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
                (thread.enter_hash(next_hash), false)
            } else if can_defer {
                let next_hash = next.hash();
                match thread.claim_fresh_hash(next_hash) {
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
                    thread,
                )? {
                    EldestClaim::Cutoff(score) => {
                        move_count += 1;
                        if best
                            .record::<NT>(ctx, mv.sq, score, frame.beta, move_count == 1)
                            .is_break()
                        {
                            return Ok(best);
                        }
                        continue;
                    }
                    EldestClaim::Claimed(claim, contended) => (claim, contended),
                }
            }
        } else {
            (Claim::untracked(), false)
        };

        move_count += 1;
        let split_contended = SS::IS_ENDGAME && !NT::PV_NODE && frame.cut_node && contended_eldest;
        let saved_defer = ctx.defer_depth;
        let saved_defer_first = ctx.defer_first_once;
        if split_contended {
            ctx.defer_depth = frame.depth - 1;
            ctx.defer_first_once = true;
        }
        ctx.update_for_child(mv.sq, mv.flipped, skip_features);

        let mut score = -Score::INF;

        if !NT::PV_NODE || move_count > 1 {
            let reduction = compute_lmr_reduction::<NT, SS>(
                ctx.selectivity,
                frame.depth,
                move_count,
                n_moves,
                frame.cut_node,
                tt_pv,
                mv.value,
                best.alpha,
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
        if split_contended {
            ctx.defer_depth = saved_defer;
            ctx.defer_first_once = saved_defer_first;
        }

        check_child_exit::<SS>(ctx, thread)?;
        if best
            .record::<NT>(ctx, mv.sq, score, frame.beta, move_count == 1)
            .is_break()
        {
            return Ok(best);
        }
    }

    if SS::IS_ENDGAME && !deferred.is_empty::<NT>() {
        search_deferred_moves::<NT, SS>(ctx, frame, move_list, &mut deferred, &mut best, thread)?;
    }

    Ok(best)
}

/// Maximum legal moves at `depth == ctx.leaf_depth + 1` (at most `DEPTH_TO_NWS + 1` empties).
const MAX_PRE_LEAF_MOVES: usize = endgame::DEPTH_TO_NWS as usize + 1;

#[derive(Clone, Copy)]
struct PreLeafChild {
    next: Board,
    hash: u64,
    sq: Square,
}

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

/// Exact NonPV endgame search at `depth == ctx.leaf_depth + 1`.
///
/// Fuses child generation, TT prefetching, endgame-cache ETC, and leaf
/// dispatch so each child board and hash is computed once instead of up to
/// three times, while skipping pattern-feature updates and full sorting.
#[expect(clippy::too_many_arguments)]
#[inline(never)]
fn search_exact_pre_leaf(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    move_list: &MoveList,
    tt_move: Option<Square>,
    tt_slot: TTSlot<'_>,
    tt_pv: bool,
    thread: &Arc<Thread>,
) -> Score {
    debug_assert_eq!(frame.depth, ctx.leaf_depth + 1);
    debug_assert_eq!(frame.beta.value(), alpha.value() + 1);
    debug_assert!(!ctx.selectivity.is_enabled());
    const _: () = assert!(endgame::DEPTH_TO_NWS + 1 < endgame::ANCESTOR_MIN_DEPTH);

    let n_moves = move_list.count();
    debug_assert!(n_moves <= MAX_PRE_LEAF_MOVES);

    ctx.stats.increment_etc_attempt();
    let child_alpha = (-frame.beta).to_disc_diff();
    let caches = thread.endgame_caches();
    let mut children: [MaybeUninit<PreLeafChild>; MAX_PRE_LEAF_MOVES] =
        [const { MaybeUninit::uninit() }; MAX_PRE_LEAF_MOVES];
    let mut tt_idx: Option<usize> = None;

    for (idx, mv) in move_list.iter().enumerate() {
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        let hash = next.hash();
        ctx.tt.prefetch(hash);
        if let Some(child_score) = caches.fail_low_score_with_hash(&next, hash, child_alpha) {
            let score = Score::from_disc_diff(-child_score);
            ctx.tt.store(
                tt_slot,
                frame.board,
                score,
                Bound::Lower,
                frame.depth,
                Some(mv.sq),
                endgame::EndGameCaches::SELECTIVITY,
                true,
                tt_pv,
            );
            ctx.stats.increment_etc_cut();
            return score;
        }
        if Some(mv.sq) == tt_move {
            tt_idx = Some(idx);
        }
        children[idx].write(PreLeafChild {
            next,
            hash,
            sq: mv.sq,
        });
    }

    let best = match search_pre_leaf_children(ctx, frame, alpha, &children, n_moves, tt_idx, thread)
    {
        Ok(best) => best,
        Err(exit) => return exit_early(ctx, None, exit),
    };

    let bound = Bound::classify::<NonPV>(best.score, alpha, frame.beta);
    let store_selectivity =
        EndGameStrategy::result_selectivity::<NonPV>(frame.depth, ctx.selectivity);
    ctx.tt.store(
        tt_slot,
        frame.board,
        best.score,
        bound,
        frame.depth,
        best.best_move,
        store_selectivity,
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
    children: &[MaybeUninit<PreLeafChild>; MAX_PRE_LEAF_MOVES],
    n_moves: usize,
    tt_idx: Option<usize>,
    thread: &Arc<Thread>,
) -> Result<NodeBest, EarlyExit> {
    let child_depth = ctx.leaf_depth;
    let use_abdada = frame.depth >= ctx.defer_depth && thread.is_parallel_pool();
    let mut best = NodeBest::new(alpha);
    let mut searched_idx: Option<usize> = None;

    if n_moves == 1 || tt_idx.is_some() {
        let idx = tt_idx.unwrap_or(0);
        // SAFETY: `0..n_moves` are initialized by `search_exact_pre_leaf`.
        let child = unsafe { children[idx].assume_init() };
        searched_idx = Some(idx);

        let score = match if use_abdada {
            wait_and_claim_eldest::<NonPV>(ctx, frame, &child.next, child.hash, alpha, thread)?
        } else {
            EldestClaim::Claimed(Claim::untracked(), false)
        } {
            EldestClaim::Cutoff(score) => score,
            EldestClaim::Claimed(_claim, _) => {
                ctx.update_without_features();
                let score = -EndGameStrategy::shallow_search_leaf(
                    ctx,
                    &child.next,
                    child.hash,
                    child_depth,
                    -(alpha + 1),
                    -alpha,
                    None,
                    thread,
                );
                ctx.undo();
                check_child_exit::<EndGameStrategy>(ctx, thread)?;
                score
            }
        };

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
        let _claim = if use_abdada {
            match thread.claim_fresh_hash(child.hash) {
                FreshClaim::Acquired(claim) => claim,
                FreshClaim::Busy => {
                    let mut deferred = DeferredMoves::new();
                    deferred.push_sibling(0, child.hash);
                    let entry = wait_for_deferred_move::<NonPV>(ctx, frame, &mut deferred, thread)?;
                    if let Some(tt_data) = ctx.tt.lookup(&child.next, entry.hash)
                        && tt_data.can_cut(-best.alpha, child_depth, ctx.selectivity, true)
                    {
                        ctx.increment_nodes();
                        ctx.stats.increment_tt_hit();
                        let _ = best.record::<NonPV>(
                            ctx,
                            child.sq,
                            -tt_data.score(),
                            frame.beta,
                            false,
                        );
                        return Ok(best);
                    }
                    thread.enter_hash(entry.hash)
                }
            }
        } else {
            Claim::untracked()
        };
        ctx.update_without_features();
        let score = -EndGameStrategy::shallow_search_leaf(
            ctx,
            &child.next,
            child.hash,
            child_depth,
            -(alpha + 1),
            -alpha,
            None,
            thread,
        );
        ctx.undo();

        check_child_exit::<EndGameStrategy>(ctx, thread)?;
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
    thread: &Arc<Thread>,
) -> Result<(), EarlyExit> {
    let child_depth = ctx.leaf_depth;
    if !use_abdada {
        for from in 0..len {
            let mv = take_best_pre_leaf(buf, from, len);
            ctx.update_without_features();
            let score = -EndGameStrategy::shallow_search_leaf(
                ctx,
                &mv.next,
                mv.hash,
                child_depth,
                -(alpha + 1),
                -alpha,
                Some(mv.next_moves),
                thread,
            );
            ctx.undo();

            check_child_exit::<EndGameStrategy>(ctx, thread)?;
            if best
                .record::<NonPV>(ctx, mv.sq, score, frame.beta, false)
                .is_break()
            {
                return Ok(());
            }
        }
        return Ok(());
    }

    let all_node = !frame.cut_node;
    let cut_speculation = frame.cut_node
        && ctx.selectivity.is_enabled()
        && frame.depth <= SELECTIVE_CUT_DEFER_MAX_DEPTH;
    let mut deferred = DeferredMoves::new();
    let mut deferred_moves: [MaybeUninit<PreLeafMove>; MAX_PRE_LEAF_MOVES] =
        [const { MaybeUninit::uninit() }; MAX_PRE_LEAF_MOVES];
    let mut deferred_count = 0usize;

    for from in 0..len {
        let mv = take_best_pre_leaf(buf, from, len);
        let can_defer = searched_tt || from > 0 || all_node || cut_speculation;
        let _claim = if can_defer {
            match thread.claim_fresh_hash(mv.hash) {
                FreshClaim::Acquired(claim) => claim,
                FreshClaim::Busy => {
                    deferred_moves[deferred_count].write(mv);
                    deferred.push_sibling(deferred_count, mv.hash);
                    deferred_count += 1;
                    continue;
                }
            }
        } else {
            match wait_and_claim_eldest::<NonPV>(ctx, frame, &mv.next, mv.hash, alpha, thread)? {
                EldestClaim::Cutoff(score) => {
                    if best
                        .record::<NonPV>(ctx, mv.sq, score, frame.beta, false)
                        .is_break()
                    {
                        return Ok(());
                    }
                    continue;
                }
                EldestClaim::Claimed(claim, _) => claim,
            }
        };

        ctx.update_without_features();
        let score = -EndGameStrategy::shallow_search_leaf(
            ctx,
            &mv.next,
            mv.hash,
            child_depth,
            -(alpha + 1),
            -alpha,
            Some(mv.next_moves),
            thread,
        );
        ctx.undo();

        check_child_exit::<EndGameStrategy>(ctx, thread)?;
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
        while !deferred.is_empty::<NonPV>() {
            let entry = wait_for_deferred_move::<NonPV>(ctx, frame, &mut deferred, thread)?;
            // SAFETY: `entry.move_idx < deferred_count`, initialized above.
            let mv = unsafe { deferred_moves[entry.move_idx].assume_init() };
            let score = if let Some(tt_data) = ctx.tt.lookup(&mv.next, entry.hash)
                && tt_data.can_cut(-best.alpha, child_depth, ctx.selectivity, true)
            {
                ctx.increment_nodes();
                ctx.stats.increment_tt_hit();
                -tt_data.score()
            } else {
                let _claim = thread.enter_hash(entry.hash);
                ctx.update_without_features();
                let score = -EndGameStrategy::shallow_search_leaf(
                    ctx,
                    &mv.next,
                    entry.hash,
                    child_depth,
                    -(best.alpha + 1),
                    -best.alpha,
                    Some(mv.next_moves),
                    thread,
                );
                ctx.undo();
                check_child_exit::<EndGameStrategy>(ctx, thread)?;
                score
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

/// Selective NonPV endgame move loop at `depth == ctx.leaf_depth + 1`.
#[inline(never)]
fn search_pre_leaf_moves(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    alpha: Score,
    move_list: &MoveList,
    tt_move: Option<Square>,
    thread: &Arc<Thread>,
) -> Result<NodeBest, EarlyExit> {
    debug_assert_eq!(frame.depth, ctx.leaf_depth + 1);
    debug_assert_eq!(frame.beta.value(), alpha.value() + 1);

    let n_moves = move_list.count();
    debug_assert!(n_moves <= MAX_PRE_LEAF_MOVES);
    let mut children: [MaybeUninit<PreLeafChild>; MAX_PRE_LEAF_MOVES] =
        [const { MaybeUninit::uninit() }; MAX_PRE_LEAF_MOVES];
    let mut tt_idx: Option<usize> = None;
    for (idx, mv) in move_list.iter().enumerate() {
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        let hash = next.hash();
        if Some(mv.sq) == tt_move {
            tt_idx = Some(idx);
        }
        children[idx].write(PreLeafChild {
            next,
            hash,
            sq: mv.sq,
        });
    }
    search_pre_leaf_children(ctx, frame, alpha, &children, n_moves, tt_idx, thread)
}

/// Returns the score of a TT entry for the node itself that cuts it, stored
/// by another thread since the node probed.
#[inline(always)]
fn parent_tt_cutoff<NT: NodeType>(ctx: &mut SearchContext, frame: NodeFrame<'_>) -> Option<Score> {
    if !NT::PV_NODE
        && let Some(tt_data) = ctx.tt.lookup(frame.board, frame.tt_key)
        && tt_data.can_cut(frame.beta, frame.depth, ctx.selectivity, true)
    {
        ctx.stats.increment_tt_hit();
        Some(tt_data.score())
    } else {
        None
    }
}

/// Takes the next deferred move, waiting a bounded time first when it is a
/// leaf that another thread is searching.
fn wait_for_deferred_move<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    deferred: &mut DeferredMoves,
    thread: &Thread,
) -> Result<DeferredEntry, EarlyExit> {
    let child_depth = frame.depth - 1;
    let mut waiter = LeafWaiter::new();
    loop {
        let (slot, active) = deferred.select_next::<NT>(thread);
        if active == 0
            || child_depth >= ctx.defer_depth
            || (!NT::PV_NODE && frame.cut_node && child_depth > ctx.leaf_depth)
        {
            return Ok(deferred.take::<NT>(slot));
        }
        if waiter.should_poll() {
            if thread.should_stop() {
                return Err(EarlyExit::Stopped);
            }
            if let Some(score) = parent_tt_cutoff::<NT>(ctx, frame) {
                return Err(EarlyExit::ParentCutoff(score));
            }
            if waiter.is_expired() {
                return Ok(deferred.take::<NT>(slot));
            }
        }
        std::hint::spin_loop();
    }
}

/// Populates `ctx.stack` at `ply` by following TT best moves from `start`.
#[cold]
#[inline(never)]
fn populate_pv_from_tt(ctx: &mut SearchContext, start: &Board, ply: usize) {
    if ply >= crate::constants::MAX_PLY {
        return;
    }
    let mut pv = [None; crate::constants::MAX_PLY];
    let mut board = *start;
    let mut len = 0usize;
    while len < crate::constants::MAX_PLY - 1 {
        let Some(tt_data) = ctx.tt.lookup(&board, board.hash()) else {
            break;
        };
        let Some(sq) = tt_data.best_move() else {
            break;
        };
        if !board.is_legal_move(sq) {
            break;
        }
        pv[len] = Some(sq);
        len += 1;
        board = board.make_move(sq);
        if !board.has_legal_moves() {
            let switched = board.switch_players();
            if switched.has_legal_moves() {
                board = switched;
            } else {
                break;
            }
        }
    }
    ctx.stack.set_pv(ply, &pv);
}

/// Searches a deferred move, or takes its score from the TT entry another
/// thread has stored in the meantime.
#[inline(always)]
fn search_deferred_move<NT: NodeType, SS: SearchStrategy>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    mv: Move,
    entry: DeferredEntry,
    alpha: Score,
    thread: &Arc<Thread>,
) -> Result<Score, EarlyExit> {
    let child_depth = frame.depth - 1;
    let is_eldest = NT::PV_NODE && entry.is_eldest;
    let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);

    if let Some(tt_data) = ctx.tt.lookup(&next, entry.hash)
        && tt_data.can_cut(-alpha, child_depth, ctx.selectivity, true)
    {
        let child_score = -tt_data.score();
        if NT::PV_NODE && child_score > alpha {
            if child_score >= frame.beta || tt_data.bound() == Bound::Exact {
                populate_pv_from_tt(ctx, &next, ctx.ply() + 1);
                ctx.increment_nodes();
                ctx.stats.increment_tt_hit();
                return Ok(child_score);
            }
            ctx.update(mv.sq, mv.flipped);
            let pv_score =
                -search::<PV, SS>(ctx, &next, child_depth, -frame.beta, -alpha, thread, false);
            ctx.undo();
            check_child_exit::<SS>(ctx, thread)?;
            return Ok(pv_score);
        }
        ctx.increment_nodes();
        ctx.stats.increment_tt_hit();
        return Ok(child_score);
    }

    let split_contended = SS::IS_ENDGAME
        && !NT::PV_NODE
        && frame.cut_node
        && child_depth < ctx.defer_depth
        && child_depth > ctx.leaf_depth
        && thread.active_count_hash(entry.hash) != 0;
    let saved_defer = ctx.defer_depth;
    let saved_defer_first = ctx.defer_first_once;
    if split_contended {
        ctx.defer_depth = child_depth;
        ctx.defer_first_once = true;
    }

    let mut claim = thread.enter_hash(entry.hash);
    let skip_features = SS::IS_ENDGAME
        && !ctx.selectivity.is_enabled()
        && frame.depth <= endgame::DEPTH_TO_NWS + 2
        && ctx.n_empties <= endgame::DEPTH_TO_NWS + 2;
    ctx.update_for_child(mv.sq, mv.flipped, skip_features);

    let mut score = -Score::INF;
    if !is_eldest {
        score = -search::<NonPV, SS>(
            ctx,
            &next,
            child_depth,
            -(alpha + 1),
            -alpha,
            thread,
            !frame.cut_node,
        );
    }

    if NT::PV_NODE && (is_eldest || score > alpha) {
        if !is_eldest {
            claim.release();
        }
        score = -search::<PV, SS>(ctx, &next, child_depth, -frame.beta, -alpha, thread, false);
    }

    drop(claim);
    ctx.undo();
    if split_contended {
        ctx.defer_depth = saved_defer;
        ctx.defer_first_once = saved_defer_first;
    }

    check_child_exit::<SS>(ctx, thread)?;
    Ok(score)
}

/// Searches the moves the node deferred, least contended first.
fn search_deferred_moves<NT: NodeType, SS: SearchStrategy>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &MoveList,
    deferred: &mut DeferredMoves,
    best: &mut NodeBest,
    thread: &Arc<Thread>,
) -> Result<(), EarlyExit> {
    if let Some(score) = parent_tt_cutoff::<NT>(ctx, frame) {
        return Err(EarlyExit::ParentCutoff(score));
    }

    while !deferred.is_empty::<NT>() {
        let entry = wait_for_deferred_move::<NT>(ctx, frame, deferred, thread)?;
        let mv = move_list[entry.move_idx];
        let score = search_deferred_move::<NT, SS>(ctx, frame, mv, entry, best.alpha, thread)?;

        if best
            .record::<NT>(ctx, mv.sq, score, frame.beta, entry.is_eldest)
            .is_break()
        {
            break;
        }
    }

    Ok(())
}

/// Returns the only even disc score strictly inside `(alpha, beta)`, or
/// `None` when the window is wider than two discs or holds none.
///
/// A final score is even, so an exact score inside such a window can only be
/// this one.
fn unique_even_disc_score(alpha: Score, beta: Score) -> Option<Score> {
    const EVEN_DISC_STEP: i32 = Score::from_disc_diff(DiscScore::new(2)).value();
    if i64::from(beta.value()) - i64::from(alpha.value()) > i64::from(EVEN_DISC_STEP) {
        return None;
    }
    let guess = (beta.value() - 1).div_euclid(EVEN_DISC_STEP) * EVEN_DISC_STEP;
    (guess > alpha.value()).then(|| Score::from_raw(guess))
}

enum EldestClaim<'a> {
    Claimed(Claim<'a>, bool),
    Cutoff(Score),
}

#[cold]
#[inline(never)]
fn wait_eldest_slow<'a, NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    next: &Board,
    child_hash: u64,
    alpha: Score,
    thread: &'a Thread,
) -> Result<EldestClaim<'a>, EarlyExit> {
    let mut waiter = LeafWaiter::new();
    while thread.active_count_hash(child_hash) != 0 {
        if waiter.should_poll() {
            if thread.should_stop() {
                return Err(EarlyExit::Stopped);
            }
            if let Some(score) = parent_tt_cutoff::<NT>(ctx, frame) {
                return Err(EarlyExit::ParentCutoff(score));
            }
            if waiter.is_expired() {
                break;
            }
        }
        std::hint::spin_loop();
    }
    if let Some(score) = parent_tt_cutoff::<NT>(ctx, frame) {
        return Err(EarlyExit::ParentCutoff(score));
    }
    if !NT::PV_NODE
        && let Some(tt_data) = ctx.tt.lookup(next, child_hash)
        && tt_data.can_cut(-alpha, frame.depth - 1, ctx.selectivity, true)
    {
        ctx.increment_nodes();
        ctx.stats.increment_tt_hit();
        return Ok(EldestClaim::Cutoff(-tt_data.score()));
    }
    let claim = match thread.claim_fresh_hash(child_hash) {
        FreshClaim::Acquired(claim) => claim,
        FreshClaim::Busy => thread.enter_hash(child_hash),
    };
    Ok(EldestClaim::Claimed(claim, false))
}

/// Claims a first child that the node cannot defer.
///
/// At `depth == ctx.leaf_depth + 1`, where the child is a null-window leaf,
/// it first waits a bounded time for a thread already searching the child,
/// checking the parent and child TT entries once the wait ends. At higher
/// `defer_depth` boundaries, it enters immediately and reports whether the
/// child was already active so All-node children can split. Deeper nodes join
/// at once, and only those at [`DEEP_ELDEST_CLAIM_DEPTH`] and above advertise.
#[inline(always)]
fn wait_and_claim_eldest<'a, NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    next: &Board,
    child_hash: u64,
    alpha: Score,
    thread: &'a Thread,
) -> Result<EldestClaim<'a>, EarlyExit> {
    if frame.depth <= ctx.leaf_depth + 1 {
        if thread.active_count_hash(child_hash) != 0 {
            return wait_eldest_slow::<NT>(ctx, frame, next, child_hash, alpha, thread);
        }
        let claim = match thread.claim_fresh_hash(child_hash) {
            FreshClaim::Acquired(claim) => claim,
            FreshClaim::Busy => thread.enter_hash(child_hash),
        };
        Ok(EldestClaim::Claimed(claim, false))
    } else if frame.depth <= ctx.defer_depth {
        let contended = thread.active_count_hash(child_hash) != 0;
        Ok(EldestClaim::Claimed(
            thread.enter_hash(child_hash),
            contended,
        ))
    } else if frame.depth >= DEEP_ELDEST_CLAIM_DEPTH {
        Ok(EldestClaim::Claimed(thread.enter_hash(child_hash), false))
    } else {
        Ok(EldestClaim::Claimed(Claim::untracked(), false))
    }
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
) -> Option<Score> {
    let etc_depth = frame.depth - 1;

    if SS::IS_ENDGAME {
        let n_moves = move_list.count();
        debug_assert!(n_moves <= LegalMoves::MAX_COUNT);
        let mut children: [MaybeUninit<PreLeafChild>; LegalMoves::MAX_COUNT] =
            [const { MaybeUninit::uninit() }; LegalMoves::MAX_COUNT];
        for (idx, mv) in move_list.iter().enumerate() {
            let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
            let hash = next.hash();
            ctx.tt.prefetch(hash);
            children[idx].write(PreLeafChild {
                next,
                hash,
                sq: mv.sq,
            });
        }

        for slot in &children[..n_moves] {
            // SAFETY: `0..n_moves` were initialized in the loop above.
            let child = unsafe { slot.assume_init() };
            ctx.increment_nodes();

            if let Some(etc_tt_data) = ctx.tt.lookup(&child.next, child.hash)
                && etc_tt_data.is_endgame()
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
                        true,
                        tt_pv,
                    );
                    return Some(score);
                }
            }
        }
        return None;
    }

    for mv in move_list.iter() {
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        ctx.increment_nodes();

        let etc_tt_key = next.hash();
        if let Some(etc_tt_data) = ctx.tt.lookup(&next, etc_tt_key)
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
                    Some(mv.sq),
                    ctx.selectivity,
                    false,
                    tt_pv,
                );
                return Some(score);
            }
        }
    }
    None
}

fn endgame_cache_cutoff(
    tt: &TranspositionTable,
    frame: NodeFrame<'_>,
    move_list: &MoveList,
    tt_slot: TTSlot<'_>,
    tt_pv: bool,
    caches: &endgame::EndGameCaches,
) -> Option<Score> {
    let child_alpha = (-frame.beta).to_disc_diff();

    for mv in move_list.iter() {
        let next = frame.board.make_move_with_flipped(mv.flipped, mv.sq);
        let hash = next.hash();
        tt.prefetch(hash);
        if let Some(child_score) = caches.fail_low_score_with_hash(&next, hash, child_alpha) {
            let score = Score::from_disc_diff(-child_score);
            tt.store(
                tt_slot,
                frame.board,
                score,
                Bound::Lower,
                frame.depth,
                Some(mv.sq),
                endgame::EndGameCaches::SELECTIVITY,
                true,
                tt_pv,
            );
            return Some(score);
        }
    }
    None
}

/// Minimum depth to enable Late Move Reductions.
pub const LMR_MIN_DEPTH: Depth = 5;

/// Fraction bits of the fixed-point reduction curve (1/256 ply).
const LMR_FRAC_BITS: u32 = 8;

/// `round(ln(x) * 256)` for `x` in `0..=60`, indexed by depth or move count.
///
/// Entries 0..=2 are never read: callers gate on `depth >= LMR_MIN_DEPTH` and
/// `move_count >= 3`.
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

/// Divisor of `ln(depth) * ln(move_count)`, in 1/256 ply.
///
/// Both logarithms carry a 256x scale, so the product is `65536 *
/// ln(depth) * ln(move_count)`; dividing by `256 * 2.0` leaves
/// `ln(depth) * ln(move_count) / 2.0` in 1/256 ply.
const LMR_LOG_DIV: i32 = 512;

/// Right shift turning an ordering-estimate shortfall against alpha into
/// 1/256 ply: two discs of shortfall are worth one extra ply.
const LMR_MARGIN_SHIFT: u32 = 1;

/// Reduction credit for a move whose ordering estimate already reaches alpha,
/// in 1/256 ply.
const LMR_MARGIN_MIN: i32 = -(1 << LMR_FRAC_BITS);

/// Reduction penalty ceiling for a move far below alpha, in 1/256 ply.
const LMR_MARGIN_MAX: i32 = 1 << LMR_FRAC_BITS;

/// Reduction given back at nodes that have been on a principal variation,
/// in 1/256 ply.
const LMR_TT_PV_CREDIT: i32 = 1 << LMR_FRAC_BITS;

/// Reduction beyond which All nodes give one ply back, in whole plies.
const LMR_ALLNODE_KEEP: i32 = 2;

/// Computes the LMR depth reduction for late moves.
///
/// Disabled for endgame search, PV nodes, and ProbCut verification search
/// (selectivity disabled).
///
/// `move_value` must be a search estimate of the move on the same scale as
/// `alpha`. Midgame move ordering provides one at and above
/// [`LMR_MIN_DEPTH`], which is where the gate below admits moves: the shallow
/// search score minus penalties for the opponent's mobility and potential
/// mobility. Below it ordering falls back to unscaled heuristics.
#[expect(clippy::too_many_arguments)]
#[inline(always)]
fn compute_lmr_reduction<NT: NodeType, SS: SearchStrategy>(
    selectivity: Selectivity,
    depth: Depth,
    move_count: usize,
    n_moves: usize,
    cut_node: bool,
    tt_pv: bool,
    move_value: i32,
    alpha: Score,
) -> Depth {
    if SS::IS_ENDGAME
        || NT::PV_NODE
        || !selectivity.is_enabled()
        || depth < LMR_MIN_DEPTH
        || move_count <= 2
        || n_moves < 4
    {
        return 0;
    }

    let shortfall = alpha.value() - move_value;
    let margin = (shortfall >> LMR_MARGIN_SHIFT).clamp(LMR_MARGIN_MIN, LMR_MARGIN_MAX);

    let tt_pv_credit = if tt_pv { LMR_TT_PV_CREDIT } else { 0 };
    let mut reduction = (lmr_curve(depth, move_count) + margin - tt_pv_credit) >> LMR_FRAC_BITS;
    if !cut_node && reduction > LMR_ALLNODE_KEEP {
        reduction -= 1;
    }

    let max_reduction = lmr_max_reduction(depth);
    reduction.max(0).min(max_reduction as i32) as Depth
}

/// Evaluates the reduction curve `LMR_OFFSET + ln(depth) * ln(move_count) / 2.0`
/// in 1/256 ply.
#[inline(always)]
fn lmr_curve(depth: Depth, move_count: usize) -> i32 {
    const LAST: usize = LMR_LOG.len() - 1;
    let log_depth = LMR_LOG[(depth as usize).min(LAST)] as i32;
    let log_move_count = LMR_LOG[move_count.min(LAST)] as i32;

    LMR_OFFSET + log_depth * log_move_count / LMR_LOG_DIV
}

#[inline(always)]
fn lmr_max_reduction(depth: Depth) -> Depth {
    (depth / 3).max(1).min(depth - 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probcut::Selectivity;
    use crate::search::node_type::{NonPV, PV};
    use crate::search::strategy::MidGameStrategy;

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
        let mut ctx = SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
        let parent = tt.probe(&board, board.hash()).slot();
        let frame = NodeFrame {
            board: &board,
            tt_key: board.hash(),
            depth,
            beta: Score::from_raw(-1),
            cut_node: false,
        };
        let score = enhanced_transposition_cutoff::<MidGameStrategy>(
            &mut ctx,
            frame,
            &moves,
            Score::from_raw(-2),
            parent,
            false,
        );
        assert_eq!(score, Some(Score::from_raw(-1)));
        let stored = tt.lookup(&board, board.hash()).unwrap();
        assert_eq!(stored.bound(), Bound::Lower);
        assert_eq!(Some(stored.score()), score);
        assert_eq!(stored.best_move(), Some(moves[2].sq));
    }

    /// Reduction for a move whose ordering estimate sits exactly on alpha, so
    /// the ordering-margin term contributes nothing.
    fn at_alpha<NT: NodeType, SS: SearchStrategy>(
        selectivity: Selectivity,
        depth: Depth,
        move_count: usize,
        n_moves: usize,
        cut_node: bool,
    ) -> Depth {
        compute_lmr_reduction::<NT, SS>(
            selectivity,
            depth,
            move_count,
            n_moves,
            cut_node,
            false,
            Score::ZERO.value(),
            Score::ZERO,
        )
    }

    #[test]
    fn no_reduction_below_the_gating_thresholds() {
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(
                Selectivity::Level1,
                LMR_MIN_DEPTH - 1,
                10,
                10,
                true
            ),
            0
        );
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 2, 10, true),
            0
        );
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 6, 3, true),
            0
        );
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::None, 8, 6, 10, true),
            0
        );
    }

    #[test]
    fn midgame_lmr_reduces_at_minimum_depth() {
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level1, 5, 3, 4, true),
            1
        );
    }

    #[test]
    fn curve_grows_monotonically_in_depth_and_move_count() {
        assert_eq!(lmr_curve(LMR_MIN_DEPTH, 3) >> LMR_FRAC_BITS, 1);
        assert_eq!(lmr_curve(8, 6) >> LMR_FRAC_BITS, 2);
        assert_eq!(lmr_curve(16, 11) >> LMR_FRAC_BITS, 3);
        assert_eq!(lmr_curve(24, 21) >> LMR_FRAC_BITS, 5);

        for depth in LMR_MIN_DEPTH..=60 {
            for move_count in 3..34 {
                let curve = lmr_curve(depth, move_count);
                assert!(curve <= lmr_curve(depth + 1, move_count));
                assert!(curve <= lmr_curve(depth, move_count + 1));
            }
        }
    }

    #[test]
    fn ordering_margin_shifts_the_reduction_around_alpha() {
        let margin_reduction = |shortfall_discs: i32| {
            compute_lmr_reduction::<NonPV, MidGameStrategy>(
                Selectivity::Level1,
                16,
                6,
                20,
                true,
                false,
                Score::from_disc_diff(DiscScore::new(-shortfall_discs)).value(),
                Score::ZERO,
            )
        };

        assert_eq!(margin_reduction(0), 2);
        // A move whose estimate beats alpha earns back at most one ply.
        assert_eq!(margin_reduction(-2), 1);
        assert_eq!(margin_reduction(-40), 1);
        // A move below alpha pays at most one extra ply.
        assert_eq!(margin_reduction(2), 3);
        assert_eq!(margin_reduction(4), 3);
        assert_eq!(margin_reduction(40), 3);
    }

    #[test]
    fn all_nodes_reduce_less_aggressively_while_enabled_selectivity_levels_share_schedule() {
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level1, 8, 6, 10, true),
            2
        );
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level1, 16, 12, 20, true),
            3
        );
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level1, 16, 12, 20, false),
            2
        );
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level2, 16, 12, 20, true),
            3
        );
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level3, 16, 12, 20, true),
            3
        );
    }

    #[test]
    fn pv_nodes_are_never_reduced() {
        assert_eq!(
            at_alpha::<PV, MidGameStrategy>(Selectivity::Level1, 8, 6, 10, false),
            0
        );
        assert_eq!(
            at_alpha::<PV, MidGameStrategy>(Selectivity::Level1, 15, 16, 20, false),
            0
        );
    }

    #[test]
    fn endgame_nodes_are_never_reduced() {
        assert_eq!(
            at_alpha::<NonPV, EndGameStrategy>(Selectivity::Level1, 30, 16, 20, true),
            0
        );
    }

    #[test]
    fn reduction_is_capped_by_depth_and_node_type() {
        assert_eq!(
            at_alpha::<NonPV, MidGameStrategy>(Selectivity::Level1, LMR_MIN_DEPTH, 16, 20, true),
            1
        );
        assert_eq!(lmr_max_reduction(30), 10);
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
            .final_score();
        let h1_score = board
            .make_move(Square::H1)
            .make_move(Square::A1)
            .final_score();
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
        let mut ctx = SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
        let returned = search::<PV, EndGameStrategy>(
            &mut ctx,
            &board,
            2,
            a1_score - 2,
            a1_score - 1,
            pool.main(),
            false,
        );

        let stored = tt.lookup(&board, key).unwrap();
        assert_eq!(returned, a1_score);
        assert_eq!(stored.score(), returned);
        assert_eq!(stored.bound(), Bound::Lower);
        assert!(stored.can_cut(a1_score, 2, Selectivity::None, true));
        assert!(!stored.can_cut(a1_score + 1, 2, Selectivity::None, true));
    }

    fn exact_endgame_score(board: Board) -> Score {
        fn alphabeta(board: Board, mut alpha: Score, beta: Score) -> Score {
            let moves = board.legal_moves();
            if moves.is_empty() {
                let opponent = board.switch_players();
                return if opponent.has_legal_moves() {
                    -alphabeta(opponent, -beta, -alpha)
                } else {
                    board.solve(board.empty_count())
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
            let root_moves = RootMoves::new(&board);
            for (alpha, beta) in [
                (-Score::INF, Score::INF),
                (exact - 3, exact - 1),
                (exact - 2, exact),
                (exact - 1, exact + 1),
                (exact, exact + 2),
                (exact + 1, exact + 3),
            ] {
                let tt = TranspositionTable::new(0);
                let mut ctx =
                    SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
                let score = search::<PV, EndGameStrategy>(
                    &mut ctx,
                    &board,
                    board.empty_count(),
                    alpha,
                    beta,
                    pool.main(),
                    false,
                );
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
        let root_moves = RootMoves::new(&board);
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
                let mut ctx =
                    SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
                let beta = alpha + 1;
                let score = search::<NonPV, EndGameStrategy>(
                    &mut ctx,
                    &board,
                    depth,
                    alpha,
                    beta,
                    pool.main(),
                    false,
                );
                assert_fail_soft(score, alpha, beta, exact);
                let stored = tt.lookup(&board, key).unwrap();
                assert_eq!(stored.bound(), Bound::classify::<NonPV>(score, alpha, beta));
                assert_eq!(stored.score(), score);
                assert_eq!(stored.depth(), depth);
            }
        }
    }

    #[test]
    fn endgame_cache_cutoff_returns_only_proven_lower_bounds() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::transposition_table::TranspositionTable;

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
            let root_moves = RootMoves::new(&board);
            let key = board.hash();
            for alpha in [exact - 1, exact] {
                let beta = alpha + 1;
                let pool = ThreadPool::new(1);
                let search_tt = TranspositionTable::new(0);
                let mut ctx =
                    SearchContext::new(&board, Selectivity::None, &root_moves, &search_tt, &eval);
                search::<NonPV, EndGameStrategy>(
                    &mut ctx,
                    &board,
                    depth,
                    alpha,
                    beta,
                    pool.main(),
                    false,
                );

                let tt = TranspositionTable::new(0);
                let frame = NodeFrame {
                    board: &board,
                    tt_key: key,
                    depth,
                    beta,
                    cut_node: false,
                };
                let cutoff = endgame_cache_cutoff(
                    &tt,
                    frame,
                    &move_list,
                    tt.probe(&board, key).slot(),
                    false,
                    pool.main().endgame_caches(),
                );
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
        let exact = child.make_move(Square::A1).final_score();
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let pool = ThreadPool::new(1);

        for (alpha, beta, child_bound) in [
            (exact - 3, exact + 1, Bound::Exact),
            (exact, exact + 4, Bound::Lower),
            (exact - 4, exact, Bound::Upper),
        ] {
            let tt = TranspositionTable::new(0);
            let mut ctx = SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
            let side = ctx.side_to_move;
            let score =
                search::<PV, EndGameStrategy>(&mut ctx, &board, 1, alpha, beta, pool.main(), false);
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
        use crate::eval::Eval;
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
        let root_moves = RootMoves::new(&board);
        let stale_pv = [None; MAX_PLY];
        root_moves.update(Square::D3, Score::MAX, true, &stale_pv);
        root_moves.update(Square::B4, Score::ZERO, true, &stale_pv);

        let pool = ThreadPool::new(1);
        let mut ctx = SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
        let score = search::<Root, MidGameStrategy>(
            &mut ctx,
            &board,
            4,
            -Score::INF,
            Score::INF,
            pool.main(),
            false,
        );
        root_moves.sort_from_pv_idx();

        assert_eq!(score, Score::MAX);
        assert_eq!(root_moves.get(0).unwrap().sq, Square::B4);
        assert_eq!(root_moves.get(0).unwrap().score, Score::MAX);
        for i in 1..root_moves.count() {
            assert_eq!(root_moves.get(i).unwrap().score, -Score::INF);
        }
        assert!(
            root_moves
                .snapshot()
                .iter()
                .any(|rm| rm.sq == Square::D3 && rm.score == -Score::INF)
        );
    }

    #[test]
    fn unique_even_disc_score_is_the_only_even_score_inside_a_narrow_window() {
        let disc = |d: i32| Score::from_disc_diff(DiscScore::new(d));
        let raw = Score::from_raw;

        assert_eq!(unique_even_disc_score(disc(3), disc(5)), Some(disc(4)));
        assert_eq!(unique_even_disc_score(disc(-5), disc(-3)), Some(disc(-4)));
        assert_eq!(unique_even_disc_score(disc(-1), disc(1)), Some(disc(0)));
        assert_eq!(unique_even_disc_score(raw(3143), raw(3655)), Some(disc(14)));
        assert_eq!(
            unique_even_disc_score(raw(-3162), raw(-2650)),
            Some(disc(-12))
        );
        assert_eq!(unique_even_disc_score(raw(896), raw(1152)), Some(disc(4)));

        assert_eq!(unique_even_disc_score(disc(2), disc(4)), None);
        assert_eq!(unique_even_disc_score(disc(-4), disc(-2)), None);
        assert_eq!(unique_even_disc_score(disc(4), disc(5)), None);
        assert_eq!(unique_even_disc_score(disc(1), disc(5)), None);
        assert_eq!(unique_even_disc_score(-Score::INF, disc(1)), None);
        assert_eq!(unique_even_disc_score(-Score::INF, Score::INF), None);
    }

    #[test]
    fn deferred_moves_prioritizes_pending_eldest_then_least_loaded_in_order() {
        use crate::search::threading::ThreadPool;

        let pool = ThreadPool::new(2);
        let thread = pool.main();
        let h0 = 0x1001;
        let h1 = 0x2002;
        let h2 = 0x3003;
        let _c0 = thread.enter_hash(h0);
        let _c1a = thread.enter_hash(h1);
        let _c1b = thread.enter_hash(h1);
        let _c2 = thread.enter_hash(h2);

        let mut deferred = DeferredMoves::new();
        let dummy_board = Board::new();
        deferred.push_eldest(0, h0, dummy_board);
        deferred.push_sibling(2, h1);
        deferred.push_sibling(5, h2);
        assert_eq!(deferred.eldest_info::<PV>(), Some((dummy_board, h0)));
        assert_eq!(deferred.eldest_info::<NonPV>(), None);

        let (slot, cnt) = deferred.select_next::<PV>(thread);
        assert_eq!((slot, cnt), (DeferredSlot::Eldest, 1));
        let first = deferred.take::<PV>(slot);
        assert_eq!((first.move_idx, first.hash, first.is_eldest), (0, h0, true));
        assert_eq!(deferred.eldest_info::<PV>(), None);

        let (slot, cnt) = deferred.select_next::<PV>(thread);
        assert_eq!((slot, cnt), (DeferredSlot::Sibling(1), 1));
        let second = deferred.take::<PV>(slot);
        assert_eq!(
            (second.move_idx, second.hash, second.is_eldest),
            (5, h2, false)
        );

        let (slot, cnt) = deferred.select_next::<PV>(thread);
        assert_eq!((slot, cnt), (DeferredSlot::Sibling(0), 2));
        let third = deferred.take::<PV>(slot);
        assert_eq!(
            (third.move_idx, third.hash, third.is_eldest),
            (2, h1, false)
        );
        assert!(deferred.is_empty::<PV>());
    }

    #[test]
    fn deferred_pv_rechecks_inexact_in_window_tt_improvements() {
        use crate::player_color::PlayerColor;
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::square::Square;
        use crate::transposition_table::TranspositionTable;

        // FFO #9, White to play. G7 is worth -8 to White. The child
        // therefore admits +10 as an upper bound and +6 as a lower bound.
        let board = Board::from_string(
            "--XOXX--O-OOXXXX-OOOXXXX-XOXXXOXXXOXOOOXOXXOXOXX--OXOO----OOOO--",
            PlayerColor::White,
        )
        .unwrap();
        let moves = MoveList::new(&board);
        let idx = moves.iter().position(|mv| mv.sq == Square::G7).unwrap();
        let mv = moves[idx];
        let child = board.make_move(mv.sq);
        let disc = |v| Score::from_disc_diff(DiscScore::new(v));
        assert_eq!(-exact_endgame_score(child), disc(-8));

        let pool = ThreadPool::new(2);
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        // Child-perspective TT entry, parent window, expected parent score.
        for (bound, stored, alpha, beta, expected) in [
            (Bound::Upper, 10, -12, -10, -10), // reaches beta
            (Bound::Upper, 10, -12, -6, -8),   // improvement inside window
            (Bound::Exact, 8, -12, -6, -8),
            (Bound::Lower, 6, -6, -2, -6), // at alpha
        ] {
            let tt = TranspositionTable::new(1);
            let hash = child.hash();
            tt.store(
                tt.probe(&child, hash).slot(),
                &child,
                disc(stored),
                bound,
                child.empty_count(),
                None,
                Selectivity::None,
                true,
                false,
            );
            let mut ctx = SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
            let frame = NodeFrame {
                board: &board,
                tt_key: board.hash(),
                depth: board.empty_count(),
                beta: disc(beta),
                cut_node: false,
            };
            let entry = DeferredEntry {
                move_idx: idx,
                hash,
                is_eldest: false,
            };
            let result = search_deferred_move::<PV, EndGameStrategy>(
                &mut ctx,
                frame,
                mv,
                entry,
                disc(alpha),
                pool.main(),
            );
            assert_eq!(
                result.ok(),
                Some(disc(expected)),
                "{bound:?} [{alpha}, {beta}]"
            );
            assert_eq!(ctx.n_empties, board.empty_count());
            assert_eq!(ctx.n_nodes == 1, expected == -stored);
        }
    }

    #[test]
    fn interrupted_pv_prefill_leaves_no_sibling_result() {
        use crate::search::root_move::RootMoves;
        use crate::search::threading::ThreadPool;
        use crate::transposition_table::TranspositionTable;

        let board = sample_endgame_board(0, 17);
        let moves = MoveList::new(&board);
        let eldest = board.make_move(moves[0].sq);
        let mv = moves[1];
        let sibling = board.make_move(mv.sq);
        let depth = sibling.empty_count();
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(2);
        let thread = pool.main();

        for eldest_resolved in [false, true] {
            let tt = TranspositionTable::new(1);
            // A released claim and a resolved but still claimed eldest are
            // the two ways check_periodic_unwind can interrupt the prefill.
            let _held = eldest_resolved.then(|| {
                let claim = thread.enter_hash(eldest.hash());
                tt.store(
                    tt.probe(&eldest, eldest.hash()).slot(),
                    &eldest,
                    Score::ZERO,
                    Bound::Exact,
                    depth,
                    None,
                    Selectivity::None,
                    true,
                    false,
                );
                claim
            });
            let root_moves = RootMoves::new(&board);
            let mut ctx = SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
            let side = ctx.side_to_move;
            // First poll inside a descendant, after the speculative sibling
            // has entered its own move loop. No timing or background worker.
            let due = (1..).find(|&n| ctx.ancestors.is_check_due(n)).unwrap();
            ctx.n_nodes = due - 2;
            let res = prefill_pv_sibling_tt::<EndGameStrategy>(
                &mut ctx,
                &sibling,
                mv,
                depth,
                Score::ZERO,
                eldest,
                eldest.hash(),
                Score::ZERO - 1,
                Score::ZERO + 1,
                thread,
            );
            assert!(res.is_ok());
            assert!(ctx.n_nodes >= due && !ctx.ancestors.is_check_due(ctx.n_nodes));
            assert_eq!(ctx.n_empties, board.empty_count());
            assert!(ctx.side_to_move == side);
            assert!(!ctx.speculation_active && !ctx.ancestors.is_unwinding());
            assert!(tt.lookup(&sibling, sibling.hash()).is_none());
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
        let mut ctx = SearchContext::new(&board, Selectivity::None, &root_moves, &tt, &eval);
        let saved = ctx
            .ancestors
            .push(ancestor, ancestor.hash(), 20, ancestor_beta);
        ctx.n_nodes = 10_000;

        let alpha = Score::ZERO;
        let beta = alpha + 1;
        let depth = EndGameStrategy::DEPTH_TO_SHALLOW + 2;
        let ret = search::<NonPV, EndGameStrategy>(
            &mut ctx,
            &board,
            depth,
            alpha,
            beta,
            pool.main(),
            false,
        );

        assert_eq!(ret, Score::ZERO);
        assert!(ctx.ancestors.is_unwinding());
        assert_eq!(ctx.ancestors.pop(saved), Some(ancestor_score));
        assert!(!ctx.ancestors.is_unwinding());
        assert!(
            tt.lookup(&board, board.hash()).is_none(),
            "unwinding intermediate node must not write a dummy score to TT"
        );
    }
}
