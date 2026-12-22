//! Node-level Simplified ABDADA protocol for parallel endgame PVS.
//!
//! Coordinates child claims in the in-flight table, deferred-move replay,
//! bounded waiting for busy leaves, PV sibling speculation, contended
//! All-node splitting, and periodic ancestor-TT unwinding.

use std::time::{Duration, Instant};

use crate::board::Board;
use crate::legal_moves::LegalMoves;
use crate::move_list::{Move, MoveList};
use crate::probcut::Selectivity;
use crate::score::{DiscScore, Score};
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::endgame;
use crate::search::node_type::{NodeType, NonPV, PV};
use crate::search::threading::{Claim, FreshClaim, SearchThread, Thread};
use crate::transposition_table::{Bound, TTEntryData, TranspositionTable};

use super::ancestors::AncestorStack;
use super::{EarlyExit, NodeBest, NodeFrame, check_child_exit};

/// Maximum depth at which an All node may defer its first child while
/// another thread searches it.
///
/// A deeper first child takes long enough that the siblings searched ahead
/// of it waste more work than they share.
pub(super) const SPECULATIVE_DEFER_MAX_DEPTH: Depth = 24;

/// Minimum depth at which a first child that cannot be deferred is still
/// advertised in the in-flight table.
///
/// Below it the write to the shared table costs more than the duplicate
/// searches it prevents.
const DEEP_ELDEST_CLAIM_DEPTH: Depth = 19;

/// Maximum depth at which a Cut node without a TT move may defer its first
/// child at a selective level.
pub(super) const SELECTIVE_CUT_DEFER_MAX_DEPTH: Depth = 20;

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

const PV_HALF_ELDEST_MAX_DEPTH: Depth = 30;

/// Cold target metadata for an active PV sibling speculation.
#[derive(Clone, Copy)]
struct SpeculationTarget {
    eldest_board: Board,
    eldest_hash: u64,
    eldest_depth: Depth,
    eldest_alpha: Score,
    eldest_beta: Score,
}

/// Per-thread endgame ABDADA state carried inside [`SearchContext`].
// Keeps hot fields ahead of the cold speculation target.
#[repr(C)]
pub(in crate::search) struct AbdadaState {
    /// Endgame ancestors of the current node that a TT entry may cut.
    pub(in crate::search) ancestors: AncestorStack,
    /// Endgame depth at and below which a node goes to the null-window solver.
    pub(in crate::search) leaf_depth: Depth,
    /// Minimum endgame node depth at which children are claimed in the
    /// in-flight table.
    pub(in crate::search) defer_depth: Depth,
    /// Set for one call when joining a contended child right below
    /// `defer_depth`, so the joining thread splits work against the first
    /// searcher instead of replaying the same move order.
    defer_first_once: bool,
    speculation: Option<SpeculationTarget>,
}

impl AbdadaState {
    /// Creates default endgame ABDADA state before root depths are configured.
    pub(in crate::search) fn new() -> Self {
        Self {
            ancestors: AncestorStack::default(),
            leaf_depth: endgame::DEPTH_TO_NWS,
            defer_depth: endgame::DEPTH_TO_NWS + 1,
            defer_first_once: false,
            speculation: None,
        }
    }

    /// Sets the leaf and claim depths used by this search context.
    #[inline]
    pub(in crate::search) fn configure_depths(&mut self, leaf_depth: Depth, defer_depth: Depth) {
        self.leaf_depth = leaf_depth;
        self.defer_depth = defer_depth;
    }

    /// Resets per-epoch unwinding, speculation, and split state before a root
    /// search begins.
    #[inline]
    pub(in crate::search) fn reset_for_epoch(&mut self, n_nodes: u64) {
        self.ancestors.clear(n_nodes);
        self.speculation = None;
        self.defer_first_once = false;
    }

    /// Consumes the one-shot contended-split flag for the current node.
    #[inline(always)]
    pub(super) fn take_defer_first_once(&mut self) -> bool {
        std::mem::replace(&mut self.defer_first_once, false)
    }
}

/// Runs `f` with `defer_depth` temporarily lowered to `child_depth` and
/// `defer_first_once` armed when `split` is `true`, restoring the previous
/// values before returning.
#[inline(always)]
fn with_contended_split<R>(
    ctx: &mut SearchContext,
    split: bool,
    child_depth: Depth,
    f: impl FnOnce(&mut SearchContext) -> R,
) -> R {
    let saved_defer = ctx.abdada.defer_depth;
    let saved_defer_first = ctx.abdada.defer_first_once;
    if split {
        ctx.abdada.defer_depth = child_depth;
        ctx.abdada.defer_first_once = true;
    }
    let result = f(ctx);
    if split {
        ctx.abdada.defer_depth = saved_defer;
        ctx.abdada.defer_first_once = saved_defer_first;
    }
    result
}

/// Returns whether an endgame node at `depth` can skip pattern-feature
/// updates because no descendant evaluates the neural network.
#[inline(always)]
fn skip_endgame_features<NT: NodeType>(ctx: &SearchContext, depth: Depth) -> bool {
    (!NT::PV_NODE && depth <= ctx.abdada.leaf_depth + 1)
        || (!ctx.selectivity.is_enabled()
            && depth <= endgame::DEPTH_TO_NWS + 2
            && ctx.n_empties <= endgame::DEPTH_TO_NWS + 2)
}

/// Returns the maximum number of threads that enter a PV node's first child
/// before remaining threads speculate on siblings.
#[inline(always)]
pub(super) fn pv_eldest_cap(depth: Depth, pool_size: usize) -> u8 {
    if depth <= PV_SINGLE_ELDEST_MAX_DEPTH {
        1
    } else if depth <= PV_HALF_ELDEST_MAX_DEPTH {
        (pool_size / 2).clamp(2, u8::MAX as usize) as u8
    } else {
        (pool_size * 3 / 4).clamp(2, u8::MAX as usize) as u8
    }
}

/// Returns the only even disc score strictly inside `(alpha, beta)`, or
/// `None` when the window is wider than two discs or holds none.
///
/// A final score is even, so an exact score inside such a window can only be
/// this one.
pub(super) fn unique_even_disc_score(alpha: Score, beta: Score) -> Option<Score> {
    const EVEN_DISC_STEP: i32 = Score::from_disc_diff(DiscScore::new(2)).value();
    if i64::from(beta.value()) - i64::from(alpha.value()) > i64::from(EVEN_DISC_STEP) {
        return None;
    }
    let guess = (beta.value() - 1).div_euclid(EVEN_DISC_STEP) * EVEN_DISC_STEP;
    (guess > alpha.value()).then(|| Score::from_raw(guess))
}

/// Periodically probes tracked ancestors and any active PV speculation target
/// to unwind obsolete subtrees.
#[cold]
#[inline(never)]
pub(super) fn check_periodic_unwind(ctx: &mut SearchContext, thread: &Thread) -> bool {
    // Issue all ancestor TT prefetches before the first lookup so deep stacks
    // overlap their DRAM latency instead of stalling serially.
    ctx.abdada
        .ancestors
        .for_each_hash(|hash| ctx.tt.prefetch(hash));
    if let Some(target) = ctx.abdada.speculation {
        ctx.tt.prefetch(target.eldest_hash);
    }
    if ctx
        .abdada
        .ancestors
        .check_tt_due(ctx.n_nodes, ctx.tt, ctx.selectivity)
    {
        return true;
    }
    if let Some(target) = ctx.abdada.speculation
        && (thread.active_count_hash(target.eldest_hash) == 0
            || eldest_tt_resolved(
                ctx.tt,
                &target.eldest_board,
                target.eldest_hash,
                target.eldest_depth,
                target.eldest_alpha,
                target.eldest_beta,
                ctx.selectivity,
            ))
    {
        ctx.abdada.ancestors.trigger_speculation_unwind();
        return true;
    }
    false
}

/// Returns `true` when the TT already resolves a PV node's first child within
/// `(eldest_alpha, eldest_beta)`.
#[inline(always)]
pub(super) fn eldest_tt_resolved(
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

/// Returns the score of a TT entry for the node itself that cuts it, stored
/// by another thread since the node probed.
#[inline(always)]
pub(super) fn parent_tt_cutoff<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
) -> Option<Score> {
    if !NT::PV_NODE
        && let Some(tt_data) = ctx.tt.lookup(frame.board, frame.tt_key)
        && tt_data.can_cut(frame.beta, frame.depth, ctx.selectivity, true)
    {
        ctx.mark_if_selective(tt_data.selectivity());
        ctx.stats.increment_tt_hit();
        Some(tt_data.score())
    } else {
        None
    }
}

/// Follows the score-consistent prefix from the TT snapshot that resolved the node.
#[cold]
#[inline(never)]
pub(super) fn populate_pv_from_tt(
    ctx: &mut SearchContext,
    start: &Board,
    ply: usize,
    mut tt_data: TTEntryData,
) {
    if ply >= crate::constants::MAX_PLY {
        return;
    }
    let mut pv = [None; crate::constants::MAX_PLY];
    let mut board = *start;
    let mut len = 0usize;
    while len < crate::constants::MAX_PLY - 1 && tt_data.bound() == Bound::Exact {
        let Some(sq) = tt_data.best_move() else {
            break;
        };
        if !board.is_legal_move(sq) {
            break;
        }
        pv[len] = Some(sq);
        len += 1;
        board = board.make_move(sq);
        let expected = if board.has_legal_moves() {
            -tt_data.score()
        } else {
            board = board.switch_players();
            if !board.has_legal_moves() {
                break;
            }
            tt_data.score()
        };
        let Some(next) = ctx.tt.lookup(&board, board.hash()) else {
            break;
        };
        if !next.is_endgame()
            || next.depth() < board.empty_count()
            || next.selectivity() < ctx.selectivity
            || next.score() != expected
        {
            break;
        }
        tt_data = next;
    }
    ctx.set_pv_at(ply, &pv);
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
pub(super) struct DeferredEntry {
    pub(super) move_idx: usize,
    pub(super) hash: u64,
    pub(super) is_eldest: bool,
}

/// Moves a node skipped while another thread was searching them, kept to be
/// searched after the fresh ones.
pub(super) struct DeferredMoves {
    eldest: Option<DeferredMove>,
    indices: [u8; LegalMoves::MAX_COUNT],
    hashes: [u64; LegalMoves::MAX_COUNT],
    len: u8,
}

impl DeferredMoves {
    #[inline(always)]
    pub(super) fn new() -> Self {
        const _: () = assert!(LegalMoves::MAX_COUNT <= u8::MAX as usize);
        Self {
            eldest: None,
            indices: [0; LegalMoves::MAX_COUNT],
            hashes: [0; LegalMoves::MAX_COUNT],
            len: 0,
        }
    }

    #[inline(always)]
    pub(super) fn is_empty<NT: NodeType>(&self) -> bool {
        (!NT::PV_NODE || self.eldest.is_none()) && self.len == 0
    }

    #[inline(always)]
    pub(super) fn eldest_info<NT: NodeType>(&self) -> Option<(Board, u64)> {
        if NT::PV_NODE {
            self.eldest.map(|eldest| (eldest.board, eldest.hash))
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn push_sibling(&mut self, move_idx: usize, hash: u64) {
        let len = self.len as usize;
        debug_assert!(len < LegalMoves::MAX_COUNT);
        self.indices[len] = move_idx as u8;
        self.hashes[len] = hash;
        self.len += 1;
    }

    #[inline(always)]
    pub(super) fn push_eldest(&mut self, move_idx: usize, hash: u64, board: Board) {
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

/// Takes the next deferred move, waiting a bounded time first when it is a
/// leaf that another thread is searching.
pub(super) fn wait_for_deferred_move<NT: NodeType>(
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
            || child_depth >= ctx.abdada.defer_depth
            || (!NT::PV_NODE && frame.cut_node && child_depth > ctx.abdada.leaf_depth)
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

/// Outcome of claiming a child that is not deferred.
pub(super) enum ChildClaim<'a> {
    /// Proceed to search the child while holding `claim`.
    Claimed {
        claim: Claim<'a>,
        /// Whether another thread was already searching the child at the
        /// `defer_depth` boundary, signaling a Cut parent to split its All
        /// child.
        contended: bool,
    },
    /// Another thread finished the child while waiting and its TT entry cuts.
    Cutoff(Score),
}

#[cold]
#[inline(never)]
fn wait_leaf_slow<'a, NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    next: &Board,
    child_hash: u64,
    alpha: Score,
    thread: &'a Thread,
) -> Result<ChildClaim<'a>, EarlyExit> {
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
        ctx.mark_if_selective(tt_data.selectivity());
        ctx.increment_nodes();
        ctx.stats.increment_tt_hit();
        return Ok(ChildClaim::Cutoff(-tt_data.score()));
    }
    let claim = match thread.claim_fresh_hash(child_hash) {
        FreshClaim::Acquired(claim) => claim,
        FreshClaim::Busy => thread.enter_hash(child_hash),
    };
    Ok(ChildClaim::Claimed {
        claim,
        contended: false,
    })
}

/// Claims a single remaining leaf child, waiting a bounded time and probing TT
/// if another thread is already searching it.
#[inline(always)]
pub(super) fn claim_or_wait_single_leaf<'a>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    next: &Board,
    child_hash: u64,
    alpha: Score,
    thread: &'a Thread,
) -> Result<ChildClaim<'a>, EarlyExit> {
    match thread.claim_fresh_hash(child_hash) {
        FreshClaim::Acquired(claim) => Ok(ChildClaim::Claimed {
            claim,
            contended: false,
        }),
        FreshClaim::Busy => wait_leaf_slow::<NonPV>(ctx, frame, next, child_hash, alpha, thread),
    }
}

/// Claims a first child that the node cannot defer.
///
/// At `depth == ctx.abdada.leaf_depth + 1`, where the child is a null-window
/// leaf, it first waits a bounded time for a thread already searching the
/// child, checking the parent and child TT entries once the wait ends. At
/// higher `defer_depth` boundaries, it enters immediately and reports whether
/// the child was already active so All-node children can split. Deeper nodes
/// join at once, and only those at [`DEEP_ELDEST_CLAIM_DEPTH`] and above
/// advertise.
#[inline(always)]
pub(super) fn wait_and_claim_eldest<'a, NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    next: &Board,
    child_hash: u64,
    alpha: Score,
    thread: &'a Thread,
) -> Result<ChildClaim<'a>, EarlyExit> {
    if frame.depth <= ctx.abdada.leaf_depth + 1 {
        if thread.active_count_hash(child_hash) != 0 {
            return wait_leaf_slow::<NT>(ctx, frame, next, child_hash, alpha, thread);
        }
        let claim = match thread.claim_fresh_hash(child_hash) {
            FreshClaim::Acquired(claim) => claim,
            FreshClaim::Busy => thread.enter_hash(child_hash),
        };
        Ok(ChildClaim::Claimed {
            claim,
            contended: false,
        })
    } else if frame.depth <= ctx.abdada.defer_depth {
        let contended = thread.active_count_hash(child_hash) != 0;
        Ok(ChildClaim::Claimed {
            claim: thread.enter_hash(child_hash),
            contended,
        })
    } else if frame.depth >= DEEP_ELDEST_CLAIM_DEPTH {
        Ok(ChildClaim::Claimed {
            claim: thread.enter_hash(child_hash),
            contended: false,
        })
    } else {
        Ok(ChildClaim::Claimed {
            claim: Claim::untracked(),
            contended: false,
        })
    }
}

/// How a node claims a child that other threads may be searching.
#[derive(Clone, Copy)]
pub(super) enum ClaimMode {
    /// Take no claim.
    Untracked,
    /// Defer the child while any other thread searches it.
    Exclusive,
    /// Defer the child while at least this many threads search it.
    Capped(u8),
    /// Never defer the child; see [`wait_and_claim_eldest`].
    Always,
}

/// Claims a child as `mode` says, or returns `None` if the node must defer it.
#[inline(always)]
pub(super) fn claim_child<'a, NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    next: &Board,
    alpha: Score,
    mode: ClaimMode,
    thread: &'a Thread,
) -> Result<Option<ChildClaim<'a>>, EarlyExit> {
    let claim = match mode {
        ClaimMode::Untracked => Claim::untracked(),
        ClaimMode::Exclusive => match thread.claim_fresh_hash(next.hash()) {
            FreshClaim::Acquired(claim) => claim,
            FreshClaim::Busy => return Ok(None),
        },
        ClaimMode::Capped(cap) => {
            let child_hash = next.hash();
            if thread.active_count_hash(child_hash) >= cap {
                return Ok(None);
            }
            thread.enter_hash(child_hash)
        }
        ClaimMode::Always => {
            return wait_and_claim_eldest::<NT>(ctx, frame, next, next.hash(), alpha, thread)
                .map(Some);
        }
    };
    Ok(Some(ChildClaim::Claimed {
        claim,
        contended: false,
    }))
}

/// Searches the child after `mv` while holding `claim`.
///
/// The first child of a PV node (`is_pv_eldest`) goes straight to the full
/// window and stays claimed throughout. Any other child gets a null-window
/// search first, and a PV node gives up the claim before searching it again.
/// `contended` tells a Cut node that another thread is already in the child,
/// which then splits its moves with that thread.
#[expect(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn search_claimed_child<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    mv: Move,
    next: &Board,
    mut claim: Claim<'_>,
    contended: bool,
    alpha: Score,
    is_pv_eldest: bool,
    thread: &mut SearchThread<'_>,
) -> Result<Score, EarlyExit> {
    let child_depth = frame.depth - 1;
    let split = !NT::PV_NODE && frame.cut_node && contended;
    let skip_features = skip_endgame_features::<NT>(ctx, frame.depth);

    let score = with_contended_split(ctx, split, child_depth, |ctx| {
        ctx.update_for_child(mv.sq, mv.flipped, skip_features);

        let mut score = -Score::INF;
        if !is_pv_eldest {
            score = -super::search::<NonPV>(
                ctx,
                next,
                child_depth,
                -(alpha + 1),
                -alpha,
                thread,
                !frame.cut_node,
            );
        }

        if NT::PV_NODE && (is_pv_eldest || score > alpha) {
            if !is_pv_eldest {
                claim.release();
            }
            score =
                -super::search::<PV>(ctx, next, child_depth, -frame.beta, -alpha, thread, false);
        }

        drop(claim);
        ctx.undo();
        score
    });

    check_child_exit(ctx, thread)?;
    Ok(score)
}

/// Searches a sibling of a PV node against `guess` to fill the TT while
/// another thread searches the first child.
///
/// The score is discarded: the node searches the move again in its normal
/// order, so a wrong guess costs time but cannot change the result.
#[expect(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn prefill_pv_sibling_tt(
    ctx: &mut SearchContext,
    next: &Board,
    mv: Move,
    child_depth: Depth,
    guess: Score,
    eldest_board: Board,
    eldest_hash: u64,
    eldest_alpha: Score,
    eldest_beta: Score,
    thread: &mut SearchThread<'_>,
) -> Result<(), EarlyExit> {
    let saved_speculation = ctx.abdada.speculation.replace(SpeculationTarget {
        eldest_board,
        eldest_hash,
        eldest_depth: child_depth,
        eldest_alpha,
        eldest_beta,
    });
    ctx.update(mv.sq, mv.flipped);
    let _ = super::search::<NonPV>(ctx, next, child_depth, -(guess + 1), -guess, thread, true);
    ctx.undo();
    ctx.abdada.ancestors.clear_speculation_unwind();
    ctx.abdada.speculation = saved_speculation;
    if thread.should_stop() {
        Err(EarlyExit::Stopped)
    } else {
        Ok(())
    }
}

/// Searches a deferred move, or takes its score from the TT entry another
/// thread has stored in the meantime.
#[inline(always)]
fn search_deferred_move<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    mv: Move,
    entry: DeferredEntry,
    alpha: Score,
    thread: &mut SearchThread<'_>,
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
                ctx.mark_if_selective(tt_data.selectivity());
                populate_pv_from_tt(ctx, &next, ctx.ply() + 1, tt_data);
                ctx.increment_nodes();
                ctx.stats.increment_tt_hit();
                return Ok(child_score);
            }
            ctx.update(mv.sq, mv.flipped);
            let pv_score =
                -super::search::<PV>(ctx, &next, child_depth, -frame.beta, -alpha, thread, false);
            ctx.undo();
            check_child_exit(ctx, thread)?;
            return Ok(pv_score);
        }
        ctx.mark_if_selective(tt_data.selectivity());
        ctx.increment_nodes();
        ctx.stats.increment_tt_hit();
        return Ok(child_score);
    }

    let contended = child_depth < ctx.abdada.defer_depth
        && child_depth > ctx.abdada.leaf_depth
        && thread.active_count_hash(entry.hash) != 0;
    let claim = thread.as_thread().enter_hash(entry.hash);
    search_claimed_child::<NT>(
        ctx, frame, mv, &next, claim, contended, alpha, is_eldest, thread,
    )
}

pub(super) fn search_deferred_moves<NT: NodeType>(
    ctx: &mut SearchContext,
    frame: NodeFrame<'_>,
    move_list: &MoveList,
    deferred: &mut DeferredMoves,
    best: &mut NodeBest,
    thread: &mut SearchThread<'_>,
) -> Result<(), EarlyExit> {
    if let Some(score) = parent_tt_cutoff::<NT>(ctx, frame) {
        return Err(EarlyExit::ParentCutoff(score));
    }

    while !deferred.is_empty::<NT>() {
        let entry = wait_for_deferred_move::<NT>(ctx, frame, deferred, thread)?;
        let mv = move_list[entry.move_idx];
        let child_events = ctx.selective_events;
        let score = search_deferred_move::<NT>(ctx, frame, mv, entry, best.alpha, thread)?;

        if best
            .record::<NT>(ctx, mv.sq, score, frame.beta, entry.is_eldest)
            .is_break()
        {
            best.exact_cutoff = ctx.selective_events == child_events;
            break;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tests::{exact_endgame_score, sample_endgame_board};
    use super::*;
    use crate::eval::Eval;
    use crate::search::root_move::RootMoves;
    use crate::search::threading::ThreadPool;
    use crate::transposition_table::TranspositionTable;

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
    fn contended_split_and_epoch_reset_restore_and_clear_abdada_state() {
        let board = Board::new();
        let tt = TranspositionTable::new(0);
        let eval = Eval::shared_for_tests();
        let root_moves = RootMoves::new(&board);
        let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
        ctx.abdada.configure_depths(12, 18);

        with_contended_split(&mut ctx, true, 17, |ctx| {
            assert_eq!(ctx.abdada.defer_depth, 17);
            assert!(ctx.abdada.take_defer_first_once());
            assert!(!ctx.abdada.take_defer_first_once());
        });
        assert_eq!(ctx.abdada.defer_depth, 18);
        assert!(!ctx.abdada.take_defer_first_once());

        ctx.abdada.speculation = Some(SpeculationTarget {
            eldest_board: board,
            eldest_hash: 1,
            eldest_depth: 16,
            eldest_alpha: -Score::INF,
            eldest_beta: Score::INF,
        });
        ctx.abdada.ancestors.trigger_speculation_unwind();
        ctx.abdada.defer_first_once = true;
        ctx.abdada.reset_for_epoch(100);
        assert!(ctx.abdada.speculation.is_none());
        assert!(!ctx.abdada.ancestors.is_unwinding());
        assert!(!ctx.abdada.take_defer_first_once());
    }

    #[test]
    fn exact_tt_pv_stops_at_incompatible_entries_and_preserves_passes() {
        use crate::square::Square::{C1, F2, G6};

        let board = Board::from_bitboards(0x3fdd_87b1_b3cd_c361, 0xc022_384e_4c32_1c9a);
        let passed = board.make_move(G6);
        assert!(!passed.has_legal_moves());
        let next = passed.switch_players();
        let last = next.make_move(C1);
        let score = exact_endgame_score(board);
        assert_eq!(score, exact_endgame_score(next));
        assert_eq!(-score, exact_endgame_score(last));

        let pool = ThreadPool::new(2);
        let eval = Eval::shared_for_tests();
        for (endgame, bound, depth, sel, value, valid) in [
            (true, Bound::Exact, 2, Selectivity::None, score, true),
            (false, Bound::Exact, 2, Selectivity::None, score, false),
            (true, Bound::Lower, 2, Selectivity::None, score, false),
            (true, Bound::Exact, 1, Selectivity::None, score, false),
            (true, Bound::Exact, 2, Selectivity::Level4, score, false),
            (true, Bound::Exact, 2, Selectivity::None, -score, false),
        ] {
            let tt = TranspositionTable::new(1);
            for (pos, sq, v, b, d, s, end) in [
                (board, G6, score, Bound::Exact, 3, Selectivity::None, true),
                (next, C1, value, bound, depth, sel, endgame),
                (last, F2, -score, Bound::Exact, 1, Selectivity::None, true),
            ] {
                tt.store(
                    tt.probe(&pos, pos.hash()).slot(),
                    &pos,
                    v,
                    b,
                    d,
                    Some(sq),
                    s,
                    end,
                    true,
                );
            }
            let roots = RootMoves::new(&board);
            let mut ctx = SearchContext::new(&board, Selectivity::None, roots, &tt, &eval);
            let actual = pool.main().with_caches(|t| {
                super::super::search::<PV>(&mut ctx, &board, 3, -Score::INF, Score::INF, t, false)
            });
            assert_eq!(actual, score);
            if valid {
                assert_eq!(&ctx.pv()[..4], &[Some(G6), Some(C1), Some(F2), None]);
            } else {
                assert_eq!(&ctx.pv()[..2], &[Some(G6), None]);
            }
        }
    }

    #[test]
    fn deferred_pv_rechecks_inexact_in_window_tt_improvements() {
        use crate::player_color::PlayerColor;
        use crate::square::Square;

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
            let root_moves = RootMoves::new(&board);
            let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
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
            let result = pool.main().with_caches(|t| {
                search_deferred_move::<PV>(&mut ctx, frame, mv, entry, disc(alpha), t)
            });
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
            let mut ctx = SearchContext::new(&board, Selectivity::None, root_moves, &tt, &eval);
            let side = ctx.side_to_move;
            // First poll inside a descendant, after the speculative sibling
            // has entered its own move loop. No timing or background worker.
            let due = (1..)
                .find(|&n| ctx.abdada.ancestors.is_check_due(n))
                .unwrap();
            ctx.n_nodes = due - 2;
            let res = thread.with_caches(|t| {
                prefill_pv_sibling_tt(
                    &mut ctx,
                    &sibling,
                    mv,
                    depth,
                    Score::ZERO,
                    eldest,
                    eldest.hash(),
                    Score::ZERO - 1,
                    Score::ZERO + 1,
                    t,
                )
            });
            assert!(res.is_ok());
            assert!(ctx.n_nodes >= due && !ctx.abdada.ancestors.is_check_due(ctx.n_nodes));
            assert_eq!(ctx.n_empties, board.empty_count());
            assert!(ctx.side_to_move == side);
            assert!(ctx.abdada.speculation.is_none() && !ctx.abdada.ancestors.is_unwinding());
            assert!(tt.lookup(&sibling, sibling.hash()).is_none());
        }
    }
}
