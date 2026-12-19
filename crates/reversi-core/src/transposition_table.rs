//! Transposition table for caching search results.
//!
//! Each entry stores the full board plus packed search metadata, so hash-index
//! collisions only affect replacement and never produce a false hit.

use crate::board::Board;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::node_type::NodeType;
use crate::square::Square;
use crate::util::aligned_buffer::{AlignedBuffer, Zeroable};
use std::{
    fmt,
    hint::{Locality, prefetch_read},
    mem::{self, MaybeUninit},
    sync::atomic::{AtomicU8, AtomicU64, Ordering, fence},
};

/// Size of each cluster in the transposition table.
const CLUSTER_SIZE: usize = 2;
const CLUSTER_BYTE_SIZE: usize = mem::size_of::<TTEntry>() * CLUSTER_SIZE;

/// The bound type of a transposition-table entry.
///
/// The variants are assigned specific bit patterns to allow efficient cutoff
/// checks using bitwise AND:
/// - [`Bound::Lower`] (1/01) and [`Bound::Exact`] (3/11) both have bit 0 set.
/// - [`Bound::Upper`] (2/10) and [`Bound::Exact`] (3/11) both have bit 1 set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Bound {
    /// No valid entry.
    None = 0,
    /// Score is a lower bound (fail-high).
    Lower = 1,
    /// Score is an upper bound (fail-low).
    Upper = 2,
    /// Exact for the recorded search depth and selectivity.
    Exact = 3,
}

impl Bound {
    /// Classifies a search score against its window.
    ///
    /// Only PV nodes report an in-window score as [`Bound::Exact`]; other
    /// nodes store it as [`Bound::Upper`].
    #[inline(always)]
    pub fn classify<NT: NodeType>(best_score: Score, alpha: Score, beta: Score) -> Bound {
        if best_score >= beta {
            return Bound::Lower;
        }

        if NT::PV_NODE && best_score > alpha {
            return Bound::Exact;
        }

        Bound::Upper
    }

    /// Converts a `u8` value to a [`Bound`].
    ///
    /// # Safety
    ///
    /// `value` must be in `0..=3`.
    #[inline]
    pub(crate) unsafe fn from_u8_unchecked(value: u8) -> Bound {
        debug_assert!(
            value <= 3,
            "Bound::from_u8_unchecked called with out-of-range value: {value}"
        );
        // SAFETY: Bound is #[repr(u8)] with contiguous variants 0–3.
        unsafe { mem::transmute(value) }
    }
}

/// A borrowed entry and its probe snapshot (sequence and metadata).
/// An odd sequence marks a slot selected without a stable snapshot.
///
/// Pass it back to the table that issued it: `store` stamps the entry with
/// the generation of the table it is called on.
#[derive(Clone, Copy)]
pub struct TTSlot<'tt>(&'tt TTEntry, u64, TTEntryData);

impl fmt::Debug for TTSlot<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("TTSlot")
            .field(&std::ptr::from_ref(self.0))
            .finish()
    }
}

/// The result of probing a transposition-table cluster.
pub enum TTProbeResult<'tt> {
    /// Found an entry whose stored board matches the probe.
    Hit {
        data: TTEntryData,
        slot: TTSlot<'tt>,
    },
    /// No matching board was found.
    Miss {
        /// Replacement candidate for a potential store.
        slot: TTSlot<'tt>,
    },
}

impl<'tt> TTProbeResult<'tt> {
    /// Returns the slot for a subsequent store.
    #[inline(always)]
    pub fn slot(&self) -> TTSlot<'tt> {
        match self {
            TTProbeResult::Hit { slot, .. } | TTProbeResult::Miss { slot } => *slot,
        }
    }

    /// Returns the cached data if hit, otherwise [`None`].
    #[inline(always)]
    pub fn data(&self) -> Option<TTEntryData> {
        match self {
            TTProbeResult::Hit { data, .. } => Some(*data),
            TTProbeResult::Miss { .. } => None,
        }
    }

    /// Returns the best move if hit and one is stored, otherwise [`None`].
    #[inline(always)]
    pub fn best_move(&self) -> Option<Square> {
        match self {
            TTProbeResult::Hit { data, .. } => data.best_move(),
            TTProbeResult::Miss { .. } => None,
        }
    }
}

/// Packed metadata for a transposition-table entry.
///
/// `#[repr(C)]`, exactly 8 bytes, no padding — field order and widths are
/// load-bearing for the SeqLock packing.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TTEntryData {
    score: i16,
    best_move: u8,
    bound: u8,
    depth: u8,
    selectivity: u8,
    generation: u8,
    flags: u8,
}

/// [`TTEntryData::best_move`] value of an entry without a best move.
const NO_MOVE: u8 = u8::MAX;

/// [`TTEntryData::flags`] bit set by an endgame search.
const FLAG_ENDGAME: u8 = 1;

/// [`TTEntryData::flags`] bit set by a node that was a PV node or found the
/// flag set on its own entry.
const FLAG_PV: u8 = 2;

impl TTEntryData {
    #[inline(always)]
    fn can_replace(self, old: Self) -> bool {
        self.depth as u32 + 2 >= old.depth()
            || (self.selectivity > old.selectivity().as_u8()
                && self.depth as u32 + 4 >= old.depth())
            || self.generation != old.generation()
    }

    #[inline(always)]
    fn to_u64(self) -> u64 {
        // SAFETY: TTEntryData is #[repr(C)], 8 bytes, no padding.
        unsafe { mem::transmute(self) }
    }

    #[inline(always)]
    fn from_u64(raw: u64) -> Self {
        // SAFETY: TTEntryData is #[repr(C)] with 8 bytes of integer fields and
        // no padding (transmute rejects any other size), so every u64 bit
        // pattern maps to a valid instance.
        unsafe { mem::transmute(raw) }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn new(
        score: Score,
        best_move: Option<Square>,
        bound: Bound,
        depth: Depth,
        selectivity: Selectivity,
        generation: u8,
        is_endgame: bool,
        is_pv: bool,
    ) -> Self {
        Self {
            score: score.value() as i16,
            best_move: best_move.map_or(NO_MOVE, |sq| sq as u8),
            bound: bound as u8,
            depth: depth as u8,
            selectivity: selectivity.as_u8(),
            generation: generation & TTEntry::GENERATION_MASK,
            flags: if is_endgame { FLAG_ENDGAME } else { 0 } | if is_pv { FLAG_PV } else { 0 },
        }
    }

    #[inline(always)]
    fn with_best_move_of(self, other: TTEntryData) -> Self {
        Self {
            best_move: other.best_move,
            ..self
        }
    }

    /// Returns the cached search score.
    #[inline(always)]
    pub fn score(&self) -> Score {
        Score::from_raw(self.score as i32)
    }

    /// Returns the best move found for this position, if one is stored.
    #[inline(always)]
    pub fn best_move(&self) -> Option<Square> {
        Square::from_u8(self.best_move)
    }

    /// Returns the [`Bound`] type of this entry.
    #[inline(always)]
    pub fn bound(&self) -> Bound {
        // SAFETY: `bound` is a `Bound` discriminant: an entry comes from `new`,
        // from another entry, or from a table word that is zero or a `to_u64` image.
        unsafe { Bound::from_u8_unchecked(self.bound) }
    }

    /// Returns the search depth at which this entry was computed.
    #[inline(always)]
    pub fn depth(&self) -> Depth {
        self.depth as Depth
    }

    /// Returns the [`Selectivity`] level used during search.
    #[inline(always)]
    pub fn selectivity(&self) -> Selectivity {
        Selectivity::from_u8(self.selectivity)
    }

    /// Returns the generation counter when this entry was stored.
    #[inline(always)]
    pub fn generation(&self) -> u8 {
        self.generation
    }

    /// Returns `true` if this entry is from an endgame search.
    #[inline(always)]
    pub fn is_endgame(&self) -> bool {
        self.flags & FLAG_ENDGAME != 0
    }

    /// Returns the PV flag set by a PV node or inherited from an earlier entry.
    #[inline(always)]
    pub fn is_pv(&self) -> bool {
        self.flags & FLAG_PV != 0
    }

    /// Returns whether the bound resolves a null-window search at `beta` with
    /// the required depth, selectivity rank and endgame status.
    ///
    /// [`Selectivity::None`] has the highest rank.
    #[inline(always)]
    pub fn can_cut(
        &self,
        beta: Score,
        depth: Depth,
        selectivity: Selectivity,
        require_endgame_entry: bool,
    ) -> bool {
        if require_endgame_entry && !self.is_endgame() {
            return false;
        }
        if self.depth() < depth || self.selectivity() < selectivity {
            return false;
        }
        let required = if self.score() >= beta {
            Bound::Lower as u8
        } else {
            Bound::Upper as u8
        };
        (self.bound & required) != 0
    }

    /// Returns `true` if the entry has a bound; an entry without one is unused.
    #[inline(always)]
    pub fn is_occupied(&self) -> bool {
        self.bound != 0
    }

    /// Returns the age distance in the 7-bit generation ring.
    #[inline(always)]
    fn relative_age(&self, generation: u8) -> i32 {
        (generation.wrapping_sub(self.generation) & TTEntry::GENERATION_MASK) as i32
    }

    /// Returns the replacement priority; lower values are replaced first.
    #[inline(always)]
    fn replacement_score(&self, generation: u8) -> i32 {
        self.depth as i32 - self.relative_age(generation) * TTEntry::AGE_WEIGHT
    }
}

/// One slot inside a transposition-table cluster.
///
/// Stores the full board, `TTEntryData` (transmuted through an [`AtomicU64`]),
/// and a 64-bit SeqLock sequence counter used to read the split payload
/// consistently.
#[repr(C, align(32))]
pub struct TTEntry {
    player: AtomicU64,
    opponent: AtomicU64,
    data: AtomicU64,
    seq: AtomicU64,
}

// SAFETY: an all-zero `TTEntry` represents an empty entry.
unsafe impl Zeroable for TTEntry {}

impl Default for TTEntry {
    fn default() -> Self {
        TTEntry {
            player: AtomicU64::new(0),
            opponent: AtomicU64::new(0),
            data: AtomicU64::new(0),
            seq: AtomicU64::new(0),
        }
    }
}

/// Returns whether two `(player, opponent)` bit pairs are equal, without branching.
#[inline(always)]
fn same_board_bits(lhs_player: u64, lhs_opponent: u64, rhs_player: u64, rhs_opponent: u64) -> bool {
    ((lhs_player ^ rhs_player) | (lhs_opponent ^ rhs_opponent)) == 0
}

impl TTEntry {
    const AGE_WEIGHT: i32 = 8;

    const GENERATION_MASK: u8 = 0x7F;

    /// Fresh attempts after any speculative claim from a probe snapshot.
    const SAVE_RETRIES: u32 = 4;

    /// Attempts to read a stable snapshot of the slot.
    #[inline(always)]
    fn try_load_snapshot(&self) -> Option<(u64, u64, u64, TTEntryData)> {
        let seq1 = self.seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return None;
        }

        // Load metadata first. Empty slots are common during table warm-up and
        // do not need the two board-word loads.
        let raw = self.data.load(Ordering::Relaxed);
        let data = TTEntryData::from_u64(raw);

        if data.bound == Bound::None as u8 {
            // Callers use only the sequence and occupancy of unused slots.
            fence(Ordering::Acquire);
            let seq2 = self.seq.load(Ordering::Relaxed);
            if seq1 != seq2 {
                return None;
            }

            return Some((0, 0, seq1, data));
        }

        let player = self.player.load(Ordering::Relaxed);
        let opponent = self.opponent.load(Ordering::Relaxed);

        // Keep the payload loads before the validation read on weakly ordered
        // CPUs while preserving the initial acquire edge through `seq1`.
        fence(Ordering::Acquire);
        let seq2 = self.seq.load(Ordering::Relaxed);
        if seq1 != seq2 {
            return None;
        }

        Some((player, opponent, seq1, data))
    }

    /// Reads the entry for [`TranspositionTable::lookup`] if it holds the given board.
    ///
    /// Board mismatches are returned immediately without SeqLock validation.
    /// This can lose a race with a concurrent writer and report a false miss,
    /// which is safe for a read-only TT lookup. Candidate hits are still
    /// SeqLock-validated before returning metadata from an occupied slot.
    #[inline(always)]
    fn read_for_lookup(&self, board_player: u64, board_opponent: u64) -> Option<TTEntryData> {
        let seq1 = self.seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return None;
        }

        let player = self.player.load(Ordering::Relaxed);
        let opponent = self.opponent.load(Ordering::Relaxed);
        if !same_board_bits(player, opponent, board_player, board_opponent) {
            return None;
        }

        let raw = self.data.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let seq2 = self.seq.load(Ordering::Relaxed);
        if seq1 == seq2 {
            let data = TTEntryData::from_u64(raw);
            return data.is_occupied().then_some(data);
        }

        None
    }

    /// Stores a result if it wins the replacement policy.
    ///
    /// Exact bounds and different boards bypass the depth and generation checks.
    /// For the same board, non-exact results replace when depth regression is at
    /// most two plies (four with higher selectivity), or generation changed.
    /// Such updates preserve the old move if none is supplied and skip the
    /// SeqLock if the resulting entry is unchanged.
    ///
    /// A failed speculative claim leaves the full snapshot retry budget intact.
    /// A write can be dropped if every attempt contends with another writer.
    #[inline(always)]
    fn save_probed(&self, board: &Board, data: TTEntryData, seq: u64, old: TTEntryData) {
        let new_player = board.player().bits();
        let new_opponent = board.opponent().bits();

        // store accepts any board. Reuse the probe only when even a
        // same-board replacement must publish the supplied data unchanged.
        // As with snapshot reads, the sequence must not complete a full
        // cycle between the probe and this claim.
        if seq & 1 == 0
            && (data.bound == Bound::Exact as u8
                || !old.is_occupied()
                || ((data.best_move != NO_MOVE || old.best_move == NO_MOVE)
                    && data != old
                    && data.can_replace(old)))
            && self.seqlock_write(seq, new_player, new_opponent, data)
        {
            return;
        }

        // Exact entries bypass replacement checks, so they only need the
        // sequence word before claiming the slot.
        if data.bound == Bound::Exact as u8 {
            self.save_exact(new_player, new_opponent, data);
            return;
        }

        let has_best_move = data.best_move != NO_MOVE;

        // Retry the full replacement policy if another writer wins the race
        // between snapshot acquisition and the claim CAS.
        for _ in 0..Self::SAVE_RETRIES {
            let Some((stored_player, stored_opponent, stored_seq, stored_data)) =
                self.try_load_snapshot()
            else {
                std::hint::spin_loop();
                continue;
            };

            if !stored_data.is_occupied() {
                if self.seqlock_write(stored_seq, new_player, new_opponent, data) {
                    return;
                }

                std::hint::spin_loop();
                continue;
            }

            let same_board =
                same_board_bits(new_player, new_opponent, stored_player, stored_opponent);
            let should_replace = !same_board || data.can_replace(stored_data);

            if !should_replace {
                return;
            }

            let write_data = if has_best_move || !same_board {
                data
            } else {
                data.with_best_move_of(stored_data)
            };

            if same_board && write_data == stored_data {
                return;
            }

            if self.seqlock_write(stored_seq, new_player, new_opponent, write_data) {
                return;
            }

            std::hint::spin_loop();
        }
    }

    /// Lowers the stored depth by one ply if the slot still holds `expected`
    /// for this board. Gives up on any concurrent change.
    #[inline(always)]
    fn penalize(&self, player: u64, opponent: u64, expected: TTEntryData) {
        if expected.depth == 0 {
            return;
        }
        let Some((stored_player, stored_opponent, seq, stored_data)) = self.try_load_snapshot()
        else {
            return;
        };
        if stored_data != expected
            || !same_board_bits(player, opponent, stored_player, stored_opponent)
        {
            return;
        }

        let data = TTEntryData {
            depth: expected.depth - 1,
            ..expected
        };
        self.seqlock_write(seq, player, opponent, data);
    }

    /// Stores an exact entry without loading the old board/data payload.
    #[inline(always)]
    fn save_exact(&self, player: u64, opponent: u64, data: TTEntryData) {
        for _ in 0..Self::SAVE_RETRIES {
            let seq = self.seq.load(Ordering::Acquire);
            if (seq & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }

            if self.seqlock_write(seq, player, opponent, data) {
                return;
            }

            std::hint::spin_loop();
        }
    }

    /// Attempts to clear the slot through the SeqLock.
    #[inline(always)]
    fn clear_shared(&self) {
        let empty = TTEntryData::from_u64(0);
        for _ in 0..Self::SAVE_RETRIES {
            let seq = self.seq.load(Ordering::Acquire);
            if (seq & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }

            // Skip already-empty slots without dirtying the cache line.
            if self.data.load(Ordering::Relaxed) == 0 {
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Relaxed) == seq {
                    return;
                }
                std::hint::spin_loop();
                continue;
            }

            if self.seqlock_write(seq, 0, 0, empty) {
                return;
            }

            std::hint::spin_loop();
        }
    }

    /// Tries to claim the slot from a specific stable snapshot and publish a new value.
    #[inline(always)]
    fn seqlock_write(
        &self,
        expected_seq: u64,
        player: u64,
        opponent: u64,
        data: TTEntryData,
    ) -> bool {
        debug_assert_eq!(expected_seq & 1, 0, "expected stable snapshot");

        if self
            .seq
            .compare_exchange(
                expected_seq,
                expected_seq | 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return false;
        }

        // We now hold exclusive write access (sequence is odd).
        //
        // The release fence ensures that, on weakly ordered architectures,
        // the odd-sequence CAS store is visible to other cores before any
        // payload store below. Without it a reader could observe new payload
        // values while still seeing the old even sequence on both its
        // validation loads, accepting a torn snapshot as consistent.
        fence(Ordering::Release);

        self.player.store(player, Ordering::Relaxed);
        self.opponent.store(opponent, Ordering::Relaxed);
        self.data.store(data.to_u64(), Ordering::Relaxed);
        self.seq
            .store(expected_seq.wrapping_add(2), Ordering::Release);
        true
    }
}

#[cfg(test)]
impl TTEntry {
    fn save(&self, board: &Board, data: TTEntryData) {
        self.save_probed(board, data, 1, TTEntryData::from_u64(0));
    }

    fn snapshot_seq(&self) -> u64 {
        self.try_load_snapshot().unwrap().2
    }

    fn snapshot_data(&self) -> TTEntryData {
        self.try_load_snapshot().unwrap().3
    }
}

/// Shared transposition table.
pub struct TranspositionTable {
    /// Flat array of [`TTEntry`] values grouped into fixed-size clusters.
    entries: AlignedBuffer<TTEntry>,
    cluster_count: u64,
    /// Generation counter for entry aging (incremented each search).
    generation: AtomicU8,
}

impl TranspositionTable {
    /// Maximum cluster scans when a busy slot could hide a hit.
    const PROBE_RETRIES: u32 = 3;

    /// Creates a table with `mb_size` MiB of storage.
    ///
    /// The backing entry storage is exactly `mb_size` MiB when `mb_size > 0`.
    /// When `mb_size` is 0, creates a minimal 16-cluster table (1 KiB)
    /// suitable for testing.
    ///
    /// # Panics
    ///
    /// Panics if the requested size exceeds the supported allocation layout.
    pub fn new(mb_size: usize) -> Self {
        let cluster_count = if mb_size == 0 {
            16
        } else {
            let bytes = mb_size
                .checked_mul(1024 * 1024)
                .expect("TranspositionTable: size overflows usize");
            bytes / CLUSTER_BYTE_SIZE
        };
        let entries_size = cluster_count * CLUSTER_SIZE;

        TranspositionTable {
            entries: AlignedBuffer::zeroed(entries_size),
            cluster_count: cluster_count as u64,
            generation: AtomicU8::new(0),
        }
    }

    /// Returns the table size in MiB.
    pub fn mb_size(&self) -> usize {
        ((self.cluster_count * CLUSTER_BYTE_SIZE as u64) / (1024 * 1024)) as usize
    }

    /// Clears all entries.
    pub fn clear(&mut self) {
        for entry in self.entries.iter_mut() {
            *entry.seq.get_mut() = 0;
            *entry.player.get_mut() = 0;
            *entry.opponent.get_mut() = 0;
            *entry.data.get_mut() = 0;
        }
    }

    /// Attempts to clear every entry of a table that other threads may be using.
    ///
    /// Each slot is cleared through the SeqLock. A slot may keep its contents
    /// if all attempts contend with a writer.
    pub fn clear_shared(&self) {
        for entry in self.entries.iter() {
            entry.clear_shared();
        }
    }

    /// Returns an independent copy of the table, generation included.
    ///
    /// # Safety
    ///
    /// Writes to this table on other threads must be synchronized with this
    /// call. Prior writes must happen before it starts, and later writes must
    /// happen after it returns. The entry copy reads the atomic fields
    /// non-atomically.
    pub unsafe fn duplicate(&self) -> Self {
        let len = self.entries.len();
        let mut entries = AlignedBuffer::<MaybeUninit<TTEntry>>::uninit(len);
        // SAFETY: the buffers are disjoint and equally sized. The caller orders
        // writes to the source before or after the copy, and the copy
        // initializes every slot before `assume_init`.
        let entries = unsafe {
            std::ptr::copy_nonoverlapping(
                self.entries.as_ptr(),
                entries.as_mut_slice().as_mut_ptr().cast::<TTEntry>(),
                len,
            );
            entries.assume_init()
        };
        TranspositionTable {
            entries,
            cluster_count: self.cluster_count,
            generation: AtomicU8::new(self.generation.load(Ordering::Relaxed)),
        }
    }

    /// Estimates the fraction of occupied entries by sampling.
    ///
    /// Samples up to 1024 clusters uniformly across the table and returns
    /// the ratio of occupied entries as a value in `[0.0, 1.0]`.
    pub fn usage_rate(&self) -> f64 {
        let cluster_count = self.cluster_count as usize;
        if cluster_count == 0 {
            return 0.0;
        }
        let sample_clusters = 1024.min(cluster_count);
        let step = cluster_count / sample_clusters;
        let mut occupied = 0u64;
        for i in 0..sample_clusters {
            let base = i * step * CLUSTER_SIZE;
            for j in 0..CLUSTER_SIZE {
                if let Some((_, _, _, data)) = self.entries[base + j].try_load_snapshot()
                    && data.is_occupied()
                {
                    occupied += 1;
                }
            }
        }
        occupied as f64 / (sample_clusters * CLUSTER_SIZE) as f64
    }

    /// Returns the current generation counter value (7-bit, `0..=127`).
    #[inline(always)]
    pub fn generation(&self) -> u8 {
        self.generation.load(Ordering::Relaxed) & TTEntry::GENERATION_MASK
    }

    /// Increments the generation counter and returns the new value.
    ///
    /// The counter wraps at 128 (7-bit range) to match `TTEntryData::generation`.
    #[inline(always)]
    pub fn increment_generation(&self) -> u8 {
        let new =
            self.generation.load(Ordering::Relaxed).wrapping_add(1) & TTEntry::GENERATION_MASK;
        self.generation.store(new, Ordering::Relaxed);
        new
    }

    /// Resets the generation counter to zero.
    #[inline(always)]
    pub fn reset_generation(&self) {
        self.generation.store(0, Ordering::Relaxed);
    }

    /// Prefetches the cluster corresponding to the given hash key into L1 cache.
    ///
    /// Clusters are 64 bytes (2 x 32-byte entries) and the backing allocation is
    /// 64-byte aligned, so prefetching the cluster start covers the full cluster.
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        self.prefetch_with_locality(key, Locality::L1);
    }

    /// Prefetches the cluster corresponding to the given hash key into L2 cache.
    ///
    /// Use this for speculative or deferred child-batch prefetches whose entries
    /// may go unused (due to cutoffs) or be evicted from L1D by intervening
    /// neural-network evaluations and child subtrees before they are probed.
    #[inline(always)]
    pub fn prefetch_l2(&self, key: u64) {
        self.prefetch_with_locality(key, Locality::L2);
    }

    #[inline(always)]
    fn prefetch_with_locality(&self, key: u64, locality: Locality) {
        let index = self.get_cluster_idx(key);
        // SAFETY: `get_cluster_idx` returns an index within `entries`, so `.add(index)`
        // stays within the allocation.
        let addr = unsafe { self.entries.as_ptr().add(index) };
        prefetch_read(addr, locality);
    }

    /// Performs a read-only lookup without selecting a replacement slot.
    #[inline(always)]
    pub fn lookup(&self, board: &Board, key: u64) -> Option<TTEntryData> {
        let cluster_idx = self.get_cluster_idx(key);
        let board_player = board.player().bits();
        let board_opponent = board.opponent().bits();

        // SAFETY: `get_cluster_idx` returns a multiple of `CLUSTER_SIZE` in
        // `0..cluster_count * CLUSTER_SIZE`, so `cluster_idx` and
        // `cluster_idx + 1` are both in bounds while `CLUSTER_SIZE` is 2.
        let entry0 = unsafe { self.entries.get_unchecked(cluster_idx) };
        let entry1 = unsafe { self.entries.get_unchecked(cluster_idx + 1) };

        // Fast-reject board mismatches across both slots in parallel without
        // touching either `seq` word. Any candidate match is fully validated
        // through `read_for_lookup` below.
        let match0 = same_board_bits(
            entry0.player.load(Ordering::Relaxed),
            entry0.opponent.load(Ordering::Relaxed),
            board_player,
            board_opponent,
        );
        let match1 = same_board_bits(
            entry1.player.load(Ordering::Relaxed),
            entry1.opponent.load(Ordering::Relaxed),
            board_player,
            board_opponent,
        );
        if !(match0 | match1) {
            return None;
        }

        if match0 && let Some(data) = entry0.read_for_lookup(board_player, board_opponent) {
            return Some(data);
        }

        if match1 {
            return entry1.read_for_lookup(board_player, board_opponent);
        }

        None
    }

    /// Probes the cluster for `board`.
    ///
    /// Stops at the first unused slot, even if a later slot matches.
    /// Among two occupied misses, selects the one with the lower
    /// `depth - AGE_WEIGHT * relative_age` score. Under contention, falls
    /// back to the last stable candidate or the first slot if neither was stable.
    #[inline(always)]
    pub fn probe(&self, board: &Board, key: u64) -> TTProbeResult<'_> {
        let cluster_idx = self.get_cluster_idx(key);
        let board_player = board.player().bits();
        let board_opponent = board.opponent().bits();
        // SAFETY: `get_cluster_idx` returns an in-bounds cluster start, so both slots exist.
        let (entry0, entry1) = unsafe {
            (
                self.entries.get_unchecked(cluster_idx),
                self.entries.get_unchecked(cluster_idx + 1),
            )
        };
        let mut last_stable_victim = None;

        // Retry the cluster when a slot is in-flight so a just-finished hit
        // can still win over a replacement miss.
        for _ in 0..Self::PROBE_RETRIES {
            let mut saw_in_flight_writer = false;
            let mut slot0_victim = None;

            match entry0.try_load_snapshot() {
                Some((player, opponent, seq, tt_data)) => {
                    if !tt_data.is_occupied() {
                        return TTProbeResult::Miss {
                            slot: TTSlot(entry0, seq, tt_data),
                        };
                    }
                    if same_board_bits(player, opponent, board_player, board_opponent) {
                        return TTProbeResult::Hit {
                            data: tt_data,
                            slot: TTSlot(entry0, seq, tt_data),
                        };
                    }

                    slot0_victim = Some(TTSlot(entry0, seq, tt_data));
                }
                None => saw_in_flight_writer = true,
            }

            match entry1.try_load_snapshot() {
                Some((player, opponent, seq, tt_data)) => {
                    if !tt_data.is_occupied() {
                        return TTProbeResult::Miss {
                            slot: TTSlot(entry1, seq, tt_data),
                        };
                    }
                    if same_board_bits(player, opponent, board_player, board_opponent) {
                        return TTProbeResult::Hit {
                            data: tt_data,
                            slot: TTSlot(entry1, seq, tt_data),
                        };
                    }

                    let replace_entry = if let Some(slot0) = slot0_victim {
                        // Replacement scoring is only needed when both stable
                        // slots are occupied misses. Hits and empty-slot misses
                        // avoid the generation load entirely.
                        let generation = self.generation();
                        if tt_data.replacement_score(generation)
                            < slot0.2.replacement_score(generation)
                        {
                            TTSlot(entry1, seq, tt_data)
                        } else {
                            slot0
                        }
                    } else {
                        TTSlot(entry1, seq, tt_data)
                    };

                    last_stable_victim = Some(replace_entry.0);
                    if !saw_in_flight_writer {
                        return TTProbeResult::Miss {
                            slot: replace_entry,
                        };
                    }
                }
                None => {
                    if slot0_victim.is_some() {
                        last_stable_victim = Some(entry0);
                    }
                }
            }

            std::hint::spin_loop();
        }

        TTProbeResult::Miss {
            slot: TTSlot(
                last_stable_victim.unwrap_or(entry0),
                1,
                TTEntryData::from_u64(0),
            ),
        }
    }

    /// Stores a finite search score into a slot returned by [`probe`](Self::probe).
    ///
    /// Scores outside the open interval between the score sentinels are ignored.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn store(
        &self,
        slot: TTSlot<'_>,
        board: &Board,
        score: Score,
        bound: Bound,
        depth: Depth,
        best_move: Option<Square>,
        selectivity: Selectivity,
        is_endgame: bool,
        is_pv: bool,
    ) {
        if !score.is_finite() {
            return;
        }
        let data = TTEntryData::new(
            score,
            best_move,
            bound,
            depth,
            selectivity,
            self.generation(),
            is_endgame,
            is_pv,
        );
        slot.0.save_probed(board, data, slot.1, slot.2);
    }

    /// Lowers by one ply the depth of the entry for `board` at a slot returned
    /// by [`probe`](Self::probe) if the slot still holds `expected` at positive depth.
    ///
    /// The shallower depth lets a later same-board store replace the entry and
    /// makes it a cheaper victim for other boards.
    #[inline(always)]
    pub fn penalize(&self, slot: TTSlot<'_>, board: &Board, expected: TTEntryData) {
        slot.0
            .penalize(board.player().bits(), board.opponent().bits(), expected);
    }

    /// Returns the first entry index of the cluster selected by `key`.
    #[inline(always)]
    fn get_cluster_idx(&self, key: u64) -> usize {
        (crate::util::mul_hi64(key, self.cluster_count) as usize) * CLUSTER_SIZE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::node_type::{NonPV, PV};

    const START_PLAYER: u64 = 0x0000_0008_1000_0000;
    const START_OPPONENT: u64 = 0x0000_0010_0800_0000;
    const CLUSTER_FIXTURE_SEARCH_LIMIT: u64 = 1_000_000;

    fn raw_score(raw_value: i32) -> Score {
        Score::from_raw(raw_value)
    }

    fn sq(idx: usize) -> Option<Square> {
        Some(Square::from_u8(idx as u8).unwrap())
    }

    fn make_board(player: u64, opponent: u64) -> Board {
        Board::from_bitboards(player, opponent)
    }

    fn raw_entry_data(
        raw_value: i32,
        best_move: Option<Square>,
        bound: Bound,
        depth: Depth,
        selectivity: Selectivity,
        generation: u8,
        is_endgame: bool,
    ) -> TTEntryData {
        TTEntryData::new(
            raw_score(raw_value),
            best_move,
            bound,
            depth,
            selectivity,
            generation,
            is_endgame,
            false,
        )
    }

    fn read(entry: &TTEntry, board: &Board) -> Option<TTEntryData> {
        entry.read_for_lookup(board.player().bits(), board.opponent().bits())
    }

    fn stable_data(entry: &TTEntry, board: &Board) -> TTEntryData {
        read(entry, board).expect("entry should match board")
    }

    fn is_hit(probe: &TTProbeResult<'_>) -> bool {
        matches!(probe, TTProbeResult::Hit { .. })
    }

    fn slot_at(tt: &TranspositionTable, entry_index: usize) -> TTSlot<'_> {
        TTSlot(&tt.entries[entry_index], 1, TTEntryData::from_u64(0))
    }

    fn slot_index(tt: &TranspositionTable, slot: TTSlot<'_>) -> usize {
        tt.entries
            .element_offset(slot.0)
            .expect("slot should belong to the table")
    }

    #[test]
    fn store_rejects_sentinels_and_scores_that_do_not_fit() {
        let tt = TranspositionTable::new(0);
        let board = Board::new();
        let key = board.hash();
        let slot = tt.probe(&board, key).slot();
        let write = |score, depth| {
            tt.store(
                slot,
                &board,
                score,
                Bound::Exact,
                depth,
                Some(Square::D3),
                Selectivity::None,
                false,
                false,
            )
        };
        for score in [
            -Score::INF,
            Score::INF,
            Score::INF + 1,
            -Score::INF - 1,
            Score::ZERO + i32::MIN,
        ] {
            write(score, 12);
            assert!(
                tt.lookup(&board, key).is_none(),
                "stored invalid score {score:?}"
            );
        }

        for valid in [-Score::INF + 1, Score::INF - 1] {
            write(valid, 12);
            write(Score::INF, 13);
            let entry = tt.lookup(&board, key).unwrap();
            assert_eq!(entry.score(), valid);
            assert_eq!(entry.depth(), 12);
        }
    }

    struct ClusterFixture {
        cluster_idx: usize,
        stored: Board,
        colliding: Board,
        miss: Board,
    }

    impl ClusterFixture {
        fn new(tt: &TranspositionTable, stored: Board) -> Self {
            let cluster_idx = tt.get_cluster_idx(stored.hash());
            let colliding = find_collision_board(tt, cluster_idx, 1, |board| *board == stored);
            let miss = find_collision_board(tt, cluster_idx, 10_000, |board| {
                *board == stored || *board == colliding
            });

            Self {
                cluster_idx,
                stored,
                colliding,
                miss,
            }
        }
    }

    fn find_collision_board(
        tt: &TranspositionTable,
        cluster_idx: usize,
        seed_start: u64,
        reject: impl Fn(&Board) -> bool,
    ) -> Board {
        (seed_start..seed_start.saturating_add(CLUSTER_FIXTURE_SEARCH_LIMIT))
            .map(|seed| make_board(seed, seed << 32))
            .find(|board| tt.get_cluster_idx(board.hash()) == cluster_idx && !reject(board))
            .expect("cluster fixture search should find a matching board")
    }

    fn mark_slot_in_flight(tt: &TranspositionTable, entry_index: usize) {
        let entry = &tt.entries[entry_index];

        assert!(
            entry
                .seq
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        );
    }

    mod bound {
        use super::*;

        #[test]
        fn classify_returns_lower_when_score_reaches_beta_for_any_node_type() {
            assert_eq!(
                Bound::classify::<PV>(raw_score(50), raw_score(30), raw_score(50)),
                Bound::Lower
            );
            assert_eq!(
                Bound::classify::<NonPV>(raw_score(51), raw_score(30), raw_score(50)),
                Bound::Lower
            );
        }

        #[test]
        fn classify_returns_exact_only_for_pv_scores_between_alpha_and_beta() {
            assert_eq!(
                Bound::classify::<PV>(raw_score(31), raw_score(30), raw_score(50)),
                Bound::Exact
            );
            assert_eq!(
                Bound::classify::<NonPV>(raw_score(31), raw_score(30), raw_score(50)),
                Bound::Upper
            );
        }

        #[test]
        fn classify_returns_upper_at_or_below_alpha() {
            assert_eq!(
                Bound::classify::<PV>(raw_score(30), raw_score(30), raw_score(50)),
                Bound::Upper
            );
            assert_eq!(
                Bound::classify::<PV>(raw_score(29), raw_score(30), raw_score(50)),
                Bound::Upper
            );
        }
    }

    mod tt_entry_data {
        use super::*;

        #[test]
        fn packing_roundtrip_preserves_every_field() {
            let original = TTEntryData::new(
                Score::MIN,
                sq(63),
                Bound::Exact,
                60,
                Selectivity::None,
                127,
                true,
                true,
            );

            let unpacked = TTEntryData::from_u64(original.to_u64());

            assert_eq!(unpacked.score(), Score::MIN);
            assert_eq!(unpacked.best_move(), sq(63));
            assert_eq!(unpacked.bound(), Bound::Exact);
            assert_eq!(unpacked.depth(), 60);
            assert_eq!(unpacked.selectivity(), Selectivity::None);
            assert_eq!(unpacked.generation(), 127);
            assert!(unpacked.is_endgame());
            assert!(unpacked.is_pv());

            let non_pv = TTEntryData::new(
                raw_score(0),
                None,
                Bound::Lower,
                1,
                Selectivity::Level1,
                0,
                false,
                false,
            );
            assert!(!non_pv.is_endgame());
            assert!(!non_pv.is_pv());

            let endgame_only = TTEntryData::new(
                raw_score(0),
                None,
                Bound::Lower,
                1,
                Selectivity::Level1,
                0,
                true,
                false,
            );
            assert!(endgame_only.is_endgame());
            assert!(!endgame_only.is_pv());
        }

        #[test]
        fn can_cut_uses_lower_or_exact_when_score_reaches_beta() {
            let lower = raw_entry_data(100, None, Bound::Lower, 6, Selectivity::Level2, 0, false);
            let exact = raw_entry_data(100, None, Bound::Exact, 6, Selectivity::Level2, 0, false);
            let upper = raw_entry_data(100, None, Bound::Upper, 6, Selectivity::Level2, 0, false);

            let lower_at_beta =
                raw_entry_data(50, None, Bound::Lower, 6, Selectivity::Level2, 0, false);

            assert!(lower_at_beta.can_cut(raw_score(50), 6, Selectivity::Level2, false));
            assert!(lower.can_cut(raw_score(50), 6, Selectivity::Level2, false));
            assert!(exact.can_cut(raw_score(50), 6, Selectivity::Level2, false));
            assert!(!upper.can_cut(raw_score(50), 6, Selectivity::Level2, false));
        }

        #[test]
        fn can_cut_uses_upper_or_exact_when_score_is_below_beta() {
            let lower = raw_entry_data(30, None, Bound::Lower, 6, Selectivity::Level2, 0, false);
            let exact = raw_entry_data(30, None, Bound::Exact, 6, Selectivity::Level2, 0, false);
            let upper = raw_entry_data(30, None, Bound::Upper, 6, Selectivity::Level2, 0, false);

            assert!(!lower.can_cut(raw_score(50), 6, Selectivity::Level2, false));
            assert!(exact.can_cut(raw_score(50), 6, Selectivity::Level2, false));
            assert!(upper.can_cut(raw_score(50), 6, Selectivity::Level2, false));
        }

        #[test]
        fn can_cut_rejects_entries_that_are_too_shallow_too_selective_or_not_endgame() {
            let midgame = raw_entry_data(100, None, Bound::Lower, 6, Selectivity::Level2, 0, false);
            let endgame = raw_entry_data(100, None, Bound::Lower, 6, Selectivity::Level2, 0, true);

            assert!(!midgame.can_cut(raw_score(50), 7, Selectivity::Level2, false));
            assert!(!midgame.can_cut(raw_score(50), 6, Selectivity::Level3, false));
            assert!(!midgame.can_cut(raw_score(50), 6, Selectivity::Level2, true));
            assert!(endgame.can_cut(raw_score(50), 6, Selectivity::Level2, true));
        }

        #[test]
        fn relative_age_uses_the_seven_bit_generation_ring() {
            let data = raw_entry_data(0, None, Bound::Exact, 0, Selectivity::Level1, 126, false);

            assert_eq!(data.relative_age(126), 0);
            assert_eq!(data.relative_age(127), 1);
            assert_eq!(data.relative_age(2), 4);
        }

        #[test]
        fn replacement_score_penalizes_old_entries_by_age_weight() {
            let fresh = raw_entry_data(0, None, Bound::Lower, 8, Selectivity::Level1, 5, false);
            let old = raw_entry_data(0, None, Bound::Lower, 16, Selectivity::Level1, 1, false);

            assert_eq!(fresh.replacement_score(5), 8);
            assert_eq!(old.replacement_score(5), 16 - 4 * TTEntry::AGE_WEIGHT);
        }
    }

    mod tt_entry {
        use super::*;

        #[test]
        fn same_board_non_exact_update_too_shallow_keeps_existing_entry() {
            let entry = TTEntry::default();
            let board = make_board(0x0000_0000_0000_00ff, 0x0000_0000_0000_ff00);

            entry.save(
                &board,
                raw_entry_data(50, sq(5), Bound::Lower, 10, Selectivity::Level2, 1, false),
            );
            entry.save(
                &board,
                raw_entry_data(60, sq(6), Bound::Lower, 7, Selectivity::Level2, 1, false),
            );

            let data = stable_data(&entry, &board);
            assert_eq!(data.score().value(), 50);
            assert_eq!(data.depth(), 10);
            assert_eq!(data.best_move(), sq(5));
        }

        #[test]
        fn same_board_non_exact_update_replaces_within_two_plies() {
            let entry = TTEntry::default();
            let board = make_board(0x0000_0000_0000_00ff, 0x0000_0000_0000_ff00);

            entry.save(
                &board,
                raw_entry_data(50, sq(5), Bound::Lower, 10, Selectivity::Level2, 1, false),
            );
            entry.save(
                &board,
                raw_entry_data(60, sq(6), Bound::Lower, 8, Selectivity::Level2, 1, false),
            );

            let data = stable_data(&entry, &board);
            assert_eq!(data.score().value(), 60);
            assert_eq!(data.depth(), 8);
            assert_eq!(data.best_move(), sq(6));
        }

        #[test]
        fn same_board_non_exact_update_replaces_when_selectivity_increases() {
            let entry = TTEntry::default();
            let board = make_board(0x0000_0000_0000_00ff, 0x0000_0000_0000_ff00);

            entry.save(
                &board,
                raw_entry_data(50, sq(5), Bound::Upper, 12, Selectivity::Level1, 1, false),
            );
            entry.save(
                &board,
                raw_entry_data(60, sq(6), Bound::Upper, 8, Selectivity::Level3, 1, false),
            );

            let data = stable_data(&entry, &board);
            assert_eq!(data.score().value(), 60);
            assert_eq!(data.selectivity(), Selectivity::Level3);
        }

        #[test]
        fn same_board_non_exact_update_more_selective_but_too_shallow_keeps_existing_entry() {
            let entry = TTEntry::default();
            let board = make_board(0x0000_0000_0000_00ff, 0x0000_0000_0000_ff00);

            entry.save(
                &board,
                raw_entry_data(50, sq(5), Bound::Upper, 12, Selectivity::Level1, 1, false),
            );
            entry.save(
                &board,
                raw_entry_data(60, sq(6), Bound::Lower, 7, Selectivity::None, 1, false),
            );

            let data = stable_data(&entry, &board);
            assert_eq!(data.score().value(), 50);
            assert_eq!(data.depth(), 12);
            assert_eq!(data.best_move(), sq(5));
        }

        #[test]
        fn penalize_leaves_a_different_board_untouched() {
            let entry = TTEntry::default();
            let stored = make_board(0x0000_0000_0000_00ff, 0x0000_0000_0000_ff00);
            let other = make_board(0x0000_0000_0000_01ff, 0x0000_0000_0000_fe00);
            let observed =
                raw_entry_data(50, sq(5), Bound::Upper, 12, Selectivity::Level1, 1, false);
            entry.save(&stored, observed);

            entry.penalize(other.player().bits(), other.opponent().bits(), observed);

            assert_eq!(stable_data(&entry, &stored).depth(), 12);
        }

        #[test]
        fn same_board_non_exact_update_replaces_when_generation_changes() {
            let entry = TTEntry::default();
            let board = make_board(0x0000_0000_0000_00ff, 0x0000_0000_0000_ff00);

            entry.save(
                &board,
                raw_entry_data(50, sq(5), Bound::Lower, 12, Selectivity::Level2, 1, false),
            );
            entry.save(
                &board,
                raw_entry_data(60, sq(6), Bound::Lower, 2, Selectivity::Level2, 2, false),
            );

            let data = stable_data(&entry, &board);
            assert_eq!(data.score().value(), 60);
            assert_eq!(data.generation(), 2);
        }

        #[test]
        fn exact_update_always_replaces_and_does_not_preserve_old_best_move() {
            let entry = TTEntry::default();
            let board = make_board(0x0000_0000_0000_0f0f, 0x0000_0000_0000_f0f0);

            entry.save(
                &board,
                raw_entry_data(30, sq(11), Bound::Lower, 12, Selectivity::Level3, 1, false),
            );
            let seq = entry.snapshot_seq();
            entry.save(
                &board,
                raw_entry_data(40, None, Bound::Exact, 1, Selectivity::Level1, 1, false),
            );

            assert!(entry.snapshot_seq() > seq);
            let data = stable_data(&entry, &board);
            assert_eq!(data.score().value(), 40);
            assert_eq!(data.bound(), Bound::Exact);
            assert_eq!(data.depth(), 1);
            assert_eq!(data.best_move(), None);
        }

        #[test]
        fn same_board_non_exact_update_preserves_best_move_when_new_move_is_none() {
            let entry = TTEntry::default();
            let board = make_board(0x0000_0000_0000_0f0f, 0x0000_0000_0000_f0f0);

            entry.save(
                &board,
                raw_entry_data(30, sq(11), Bound::Lower, 12, Selectivity::Level3, 1, false),
            );
            entry.save(
                &board,
                raw_entry_data(40, None, Bound::Lower, 11, Selectivity::Level3, 1, false),
            );

            let data = stable_data(&entry, &board);
            assert_eq!(data.score().value(), 40);
            assert_eq!(data.best_move(), sq(11));
        }

        #[test]
        fn same_board_identical_non_exact_save_skips_seqlock_write() {
            let entry = TTEntry::default();
            let board = make_board(0x0000_0000_0000_0f0f, 0x0000_0000_0000_f0f0);
            let initial =
                raw_entry_data(30, sq(11), Bound::Lower, 12, Selectivity::Level3, 1, false);

            entry.save(&board, initial);
            let seq_after_first = entry.snapshot_seq();
            assert!(seq_after_first > 0);

            // Saving the exact same entry does not acquire the SeqLock or advance seq.
            entry.save(&board, initial);
            assert_eq!(entry.snapshot_seq(), seq_after_first);
            assert_eq!(stable_data(&entry, &board), initial);

            // Preserving the stored best move when the new entry has none also produces
            // an identical payload, so the write is skipped too.
            entry.save(
                &board,
                raw_entry_data(30, None, Bound::Lower, 12, Selectivity::Level3, 1, false),
            );
            assert_eq!(entry.snapshot_seq(), seq_after_first);
            assert_eq!(stable_data(&entry, &board), initial);

            // Changing any metadata field still writes through the SeqLock.
            let updated =
                raw_entry_data(32, sq(11), Bound::Lower, 12, Selectivity::Level3, 1, false);
            entry.save(&board, updated);
            assert!(entry.snapshot_seq() > seq_after_first);
            assert_eq!(stable_data(&entry, &board), updated);
        }

        #[test]
        fn different_board_replaces_the_slot_even_with_weaker_metadata() {
            let old_board = Board::from_bitboards(Square::D4.bitboard(), Square::C4.bitboard());
            let old_move = Square::B4;
            assert!(old_board.is_legal_move(old_move));
            let old = raw_entry_data(
                80,
                Some(old_move),
                Bound::Exact,
                20,
                Selectivity::None,
                10,
                true,
            );
            let new = raw_entry_data(90, None, Bound::Upper, 1, Selectivity::Level1, 10, false);

            for board in [
                Board::from_bitboards(Square::D4.bitboard(), Square::E4.bitboard()),
                Board::from_bitboards(Square::B4.bitboard(), Square::C4.bitboard()),
            ] {
                assert!(!board.is_legal_move(old_move));
                let entry = TTEntry::default();
                entry.save(&old_board, old);
                entry.save(&board, new);

                assert!(read(&entry, &old_board).is_none());
                assert_eq!(stable_data(&entry, &board), new);
            }
        }

        #[test]
        fn seqlock_write_rejects_a_stale_snapshot() {
            let entry = TTEntry::default();
            let first_board = make_board(1, 2);
            let second_board = make_board(3, 4);

            entry.save(
                &first_board,
                raw_entry_data(10, sq(1), Bound::Exact, 5, Selectivity::Level1, 0, false),
            );
            let stale_seq = entry.snapshot_seq();
            entry.save(
                &second_board,
                raw_entry_data(20, sq(2), Bound::Exact, 6, Selectivity::Level3, 1, false),
            );

            assert!(!entry.seqlock_write(
                stale_seq,
                first_board.player().bits(),
                first_board.opponent().bits(),
                raw_entry_data(30, sq(3), Bound::Exact, 7, Selectivity::Level3, 2, false),
            ));

            assert!(read(&entry, &first_board).is_none());
            let data = stable_data(&entry, &second_board);
            assert_eq!(data.score().value(), 20);
            assert_eq!(data.depth(), 6);
            assert_eq!(data.best_move(), sq(2));
            assert_eq!(data.generation(), 1);
        }
    }

    mod transposition_table {
        use super::*;

        #[test]
        fn new_nonzero_table_allocates_the_requested_whole_mebibytes() {
            let tt = TranspositionTable::new(1);
            let expected_clusters = (1024 * 1024) / CLUSTER_BYTE_SIZE;

            assert_eq!(tt.cluster_count, expected_clusters as u64);
            assert_eq!(tt.entries.len(), expected_clusters * CLUSTER_SIZE);
            assert_eq!(tt.mb_size(), 1);
            assert_eq!(TranspositionTable::new(0).mb_size(), 0);
            assert_eq!(TranspositionTable::new(2).mb_size(), 2);
        }

        #[test]
        #[should_panic(expected = "TranspositionTable: size overflows usize")]
        fn rejects_mebibytes_that_overflow_the_byte_count() {
            let _ = TranspositionTable::new(1usize << (usize::BITS - 20));
        }

        #[test]
        fn get_cluster_idx_maps_keys_across_aligned_clusters() {
            let tt = TranspositionTable::new(1);
            let clusters = tt.cluster_count as usize;

            assert_eq!(tt.get_cluster_idx(0), 0);
            assert_eq!(
                tt.get_cluster_idx(1u64 << 63),
                (clusters / 2) * CLUSTER_SIZE
            );
            assert_eq!(tt.get_cluster_idx(u64::MAX), (clusters - 1) * CLUSTER_SIZE);
        }

        #[test]
        fn generation_wraps_at_seven_bits_and_can_be_reset() {
            let tt = TranspositionTable::new(0);

            for _ in 0..127 {
                tt.increment_generation();
            }
            assert_eq!(tt.generation(), 127);
            assert_eq!(tt.increment_generation(), 0);
            assert_eq!(tt.increment_generation(), 1);

            tt.reset_generation();
            assert_eq!(tt.generation(), 0);
        }

        #[test]
        fn probe_store_lookup_and_probe_result_accessors_report_the_stored_entry() {
            let tt = TranspositionTable::new(1);
            let board = make_board(START_PLAYER, START_OPPONENT);
            let key = board.hash();
            let generation = tt.increment_generation();

            let miss = tt.probe(&board, key);
            assert!(!is_hit(&miss));
            assert_eq!(miss.data(), None);
            assert_eq!(miss.best_move(), None);

            tt.store(
                miss.slot(),
                &board,
                raw_score(100),
                Bound::Exact,
                20,
                sq(10),
                Selectivity::Level3,
                true,
                false,
            );

            tt.prefetch_l2(key);
            tt.prefetch(key);
            let lookup = tt
                .lookup(&board, key)
                .expect("lookup should hit stored board");
            assert_eq!(lookup.score().value(), 100);
            assert_eq!(lookup.bound(), Bound::Exact);
            assert_eq!(lookup.depth(), 20);
            assert_eq!(lookup.best_move(), sq(10));
            assert_eq!(lookup.selectivity(), Selectivity::Level3);
            assert_eq!(lookup.generation(), generation);
            assert!(lookup.is_endgame());

            let hit = tt.probe(&board, key);
            assert!(is_hit(&hit));
            assert_eq!(slot_index(&tt, hit.slot()), slot_index(&tt, miss.slot()));
            assert_eq!(hit.data(), Some(lookup));
            assert_eq!(hit.best_move(), sq(10));
        }

        #[test]
        fn lookup_distinguishes_the_empty_board_from_an_unused_slot() {
            let mut tt = TranspositionTable::new(0);
            let board = make_board(0, 0);
            let key = board.hash();
            assert!(tt.lookup(&board, key).is_none());

            tt.store(
                tt.probe(&board, key).slot(),
                &board,
                Score::ZERO,
                Bound::Exact,
                0,
                None,
                Selectivity::None,
                true,
                false,
            );
            let stored = tt.lookup(&board, key).expect("stored empty board");
            assert_eq!(stored.bound(), Bound::Exact);
            assert_eq!(stored.best_move(), None);
            tt.clear_shared();
            assert!(tt.lookup(&board, key).is_none());
            tt.clear();
            assert!(tt.lookup(&board, key).is_none());
        }

        #[test]
        fn lookup_ignores_records_without_a_bound() {
            let tt = TranspositionTable::new(0);
            let board = make_board(START_PLAYER, START_OPPONENT);
            let key = board.hash();
            tt.store(
                tt.probe(&board, key).slot(),
                &board,
                Score::ZERO,
                Bound::None,
                3,
                sq(10),
                Selectivity::None,
                false,
                false,
            );
            assert!(tt.probe(&board, key).data().is_none());
            assert!(tt.lookup(&board, key).is_none());

            tt.store(
                slot_at(&tt, tt.get_cluster_idx(key) + 1),
                &board,
                Score::ZERO,
                Bound::Exact,
                4,
                sq(11),
                Selectivity::None,
                false,
                false,
            );
            let second = tt.lookup(&board, key).expect("occupied second slot");
            assert_eq!(second.bound(), Bound::Exact);
            assert_eq!(second.best_move(), sq(11));
        }

        #[test]
        fn lookup_misses_for_a_different_board_in_the_same_cluster() {
            let tt = TranspositionTable::new(0);
            let fixture = ClusterFixture::new(&tt, make_board(START_PLAYER, START_OPPONENT));

            tt.store(
                slot_at(&tt, fixture.cluster_idx),
                &fixture.stored,
                raw_score(100),
                Bound::Exact,
                20,
                sq(10),
                Selectivity::Level3,
                false,
                false,
            );

            assert!(tt.lookup(&fixture.stored, fixture.stored.hash()).is_some());
            assert!(
                tt.lookup(&fixture.colliding, fixture.colliding.hash())
                    .is_none()
            );

            tt.store(
                slot_at(&tt, fixture.cluster_idx + 1),
                &fixture.colliding,
                raw_score(50),
                Bound::Lower,
                12,
                sq(11),
                Selectivity::Level2,
                false,
                false,
            );

            let slot1 = tt
                .lookup(&fixture.colliding, fixture.colliding.hash())
                .expect("lookup should also hit the second slot in the cluster");
            assert_eq!(slot1.score().value(), 50);
            assert_eq!(slot1.depth(), 12);
        }

        #[test]
        fn probe_selects_the_lowest_replacement_score_when_both_slots_are_occupied_misses() {
            let tt = TranspositionTable::new(0);
            let fixture = ClusterFixture::new(&tt, make_board(START_PLAYER, START_OPPONENT));

            tt.store(
                slot_at(&tt, fixture.cluster_idx),
                &fixture.stored,
                raw_score(10),
                Bound::Lower,
                4,
                sq(1),
                Selectivity::Level1,
                false,
                false,
            );
            tt.store(
                slot_at(&tt, fixture.cluster_idx + 1),
                &fixture.colliding,
                raw_score(20),
                Bound::Lower,
                20,
                sq(2),
                Selectivity::Level1,
                false,
                false,
            );
            for _ in 0..10 {
                tt.increment_generation();
            }

            let probe = tt.probe(&fixture.miss, fixture.miss.hash());

            assert!(!is_hit(&probe));
            assert_eq!(slot_index(&tt, probe.slot()), fixture.cluster_idx);

            // When slot 1 has a strictly lower replacement score, slot 1 is chosen.
            tt.store(
                slot_at(&tt, fixture.cluster_idx),
                &fixture.stored,
                raw_score(10),
                Bound::Exact,
                20,
                sq(1),
                Selectivity::Level1,
                false,
                false,
            );
            tt.store(
                slot_at(&tt, fixture.cluster_idx + 1),
                &fixture.colliding,
                raw_score(20),
                Bound::Exact,
                4,
                sq(2),
                Selectivity::Level1,
                false,
                false,
            );
            let probe = tt.probe(&fixture.miss, fixture.miss.hash());
            assert!(!is_hit(&probe));
            assert_eq!(slot_index(&tt, probe.slot()), fixture.cluster_idx + 1);

            // When both slots tie on replacement score, slot 0 is chosen.
            tt.store(
                slot_at(&tt, fixture.cluster_idx + 1),
                &fixture.colliding,
                raw_score(20),
                Bound::Exact,
                20,
                sq(2),
                Selectivity::Level1,
                false,
                false,
            );
            let probe = tt.probe(&fixture.miss, fixture.miss.hash());
            assert!(!is_hit(&probe));
            assert_eq!(slot_index(&tt, probe.slot()), fixture.cluster_idx);
        }

        #[test]
        fn probe_ranks_occupied_slots_across_generation_wrap() {
            let tt = TranspositionTable::new(0);
            let fixture = ClusterFixture::new(&tt, make_board(START_PLAYER, START_OPPONENT));
            let store = |offset, board: &Board, depth| {
                tt.store(
                    slot_at(&tt, fixture.cluster_idx + offset),
                    board,
                    Score::ZERO,
                    Bound::Exact,
                    depth,
                    None,
                    Selectivity::None,
                    false,
                    false,
                );
            };
            for _ in 0..127 {
                tt.increment_generation();
            }
            store(1, &fixture.colliding, 24);
            assert_eq!(tt.increment_generation(), 0);

            for (fresh_depth, expected_slot) in [(15, 0), (16, 0), (17, 1)] {
                store(0, &fixture.stored, fresh_depth);
                let probe = tt.probe(&fixture.miss, fixture.miss.hash());
                assert!(!is_hit(&probe));
                assert_eq!(
                    slot_index(&tt, probe.slot()),
                    fixture.cluster_idx + expected_slot
                );
            }
        }

        #[test]
        fn probe_prefers_unused_slot_after_generation_wrap() {
            let tt = TranspositionTable::new(0);

            for _ in 0..127 {
                tt.increment_generation();
            }
            assert_eq!(tt.generation(), 127);

            let fixture = ClusterFixture::new(&tt, make_board(START_PLAYER, START_OPPONENT));

            tt.store(
                slot_at(&tt, fixture.cluster_idx),
                &fixture.stored,
                raw_score(100),
                Bound::Lower,
                4,
                sq(10),
                Selectivity::Level1,
                false,
                false,
            );
            assert_eq!(
                stable_data(&tt.entries[fixture.cluster_idx], &fixture.stored).generation(),
                127
            );
            assert!(
                !tt.entries[fixture.cluster_idx + 1]
                    .snapshot_data()
                    .is_occupied()
            );

            tt.increment_generation();

            let probe = tt.probe(&fixture.colliding, fixture.colliding.hash());

            assert!(!is_hit(&probe));
            assert_eq!(slot_index(&tt, probe.slot()), fixture.cluster_idx + 1);
        }

        #[test]
        fn probe_does_not_treat_an_in_flight_slot_as_unused_after_generation_wrap() {
            let tt = TranspositionTable::new(0);

            for _ in 0..127 {
                tt.increment_generation();
            }
            assert_eq!(tt.generation(), 127);

            let fixture = ClusterFixture::new(&tt, make_board(START_PLAYER, START_OPPONENT));
            tt.store(
                slot_at(&tt, fixture.cluster_idx),
                &fixture.stored,
                raw_score(100),
                Bound::Lower,
                4,
                sq(10),
                Selectivity::Level1,
                false,
                false,
            );

            mark_slot_in_flight(&tt, fixture.cluster_idx + 1);
            tt.increment_generation();

            let probe = tt.probe(&fixture.colliding, fixture.colliding.hash());

            assert!(!is_hit(&probe));
            assert_eq!(slot_index(&tt, probe.slot()), fixture.cluster_idx);
        }

        #[test]
        fn probe_uses_the_second_slot_for_hits_and_misses_when_first_slot_stays_busy() {
            let tt = TranspositionTable::new(0);
            let fixture = ClusterFixture::new(&tt, make_board(START_PLAYER, START_OPPONENT));

            tt.store(
                slot_at(&tt, fixture.cluster_idx + 1),
                &fixture.stored,
                raw_score(100),
                Bound::Lower,
                4,
                sq(10),
                Selectivity::Level1,
                false,
                false,
            );

            mark_slot_in_flight(&tt, fixture.cluster_idx);

            let hit = tt.probe(&fixture.stored, fixture.stored.hash());
            let expected = stable_data(&tt.entries[fixture.cluster_idx + 1], &fixture.stored);
            assert_eq!(hit.data(), Some(expected));
            assert_eq!(slot_index(&tt, hit.slot()), fixture.cluster_idx + 1);

            let probe = tt.probe(&fixture.colliding, fixture.colliding.hash());

            assert!(!is_hit(&probe));
            assert_eq!(slot_index(&tt, probe.slot()), fixture.cluster_idx + 1);
        }

        #[test]
        fn probe_falls_back_to_cluster_head_when_all_slots_are_in_flight() {
            let tt = TranspositionTable::new(0);
            let fixture = ClusterFixture::new(&tt, make_board(START_PLAYER, START_OPPONENT));

            for i in 0..CLUSTER_SIZE {
                mark_slot_in_flight(&tt, fixture.cluster_idx + i);
            }

            let probe = tt.probe(&fixture.colliding, fixture.colliding.hash());

            assert!(!is_hit(&probe));
            assert_eq!(slot_index(&tt, probe.slot()), fixture.cluster_idx);
        }

        #[test]
        fn clear_removes_entries_without_resetting_generation() {
            let clears: [fn(&mut TranspositionTable); 2] =
                [TranspositionTable::clear, |tt| tt.clear_shared()];
            for clear in clears {
                let mut tt = TranspositionTable::new(0);
                let generation = tt.increment_generation();
                let board = make_board(START_PLAYER, START_OPPONENT);
                let key = board.hash();
                let slot = tt.probe(&board, key).slot();

                tt.store(
                    slot,
                    &board,
                    raw_score(100),
                    Bound::Exact,
                    20,
                    sq(10),
                    Selectivity::Level1,
                    false,
                    false,
                );
                assert!(tt.lookup(&board, key).is_some());
                assert!(tt.usage_rate() > 0.0);

                clear(&mut tt);

                assert!(tt.lookup(&board, key).is_none());
                assert_eq!(tt.usage_rate(), 0.0);
                assert_eq!(tt.generation(), generation);
            }
        }

        #[test]
        fn shared_clear_skips_a_busy_slot_and_clears_it_once_stable() {
            let tt = TranspositionTable::new(0);
            let board = make_board(START_PLAYER, START_OPPONENT);
            let key = board.hash();
            let stable_seq = u64::MAX - 1;
            let start = tt.get_cluster_idx(key);
            let other = board.switch_players();
            for (index, position) in [(start, &board), (start + 1, &other)] {
                tt.store(
                    slot_at(&tt, index),
                    position,
                    raw_score(40),
                    Bound::Exact,
                    10,
                    sq(3),
                    Selectivity::None,
                    false,
                    false,
                );
            }
            let busy = &tt.entries[start];
            let sibling = &tt.entries[start + 1];
            let stored = busy.data.load(Ordering::Relaxed);
            busy.seq.store(u64::MAX, Ordering::Relaxed);
            assert!(busy.try_load_snapshot().is_none());
            assert!(tt.lookup(&board, key).is_none());

            tt.clear_shared();
            assert_eq!(busy.seq.load(Ordering::Relaxed), u64::MAX);
            assert_eq!(busy.data.load(Ordering::Relaxed), stored);
            assert!(tt.lookup(&other, key).is_none());
            let sibling_seq = sibling.snapshot_seq();

            busy.seq.store(stable_seq, Ordering::Relaxed);
            assert_eq!(tt.lookup(&board, key).unwrap().score(), raw_score(40));
            tt.clear_shared();
            assert!(tt.lookup(&board, key).is_none());
            assert_eq!(busy.snapshot_seq(), 0);
            assert_eq!(sibling.snapshot_seq(), sibling_seq);
        }

        #[test]
        fn usage_rate_counts_occupied_slots_in_the_sampled_clusters() {
            let tt = TranspositionTable::new(0);
            let board = make_board(START_PLAYER, START_OPPONENT);
            let slot = tt.probe(&board, board.hash()).slot();

            tt.store(
                slot,
                &board,
                raw_score(100),
                Bound::Exact,
                20,
                sq(10),
                Selectivity::Level1,
                false,
                false,
            );

            assert_eq!(tt.usage_rate(), 1.0 / (16.0 * CLUSTER_SIZE as f64));

            // For tables larger than 1024 clusters (step > 1), verify non-zero sample stride.
            let large_tt = TranspositionTable::new(1);
            let step = large_tt.cluster_count as usize / 1024;
            assert!(step > 1);
            let sampled_slot = slot_at(&large_tt, step * CLUSTER_SIZE);
            large_tt.store(
                sampled_slot,
                &board,
                raw_score(100),
                Bound::Exact,
                20,
                sq(10),
                Selectivity::Level1,
                false,
                false,
            );
            assert_eq!(large_tt.usage_rate(), 1.0 / (1024.0 * CLUSTER_SIZE as f64));
        }

        #[test]
        fn penalize_lowers_depth_once_per_observed_entry() {
            let tt = TranspositionTable::new(0);
            let board = make_board(START_PLAYER, START_OPPONENT);
            let key = board.hash();

            tt.store(
                tt.probe(&board, key).slot(),
                &board,
                raw_score(40),
                Bound::Upper,
                10,
                sq(3),
                Selectivity::Level2,
                false,
                false,
            );
            let hit = tt.probe(&board, key);
            let slot = hit.slot();
            let stored = hit.data().expect("stored entry should exist");
            tt.penalize(slot, &board, stored);

            let penalized = tt
                .lookup(&board, key)
                .expect("penalized entry should exist");
            assert_eq!(penalized, TTEntryData { depth: 9, ..stored });

            let seq = slot.0.snapshot_seq();
            tt.penalize(slot, &board, stored);
            assert_eq!(slot.0.snapshot_seq(), seq);
        }

        #[test]
        fn penalize_at_zero_does_not_create_a_cutoff() {
            let tt = TranspositionTable::new(0);
            let board = make_board(START_PLAYER, START_OPPONENT);
            let key = board.hash();
            let slot = tt.probe(&board, key).slot();
            tt.store(
                slot,
                &board,
                raw_score(40),
                Bound::Lower,
                1,
                sq(3),
                Selectivity::Level2,
                false,
                false,
            );
            tt.penalize(slot, &board, tt.lookup(&board, key).unwrap());
            let zero = tt.lookup(&board, key).unwrap();
            assert_eq!(zero.depth(), 0);
            tt.penalize(slot, &board, zero);
            let latest = tt.lookup(&board, key).unwrap();
            assert!(!latest.can_cut(raw_score(40), 1, Selectivity::Level2, false));
            assert_eq!(latest, zero);
        }

        #[test]
        fn duplicate_copies_entries_and_generation_then_stays_independent() {
            let tt = TranspositionTable::new(0);
            let board = make_board(START_PLAYER, START_OPPONENT);
            let generation = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let generation = tt.increment_generation();
                        let slot = tt.probe(&board, board.hash()).slot();
                        tt.store(
                            slot,
                            &board,
                            raw_score(100),
                            Bound::Exact,
                            20,
                            sq(10),
                            Selectivity::None,
                            true,
                            false,
                        );
                        generation
                    })
                    .join()
                    .unwrap()
            });

            // SAFETY: the writer's join orders its stores before the copy.
            let copy = unsafe { tt.duplicate() };
            assert_eq!(copy.generation(), generation);
            assert_eq!(
                copy.lookup(&board, board.hash()),
                tt.lookup(&board, board.hash())
            );
            assert_eq!(copy.increment_generation(), generation + 1);
            assert_eq!(tt.generation(), generation);

            let other = make_board(START_OPPONENT, START_PLAYER);
            let slot = copy.probe(&other, other.hash()).slot();
            copy.store(
                slot,
                &other,
                raw_score(5),
                Bound::Exact,
                1,
                sq(1),
                Selectivity::None,
                false,
                false,
            );
            assert!(copy.lookup(&other, other.hash()).is_some());
            assert!(tt.lookup(&other, other.hash()).is_none());
        }
    }

    #[test]
    fn stale_store_rechecks_depth_and_move_after_intervening_write() {
        let tt = TranspositionTable::new(0);
        let board = Board::new();
        let stale = tt.probe(&board, board.hash()).slot();
        let write = |slot, depth, mv| {
            tt.store(
                slot,
                &board,
                raw_score(50),
                Bound::Lower,
                depth,
                mv,
                Selectivity::None,
                false,
                false,
            )
        };
        write(stale, 12, sq(19));
        let current = tt.probe(&board, board.hash()).slot();
        write(stale, 6, sq(20));
        assert_eq!(stable_data(stale.0, &board).depth(), 12);
        write(stale, 16, sq(26));
        write(current, 18, None);
        let actual = stable_data(stale.0, &board);
        assert_eq!((actual.depth(), actual.best_move()), (18, sq(26)));
    }

    #[test]
    fn occupied_miss_rechecks_the_store_board_before_preserving_a_move() {
        let tt = TranspositionTable::new(0);
        let stored = Board::new();
        let other = stored.switch_players();
        let key = stored.hash();
        let base = tt.get_cluster_idx(key);
        let old = raw_entry_data(50, sq(19), Bound::Lower, 12, Selectivity::None, 0, false);
        for index in base..base + CLUSTER_SIZE {
            tt.entries[index].save(&stored, old);
        }

        let miss = tt.probe(&other, key);
        assert!(!is_hit(&miss));
        let write = |slot, board: &Board| {
            tt.store(
                slot,
                board,
                raw_score(60),
                Bound::Upper,
                13,
                None,
                Selectivity::None,
                false,
                false,
            )
        };
        write(miss.slot(), &stored);
        let updated = stable_data(miss.slot().0, &stored);
        assert_eq!((updated.depth(), updated.best_move()), (13, sq(19)));

        let hit = tt.probe(&stored, key);
        write(hit.slot(), &other);
        assert_eq!(stable_data(hit.slot().0, &other).best_move(), None);
    }
}
