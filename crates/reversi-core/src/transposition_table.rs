//! Transposition table for caching search results.
//!
//! Each entry stores the full board plus packed search metadata, so hash-index
//! collisions only affect replacement and never produce a false hit.

use crate::board::Board;
use crate::constants::CACHE_LINE_SIZE;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::node_type::NodeType;
use crate::square::Square;
use crate::types::Depth;
use crate::util::aligned_buffer::{AlignedBuffer, Zeroable};
use std::{
    fmt,
    hint::{Locality, prefetch_read},
    mem,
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
    /// Score is the exact minimax value.
    Exact = 3,
}

impl Bound {
    /// Classifies a search result into a [`Bound`] type.
    ///
    /// - [`Bound::Lower`] if `best_score >= beta` (fail-high).
    /// - [`Bound::Exact`] if `alpha < best_score < beta` and node is PV.
    /// - [`Bound::Upper`] otherwise (fail-low or non-PV exact-ish value).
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

/// A borrowed handle to one entry of a [`TranspositionTable`].
///
/// Pass it back to the table that issued it: `store` stamps the entry with
/// the generation of the table it is called on.
#[derive(Clone, Copy)]
pub struct TTSlot<'tt>(&'tt TTEntry);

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
        /// The data of the entry.
        data: TTEntryData,
        /// The slot of the entry.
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

const _: () = assert!(mem::size_of::<TTEntryData>() == 8);
const _: () = assert!(CLUSTER_SIZE == 2);
const _: () = assert!(CLUSTER_BYTE_SIZE == CACHE_LINE_SIZE);
const _: () = assert!(mem::size_of::<TTSlot<'_>>() == mem::size_of::<usize>());
const _: () = assert!(mem::size_of::<Option<TTSlot<'_>>>() == mem::size_of::<usize>());

/// [`TTEntryData::best_move`] value of an entry without a best move.
const NO_MOVE: u8 = u8::MAX;

/// [`TTEntryData::flags`] bit set by an endgame search.
const FLAG_ENDGAME: u8 = 1;

/// [`TTEntryData::flags`] bit set by a node that was a PV node or found the
/// flag set on its own entry.
const FLAG_PV: u8 = 2;

impl TTEntryData {
    #[inline(always)]
    fn to_u64(self) -> u64 {
        // SAFETY: TTEntryData is #[repr(C)], 8 bytes, no padding.
        unsafe { mem::transmute(self) }
    }

    #[inline(always)]
    fn from_u64(raw: u64) -> Self {
        // SAFETY: TTEntryData is #[repr(C)] with no padding (static-asserted
        // to be exactly 8 bytes), so every u64 bit pattern maps to a valid
        // instance whose individual integer fields accept all bit patterns.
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

    /// Creates a new `TTEntryData` with a substituted best move.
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
        // SAFETY: bound was stored from a valid Bound enum discriminant (0–3).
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

    /// Returns `true` if this position has been on a principal variation.
    #[inline(always)]
    pub fn is_pv(&self) -> bool {
        self.flags & FLAG_PV != 0
    }

    /// Returns whether this entry allows an immediate return in a null-window
    /// search with target `beta`.
    ///
    /// The entry must satisfy all of:
    /// - `require_endgame_entry` is `false`, or the entry was stored by an
    ///   endgame search.
    /// - The entry's depth is at least `depth`.
    /// - The entry's selectivity is at least `selectivity` (numerically
    ///   greater-or-equal — `Selectivity::None` is the most conservative).
    /// - The bound covers `beta`: a lower/exact bound when `score >= beta`
    ///   (fail-high), or an upper/exact bound when `score < beta` (fail-low).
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

    /// Returns `true` if the entry contains initialized metadata.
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

/// Branchless equality of two `(player, opponent)` bit pairs.
#[inline(always)]
fn same_board_bits(lhs_player: u64, lhs_opponent: u64, rhs_player: u64, rhs_opponent: u64) -> bool {
    ((lhs_player ^ rhs_player) | (lhs_opponent ^ rhs_opponent)) == 0
}

impl TTEntry {
    /// Weight applied to the generation age difference in the replacement score.
    const AGE_WEIGHT: i32 = 8;

    /// 7-bit generation mask for the generation ring.
    const GENERATION_MASK: u8 = 0x7F;

    /// Retry budget for the save CAS loop when another writer wins the race.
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

    /// Fast read path used by [`TranspositionTable::lookup`].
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
    /// most two plies (four with higher selectivity), or generation changed. If
    /// `data` has no best move, the existing move is preserved for same-board
    /// non-exact updates. When the resulting entry is identical to the stored
    /// same-board entry, the write is skipped without taking the SeqLock.
    ///
    /// A write can be dropped if every attempt contends with another writer.
    #[inline(always)]
    pub(crate) fn save(&self, board: &Board, data: TTEntryData) {
        let new_player = board.player().bits();
        let new_opponent = board.opponent().bits();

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
            let should_replace = !same_board
                // Tolerate up to 2 plies of depth regression (4 for a higher-selectivity
                // result) so aspiration re-searches and nearby-depth revisits can still
                // overwrite the slot.
                || data.depth as u32 + 2 >= stored_data.depth()
                || (data.selectivity > stored_data.selectivity().as_u8()
                    && data.depth as u32 + 4 >= stored_data.depth())
                || data.generation != stored_data.generation();

            if !should_replace {
                return;
            }

            let write_data = if has_best_move || !same_board {
                data
            } else {
                data.with_best_move_of(stored_data)
            };

            // Avoid taking the SeqLock and bouncing the cache line on a no-op update.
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
    /// Test helper: SeqLock sequence of the current stable snapshot.
    fn snapshot_seq(&self) -> u64 {
        self.try_load_snapshot().unwrap().2
    }

    /// Test helper: data of the current stable snapshot.
    fn snapshot_data(&self) -> TTEntryData {
        self.try_load_snapshot().unwrap().3
    }
}

/// Shared transposition table.
pub struct TranspositionTable {
    /// Flat array of [`TTEntry`] values grouped into fixed-size clusters.
    entries: AlignedBuffer<TTEntry>,
    /// Number of [`TTEntry`] clusters in the table.
    cluster_count: u64,
    /// Generation counter for entry aging (incremented each search).
    generation: AtomicU8,
}

impl TranspositionTable {
    /// Retry budget for `probe` when every slot in the cluster is in-flight.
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
        let mut entries = AlignedBuffer::<TTEntry>::zeroed(len);
        // SAFETY: the buffers are disjoint and equally sized. The caller orders
        // writes to the source before or after the copy.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.entries.as_ptr(),
                entries.as_mut_slice().as_mut_ptr(),
                len,
            );
        }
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
        // `cluster_idx + 1` are both in bounds (CLUSTER_SIZE == 2, asserted above).
        let entry0 = unsafe { self.entries.get_unchecked(cluster_idx) };
        if let Some(data) = entry0.read_for_lookup(board_player, board_opponent) {
            return Some(data);
        }

        let entry1 = unsafe { self.entries.get_unchecked(cluster_idx + 1) };
        entry1.read_for_lookup(board_player, board_opponent)
    }

    /// Probes the cluster for `board`.
    ///
    /// On miss, returns the first unused slot if one exists; otherwise returns
    /// the slot with the lowest replacement score (`depth - AGE_WEIGHT * relative_age`).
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
                Some((player, opponent, _seq, tt_data)) => {
                    if !tt_data.is_occupied() {
                        return TTProbeResult::Miss {
                            slot: TTSlot(entry0),
                        };
                    }
                    if same_board_bits(player, opponent, board_player, board_opponent) {
                        return TTProbeResult::Hit {
                            data: tt_data,
                            slot: TTSlot(entry0),
                        };
                    }

                    slot0_victim = Some(tt_data);
                }
                None => saw_in_flight_writer = true,
            }

            match entry1.try_load_snapshot() {
                Some((player, opponent, _seq, tt_data)) => {
                    if !tt_data.is_occupied() {
                        return TTProbeResult::Miss {
                            slot: TTSlot(entry1),
                        };
                    }
                    if same_board_bits(player, opponent, board_player, board_opponent) {
                        return TTProbeResult::Hit {
                            data: tt_data,
                            slot: TTSlot(entry1),
                        };
                    }

                    let replace_entry = if let Some(slot0_data) = slot0_victim {
                        // Replacement scoring is only needed when both stable
                        // slots are occupied misses. Hits and empty-slot misses
                        // avoid the generation load entirely.
                        let generation = self.generation();
                        if tt_data.replacement_score(generation)
                            < slot0_data.replacement_score(generation)
                        {
                            entry1
                        } else {
                            entry0
                        }
                    } else {
                        entry1
                    };

                    last_stable_victim = Some(replace_entry);
                    if !saw_in_flight_writer {
                        return TTProbeResult::Miss {
                            slot: TTSlot(replace_entry),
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
            slot: TTSlot(last_stable_victim.unwrap_or(entry0)),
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
        slot.0.save(board, data);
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
mod tests;
