//! Table of the endgame child positions being searched.
//!
//! A move loop searches a fresh sibling before a child another thread is
//! searching, as in ABDADA, and joins the busy child with the fewest
//! searchers once no fresh sibling is left. Each slot packs a hash tag with
//! the number of threads searching that position. Counts only guide the move
//! order: a full bucket or a lost race leaves the claimant untracked, and
//! boards with identical tags in one bucket share a count.

use std::sync::atomic::{AtomicU64, Ordering};

const BUCKETS: usize = 1 << 14;
const WAYS: usize = 4;

const _: () = assert!(BUCKETS.is_power_of_two());

/// Value of an unclaimed slot; tags are nonzero, so no claimed slot equals it.
const EMPTY: u64 = 0;

/// Bits of a slot counting the threads searching its position. A count that
/// reaches this value stops growing: later searchers go untracked.
const COUNT_MASK: u64 = 0xFF;

/// Bits of a slot holding the tag of its position.
const TAG_MASK: u64 = !COUNT_MASK;

/// Returns the nonzero tag of `hash`.
#[inline(always)]
fn tag_of(hash: u64) -> u64 {
    let t = hash & TAG_MASK;
    if t == 0 { 1 << 8 } else { t }
}

/// Removes one searcher of `tag` from `slot`, emptying the slot when the
/// last one leaves.
#[inline]
fn decrement_slot(slot: &AtomicU64, tag: u64) {
    loop {
        let val = slot.load(Ordering::Relaxed);
        let count = val & COUNT_MASK;
        if (val & TAG_MASK) != tag || count == 0 {
            break;
        }
        let next = if count == 1 { EMPTY } else { val - 1 };
        if slot
            .compare_exchange_weak(val, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            break;
        }
    }
}

enum SlotLookup<'a> {
    Hit(&'a AtomicU64, u64),
    Empty(&'a AtomicU64),
    Full,
}

/// Hash-indexed buckets counting the threads that search each child position.
pub(in crate::search) struct InFlightTable {
    buckets: Box<[[AtomicU64; WAYS]; BUCKETS]>,
}

/// A thread's entry among the searchers of a position; dropping it removes
/// the thread from the count.
#[must_use]
pub(in crate::search) struct Claim<'a> {
    slot: Option<(&'a AtomicU64, u64)>,
}

impl<'a> Claim<'a> {
    /// Returns a claim that advertises nothing: claims are off, the bucket is
    /// full, the count is saturated, or a race for the slot was lost.
    #[inline(always)]
    pub(in crate::search) const fn untracked() -> Self {
        Self { slot: None }
    }

    #[inline(always)]
    fn owned(slot: &'a AtomicU64, tag: u64) -> Self {
        Self {
            slot: Some((slot, tag)),
        }
    }

    /// Removes the thread from the count now instead of on drop.
    #[inline]
    pub(in crate::search) fn release(&mut self) {
        if let Some((slot, tag)) = self.slot.take() {
            decrement_slot(slot, tag);
        }
    }

    #[cfg(test)]
    fn is_owned(&self) -> bool {
        self.slot.is_some()
    }
}

impl Drop for Claim<'_> {
    #[inline]
    fn drop(&mut self) {
        self.release();
    }
}

/// Result of claiming a position that no thread should be searching yet.
#[must_use]
pub(in crate::search) enum FreshClaim<'a> {
    /// No thread was seen searching the position. The claim is untracked
    /// when the table could not record it.
    Acquired(Claim<'a>),
    /// Another thread is searching the position.
    Busy,
}

impl InFlightTable {
    pub(super) fn new() -> Self {
        let buckets: Box<[[AtomicU64; WAYS]]> = (0..BUCKETS)
            .map(|_| std::array::from_fn(|_| AtomicU64::new(EMPTY)))
            .collect();
        let buckets: Box<[[AtomicU64; WAYS]; BUCKETS]> = buckets
            .try_into()
            .unwrap_or_else(|_| unreachable!("allocated exactly BUCKETS entries"));
        Self { buckets }
    }

    /// Returns `true` when no thread is recorded as searching any position.
    #[cfg(test)]
    pub(super) fn is_idle(&self) -> bool {
        self.buckets
            .iter()
            .flatten()
            .all(|slot| slot.load(Ordering::Relaxed) == EMPTY)
    }

    #[inline(always)]
    fn bucket(&self, hash: u64) -> &[AtomicU64; WAYS] {
        let idx = hash as usize & (BUCKETS - 1);
        &self.buckets[idx]
    }

    #[inline(always)]
    fn lookup_slot(&self, hash: u64, tag: u64) -> SlotLookup<'_> {
        let mut empty_slot: Option<&AtomicU64> = None;
        for slot in self.bucket(hash) {
            let val = slot.load(Ordering::Relaxed);
            if (val & TAG_MASK) == tag {
                return SlotLookup::Hit(slot, val);
            }
            if val == EMPTY && empty_slot.is_none() {
                empty_slot = Some(slot);
            }
        }
        empty_slot.map_or(SlotLookup::Full, SlotLookup::Empty)
    }

    /// Returns the number of tracked threads searching the position with
    /// `hash`.
    #[inline]
    pub(super) fn active_count(&self, hash: u64) -> u8 {
        let tag = tag_of(hash);
        for slot in self.bucket(hash) {
            let val = slot.load(Ordering::Relaxed);
            if (val & TAG_MASK) == tag {
                return (val & COUNT_MASK) as u8;
            }
        }
        0
    }

    /// Claims the position with `hash` unless a thread is already searching
    /// it.
    ///
    /// A busy position is detected by reading alone, without taking the
    /// cache line from the threads that own it.
    #[inline]
    pub(super) fn claim_fresh(&self, hash: u64) -> FreshClaim<'_> {
        let tag = tag_of(hash);
        match self.lookup_slot(hash, tag) {
            SlotLookup::Hit(_, _) => FreshClaim::Busy,
            SlotLookup::Full => FreshClaim::Acquired(Claim::untracked()),
            SlotLookup::Empty(slot) => {
                match slot.compare_exchange(EMPTY, tag | 1, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => FreshClaim::Acquired(Claim::owned(slot, tag)),
                    Err(cur) if (cur & TAG_MASK) == tag => FreshClaim::Busy,
                    Err(_) => FreshClaim::Acquired(Claim::untracked()),
                }
            }
        }
    }

    /// Adds the calling thread to the searchers of the position with `hash`,
    /// whether or not other threads are searching it.
    #[inline]
    pub(super) fn enter(&self, hash: u64) -> Claim<'_> {
        let tag = tag_of(hash);
        match self.lookup_slot(hash, tag) {
            SlotLookup::Hit(slot, val) => {
                let count = val & COUNT_MASK;
                if count == 0 || count == COUNT_MASK {
                    return Claim::untracked();
                }
                if slot
                    .compare_exchange(val, val + 1, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    Claim::owned(slot, tag)
                } else {
                    Claim::untracked()
                }
            }
            SlotLookup::Full => Claim::untracked(),
            SlotLookup::Empty(slot) => {
                match slot.compare_exchange(EMPTY, tag | 1, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => Claim::owned(slot, tag),
                    Err(_) => Claim::untracked(),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_way_bucket_tracks_multiple_claims_and_counts() {
        let table = InFlightTable::new();
        let FreshClaim::Acquired(mut owner1) = table.claim_fresh(42) else {
            panic!("empty bucket must acquire");
        };
        assert!(owner1.is_owned());
        assert_eq!(table.active_count(42), 1);
        assert!(matches!(table.claim_fresh(42), FreshClaim::Busy));

        let owner2 = table.enter(42);
        assert!(owner2.is_owned());
        assert_eq!(table.active_count(42), 2);

        let FreshClaim::Acquired(other) = table.claim_fresh(42 + BUCKETS as u64) else {
            panic!("second way must acquire");
        };
        assert!(other.is_owned());
        assert_eq!(table.active_count(42), 2);
        assert_eq!(table.active_count(42 + BUCKETS as u64), 1);

        owner1.release();
        assert!(!owner1.is_owned());
        assert_eq!(table.active_count(42), 1);
        assert!(matches!(table.claim_fresh(42), FreshClaim::Busy));
        drop(owner1);
        assert_eq!(table.active_count(42), 1);

        drop(owner2);
        assert_eq!(table.active_count(42), 0);
        assert!(matches!(
            table.claim_fresh(42),
            FreshClaim::Acquired(ref c) if c.is_owned()
        ));
        drop(other);
    }

    #[test]
    fn released_claim_cannot_decrement_a_reused_slot() {
        let table = InFlightTable::new();
        let hash = 42;
        let mut first = table.enter(hash);
        assert!(first.is_owned());
        first.release();
        assert_eq!(table.active_count(hash), 0);

        let replacement = table.enter(hash);
        assert!(replacement.is_owned());
        first.release();
        assert_eq!(table.active_count(hash), 1);
        drop(first);
        assert_eq!(table.active_count(hash), 1);

        drop(replacement);
        assert_eq!(table.active_count(hash), 0);
    }

    #[test]
    fn full_bucket_returns_untracked_until_a_way_is_released() {
        let table = InFlightTable::new();
        let stride = BUCKETS as u64;
        let held: Vec<_> = (0..WAYS)
            .map(|w| table.enter(7 + (w as u64) * stride))
            .collect();
        assert!(held.iter().all(Claim::is_owned));

        let overflow_hash = 7 + (WAYS as u64) * stride;
        let FreshClaim::Acquired(overflow) = table.claim_fresh(overflow_hash) else {
            panic!("full bucket with distinct tag must not report Busy");
        };
        assert!(!overflow.is_owned());
        assert!(!table.enter(overflow_hash).is_owned());

        drop(held.into_iter().next().unwrap());
        assert!(matches!(
            table.claim_fresh(overflow_hash),
            FreshClaim::Acquired(ref c) if c.is_owned()
        ));
    }

    #[test]
    fn zero_hash_maps_to_nonzero_tag_distinct_from_empty() {
        let table = InFlightTable::new();
        let FreshClaim::Acquired(owner) = table.claim_fresh(0) else {
            panic!("zero hash must acquire an empty bucket");
        };
        assert!(owner.is_owned());
        assert_eq!(table.active_count(0), 1);
        assert!(matches!(table.claim_fresh(0), FreshClaim::Busy));

        drop(owner);
        assert_eq!(table.active_count(0), 0);
    }

    #[test]
    fn saturating_entry_count_stops_at_count_mask() {
        let table = InFlightTable::new();
        let hash = 0x1234_5678_9ABC_DEF0;
        let claims: Vec<_> = (0..COUNT_MASK).map(|_| table.enter(hash)).collect();
        assert!(claims.iter().all(Claim::is_owned));
        assert_eq!(table.active_count(hash), COUNT_MASK as u8);
        assert!(!table.enter(hash).is_owned());

        drop(claims);
        assert_eq!(table.active_count(hash), 0);
    }
}
