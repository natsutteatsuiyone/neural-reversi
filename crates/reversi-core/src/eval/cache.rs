//! Hash table for caching neural network evaluation results.

mod policy;

use std::hint::{Locality, prefetch_read};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::score::Score;
use crate::util::aligned_buffer::AlignedBuffer;

use self::policy::{EMPTY_ENTRY, WAYS, bucket_count, location, pack, select_way};

/// A 32-byte bucket aligned so it cannot straddle a 64-byte cache line.
#[repr(C, align(32))]
struct Bucket {
    entries: [AtomicU64; WAYS],
}

/// A four-way set-associative cache for neural network evaluation results.
///
/// Each atomic entry packs the low 48 bits of the key above a signed 16-bit
/// score. The reserved score `i16::MIN` marks an empty entry.
///
/// With at least `2^18` entries, the bucket index covers the remaining 16 key
/// bits. Smaller caches can return a hit for a different key.
pub struct EvalCache {
    table: AlignedBuffer<Bucket>,
    mask: u64,
}

impl EvalCache {
    /// Creates a cache of `2^size_log2` entries, rounded up to at least one bucket.
    ///
    /// # Panics
    ///
    /// Panics if `size_log2 >= usize::BITS` or the table's byte size exceeds
    /// `isize::MAX`.
    pub fn new(size_log2: u32) -> Self {
        let bucket_count = bucket_count(size_log2);
        let mask = bucket_count as u64 - 1;

        EvalCache {
            table: AlignedBuffer::from_iter((0..bucket_count).map(|_| Bucket {
                entries: [const { AtomicU64::new(EMPTY_ENTRY) }; WAYS],
            })),
            mask,
        }
    }

    #[cfg(test)]
    fn probe(&self, key: u64) -> Option<Score> {
        self.probe_for_store(key).0
    }

    /// Returns a cached score or evaluates and stores it on a miss.
    /// Concurrent misses may evaluate the same key more than once.
    ///
    /// # Panics
    ///
    /// Panics on a miss if `evaluate` returns a score outside `-Score::INF..=Score::INF`.
    #[inline(always)]
    pub fn get_or_insert_with(&self, key: u64, evaluate: impl FnOnce() -> Score) -> Score {
        let (cached, slot) = self.probe_for_store(key);
        if let Some(score) = cached {
            return score;
        }

        let score = evaluate();
        slot.store(pack(key, score), Ordering::Relaxed);
        score
    }

    /// Returns the matching slot on a hit or the replacement slot on a miss.
    #[inline(always)]
    fn probe_for_store(&self, key: u64) -> (Option<Score>, &AtomicU64) {
        let (index, victim_way) = self.location(key);
        // SAFETY: `location()` masks `index` to `0..self.table.len()`.
        let bucket = unsafe { self.table.get_unchecked(index) };

        // Read all four ways from one cache line to avoid a branch per way.
        let entries: [u64; WAYS] = bucket
            .entries
            .each_ref()
            .map(|entry| entry.load(Ordering::Relaxed));

        let (score, way) = select_way(key, &entries, victim_way);
        // SAFETY: Hit and empty masks only contain bits for existing ways.
        // `location` guarantees the fallback victim is also below `WAYS`.
        (score, unsafe { bucket.entries.get_unchecked(way) })
    }

    /// Prefetches the bucket for `key` into L1 for
    /// [`get_or_insert_with`](Self::get_or_insert_with).
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        let (index, _) = self.location(key);
        // SAFETY: `location()` returns an index in `0..self.table.len()`, so
        // `add(index)` stays within the same allocation.
        let addr = unsafe { self.table.as_ptr().add(index) };
        prefetch_read(addr, Locality::L1);
    }

    #[inline(always)]
    fn location(&self, key: u64) -> (usize, usize) {
        location(key, self.mask)
    }

    /// Clears each slot independently. Concurrent inserts may survive the clear.
    pub fn clear(&self) {
        for bucket in self.table.iter() {
            for entry in &bucket.entries {
                entry.store(EMPTY_ENTRY, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::policy::{KEY_MASK, SCORE_BITS, WAY_BITS};
    use super::*;

    fn colliding_keys() -> (u64, u64) {
        // Same bucket, distinct 48-bit tags.
        (0x1234_0000_0000_0001, 0x1234_0000_0000_0002)
    }

    #[test]
    fn new_allocates_power_of_two_entries_and_masks_indices() {
        let minimum = EvalCache::new(0);
        assert_eq!(minimum.table.len() * WAYS, WAYS);
        assert_eq!(minimum.mask, 0);

        let cache = EvalCache::new(4);
        assert_eq!(cache.table.len(), 4);
        assert_eq!(cache.mask, 3);
        assert_eq!(
            cache.table.as_ptr().addr() % size_of::<Bucket>(),
            0,
            "a bucket must not straddle a cache line"
        );
    }

    #[test]
    #[should_panic(expected = "does not fit usize")]
    fn new_rejects_unrepresentable_size() {
        let _ = EvalCache::new(usize::BITS);
    }

    #[test]
    fn location_uses_rotated_high_key_bits() {
        let cache = EvalCache::new(4);

        for original_index in 0..16u64 {
            let key = original_index << 48;
            let (bucket, _) = cache.location(key);
            assert_eq!(bucket as u64, original_index & 3, "index {original_index}");
        }

        // The eviction way comes from the far end of the rotated key, so it
        // stays independent of the bucket index.
        for way in 0..WAYS as u64 {
            let key = way << (u64::BITS - WAY_BITS - SCORE_BITS);
            let (bucket, victim_way) = cache.location(key);
            assert_eq!(bucket, 0, "way {way}");
            assert_eq!(victim_way as u64, way, "way {way}");
        }
    }

    #[test]
    fn empty_slots_do_not_match_zero_fingerprint_keys() {
        let cache = EvalCache::new(17);

        for key in [0, 0x1234_0000_0000_0000] {
            assert_eq!(cache.probe(key), None, "key {key:#018x}");
        }

        cache.get_or_insert_with(0, || Score::ZERO);
        assert_eq!(cache.probe(0), Some(Score::ZERO));

        cache.clear();
        assert_eq!(cache.probe(0), None);
    }

    #[test]
    fn production_sizes_distinguish_every_key_bit() {
        const MIN_SIZE_LOG2: u32 = WAY_BITS + (u64::BITS - KEY_MASK.count_ones());
        const { assert!(crate::eval::EVAL_CACHE_SIZE_LOG2 >= MIN_SIZE_LOG2) };

        let key = 0x1234_5678_9ABC_DEF0;
        let score = Score::from_raw(100);

        for size_log2 in [MIN_SIZE_LOG2, MIN_SIZE_LOG2 + 1] {
            let cache = EvalCache::new(size_log2);
            cache.get_or_insert_with(key, || score);
            assert_eq!(cache.probe(key), Some(score), "size {size_log2}");

            for bit in 0..u64::BITS {
                let other = key ^ (1_u64 << bit);
                assert_eq!(cache.probe(other), None, "size {size_log2}, bit {bit}");
            }
        }
    }

    #[test]
    fn probe_returns_only_exact_stored_truncated_key() {
        let cache = EvalCache::new(4);
        let (stored_key, colliding_key) = colliding_keys();
        let score = Score::from_raw(-1234);

        assert_eq!(
            cache.location(stored_key).0,
            cache.location(colliding_key).0
        );
        cache.get_or_insert_with(stored_key, || score);

        assert_eq!(cache.probe(stored_key), Some(score));
        assert_eq!(cache.probe(colliding_key), None);
        assert_eq!(cache.probe(0x9876_0000_0000_0001), None);
    }

    #[test]
    fn insert_retains_two_entries_on_bucket_collision() {
        let cache = EvalCache::new(4);
        let (old_key, new_key) = colliding_keys();

        cache.get_or_insert_with(old_key, || Score::from_raw(11));
        cache.get_or_insert_with(new_key, || Score::from_raw(22));

        assert_eq!(cache.probe(old_key), Some(Score::from_raw(11)));
        assert_eq!(cache.probe(new_key), Some(Score::from_raw(22)));
    }

    #[test]
    fn insert_evicts_only_the_victim_way_when_bucket_is_full() {
        for expected_victim in 0..WAYS {
            let cache = EvalCache::new(0);
            let initial_keys = [1_u64, 2, 3, 4];
            for (way, &key) in initial_keys.iter().enumerate() {
                cache.get_or_insert_with(key, || Score::from_raw((way as i32 + 1) * 10));
            }

            let new_key = ((expected_victim as u64) << (u64::BITS - WAY_BITS - SCORE_BITS)) | 5;
            assert_eq!(cache.location(new_key), (0, expected_victim));

            let new_score = Score::from_raw(99);
            assert_eq!(cache.get_or_insert_with(new_key, || new_score), new_score);
            assert_eq!(cache.probe(new_key), Some(new_score));

            for (way, &key) in initial_keys.iter().enumerate() {
                let expected = if way == expected_victim {
                    None
                } else {
                    Some(Score::from_raw((way as i32 + 1) * 10))
                };
                assert_eq!(
                    cache.probe(key),
                    expected,
                    "victim {expected_victim}, way {way}"
                );
            }
        }
    }

    #[test]
    fn get_or_insert_with_evaluates_only_on_a_miss() {
        let cache = EvalCache::new(4);
        let calls = std::cell::Cell::new(0);
        let key = 0x1234_5678_9ABC_DEF0;

        let first = cache.get_or_insert_with(key, || {
            calls.set(calls.get() + 1);
            Score::from_raw(123)
        });
        let second = cache.get_or_insert_with(key, || {
            calls.set(calls.get() + 1);
            Score::from_raw(456)
        });

        assert_eq!(first, Score::from_raw(123));
        assert_eq!(second, first);
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn score_round_trips_across_signed_16_bit_cache_encoding() {
        let cache = EvalCache::new(5);
        let cases = [
            (0x0001_0000_0000_0001, -Score::INF.value()),
            (0x0002_0000_0000_0002, -1),
            (0x0003_0000_0000_0003, 0),
            (0x0004_0000_0000_0004, 1),
            (0x0005_0000_0000_0005, Score::INF.value()),
        ];

        for (key, raw_score) in cases {
            let score = Score::from_raw(raw_score);
            cache.get_or_insert_with(key, || score);
            assert_eq!(cache.probe(key), Some(score), "key {key:#018x}");
        }
    }

    #[test]
    #[should_panic(expected = "cache score must be within the Score sentinel range")]
    fn insert_rejects_scores_outside_the_scaled_score_domain() {
        let cache = EvalCache::new(4);
        cache.get_or_insert_with(1, || -Score::INF - 1);
    }

    #[test]
    fn invalid_evaluation_leaves_existing_entries_unchanged() {
        let cache = EvalCache::new(0);
        for key in 1..=4 {
            cache.get_or_insert_with(key, || Score::from_raw(key as i32));
        }

        for invalid in [Score::INF + 1, Score::ZERO + i32::MAX] {
            assert!(std::panic::catch_unwind(|| cache.get_or_insert_with(5, || invalid)).is_err());
            assert_eq!(cache.probe(5), None);
            for key in 1..=4 {
                assert_eq!(cache.probe(key), Some(Score::from_raw(key as i32)));
            }
        }
    }

    #[test]
    fn concurrent_misses_for_one_key_can_leave_two_ways_and_first_match_wins() {
        let cache = EvalCache::new(0);
        let (first_key, other_key) = colliding_keys();
        let first_score = Score::from_raw(11);
        let second_score = Score::from_raw(22);

        std::thread::scope(|scope| {
            let (started, waiting) = std::sync::mpsc::channel();
            let (publish, resume) = std::sync::mpsc::channel();
            let cache = &cache;
            let slow = scope.spawn(move || {
                cache.get_or_insert_with(first_key, || {
                    started.send(()).unwrap();
                    resume.recv().unwrap();
                    first_score
                })
            });
            waiting.recv().unwrap();
            cache.get_or_insert_with(other_key, || Score::ZERO);
            assert_eq!(
                cache.get_or_insert_with(first_key, || second_score),
                second_score
            );
            publish.send(()).unwrap();
            assert_eq!(slow.join().unwrap(), first_score);
        });

        let words = &cache.table[0].entries;
        assert_eq!(
            words[0].load(Ordering::Relaxed),
            pack(first_key, first_score)
        );
        assert_eq!(
            words[1].load(Ordering::Relaxed),
            pack(first_key, second_score)
        );
        assert_eq!(
            cache.get_or_insert_with(first_key, || panic!("duplicate hit must not evaluate")),
            first_score
        );
    }

    #[test]
    fn clear_removes_all_stored_entries_and_resets_backing_slots() {
        let cache = EvalCache::new(4);
        let keys: [u64; 16] = std::array::from_fn(|i| ((i as u64) << 48) | i as u64);

        for (idx, &key) in keys.iter().enumerate() {
            cache.get_or_insert_with(key, || Score::from_raw((idx as i32 + 1) * 100));
        }
        for &key in &keys {
            assert!(cache.probe(key).is_some(), "precondition key {key:#018x}");
        }

        cache.clear();

        for bucket in cache.table.iter() {
            for entry in &bucket.entries {
                assert_eq!(entry.load(Ordering::Relaxed), EMPTY_ENTRY);
            }
        }
        for &key in &keys {
            assert_eq!(cache.probe(key), None, "key {key:#018x}");
        }
    }
}
