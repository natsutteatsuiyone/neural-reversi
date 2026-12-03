//! Epoch of the endgame root search shared by the threads of a pool.
//!
//! The word is odd while a root search runs and even between searches. Each
//! thread searching the root is bound to the epoch it joined and stops when
//! the word changes, so the first thread to complete the root stops the
//! others with one store.

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::util::align::Align64;

/// Epoch of one root search; always odd.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::search) struct RootEpoch(NonZeroU64);

impl RootEpoch {
    /// Returns the epoch a thread's binding word holds, or `None` for 0, the
    /// unbound marker.
    #[inline(always)]
    pub(super) fn from_raw_active(raw: u64) -> Option<Self> {
        debug_assert!(raw == 0 || (raw & 1) == 1, "bound root epoch must be odd");
        NonZeroU64::new(raw).map(Self)
    }

    #[inline(always)]
    pub(in crate::search) fn get(self) -> u64 {
        self.0.get()
    }
}

/// The shared epoch word.
///
/// Cache-padded: every searching thread reads it at each stop check.
pub(in crate::search) struct RootEpochState(Align64<AtomicU64>);

impl RootEpochState {
    pub(in crate::search) fn new() -> Self {
        Self(Align64(AtomicU64::new(0)))
    }

    /// Starts the next epoch, calling `prepare` with it before any thread
    /// can observe it.
    ///
    /// Callers serialize this with [`finish`](Self::finish).
    #[inline]
    pub(in crate::search) fn publish_next(&self, prepare: impl FnOnce(RootEpoch)) -> RootEpoch {
        let current = self.0.load(Ordering::Relaxed);
        let next = current.wrapping_add(1) | 1;
        let epoch = RootEpoch(NonZeroU64::new(next).expect("odd u64 is non-zero"));
        prepare(epoch);
        self.0.store(epoch.get(), Ordering::Release);
        epoch
    }

    /// Ends `epoch`, which must be the running one, stopping the threads
    /// bound to it.
    pub(in crate::search) fn finish(&self, epoch: RootEpoch) {
        self.0.store(epoch.get().wrapping_add(1), Ordering::Release);
    }

    /// Returns the running epoch, or `None` when no search is running or the
    /// running epoch is `last_seen`.
    #[inline]
    pub(in crate::search) fn poll_active(&self, last_seen: Option<RootEpoch>) -> Option<RootEpoch> {
        let raw = self.0.load(Ordering::Acquire);
        if (raw & 1) == 0 {
            return None;
        }
        let nz = NonZeroU64::new(raw)?;
        (Some(nz) != last_seen.map(|epoch| epoch.0)).then_some(RootEpoch(nz))
    }

    /// Returns `true` while `epoch` is the running epoch.
    #[inline]
    pub(in crate::search) fn is_active(&self, epoch: RootEpoch) -> bool {
        self.0.load(Ordering::Acquire) == epoch.get()
    }

    /// Returns the raw word, for stop checks that keep the bound epoch in a
    /// local.
    #[inline(always)]
    pub(in crate::search) fn as_atomic(&self) -> &AtomicU64 {
        &self.0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_advances_through_odd_active_and_even_idle_states() {
        let state = RootEpochState::new();
        assert_eq!(state.poll_active(None), None);

        let first = state.publish_next(|epoch| {
            assert_eq!(epoch.get() & 1, 1);
            assert_eq!(state.poll_active(None), None);
        });
        assert!(state.is_active(first));
        assert_eq!(state.poll_active(None), Some(first));
        assert_eq!(state.poll_active(Some(first)), None);

        state.finish(first);
        assert!(!state.is_active(first));
        assert_eq!(state.poll_active(None), None);

        let second = state.publish_next(|epoch| {
            assert_eq!(epoch.get(), first.get() + 2);
            assert_eq!(state.poll_active(Some(first)), None);
        });
        assert_eq!(state.poll_active(Some(first)), Some(second));
        assert!(!state.is_active(first));
        assert!(state.is_active(second));
    }
}
