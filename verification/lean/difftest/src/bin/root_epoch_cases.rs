#[allow(dead_code)]
#[path = "../../../../../crates/reversi-core/src/util/align.rs"]
pub mod align;

mod util {
    pub(crate) use crate::align;
}

#[path = "../../../../../crates/reversi-core/src/search"]
mod search {
    #[path = "threading/root_epoch.rs"]
    mod root_epoch;

    pub(super) fn cases() {
        use std::sync::atomic::Ordering;

        use root_epoch::RootEpochState;

        for seed in [0, 254, u64::from(u32::MAX) - 1, u64::MAX - 5] {
            let state = RootEpochState::new();
            state.as_atomic().store(seed, Ordering::Relaxed);
            let mut last = None;
            for _ in 0..5 {
                let previous = state.as_atomic().load(Ordering::Relaxed);
                let epoch = state.publish_next(|_| assert_eq!(state.poll_active(last), None));
                assert_eq!(
                    root_epoch::RootEpoch::from_raw_active(epoch.get()),
                    Some(epoch)
                );
                assert_eq!(state.poll_active(last), Some(epoch));
                assert_eq!(state.poll_active(Some(epoch)), None);
                assert!(state.is_active(epoch));
                state.finish(epoch);
                assert!(!state.is_active(epoch));
                let idle = state.as_atomic().load(Ordering::Relaxed);
                println!("{previous} {} {idle}", epoch.get());
                last = Some(epoch);
            }
        }
    }
}

fn main() {
    search::cases();
}
