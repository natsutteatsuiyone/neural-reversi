use std::sync::Arc;

mod search {
    pub(crate) mod threading {
        #[path = "@ABORT_SOURCE@"]
        mod abort;
        pub(crate) use abort::AbortState;
    }
    #[path = "@STOP_SOURCE@"]
    mod stop;
    pub use stop::StopToken;
}

mod board {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Board(pub u8);
}

mod scripted_sync {
    use std::cell::{Cell, RefCell, RefMut};
    use std::collections::VecDeque;
    use std::ops::{Deref, DerefMut};
    use std::time::Duration;

    use crate::search::StopToken;

    #[derive(Default)]
    pub struct Mutex<T>(RefCell<T>);

    impl<T: Copy> Mutex<T> {
        pub fn new(value: T) -> Self {
            Self(RefCell::new(value))
        }

        pub fn snapshot(&self) -> T {
            *self.0.borrow()
        }
    }

    pub struct MutexGuard<'a> {
        busy: RefMut<'a, bool>,
        observed_free: Cell<bool>,
    }

    impl Mutex<bool> {
        pub fn lock(&self) -> Result<MutexGuard<'_>, ()> {
            Ok(MutexGuard {
                busy: self.0.borrow_mut(),
                observed_free: Cell::new(false),
            })
        }
    }

    impl Deref for MutexGuard<'_> {
        type Target = bool;

        fn deref(&self) -> &bool {
            self.observed_free.set(!*self.busy);
            &self.busy
        }
    }

    impl DerefMut for MutexGuard<'_> {
        fn deref_mut(&mut self) -> &mut bool {
            EVENTS.with_borrow_mut(|events| {
                events.push(Event::Write {
                    observed_free: self.observed_free.get(),
                });
            });
            &mut self.busy
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum Event {
        Write { observed_free: bool },
        NotifyAll,
        NotifyOne,
    }

    pub struct Wake {
        pub busy: bool,
        pub stop: Option<StopToken>,
    }

    thread_local! {
        static WAKES: RefCell<VecDeque<Wake>> = RefCell::default();
        static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
    }

    pub fn schedule(wakes: Vec<Wake>) {
        WAKES.with(|w| *w.borrow_mut() = wakes.into());
        EVENTS.with_borrow_mut(Vec::clear);
    }

    pub fn consumed() {
        WAKES.with(|w| assert!(w.borrow().is_empty(), "skipped a required wait"));
    }

    pub fn take_events() -> Vec<Event> {
        EVENTS.take()
    }

    #[derive(Default)]
    pub struct Condvar;

    impl Condvar {
        fn scripted_wake<'a>(&self, mut guard: MutexGuard<'a>, timed: bool) -> MutexGuard<'a> {
            assert!(*guard, "wait without observing a busy turn");
            let wake = WAKES.with(|w| w.borrow_mut().pop_front().expect("unexpected wait"));
            if let Some(stop) = wake.stop {
                stop.stop();
                assert!(!wake.busy || timed, "stop without release requires a timeout");
            }
            *guard.busy = wake.busy;
            guard.observed_free.set(false);
            guard
        }

        pub fn wait<'a>(&self, guard: MutexGuard<'a>) -> Result<MutexGuard<'a>, ()> {
            Ok(self.scripted_wake(guard, false))
        }

        pub fn wait_timeout<'a>(
            &self,
            guard: MutexGuard<'a>,
            duration: Duration,
        ) -> Result<(MutexGuard<'a>, ()), ()> {
            assert!(duration > Duration::ZERO, "stop polling must not busy-spin");
            Ok((self.scripted_wake(guard, true), ()))
        }

        pub fn notify_all(&self) {
            EVENTS.with_borrow_mut(|events| events.push(Event::NotifyAll));
        }

        pub fn notify_one(&self) {
            EVENTS.with_borrow_mut(|events| events.push(Event::NotifyOne));
        }
    }
}

mod transposition_table {
    use std::cell::Cell;
    use std::sync::Arc;
    use crate::engine::turn::TurnState;

    pub struct TranspositionTable {
        pub owner: Arc<TurnState>,
        pub copies: Arc<Cell<u32>>,
    }

    impl TranspositionTable {
        pub unsafe fn duplicate(&self) -> Self {
            assert!(self.owner.probe_busy(), "copy without the owner's turn");
            self.copies.set(self.copies.get() + 1);
            Self { owner: Arc::clone(&self.owner), copies: Arc::clone(&self.copies) }
        }
    }
}

mod engine {
    #[path = "../turn.rs"]
    pub(crate) mod turn;
    #[path = "../shared_table.rs"]
    mod shared_table;

    pub fn check() {
        turn::probe();
        shared_table::probe();
    }
}

fn main() {
    engine::check();
}

// TURN_APPEND
impl TurnState {
    pub(crate) fn probe_busy(&self) -> bool {
        self.busy.snapshot()
    }

    fn with_initial_busy(busy: bool) -> Arc<Self> {
        Arc::new(Self {
            busy: Mutex::new(busy),
            freed: Condvar::default(),
        })
    }
}

pub(super) fn probe() {
    use crate::scripted_sync::{Event, Wake, consumed, schedule, take_events};
    let check_acquisition = || {
        assert!(take_events() == [Event::Write { observed_free: true }],
            "acquisition must use the guard that observed free");
    };
    let check_release = || {
        assert!(matches!(take_events().as_slice(), [Event::Write { .. }, Event::NotifyAll]),
            "drop must clear busy then notify all waiters");
    };
    let state = Arc::new(TurnState::default());
    let other = Arc::new(TurnState::default());
    schedule(vec![]);
    let turn = state.wait();
    assert!(state.probe_busy(), "acquired turn must be busy");
    check_acquisition();
    assert!(turn.belongs_to(&state));
    assert!(!turn.belongs_to(&other), "turn matched a foreign owner");
    drop(turn);
    assert!(!state.probe_busy(), "dropped turn must be free");
    check_release();

    for spurious in 0..4 {
        for cancellable in [false, true] {
            let state = TurnState::with_initial_busy(true);
            let mut wakes: Vec<_> = (0..spurious).map(|_| Wake { busy: true, stop: None }).collect();
            wakes.push(Wake { busy: false, stop: None });
            schedule(wakes);
            let turn = if cancellable {
                state.wait_unless_stopped(&StopToken::new()).expect("fresh token cancelled")
            } else { state.wait() };
            consumed();
            assert!(state.probe_busy());
            check_acquisition();
            drop(turn);
            assert!(!state.probe_busy());
            check_release();
        }
        for released in [true, false] {
            let state = TurnState::with_initial_busy(true);
            let stop = StopToken::new();
            let mut wakes: Vec<_> = (0..spurious).map(|_| Wake { busy: true, stop: None }).collect();
            wakes.push(Wake { busy: !released, stop: Some(stop.clone()) });
            schedule(wakes);
            assert!(state.wait_unless_stopped(&stop).is_none(), "stop must win on release");
            consumed();
            assert_eq!(state.probe_busy(), !released);
            assert!(take_events().is_empty());
        }
    }
    for busy in [false, true] {
        let state = TurnState::with_initial_busy(busy);
        let stop = StopToken::new();
        stop.stop();
        schedule(vec![]);
        assert!(state.wait_unless_stopped(&stop).is_none());
        assert_eq!(state.probe_busy(), busy);
        consumed();
    }
}

// SHARED_APPEND
pub(super) fn probe() {
    use std::cell::Cell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use crate::board::Board;

    let owner = Arc::new(TurnState::default());
    let copies = Arc::new(Cell::new(0));
    let fresh = || TranspositionTable { owner: Arc::clone(&owner), copies: Arc::clone(&copies) };
    let shared = SharedTable::default();
    let (first, first_tt) = shared.join(&owner, fresh).unwrap();
    let (second, second_tt) = shared.join(&owner, || panic!("unexpected allocation")).unwrap();
    assert_eq!((first, second), (0, 1));
    assert!(Arc::ptr_eq(&first_tt, &second_tt));
    assert!(shared.join(&owner, || panic!("third game allocated")).is_none(), "third member admitted");
    assert_eq!(shared.0.lock().unwrap().members, 2);

    let turn = owner.wait();
    for was_diverged in [false, true] {
        for has_last in [false, true] {
            for last_member in 0..2 {
                for last_board in 0..2 {
                    for member in 0..2 {
                        for board in 0..2 {
                            for live in [false, true] {
                                copies.set(0);
                                let candidate = SharedTable(Arc::new(Mutex::new(State {
                                    tt: if live { Arc::downgrade(&first_tt) } else { Weak::new() },
                                    owner: Some(Arc::clone(&owner)),
                                    members: 2,
                                    last_left: has_last.then_some((last_member, Board(last_board))),
                                    diverged: was_diverged,
                                })));
                                let result = candidate.split_off(&turn, member, &Board(board));
                                let diverges = !was_diverged && has_last && last_member != member && last_board != board;
                                assert_eq!(result.is_some(), diverges && live);
                                assert_eq!(copies.get(), u32::from(diverges && live));
                                let next_diverged = candidate.0.lock().unwrap().diverged;
                                assert!(next_diverged == (was_diverged || diverges),
                                    "unexpected divergence for members {last_member}/{member} and boards {last_board}/{board}");
                                println!("split {} {} {} {} {} {} {} {} {} {}",
                                    u8::from(was_diverged), u8::from(has_last), last_member, last_board,
                                    member, board, u8::from(live), u8::from(result.is_some()),
                                    u8::from(next_diverged), copies.get());
                                if diverges {
                                    assert!(candidate.split_off(&turn, member, &Board(board)).is_none(),
                                        "already-diverged table copied again");
                                    assert_eq!(copies.get(), u32::from(live));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    copies.set(0);
    shared.record_move(first, Board(0));
    assert_eq!(shared.0.lock().unwrap().last_left, Some((first, Board(0))));
    shared.dissolve();
    shared.record_move(second, Board(1));
    assert!(shared.0.lock().unwrap().last_left == Some((first, Board(0))), "move recorded after dissolve");
    assert!(shared.split_off(&turn, second, &Board(1)).is_none());
    assert_eq!(copies.get(), 0);
    drop(turn);

    let expired = SharedTable::default();
    drop(expired.join(&owner, fresh).unwrap());
    let (_, replacement) = expired.join(&owner, fresh).unwrap();
    assert!(expired.0.lock().unwrap().tt.upgrade().is_none());
    let turn = owner.wait();
    expired.record_move(0, Board(0));
    assert!(expired.split_off(&turn, 1, &Board(1)).is_none());
    assert!(expired.0.lock().unwrap().diverged);
    drop((turn, replacement));

    let foreign = Arc::new(TurnState::default());
    let join_check = SharedTable::default();
    let _table = join_check.join(&owner, fresh).unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| join_check.join(&foreign, fresh))).is_err());
    let split_check = SharedTable::default();
    let _table = split_check.join(&owner, fresh).unwrap();
    let foreign_turn = foreign.wait();
    assert!(catch_unwind(AssertUnwindSafe(|| split_check.split_off(&foreign_turn, 0, &Board(0)))).is_err(),
        "split accepted a foreign turn");
    let unjoined = SharedTable::default();
    assert!(catch_unwind(AssertUnwindSafe(|| unjoined.split_off(&foreign_turn, 0, &Board(0)))).is_err());
}
