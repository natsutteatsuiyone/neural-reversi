//! Compile the engine entry points with a counted CPU source and no search workers.
//! The game registry, line, turn, locks and thread creation come from reversi-core.

use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

mod constants;
mod engine;

mod board {
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct Board(pub u32);

    impl Board {
        pub fn empty_count(self) -> u32 {
            self.0
        }
        pub fn make_move(self, _: ()) -> Self {
            unreachable!()
        }
    }
}

mod eval {
    use std::{io, path::Path};

    pub struct Eval;
    impl Eval {
        pub fn with_weight_files(_: Option<&Path>, _: Option<&Path>) -> io::Result<Self> {
            unreachable!()
        }
    }
}

mod transposition_table {
    pub struct TranspositionTable;
    impl TranspositionTable {
        pub fn new(_: usize) -> Self {
            Self
        }
        pub unsafe fn duplicate(&self) -> Self {
            unreachable!()
        }
    }
}

mod search {
    use super::{
        board::Board,
        engine::{SearchTurn, SharedTable, TurnState},
        eval::Eval,
        transposition_table::TranspositionTable,
    };
    use std::sync::Arc;

    mod stop;
    pub use stop::StopToken;

    pub mod options {
        use std::{cell::Cell, path::PathBuf};

        pub struct SearchOptions {
            pub eval_path: Option<PathBuf>,
            pub eval_sm_path: Option<PathBuf>,
            pub tt_mb_size: usize,
            pub n_threads: usize,
        }
        thread_local! {
            pub static SAMPLE: Cell<Option<usize>> = const { Cell::new(None) };
        }
        pub fn available_cpus() -> usize {
            SAMPLE.take().expect("repeated CPU sample")
        }
    }

    pub mod threading {
        use std::sync::Arc;
        mod abort;
        pub(crate) use abort::AbortState;

        pub struct ThreadPool(usize);
        impl ThreadPool {
            pub fn new(size: usize) -> Arc<Self> {
                Arc::new(Self(size))
            }
            pub fn size(&self) -> usize {
                self.0
            }
            pub fn pin_threads(&self) -> bool {
                unreachable!()
            }
        }
    }

    pub mod result {
        pub struct SearchResult;
        impl SearchResult {
            pub fn best_move(&self) -> Option<()> {
                None
            }
        }
    }

    pub struct SearchRunOptions;
    impl SearchRunOptions {
        pub fn stop_token(self, _: StopToken) -> Self {
            self
        }
    }

    pub struct Search {
        turn: Arc<TurnState>,
        pub(crate) line: Option<Arc<TurnState>>,
    }
    impl Search {
        pub fn new(
            _: Arc<TranspositionTable>,
            _: Arc<threading::ThreadPool>,
            _: Arc<Eval>,
            turn: Arc<TurnState>,
            _: Option<(SharedTable, u32)>,
        ) -> Self {
            Self { turn, line: None }
        }
        pub fn split_table_if_diverged(&mut self, turn: &SearchTurn, _: &Board) -> bool {
            assert!(turn.belongs_to(&self.turn));
            assert!(self.line.as_ref().unwrap().busy());
            false
        }
        pub fn run_in_turn(
            record: &std::sync::Mutex<Self>,
            turn: &SearchTurn,
            _: &Board,
            _: &SearchRunOptions,
        ) -> result::SearchResult {
            let search = record.lock().unwrap();
            assert!(turn.belongs_to(&search.turn));
            assert!(search.line.as_ref().unwrap().busy());
            result::SearchResult
        }
        pub fn record_move(&self, _: Board) {
            unreachable!()
        }
        pub fn timed_out(&self) -> bool {
            false
        }
        pub fn tt_usage_rate(&self) -> f64 {
            0.0
        }
        pub fn reset(&mut self, turn: &SearchTurn) {
            assert!(turn.belongs_to(&self.turn));
            assert!(self.line.as_ref().unwrap().busy());
        }
        pub fn resize_tt(&mut self, _: usize) -> bool {
            assert!(
                self.line.as_ref().unwrap().busy(),
                "resize skipped the game line"
            );
            true
        }
    }
}

use engine::{Engine, SearchKind};
use search::{SearchRunOptions, options::SAMPLE};

fn create(cpus: usize, request: Option<usize>) -> Arc<Engine> {
    SAMPLE.set(Some(cpus));
    let engine = Engine::from_eval(Arc::new(eval::Eval), 1, request);
    assert!(SAMPLE.take().is_none(), "missing CPU sample");
    Arc::new(engine)
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("exhaustion") {
        let engine = create(1, None);
        println!("id {}", engine.open().raw());
        let panic = std::panic::catch_unwind(|| engine.open()).unwrap_err();
        let message = panic.downcast_ref::<String>().unwrap();
        assert!(message.starts_with("game IDs exhausted"));
        println!("exhausted");
        return;
    }

    for cpus in [1, 2, 63, 64, 65, 128] {
        for request in [
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(63),
            Some(64),
            Some(65),
            Some(128),
        ] {
            let pool = create(cpus, request);
            let input = request.map_or_else(|| "default".to_string(), |n| n.to_string());
            println!("pool {cpus} {input} {}", pool.n_threads());
        }
    }

    let a = create(1, None);
    let b = create(1, None);
    let first = a.open();
    let second = b.open();
    b.close(first);
    assert!(!b.timed_out(second));
    a.close(first);
    let game = a.open();
    let (line, turn) = a.observe_guards(game);
    for empty in 0..=64 {
        let (tx, rx) = mpsc::channel();
        let reader = Arc::clone(&a);
        let begin_guards = (Arc::clone(&line), Arc::clone(&turn));
        let done_guards = (Arc::clone(&line), Arc::clone(&turn));
        let started = a.start(
            game,
            SearchKind::Move,
            board::Board(empty),
            Instant::now(),
            move |_| {
                assert!(
                    begin_guards.0.busy() && begin_guards.1.busy(),
                    "begin lost a guard"
                );
                assert!(!reader.timed_out(game));
                assert_eq!(reader.tt_usage_rate(game), 0.0);
                SearchRunOptions
            },
            move |out| {
                assert!(
                    !done_guards.0.busy() && !done_guards.1.busy(),
                    "done still holds a guard"
                );
                tx.send(out.is_some()).unwrap();
            },
        );
        let accepted = match started {
            Ok(()) => {
                assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap());
                true
            }
            Err(err) => {
                assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
                assert_eq!(rx.try_recv(), Err(mpsc::TryRecvError::Disconnected));
                false
            }
        };
        println!("board {empty} {accepted}");
    }
    a.resize_tt(game, 2);
    a.check_reset_order(game);
    assert!(!line.busy());
    assert!(!turn.busy());
    for id in [first, second, game] {
        println!("id {}", id.raw());
    }
}

// GAMES_APPEND
impl GameId {
    pub(crate) fn raw(self) -> u64 {
        self.0
    }
}

impl Engine {
    pub(crate) fn check_reset_order(self: &Arc<Self>, game: GameId) {
        // Hold the record so reset can reach the engine turn only if it takes it first.
        let (record, line) = self.record(game);
        let guard = record.lock().unwrap();
        let engine = Arc::clone(self);
        let reset = std::thread::spawn(move || engine.reset(game));
        let limit = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !self.turn.busy() {
            assert!(std::time::Instant::now() < limit, "reset blocked before the turn");
            std::thread::yield_now();
        }
        assert!(line.busy());
        drop(guard);
        reset.join().unwrap();
    }

    pub(crate) fn observe_guards(&self, game: GameId) -> (Arc<TurnState>, Arc<TurnState>) {
        let (record, line) = self.record(game);
        record.lock().unwrap().line = Some(Arc::clone(&line));
        (line, Arc::clone(&self.turn))
    }
}

// TURN_APPEND
impl TurnState {
    pub(crate) fn busy(&self) -> bool {
        *self.busy.lock().unwrap()
    }
}
