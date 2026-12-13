//! Search resources and game management.

mod games;
mod shared_table;
mod turn;

pub use games::{Finished, GameId, SearchKind, SearchStart};

use std::io;
use std::sync::{Arc, Mutex};

use crate::constants::MAX_THREADS;
use crate::eval::Eval;
use crate::search::Search;
use crate::search::options::{SearchOptions, available_cpus};
use crate::search::threading::ThreadPool;
use crate::transposition_table::TranspositionTable;
pub(crate) use shared_table::SharedTable;
pub(crate) use turn::{SearchTurn, TurnState};

/// A search engine with shared evaluation networks and a single thread pool.
///
/// Games opened with [`Engine::open`] take turns searching. Use separate
/// engines with [`Engine::from_eval`] to run searches concurrently.
pub struct Engine {
    eval: Arc<Eval>,
    pool: Arc<ThreadPool>,
    tt_mb_size: usize,
    turn: Arc<TurnState>,
    games: Arc<Mutex<games::Games>>,
}

impl Engine {
    /// Loads the evaluation networks and creates an engine.
    ///
    /// # Errors
    ///
    /// Returns an error if the evaluation weight files cannot be read or decoded.
    pub fn new(options: &SearchOptions) -> io::Result<Self> {
        let eval = Eval::with_weight_files(
            options.eval_path.as_deref(),
            options.eval_sm_path.as_deref(),
        )?;

        Ok(Self::from_eval(
            Arc::new(eval),
            options.tt_mb_size,
            Some(options.n_threads),
        ))
    }

    /// Creates an engine with preloaded evaluation networks.
    ///
    /// The thread count defaults to the available CPU count and is capped
    /// by that count and [`MAX_THREADS`].
    pub fn from_eval(eval: Arc<Eval>, tt_mb_size: usize, n_threads: Option<usize>) -> Self {
        let cpus = available_cpus();
        let n_threads = n_threads.unwrap_or(cpus).min(cpus).clamp(1, MAX_THREADS);

        Self {
            eval,
            pool: ThreadPool::new(n_threads),
            tt_mb_size,
            turn: Arc::default(),
            games: Arc::default(),
        }
    }

    /// Returns the shared evaluation networks.
    pub fn eval(&self) -> &Arc<Eval> {
        &self.eval
    }

    /// Returns the size of the thread pool.
    pub fn n_threads(&self) -> usize {
        self.pool.size()
    }

    /// Pins search threads to CPUs on Windows, preferring separate cores.
    ///
    /// Returns `false` if pinning is unsupported or any thread could not be
    /// pinned. Pinning multiple engines can make them compete for the same CPUs.
    pub fn pin_threads(&self) -> bool {
        self.pool.pin_threads()
    }

    /// Creates a game with its own transposition table.
    pub(crate) fn new_game(&self) -> Search {
        self.game(Arc::new(self.new_table()), None)
    }

    /// Creates a game on a shared table, returning [`None`] if both slots are taken.
    fn new_game_sharing(&self, shared: &SharedTable) -> Option<Search> {
        let (member, tt) = shared.join(&self.turn, || self.new_table())?;
        Some(self.game(tt, Some((shared.clone(), member))))
    }

    fn new_table(&self) -> TranspositionTable {
        TranspositionTable::new(self.tt_mb_size)
    }

    fn game(&self, tt: Arc<TranspositionTable>, shared: Option<(SharedTable, u32)>) -> Search {
        Search::new(
            tt,
            self.pool.clone(),
            self.eval.clone(),
            self.turn.clone(),
            shared,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::level::Level;
    use crate::search::SearchRunOptions;
    use crate::square::Square;

    #[test]
    fn a_game_that_leaves_the_shared_line_searches_on_a_copy_of_the_table() {
        let engine = Engine::from_eval(Eval::shared_for_tests(), 1, Some(1));
        let shared = SharedTable::default();
        let first = engine.new_game_sharing(&shared).unwrap();
        let mut second = engine.new_game_sharing(&shared).unwrap();
        assert!(engine.new_game_sharing(&shared).is_none());
        assert!(Arc::ptr_eq(first.tt(), second.tt()));

        let board = Board::new().make_move(Square::F5);
        let first = Mutex::new(first);
        let turn = engine.turn.wait();
        let result = Search::run_in_turn(
            &first,
            &turn,
            &board,
            &SearchRunOptions::with_level(Level::uniform(4, 0)),
        );
        let mut first = first.into_inner().unwrap();
        first.record_move(board.make_move(result.best_move().unwrap()));
        let stored = first.tt().lookup(&board, board.hash()).unwrap();

        assert!(second.split_table_if_diverged(&turn, &board));
        assert!(!Arc::ptr_eq(first.tt(), second.tt()));
        let copied = second.tt().lookup(&board, board.hash()).unwrap();
        assert_eq!(copied.score(), stored.score());
        assert_eq!(copied.best_move(), stored.best_move());

        assert!(!first.split_table_if_diverged(&turn, &board));
        assert!(!second.split_table_if_diverged(&turn, &board));
    }
}
