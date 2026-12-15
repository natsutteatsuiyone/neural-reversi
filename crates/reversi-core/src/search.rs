//! Game tree search.
//!
//! `Search` keeps per-game state across searches and dispatches each root
//! to the midgame or endgame driver. Both use the alpha-beta core in `pvs`.

mod aspiration;
pub(crate) mod context;
mod correction_history;
pub mod counters;
mod endgame;
pub(crate) mod midgame;
pub(crate) mod node_type;
pub mod options;
pub mod progress;
mod pvs;
pub mod result;
mod root_move;
pub(crate) mod side_to_move;
mod stack;
mod stop;
pub(crate) mod strategy;
pub(crate) mod threading;
pub mod time_control;

pub use options::{SearchConstraint, SearchRunOptions};
pub use progress::{SearchProgress, SearchProgressCallback};
pub(crate) use pvs::{LMR_MIN_DEPTH, search};
pub use stop::StopToken;

use std::sync::{Arc, Mutex};

use crate::board::Board;
use crate::constants::INITIAL_EMPTY_COUNT;
use crate::engine::{SearchTurn, SharedTable, TurnState};
use crate::eval::{Eval, EvalMode};
use crate::probcut::Selectivity;
use crate::search::correction_history::CorrectionHistories;
use crate::search::result::SearchResult;
use crate::search::threading::{SearchThread, ThreadPool};
use crate::search::time_control::{TimeControlMode, TimeManager};
use crate::transposition_table::{Bound, TranspositionTable};

/// Search depth.
pub type Depth = u32;

/// Minimum number of empties at which endgame ProbCut can run.
pub const ENDGAME_MIN_PROBCUT_DEPTH: Depth =
    <strategy::EndGameStrategy as strategy::SearchStrategy>::MIN_PROBCUT_DEPTH;

/// Lowest endgame selectivity that lets later searches skip the midgame
/// even without a matching TT entry. Infinite searches, including pondering,
/// also count.
///
/// A Level1 solve can finish on one move and still abort on the next, which
/// then has no midgame result to fall back on.
pub(crate) const ENDGAME_TRACKING_MIN_SELECTIVITY: Selectivity = Selectivity::Level2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootPhase {
    Midgame { max_depth: Depth },
    Endgame { last: Selectivity },
}

/// Position, resolved search settings, and shared resources for one root search.
pub(crate) struct SearchTask {
    pub board: Board,
    /// Midgame selectivity: [`Selectivity::Mid`], or [`Selectivity::None`]
    /// when ProbCut is disabled. The endgame driver uses its own selectivity
    /// ladder and ignores this value.
    pub mid_selectivity: Selectivity,
    pub tt: Arc<TranspositionTable>,
    pub pool: Arc<ThreadPool>,
    pub eval: Arc<Eval>,
    pub phase: RootPhase,
    pub multi_pv: bool,
    pub callback: Option<Arc<SearchProgressCallback>>,
    pub time_manager: Option<Arc<TimeManager>>,
    /// Overrides the evaluation mode for midgame searches only.
    pub eval_mode: Option<EvalMode>,
    /// Evaluation corrections of this game's search threads.
    pub corrections: Arc<CorrectionHistories>,
}

// The MIR checks under `verification/` name this block `search-{impl#0}`: it
// must stay the first `impl` written in this file.
impl SearchTask {
    /// Returns how many PV lines to search: every root move in Multi-PV mode,
    /// otherwise one.
    pub(crate) fn pv_count(&self, root_moves_count: usize) -> usize {
        if self.multi_pv { root_moves_count } else { 1 }
    }
}

pub(crate) fn midgame_selectivity(options: &SearchRunOptions) -> Selectivity {
    if options.probcut_disabled {
        Selectivity::None
    } else {
        Selectivity::Mid
    }
}

fn search_root(task: SearchTask, thread: &mut SearchThread<'_>) -> SearchResult {
    match task.phase {
        RootPhase::Midgame { max_depth } => midgame::search_root(task, max_depth, thread),
        RootPhase::Endgame { last } => endgame::search_root(task, last, thread),
    }
}

/// Transposition table, correction histories, and endgame tracking for one
/// open game on an [`Engine`].
///
/// [`Engine`]: crate::engine::Engine
pub(crate) struct Search {
    tt: Arc<TranspositionTable>,
    threads: Arc<ThreadPool>,
    eval: Arc<Eval>,
    corrections: Arc<CorrectionHistories>,
    endgame_start_n_empties: Option<Depth>,
    timed_out: bool,
    turn: Arc<TurnState>,
    /// The shared table this game joined, and its number there.
    shared: Option<(SharedTable, u32)>,
}

const TIMED_ENDGAME_ROOT_MAX_EMPTIES: Depth = 14;

impl Search {
    /// Creates the search state of a new game on `tt`, for the engine that
    /// owns `turn`.
    pub(crate) fn new(
        tt: Arc<TranspositionTable>,
        threads: Arc<ThreadPool>,
        eval: Arc<Eval>,
        turn: Arc<TurnState>,
        shared: Option<(SharedTable, u32)>,
    ) -> Self {
        Self {
            tt,
            threads,
            eval,
            corrections: Arc::default(),
            endgame_start_n_empties: None,
            timed_out: false,
            turn,
            shared,
        }
    }

    /// Returns whether the last search used up its time and aborted
    /// the iteration in progress, rather than stopping between iterations.
    pub(crate) fn timed_out(&self) -> bool {
        self.timed_out
    }

    #[cfg(test)]
    pub(crate) fn tt(&self) -> &Arc<TranspositionTable> {
        &self.tt
    }

    /// Estimates the fraction of occupied transposition table entries.
    pub(crate) fn tt_usage_rate(&self) -> f64 {
        self.tt.usage_rate()
    }

    /// Clears the table and its generation, the shared evaluation cache,
    /// corrections, and endgame tracking.
    ///
    /// # Panics
    ///
    /// Panics if `turn` belongs to another engine.
    pub(crate) fn reset(&mut self, turn: &SearchTurn) {
        assert!(
            turn.belongs_to(&self.turn),
            "the search turn belongs to another engine"
        );
        match Arc::get_mut(&mut self.tt) {
            Some(tt) => tt.clear(),
            None => self.tt.clear_shared(),
        }
        self.tt.reset_generation();
        self.eval.clear_cache();
        self.corrections.clear();
        self.endgame_start_n_empties = None;
    }

    /// Replaces the table and ends sharing only if its size differs from
    /// `mb_size` MiB. Returns whether the table was replaced.
    pub(crate) fn resize_tt(&mut self, mb_size: usize) -> bool {
        let replace = self.tt.mb_size() != mb_size;
        if replace {
            self.tt = Arc::new(TranspositionTable::new(mb_size));
            if let Some((shared, _)) = self.shared.take() {
                shared.dissolve();
            }
        }
        replace
    }

    /// Copies the shared table if the other game made the last recorded move
    /// and left a position different from `board`. Returns whether a copy was
    /// made, at a cost proportional to the table size.
    ///
    /// # Panics
    ///
    /// Panics if this game has a shared table record and `turn` belongs to
    /// another engine.
    pub(crate) fn split_table_if_diverged(&mut self, turn: &SearchTurn, board: &Board) -> bool {
        let Some((shared, member)) = &self.shared else {
            return false;
        };
        let Some(copy) = shared.split_off(turn, *member, board) else {
            return false;
        };
        self.tt = Arc::new(copy);
        true
    }

    /// Records `left`, the position after the move this game just played,
    /// for the other games on its shared table to compare with.
    pub(crate) fn record_move(&self, left: Board) {
        if let Some((shared, member)) = &self.shared {
            shared.record_move(*member, left);
        }
    }

    /// Runs a search while the caller holds the game's place and the engine's turn.
    ///
    /// # Panics
    ///
    /// Panics if `board` has fewer than 4 discs or `turn` belongs to another engine.
    /// Propagates panics from the search thread and progress callback.
    pub(crate) fn run_in_turn(
        record: &Mutex<Self>,
        turn: &SearchTurn,
        board: &Board,
        options: &SearchRunOptions,
    ) -> SearchResult {
        assert!(
            board.empty_count() as usize <= INITIAL_EMPTY_COUNT,
            "a search needs at most {INITIAL_EMPTY_COUNT} empty squares, got {}",
            board.empty_count()
        );
        // Iteration and final callbacks may query this game's record.
        let task = record.lock().unwrap().prepare(turn, board, options);
        let pool = task.pool.clone();
        let deadline = task.time_manager.clone();
        task.tt.increment_generation();
        let receiver = pool.start_thinking(task, options.stop_token.as_ref());
        let outcome = receiver.recv();
        pool.stop_timer();
        let result = match outcome.expect("search thread exited without a result") {
            Ok(result) => result,
            Err(payload) => std::panic::resume_unwind(payload),
        };

        {
            let mut search = record.lock().unwrap();
            search.timed_out = deadline.as_ref().is_some_and(|tm| tm.timed_out());
            if deadline.is_some() {
                search.update_endgame_tracking(board.empty_count(), &result);
            }
        }
        if let Some(callback) = &options.callback {
            callback(SearchProgress::from_result(&result));
        }
        result
    }

    fn prepare(&self, turn: &SearchTurn, board: &Board, options: &SearchRunOptions) -> SearchTask {
        assert!(
            turn.belongs_to(&self.turn),
            "the search turn belongs to another engine"
        );
        let n_empties = board.empty_count();
        let (time_manager, phase) = match &options.constraint {
            SearchConstraint::Level(level) => {
                let phase = match level.end_selectivity(n_empties) {
                    Some(last) => RootPhase::Endgame { last },
                    None => RootPhase::Midgame {
                        max_depth: level.mid_depth,
                    },
                };
                (None, phase)
            }
            SearchConstraint::Time(mode) => {
                let phase = self.timed_root_phase(board, *mode != TimeControlMode::Infinite);
                let tm = Arc::new(TimeManager::new(
                    *mode,
                    self.threads.abort_state(),
                    n_empties,
                    matches!(phase, RootPhase::Endgame { .. }),
                ));
                (Some(tm), phase)
            }
        };

        SearchTask {
            board: *board,
            mid_selectivity: midgame_selectivity(options),
            tt: self.tt.clone(),
            pool: self.threads.clone(),
            eval: self.eval.clone(),
            phase,
            multi_pv: options.multi_pv,
            callback: options.callback.clone(),
            time_manager,
            eval_mode: options.eval_mode,
            corrections: self.corrections.clone(),
        }
    }

    fn timed_root_phase(&self, board: &Board, has_deadline: bool) -> RootPhase {
        let n_empties = board.empty_count();
        let solved_before = self
            .endgame_start_n_empties
            .is_some_and(|start| n_empties <= start);

        if n_empties <= TIMED_ENDGAME_ROOT_MAX_EMPTIES
            || solved_before
            || (has_deadline && self.has_endgame_move(board))
        {
            RootPhase::Endgame {
                last: Selectivity::None,
            }
        } else {
            RootPhase::Midgame {
                max_depth: n_empties,
            }
        }
    }

    /// A matching endgame result gives the root a fallback move if the
    /// deadline interrupts its first iteration.
    fn has_endgame_move(&self, board: &Board) -> bool {
        self.tt.lookup(board, board.hash()).is_some_and(|data| {
            data.is_endgame()
                && data.bound() == Bound::Exact
                && data.depth() >= board.empty_count()
                && data.selectivity() >= Selectivity::Level1
                && data.best_move().is_some()
        })
    }

    /// A timed solve reaching [`ENDGAME_TRACKING_MIN_SELECTIVITY`] lets later
    /// timed searches skip midgame iterations from the next placement onward.
    /// At [`TIMED_ENDGAME_ROOT_MAX_EMPTIES`] empties or fewer they always do.
    fn update_endgame_tracking(&mut self, n_empties: Depth, result: &SearchResult) {
        if self
            .endgame_start_n_empties
            .is_some_and(|start| n_empties > start)
        {
            self.endgame_start_n_empties = None;
        }

        if n_empties > 0
            && self.endgame_start_n_empties.is_none()
            && result.is_endgame()
            && result.selectivity() >= ENDGAME_TRACKING_MIN_SELECTIVITY
        {
            self.endgame_start_n_empties = Some(n_empties - 1);
        }
    }

    #[cfg(test)]
    pub(crate) fn thread_pool(&self) -> Arc<ThreadPool> {
        self.threads.clone()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::engine::Engine;
    use crate::level::Level;
    use crate::player_color::PlayerColor;
    use crate::score::{DiscScore, Score};
    use crate::search::counters::SearchCounters;
    use crate::square::Square;

    #[test]
    fn fixed_level_and_time_constraints_share_the_midgame_selectivity() {
        let fixed = SearchRunOptions::with_level(Level::uniform(8, 8));
        let timed = SearchRunOptions::with_time(TimeControlMode::Infinite);

        assert_eq!(midgame_selectivity(&fixed), Selectivity::Mid);
        assert_eq!(midgame_selectivity(&timed), Selectivity::Mid);
    }

    #[test]
    fn disabling_probcut_overrides_constraint_midgame_selectivity() {
        let fixed = SearchRunOptions::with_level(Level::uniform(8, 8)).disable_probcut();
        let timed = SearchRunOptions::with_time(TimeControlMode::Infinite).disable_probcut();

        assert_eq!(midgame_selectivity(&fixed), Selectivity::None);
        assert_eq!(midgame_selectivity(&timed), Selectivity::None);
    }

    #[test]
    fn games_of_one_engine_share_the_networks_and_the_pool_but_not_the_table() {
        let engine = Engine::from_eval(Eval::shared_for_tests(), 1, Some(1));

        let first = engine.new_game();
        let second = engine.new_game();

        assert!(Arc::ptr_eq(&first.eval, &second.eval));
        assert!(Arc::ptr_eq(&first.thread_pool(), &second.thread_pool()));
        assert!(!Arc::ptr_eq(first.tt(), second.tt()));
        assert_eq!(first.tt().mb_size(), 1);
    }

    fn search_for_tests() -> Search {
        Engine::from_eval(Eval::shared_for_tests(), 0, Some(1)).new_game()
    }

    #[test]
    fn only_time_constraints_record_a_completed_endgame() {
        let search = Mutex::new(search_for_tests());
        let board = Board::from_bitboards(0x0012060f3c000080, 0x04e9b0f0c27efc7f);
        let fixed = SearchRunOptions::with_level(Level::perfect());
        let infinite = SearchRunOptions::with_time(TimeControlMode::Infinite);

        assert_exact_score(&run(&search, &board, &fixed), 20);
        assert_eq!(search.lock().unwrap().endgame_start_n_empties, None);
        assert_exact_score(&run(&search, &board, &infinite), 20);
        assert_eq!(
            search.lock().unwrap().endgame_start_n_empties,
            Some(board.empty_count() - 1)
        );
    }

    #[test]
    fn timed_midgame_handoff_reuses_an_interrupted_search() {
        // FFO #9 has 15 empties. G7 and A4 both score -8.
        let board = Board::from_string(
            "--XOXX--O-OOXXXX-OOOXXXX-XOXXXOXXXOXOOOXOXXOXOXX--OXOO----OOOO--",
            PlayerColor::White,
        )
        .unwrap();
        let search = Mutex::new(search_for_tests());
        let pool = search.lock().unwrap().thread_pool();
        let timed = || SearchRunOptions::with_time(TimeControlMode::Infinite);
        let earlier = run(
            &search,
            &board,
            &timed().callback(move |progress| {
                if progress.depth == 7 && !progress.is_endgame {
                    pool.abort_search();
                }
            }),
        );
        assert_eq!(earlier.depth(), 7);
        assert!(!earlier.is_endgame());

        // An infinite search keeps the midgame line until Level2 completes.
        let pool = search.lock().unwrap().thread_pool();
        let saw_level1 = Arc::new(AtomicBool::new(false));
        let seen = saw_level1.clone();
        let after_handoff = run(
            &search,
            &board,
            &timed().callback(move |p| {
                if p.is_endgame && p.selectivity == Selectivity::Level1 {
                    seen.store(true, Ordering::Relaxed);
                    pool.abort_search();
                }
            }),
        );
        assert!(saw_level1.load(Ordering::Relaxed));
        assert_eq!(after_handoff.depth(), 15);
        assert!(!after_handoff.is_endgame());

        let progress = Arc::new(Mutex::new(Vec::new()));
        let events = progress.clone();
        let result = run(
            &search,
            &board,
            &timed().callback(move |p| events.lock().unwrap().push((p.depth, p.is_endgame))),
        );
        let events = progress.lock().unwrap();
        assert!(
            events
                .windows(2)
                .any(|pair| pair == [(15, false), (15, true)])
        );
        assert!(result.is_endgame());
        assert_eq!(result.selectivity(), Selectivity::None);
        assert!(matches!(result.best_move(), Some(Square::G7 | Square::A4)));
        assert_eq!(result.score().unwrap().value(), -8 * 256);
    }

    #[test]
    fn deadline_handoff_reports_level1_without_tracking_it() {
        // Full-20 #164 can change both the move and score at the handoff.
        let board = Board::from_string(
            "--OOOOO---OXXO--XXXOOOO-XXXXOOOOXXXXOOO-XXXXXOO----XXXOO---X----",
            PlayerColor::Black,
        )
        .unwrap();
        let (search, _) = table_game();
        let stop = StopToken::new();
        let level1 = Arc::new(std::sync::OnceLock::new());
        let capture = level1.clone();
        let options = SearchRunOptions::with_time(TimeControlMode::Fixed {
            time_per_move_ms: 10_000,
        })
        .stop_token(stop.clone())
        .callback(move |p| {
            if p.is_endgame && !stop.is_stopped() {
                assert_eq!(p.selectivity, Selectivity::Level1);
                capture.set((p.best_move, p.score)).unwrap();
                stop.stop();
            }
        });
        let result = run(&search, &board, &options);
        assert!(result.is_endgame());
        assert_eq!(result.selectivity(), Selectivity::Level1);
        assert_eq!(
            *level1.get().unwrap(),
            (result.best_move(), result.score().unwrap())
        );
        assert_eq!(search.lock().unwrap().endgame_start_n_empties, None);
    }

    #[test]
    fn resize_tt_reuses_same_size_replaces_changed_size_and_reset_clears_generation() {
        let mut search = search_for_tests();
        let original_tt = search.tt().clone();

        assert_eq!(search.tt().mb_size(), 0);
        assert_eq!(search.tt().increment_generation(), 1);

        search.resize_tt(0);
        assert!(Arc::ptr_eq(search.tt(), &original_tt));

        search.reset(&search.turn.wait());
        assert_eq!(search.tt().generation(), 0);
        assert_eq!(search.tt().usage_rate(), 0.0);

        search.resize_tt(1);
        assert!(!Arc::ptr_eq(search.tt(), &original_tt));
        assert_eq!(search.tt().mb_size(), 1);
        assert_eq!(search.tt().generation(), 0);
    }

    fn endgame_result(selectivity: Selectivity) -> SearchResult {
        SearchResult::BestMove {
            sq: Square::A1,
            score: Score::ZERO,
            n_nodes: 0,
            pv_line: vec![],
            depth: 30,
            selectivity,
            is_endgame: true,
            pv_moves: vec![],
            counters: SearchCounters::default(),
        }
    }

    #[test]
    fn endgame_tracking_requires_a_level2_solve() {
        let mut search = search_for_tests();

        search.update_endgame_tracking(30, &endgame_result(Selectivity::Level1));
        assert_eq!(search.endgame_start_n_empties, None);

        search.update_endgame_tracking(28, &endgame_result(Selectivity::Level2));
        assert_eq!(search.endgame_start_n_empties, Some(27));
    }

    #[test]
    fn endgame_tracking_is_dropped_by_a_search_with_more_empties() {
        let mut search = search_for_tests();
        search.endgame_start_n_empties = Some(27);

        search.update_endgame_tracking(27, &endgame_result(Selectivity::Level1));
        assert_eq!(search.endgame_start_n_empties, Some(27));

        search.update_endgame_tracking(28, &endgame_result(Selectivity::Level1));
        assert_eq!(search.endgame_start_n_empties, None);
    }

    #[test]
    fn timed_root_starts_in_the_endgame_near_the_end_or_after_a_tracked_solve() {
        let mut search = search_for_tests();
        let endgame = RootPhase::Endgame {
            last: Selectivity::None,
        };
        let midgame = |max_depth| RootPhase::Midgame { max_depth };
        let board = |empty: Depth| Board::from_bitboards(u64::MAX >> empty, 0u64);

        assert_eq!(
            search.timed_root_phase(&board(TIMED_ENDGAME_ROOT_MAX_EMPTIES), true),
            endgame
        );
        assert_eq!(
            search.timed_root_phase(&board(TIMED_ENDGAME_ROOT_MAX_EMPTIES + 1), true),
            midgame(TIMED_ENDGAME_ROOT_MAX_EMPTIES + 1)
        );

        search.endgame_start_n_empties = Some(27);
        assert_eq!(search.timed_root_phase(&board(27), true), endgame);
        assert_eq!(search.timed_root_phase(&board(28), true), midgame(28));
    }

    #[test]
    fn timed_root_can_reuse_a_selective_endgame_result_for_this_board() {
        let search = search_for_tests();
        let board = Board::new().make_move(Square::D3);
        let key = board.hash();
        let depth = board.empty_count();
        let mid = RootPhase::Midgame { max_depth: depth };
        let end = RootPhase::Endgame {
            last: Selectivity::None,
        };
        let mv = board.legal_moves().iter().next();
        let level = Selectivity::Level1;
        for (bound, endgame, stored_depth, best, sel, expected) in [
            (Bound::Lower, true, depth, mv, level, mid),
            (Bound::Exact, false, depth, mv, level, mid),
            (Bound::Exact, true, depth - 1, mv, level, mid),
            (Bound::Exact, true, depth, None, level, mid),
            (Bound::Exact, true, depth, mv, Selectivity::Mid, mid),
            (Bound::Exact, true, depth, mv, level, end),
        ] {
            search.tt.store(
                search.tt.probe(&board, key).slot(),
                &board,
                Score::ZERO,
                bound,
                stored_depth,
                best,
                sel,
                endgame,
                true,
            );
            assert_eq!(search.timed_root_phase(&board, true), expected);
            assert_eq!(search.timed_root_phase(&board, false), mid);
            assert_eq!(search.timed_root_phase(&board.switch_players(), true), mid);
        }
    }

    fn run(record: &Mutex<Search>, board: &Board, options: &SearchRunOptions) -> SearchResult {
        let state = record.lock().unwrap().turn.clone();
        let turn = state.wait();
        Search::run_in_turn(record, &turn, board, options)
    }

    fn table_game() -> (Mutex<Search>, Arc<TranspositionTable>) {
        let search = Engine::from_eval(Eval::shared_for_tests(), 8, Some(1)).new_game();
        let tt = search.tt().clone();
        (Mutex::new(search), tt)
    }

    fn assert_exact_score(result: &SearchResult, discs: i32) {
        let SearchResult::BestMove {
            score,
            is_endgame: true,
            selectivity: Selectivity::None,
            ..
        } = result
        else {
            panic!("expected a completed exact endgame result");
        };
        assert_eq!(score.value(), 256 * discs);
    }

    #[test]
    fn exact_solve_reuses_a_selective_root_entry_across_generation_wrap() {
        let (search, tt) = table_game();
        let full = SearchRunOptions::with_level(Level::perfect());
        let weak = SearchRunOptions::with_level(Level::perfect().stopping_at(Selectivity::Level1));
        let warmup = Board::from_string(
            "-OXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX-",
            PlayerColor::Black,
        )
        .unwrap();
        for _ in 0..126 {
            run(&search, &warmup, &full);
        }

        let board = Board::from_bitboards(0x0012060f3c000080_u64, 0x04e9b0f0c27efc7f_u64);
        let previous = run(&search, &board, &weak);
        assert!(previous.is_endgame());
        assert_eq!(previous.selectivity(), Selectivity::Level1);
        let stored = tt.lookup(&board, board.hash()).unwrap();
        assert_eq!(stored.bound(), Bound::Exact);
        assert_eq!(stored.selectivity(), Selectivity::Level1);
        assert_eq!(stored.score(), previous.score().unwrap());
        assert_eq!(stored.generation(), 127);

        // Ensure the selective root entry carries a score distinct from the exact +20
        // even when Level1 ProbCut happens to match on this position.
        let probe = tt.probe(&board, board.hash());
        let stale_score = Score::from_disc_diff(DiscScore::new(0));
        tt.store(
            probe.slot(),
            &board,
            stale_score,
            Bound::Exact,
            stored.depth(),
            stored.best_move(),
            Selectivity::Level1,
            true,
            true,
        );
        let seeded = tt.lookup(&board, board.hash()).unwrap();
        assert_eq!(seeded.score(), stale_score);
        assert_eq!(seeded.generation(), 127);

        // Independent directional minimax gives +20 on this board.
        let exact = run(&search, &board, &full);
        assert_exact_score(&exact, 20);
        assert_eq!(tt.generation(), 0);
    }

    #[test]
    fn midgame_root_score_can_seed_an_exact_solve() {
        let (search, tt) = table_game();
        let board = Board::from_bitboards(0x0012060f3c000080_u64, 0x04e9b0f0c27efc7f_u64);
        let shallow = run(
            &search,
            &board,
            &SearchRunOptions::with_level(Level::uniform(1, 0)),
        );
        assert!(!shallow.is_endgame());
        let prior = tt.lookup(&board, board.hash()).unwrap();
        assert!(!prior.is_endgame());
        assert_eq!(prior.bound(), Bound::Exact);
        assert_eq!(prior.score(), shallow.score().unwrap());
        assert_ne!(prior.score().value(), 20 * 256);

        let exact = run(
            &search,
            &board,
            &SearchRunOptions::with_level(Level::perfect()),
        );
        assert_exact_score(&exact, 20);
    }
}
