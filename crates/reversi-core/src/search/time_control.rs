//! Time control management for timed games.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::probcut::{ENDGAME_STEPS, Selectivity};
use crate::search::Depth;
use crate::search::threading::{AbortState, TimerNotifier};
use crate::square::Square;

mod endgame_budget;
mod settings;

pub use settings::{TimeControlMode, TimeSettings};

/// Safety buffer in milliseconds to avoid time forfeit.
const TIME_BUFFER_MS: u64 = 50;

/// Depth threshold after which PV/score instability becomes meaningful.
const MIN_STABILITY_CHECK_DEPTH: Depth = 10;

/// JpByo main time may always draw down to this fraction of the bank reserve;
/// other bank modes only in emergencies (falling >= FALLING_EMERGENCY).
const EXTENSION_RESERVE_DIVISOR: u64 = 4;

/// Decay applied to the best-move-change EMA each completed iteration.
const EMA_DECAY: f64 = 0.5;

/// Weight converting the best-move-change EMA into a time factor.
/// EMA is bounded by 1/(1-EMA_DECAY) = 2, so the factor stays within [1.0, 2.0].
const INSTABILITY_WEIGHT: f64 = 0.5;

/// Score drop (in discs) that doubles the falling-eval contribution.
const FALLING_DIVISOR: f64 = 8.0;

/// Lower clamp for the falling-eval factor (rising eval slightly shortens search).
const FALLING_MIN: f64 = 0.95;

/// Upper clamp for the falling-eval factor.
const FALLING_MAX: f64 = 1.6;

/// Falling factor at or above which bank modes may draw on the bank reserve.
const FALLING_EMERGENCY: f64 = 1.4;

/// Maximum multiple of the base allocation that scaling may reach (bank modes).
const MAX_FACTOR: u64 = 3;

/// Consecutive stable best-move iterations required for an easy-move verdict.
const EASY_STREAK_THRESHOLD: u32 = 3;

/// Stability scale applied when the easy-move conditions are met.
const EASY_SCALE: f64 = 0.75;

/// Fraction of the optimum after which an easy move may stop immediately.
const EASY_MIN_FRACTION: f64 = 0.65;

/// Stability scale by consecutive unchanged best-move iterations (saturating).
const STABILITY_SCALE: [f64; 5] = [1.0, 1.0, 0.90, 0.85, 0.80];

/// Midgame-speed nodes the endgame solve needs to finish Level2
/// (`ENDGAME_TRACKING_MIN_SELECTIVITY`) at the base empty count.
const ENDGAME_ENTER_WORK: f64 = 1.35e9;
const ENDGAME_ENTER_WORK_GROWTH: f64 = 1.79;
const ENDGAME_ENTER_WORK_BASE_EMPTIES: i32 = 38;

// Time allocation percentages (0-100)
const MIN_PERCENT_NORMAL: u64 = 75;
const BYOYOMI_MAX_PERCENT: u64 = 98;
const JP_BYO_MAIN_MIN_PERCENT: u64 = 85;

/// Fraction of the hard limit allocated to a single endgame solve attempt (bank modes).
///
/// Once the endgame solver runs, all later moves are answered from the
/// transposition table at negligible cost, so most of the remaining bank can
/// be committed to finishing the solve now. Applying the fraction to the
/// current hard limit keeps the allocation geometric: an unsolved attempt
/// still leaves the majority of the bank for the next attempt.
const ENDGAME_BANK_PERCENT: u64 = 55;

/// Calculates a time allocation factor based on game phase using a smooth bell curve.
///
/// Uses an asymmetric Gaussian that peaks during midgame and tapers toward
/// opening (wider spread) and endgame (narrower spread).
fn get_time_allocation_factor(n_empties: u32) -> f64 {
    const AMPLITUDE: f64 = 2.9;
    const BASE: f64 = 0.1;
    const CENTER: f64 = 38.0;
    const SIGMA_OPENING: f64 = 12.0;
    const SIGMA_ENDGAME: f64 = 8.0;

    let x = n_empties as f64;
    let sigma = if x >= CENTER {
        SIGMA_OPENING
    } else {
        SIGMA_ENDGAME
    };
    let d = x - CENTER;
    let exponent = -d * d / (2.0 * sigma * sigma);
    exponent.exp().mul_add(AMPLITUDE, BASE)
}

/// Calculates the sum of time allocation factors for remaining moves.
fn calculate_remaining_factor_sum(n_empties: u32) -> f64 {
    (1..=n_empties)
        .rev()
        .step_by(2)
        .map(get_time_allocation_factor)
        .sum()
}

fn percent_of(time: u64, percent: u64) -> u64 {
    debug_assert!(percent <= 100);
    (u128::from(time) * u128::from(percent) / 100) as u64
}

/// Returns the budget for a single endgame solve attempt in bank modes.
fn endgame_bank_budget(hard_limit: u64) -> u64 {
    percent_of(hard_limit, ENDGAME_BANK_PERCENT)
}

/// Normalizes zero-main-time Japanese byoyomi into pure byoyomi so every
/// scaling and allocation rule sees one canonical representation.
fn normalize_mode(mode: TimeControlMode) -> TimeControlMode {
    match mode {
        TimeControlMode::JapaneseByo {
            main_time_ms: 0,
            time_per_move_ms,
        } => TimeControlMode::Byoyomi { time_per_move_ms },
        other => other,
    }
}

struct Allocation {
    base_ms: u64,
    optimum_ms: u64,
    hard_ms: u64,
}

/// Main-thread-only budget and per-iteration scaling state.
#[derive(Debug)]
struct IterationState {
    /// Base allocation for this move before scaling factors (milliseconds).
    base_time_ms: u64,

    /// Absolute hard limit for this move (remaining time minus safety buffer).
    hard_time_limit_ms: u64,

    /// Whether the time manager has entered endgame mode.
    is_endgame_mode: bool,

    /// Previous iteration's score.
    prev_iter_score: Option<f32>,

    /// EMA of best-move changes across iterations.
    pv_instability: f64,

    /// Consecutive iterations where the best move has not changed.
    best_move_streak: u32,

    /// Best move from the previous iteration.
    prev_best_move: Option<Square>,

    /// Whether the last completed iteration finished inside its aspiration window.
    window_clean: bool,
}

impl IterationState {
    fn new(allocation: &Allocation, is_endgame: bool) -> Self {
        Self {
            base_time_ms: allocation.base_ms,
            hard_time_limit_ms: allocation.hard_ms,
            is_endgame_mode: is_endgame,
            prev_iter_score: None,
            pv_instability: 0.0,
            best_move_streak: 0,
            prev_best_move: None,
            window_clean: false,
        }
    }

    /// Returns true when the easy-move conditions are met: a stable best move
    /// AND an iteration that stayed inside its initial aspiration window.
    fn is_easy_move(&self) -> bool {
        self.best_move_streak >= EASY_STREAK_THRESHOLD && self.window_clean
    }

    /// Stability scale: shrinks as the best move stays stable; smallest when
    /// the easy-move conditions are met.
    fn stability_scale(&self) -> f64 {
        if self.is_easy_move() {
            return EASY_SCALE;
        }
        let streak = self.best_move_streak as usize;
        STABILITY_SCALE[streak.min(STABILITY_SCALE.len() - 1)]
    }

    /// Resets all per-iteration scaling state.
    fn reset_iteration_stats(&mut self) {
        self.pv_instability = 0.0;
        self.best_move_streak = 0;
        self.prev_best_move = None;
        self.window_clean = false;
        self.prev_iter_score = None;
    }
}

/// Time allocation and tracking during a search.
#[derive(Debug)]
pub(crate) struct TimeManager {
    /// Canonical time control mode (`JapaneseByo` always has `main_time_ms > 0`).
    mode: TimeControlMode,

    /// Start time of the current search.
    start_time: Instant,

    /// Current optimum time (milliseconds). Doubles as the abort deadline and
    /// is recomputed from the scaling factors after every completed iteration.
    optimum_time_ms: AtomicU64,

    /// Reference to the abort state for signaling search termination.
    abort_state: Arc<AbortState>,

    /// Number of empty squares at search start (for estimating remaining moves).
    n_empties: u32,

    /// Initial phase, preserved when a midgame search hands off to the solver.
    started_in_endgame: bool,

    /// Cold budget and per-iteration scaling state updated on the main thread.
    state: Mutex<IterationState>,

    /// Whether running out of time aborted an iteration in progress.
    timed_out: AtomicBool,

    /// Whether a timeout check requested an abort because the deadline passed.
    deadline_reached: AtomicBool,

    /// Wake handle for the pool's resident timer thread when `optimum_time_ms` changes.
    notifier: OnceLock<TimerNotifier>,
}

impl TimeManager {
    /// Creates a new time manager with the specified mode, abort state, and
    /// initial search phase.
    pub(crate) fn new(
        mode: TimeControlMode,
        abort_state: Arc<AbortState>,
        n_empties: u32,
        is_endgame: bool,
    ) -> Self {
        let mode = normalize_mode(mode);
        let allocation = Self::calculate_allocation(mode, n_empties, is_endgame);

        if is_debug_enabled() {
            eprintln!(
                "[TimeManager] New: mode={:?}, empties={}, endgame={}, base={}ms, optimum={}ms, hard_limit={}ms",
                mode,
                n_empties,
                is_endgame,
                allocation.base_ms,
                allocation.optimum_ms,
                allocation.hard_ms
            );
        }

        TimeManager {
            mode,
            start_time: Instant::now(),
            optimum_time_ms: AtomicU64::new(allocation.optimum_ms),
            abort_state,
            n_empties,
            started_in_endgame: is_endgame,
            state: Mutex::new(IterationState::new(&allocation, is_endgame)),
            timed_out: AtomicBool::new(false),
            deadline_reached: AtomicBool::new(false),
            notifier: OnceLock::new(),
        }
    }

    /// Attaches the pool's timer wake handle so deadline adjustments wake the
    /// resident timer thread immediately.
    pub(crate) fn attach_notifier(&self, notifier: TimerNotifier) {
        let _ = self.notifier.set(notifier);
    }

    fn notify_deadline_changed(&self) {
        if let Some(notifier) = self.notifier.get() {
            notifier.notify();
        }
    }

    /// Returns the time remaining until the current optimum deadline, or
    /// [`None`] for an unlimited search.
    pub(crate) fn remaining_until_deadline(&self) -> Option<Duration> {
        if self.mode == TimeControlMode::Infinite {
            return None;
        }
        let deadline = Duration::from_millis(self.optimum_time_ms.load(Ordering::Acquire));
        Some(deadline.saturating_sub(self.start_time.elapsed()))
    }

    #[cfg(test)]
    pub(crate) fn shrink_deadline_for_test(&self, optimum_ms: u64) {
        self.optimum_time_ms.store(optimum_ms, Ordering::Release);
        self.notify_deadline_changed();
    }

    /// Calculates safe time limit based on time control mode.
    fn calculate_safe_time(main_time_ms: u64, n_empties: u32) -> u64 {
        let my_future_moves = n_empties.saturating_sub(1).div_ceil(2);
        let total_buffer = TIME_BUFFER_MS + ((my_future_moves as u64 * TIME_BUFFER_MS) / 2);

        main_time_ms.saturating_sub(total_buffer)
    }

    fn calculate_allocation(mode: TimeControlMode, n_empties: u32, is_endgame: bool) -> Allocation {
        match mode {
            TimeControlMode::Infinite => Allocation {
                base_ms: u64::MAX,
                optimum_ms: u64::MAX,
                hard_ms: u64::MAX,
            },

            TimeControlMode::Fixed { time_per_move_ms } => Allocation {
                base_ms: time_per_move_ms,
                optimum_ms: time_per_move_ms,
                hard_ms: time_per_move_ms,
            },

            TimeControlMode::Byoyomi { time_per_move_ms } => {
                let available = time_per_move_ms.saturating_sub(TIME_BUFFER_MS);
                Allocation {
                    base_ms: available,
                    optimum_ms: percent_of(available, BYOYOMI_MAX_PERCENT),
                    hard_ms: available,
                }
            }

            TimeControlMode::Fischer {
                main_time_ms,
                increment_ms,
            } => {
                let hard = Self::calculate_safe_time(main_time_ms, n_empties);
                let base = if is_endgame {
                    endgame_bank_budget(hard).saturating_add(increment_ms)
                } else {
                    Self::allocate_budget(main_time_ms, increment_ms, n_empties)
                };
                let base = base.min(hard);
                Allocation {
                    base_ms: base,
                    optimum_ms: base,
                    hard_ms: hard,
                }
            }

            // Later moves are covered by byoyomi, so this move may spend the
            // whole bank plus one byoyomi period, and never plans less than
            // the period alone would give it.
            TimeControlMode::JapaneseByo {
                main_time_ms,
                time_per_move_ms,
            } => {
                debug_assert!(main_time_ms > 0);
                let byoyomi = time_per_move_ms.saturating_sub(TIME_BUFFER_MS);
                let hard = main_time_ms.saturating_add(byoyomi);
                let base = if is_endgame {
                    endgame_bank_budget(hard)
                } else {
                    Self::allocate_budget(main_time_ms, 0, n_empties)
                };
                let base = base.max(byoyomi).min(hard);
                Allocation {
                    base_ms: base,
                    optimum_ms: base,
                    hard_ms: hard,
                }
            }
        }
    }

    /// Calculates budget based on time factor sum.
    fn allocate_budget(main_time_ms: u64, increment_ms: u64, n_empties: u32) -> u64 {
        if n_empties == 0 {
            return main_time_ms.saturating_add(increment_ms);
        }
        let total_factor = calculate_remaining_factor_sum(n_empties);
        let current_factor = get_time_allocation_factor(n_empties);
        let base_budget = (main_time_ms as f64 * (current_factor / total_factor)) as u64;
        base_budget.saturating_add(increment_ms)
    }

    /// Reports the iteration result: updates the scaling factors and recomputes
    /// the optimum time.
    ///
    /// `window_clean` must be true only when the iteration completed inside its
    /// initial aspiration window (no root re-search), which is evidence that the
    /// best score is stable.
    pub(crate) fn report_iteration(
        &self,
        sq: Square,
        current_score: f32,
        depth: Depth,
        window_clean: bool,
    ) {
        if !self.uses_continuous_scaling() {
            return;
        }

        {
            let mut state = self.state.lock().unwrap();
            if depth >= MIN_STABILITY_CHECK_DEPTH {
                let prev = state.prev_best_move.replace(sq);
                let pv_changed = prev.is_some_and(|prev_sq| prev_sq != sq);

                state.pv_instability =
                    EMA_DECAY.mul_add(state.pv_instability, if pv_changed { 1.0 } else { 0.0 });

                if pv_changed {
                    state.best_move_streak = 0;
                } else if prev.is_some() {
                    state.best_move_streak += 1;
                }
                state.window_clean = window_clean;
            }

            let falling = match state.prev_iter_score.replace(current_score) {
                None => 1.0,
                Some(prev_score) => {
                    let drop = f64::from(prev_score - current_score);
                    (drop / FALLING_DIVISOR + 1.0).clamp(FALLING_MIN, FALLING_MAX)
                }
            };

            let optimum = self.recompute_optimum(&state, falling);

            if is_debug_enabled() {
                eprintln!(
                    "[TimeManager] Iteration: sq={:?}, depth={}, score={:.2}, streak={}, \
                     inst={:.3}, falling={:.3}, easy={}, optimum={}ms",
                    sq,
                    depth,
                    current_score,
                    state.best_move_streak,
                    state.pv_instability,
                    falling,
                    state.is_easy_move(),
                    optimum,
                );
            }
        }
        self.notify_deadline_changed();
    }

    /// Returns the elapsed time in milliseconds since search started.
    #[inline]
    fn elapsed_ms(&self) -> u64 {
        self.start_time.elapsed().as_millis() as u64
    }

    /// Checks whether the search has exceeded the current optimum time.
    #[inline]
    fn is_time_up(&self) -> bool {
        if self.mode == TimeControlMode::Infinite {
            return false;
        }
        self.elapsed_ms() >= self.optimum_time_ms()
    }

    /// Returns true when the continuous scaling model applies (bank modes and
    /// Japanese byoyomi main time).
    ///
    /// Pure byoyomi and fixed-time modes are excluded: unused time cannot be
    /// banked, so stopping early has no value.
    fn uses_continuous_scaling(&self) -> bool {
        matches!(
            self.mode,
            TimeControlMode::Fischer { .. } | TimeControlMode::JapaneseByo { .. }
        )
    }

    /// Returns the minimum-time percentage for the current mode.
    fn min_percent(&self) -> u64 {
        match self.mode {
            TimeControlMode::JapaneseByo { .. } => JP_BYO_MAIN_MIN_PERCENT,
            _ => MIN_PERCENT_NORMAL,
        }
    }

    /// Upper cap for the scaled optimum, before the hard limit.
    fn mode_cap(&self, base: u64, hard: u64, falling: f64) -> u64 {
        let reserve_target =
            base.saturating_add(hard.saturating_sub(base) / EXTENSION_RESERVE_DIVISOR);

        match self.mode {
            // In Japanese byoyomi main time falling into byoyomi is acceptable,
            // so scaling may always draw on the bank reserve.
            TimeControlMode::JapaneseByo { .. } => reserve_target,
            _ => {
                let capped = base.saturating_mul(MAX_FACTOR);
                if falling >= FALLING_EMERGENCY {
                    // Emergencies may draw on the bank reserve beyond the per-move cap.
                    capped.max(reserve_target)
                } else {
                    capped
                }
            }
        }
    }

    /// Recomputes and publishes the optimum time from `state` and `falling`.
    fn recompute_optimum(&self, state: &IterationState, falling: f64) -> u64 {
        let base = state.base_time_ms;
        let hard = state.hard_time_limit_ms;
        let instability_factor = INSTABILITY_WEIGHT.mul_add(state.pv_instability, 1.0);

        let optimum = (base as f64 * state.stability_scale() * instability_factor * falling) as u64;
        let capped = optimum.min(self.mode_cap(base, hard, falling)).min(hard);
        self.optimum_time_ms.store(capped, Ordering::Release);
        capped
    }

    /// Checks whether the search should continue to the next iteration.
    fn should_continue_iteration(&self) -> bool {
        if !self.uses_continuous_scaling() {
            return true;
        }

        let elapsed = self.elapsed_ms();
        let optimum = self.optimum_time_ms();

        // Easy moves may stop well before the min gate: the best move is stable
        // and the iteration stayed inside its initial aspiration window.
        if self.state.lock().unwrap().is_easy_move()
            && elapsed as f64 >= optimum as f64 * EASY_MIN_FRACTION
        {
            if is_debug_enabled() {
                eprintln!(
                    "[TimeManager] Early stop (easy move): elapsed={}ms, optimum={}ms",
                    elapsed, optimum
                );
            }
            return false;
        }

        let min_time = percent_of(optimum, self.min_percent());
        if elapsed < min_time {
            return true;
        }

        if is_debug_enabled() {
            eprintln!(
                "[TimeManager] Stopping iteration: elapsed={}ms, min={}ms, optimum={}ms",
                elapsed, min_time, optimum
            );
        }
        false
    }

    pub(crate) fn should_enter_endgame(&self, nodes: u64) -> bool {
        if !self.uses_continuous_scaling() || nodes == 0 {
            return true;
        }

        let elapsed = self.elapsed_ms() as f64;
        let budget = Self::calculate_allocation(self.mode, self.n_empties, true).optimum_ms;
        let work = ENDGAME_ENTER_WORK
            * ENDGAME_ENTER_WORK_GROWTH
                .powi(self.n_empties as i32 - ENDGAME_ENTER_WORK_BASE_EMPTIES);
        let expected = elapsed + work * elapsed / nodes as f64;
        let should_enter = expected < budget as f64;
        if !should_enter && is_debug_enabled() {
            eprintln!(
                "[TimeManager] Staying in midgame: elapsed={elapsed}ms, expected={expected:.0}ms, budget={budget}ms"
            );
        }

        should_enter
    }

    pub(super) fn endgame_clock(&self) -> EndgameClock<'_> {
        let prediction = self.uses_continuous_scaling().then(|| {
            let origin_ms = if self.started_in_endgame {
                0
            } else {
                self.elapsed_ms()
            };
            EndgamePrediction {
                origin_ms,
                budget_ms: self.optimum_time_ms().saturating_sub(origin_ms),
                factors: endgame_budget::factors(self.n_empties, self.started_in_endgame),
            }
        });
        EndgameClock {
            timer: self,
            prediction,
        }
    }

    /// Checks whether time is up and signals abort if so.
    #[inline]
    pub(crate) fn check_time(&self) -> bool {
        self.signal_time_up(|| self.abort_state.request_abort())
    }

    /// Checks whether time is up and signals abort for `generation` if so.
    pub(crate) fn check_time_for(&self, generation: u32) -> bool {
        self.signal_time_up(|| self.abort_state.request_abort_for(generation))
    }

    fn signal_time_up(&self, request_abort: impl FnOnce()) -> bool {
        if !self.is_time_up() {
            return false;
        }
        if !self.abort_state.is_aborted() && is_debug_enabled() {
            eprintln!(
                "[TimeManager] Time up! elapsed={}ms, optimum={}ms",
                self.elapsed_ms(),
                self.optimum_time_ms()
            );
        }
        self.deadline_reached.store(true, Ordering::Relaxed);
        request_abort();
        true
    }

    /// Returns the minimum time in milliseconds.
    #[cfg(test)]
    fn mini_time_ms(&self) -> u64 {
        if self.mode == TimeControlMode::Infinite {
            return u64::MAX;
        }
        percent_of(self.optimum_time_ms(), self.min_percent())
    }

    /// Returns the current optimum time (abort deadline) in milliseconds.
    fn optimum_time_ms(&self) -> u64 {
        self.optimum_time_ms.load(Ordering::Acquire)
    }

    /// Returns whether the search runs against a clock.
    pub(crate) fn has_deadline(&self) -> bool {
        self.mode != TimeControlMode::Infinite
    }

    /// Transitions the time manager into endgame mode.
    ///
    /// Recalculates the allocation and resets iteration statistics: midgame
    /// stability is not evidence about the endgame solve. Calling this when
    /// already in endgame mode is a no-op.
    pub(crate) fn enter_endgame_mode(&self) {
        {
            let mut state = self.state.lock().unwrap();
            if state.is_endgame_mode {
                return;
            }
            state.is_endgame_mode = true;
            let Allocation {
                base_ms,
                optimum_ms,
                hard_ms,
            } = Self::calculate_allocation(self.mode, self.n_empties, true);
            state.base_time_ms = base_ms;
            state.hard_time_limit_ms = hard_ms;
            self.optimum_time_ms.store(optimum_ms, Ordering::Release);
            state.reset_iteration_stats();

            if is_debug_enabled() {
                eprintln!(
                    "[TimeManager] Entered endgame mode: base={}ms, optimum={}ms",
                    base_ms, optimum_ms
                );
            }
        }
        self.notify_deadline_changed();
    }

    /// Returns whether running out of time aborted an iteration in progress.
    pub(crate) fn timed_out(&self) -> bool {
        self.timed_out.load(Ordering::Relaxed)
    }
}

/// Records an aborted iteration as timed out when the deadline caused the
/// abort, rather than an external stop. Call it where the search drops an
/// iteration because of the abort.
pub(crate) fn record_abort(time_manager: Option<&TimeManager>) {
    if let Some(tm) = time_manager
        && tm.deadline_reached.load(Ordering::Relaxed)
    {
        tm.timed_out.store(true, Ordering::Relaxed);
    }
}

/// Determines whether to stop the current search iteration based on time control.
///
/// Returns `true` if time is up or the iteration should not continue.
/// Returns `false` if no time manager is provided (unlimited search) or there
/// is still time remaining.
#[inline]
pub(crate) fn should_stop_iteration(time_manager: Option<&TimeManager>) -> bool {
    time_manager.is_some_and(|tm| tm.check_time() || !tm.should_continue_iteration())
}

struct EndgamePrediction {
    origin_ms: u64,
    budget_ms: u64,
    factors: [f64; ENDGAME_STEPS],
}

pub(super) struct EndgameClock<'a> {
    timer: &'a TimeManager,
    prediction: Option<EndgamePrediction>,
}

impl EndgameClock<'_> {
    pub(super) fn should_stop(&self, step: usize) -> bool {
        if self.timer.check_time() {
            return true;
        }
        let Some(prediction) = &self.prediction else {
            return false;
        };
        let elapsed = self.timer.elapsed_ms().saturating_sub(prediction.origin_ms);
        let factor = prediction.factors[step];
        let stop = !endgame_budget::permits(elapsed, prediction.budget_ms, factor);
        if stop && is_debug_enabled() {
            eprintln!(
                "[TimeManager] Stopping endgame selectivity: selectivity={:?}, elapsed={}ms, factor={factor:.3}, budget={}ms",
                Selectivity::ENDGAME_LADDER[step],
                elapsed,
                prediction.budget_ms
            );
        }
        stop
    }
}

fn is_debug_enabled() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| {
        let env_var = std::env::var("REVERSI_DEBUG_TIME").unwrap_or_default();
        env_var == "1" || env_var.to_lowercase() == "true"
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn make_tm(mode: TimeControlMode, n_empties: u32) -> TimeManager {
        TimeManager::new(mode, Arc::new(AbortState::new()), n_empties, false)
    }

    fn make_fischer_tm(main_time_ms: u64, increment_ms: u64, n_empties: u32) -> TimeManager {
        make_tm(
            TimeControlMode::Fischer {
                main_time_ms,
                increment_ms,
            },
            n_empties,
        )
    }

    fn make_japanese_byo_tm(
        main_time_ms: u64,
        time_per_move_ms: u64,
        n_empties: u32,
    ) -> TimeManager {
        make_tm(
            TimeControlMode::JapaneseByo {
                main_time_ms,
                time_per_move_ms,
            },
            n_empties,
        )
    }

    fn time_limits(tm: &TimeManager) -> (u64, u64, u64) {
        let state = tm.state.lock().unwrap();
        (
            tm.mini_time_ms(),
            tm.optimum_time_ms(),
            state.hard_time_limit_ms,
        )
    }

    #[test]
    fn large_time_byoyomi_preserves_the_optimum_percentage() {
        let tm = make_tm(
            TimeControlMode::Byoyomi {
                time_per_move_ms: u64::MAX,
            },
            1,
        );
        assert_eq!(tm.optimum_time_ms(), 18_077_809_192_235_360_533);
    }

    #[test]
    fn large_time_endgame_preserves_the_bank_percentage() {
        let tm = make_fischer_tm(u64::MAX, 0, 1);
        tm.enter_endgame_mode();
        assert_eq!(tm.optimum_time_ms(), 10_145_709_240_540_253_360);
    }

    #[test]
    fn large_time_fischer_increment_clamps_to_the_hard_limit() {
        let tm = make_fischer_tm(1_000, u64::MAX, 1);
        assert_eq!(tm.optimum_time_ms(), 950);
        tm.enter_endgame_mode();
        assert_eq!(tm.optimum_time_ms(), 950);
    }

    #[test]
    fn large_time_midgame_can_continue_below_the_minimum() {
        let tm = make_fischer_tm(u64::MAX, 0, 1);
        assert!(tm.should_continue_iteration());
        assert_eq!(tm.mini_time_ms(), 13_835_058_055_282_163_673);
    }

    #[test]
    fn japanese_byo_without_main_time_matches_pure_byoyomi() {
        let tm = make_japanese_byo_tm(0, 10_000, 40);
        let byoyomi = make_tm(
            TimeControlMode::Byoyomi {
                time_per_move_ms: 10_000,
            },
            40,
        );

        assert_eq!(time_limits(&tm), time_limits(&byoyomi));
        assert!(!tm.uses_continuous_scaling());
    }

    #[test]
    fn japanese_byo_low_main_time_still_spends_the_byoyomi_period() {
        for main_time_ms in [0, 300, 1_000] {
            for endgame in [false, true] {
                let tm = TimeManager::new(
                    TimeControlMode::JapaneseByo {
                        main_time_ms,
                        time_per_move_ms: 10_000,
                    },
                    Arc::new(AbortState::new()),
                    40,
                    endgame,
                );
                let (_, optimum, hard) = time_limits(&tm);
                assert!(
                    optimum >= 9_000,
                    "main={main_time_ms} endgame={endgame}: deadline {optimum}ms wastes the 10s byoyomi"
                );
                assert!(
                    hard < main_time_ms + 10_000,
                    "main={main_time_ms} endgame={endgame}: hard limit {hard}ms overruns the clock"
                );
            }
        }
    }

    #[test]
    fn direct_and_handoff_endgame_starts_use_distinct_factor_curves() {
        for n_empties in [14, 24, 30, 36] {
            let direct = endgame_budget::factors(n_empties, true);
            let handoff = endgame_budget::factors(n_empties, false);
            assert_eq!(direct[4], f64::INFINITY);
            assert_eq!(handoff[4], f64::INFINITY);
            for step in 0..4 {
                assert!(direct[step].is_finite() && direct[step] > 1.0);
                assert!(handoff[step].is_finite() && handoff[step] > 1.0);
            }
            assert_ne!(direct, handoff);
        }
    }

    #[test]
    fn handoff_endgame_clock_measures_elapsed_from_handoff_origin() {
        for mode in [
            TimeControlMode::Fischer {
                main_time_ms: 60_000,
                increment_ms: 0,
            },
            TimeControlMode::JapaneseByo {
                main_time_ms: 60_000,
                time_per_move_ms: 1_000,
            },
        ] {
            let mut tm = make_tm(mode, 30);
            tm.enter_endgame_mode();
            let optimum = tm.optimum_time_ms();

            // Simulate 20% of the endgame budget spent during midgame before handoff.
            let midgame_ms = percent_of(optimum, 20);
            tm.start_time = Instant::now() - Duration::from_millis(midgame_ms);
            let pred = tm.endgame_clock().prediction.unwrap();
            assert!(pred.origin_ms >= midgame_ms);
            assert_eq!(pred.budget_ms, optimum.saturating_sub(pred.origin_ms));

            // Immediately after handoff, endgame elapsed is ~0ms so step 0 continues.
            assert!(!tm.endgame_clock().should_stop(0));

            // Once endgame elapsed alone exceeds remaining / factor, step 0 stops.
            let factor = endgame_budget::factors(30, false)[0];
            let endgame_ms = (pred.budget_ms as f64 / factor).ceil() as u64 + 1;
            let total_elapsed = pred.origin_ms + endgame_ms;
            assert!(total_elapsed < optimum);
            tm.start_time = Instant::now() - Duration::from_millis(total_elapsed);
            let clock = EndgameClock {
                timer: &tm,
                prediction: Some(pred),
            };
            assert!(clock.should_stop(0));
        }
    }

    #[test]
    fn direct_endgame_without_a_time_bank_skips_prediction() {
        for mode in [
            TimeControlMode::Fixed {
                time_per_move_ms: 500,
            },
            TimeControlMode::Byoyomi {
                time_per_move_ms: 500,
            },
            TimeControlMode::JapaneseByo {
                main_time_ms: 0,
                time_per_move_ms: 500,
            },
            TimeControlMode::Infinite,
        ] {
            let tm = TimeManager::new(mode, Arc::new(AbortState::new()), 23, true);
            assert!(tm.endgame_clock().prediction.is_none());
        }
    }

    #[test]
    fn endgame_iteration_can_stop_before_min_time_when_factor_predicts_overrun() {
        let mut tm = make_fischer_tm(60_000, 0, 36);
        tm.enter_endgame_mode();
        let pred = tm.endgame_clock().prediction.unwrap();

        let factor = endgame_budget::factors(36, false)[0];
        let elapsed = (pred.budget_ms as f64 / factor).ceil() as u64 + 1;
        assert!(elapsed < tm.mini_time_ms());

        tm.start_time = Instant::now() - Duration::from_millis(pred.origin_ms + elapsed);
        let clock = EndgameClock {
            timer: &tm,
            prediction: Some(pred),
        };

        assert!(tm.should_continue_iteration());
        assert!(clock.should_stop(0));
    }

    #[test]
    fn endgame_clock_keeps_its_prediction_budget_after_capture() {
        let mut tm = make_fischer_tm(60_000, 0, 36);
        tm.enter_endgame_mode();
        tm.start_time = Instant::now() - Duration::from_millis(tm.optimum_time_ms());
        let clock = tm.endgame_clock();

        tm.optimum_time_ms.store(u64::MAX, Ordering::Relaxed);

        assert!(clock.should_stop(0));
        assert!(!tm.endgame_clock().should_stop(0));
    }

    #[test]
    fn endgame_entry_needs_room_for_level2() {
        let mut tm = make_fischer_tm(60_000, 0, 38);
        tm.start_time = Instant::now() - Duration::from_millis(2_000);

        assert!(tm.should_enter_endgame(280_000_000));
        assert!(!tm.should_enter_endgame(28_000_000));
    }

    #[test]
    fn stability_ignores_shallow_iterations() {
        let tm = make_fischer_tm(60_000, 0, 40);
        let sq = Square::D3;

        tm.report_iteration(sq, 5.0, 8, false);
        assert_eq!(tm.state.lock().unwrap().prev_best_move, None);
        assert_eq!(tm.state.lock().unwrap().best_move_streak, 0);

        tm.report_iteration(sq, 5.0, 10, false);
        assert_eq!(tm.state.lock().unwrap().best_move_streak, 0);

        tm.report_iteration(sq, 5.0, 11, false);
        assert_eq!(tm.state.lock().unwrap().best_move_streak, 1);

        tm.report_iteration(sq, 5.0, 12, false);
        assert_eq!(tm.state.lock().unwrap().best_move_streak, 2);
    }

    #[test]
    fn stability_resets_on_pv_change() {
        let tm = make_fischer_tm(60_000, 0, 40);
        let sq = Square::D3;

        // Build up stability
        tm.report_iteration(sq, 5.0, 10, false);
        tm.report_iteration(sq, 5.0, 11, false);
        tm.report_iteration(sq, 5.0, 12, false);
        assert_eq!(tm.state.lock().unwrap().best_move_streak, 2);

        // PV change resets stability
        tm.report_iteration(Square::C4, 5.0, 13, false);
        assert_eq!(tm.state.lock().unwrap().best_move_streak, 0);
    }

    #[test]
    fn endgame_mode_allocates_bank_fraction() {
        let tm = make_fischer_tm(60_000, 0, 36);
        let mid_optimum = tm.optimum_time_ms();
        tm.enter_endgame_mode();
        let end_optimum = tm.optimum_time_ms();
        let hard = tm.state.lock().unwrap().hard_time_limit_ms;

        assert!(
            end_optimum > mid_optimum,
            "endgame allocation ({end_optimum}) should exceed midgame share ({mid_optimum})"
        );
        assert!(end_optimum <= hard);
    }

    #[test]
    fn fixed_mode_uses_exact_budget_without_buffer_or_scaling() {
        let tm = make_tm(
            TimeControlMode::Fixed {
                time_per_move_ms: 25,
            },
            40,
        );
        {
            let state = tm.state.lock().unwrap();
            assert_eq!(state.base_time_ms, 25);
            assert_eq!(state.hard_time_limit_ms, 25);
        }
        assert_eq!(tm.optimum_time_ms(), 25);
        assert!(!tm.uses_continuous_scaling());
        assert!(tm.has_deadline());

        tm.enter_endgame_mode();
        assert_eq!(tm.optimum_time_ms(), 25);
        assert_eq!(tm.state.lock().unwrap().hard_time_limit_ms, 25);
    }

    #[test]
    fn pure_byoyomi_continues_until_deadline() {
        let mut tm = make_tm(
            TimeControlMode::Byoyomi {
                time_per_move_ms: 1_000,
            },
            40,
        );
        // Way past any predictive-stop threshold, but before the deadline.
        tm.start_time = Instant::now() - Duration::from_millis(tm.optimum_time_ms() - 100);

        assert!(tm.should_continue_iteration());
        assert!(!tm.is_time_up());
    }

    #[test]
    fn instability_ema_rises_on_pv_changes_and_decays_when_stable() {
        let tm = make_fischer_tm(120_000, 0, 40);
        let base = tm.optimum_time_ms();

        // Alternating best moves push the EMA (and the optimum) up.
        tm.report_iteration(Square::D3, 0.0, 10, false);
        tm.report_iteration(Square::C4, 0.0, 11, false);
        tm.report_iteration(Square::D3, 0.0, 12, false);
        let unstable_optimum = tm.optimum_time_ms();
        assert!(unstable_optimum > base);

        // A long stable run decays the EMA; stability scale shrinks further.
        for depth in 13..20 {
            tm.report_iteration(Square::D3, 0.0, depth, false);
        }
        assert!(tm.optimum_time_ms() < unstable_optimum);
    }

    #[test]
    fn optimum_capped_at_max_factor_times_base() {
        let tm = make_fischer_tm(60_000, 0, 40);
        let (base, hard) = {
            let state = tm.state.lock().unwrap();
            (state.base_time_ms, state.hard_time_limit_ms)
        };
        let cap = base * MAX_FACTOR;

        // Preconditions: the emergency cap max(base*MAX_FACTOR, reserve)
        // resolves to base*MAX_FACTOR and sits below the hard limit, so the
        // per-move cap is the binding bound.
        let reserve = base + (hard - base) / EXTENSION_RESERVE_DIVISOR;
        assert!(reserve < cap && cap < hard);

        // Alternate best moves and drop the score by a full FALLING_DIVISOR
        // each iteration: falling clamps at FALLING_MAX (an emergency) and the
        // instability EMA pushes the unclamped product past the cap.
        let squares = [Square::D3, Square::C4];
        for (i, depth) in (10..25).enumerate() {
            tm.report_iteration(squares[i % 2], 60.0 - 8.0 * i as f32, depth, false);
        }

        assert_eq!(tm.optimum_time_ms(), cap);
    }

    #[test]
    fn falling_eval_increases_optimum() {
        let tm = make_fischer_tm(120_000, 0, 40);
        let base = tm.optimum_time_ms();

        // First iteration: no reference score yet, optimum stays at base.
        tm.report_iteration(Square::D3, 5.0, 10, false);
        assert_eq!(tm.optimum_time_ms(), base);

        // Second iteration drops 4 discs -> falling factor kicks in.
        tm.report_iteration(Square::D3, 1.0, 11, false);
        let expected = (base as f64 * (1.0 + 4.0 / FALLING_DIVISOR)) as u64;
        assert_eq!(tm.optimum_time_ms(), expected);
    }

    #[test]
    fn rising_eval_slightly_reduces_optimum() {
        let tm = make_fischer_tm(120_000, 0, 40);
        let base = tm.optimum_time_ms();

        tm.report_iteration(Square::D3, 1.0, 10, false);
        tm.report_iteration(Square::D3, 6.0, 11, false); // score jumps up

        let expected = (base as f64 * FALLING_MIN) as u64;
        assert_eq!(tm.optimum_time_ms(), expected);
    }

    #[test]
    fn easy_move_requires_both_streak_and_window_evidence() {
        // Streak without window evidence: not easy.
        let tm = make_fischer_tm(60_000, 0, 40);
        for depth in 10..15 {
            tm.report_iteration(Square::D3, 0.0, depth, false);
        }
        assert!(!tm.state.lock().unwrap().is_easy_move());

        // Window evidence without streak: not easy.
        let tm2 = make_fischer_tm(60_000, 0, 40);
        tm2.report_iteration(Square::D3, 0.0, 10, true);
        tm2.report_iteration(Square::C4, 0.0, 11, true); // PV change resets streak
        assert!(!tm2.state.lock().unwrap().is_easy_move());

        // Both: easy.
        let tm3 = make_fischer_tm(60_000, 0, 40);
        for depth in 10..15 {
            tm3.report_iteration(Square::D3, 0.0, depth, true);
        }
        assert!(tm3.state.lock().unwrap().is_easy_move());
    }

    #[test]
    fn dirty_window_clears_easy_verdict() {
        let tm = make_fischer_tm(60_000, 0, 40);
        for depth in 10..15 {
            tm.report_iteration(Square::D3, 0.0, depth, true);
        }
        assert!(tm.state.lock().unwrap().is_easy_move());

        tm.report_iteration(Square::D3, 0.0, 15, false); // re-search happened
        assert!(!tm.state.lock().unwrap().is_easy_move());
    }

    #[test]
    fn easy_move_stops_before_min_gate() {
        let mut tm = make_fischer_tm(60_000, 0, 40);
        for depth in 10..15 {
            tm.report_iteration(Square::D3, 0.0, depth, true);
        }
        assert!(tm.state.lock().unwrap().is_easy_move());

        let optimum = tm.optimum_time_ms();
        let elapsed = (optimum as f64 * (EASY_MIN_FRACTION + 0.05)) as u64;
        // Below the normal min gate (75% of optimum) but past the easy fraction.
        assert!(elapsed < optimum * MIN_PERCENT_NORMAL / 100);
        tm.start_time = Instant::now() - Duration::from_millis(elapsed);

        assert!(!tm.should_continue_iteration());
    }

    #[test]
    fn non_easy_move_continues_at_same_elapsed() {
        let mut tm = make_fischer_tm(60_000, 0, 40);
        for depth in 10..15 {
            tm.report_iteration(Square::D3, 0.0, depth, false); // no window evidence
        }
        assert!(!tm.state.lock().unwrap().is_easy_move());

        let optimum = tm.optimum_time_ms();
        let elapsed = (optimum as f64 * (EASY_MIN_FRACTION + 0.05)) as u64;
        tm.start_time = Instant::now() - Duration::from_millis(elapsed);

        assert!(tm.should_continue_iteration());
    }

    #[test]
    fn japanese_byo_main_cap_is_reserve_target() {
        let tm = make_japanese_byo_tm(60_000, 5_000, 4);
        let (base, hard) = {
            let state = tm.state.lock().unwrap();
            (state.base_time_ms, state.hard_time_limit_ms)
        };
        let reserve = base + (hard - base) / EXTENSION_RESERVE_DIVISOR;
        assert!(reserve < hard);

        let squares = [Square::D3, Square::C4];
        for (i, depth) in (10..25).enumerate() {
            tm.report_iteration(squares[i % 2], 60.0 - 8.0 * i as f32, depth, false);
        }

        assert_eq!(tm.optimum_time_ms(), reserve);
    }

    #[test]
    fn endgame_mode_resets_iteration_stats() {
        let tm = make_fischer_tm(60_000, 0, 36);
        for depth in 10..15 {
            tm.report_iteration(Square::D3, 0.0, depth, true);
        }
        assert!(tm.state.lock().unwrap().is_easy_move());

        tm.enter_endgame_mode();
        let state = tm.state.lock().unwrap();
        assert!(!state.is_easy_move());
        assert_eq!(state.best_move_streak, 0);
    }

    #[test]
    fn deadline_abort_stays_timed_out_after_the_deadline_moves() {
        let mut tm = make_fischer_tm(60_000, 0, 36);
        let generation = tm.abort_state.begin_search();
        tm.start_time = Instant::now() - Duration::from_millis(tm.optimum_time_ms());
        assert!(tm.check_time_for(generation));

        tm.optimum_time_ms
            .store(tm.optimum_time_ms() * 4, Ordering::Relaxed);
        assert!(!tm.is_time_up());
        record_abort(Some(&tm));
        assert!(tm.timed_out());
    }
}
