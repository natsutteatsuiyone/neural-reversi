//! Search options and configuration.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::constants::MAX_THREADS;
use crate::eval::EvalMode;
use crate::level::Level;

use super::time_control::TimeControlMode;
use super::{SearchProgressCallback, StopToken};

/// Number of CPUs available to this process, falling back to 1.
pub(crate) fn available_cpus() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// Configuration options for search initialization.
pub struct SearchOptions {
    pub(crate) tt_mb_size: usize,
    pub(crate) n_threads: usize,
    pub(crate) eval_path: Option<PathBuf>,
    pub(crate) eval_sm_path: Option<PathBuf>,
}

impl SearchOptions {
    /// Creates search options with the specified transposition table size and defaults for
    /// other parameters.
    #[must_use]
    pub fn new(tt_mb_size: usize) -> Self {
        SearchOptions {
            tt_mb_size,
            ..Default::default()
        }
    }

    /// Overrides the number of search threads.
    #[must_use]
    pub fn with_threads(mut self, n_threads: Option<usize>) -> Self {
        if let Some(value) = n_threads {
            self.n_threads = value;
        }
        self
    }

    /// Sets custom paths for the neural network weight files.
    #[must_use]
    pub fn with_eval_paths(
        mut self,
        eval_path: Option<&Path>,
        eval_sm_path: Option<&Path>,
    ) -> Self {
        self.eval_path = eval_path.map(Path::to_path_buf);
        self.eval_sm_path = eval_sm_path.map(Path::to_path_buf);
        self
    }
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            tt_mb_size: 512,
            n_threads: available_cpus().min(MAX_THREADS),
            eval_path: None,
            eval_sm_path: None,
        }
    }
}

/// Search constraint definition.
pub enum SearchConstraint {
    Level(Level),
    Time(TimeControlMode),
}

/// Options for a single search run.
pub struct SearchRunOptions {
    pub(super) constraint: SearchConstraint,
    pub(super) multi_pv: bool,
    pub(super) callback: Option<Arc<SearchProgressCallback>>,
    pub(super) eval_mode: Option<EvalMode>,
    pub(super) probcut_disabled: bool,
    pub(super) stop_token: Option<StopToken>,
}

impl SearchRunOptions {
    fn with_constraint(constraint: SearchConstraint) -> Self {
        SearchRunOptions {
            constraint,
            multi_pv: false,
            callback: None,
            eval_mode: None,
            probcut_disabled: false,
            stop_token: None,
        }
    }

    /// Creates search run options with a level constraint.
    #[must_use]
    pub fn with_level(level: Level) -> Self {
        Self::with_constraint(SearchConstraint::Level(level))
    }

    /// Creates search run options with a time constraint.
    #[must_use]
    pub fn with_time(mode: TimeControlMode) -> Self {
        Self::with_constraint(SearchConstraint::Time(mode))
    }

    /// Disables midgame ProbCut pruning and the reductions gated on it,
    /// yielding unpruned midgame scores for data generation.
    #[must_use]
    pub fn disable_probcut(mut self) -> Self {
        self.probcut_disabled = true;
        self
    }

    /// Enables multi-PV mode.
    #[must_use]
    pub fn multi_pv(mut self, enabled: bool) -> Self {
        self.multi_pv = enabled;
        self
    }

    /// Sets the progress callback.
    ///
    /// The callback may query [`Engine::timed_out`] and [`Engine::tt_usage_rate`]
    /// for any open game. The timeout flag is updated just before the
    /// final report. Calling an operation that waits for this game or the
    /// engine's turn from the callback will deadlock.
    ///
    /// [`Engine::timed_out`]: crate::engine::Engine::timed_out
    /// [`Engine::tt_usage_rate`]: crate::engine::Engine::tt_usage_rate
    #[must_use]
    pub fn callback<F>(mut self, f: F) -> Self
    where
        F: Fn(super::SearchProgress) + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(f));
        self
    }

    /// Forces a specific evaluation mode.
    ///
    /// Only the midgame search follows it: the endgame solve always picks its
    /// own networks.
    #[must_use]
    pub fn with_eval_mode(mut self, mode: EvalMode) -> Self {
        self.eval_mode = Some(mode);
        self
    }

    /// Lets `token` stop the run from another thread.
    #[must_use]
    pub fn stop_token(mut self, token: StopToken) -> Self {
        self.stop_token = Some(token);
        self
    }
}
