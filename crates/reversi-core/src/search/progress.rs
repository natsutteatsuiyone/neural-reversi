//! Search progress reporting.

use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::counters::SearchCounters;
use crate::search::result::SearchResult;
use crate::search::root_move::RootMove;
use crate::square::Square;

/// Progress information reported during an ongoing search.
pub struct SearchProgress {
    /// Current search depth completed.
    pub depth: Depth,
    /// Overall target search depth (or final reported depth in result snapshots).
    pub target_depth: Depth,
    /// Best score found so far.
    pub score: Score,
    /// Best move found so far, or [`None`] when there is no legal move.
    pub best_move: Option<Square>,
    /// Selectivity the reported iteration ran at.
    pub selectivity: Selectivity,
    /// Total nodes reported by all search threads.
    pub nodes: u64,
    /// Principal variation (sequence of best moves).
    pub pv_line: Vec<Square>,
    /// Whether the search is in endgame phase.
    pub is_endgame: bool,
    /// Main-thread counters during midgame iterations, or all-thread counters
    /// during endgame iterations and in the final report.
    pub counters: SearchCounters,
    /// Merged midgame counters and their timestamp, on the first endgame
    /// iteration after a midgame handoff.
    #[cfg(feature = "search-stats")]
    pub endgame_start: Option<(std::time::Instant, SearchCounters)>,
}

/// Callback invoked to report [`SearchProgress`] during a search.
pub type SearchProgressCallback = dyn Fn(SearchProgress) + Send + Sync + 'static;

impl SearchProgress {
    /// Builds a root iteration report with the supplied counter snapshot.
    pub(crate) fn from_iteration(
        ctx: &SearchContext,
        rm: &RootMove,
        depth: Depth,
        target_depth: Depth,
        score: Score,
        counters: SearchCounters,
        is_endgame: bool,
    ) -> Self {
        Self {
            depth,
            target_depth,
            score,
            best_move: Some(rm.sq),
            selectivity: ctx.selectivity,
            nodes: counters.n_nodes,
            pv_line: rm.pv.clone(),
            is_endgame,
            counters,
            #[cfg(feature = "search-stats")]
            endgame_start: None,
        }
    }

    /// Builds the final progress report from a completed search result.
    pub(crate) fn from_result(result: &SearchResult) -> Self {
        Self {
            depth: result.depth(),
            target_depth: result.depth(),
            score: result.score().unwrap_or(Score::ZERO),
            selectivity: result.selectivity(),
            best_move: result.best_move(),
            nodes: result.n_nodes(),
            pv_line: result.pv_line().to_vec(),
            is_endgame: result.is_endgame(),
            counters: result.counters(),
            #[cfg(feature = "search-stats")]
            endgame_start: None,
        }
    }
}
