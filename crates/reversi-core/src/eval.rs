//! Neural network-based position evaluation.
//!
//! This module provides phase-adaptive evaluation using two neural networks:
//! - Main network: General-purpose network for all positions
//! - Small network: Optimized for endgame (ply 30..50 only)

pub(crate) mod cache;
mod feature_transformer;
mod network;
mod network_small;
mod nrw1;
pub mod pattern_feature;
mod util;

pub use network::Network;
pub use network_small::NetworkSmall;

use std::env;
use std::io;
use std::path::Path;

use crate::board::Board;
use crate::constants::INITIAL_EMPTY_COUNT;
use crate::eval::cache::EvalCache;
use crate::eval::network_small::{ENDGAME_END_PLY, ENDGAME_START_PLY};
use crate::eval::pattern_feature::PatternFeature;
use crate::score::Score;

/// Filename for the main neural network weights (NRW1 format).
pub const EVAL_FILE_NAME: &str = eval_weights::MAIN_FILE_NAME;

/// Filename for the small neural network weights (NRW1 format).
pub const EVAL_SM_FILE_NAME: &str = eval_weights::SMALL_FILE_NAME;

/// Log2 of the number of evaluation cache entries.
const EVAL_CACHE_SIZE_LOG2: u32 = 18;

/// Which neural network to use for evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalMode {
    /// Use the main network for evaluation.
    Main,
    /// Use the small network for endgame (ply 30..50 only).
    Small,
}

impl EvalMode {
    /// Returns whether the main network (and thus the eval cache) evaluates
    /// positions at `ply` in this mode.
    #[inline(always)]
    pub(crate) fn uses_main_network(self, ply: usize) -> bool {
        self == EvalMode::Main || !(ENDGAME_START_PLY..ENDGAME_END_PLY).contains(&ply)
    }
}

/// A position evaluator backed by dual neural networks.
pub struct Eval {
    /// Main neural network for evaluation at any game phase.
    network: Network,
    /// Small network optimized for endgame evaluation.
    network_sm: NetworkSmall,
    /// Evaluation cache to avoid redundant neural network computation.
    cache: EvalCache,
}

impl Eval {
    /// Loads weights from the executable's directory, using defaults for missing files.
    ///
    /// # Errors
    ///
    /// Returns an error if the executable's directory cannot be determined,
    /// an override or default weight file cannot be read, or the weights cannot
    /// be decoded.
    pub fn new() -> io::Result<Self> {
        let exe_path = env::current_exe()?;
        let exe_dir = exe_path.parent().ok_or_else(|| {
            io::Error::other(format!(
                "Cannot determine executable directory: path '{}' has no parent",
                exe_path.display()
            ))
        })?;

        let eval_file_path = exe_dir.join(EVAL_FILE_NAME);
        let eval_sm_file_path = exe_dir.join(EVAL_SM_FILE_NAME);

        let eval_override = eval_file_path.is_file().then_some(eval_file_path);
        let eval_sm_override = eval_sm_file_path.is_file().then_some(eval_sm_file_path);

        Self::with_weight_files(eval_override.as_deref(), eval_sm_override.as_deref())
    }

    /// Loads each network from the given path or uses its default weights for [`None`].
    ///
    /// # Errors
    ///
    /// Returns an error if a supplied or default weight file cannot be read or
    /// the weights cannot be decoded.
    pub fn with_weight_files(
        eval_path: Option<&Path>,
        eval_sm_path: Option<&Path>,
    ) -> io::Result<Self> {
        let network = match eval_path {
            Some(path) => load_weights(path, Network::new),
            None => eval_weights::main_bytes().and_then(Network::from_bytes),
        }?;

        let network_sm = match eval_sm_path {
            Some(path) => load_weights(path, NetworkSmall::new),
            None => eval_weights::small_bytes().and_then(NetworkSmall::from_bytes),
        }?;

        Ok(Eval {
            network,
            network_sm,
            cache: EvalCache::new(EVAL_CACHE_SIZE_LOG2),
        })
    }

    /// Evaluates the position with the main network and cache.
    ///
    /// `feature` must be the side to move's pattern feature at `ply`, and
    /// `key` the hash of the same board — precomputed so callers can
    /// [`prefetch`](Self::prefetch) the cache line first.
    /// Intended for the main-network path — see [`EvalMode::uses_main_network`].
    #[inline(always)]
    pub(crate) fn evaluate_main(&self, feature: &PatternFeature, ply: usize, key: u64) -> Score {
        self.cache
            .get_or_insert_with(key, || self.network.evaluate(feature, ply))
    }

    /// Evaluates the position with the small network (no cache).
    ///
    /// `feature` must be the side to move's pattern feature at `ply`.
    /// Intended for the small-network path — see [`EvalMode::uses_main_network`].
    #[inline(always)]
    pub(crate) fn evaluate_small(&self, feature: &PatternFeature, ply: usize) -> Score {
        self.network_sm.evaluate(feature, ply)
    }

    /// Evaluates the position with the small network (no cache) and computes an
    /// auxiliary complexity risk score from its 16 pooled hidden activations.
    #[inline(always)]
    pub(crate) fn evaluate_small_with_complexity(
        &self,
        feature: &PatternFeature,
        ply: usize,
        complexity_weights: &crate::util::align::Align64<[i16; 16]>,
        complexity_bias: i32,
    ) -> (Score, i32) {
        self.network_sm
            .evaluate_with_complexity(feature, ply, complexity_weights, complexity_bias)
    }

    /// Evaluates a position without using the cache.
    ///
    /// Positions with fewer than four discs use ply zero. Full boards return
    /// the exact final score.
    pub fn evaluate_simple(&self, board: &Board, eval_mode: EvalMode) -> Score {
        let n_empties = board.empty_count() as usize;
        if n_empties == 0 {
            return board.full_board_score();
        }

        let ply = INITIAL_EMPTY_COUNT.saturating_sub(n_empties);
        let feature = PatternFeature::from_board(board);

        if eval_mode.uses_main_network(ply) {
            self.network.evaluate(&feature, ply)
        } else {
            self.network_sm.evaluate(&feature, ply)
        }
    }

    /// Software-prefetches the eval-cache line for `key`.
    ///
    /// Issue this between `make_move` and `evaluate` so the load overlaps
    /// with intervening SIMD work (e.g. pattern-feature updates). Only
    /// useful when the next eval call will probe the cache — see
    /// [`EvalMode::uses_main_network`].
    #[inline(always)]
    pub(crate) fn prefetch(&self, key: u64) {
        self.cache.prefetch(key);
    }

    /// Clears the evaluation cache.
    pub fn clear_cache(&self) {
        self.cache.clear();
    }

    #[cfg(test)]
    pub(crate) fn shared_for_tests() -> std::sync::Arc<Self> {
        use std::sync::{Arc, OnceLock};

        static EVAL: OnceLock<Arc<Eval>> = OnceLock::new();
        EVAL.get_or_init(|| {
            Arc::new(
                Self::with_weight_files(None, None).expect("embedded evaluation weights must load"),
            )
        })
        .clone()
    }
}

fn missing_weights_error(path: &Path) -> io::Error {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("weights file");
    io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "Missing weights \"{name}\".\nExpected to find the file at: {path}.",
            path = path.display(),
        ),
    )
}

/// Loads weights from `path`, naming the file in any error.
fn load_weights<T>(path: &Path, load: fn(&Path) -> io::Result<T>) -> io::Result<T> {
    load(path).map_err(|err| match err.kind() {
        io::ErrorKind::NotFound => missing_weights_error(path),
        kind => io::Error::new(
            kind,
            format!("Cannot load weights \"{}\": {err}", path.display()),
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::pattern_feature::PatternFeatures;

    #[test]
    fn main_mode_uses_the_main_network_at_every_ply() {
        for ply in [
            0,
            1,
            ENDGAME_START_PLY - 1,
            ENDGAME_START_PLY,
            ENDGAME_START_PLY + 1,
            59,
        ] {
            assert!(
                EvalMode::Main.uses_main_network(ply),
                "Main mode must use the main network at ply {ply}"
            );
        }
    }

    #[test]
    fn small_mode_switches_networks_at_the_endgame_boundary() {
        assert!(EvalMode::Small.uses_main_network(0));
        assert!(EvalMode::Small.uses_main_network(ENDGAME_START_PLY - 1));
        assert!(!EvalMode::Small.uses_main_network(ENDGAME_START_PLY));
        assert!(!EvalMode::Small.uses_main_network(ENDGAME_START_PLY + 1));
        assert!(!EvalMode::Small.uses_main_network(ENDGAME_END_PLY - 1));
        assert!(EvalMode::Small.uses_main_network(ENDGAME_END_PLY));
        assert!(EvalMode::Small.uses_main_network(59));
    }

    #[test]
    fn missing_weights_error_is_not_found_and_names_the_file() {
        let err = missing_weights_error(Path::new("some/dir/eval-test.zst"));
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(
            err.to_string().contains("eval-test.zst"),
            "message should name the file: {err}"
        );
    }

    #[test]
    fn missing_weights_error_falls_back_when_path_has_no_file_name() {
        // `..` has no file name component, exercising the `unwrap_or` fallback.
        let err = missing_weights_error(Path::new(".."));
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.to_string().contains("weights file"));
    }

    #[test]
    fn load_weights_names_the_file_when_its_content_is_invalid() {
        let err = load_weights(Path::new("some/dir/eval-test.zst"), |_| {
            Err::<(), _>(io::Error::new(io::ErrorKind::InvalidData, "bad magic"))
        })
        .unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("eval-test.zst"), "{err}");
        assert!(err.to_string().contains("bad magic"), "{err}");
    }

    #[test]
    fn evaluate_simple_returns_the_exact_terminal_score_with_no_empties() {
        let eval = Eval::shared_for_tests();
        // A full board has zero empties, so the network is bypassed for the
        // exact final score.
        let board = Board::from_bitboards(u64::MAX, 0);
        assert_eq!(board.empty_count(), 0);
        assert_eq!(
            eval.evaluate_simple(&board, EvalMode::Main),
            board.full_board_score()
        );
    }

    #[test]
    fn evaluate_main_agrees_with_the_uncached_path() {
        let eval = Eval::shared_for_tests();
        let board = Board::new();
        let ply = INITIAL_EMPTY_COUNT - board.empty_count() as usize;
        let feature = PatternFeatures::new(&board, ply);

        // evaluate_simple bypasses the eval cache, so it pins the expected
        // value for both the cache-fill call and the cache-hit call.
        let expected = eval.evaluate_simple(&board, EvalMode::Main);
        let key = board.hash();
        assert_eq!(
            eval.evaluate_main(feature.p_feature(ply), ply, key),
            expected
        );
        assert_eq!(
            eval.evaluate_main(feature.p_feature(ply), ply, key),
            expected
        );
    }

    #[test]
    fn evaluate_simple_clamps_ply_to_zero_with_fewer_than_four_discs() {
        let eval = Eval::shared_for_tests();
        for (player, opponent) in [(0, 0), (1, 0), (1, 2), (1, 6)] {
            let board = Board::from_bitboards(player, opponent);
            let feature = PatternFeature::from_board(&board);
            let expected = eval.network.evaluate(&feature, 0);
            for mode in [EvalMode::Main, EvalMode::Small] {
                assert_eq!(eval.evaluate_simple(&board, mode), expected);
            }
        }
    }
}
