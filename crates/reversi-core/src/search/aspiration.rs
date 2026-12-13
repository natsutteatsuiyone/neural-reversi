//! Aspiration window construction and retry widening for root search.

use crate::score::{DiscScore, Score};
use crate::search::Depth;

/// Minimum midgame iteration depth at which a narrowed aspiration window is used.
pub(super) const ASPIRATION_MIN_DEPTH: Depth = 5;
const MIDGAME_DELTA: Score = Score::from_disc_diff(DiscScore::new(2));
const MSS_DIVISOR: i64 = 10193;
const HELPER_WIDTH_STEP: i32 = Score::SCALE / 4;
const HELPER_WIDTH_CYCLE: usize = 8;

/// Computes the initial midgame aspiration window `(alpha, beta, delta)` from
/// the running `(average_score, mean_squared_score)` history and helper index.
///
/// Falls back to the full `(-Score::INF, Score::INF)` window below
/// [`ASPIRATION_MIN_DEPTH`] or when no score history has been seeded yet.
pub(super) fn midgame_window(
    depth: Depth,
    history: Option<(Score, i64)>,
    helper_index: usize,
) -> (Score, Score, Score) {
    if let Some((average, mean_squared)) = history.filter(|_| depth >= ASPIRATION_MIN_DEPTH) {
        let steps = (helper_index % HELPER_WIDTH_CYCLE) as i32;
        let delta =
            MIDGAME_DELTA + HELPER_WIDTH_STEP * steps + (mean_squared.abs() / MSS_DIVISOR) as i32;
        (
            (average - delta).max(-Score::INF),
            (average + delta).min(Score::INF),
            delta,
        )
    } else {
        (-Score::INF, Score::INF, MIDGAME_DELTA)
    }
}

/// Runs `search` with aspiration retries, widening `(alpha, beta)` by `delta`
/// (growing by 1.5x per retry) until the returned score lands inside the window
/// or the search aborts.
///
/// Returns `(score, window_clean)`, where `window_clean` is `true` if no retry
/// was needed.
pub(super) fn retry_midgame(
    alpha: &mut Score,
    beta: &mut Score,
    mut delta: Score,
    mut search: impl FnMut(Score, Score) -> (Score, bool),
) -> (Score, bool) {
    let mut window_clean = true;
    loop {
        let (score, aborted) = search(*alpha, *beta);
        if aborted || !widen_aspiration_window(score, alpha, beta, delta) {
            return (score, window_clean);
        }
        window_clean = false;
        delta += delta / 2;
    }
}

/// Widens `(*alpha, *beta)` by `delta` when `score` fails low or high.
///
/// Returns `true` if a re-search is required and `false` when `score` lies
/// strictly inside `(*alpha, *beta)`.
pub(crate) fn widen_aspiration_window(
    score: Score,
    alpha: &mut Score,
    beta: &mut Score,
    delta: Score,
) -> bool {
    if score <= *alpha {
        *beta = *alpha;
        *alpha = (score - delta).max(-Score::INF);
    } else if score >= *beta {
        *alpha = (*beta - delta).max(*alpha);
        *beta = (score + delta).min(Score::INF);
    } else {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midgame_window_uses_full_bounds_below_min_depth_or_without_history() {
        let history = Some((Score::from_disc_diff(DiscScore::new(4)), 0));
        assert_eq!(
            midgame_window(ASPIRATION_MIN_DEPTH - 1, history, 0),
            (-Score::INF, Score::INF, MIDGAME_DELTA)
        );
        assert_eq!(
            midgame_window(ASPIRATION_MIN_DEPTH, None, 3),
            (-Score::INF, Score::INF, MIDGAME_DELTA)
        );
    }

    #[test]
    fn midgame_window_scales_with_helper_index_mss_and_clamps_to_inf() {
        let avg = Score::from_disc_diff(DiscScore::new(6));
        let (a0, b0, d0) = midgame_window(ASPIRATION_MIN_DEPTH, Some((avg, 0)), 0);
        assert_eq!(d0, MIDGAME_DELTA);
        assert_eq!((a0, b0), (avg - d0, avg + d0));

        // Helper index cycles mod HELPER_WIDTH_CYCLE.
        let (_, _, d3) = midgame_window(ASPIRATION_MIN_DEPTH, Some((avg, 0)), 3);
        let (_, _, d_wrapped) =
            midgame_window(ASPIRATION_MIN_DEPTH, Some((avg, 0)), 3 + HELPER_WIDTH_CYCLE);
        assert_eq!(d3, MIDGAME_DELTA + HELPER_WIDTH_STEP * 3);
        assert_eq!(d3, d_wrapped);

        // Negative or positive MSS widens delta symmetrically by |mss| / MSS_DIVISOR.
        let mss = MSS_DIVISOR * 5;
        let (_, _, d_pos) = midgame_window(ASPIRATION_MIN_DEPTH, Some((avg, mss)), 0);
        let (_, _, d_neg) = midgame_window(ASPIRATION_MIN_DEPTH, Some((avg, -mss)), 0);
        assert_eq!(d_pos, MIDGAME_DELTA + 5);
        assert_eq!(d_neg, d_pos);

        // Clamps to [-Score::INF, Score::INF] near score extremes.
        let (lo, hi, _) = midgame_window(ASPIRATION_MIN_DEPTH, Some((Score::INF - 1, 0)), 0);
        assert!(lo > -Score::INF);
        assert_eq!(hi, Score::INF);

        let (lo, hi, _) = midgame_window(ASPIRATION_MIN_DEPTH, Some((-Score::INF + 1, 0)), 0);
        assert_eq!(lo, -Score::INF);
        assert!(hi < Score::INF);
    }

    #[test]
    fn widen_aspiration_window_handles_inside_fail_low_fail_high_and_clamping() {
        let delta = Score::from_disc_diff(DiscScore::new(2));

        // Strictly inside: no retry needed, bounds unchanged.
        let (mut a, mut b) = (Score::from_raw(-100), Score::from_raw(100));
        assert!(!widen_aspiration_window(Score::ZERO, &mut a, &mut b, delta));
        assert_eq!((a, b), (Score::from_raw(-100), Score::from_raw(100)));

        // Fail low (score <= alpha): beta collapses to old alpha, alpha lowers by delta.
        let (mut a, mut b) = (Score::from_raw(-100), Score::from_raw(100));
        assert!(widen_aspiration_window(
            Score::from_raw(-100),
            &mut a,
            &mut b,
            delta
        ));
        assert_eq!(b, Score::from_raw(-100));
        assert_eq!(a, Score::from_raw(-100) - delta);

        // Fail high (score >= beta): alpha never decreases, beta raises by delta.
        let (mut a, mut b) = (Score::from_raw(50), Score::from_raw(100));
        assert!(widen_aspiration_window(
            Score::from_raw(100),
            &mut a,
            &mut b,
            delta
        ));
        assert_eq!(a, Score::from_raw(50));
        assert_eq!(b, Score::from_raw(100) + delta);

        // Boundary clamping at ±Score::INF.
        let (mut a, mut b) = (-Score::INF + 10, Score::INF);
        assert!(widen_aspiration_window(
            -Score::INF + 5,
            &mut a,
            &mut b,
            delta
        ));
        assert_eq!(a, -Score::INF);

        let (mut a, mut b) = (-Score::INF, Score::INF - 10);
        assert!(widen_aspiration_window(
            Score::INF - 5,
            &mut a,
            &mut b,
            delta
        ));
        assert_eq!(b, Score::INF);
    }

    #[test]
    fn retry_midgame_widens_until_in_window_and_stops_on_abort() {
        let (mut a, mut b) = (Score::from_raw(-50), Score::from_raw(50));
        let (score, clean) = retry_midgame(&mut a, &mut b, Score::from_raw(100), |_, _| {
            (Score::from_raw(10), false)
        });
        assert_eq!(score, Score::from_raw(10));
        assert!(clean);

        // Fails high twice with 1.5x delta growth before landing inside.
        let (mut a, mut b) = (Score::from_raw(0), Score::from_raw(100));
        let mut windows = Vec::new();
        let (score, clean) = retry_midgame(&mut a, &mut b, Score::from_raw(100), |alpha, beta| {
            windows.push((alpha, beta));
            if beta.value() <= 250 {
                (beta, false)
            } else {
                (Score::from_raw(240), false)
            }
        });
        assert_eq!(score, Score::from_raw(240));
        assert!(!clean);
        assert_eq!(
            windows,
            vec![
                (Score::from_raw(0), Score::from_raw(100)),
                (Score::from_raw(0), Score::from_raw(200)),
                (Score::from_raw(50), Score::from_raw(350)),
            ]
        );

        // Aborted search returns immediately without retrying.
        let (mut a, mut b) = (Score::from_raw(0), Score::from_raw(100));
        let mut calls = 0;
        let (score, clean) = retry_midgame(&mut a, &mut b, Score::from_raw(100), |_, beta| {
            calls += 1;
            (beta, true)
        });
        assert_eq!(calls, 1);
        assert_eq!(score, Score::from_raw(100));
        assert!(clean);
    }
}
