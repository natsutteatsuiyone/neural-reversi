//! ProbCut for midgame nodes.

use crate::board::Board;
use crate::probcut;
use crate::probcut::Selectivity;
use crate::score::Score;
use crate::search::Depth;
use crate::search::context::SearchContext;
use crate::search::node_type::NonPV;
use crate::search::threading::SearchThread;
use crate::transposition_table::{Bound, TTEntryData};

use super::pvs;

/// Attempts ProbCut pruning for midgame positions.
///
/// `eval_score` is the corrected static evaluation of `board`.
#[expect(clippy::too_many_arguments)]
pub(super) fn try_probcut(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    beta: Score,
    cut_node: bool,
    eval_score: Score,
    player_moves: u32,
    tt_data: Option<TTEntryData>,
    thread: &mut SearchThread<'_>,
) -> Option<Score> {
    debug_assert!(ctx.selectivity.is_enabled());
    if !beta.is_finite() {
        return None;
    }
    let result = midgame_probcut_decision(
        ctx,
        board,
        depth,
        beta,
        cut_node,
        eval_score,
        player_moves,
        tt_data,
        thread,
    );
    #[cfg(feature = "probcut-trace")]
    probcut::midgame_trace::record(board, depth, beta, cut_node, eval_score, result);
    result
}

#[expect(clippy::too_many_arguments)]
fn midgame_probcut_decision(
    ctx: &mut SearchContext,
    board: &Board,
    depth: Depth,
    beta: Score,
    cut_node: bool,
    eval_score: Score,
    player_moves: u32,
    tt_data: Option<TTEntryData>,
    thread: &mut SearchThread<'_>,
) -> Option<Score> {
    if tt_data.is_some_and(|tt| tt.is_pv()) {
        return None;
    }
    let pc_depth = probcut::probcut_depth(depth);
    let tt_upper = tt_data.filter(|tt| {
        !tt.is_endgame()
            && tt.selectivity() >= ctx.selectivity
            && matches!(tt.bound(), Bound::Upper | Bound::Exact)
    });
    if tt_upper.is_some_and(|tt| tt.depth() > pc_depth && tt.score() < beta) {
        return None;
    }

    if pc_depth == 0 {
        if eval_score < beta {
            return None;
        }
    } else if eval_score < probcut::midgame_fast_screen_floor(cut_node, beta) {
        return None;
    }

    let nf = probcut::MidgameNodeFeatures::from_bitboards(
        board.player(),
        board.opponent(),
        player_moves,
    );
    let win = probcut::midgame_probcut_window_with_features(
        ctx.ply(),
        depth,
        ctx.selectivity,
        cut_node,
        beta,
        eval_score,
        nf,
    );
    if win.pc_beta >= Score::MAX {
        return None;
    }

    if pc_depth == 0 {
        return (eval_score >= win.pc_beta).then_some(beta);
    }

    if tt_upper.is_some_and(|tt| tt.depth() >= pc_depth && tt.score() < win.pc_beta) {
        return None;
    }

    if eval_score < win.screen_beta {
        return None;
    }

    let current_selectivity = ctx.selectivity;
    ctx.selectivity = Selectivity::None;
    let score = pvs::search::<NonPV>(
        ctx,
        board,
        pc_depth,
        win.pc_beta - 1,
        win.pc_beta,
        thread,
        true,
    );
    ctx.selectivity = current_selectivity;
    if thread.should_stop() {
        return None;
    }
    (score >= win.pc_beta).then_some(beta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::INITIAL_EMPTY_COUNT;
    use crate::eval::Eval;
    use crate::move_list::MoveList;
    use crate::score::DiscScore;
    use crate::search::midgame::shallow::evaluate;
    use crate::search::root_move::RootMoves;
    use crate::search::threading::ThreadPool;
    use crate::square::Square;
    use crate::transposition_table::TranspositionTable;

    #[test]
    fn probcut_search_rejects_sentinel_scores_and_restores_selectivity() {
        let board = Board::new().make_move(Square::D3);
        let eval = Eval::shared_for_tests();

        let pool = ThreadPool::new(1);
        let thread = pool.main();
        for depth in [4, 6, 12] {
            let roots = RootMoves::new(&board);
            let move_list = MoveList::new(&board);
            let tt = TranspositionTable::new(0);
            let mut ctx = SearchContext::new(&board, Selectivity::Mid, roots, &tt, &eval);
            let static_eval = evaluate(&ctx, &board);
            let before = ctx.n_nodes;
            for sentinel in [-Score::INF, Score::INF] {
                assert_eq!(
                    thread.with_caches(|t| {
                        try_probcut(
                            &mut ctx,
                            &board,
                            depth,
                            sentinel,
                            true,
                            static_eval,
                            move_list.count() as u32,
                            None,
                            t,
                        )
                    }),
                    None,
                );
            }
            assert_eq!(ctx.n_nodes, before);
            let beta = -Score::INF + 1;
            assert_eq!(
                thread.with_caches(|t| {
                    try_probcut(
                        &mut ctx,
                        &board,
                        depth,
                        beta,
                        true,
                        static_eval,
                        move_list.count() as u32,
                        None,
                        t,
                    )
                }),
                Some(beta),
            );
            assert_eq!(ctx.n_nodes > before, depth >= 6);
            assert_eq!(ctx.selectivity, Selectivity::Mid);
            assert_eq!(ctx.n_empties, board.empty_count());
        }
    }

    #[test]
    fn tt_upper_fail_high_gates_suppress_probcut_without_verification() {
        let board = Board::new().make_move(Square::D3);
        let tt = TranspositionTable::new(1);
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(1);
        let move_list = MoveList::new(&board);
        let beta = Score::from_disc_diff(DiscScore::new(-20));
        let win = probcut::midgame_probcut_window(
            INITIAL_EMPTY_COUNT - board.empty_count() as usize,
            8,
            Selectivity::Mid,
            true,
            beta,
        );

        for (tt_depth, tt_score) in [
            // Gate 1: tt.depth > pc_depth (3 > 2) and tt.score < beta
            (3, beta - 1),
            // Gate 2: tt.depth >= pc_depth (2 >= 2) and tt.score < win.pc_beta
            (2, win.pc_beta - 1),
        ] {
            let mut ctx =
                SearchContext::new(&board, Selectivity::Mid, RootMoves::new(&board), &tt, &eval);
            let static_eval = Score::MAX;
            let slot = tt.probe(&board, board.hash()).slot();
            tt.store(
                slot,
                &board,
                tt_score,
                Bound::Upper,
                tt_depth,
                None,
                Selectivity::Mid,
                false,
                false,
            );
            let tt_data = tt.probe(&board, board.hash()).data();
            let before = ctx.n_nodes;
            assert_eq!(
                pool.main().with_caches(|t| {
                    try_probcut(
                        &mut ctx,
                        &board,
                        8,
                        beta,
                        true,
                        static_eval,
                        move_list.count() as u32,
                        tt_data,
                        t,
                    )
                }),
                None,
            );
            assert_eq!(ctx.n_nodes, before);
        }
    }

    #[test]
    fn tt_pv_entry_suppresses_probcut_without_verification() {
        let board = Board::new().make_move(Square::D3);
        let tt = TranspositionTable::new(1);
        let eval = Eval::shared_for_tests();
        let pool = ThreadPool::new(1);
        let move_list = MoveList::new(&board);
        let beta = Score::from_disc_diff(DiscScore::new(-20));

        let slot = tt.probe(&board, board.hash()).slot();
        tt.store(
            slot,
            &board,
            Score::MAX,
            Bound::Lower,
            2,
            None,
            Selectivity::Mid,
            false,
            true,
        );
        let tt_data = tt.probe(&board, board.hash()).data();
        let mut ctx =
            SearchContext::new(&board, Selectivity::Mid, RootMoves::new(&board), &tt, &eval);
        let before = ctx.n_nodes;
        assert_eq!(
            pool.main().with_caches(|t| {
                try_probcut(
                    &mut ctx,
                    &board,
                    8,
                    beta,
                    true,
                    Score::MAX,
                    move_list.count() as u32,
                    tt_data,
                    t,
                )
            }),
            None,
        );
        assert_eq!(ctx.n_nodes, before);
    }
}
