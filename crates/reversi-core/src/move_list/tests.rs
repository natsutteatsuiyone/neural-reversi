use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::legal_moves::LegalMoves;
use crate::player_color::PlayerColor;
use crate::square::Square;
use rand::{RngExt, SeedableRng, rngs::StdRng};

use super::MoveList;

#[test]
fn no_moves_yield_an_empty_list() {
    let board = Board::from_bitboards(u64::MAX, 0);
    let move_list = MoveList::new(&board);
    assert_eq!(move_list.count(), 0);
    assert!(move_list.first().is_none());
}

#[test]
fn retain_keeps_only_matching_moves() {
    let board = Board::new();
    let mut move_list = MoveList::new(&board);
    let squares: Vec<Square> = move_list.iter().map(|m| m.sq).collect();

    // Dropping the first and third moves makes both kept moves change slots.
    move_list.retain(&board, |mv| mv.sq != squares[0] && mv.sq != squares[2]);

    let kept: Vec<Square> = move_list.iter().map(|m| m.sq).collect();
    assert_eq!(kept, vec![squares[1], squares[3]]);
}

#[test]
fn sort_orders_moves_by_descending_value() {
    let board = Board::new();
    let legal = board.legal_moves();
    // Two and three moves take the compare-and-swap networks, four the general sort.
    let cases: [&[i32]; 9] = [
        &[10, 20],
        &[20, 10],
        &[10, 20, 30],
        &[10, 30, 20],
        &[20, 10, 30],
        &[20, 30, 10],
        &[30, 10, 20],
        &[30, 20, 10],
        &[10, 30, 20, 40],
    ];

    for values in cases {
        let mask = legal
            .iter()
            .take(values.len())
            .fold(0u64, |mask, sq| mask | 1u64 << sq.index());
        let mut move_list = MoveList::with_moves(&board, legal & Bitboard::new(mask));
        for (mv, &value) in move_list.iter_mut().zip(values) {
            mv.value = value;
        }
        let mut expected: Vec<(i32, Square)> = move_list.iter().map(|m| (m.value, m.sq)).collect();
        expected.sort_unstable_by_key(|&(value, _)| std::cmp::Reverse(value));

        move_list.sort();

        let sorted: Vec<(i32, Square)> = move_list.iter().map(|m| (m.value, m.sq)).collect();
        assert_eq!(sorted, expected, "{values:?}");
    }
}

#[test]
fn best_first_iter_yields_moves_by_descending_value() {
    let board = Board::new();
    let mut move_list = MoveList::new(&board);
    move_list.moves[0].value = 2;
    move_list.moves[1].value = 5;
    move_list.moves[2].value = 10;
    move_list.moves[3].value = 15;

    let mut iter = move_list.best_first_iter();
    assert_eq!(iter.next().unwrap().value, 15);
    assert_eq!(iter.next().unwrap().value, 10);
    assert_eq!(iter.next().unwrap().value, 5);
    assert_eq!(iter.next().unwrap().value, 2);
    assert!(iter.next().is_none());
}

#[test]
fn best_first_iter_yields_a_single_move_once() {
    let board = Board::from_bitboards(Square::A1.bitboard(), Square::B1.bitboard());
    let mut move_list = MoveList::new(&board);

    let mut iter = move_list.best_first_iter();
    assert_eq!(iter.next().map(|mv| mv.sq), Some(Square::C1));
    assert!(iter.next().is_none());
}

/// Independent eight-direction flip reference used to cross-check move
/// generation without depending on any SIMD backend.
fn reference_flip(sq: Square, p: u64, o: u64) -> u64 {
    const DIRECTIONS: [(i32, i32); 8] = [
        (1, 0),
        (0, 1),
        (1, 1),
        (-1, 1),
        (-1, 0),
        (0, -1),
        (-1, -1),
        (1, -1),
    ];

    let sq_idx = sq.index() as i32;
    let x = sq_idx & 7;
    let y = sq_idx >> 3;
    let mut flipped = 0u64;

    for (dx, dy) in DIRECTIONS {
        let mut cx = x + dx;
        let mut cy = y + dy;
        let mut line = 0u64;

        while (0..8).contains(&cx) && (0..8).contains(&cy) {
            let bit = 1u64 << (cy * 8 + cx);
            if o & bit != 0 {
                line |= bit;
            } else {
                if line != 0 && p & bit != 0 {
                    flipped |= line;
                }
                break;
            }
            cx += dx;
            cy += dy;
        }
    }

    flipped
}

/// Cross-checks generated moves against the legal-move bitboard and an
/// independent flip reference over a random board sweep. When run on an AVX-512
/// build (e.g. `cargo make test-x86-v4` on an AVX-512 host) this also exercises
/// the move-list `flip2_wide_load` kernel, which the dispatcher-level `flip`
/// tests never reach -- CI compiles the v4 backend but does not run it, so that
/// kernel is covered only when the suite runs on AVX-512 hardware.
#[test]
fn generated_moves_match_legal_bitboard_and_flip_reference() {
    let mut rng = StdRng::seed_from_u64(0xa1b2_c3d4_e5f6_0718);
    let mut saw_multi_move = false;

    for _ in 0..4096 {
        let p: u64 = rng.random();
        let o = rng.random::<u64>() & !p; // keep player/opponent disjoint

        if assert_moves_match_reference(&Board::from_bitboards(p, o)) >= 2 {
            saw_multi_move = true;
        }
    }

    assert!(saw_multi_move, "expected to exercise multi-move positions");
}

/// Two opponent discs make wipeouts common, so the wipeout check of
/// [`assert_moves_match_reference`] sees them at every position of a list.
#[test]
fn wipeout_cache_matches_flip_reference_with_two_opponent_discs() {
    let mut rng = StdRng::seed_from_u64(0x0f1e_2d3c_4b5a_6978);
    let mut saw_partial_wipeout = false;

    for _ in 0..4096 {
        let o = (1u64 << rng.random_range(0..64)) | (1u64 << rng.random_range(0..64));
        let p = rng.random::<u64>() & !o;
        let board = Board::from_bitboards(p, o);

        let n_moves = assert_moves_match_reference(&board);
        let n_wipeouts = MoveList::new(&board)
            .iter()
            .filter(|mv| mv.flipped.bits() == o)
            .count();
        if (1..n_moves).contains(&n_wipeouts) {
            saw_partial_wipeout = true;
        }
    }

    assert!(
        saw_partial_wipeout,
        "expected lists that mix wipeouts with other moves"
    );
}

#[test]
fn set_up_positions_with_35_moves() {
    let positions = [
        "-OX-----\
         -OXOOOO-\
         ---X-XX-\
         --O---OX\
         -OXO-X--\
         -XXXXXO-\
         -OXO-OO-\
         --------",
        "-----X--\
         -O-OXOO-\
         -OXXXO--\
         -OXOO---\
         -O-O--O-\
         -XX--XXO\
         XOO--OOX\
         --------",
    ];

    for position in positions {
        let board = Board::from_string(position, PlayerColor::Black).unwrap();
        assert_eq!(assert_moves_match_reference(&board), 35, "{position}");
        assert_eq!(board.legal_moves().count() as usize, LegalMoves::MAX_COUNT);
    }
}

/// Checks that the move list holds exactly the legal moves of `board`, each
/// with the flips of [`reference_flip`], and that its wipeout move is one of
/// the moves flipping every opponent disc, then returns the move count.
fn assert_moves_match_reference(board: &Board) -> usize {
    let (p, o) = (board.player().bits(), board.opponent().bits());
    let move_list = MoveList::new(board);

    let legal = board.legal_moves().bits();
    assert_eq!(move_list.count() as u32, legal.count_ones());

    let mut squares = 0u64;
    for mv in move_list.iter() {
        let bit = 1u64 << mv.sq.index();
        assert_eq!(legal & bit, bit, "generated an illegal move {:?}", mv.sq);
        squares |= bit;
        assert_eq!(
            mv.flipped.bits(),
            reference_flip(mv.sq, p, o),
            "flip mismatch at {:?} p={p:#018x} o={o:#018x}",
            mv.sq
        );
    }
    assert_eq!(
        squares, legal,
        "move set must equal the legal-move bitboard"
    );

    let wipeouts: Vec<Square> = move_list
        .iter()
        .filter(|mv| reference_flip(mv.sq, p, o) == o)
        .map(|mv| mv.sq)
        .collect();
    match move_list.wipeout_move() {
        Some(sq) => assert!(wipeouts.contains(&sq), "{sq:?} is not a wipeout"),
        None => assert!(wipeouts.is_empty(), "missed wipeout {wipeouts:?}"),
    }

    move_list.count()
}

#[test]
fn wipeout_move_and_retain_refresh_wipeout_cache() {
    let board = Board::from_bitboards(Square::A1.bitboard(), Square::B1.bitboard());
    let mut move_list = MoveList::new(&board);
    assert_eq!(move_list.wipeout_move(), Some(Square::C1));

    move_list.retain(&board, |mv| mv.sq == Square::C1);
    assert_eq!(move_list.wipeout_move(), Some(Square::C1));

    move_list.retain(&board, |_| false);
    assert_eq!(move_list.count(), 0);
    assert_eq!(move_list.wipeout_move(), None);
}

#[test]
fn swap_moves_reorders_list() {
    let board = Board::new();
    let mut move_list = MoveList::new(&board);
    let original: Vec<Square> = move_list.iter().map(|m| m.sq).collect();
    assert_eq!(original.len(), 4);

    move_list.swap_moves(0, 2);
    let after_swap: Vec<Square> = move_list.iter().map(|m| m.sq).collect();
    assert_eq!(
        after_swap,
        vec![original[2], original[1], original[0], original[3]]
    );
}

#[test]
fn best_first_iter_size_hint_and_tie_breaking() {
    let board = Board::new();
    let mut move_list = MoveList::new(&board);
    let squares: Vec<Square> = move_list.iter().map(|m| m.sq).collect();
    for (i, mv) in move_list.iter_mut().enumerate() {
        mv.value = if i < 2 { 10 } else { 1 };
    }

    let mut iter = move_list.best_first_iter();
    assert_eq!(iter.size_hint(), (4, Some(4)));

    // Tie-breaking must prefer the earlier move (index 0 over index 1).
    let first = iter.next().unwrap();
    assert_eq!(first.sq, squares[0]);
    assert_eq!(iter.size_hint(), (3, Some(3)));

    let second = iter.next().unwrap();
    assert_eq!(second.sq, squares[1]);
    assert_eq!(iter.size_hint(), (2, Some(2)));

    assert!(iter.next().is_some());
    assert_eq!(iter.size_hint(), (1, Some(1)));

    assert!(iter.next().is_some());
    assert_eq!(iter.size_hint(), (0, Some(0)));
    assert!(iter.next().is_none());
}

#[test]
fn clone_copies_every_move() {
    let board = Board::new();
    let mut move_list = MoveList::new(&board);
    for (mv, value) in move_list.iter_mut().zip(1..) {
        mv.value = value;
    }
    let cloned = move_list.clone();

    let fields =
        |list: &MoveList| -> Vec<_> { list.iter().map(|m| (m.sq, m.flipped, m.value)).collect() };
    assert_eq!(fields(&cloned), fields(&move_list));
}
