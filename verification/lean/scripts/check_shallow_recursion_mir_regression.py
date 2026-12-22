"""Detect changes to the three source shallow-search routines in the pinned compiler output."""

from extract_shallow_recursion_mir import verify
from mir_common import PASS
from mir_mutants import check_mir_regression, run_mir_regression_cli


MUTATIONS = {
    "shallow_search": [
        ("_97 = copy _76;", "_97 = copy _3;"),
        ("_111 = copy _3;", "_111 = copy _76;"),
        ("move _94, move _95, move _96", "move _94, move _96, move _95"),
        ("const 18374403900871474942_u64", "const 9187201950435737471_u64"),
        ("_207 = LegalMoves::corners(", "_207 = LegalMoves::non_corners("),
        ("_198 = &mut _152;", "_198 = &mut _3;"),
        ("_259 = copy _152;", "_259 = copy _3;"),
        ("_226 = copy (_127.1: bitboard::Bitboard);", "_226 = copy _125;"),
        ("_130 = copy _125;", "_130 = copy _153;"),
        ("stability_cutoff(move _117, const EMPTIES, move _119)", "stability_cutoff(move _117, const 4_u32, move _119)"),
        ("_100 = copy _6;", "_100 = copy _37;"),
    ],
    "shallow_search_moves": [
        ("_29 = <DiscScore as PartialOrd>::ge(", "_29 = <DiscScore as PartialOrd>::lt("),
        ("_39 = copy _8;", "_39 = copy _22;"),
        ("(*_6) = move _42;", "(*_6) = move _22;"),
        ("_26 = &(*_5);", "_26 = copy _4;"),
    ],
    "shallow_search_move": [
        ("_27 = copy _9;", "_27 = copy ((*_4).2: score::DiscScore);"),
        ("_51 = sort_last4(move _52, move _53)", "_51 = sort_last4(move _53, move _52)"),
        ("_44 = copy ((*_4).1: bitboard::Bitboard);", "_44 = copy ((*_4).0: search::endgame::empties::Empties);"),
        ("_12 = copy ((*_4).0: search::endgame::empties::Empties);", "_12 = copy ((*_4).1: bitboard::Bitboard);"),
        ("_78 = copy _11;", "_78 = copy ((*_4).0: search::endgame::empties::Empties);"),
        ("move _59, move _60, move _61, move _62", "move _60, move _59, move _61, move _62"),
    ],
}


def check(dump, repo, *, baseline=None):
    cases = [
        (f"reversi_core.search-endgame-nws-{method}.{PASS}.after.mir", old, new, method)
        for method, checks in MUTATIONS.items()
        for old, new in checks
    ]
    return check_mir_regression(dump, repo, verify, cases, baseline=baseline)


def main():
    run_mir_regression_cli(__doc__, check, "{count} shallow recursion mutants detected")


if __name__ == "__main__":
    main()
