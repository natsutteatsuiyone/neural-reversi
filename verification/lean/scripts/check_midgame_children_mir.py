import re
from mir_common import blocks, checked, ordinary
from extract_pvs_context_mir import Graph
ONE = "search-midgame-shallow-evaluate_depth1"
NEG = "<Score as Neg>::neg"
CTX, BOARD, DEPTH, ALPHA, BETA, THREAD, CUT = (f"arg{i}" for i in range(1, 8))


def normal_blocks(source, callbacks):
    """Retain all ordinary instructions, following normal successors on return."""
    cleanup = set(re.findall(r"^    (bb\d+) \(cleanup\): \{", source, re.M))
    def compact(line):
        line = line.replace(" = core::panicking::panic(", " = panic(")
        # rustc also prints re-exported standard-library methods with or without
        # `std::`/`alloc::`. Keep type arguments, operands and control edges intact.
        line = re.sub(r" = (?:alloc::)?slice::<impl \[RootMove\]>::sort_by_key::<",
                      " = std::slice::<impl [RootMove]>::sort_by_key::<", line)
        line = re.sub(r" = (?:alloc::)?boxed::box_assume_init_into_vec_unsafe::<",
                      " = std::boxed::box_assume_init_into_vec_unsafe::<", line)
        for span, name in callbacks.items():
            line = line.replace(span, name)
        if m := re.fullmatch(r"(.+) -> \[return: bb(\d+), unwind: (bb\d+)\];", line):
            checked(m[3] in cleanup, f"unexpected unwind target {m[3]}")
            return f"{m[1]} => {m[2]};"
        if m := re.fullmatch(r"falseEdge -> \[real: bb(\d+), imaginary: bb\d+\];|goto -> bb(\d+);", line):
            return f"goto {m[1] or m[2]};"
        return line
    return {pc: " ".join(compact(op) for op in ordinary(ops) if not re.fullmatch(
        r"FakeRead\(ForLet\(None\), _\d+\);|PlaceMention\([^;]+\);|"
        r"AscribeUserType\(_\d+, o, UserTypeProjection \{ base: UserType\(\d+\), projs: \[\] \}\);", op))
        for pc, ops in blocks(source).items()}


def neg(x):
    return NEG, x


def unique(items, name):
    found = [x for x in items if x[1] == name]
    checked(len(found) == 1, f"expected one {name}; found {len(found)}")
    return found[0]


def fields(g, argv, *idx):
    return tuple(g.val(argv[i]) for i in idx)


def inspect_masks(dump):
    stem = "search-midgame-shallow-DEPTH1_MOVE_ORDER_MASKS"
    cfg = normal_blocks((dump / f"reversi_core.{stem}.built.after.mir").read_text(encoding="utf-8"), {})
    checked(set(cfg) == set(range(11)), "depth-one mask initialization")
    values = {}
    for pc in range(10):
        match = re.fullmatch(r"(_\d+) = Bitboard::new\(const (\d+)_u64\) => (\d+);", cfg[pc])
        checked(match and int(match[3]) == pc+1 and match[1] not in values, "nonliteral mask")
        values[match[1]] = int(match[2])
    array = re.fullmatch(r"_0 = \[(move _\d+(?:, move _\d+)*)\]; return;", cfg[10])
    checked(array, "depth-one masks must be returned in array order")
    returned = [values[reg] for reg in re.findall(r"_\d+", array[1])]
    g = Graph(dump, ONE, 4)
    mask = ("unSome", ("<std::slice::Iter<'_, Bitboard> as Iterator>::next", ("<&[Bitboard; 10] as IntoIterator>::into_iter",
            "const search::midgame::shallow::DEPTH1_MOVE_ORDER_MASKS")))
    mask_moves = ("<LegalMoves as BitAnd<Bitboard>>::bitand", ("Board::legal_moves", BOARD), mask)
    square = ("unSome", ("<BitboardIterator as Iterator>::next", ("<BitboardIterator as IntoIterator>::into_iter",
              ("LegalMoves::iter", mask_moves))))
    flip = ("flip::flip", square, ("Board::player", BOARD), ("Board::opponent", BOARD))
    checked(fields(g, unique(g.calls(), "evaluate_child")[2], 0, 1, 2, 3) ==
            (CTX, ("Board::make_move_with_flipped", BOARD, flip, square), square, flip),
            "depth-one evaluation outside mask iterator")
    checked(fields(g, unique(g.calls(), "evaluate_depth1")[2], 0, 1, 2, 3) ==
            (CTX, ("Board::switch_players", BOARD), neg("arg4"), neg("arg3")), "depth-one pass changed window")
    # The square loop returns to its iterator; exhaustion advances the mask.
    max_after = g.normal(unique(g.calls(), "<Score as Ord>::max")[0])
    checked(len(max_after) == 1 and g.normal(max_after[0]) == [28] and g.normal(34) == [18] and g.normal(28) == [29] and g.normal(18) == [19],
            "mask and move loops do not resume their own iterators")
    return returned


def render_masks(dump):
    """Render the depth-one visit tiers that MidgameShallow.lean iterates."""
    def hex_word(value):
        digits = f"{value:016x}"
        return "0x" + "_".join(digits[i:i + 4] for i in range(0, 16, 4))
    words = [hex_word(mask) for mask in inspect_masks(dump)]
    rows = ",\n   ".join(", ".join(words[i:i + 5]) for i in range(0, len(words), 5))
    return MASKS.replace("@MASKS@", rows)
MASKS = """module
public import NeuralReversi.Bitboard.Model

@[expose] public section

/-! Depth-one visit tiers extracted from the rustc MIR of
`search::midgame::shallow::DEPTH1_MOVE_ORDER_MASKS` by
`verification/lean/scripts/check_midgame_children_mir.py`. Regenerate with `check_endgame_mir.py --write`
instead of editing. -/

namespace NeuralReversi.PvsParallel.SerialTable.MidgameShallow

def depthOneMasks : List Bitboard.Bits :=
  [@MASKS@]

end NeuralReversi.PvsParallel.SerialTable.MidgameShallow
"""
