import re
from mir_common import checked, split_call, PASS, blocks, const_value
from mir_common import ordinary
PRE = "move_list-ordering-"
ENDGAME = "search-endgame-pvs-ordering-"


def read(dump, stem, pass_name=PASS):
    path = dump / f"reversi_core.{stem}.{pass_name}.after.mir"
    return path.read_text(encoding="utf-8").replace("\\", "/")


def code(dump, stem, pass_name=PASS):
    return {pc:[op for op in ordinary(ops) if not op.startswith(("FakeRead(", "AscribeUserType(", "PlaceMention("))]
            for pc,ops in blocks(read(dump, stem, pass_name)).items()}
WEIGHTS = {
    "squareWeight": PRE + "SQUARE_VALUE_WEIGHT",
    "stabilityWeight": PRE + "CORNER_STABILITY_WEIGHT",
    "mobilityWeight": PRE + "MOBILITY_WEIGHT",
    "searchStabilityWeight": ENDGAME + "CORNER_STABILITY_WEIGHT_SEARCH",
    "searchMobilityWeightSelective": ENDGAME + "evaluate_moves_by_search-MOBILITY_SCALE_SEARCH_SELECTIVE",
    "searchMobilityWeightExact": ENDGAME + "evaluate_moves_by_search-MOBILITY_SCALE_SEARCH_EXACT",
    "searchMobilityWeightExactStatic": ENDGAME + "evaluate_moves_by_search-MOBILITY_SCALE_SEARCH_EXACT_STATIC",
    "searchPotentialWeight": ENDGAME + "evaluate_moves_by_search-POTENTIAL_MOBILITY_SCALE_SEARCH",
    "belowAlphaShortfallMultiplier": ENDGAME + "evaluate_moves_by_search-BELOW_ALPHA_SHORTFALL_MULTIPLIER",
}


def constants(d):
    """Return the square table and the evaluated ordering weights keyed by their Lean names."""
    def body(name):return code(d,PRE+name,"built")
    square=body("SQUARE_VALUE")
    m=re.fullmatch(r"_0 = \[(.+)\];",square[0][0]);checked(m and square=={0:[m[0],"return;"]},"square weights")
    sq=[int(re.fullmatch(r"const (\d+)_i32",x)[1]) for x in m[1].split(", ")]
    checked(len(sq)==64,"bad square weight count")
    def rhs(name):
        return [x.split(" = ",1)[1][:-1] for block in body(name).values() for x in block if re.match(r"_\d+ = ",x)]
    tt=rhs("TT_MOVE_VALUE");checked(tt==["const 30_i32 as u32 (IntToInt)","Lt(move _1, const 32_u32)","Shl(const 1_i32, const 30_i32)"],"TT sentinel")
    return sq,{name:const_value(d,stem) for name,stem in WEIGHTS.items()}


def endgame_sort_depths(dump):
    name = ENDGAME + "evaluate_moves"
    cfg = code(dump, name)
    constant = "search::endgame::pvs::ordering::evaluate_moves::ENDGAME_MIN_SORT_DEPTH"
    expected = {
        0: ["_8 = copy (_2.2: u32);", f"_10 = const {constant};", "_12 = copy ((*_1).8: u32);",
            "_11 = move _12 as usize (IntToInt);", "_13 = Lt(copy _11, const 64_usize);",
            'assert(move _13, "index out of bounds: the length is {} but the index is {}", const 64_usize, copy _11) '
            '-> [success: bb1, unwind: bb7];'],
        1: ["_9 = copy _10[_11];", "_7 = Lt(move _8, move _9);",
            "switchInt(move _7) -> [0: bb4, otherwise: bb2];"],
    }
    checked(all(cfg[pc] == ops for pc, ops in expected.items()), "endgame ordering depth dispatch")
    for pc, callee in [(2, "move_list::ordering::<impl MoveList>::evaluate_moves_fast"),
                       (4, "evaluate_moves_by_search::<NT>")]:
        checked(split_call(cfg[pc][-1])[2] == callee, "wrong ordering arm")
    raw = code(dump, name + "-ENDGAME_MIN_SORT_DEPTH", "built")
    row = re.fullmatch(r"_0 = \[(.*)\];", raw[0][0])
    checked(row and raw == {0: [row[0], "return;"]}, "sort-depth table initialization")
    fields = row[1].split(", ")
    checked(len(fields) == 64 and all(re.fullmatch(r"const \d+_u32", n) for n in fields), "sort-depth table")
    return [int(n.split()[1].removesuffix("_u32")) for n in fields]


def render_weights(dump):
    """Render the ordering table and weights shared by the extracted and hand-written models."""
    squares,weights=constants(dump)
    lines=[f"def squareValue : Vector Int 64 := #v[{', '.join(map(str,squares))}]",
           f"def squareMax : Int := {max(squares)}"]
    lines+=[f"def {name} : Int := {value}" for name,value in weights.items()]
    return WEIGHTS_MODULE.replace("@DEFS@","\n".join(lines))
WEIGHTS_MODULE="""module

@[expose] public section

/-! Move-ordering table and weights extracted from the rustc MIR of `move_list::ordering` and
`search::endgame::pvs::ordering` by `verification/lean/scripts/extract_endgame_order_mir.py`. Regenerate with
`check_endgame_mir.py --write` instead of editing. -/

namespace NeuralReversi.MoveList.OrderWeights

@DEFS@

end NeuralReversi.MoveList.OrderWeights
"""
