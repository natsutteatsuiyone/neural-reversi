"""Read the endgame depth and pruning thresholds from compiler MIR."""
import re
from mir_common import blocks, checked, glob_mir


def constant(dump, name):
    path = dump / f"reversi_core.search-endgame-{name}.built.after.mir"
    pattern = (rf"// MIR for `search::endgame::{name}` after built\s+"
               rf"const {name}: u32 = \{{\s+let mut _0: u32;\s+bb0: \{{\s+"
               r"_0 = const (\d+)_u32;\s+return;\s*\}\s*\}\s*")
    match = re.fullmatch(pattern, path.read_text(encoding="utf-8"))
    checked(match, f"unsupported MIR for constant {name}")
    return int(match[1])


def plus_threshold(dump, repo, name):
    src = (repo / "crates/reversi-core/src/search/strategy.rs").read_text(encoding="utf-8").splitlines()
    line, = [i for i,x in enumerate(src,1) if x == "impl SearchStrategy for EndGameStrategy {"]
    mask = f"reversi_core.search-strategy-*-{name}.built.after.mir"
    found = []
    for p in glob_mir(dump, mask):
        t = p.read_text(encoding="utf-8").replace("\\","/")
        path = f"strategy::<impl at crates/reversi-core/src/search/strategy.rs:{line}:1: {line}:40>::{name}"
        if t.splitlines()[0] != f"// MIR for `search::{path}` after built":
            continue
        checked(f"const {path}: u32 = {{" in t.splitlines(), "wrong threshold constant")
        cfg = blocks(t)
        m = re.fullmatch(r"_1 = AddWithOverflow\(const search::endgame::DEPTH_TO_NWS, const (\d+)_u32\);",cfg[0][0])
        checked(m,"unsupported threshold expression")
        delta = int(m[1])
        checked(cfg == {0:[m[0],f'assert(!move (_1.1: bool), "attempt to compute `{{}} + {{}}`, which would overflow", const search::endgame::DEPTH_TO_NWS, const {delta}_u32) -> [success: bb1, unwind: bb2];'],
                        1:["_0 = move (_1.0: u32);","return;"]}, "invalid threshold evaluation")
        found.append(constant(dump,"DEPTH_TO_NWS")+delta)
    checked(len(found)==1, f"missing compiled {name}")
    return found[0]


def render_thresholds(dump):
    minimum = constant(dump, "MIN_EC_ETC_EMPTIES")
    return f"""module

@[expose] public section

/-! Endgame search thresholds extracted from the rustc MIR of `search::endgame` by
`verification/lean/scripts/extract_endgame_thresholds.py`. Regenerate with
`check_endgame_mir.py --write` instead of editing. -/

namespace NeuralReversi.EndgameSearch.Thresholds

/-- `MIN_EC_ETC_EMPTIES`: the fewest empties at which the deep search tries enhanced cutoffs. -/
def minEcEtcEmpties : Nat := {minimum}

end NeuralReversi.EndgameSearch.Thresholds
"""
