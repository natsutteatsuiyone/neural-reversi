"""Read the endgame depth and pruning thresholds from compiler MIR."""
import re
from mir_common import checked


def constant(dump, name):
    path = dump / f"reversi_core.search-endgame-{name.replace('::', '-')}.built.after.mir"
    pattern = (rf"// MIR for `search::endgame::{name}` after built\s+"
               rf"const {name.rsplit('::', 1)[-1]}: u32 = \{{\s+let mut _0: u32;\s+bb0: \{{\s+"
               r"_0 = const (\d+)_u32;\s+return;\s*\}\s*\}\s*")
    match = re.fullmatch(pattern, path.read_text(encoding="utf-8"))
    checked(match, f"unsupported MIR for constant {name}")
    return int(match[1])


def render_thresholds(dump):
    minimum = constant(dump, "nws::MIN_EC_ETC_EMPTIES")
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
