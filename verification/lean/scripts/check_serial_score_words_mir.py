"""Check the overflow-checked Score operations used at a recursive PVS boundary."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile

from mir_common import blocks, checked, ordinary
from extract_endgame_order_mir import read


def check_aspiration_constants(repo):
    key = Path(repo).resolve()
    endgame = (key / "crates/reversi-core/src/search/endgame.rs").read_text(encoding="utf-8")
    constants = re.findall(r"^const ASPIRATION_DELTA: Score = [^;]+;", endgame, re.M)
    checked(len(constants) == 1, "missing or duplicate ASPIRATION_DELTA")
    score = key / "crates/reversi-core/src/score.rs"
    source = f'#[path = r#"{score}"#] mod score;\nuse score::{{Score, DiscScore}};\n{constants[0]}\n'
    source += 'fn main() { println!("{} {}", ASPIRATION_DELTA.value(), Score::INF.value()); }\n'
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        fixture, binary = folder / "constants.rs", folder / "constants.exe"
        fixture.write_text(source, encoding="utf-8")
        subprocess.run(["rustc", "--edition=2024", "-Adead_code", str(fixture), "-o", str(binary)], cwd=key, check=True)
        values = subprocess.check_output([str(binary)], text=True).split()
    checked(tuple(map(int, values)) == (256, 32767), "the Lean aspiration model assumes delta 256 and infinity 32767")


def check_score_operators(repo):
    key = Path(repo).resolve()
    score = key / "crates/reversi-core/src/score.rs"
    rust = [f'#[path = r#"{score}"#] mod score;', "use score::Score;"]
    operations = {}
    for name, symbol, compare in [("gt", ">", "sgt"), ("ge", ">=", "sge"), ("lt", "<", "slt")]:
        rust.append(f'#[unsafe(no_mangle)] pub extern "C" fn score_{name}(left:i32, right:i32)->bool '
                    f'{{ Score::from_raw(left) {symbol} Score::from_raw(right) }}')
        operations[name] = f"icmp {compare} i32 %left, %right", "i1"
    rust.append('#[unsafe(no_mangle)] pub extern "C" fn score_neg(raw:i32)->i32 { (-Score::from_raw(raw)).value() }')
    operations["neg"] = "sub i32 0, %raw", "i32"
    rust.append('#[unsafe(no_mangle)] pub extern "C" fn score_successor(raw:i32)->i32 { (Score::from_raw(raw) + 1).value() }')
    operations["successor"] = "add i32 %raw, 1", "i32"
    with tempfile.TemporaryDirectory() as scratch:
        src, ir = Path(scratch) / "ops.rs", Path(scratch) / "ops.ll"
        src.write_text("\n".join(rust), encoding="utf-8")
        subprocess.run(["rustc", "--edition=2024", "--crate-type=lib", "-Adead_code", "--emit=llvm-ir",
                        "-Copt-level=2", str(src), "-o", str(ir)], cwd=key, check=True)
        llvm = ir.read_text(encoding="utf-8")
    for name, (operation, ty) in operations.items():
        body = re.findall(rf"^define [^\n]*@score_{name}\([^\n]*\{{\n(.*?)^\}}", llvm, re.M | re.S)
        checked(len(body) == 1 and body[0].splitlines() == [
            "start:", "  %_0 = " + operation, f"  ret {ty} %_0",
        ], f"unexpected compiled Score::{name} operator")


# All normal blocks, including the conditions and destinations of overflow assertions.
# The release-build implementations are separately checked by check_score_operators.
OPERATIONS = {
    "score-{impl#8}-neg": (
        "(_1: Score) -> Score {",
        [
            ["_3 = copy (_1.0: i32);", "_4 = Eq(copy _3, const i32::MIN);",
             'assert(!move _4, "attempt to negate `{}`, which would overflow", copy _3) -> [success: bb1, unwind: bb2];'],
            ["_2 = Neg(move _3);", "_0 = Score(move _2);", "return;"],
        ],
    ),
    "score-{impl#11}-add": (
        "(_1: Score, _2: i32) -> Score {",
        [
            ["_4 = copy (_1.0: i32);", "_5 = copy _2;", "_6 = AddWithOverflow(copy _4, copy _5);",
             'assert(!move (_6.1: bool), "attempt to compute `{} + {}`, which would overflow", move _4, move _5) '
             '-> [success: bb1, unwind: bb2];'],
            ["_3 = move (_6.0: i32);", "_0 = Score(move _3);", "return;"],
        ],
    ),
    "score-{impl#34}-partial_cmp": (
        "(_1: &Score, _2: &Score) -> Option<std::cmp::Ordering> {",
        [
            ["_4 = &(*_1);", "_5 = &(*_2);", "_3 = <Score as Ord>::cmp(move _4, move _5) -> [return: bb1, unwind: bb2];"],
            ["_0 = Option::<std::cmp::Ordering>::Some(move _3);", "return;"],
        ],
    ),
    "score-{impl#35}-cmp": (
        "(_1: &Score, _2: &Score) -> std::cmp::Ordering {",
        [
            ["_4 = &((*_1).0: i32);", "_3 = &(*_4);", "_6 = &((*_2).0: i32);", "_5 = &(*_6);",
             "_0 = <i32 as Ord>::cmp(move _3, move _5) -> [return: bb1, unwind: bb2];"],
            ["return;"],
        ],
    ),
}


def operation(stem, source):
    signature, expected = OPERATIONS[stem]
    checked(any(line.startswith("fn score::<impl at ") and line.endswith(signature)
                for line in source.splitlines()), f"{stem}: wrong Score operands")
    seen = {pc: ordinary(instructions) for pc, instructions in blocks(source).items()}
    checked(seen == dict(enumerate(expected)), f"{stem}: changed normal Score operation or overflow assertion")


def check(dump):
    sources = {stem: read(dump, stem) for stem in OPERATIONS}
    for stem, source in sources.items():
        operation(stem, source)
    mutants = [
        ("score-{impl#8}-neg", "const i32::MIN", "const 0_i32"),
        ("score-{impl#8}-neg", "assert(!move _4", "assert(move _4"),
        ("score-{impl#11}-add", "AddWithOverflow(", "SubWithOverflow("),
        ("score-{impl#11}-add", "_3 = move (_6.0: i32);", "_3 = copy _2;"),
        ("score-{impl#34}-partial_cmp", "cmp(move _4, move _5)", "cmp(move _5, move _4)"),
        ("score-{impl#35}-cmp", "<i32 as Ord>::cmp", "<u32 as Ord>::cmp"),
    ]
    for stem, before, after in mutants:
        source = sources[stem]
        checked(source.count(before) == 1, f"{stem}: missing Score mutation anchor {before}")
        try:
            operation(stem, source.replace(before, after))
        except ValueError:
            continue
        raise ValueError(f"{stem}: accepted Score mutation {after}")
    return len(mutants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mir", type=Path, required=True)
    args = parser.parse_args()
    print(f"checked signed PVS score operators and rejected {check(args.mir)} checked-MIR mutations")
