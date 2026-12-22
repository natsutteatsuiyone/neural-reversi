"""Zero-depth PV return of the compiled PVS and the full-board score it uses."""

import re
from mir_common import PASS, Block, parse_blocks as blocks, checked, glob_mir, normal_target, split_call


def impl_constant(repo, dump, module, source_decl, name, typ):
    source = repo / f"crates/reversi-core/src/search/{module}.rs"
    lines = [i for i, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1)
             if line == source_decl]
    checked(len(lines) == 1, f"ambiguous impl in {source}")
    span = (rf"crates[\\/]reversi-core[\\/]src[\\/]search[\\/]{module}\.rs:{lines[0]}:1:"
            rf" {lines[0]}:{len(source_decl.removesuffix(' {')) + 1}")
    hdr = rf"{module}::<impl at {span}>::{name}"
    pattern = (rf"// MIR for `search::{hdr}` after built\s+const {hdr}: {typ} = \{{\s+"
               rf"let mut _0: {typ};\s+bb0: \{{\s+_0 = const (.+);\s+return;\s*\}}\s*\}}\s*")
    hits = [match[1] for p in glob_mir(dump, f"reversi_core.search-{module}-*-{name}.built.after.mir")
            if (match := re.fullmatch(pattern, p.read_text(encoding="utf-8")))]
    checked(len(hits) == 1, f"missing or ambiguous compiler constant {source_decl} {name}")
    return hits[0]


def parameters(repo, dump):
    node = impl_constant(repo, dump, "node_type", "impl NodeType for PV {", "PV_NODE", "bool")
    checked(node == "true", "unexpected specialization")
    return {"const <NT as search::node_type::NodeType>::PV_NODE": True}


def pvs_body(dump, search):
    path = dump / f"reversi_core.{search.replace('::', '-')}.{PASS}.after.mir"
    text = path.read_text(encoding="utf-8")
    checked(text.startswith(f"// MIR for `{search}` after {PASS}\n"), "wrong PVS MIR")
    signature = (f"fn {search}(_1: &mut SearchContext<'_>, _2: &Board, _3: u32, _4: Score, _5: Score, "
                 "_6: &mut SearchThread<'_>, _7: bool) -> Score {")
    checked(text.splitlines().count(signature) == 1, "unexpected PVS signature")
    units = set(re.findall(r"^\s+let (?:mut )?(_\d+): \(\);$", text, re.M))
    result = {}
    for m in re.finditer(r"^    bb(\d+)( \(cleanup\))?: \{\n((?:        [^\n]+\n)+)    \}$", text, re.M):
        bb = int(m[1])
        checked(bb not in result, f"duplicate bb{bb}")
        ops = []
        for line in m[3].splitlines():
            ins = line.strip()
            if re.fullmatch(r"Storage(?:Live|Dead)\(_\d+\);|FakeRead\(ForLet\(None\), _\d+\);", ins):
                continue
            if u := re.fullmatch(r"(_\d+) = const \(\);", ins):
                checked(u[1] in units, f"unit write to non-unit: {ins}")
                continue
            ops.append(ins)
        checked(ops, f"empty block bb{bb}")
        result[bb] = Block(ops[:-1], ops[-1], bool(m[2]))
    checked(len(result) == len(re.findall(r"^    bb\d+( \(cleanup\))?: \{", text, re.M)), "incomplete PVS body")
    return result


def follow_zero_depth(body, params, cut, want):
    """Check that a PV node at depth zero clears its PV and returns the call `want`."""
    env = dict(_1="ctx", _2="board", _3=0, _4="alpha", _5="beta", _6="thread", _7=cut)
    calls = []

    def operand(expr):
        if expr in params:
            return params[expr]
        if expr == "const false":
            return False
        if expr == "const 0_u32":
            return 0
        if m := re.fullmatch(r"(?:copy|move) (_\d+)|&(?:mut )?\(\*(_\d+)\)", expr):
            key = m[1] or m[2]
            checked(key in env, f"undefined local {key}")
            return env[key]
        if m := re.fullmatch(r"Not\((.+)\)", expr):
            arg = operand(m[1])
            checked(type(arg) is bool, "non-boolean Negation")
            return not arg
        if m := re.fullmatch(r"Eq\(([^,]+), (.+)\)", expr):
            left, right = operand(m[1]), operand(m[2])
            checked(type(left) is int and type(right) is int, "non-numeric depth comparison")
            return left == right
        raise ValueError(f"unknown PVS operand: {expr}")

    pc, visited = 0, set()
    while True:
        checked(pc not in visited, f"loop at bb{pc}")
        visited.add(pc)
        block = body[pc]
        for ins in block.statements:
            m = re.fullmatch(r"(_\d+) = (.+);", ins)
            checked(m, f"unsupported PVS statement at bb{pc}: {ins}")
            env[m[1]] = operand(m[2])
        t = block.end
        if t == "return;":
            checked(calls == [("SearchContext::<'_>::clear_pv", "ctx"), want] and env.get("_0") == want,
                    f"PVS(0, {cut}) lost the leaf return or operands: {calls} -> {env.get('_0')}")
            return
        if m := re.fullmatch(r"goto -> bb(\d+);", t):
            pc = normal_target(body, m[1])
        elif m := re.fullmatch(r"switchInt\((.+)\) -> \[0: bb(\d+), otherwise: bb(\d+)\];", t):
            v = operand(m[1])
            checked(type(v) is bool, "non-boolean PVS branch")
            pc = normal_target(body, m[3] if v else m[2])
        elif m := split_call(t):
            call = (m[2], *(operand(arg) for arg in m[3].split(", ")))
            calls.append(call)
            env[m[1]] = call
            pc = normal_target(body, m[4], m[5])
        else:
            raise ValueError(f"unexpected PVS terminator bb{pc}: {t}")


def forwarding_body(repo, dump, module, decl, method, args):
    source = repo / ("crates/reversi-core/src/" + module.replace("::", "/") + ".rs")
    lines = [i for i, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1) if line == decl]
    checked(len(lines) == 1, f"ambiguous {decl}")
    span = source.relative_to(repo).as_posix() + f":{lines[0]}:1: {lines[0]}:{len(decl.removesuffix(' {'))+1}"
    name = f"{module}::<impl at {span}>::{method}"
    candidates = []
    for path in glob_mir(dump, f"reversi_core.{module.replace('::', '-')}-*-{method}.{PASS}.after.mir"):
        header = path.read_text(encoding="utf-8").splitlines()[0]
        if header.replace("\\", "/") == f"// MIR for `{name}` after {PASS}":
            original = header.split("`")[1]
            fn = original.removeprefix("search::")
            candidates.append(blocks(path, original, "fn " + fn + args))
    checked(len(candidates) == 1, f"missing or ambiguous compiler body {method}")
    return candidates[0]


def final_evaluation(repo, dump):
    final = forwarding_body(repo, dump, "board", "impl Board {", "full_board_score", "(_1: &Board) -> Score {")
    checked(final == {0: Block(["_3 = &(*_1);"], "_2 = Board::full_board_disc_diff(move _3) -> [return: bb1, unwind: bb3];", False),
                      1: Block([], "_0 = Score::from_disc_diff(move _2) -> [return: bb2, unwind: bb3];", False),
                      2: Block([], "return;", False), 3: Block([], "resume;", True)}, "unknown full_board_score return")
