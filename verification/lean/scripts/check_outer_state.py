"""Verify root dispatch, endgame entry, and completion-state line stamps."""

from itertools import product
import re
from mir_common import ASSERT, CALL, GOTO, blocks, checked, const_value, ordinary, patched_mir_text


def eval_body(path, inputs, active=False, empty=False, *, root=None):
    env={f"_{i}":v for i,v in enumerate(inputs,1)}
    cfg=blocks(path.read_text(encoding="utf-8"))
    actions=[]
    pc=0
    def expr(s):
        if root is not None:
            if s == "Option::<u32>::None":
                return None
            if s == "Selectivity::None":
                return "exact"
            if s == "const search::ENDGAME_TRACKING_MIN_SELECTIVITY":
                return "minimum"
            if m := re.fullmatch(r"(\{closure@[^}]+\}) \{ n_empties: move (_\d+) \}", s):
                checked(env[m[2]] == "empties", "wrong tracking capture")
                return ("compare", m[1])
            if m := re.fullmatch(r"(?:copy |&)\(\(\*(_\d+)\)\.4: std::option::Option<u32>\)", s):
                checked(env[m[1]] == "search", "wrong tracking read")
                return root["tracked"]
            if m := re.fullmatch(r"Le\(move (_\d+), const search::TIMED_ENDGAME_ROOT_MAX_EMPTIES\)", s):
                checked(env[m[1]] == "empties", "wrong root cutoff operand")
                return root["near"]
            if m := re.fullmatch(r"Gt\(move (_\d+), const 0_u32\)", s):
                checked(env[m[1]] == "empties", "wrong positive guard")
                return root["positive"]
            if m := re.fullmatch(r"RootPhase::(Endgame|Midgame) \{ (last|max_depth): move (_\d+) \}", s):
                return (m[1], m[2], env[m[3]])
            if m := re.fullmatch(r"SubWithOverflow\(copy (_\d+), const 1_u32\)", s):
                checked(env[m[1]] == "empties" and root["positive"], "unguarded tracking decrement")
                return "decrement"
            if m := re.fullmatch(r"move \((_\d+)\.0: u32\)", s):
                checked(env[m[1]] == "decrement", "wrong subtraction result")
                return "next"
            if m := re.fullmatch(r"Option::<u32>::Some\(move (_\d+)\)", s):
                checked(env[m[1]] == "next", "wrong tracking limit")
                return "new"
        if s=="const ()":
            return "unit"
        if s=="SearchResult::NoLegalMove":
            return "noLegal"
        if s in ("Selectivity::Level1","Option::<(u32, Selectivity)>::None","Option::<&RootMove>::None",
                 "Option::<Iteration>::None"):
            return s
        if m:=re.fullmatch(r"CompletedState \{ lines: (move _\d+), last: (move _\d+) \}",s):
            return ("newState",expr(m[1]),expr(m[2]))
        if m:=re.fullmatch(r"const (\d+)_usize",s):
            return int(m[1])
        if m:=re.fullmatch(r"(?:copy |move |&mut |&)(_\d+)|(?:copy |move |&mut |&)\(\*(_\d+)\)",s):
            return env[m[1] or m[2]]
        if m:=re.fullmatch(r"(?:copy |&mut |&)\(\(\*(_\d+)\)\.(\d+): (.+)\)|(?:copy |&)\((_\d+)\.(\d+): (.+)\)",s):
            base=env[m[1] or m[4]]
            index,ty=(m[2],m[3]) if m[1] else (m[5],m[6])
            return {
                ("task","0","board::Board"):"board",
                ("task","1","probcut::Selectivity"):"mid",
                ("task","2","std::sync::Arc<transposition_table::TranspositionTable>"):"ttArc",
                ("task","4","std::sync::Arc<eval::Eval>"):"evalArc",
                ("task","6","bool"):int(active),
                ("ctx","5","probcut::Selectivity"):"sel",
                ("ctx","11","search::root_move::RootMoves"):"roots",
                ("completed","0","std::vec::Vec<std::option::Option<(u32, probcut::Selectivity)>>"):"lines",
                ("row","1","score::Score"):"previousScore",
            }[(base,index,ty)]
        if m:=re.fullmatch(r"&\(\*\((?:\(\*(_\d+)\)|(_\d+))\.(\d+): &(.+)\)\)",s):
            return {
                ("closure","0","search::root_move::RootMoves"):"roots",
                ("closure","0","std::option::Option<(u32, probcut::Selectivity)>"):"levelStamp",
            }[(env[m[1] or m[2]],m[3],m[4])]
        if m:=re.fullmatch(r"copy \(\*\((_\d+)\.0: &usize\)\)",s):
            checked(env[m[1]]=="closure","wrong clock-step capture")
            return "step"
        if m:=re.fullmatch(r"\(move (_\d+), move (_\d+)\)",s):
            return (env[m[1]],env[m[2]])
        if m:=re.fullmatch(r"Option::<\(u32, Selectivity\)>::Some\(move (_\d+)\)",s):
            checked(env[m[1]]==("depth","sel"),"wrong published stamp")
            return "levelStamp"
        if m:=re.fullmatch(r"Option::<&RootMove>::Some\(move (_\d+)\)",s):
            checked(env[m[1]]=="best","wrong completion")
            return "saved"
        if m:=re.fullmatch(r"(\{closure@[^}]+\}) \{ level: move (_\d+) \}",s):
            checked(env[m[2]]=="levelStamp","wrong equality closure")
            return ("compareAll",m[1])
        if m:=re.fullmatch(r"Eq\((.+), (.+)\)",s):
            checked([expr(m[1]),expr(m[2])]==["count",0],"wrong empty-root guard")
            return int(empty)
        raise ValueError(f"unexpected expression {s}")

    calls={
        "Board::empty_count":(["board"],"empties"),
        "RootMoves::new":(["board"],"roots"),
        "<Arc<TranspositionTable> as Deref>::deref":(["ttArc"],"tt"),
        "<Arc<Eval> as Deref>::deref":(["evalArc"],"eval"),
        "SearchContext::<'_>::new":(["board","mid","roots","tt","eval"],"ctx"),
        "RootMoves::count":(["roots"],"count"),
        "estimate_aspiration_base_score":(["ctx","board"],"base"),
        "SearchTask::pv_count":(["task","count"],"nLines"),
        "CompletedState::new":(["nLines"],"completed"),
        "std::vec::from_elem_global::<Option<(u32, Selectivity)>>":
            (["Option::<(u32, Selectivity)>::None","count"],"freshLines"),
        "solve_root":(["ctx","task","thread","base","completed","Selectivity::Level1","last"],"solved"),
        "<Vec<Option<(u32, Selectivity)>> as DerefMut>::deref_mut":(["lines"],"slice"),
        "<Vec<Option<(u32, Selectivity)>> as Deref>::deref":(["lines"],"slice"),
        "core::slice::<impl [Option<(u32, Selectivity)>]>::fill":(["slice","Option::<(u32, Selectivity)>::None"],"unit"),
        "RootMoves::pv_idx":(["roots"],"idx"),
        "<Vec<Option<(u32, Selectivity)>> as IndexMut<usize>>::index_mut":(["lines","idx"],"slot"),
        "core::slice::<impl [Option<(u32, Selectivity)>]>::iter":(["slice"],"iter"),
        "CompletedState::iteration_completed":(["completed","ctx","depth","endgame"],"best"),
        "<Option<(u32, Selectivity)> as PartialEq>::eq":(["lineStamp","levelStamp"],"compared"),
        "RootMoves::get":(["roots","previousIndex"],"previousRow"),
        "EndgameClock::<'_>::should_stop":(["clock","step"],"clockStop"),
        "TimeManager::check_time":(["time"],"timeout"),
    }
    seen=set()
    while pc not in seen:
        seen.add(pc)
        *stmts,end=cfg[pc]
        for ins in stmts:
            if re.fullmatch(r"Storage(?:Live|Dead)\(_\d+\);|FakeRead\(ForLet\(None\), _\d+\);",ins):
                continue
            if root is not None and (m := re.fullmatch(r"\(\(\*(_\d+)\)\.4: std::option::Option<u32>\) = (.+);", ins)):
                checked(env[m[1]] == "search", "wrong tracking write")
                root["tracked"] = expr(m[2])
                actions.append(root["tracked"])
                continue
            if m:=re.fullmatch(r"\(\*(_\d+)\) = (.+);",ins):
                checked(env[m[1]]=="slot" and expr(m[2])=="levelStamp","wrong line write")
                actions.append("setStamp")
                continue
            m=re.fullmatch(r"(_\d+) = (.+);",ins)
            checked(m,f"unexpected instruction {ins}")
            env[m[1]]=expr(m[2])
        if m:=re.fullmatch(CALL,end):
            fn=m[2]
            args=[expr(a) for a in m[3].split(", ") if a]
            if root is not None and (c := re.fullmatch(r"Option::<u32>::is_some_and::<(\{closure@[^}]+\})>", fn)):
                expect = [root["tracked"], ("compare", c[1])]
                result = root["tracked"] == root["matches"]
            elif root is not None and fn == "Search::has_endgame_move":
                expect, result = ["search", "board"], root["cached"]
                actions.append("lookup")
            elif root is not None and fn == "Option::<u32>::is_none":
                expect, result = [root["tracked"]], root["tracked"] is None
            elif root is not None and fn == "SearchResult::is_endgame":
                expect, result = ["result"], root["endgame"]
            elif root is not None and fn == "SearchResult::selectivity":
                expect, result = ["result"], "selectivity"
            elif root is not None and fn == "<Selectivity as PartialOrd>::ge":
                expect, result = ["selectivity", "minimum"], root["qualified"]
            elif c:=re.fullmatch(r"<std::slice::Iter<'_, Option<\(u32, Selectivity\)>> as Iterator>::all::<(\{closure@[^}]+\})>",fn):
                expect=["iter",("compareAll",c[1])]
                result=int(active)
                actions.append("all")
            else:
                if fn in (
                    "vec::from_elem_global::<Option<(u32, Selectivity)>>",
                    "alloc::vec::from_elem_global::<Option<(u32, Selectivity)>>",
                ):
                    fn = "std::vec::from_elem_global::<Option<(u32, Selectivity)>>"
                checked(fn in calls, f"unexpected call to {fn}")
                expect,result=calls[fn]
            checked(args==expect,f"{fn} expected {expect}, got {args}")
            env[m[1]]=result
            if fn in ("solve_root","CompletedState::iteration_completed","core::slice::<impl [Option<(u32, Selectivity)>]>::fill"):
                actions.append(fn)
            pc=int(m[4])
        elif m:=re.fullmatch(r"switchInt\(move (_\d+)\) -> \[0: bb(\d+), otherwise: bb(\d+)\];",end):
            checked(env[m[1]] in (0,1),"unknown branch")
            pc=int(m[3] if env[m[1]] else m[2])
        elif m:=re.fullmatch(GOTO,end):
            pc=int(m[1] or m[2])
        elif root is not None and (m := re.fullmatch(ASSERT, end)):
            checked(env[re.search(r"_\d+", m[1])[0]] == "decrement", "wrong overflow guard")
            pc = int(m[2])
        elif m:=re.fullmatch(r"drop\((_\d+)\) -> \[return: bb(\d+), unwind: bb\d+\];",end):
            checked(env[m[1]] in ("completed","ctx","roots","task","row","freshLines",
                                  "Option::<Iteration>::None"),"unhandled destructor")
            pc=int(m[2])
        elif end=="return;":
            return actions,env["_0"]
        else:
            raise ValueError(f"unhandled terminator {end}")
    raise ValueError(f"nonterminating metadata accessor {path}")


def check(dump):
    def path(name):
        return dump/("reversi_core.search-"+name+".SimplifyCfg-initial.after.mir")
    checked(eval_body(path("endgame-search_root"),["task","last","thread"],empty=True)==([],"noLegal"),"no-move entry")
    checked(eval_body(path("endgame-search_root"),["task","last","thread"])==(["solve_root"],"solved"),"direct entry")
    for multi in (False,True):
        checked(eval_body(path("{impl#0}-pv_count"),["task","count"],active=multi)==([],"count" if multi else 1),"PV count")
    checked(eval_body(path("result-{impl#1}-new"),["count"])==
            ([],("newState","freshLines","Option::<Iteration>::None")),"completion-state construction")
    checked(eval_body(path("result-{impl#1}-begin_phase"),["completed"])==(["core::slice::<impl [Option<(u32, Selectivity)>]>::fill"],"unit"),"phase start")
    checked(eval_body(path("result-{impl#1}-line_completed-{closure#0}"),["closure","lineStamp"])==
            ([],"compared"),"line-stamp equivalence")
    for all_equal in (False,True):
        actions,result=eval_body(path("result-{impl#1}-line_completed"),["completed","ctx","depth","endgame"],all_equal)
        checked(actions==["setStamp","all"]+(["CompletedState::iteration_completed"] if all_equal else []),"line completion")
        checked(result==("saved" if all_equal else "Option::<&RootMove>::None"),"published reference")
    for idx,arg,result in [(0,"previousIndex","previousRow"),(1,"row","previousScore"),(2,"clock","clockStop"),(3,"time","timeout")]:
        checked(eval_body(path(f"endgame-solve_root-{{closure#{idx}}}"),["closure",arg])==([],result),"ladder callback")


def root_path(dump, method):
    return dump / f"reversi_core.search-{{impl#1}}-{method}.SimplifyCfg-initial.after.mir"


def render_dispatch(dump):
    """Check all combinations of the MIR predicates before emitting the Lean equations.

    Treat the board, TT and SearchResult queries as inputs and Option methods and derived
    Selectivity ordering as their standard operations.
    """
    for method, op in [("timed_root_phase", "Le"), ("update_endgame_tracking", "Gt")]:
        closure = root_path(dump, method + "-{closure#0}")
        cfg = blocks(closure.read_text(encoding="utf-8"))
        checked(list(cfg) == [0] and ordinary(cfg[0]) == [
            "_3 = copy (*(_1.0: &u32));", "_4 = copy _2;",
            f"_0 = {op}(move _3, move _4);", "return;",
        ], f"{method}: wrong comparison with the saved limit")

    for tracked in (None, "within", "expired"):
        for near, deadline, cached in product((False, True), repeat=3):
            state = dict(tracked=tracked, matches="within", near=near, cached=cached, deadline=deadline)
            phase = eval_body(root_path(dump, "timed_root_phase"), ["search", "board", deadline], root=state)
            skip = near or tracked == "within"
            reads = ["lookup"] if deadline and not skip else []
            expected = (("Endgame", "last", "exact") if skip or (deadline and cached)
                        else ("Midgame", "max_depth", "empties"))
            checked(phase == (reads, expected), f"wrong timed phase for {state}: {phase}")
        for positive, endgame, qualified in product((False, True), repeat=3):
            state = dict(tracked=tracked, matches="expired", positive=positive,
                         endgame=endgame, qualified=qualified)
            writes = [None] if tracked == "expired" else []
            if tracked != "within" and positive and endgame and qualified:
                writes.append("new")
            actual = eval_body(root_path(dump, "update_endgame_tracking"),
                               ["search", "empties", "result"], root=state)
            checked(actual == (writes, "unit"), f"wrong tracking writes for {tracked}, {state}: {actual}")

    def constant(stem):
        path = dump / f"reversi_core.{stem}.built.after.mir"
        cfg = blocks(path.read_text(encoding="utf-8"))
        checked(list(cfg) == [0] and len(cfg[0]) == 2 and cfg[0][1] == "return;", stem)
        return cfg[0][0]

    def rank(variant):
        assignment = constant(f"probcut-Selectivity-{variant}-{{constant#0}}")
        match = re.fullmatch(r"_0 = const (\d+)_u8;", assignment)
        checked(match, f"unexpected Selectivity::{variant} discriminant")
        return int(match[1])

    cutoff = const_value(dump, "search-TIMED_ENDGAME_ROOT_MAX_EMPTIES")
    threshold = constant("search-ENDGAME_TRACKING_MIN_SELECTIVITY")
    match = re.fullmatch(r"_0 = Selectivity::(\w+);", threshold)
    checked(match, "unexpected tracking selectivity")
    minimum, last = rank(match[1]), rank("None")
    return f"""module

@[expose] public section

namespace NeuralReversi.RootDispatch

inductive Phase where
  | midgame (maxDepth : Nat)
  | endgame (last : Nat)
  deriving DecidableEq

def timedPhase (empties : Nat) (tracked : Option Nat) (deadline cached : Bool) : Phase :=
  if empties ≤ {cutoff} ∨ tracked.any (fun start => decide (empties ≤ start)) ∨
      (deadline && cached) then .endgame {last}
  else .midgame empties

def updateTracking (empties : Nat) (tracked : Option Nat) (endgame : Bool) (selectivity : Nat) :
    Option Nat :=
  match tracked.filter (fun start => decide (empties ≤ start)) with
  | some start => some start
  | none => if 0 < empties ∧ endgame = true ∧ {minimum} ≤ selectivity then some (empties - 1) else none

end NeuralReversi.RootDispatch
"""


def render_completion(dump, repo):
    """Compose the checked stamp operations with the extracted publication calls.

    Vec construction/fill/indexing, tuple equality and Iterator::all use their
    standard semantics. The outer Option represents a normal return, including
    the index and best-move bounds checks; the inner Option is the Rust return
    value of line_completed and must not erase its stamp update on None.
    """
    check(dump)
    return """module
public import NeuralReversi.PublicationMir.Correct

@[expose] public section

namespace NeuralReversi.OuterMir.Completion

open PublicationMir (Iteration SliceSort SearchResult)
open RootMoveStorage (Row)

def lineStamp (lines : List (Option (Nat × Nat))) (idx depth level : Nat) :
    List (Option (Nat × Nat)) × Bool :=
  let mark := some (depth, level)
  let next := lines.set idx mark
  (next, next.all (· == mark))

structure State where
  marks : List (Option (Nat × Nat))
  last : Option Iteration

def new (count : Nat) : State :=
  ⟨List.replicate count none, none⟩

def beginPhase (state : State) : State :=
  ⟨List.replicate state.marks.length none, state.last⟩

def iterationCompleted (sort : SliceSort) (rows : List Row) (depth level : Nat)
    (endgame : Bool) (state : State) : Option (State × Row) := do
  let (last, best) ← PublicationMir.record sort rows depth level endgame
  return (⟨state.marks, last⟩, best)

def lineCompleted (sort : SliceSort) (rows : List Row) (idx depth level : Nat)
    (endgame : Bool) (state : State) : Option (State × Option Row) := do
  if idx < state.marks.length then
    let (marks, ready) := lineStamp state.marks idx depth level
    let marked : State := ⟨marks, state.last⟩
    if ready then
      let (saved, best) ← iterationCompleted sort rows depth level endgame marked
      return (saved, some best)
    else
      return (marked, none)
  else
    none

def intoResult (state : State) (nodes : Nat) (fallback : Unit → SearchResult) : Option SearchResult :=
  PublicationMir.intoResult state.last nodes fallback

end NeuralReversi.OuterMir.Completion
"""


def check_mutants(dump):
    """Reject changes to dispatch predicates, emitted constants and the PV count."""
    baseline = render_dispatch(dump)
    phase = root_path(dump, "timed_root_phase")
    tracking = root_path(dump, "update_endgame_tracking")
    mutations = [
        (dump / "reversi_core.search-TIMED_ENDGAME_ROOT_MAX_EMPTIES.built.after.mir",
         "const 14_u32", "const 15_u32"),
        (dump / "reversi_core.search-ENDGAME_TRACKING_MIN_SELECTIVITY.built.after.mir",
         "Selectivity::Level2", "Selectivity::Level1"),
        (dump / "reversi_core.probcut-Selectivity-None-{constant#0}.built.after.mir",
         "const 5_u8", "const 6_u8"),
        (phase, "Le(move", "Lt(move"),
        (phase, "0: bb5, otherwise: bb9", "0: bb9, otherwise: bb5"),
        (phase, "0: bb11, otherwise: bb6", "0: bb6, otherwise: bb11"),
        (phase, "0: bb10, otherwise: bb8", "0: bb8, otherwise: bb10"),
        (root_path(dump, "timed_root_phase-{closure#0}"), "Le(move", "Lt(move"),
        (root_path(dump, "update_endgame_tracking-{closure#0}"), "Gt(move", "Ge(move"),
        (tracking, "Gt(move", "Ge(move"),
        (tracking, "0: bb15, otherwise: bb9", "0: bb9, otherwise: bb15"),
        (tracking, "PartialOrd>::ge(", "PartialOrd>::gt("),
        (tracking, "const 1_u32);", "const 0_u32);"),
    ]
    for path, before, after in mutations:
        source = path.read_text(encoding="utf-8")
        checked(source.count(before) == 1, f"ambiguous mutation {before} in {path.name}")
        with patched_mir_text(path, source.replace(before, after)):
            try:
                if render_dispatch(dump) != baseline:
                    continue
            except ValueError:
                continue
        raise ValueError(f"accepted {before} -> {after} in {path.name}")

    source = (dump / "reversi_core.search-result-{impl#1}-new.SimplifyCfg-initial.after.mir").read_text(
        encoding="utf-8")
    call = r"((?:(?:std|alloc)::)?vec::from_elem_global::<Option<\(u32, Selectivity\)>>\((?:move|copy) _\d+, )((?:move|copy) _\d+)(\))"
    checked(len(re.findall(call, source)) == 1, "ambiguous constructor count mutation")
    mutant = re.sub(call, lambda m: m[1] + "const 0_usize" + m[3], source)

    class Mutant:
        def read_text(self, encoding):
            return mutant

    try:
        checked(eval_body(Mutant(), ["count"]) ==
                ([], ("newState", "freshLines", "Option::<Iteration>::None")),
                "completion-state construction")
    except ValueError:
        return len(mutations) + 1
    raise ValueError("accepted completion-state constructor with zero lines")
