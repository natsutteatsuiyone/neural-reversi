"""Check engine admission, turns and shared tables without evaluation weights.

The Rust harness keeps the production method bodies unchanged. Its turn module
uses a deterministic Mutex/Condvar facade: each wait returns a scripted wake,
including spurious wakes and a stop racing with release. Arc and StopToken are
the real implementations. SharedTable uses the real standard-library Mutex,
an equality-only board, and a counting table-copy stub. This is a control-flow
correspondence/regression check, not a proof of the OS scheduler, atomic memory
model, or the native table's unsafe copy implementation.

All source mutations are made in a temporary directory. A mutant must compile
and fail its executable assertions; compilation failure is not acceptance.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[3]
HARNESS = SCRIPT.with_name("engine_turn_harness.rs")


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise AssertionError(f"mutation anchor must occur once: {old!r}")
    return text.replace(old, new, 1)


def wire_turn_imports(turn_source: str) -> str:
    wired = replace_once(
        turn_source,
        "use std::sync::{Arc, Condvar, Mutex};",
        "use std::sync::Arc;\nuse crate::scripted_sync::{Condvar, Mutex};",
    )
    for forbidden in ("std::sync::Mutex", "std::sync::Condvar"):
        if forbidden in wired:
            raise AssertionError(f"turn.rs bypassed scripted_sync via {forbidden}")
    return wired


def mutation_cases(turn: str, shared: str):
    yield "bypass-busy-wait", "acquisition must use the guard that observed free", replace_once(turn, "while *busy {", "while false {"), shared
    yield "spurious-wake-acquires", "acquisition must use the guard that observed free", replace_once(turn, "while *busy {", "if *busy {"), shared
    yield "omit-busy-publication", "acquired turn must be busy", replace_once(
        turn, "*busy = true;\n        SearchTurn", "*busy = false;\n        SearchTurn"), shared
    for label, result in [("wait", "SearchTurn"), ("wait-unless-stopped", "Some(SearchTurn")]:
        publication = f"*busy = true;\n        {result}"
        relock = "drop(busy);\n        let mut busy = self.busy.lock().unwrap();\n        "
        yield f"{label}-relocks-before-acquire", "acquisition must use the guard that observed free", replace_once(
            turn, publication, relock + publication), shared
    yield "ignore-stop", "stop must win on release", replace_once(
        turn, "if stop.is_stopped() {", "if false {"), shared
    yield "untimed-stop-wait", "stop without release requires a timeout", replace_once(
        turn, "self.freed.wait_timeout(busy, STOP_POLL_INTERVAL).unwrap().0",
        "self.freed.wait(busy).unwrap()"), shared
    old = """            if stop.is_stopped() {
                return None;
            }
            if !*busy {
                break;
            }"""
    new = """            if !*busy {
                break;
            }
            if stop.is_stopped() {
                return None;
            }"""
    yield "acquire-before-stop", "stop must win on release", replace_once(turn, old, new), shared
    yield "drop-keeps-busy", "dropped turn must be free", replace_once(
        turn, "*self.0.busy.lock().unwrap() = false;", "*self.0.busy.lock().unwrap() = true;"), shared
    release = "*self.0.busy.lock().unwrap() = false;"
    notify = "self.0.freed.notify_all();"
    early_notify = replace_once(turn, notify, "")
    yield "notify-before-release", "drop must clear busy then notify all waiters", replace_once(
        early_notify, release, f"{notify}\n        {release}"), shared
    yield "notify-one", "drop must clear busy then notify all waiters", replace_once(turn, notify, "self.0.freed.notify_one();"), shared
    yield "accept-foreign-turn", "turn matched a foreign owner", replace_once(
        turn, "Arc::ptr_eq(&self.0, state)", "{ let _ = state; true }"), shared
    yield "missing-owner-check", "split accepted a foreign turn", turn, replace_once(
        shared, ".is_some_and(|owner| turn.belongs_to(owner))", ".is_some_and(|_owner| true)")
    yield "repeat-copy", "already-diverged table copied again", turn, replace_once(
        shared, "let diverged = !state.diverged", "let diverged = true")
    yield "same-member-splits", "unexpected divergence for members 0/0 and boards 0/1", turn, replace_once(
        shared, "*by != member && left != board", "*by == member && left != board")
    yield "same-board-splits", "unexpected divergence for members 0/1 and boards 0/0", turn, replace_once(
        shared, "*by != member && left != board", "*by != member && left == board")
    yield "third-member-joins", "third member admitted", turn, replace_once(
        shared, "if state.members == 2 {", "if state.members == 3 {")
    yield "dissolve-does-nothing", "move recorded after dissolve", turn, replace_once(
        shared, "self.0.lock().unwrap().diverged = true;", "self.0.lock().unwrap().diverged = false;")


def run_checked(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, capture_output=True, encoding="utf-8",
                          errors="replace", timeout=90)


def admission_cases(repo: Path, work: Path, rustc: str, output: Path) -> None:
    """Use real engine modules with a counted CPU sample and a no-op search."""
    source = repo / "crates/reversi-core/src"
    for name in ("constants.rs", "engine.rs", "engine/games.rs", "engine/turn.rs",
                 "engine/shared_table.rs", "search/stop.rs", "search/threading/abort.rs"):
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    harness = SCRIPT.with_name("engine_admission_harness.rs").read_text(encoding="utf-8")
    main, probes = harness.split("// GAMES_APPEND\n")
    games, turn = probes.split("// TURN_APPEND\n")
    for name, extra in (("games.rs", games), ("turn.rs", turn)):
        with (work / "engine" / name).open("a", encoding="utf-8") as module:
            module.write("\n" + extra)
    (work / "main.rs").write_text(main, encoding="utf-8")
    executable = work / ("admission.exe" if os.name == "nt" else "admission")

    def observe(*args: str) -> str:
        compiled = run_checked([rustc, "--edition=2024", "-Adead_code", "-Aunused_imports",
                                str(work / "main.rs"), "-o", str(executable)], cwd=repo)
        if compiled.returncode:
            raise SystemExit(f"FAIL: compiling engine admission\n{compiled.stderr}")
        result = run_checked([str(executable), *args], cwd=repo)
        if result.returncode:
            raise SystemExit(f"FAIL: engine admission\n{result.stdout}{result.stderr}")
        return result.stdout

    rows = observe()
    # Seed the last issuable ID in a separate binary, preserving the checked update.
    games_path = work / "engine/games.rs"
    seeded = replace_once(games_path.read_text(encoding="utf-8"),
                          "AtomicU64::new(0)", "AtomicU64::new(u64::MAX - 1)")
    games_path.write_text(seeded, encoding="utf-8")
    rows += observe("exhaustion")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rows, encoding="utf-8")
    print(f"PASS: engine admission ({len(rows.splitlines())} observations)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--cases-output", type=Path,
                        help="write baseline TSV split observations for Lean model comparison")
    parser.add_argument("--admission-output", type=Path,
                        help="run engine entry points and write observations for Lean")
    parser.add_argument("--no-mutations", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    engine = repo / "crates/reversi-core/src/engine"
    turn = (engine / "turn.rs").read_text(encoding="utf-8")
    shared = (engine / "shared_table.rs").read_text(encoding="utf-8")
    harness = HARNESS.read_text(encoding="utf-8")
    rustc = shutil.which("rustc")
    if rustc is None:
        parser.error("rustc from rust-toolchain.toml must be on PATH")
    variants = [("baseline", None, turn, shared)]
    if not args.no_mutations:
        variants.extend(mutation_cases(turn, shared))
    build_dir = repo / "target" / "verify-lean"
    build_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="engine-turn-", dir=build_dir) as name:
        work = Path(name)
        (work / "engine").mkdir()
        if args.admission_output:
            admission_cases(repo, work, rustc, args.admission_output)
        for label, expected, turn_body, shared_body in variants:
            (work / "turn.rs").write_text(wire_turn_imports(turn_body) + "\n" + harness.split("// TURN_APPEND\n")[1].split("// SHARED_APPEND\n")[0], encoding="utf-8")
            (work / "shared_table.rs").write_text(shared_body + "\n" + harness.split("// SHARED_APPEND\n")[1], encoding="utf-8")
            main_source = harness.split("// TURN_APPEND\n")[0]
            for placeholder, source in (
                ("@STOP_SOURCE@", repo / "crates/reversi-core/src/search/stop.rs"),
                ("@ABORT_SOURCE@", repo / "crates/reversi-core/src/search/threading/abort.rs"),
            ):
                main_source = main_source.replace(placeholder, source.as_posix().replace('"', '\\"'))
            (work / "main.rs").write_text(main_source, encoding="utf-8")
            executable = work / f"engine-turn-{label}{'.exe' if os.name == 'nt' else ''}"
            compiled = run_checked([rustc, "--edition=2024", "-Adead_code", "-Aunused_imports",
                                    "-Aunused_variables", str(work / "main.rs"), "-o", str(executable)], cwd=repo)
            if compiled.returncode:
                raise SystemExit(f"FAIL: {label} did not compile\n{compiled.stdout}{compiled.stderr}")
            result = run_checked([str(executable)], cwd=repo)
            if expected is None:
                if result.returncode:
                    raise SystemExit(f"FAIL: actual source\n{result.stdout}{result.stderr}")
                if args.cases_output:
                    args.cases_output.parent.mkdir(parents=True, exist_ok=True)
                    args.cases_output.write_text(result.stdout, encoding="utf-8")
                print(f"PASS: actual engine source ({len(result.stdout.splitlines())} split observations)")
            elif result.returncode == 0:
                raise SystemExit(f"FAIL: mutation accepted: {label}")
            elif result.returncode != 101 or expected not in result.stderr.splitlines():
                raise SystemExit(f"FAIL: {label} harness exited {result.returncode}, expected panic "
                                 f"{expected!r}\n{result.stdout}{result.stderr}")
            else:
                print(f"PASS: rejected mutation {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
