"""Regenerate the endgame proof inputs with the workspace compiler and compare them."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
import os
from pathlib import Path

from mir_common import PASS, blocks, const_value, dump_mir, ordinary, referenced_const, start_before_mir_cleanup

import check_midgame_children_mir
import check_move_generation_mir
import check_outer_state
import check_serial_move_list_mir
import check_serial_score_words_mir
import check_shallow_recursion_mir_regression
import extract_cache
import extract_cache_budgets
import extract_endgame_order_mir
import extract_endgame_thresholds
import extract_pv_entry_mir
import extract_publication_mir
import extract_root_wipeout
import extract_root_rows
import extract_root_birth
import extract_shallow_recursion_mir
import extract_tt_reader_mir
import extract_tt_probe_mir
import extract_tt_lookup_mir
import extract_tt_duplicate
import extract_tt_save
import extract_tt_store
import extract_tt_writer


# Values that the Lean proofs case-split on. Tuning one of them needs proof changes, not only --write.
PROOF_DEPTHS = {"DEPTH_TO_NWS": 12, "DEPTH_TO_SHALLOW_SEARCH": 6}
# EndGameStrategy thresholds, as offsets from DEPTH_TO_NWS.
PROOF_OFFSETS = {"MIN_PROBCUT_DEPTH": 1, "MIN_ETC_DEPTH": 2}
FAST_ORDER_FULL_DEPTH_EMPTIES = 13


def check_proof_depths(dump, repo):
    for name, value in PROOF_DEPTHS.items():
        actual = extract_endgame_thresholds.constant(dump, name)
        if actual != value:
            raise SystemExit(f"{name} is {actual}, but the Lean endgame proofs assume {value}")
    for name, offset in PROOF_OFFSETS.items():
        actual = extract_endgame_thresholds.plus_threshold(dump, repo, name)
        if actual != PROOF_DEPTHS["DEPTH_TO_NWS"] + offset:
            raise SystemExit(f"{name} is {actual}, but the Lean endgame proofs assume DEPTH_TO_NWS + {offset}")
    maximum = const_value(dump, "search-endgame-MAX_NWS_EMPTIES")
    capacity_stem = referenced_const(dump, "search::endgame::small_move_list::SmallMoveList::CAPACITY")
    storage = const_value(dump, capacity_stem)
    if maximum != 15 or storage != maximum:
        raise SystemExit(f"the NWS proof covers 15 empties, compiled limit {maximum}, SmallMoveList capacity {storage}")
    ctor_stem = capacity_stem.removesuffix("-CAPACITY") + "-new"
    ctor = blocks((dump / f"reversi_core.{ctor_stem}.{PASS}.after.mir").read_text(encoding="utf-8"))
    if (set(ctor) != {0, 1}
            or ordinary(ctor[0]) != ["_2 = MaybeUninit::<SmallMove>::uninit() -> [return: bb1, unwind: bb2];"]
            or ordinary(ctor[1]) != [f"_1 = [move _2; {storage}];",
                                     "_0 = SmallMoveList { moves: move _1, len: const 0_usize };", "return;"]):
        raise SystemExit("SmallMoveList::new must initialize an empty list with the proved array capacity")
    pre_leaf = const_value(dump, "search-pvs-pre_leaf-MAX_PRE_LEAF_MOVES")
    etc = extract_endgame_thresholds.plus_threshold(dump, repo, "MIN_ETC_DEPTH")
    if pre_leaf != 13 or pre_leaf + 1 != etc:
        raise SystemExit(f"pre-leaf storage covers 13 empties below ETC, compiled capacity {pre_leaf}, ETC {etc}")
    fast = [n for n, depth in enumerate(extract_endgame_order_mir.endgame_sort_depths(dump)) if n < depth]
    if fast != list(range(FAST_ORDER_FULL_DEPTH_EMPTIES + 1)):
        raise SystemExit("ENDGAME_MIN_SORT_DEPTH changes where full-depth searches use the fast move order, "
                         f"but the Lean proofs assume it through {FAST_ORDER_FULL_DEPTH_EMPTIES} empties")


_WORKER_SEEDED_REPO = None


def _warm_rustc_probes(pool, repo):
    return (
        pool.submit(extract_root_wipeout.constants, repo),
        pool.submit(check_serial_score_words_mir.check_score_operators, repo),
        pool.submit(check_serial_score_words_mir.check_aspiration_constants, repo),
    )


def _collect_probe_state(repo, probe_futures):
    consts_fut, ops_fut, asp_fut = probe_futures
    consts = consts_fut.result()
    ops_fut.result()
    asp_fut.result()
    return (repo, consts)


def _apply_probe_state(probe_state):
    global _WORKER_SEEDED_REPO
    repo, consts = probe_state
    if _WORKER_SEEDED_REPO == repo:
        return
    extract_root_wipeout.seed_constants(repo, consts)
    _WORKER_SEEDED_REPO = repo


def _worker_warmup():
    return True


def _run_pre_task(task_id, dump, repo, probe_state):
    _apply_probe_state(probe_state)
    if task_id == "proof_depths":
        check_proof_depths(dump, repo)
        return None
    if task_id == "outer_state":
        check_outer_state.check(dump)
        return (f"checked root dispatch and completion-state construction and rejected "
                f"{check_outer_state.check_mutants(dump)} MIR mutants")
    if task_id == "move_generation":
        check_move_generation_mir.check(dump)
        return f"checked move generation and rejected {check_move_generation_mir.check_mutants(dump)} MIR mutants"
    if task_id == "serial_score_words":
        return f"checked signed recursive scores and rejected {check_serial_score_words_mir.check(dump)} MIR mutants"
    if task_id == "serial_move_list":
        return f"rejected {check_serial_move_list_mir.check_mutants(dump)} serial move-list MIR mutants"
    raise ValueError(f"unknown pre task: {task_id}")


_EXTRACTOR_ORDER = (
    "AspirationMir/NativeRootBirth/Program.lean",
    "PvsParallel/RootStorageMir/Program.lean",
    "EndgameSearch/Thresholds.lean",
    "RootDispatch/Program.lean",
    "OuterMir/CompletionProgram.lean",
    "EndgameSearch/CacheMir/Program.lean",
    "EndgameSearch/CacheMir/Budgets.lean",
    "EndgameSearch/ShallowMir/Program.lean",
    "PvsParallel/PvEntryMir/Program.lean",
    "MoveList/OrderWeights.lean",
    "PvsParallel/SerialTable/MidgameShallow/Masks.lean",
    "PvsParallel/WipeoutExit.lean",
    "PublicationMir/Program.lean",
    "TranspositionTable/ReaderMir/Program.lean",
    "TranspositionTable/ReaderMir/ProbeProgram.lean",
    "TranspositionTable/ReaderMir/Lookup.lean",
    "TranspositionTable/Duplicate/Program.lean",
    "TranspositionTable/WriterMir/Program.lean",
    "TranspositionTable/WriterMir/Origins.lean",
    "TranspositionTable/WriterMir/Store.lean",
)

def _run_extractor_task(name, dump, repo, probe_state):
    _apply_probe_state(probe_state)
    pvs = dump / extract_root_wipeout.FILENAME
    dispatch = {
        "AspirationMir/NativeRootBirth/Program.lean": lambda: extract_root_birth.render(dump, repo),
        "PvsParallel/RootStorageMir/Program.lean": lambda: extract_root_rows.render(dump, repo),
        "EndgameSearch/Thresholds.lean": lambda: extract_endgame_thresholds.render_thresholds(dump),
        "RootDispatch/Program.lean": lambda: check_outer_state.render_dispatch(dump),
        "OuterMir/CompletionProgram.lean": lambda: check_outer_state.render_completion(dump, repo),
        "EndgameSearch/CacheMir/Program.lean": lambda: extract_cache.render(dump, repo),
        "EndgameSearch/CacheMir/Budgets.lean": lambda: extract_cache_budgets.render(dump, repo),
        "EndgameSearch/ShallowMir/Program.lean": lambda: extract_shallow_recursion_mir.verify(dump, repo),
        "PvsParallel/PvEntryMir/Program.lean": lambda: extract_pv_entry_mir.verify(dump, repo),
        "MoveList/OrderWeights.lean": lambda: extract_endgame_order_mir.render_weights(dump),
        "PvsParallel/SerialTable/MidgameShallow/Masks.lean": lambda: check_midgame_children_mir.render_masks(dump),
        "PvsParallel/WipeoutExit.lean": lambda: extract_root_wipeout.render(pvs, repo),
        "PublicationMir/Program.lean": lambda: extract_publication_mir.render(dump, repo),
        "TranspositionTable/ReaderMir/Program.lean": lambda: extract_tt_reader_mir.render(dump, repo),
        "TranspositionTable/ReaderMir/ProbeProgram.lean": lambda: extract_tt_probe_mir.render(dump, repo),
        "TranspositionTable/ReaderMir/Lookup.lean": lambda: extract_tt_lookup_mir.render(dump, repo),
        "TranspositionTable/Duplicate/Program.lean": lambda: extract_tt_duplicate.render(dump, repo),
        "TranspositionTable/WriterMir/Program.lean": lambda: extract_tt_writer.render(dump, repo),
        "TranspositionTable/WriterMir/Origins.lean": lambda: extract_tt_save.render(dump, repo),
        "TranspositionTable/WriterMir/Store.lean": lambda: extract_tt_store.render(dump, repo),
    }
    return dispatch[name]()


def _run_post_task(task_id, dump, repo, probe_state, baseline=None):
    _apply_probe_state(probe_state)
    if task_id == "tt_probe":
        return f"checked {extract_tt_probe_mir.check_mutants(dump)} cluster probe MIR mutants"
    if task_id == "tt_duplicate":
        return f"checked {extract_tt_duplicate.check_mutants(dump, repo)} TT allocation and copy MIR mutants"
    if task_id == "shallow_rec":
        return f"checked {check_shallow_recursion_mir_regression.check(dump, repo, baseline=baseline)} shallow recursion MIR mutants"
    raise ValueError(f"unknown post task: {task_id}")


def check_inputs(dump, repo, write=False, *, probe_futures=None, proc_pool=None, owns_dump=False):
    own_pool = proc_pool is None
    workers = min(8, max(2, os.cpu_count() or 4))
    if probe_futures is None:
        with ThreadPoolExecutor(max_workers=5) as probe_pool:
            probe_state = _collect_probe_state(repo, _warm_rustc_probes(probe_pool, repo))
    else:
        probe_state = _collect_probe_state(repo, probe_futures)
    _apply_probe_state(probe_state)

    if own_pool:
        # Use spawn explicitly: on Linux (Python <3.14), default fork() deadlocks in children
        # when spawned alongside probe_pool / local_pool / background cleanup threads.
        proc_pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
    try:
        worker_pre_order = ("outer_state", "move_generation", "serial_score_words", "serial_move_list")
        depths_fut = proc_pool.submit(_run_pre_task, "proof_depths", dump, repo, probe_state)
        pre_futs = {
            tid: proc_pool.submit(_run_pre_task, tid, dump, repo, probe_state)
            for tid in worker_pre_order
        }
        ext_futs = {
            name: proc_pool.submit(_run_extractor_task, name, dump, repo, probe_state)
            for name in _EXTRACTOR_ORDER
        }
        early_post_ids = ("tt_probe", "tt_duplicate")
        post_futs = {
            tid: proc_pool.submit(_run_post_task, tid, dump, repo, probe_state)
            for tid in early_post_ids
        }
        if owns_dump:
            start_before_mir_cleanup(dump)

        post_futs["shallow_rec"] = proc_pool.submit(
            _run_post_task,
            "shallow_rec",
            dump,
            repo,
            probe_state,
            ext_futs["EndgameSearch/ShallowMir/Program.lean"].result(),
        )

        depths_fut.result()
        for tid in worker_pre_order:
            msg = pre_futs[tid].result()
            if msg is not None:
                print(msg)

        modules = repo / "verification/lean/NeuralReversi"
        for name in _EXTRACTOR_ORDER:
            regenerated = ext_futs[name].result()
            path = modules / name
            if not path.exists() or path.read_text(encoding="utf-8") != regenerated:
                if not write:
                    raise SystemExit(f"compiled Rust differs from {name} (rerun with --write to regenerate it)")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(regenerated, encoding="utf-8", newline="\n")
                print(f"regenerated {name}")
                continue
            print(f"verified {name}")

        for tid in ("tt_probe", "tt_duplicate", "shallow_rec"):
            print(post_futs[tid].result())
    finally:
        if own_pool:
            proc_pool.shutdown(wait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--mir", type=Path, help="reuse a dump from the same compiler and checkout")
    parser.add_argument("--write", action="store_true", help="rewrite proof inputs that differ instead of failing")
    args = parser.parse_args()
    repo = args.repo.resolve()
    if args.mir:
        check_inputs(args.mir, repo, args.write)
        return

    # Emit every crate-wide SimplifyCfg-initial body plus the `built` MIR of the modules
    # containing checked constants (omitting eval's embedded-weight `built` copies and unused passes).
    names = (
        PASS,
        "built&search::",
        "built&probcut::Selectivity",
        "built&move_list::",
        "built&score::",
        "built&transposition_table::",
    )
    workers = min(6, max(2, os.cpu_count() or 4))
    # Use spawn explicitly so worker startup never forks while probe_pool threads are active
    # (default fork() on Linux Python <3.14 can deadlock in child processes).
    mp_ctx = multiprocessing.get_context("spawn")
    with (
        ThreadPoolExecutor(max_workers=2) as probe_pool,
        ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as proc_pool,
    ):
        probe_futures = _warm_rustc_probes(probe_pool, repo)
        warmup_futs = [proc_pool.submit(_worker_warmup) for _ in range(workers)]
        with dump_mir(repo, names) as dump:
            for fut in warmup_futs:
                fut.result()
            check_inputs(dump, repo, args.write, probe_futures=probe_futures, proc_pool=proc_pool, owns_dump=True)


if __name__ == "__main__":
    main()
