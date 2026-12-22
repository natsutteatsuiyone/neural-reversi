# TLA+ and Quint concurrency verification

Bounded TLC model checks for the concurrency protocols in `crates/reversi-core` and GGS match play in `crates/cli`, plus a separate Quint -> TLC -> Lean witness replay suite.

These models check hand-written protocol specifications under small bounds rather than the compiled Rust binary. For machine-checked Lean 4 proofs and Rust differential checks, see [`verification/lean/README.md`](../lean/README.md).

## TLA+ suites

| Suite | Model | Covered code (engine paths relative to `crates/reversi-core/src`) | Focus |
| --- | --- | --- | --- |
| [`abdada-root`](abdada-root/AbdadaRoot.tla) | `AbdadaRoot.tla` | `search/endgame/workers.rs`, `search/threading/{root_epoch.rs,thread.rs}` | Root job publication, winner readback, cancellation and counter snapshots |
| [`abdada-root-moves`](abdada-root-moves/AbdadaRootMoves.tla) | `AbdadaRootMoves.tla` | `search/endgame/workers.rs`, `search/root_move.rs` | Multi-PV helper mask partition, winner selection and transfer by square |
| [`abdada-claims`](abdada-claims/AbdadaClaims.tla) | `AbdadaClaims.tla` | `search/threading/in_flight.rs` | Separate bucket loads, failed CAS, untracked fallback and counted guard release |
| [`abdada-moves`](abdada-moves/AbdadaMoves.tla) | `AbdadaMoves.tla` | `search/endgame/pvs/abdada.rs` | Deferred eldest and siblings, PV re-search, move coverage and fail-soft bounds |
| [`abdada-pre-leaf`](abdada-pre-leaf/AbdadaPreLeaf.tla) | `AbdadaPreLeaf.tla` | `search/endgame/pvs/pre_leaf.rs` | Pre-leaf TT move, two-move shortcut, in-place selection and indexed deferred replay |
| [`abdada-prefill`](abdada-prefill/AbdadaPrefill.tla) | `AbdadaPrefill.tla` | `search/endgame/pvs/{abdada.rs,ancestors.rs}` | Speculative sibling unwind, publication of TT bounds and replay at the current alpha |
| [`engine-games`](engine-games/README.md) | `EngineGames.tla` | `engine.rs`, `engine/{games,turn}.rs`, `search.rs` | Same-game queries in `begin` and progress callbacks, cross-game queries during reset, exclusive turns, and table stability through a concurrent resize |
| [`ggs-admission`](ggs-admission/README.md) | `GgsAdmission.tla` | `crates/cli/src/ggs/session.rs` | Offer reservations, capacity at admission, reconnect recovery, and child end notifications during resync |
| [`ggs-play`](ggs-play/README.md) | `GgsPlay.tla` | `crates/cli/src/ggs/session.rs` | Turn ownership, search retirement, duplicate snapshots, and delayed completions after game ID reuse |
| [`ggs-ponder`](ggs-ponder/README.md) | `GgsPonder.tla` | `crates/cli/src/ggs/session.rs` | Move-search priority, resuming eligible ponders after search or resync, and Synchro child selection |
| [`ggs-receive`](ggs-receive/README.md) | `GgsReceive.tla` | `crates/cli/src/ggs.rs`, `crates/cli/src/ggs/{connection,protocol}.rs` | Ordering between boundary-delimited server messages and queued search completions |
| [`ggs-synchro`](ggs-synchro/README.md) | `GgsSynchro.tla` | `crates/cli/src/ggs/session.rs` | Per-child color and command routing, sibling searches across a child end, and retirement of both searches at parent end |
| [`thread-pool`](thread-pool/README.md) | `ThreadPool.tla` | `search/threading/{pool.rs,thread.rs}` | `ThreadPool` lifecycle, Lazy SMP to ABDADA helper handoff, and `Arc<ThreadPool>` shutdown |
| [`stop-abort`](stop-abort/README.md) | `StopAbort.tla` | `search/stop.rs`, `search/threading/{abort.rs,pool.rs}`, `search/time_control.rs` | Scoped `StopToken` attachment, timer aborts, and wrapping `AbortState` generations |
| [`transposition-table`](transposition-table/README.md) | `TranspositionTable.tla` | `transposition_table.rs` | Lock-free SeqLock concurrent probe, save, clear, and replacement protocol |

## Simplified ABDADA

The pre-leaf suite exhausts one to three child records, all TT move choices, busy decisions and replay orders. With two children and a searched TT move, the other child resolves directly, including when the worker waits for its claim. With a scored buffer, the selected slot may be anywhere in the unread suffix. Each step preserves the partition of moves and a completed node returns a fail-soft bound on the best child. It assumes a completed child search or eligible TT hit supplies a valid bound. Cancellation, parent cache cutoffs and native pointer safety are outside this model. The five mutants queue the single remaining child, repeat the TT move, lose the first record, replay the wrong slot or use the child's score with the wrong sign.

The deferred PV suite also checks exact and fail-high TT hits during replay. An in-window improvement from an inexact child bound needs a wide search. The `trust_pv_bound` mutant exercises this case.

- **Speculative siblings.** The prefill suite follows a single negamax return path through two frames (four with `--deep`). Each frame can return a completed bound, propagate a stop or unwind marker, or deliver a saved cutoff to a target ancestor inside that path. The checker distinguishes a genuine zero from the placeholder returned on interruption and checks each TT publication and the subsequent deferred PV result. Other sibling values and scheduling, eligibility of the ancestor hit, and the wide child search are abstracted.
- **Root jobs.** Two helpers can poll, join, finish searching, merge counters and publish at different times across two jobs. A helper may still be processing the first job when the main thread starts the second. TLC checks the epoch and identity of the returned result, snapshot completeness and eventual drain under weak fairness. The main thread closes the job under its mutex. If its search stopped, an abort observed after releasing the mutex suppresses the winning helper's result. Child searches eventually return. The model uses sequentially consistent observations and distinct epochs within one solve.
- **Multi-PV handoff.** Given a completed helper job with at least one candidate, TLC checks every relative main/helper root order for up to three moves (four with `--deep`). It follows the helper's in-place swaps, selection of the first highest-scoring eligible row, and the main thread's update by square. The earlier PV rows retain their scores and lines. The winner keeps its own score and line even when the root search returns a different bound. The model treats the PV payload as opaque and varies the scores independently of search. Epoch arbitration is covered by `abdada-root`.
- **In-flight table.** Two workers scan two ways with two tags and a count limit of two. The deep configuration uses three workers and one way to exercise saturation and a full bucket. Each slot's count must equal the number of live guards for that slot and tag after every transition. A worker may explicitly release a claim and keep the handle while others acquire or release the same slot. Its later destructor calls `release` again. The `retain_released` mutant keeps the consumed slot reference and can decrement another guard's count. CAS failure, bucket exhaustion and a fresh claim reporting busy create no guard. The model permits duplicate tags in different ways. Spurious weak-CAS failures stutter. Memory ordering and wait-free progress are outside this safety check.
- **Deferred moves.** Three moves range independently over four integer scores. TLC explores PV and null windows, any busy decision, and any pending sibling order after the PV eldest. It checks that a completed fail-low or in-window node covered every move, and that every returned score is a valid bound on the maximum child value. Recursive searches and eligible TT hits supply fail-soft bounds. Timed waiting ends in a search. The model covers the uninterrupted move loop and abstracts parent TT cutoffs, ProbCut and speculative TT contents.
- **Lean and Rust.** The [Lean proofs](../lean/NeuralReversi/EndgameSearch/Abdada.lean) check odd/even publication across all 64-bit epoch words, the choice and delivery of an eligible ancestor cutoff across arbitrary well-nested returns, and the unique even-disc score in a narrow window. The Lean file also proves that an in-flight slot is empty or holds its tag plus the number of live guards. The Lean gate replays Rust runs of the epoch transitions (including wraparound), the in-flight table, the ancestor stack and the speculation guess against these models. The ancestor replay supplies eligibility through a stand-in TT predicate, and the in-flight replay runs one operation at a time.

## Run

Run from the repository root with Java 11 or later and Python 3.10 or later on `PATH`:

```bash
python3 verification/tla/check.py                          # clean check across all suites
python3 verification/tla/check.py --mutants                # run every mutant across all suites
python3 verification/tla/check.py --deep                   # run deep bounds where configured
python3 verification/tla/check.py --all                    # clean + deep + all mutants
python3 verification/tla/check.py --suite stop-abort --all # run one suite
cargo make verify-tla                                      # runs verification/tla/check.py --all
```

Each suite can also be run directly via `python3 verification/tla/<suite>/check.py [--deep|--mutants|--mutant <name>|--all] [--workers <n>]`.

[`tlc_runner.py`](tlc_runner.py) caches `tla2tools.jar` `v1.7.4` (SHA-256 pinned) under `~/.cache/tlaplus/v1.7.4/`, runs PlusCal translation (`pcal.trans`) and TLC under `target/tla/<suite>/<run>/`, and writes the full TLC log to `tlc.out`.
[`.github/workflows/verify-tla.yml`](../../.github/workflows/verify-tla.yml) runs `verification/tla/check.py` and `verification/tla/check.py --mutants` when `verification/tla/**` or a covered Rust file changes.

## Quint -> TLC -> Lean witness replay

[`lean-witnesses/`](lean-witnesses/README.md) holds the TT readback and cut-boundary Quint models (`*.qnt`), TLC replay drivers (`check_*.py`), and Lean replay scripts (`Replay*.lean`) that extract positive and negative traces from TLC and verify them against the Lean 4 interleaving theorems.

```bash
npm exec --yes --package=@informalsystems/quint@0.34.0 -- python3 verification/tla/lean-witnesses/check.py
```

## Shared files

- [`tlc_runner.py`](tlc_runner.py): Shared `SuiteSpec`, `tla2tools.jar` fetcher/verifier, PlusCal translator, TLC runner, and mutant matcher.
- [`check.py`](check.py): Top-level runner that dynamically loads each TLA+ suite.
- [`trace.py`](trace.py): Pretty-prints a TLC counterexample one step per line (`python3 verification/tla/trace.py target/tla/<suite>/<run>/tlc.out`).
- [`quint_tlc.py`](quint_tlc.py): Shared Quint-to-TLA+ compiler, TLC witness extractor, and Lean replay helper used by [`lean-witnesses/`](lean-witnesses/README.md).

## Maintenance

Update the corresponding `.tla` model and mutant table whenever locks, atomics, generation markers, or guards change in a covered Rust file (listed in [`.github/workflows/verify-tla.yml`](../../.github/workflows/verify-tla.yml)), then rerun `cargo make verify-tla`.
If TLC reports a violation, inspect the trace with [`trace.py`](trace.py) and compare it against the Rust implementation before editing the model or code.
