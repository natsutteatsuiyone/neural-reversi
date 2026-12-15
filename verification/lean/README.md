# Lean 4 proofs

Machine-checked Lean 4 proofs for hand-written models of `crates/reversi-core`.
The suite uses the Lean toolchain pinned in [`lean-toolchain`](lean-toolchain) with no external Lean dependencies ([`lake-manifest.json`](lake-manifest.json)).

Most proofs cover hand-written models; correspondence to `crates/reversi-core` rests on weight-free Rust differential checks (`difftest/` and `revmodel`), MIR checks against the pinned Rust compiler, engine unit tests, and source review.
For bounded concurrency protocol model checking, see [`verification/tla/README.md`](../tla/README.md).

The [ABDADA model](NeuralReversi/EndgameSearch/Abdada.lean) covers root epochs, ancestor cutoff delivery, speculative unwind, the even-disc speculation window, counted in-flight claims and Multi-PV helper move masks. For any two permutations of the same distinct legal root squares, the helper partition preserves every eligible square and excludes every previously fixed line. Rust differential traces exercise the actual ancestor stack, including its capacity and both polling intervals. The [TLC suites](../tla/README.md) explore bounded concurrent schedules.

For exact ABDADA deferred moves, the [deferred TT hit theorem](NeuralReversi/PvsParallel/Cutoffs.lean) checks the parent-perspective score at the live replay window. It uses the TT's endgame, depth, selectivity and bound checks, assumes a matching child entry from a sound publication history and requires a sound wide child result only if the PV branch requests it. A negated inexact hit strictly inside the PV window triggers that re-search.

The [shared history proof](NeuralReversi/PvsParallel/History.lean) derives that TT history invariant from empty state for any finite number of workers and events. A successful exact store cites a completed result for the writer's board and window. Other workers can use its score through eligible TT hits, enhanced transposition cutoffs or deferred moves. The model also covers stability and wipeout exits, and the first eligible private-cache hit that publishes a parent lower bound even under a selective caller. A requested wide re-search must itself have completed. Interrupted work can be discarded. The [move and pass proof](NeuralReversi/PvsParallel/HistoryKernel.lean) ties recursive calls to the concrete board minimax, and the [existence proof](NeuralReversi/PvsParallel/HistoryProgress.lean) builds a finite full-window computation for every well-formed board in a nonempty pool.

The [root score proof](NeuralReversi/PvsParallel/RootEpochResult.lean) interleaves search steps and completion reports in a single history for each attempt. The first report for the current job wins. When the aspiration loop accepts a score, it equals the full-board minimax or, on a [masked Multi-PV root](NeuralReversi/PvsParallel/HistoryRootMask.lean), the best exact value among the remaining moves. Masked scores are used only for that job. A full root with uninterrupted winners needs at most eleven attempts at the endgame's initial widening delta of one disc. This bound counts completed attempts; the model permits a worker or a whole job to stop.

The model treats a TT read as an observation of a matching published board. The link from the physical slot uses the writer and sequence-counter assumptions in `Cutoffs.Lookup.source`. The epoch must identify the same board, candidate set and window while a participant can still report. The native-to-model proof is incomplete for some Rust paths, including promotion of shallow selective results to `Selectivity::None`. The accepted-score theorem concerns the numeric value. The move and PV copied from a helper and eventual completion under a native scheduler have separate obligations. The native test `workers_republish_a_searched_child_bound_at_its_parent` exercises an empty table, publication by a helper, a parent cutoff on the main worker and a hit on the helper.

For the deep endgame changes in `d22def6a`, the gate also checks the [legality of PV lines recovered from TT observations](NeuralReversi/PrincipalVariation/Replay.lean), the [pre-leaf move selection order](NeuralReversi/MoveList/BestFirst.lean) and the [one-sided child feature against direct board encoding](NeuralReversi/Eval/PatternUpdate/Storage.lean). Rust replay covers the production pre-leaf selector through its full buffer capacity and the active child-feature backend on 2,048 board deltas. The PV proof permits arbitrary TT moves and establishes a legal prefix, which can end at a miss or an illegal move.

## Run

Run from the repository root with `elan`, Python 3.10 or later, and the Rust toolchain in [`rust-toolchain.toml`](../../rust-toolchain.toml) on `PATH`:

```bash
python3 verification/lean/check.py                 # full suite + Rust differential checks (must print PASS)
python3 verification/lean/check.py --lean-only     # skip Rust differential checks
cargo make verify-lean                             # wrapper around check.py
```

[`check.py`](check.py) executes the following steps and exits `0` only if all pass:

1. Regenerates `NeuralReversi/AuditModules.lean` and `NeuralReversi/AuditImports.lean` via [`scripts/audit_modules.py`](scripts/audit_modules.py) `--write` and verifies [`Audit.lean`](Audit.lean) and [`lakefile.toml`](lakefile.toml) cover every `.lean` file.
2. Scans every `.lean` file with [`scripts/check_policy.py`](scripts/check_policy.py) for forbidden proof shortcuts and runs its regression checks.
3. Runs `lake build NeuralReversi revmodel` (with `-DwarningAsError=true -M4096`), including [`Audit.lean`](Audit.lean), [`CSimpAuditRegression.lean`](CSimpAuditRegression.lean), and [`AuditOwnershipRegression.lean`](AuditOwnershipRegression.lean).
4. Runs [`scripts/check_policy_lean_regression.py`](scripts/check_policy_lean_regression.py) alongside the Rust differential checks.
5. Unless `--lean-only` is set, builds and runs [`difftest/`](difftest/Cargo.toml) (without neural weight files; the NRW1, feature-transformer and network fixtures build synthetic tensors) and checks its outputs against [`revmodel`](DiffMain.lean), then runs `crates/reversi-core/build.rs` for little- and big-endian targets to verify generated pattern-table bytes and stale-output cleanup.
   This also runs the [engine source harness](scripts/check_engine_turn.py), rejects its 18 turn and shared-table mutations, and compares 128 shared-table split cases and 118 engine admission cases with Lean.

### CI and platform-specific checks

- [`.github/workflows/verify-lean.yml`](../../.github/workflows/verify-lean.yml) runs `verification/lean/check.py` on Linux x86-64 whenever verification files or `reversi-core` sources change.
- **AArch64 NEON / SHA3**: on an AArch64 host with SHA3, run `check.py` with `RUSTFLAGS="-Ctarget-feature=+sha3"` (`neon-sha3`) and `RUSTFLAGS="-Ctarget-feature=-sha3"` (`neon`).
- **Weight-backed engine tests**: run `cargo test --locked -p reversi-core` with the local `.nrw` weight files in the repository root.

## Endgame MIR and replay checks

### Compiler MIR checks

Parts of the exact endgame and parallel search proofs consume control flow extracted from the pinned Rust compiler.
With Cargo dependencies available, regenerate and compare all MIR proof inputs and MIR mutation regressions from the repository root (also checked on Windows and on Linux ARM64 in [`.github/workflows/test.yml`](../../.github/workflows/test.yml)):

```bash
python3 verification/lean/scripts/check_endgame_mir.py
```

After a deliberate change, `--write` regenerates the affected proof inputs. The gate checks timed root dispatch, endgame tracking, root row construction, completion stamps, result publication, shallow endgame recursion, move ordering and TT reads and writes against the compiler output. Its mutants must be rejected.

[`RootDispatch/Program.lean`](NeuralReversi/RootDispatch/Program.lean) uses the compiled empty-count cutoff and selectivity discriminants. The extractor checks both tracking comparisons and every combination of branch outcomes in `timed_root_phase` and `update_endgame_tracking`, including when the root queries the TT. It treats the deadline flag, empty count, `has_endgame_move` result, and result accessors as inputs and assumes standard option operations and derived selectivity ordering. The fixed-level dispatch and the choice of when to update tracking remain outside this MIR check.

[`Cancellation.lean`](NeuralReversi/EndgameSearch/Cancellation.lean) models the endgame cache store guard. A job may observe any finite number of matching epoch reads before the first mismatch. Once that mismatch is observed, subsequent polls for the same job remain stopped. The model assumes the bound epoch is not reused during that job. The shared history proof uses this cancellation boundary when incorporating a returned endgame solver score.

### Optional extra checks

- **35-move mobility LRAT certificate** ([`NeuralReversi/LegalMoves/Encoding.lean`](NeuralReversi/LegalMoves/Encoding.lean)): generate and verify the UNSAT certificate (~418 MB) using the CaDiCaL binary bundled with Lean. Run from the repository root:

  ```bash
  (
    cd verification/lean
    python3 scripts/audit_modules.py --write || exit
    lake build revmodel || exit
    work=../../target/verify-lean
    mkdir -p "$work"
    .lake/build/bin/revmodel move-bound-cnf 35 > "$work/mobility-bound-35.cnf" || exit
    solver="$(lean --print-prefix)/bin/cadical"
    status=0
    "$solver" --lrat --binary "$work/mobility-bound-35.cnf" "$work/mobility-bound-35.lrat" || status=$?
    test "$status" -eq 20
  ) &&
  python3 verification/lean/check.py --move-bound-certificate target/verify-lean/mobility-bound-35.lrat
  ```

## Engine admission, turns, shared tables and stop tokens

The engine's games share a thread pool and may temporarily share a transposition
table. `SharedTable::split_off` calls the table's non-atomic `duplicate` operation
while holding the owning engine's turn. The existing duplicate proofs cover the
copy and its ordering conditions; the following additions cover the engine
control protocol on which those conditions depend.

| Module | Proven property |
| --- | --- |
| [`Engine/Admission.lean`](NeuralReversi/Engine/Admission.lean) | The asynchronous search guard accepts exactly the disjoint boards with at least four discs. A positive CPU count bounds the pool size together with the 64-thread limit. A single checked counter issues distinct game IDs across engines for every finite history and rejects allocation at `u64::MAX`. |
| [`Engine/Turn.lean`](NeuralReversi/Engine/Turn.lean) | For every accepted finite history and arbitrary request identities, `busy` is true exactly when a turn is held, and at most one request holds it. Cancellation and wakeups do not grant a turn. A second acquisition requires an intervening release by the previous holder. |
| [`Engine/SharedTable.lean`](NeuralReversi/Engine/SharedTable.lean) | Any finite operation history preserves the two-member admission bound. Divergence is permanent and invokes duplication at most once, even if the weak source expires. Foreign-engine turns are rejected. |
| [`Threading/StopTokenLifecycle.lean`](NeuralReversi/Threading/StopTokenLifecycle.lean) | Token registrations correspond to live attachments through arbitrary serialized-run histories. After detachment, an old token cannot change the pool's abort word until explicitly attached there again, including when the actual 32-bit generation wraps or repeats. |

These are induction proofs over arbitrary finite histories, rather than checks
restricted to two threads or a fixed number of searches. Request identities in
the turn model name individual guard acquisitions, not reusable worker indices.
The shared-table model intentionally retains the production limit of two games.
Its natural-number member counter is proved to remain at most two, so the modeled
increment cannot overflow the production `u32` field.

### Connection to the source

The [admission harness](scripts/engine_admission_harness.rs) compiles the Rust
engine, game registry, turn and stop code. It supplies a counted CPU source,
an empty-square count, and substitutes for the pool, evaluator, table and search.
`revmodel engine-admission-cases` checks the ordered output for 48 pool inputs,
65 empty counts, three game openings across two engines and two attempts from
a counter seeded at `u64::MAX - 1`. Only the second binary changes the seed.
The harness also checks that each construction reads the CPU count once, a
foreign close leaves the local game open, and rejected boards return
`InvalidInput` without a callback.

The harness checks the game line and engine turn during `begin`, calls both
same-game queries, and observes the game line during `resize_tt`. The
[TLA+ suite](../tla/engine-games/README.md) explores their interleavings.
The Lean ID proof assumes one atomic modification order for the shared counter.
Its history includes IDs of closed games.

[`check_engine_turn.py`](scripts/check_engine_turn.py) compiles the actual
`engine/turn.rs` and `engine/shared_table.rs` method bodies in a temporary
directory under `target/verify-lean`. The harness checks that acquisition sets
`busy` with the guard that observed a free turn and that release clears `busy`
before `notify_all`. It also checks stop-before-acquire order, cancellation by
timeout while the holder stays busy, repeated spurious wakeups, owner identity,
admission, weak-source expiration and permanent divergence.
Each of the 18 broken source variants must compile and fail with
its expected assertion diagnostic.

The turn harness supplies deterministic mutex/condvar replies. `Arc`,
`StopToken` and `AbortState` retain their real implementations; `SharedTable`
uses the standard mutex, opaque board equality and a counting copy stub. The
128 split observations cover every combination of its seven Boolean inputs and
are checked by [`Engine/SourceCases.lean`](NeuralReversi/Engine/SourceCases.lean)
through `revmodel engine-shared-table-cases`. Missing or duplicate input rows
are rejected. These checks run in the normal `check.py` gate without neural
weight files.

The existing [`stop_token_cases.rs`](difftest/src/bin/stop_token_cases.rs) also
exercises generation tags `0`, `u32::MAX` and `17` with the real abort/token
methods. A fixture-only word seed skips billions of irrelevant increments;
`begin_search` still performs the boundary transition. Detaching the guard
prevents cancellation after tag reuse, retaining it deliberately demonstrates
the ABA failure, and explicitly reattaching a stopped token still cancels.
The Lean `leaked_registration_aborts` witness makes the same lifetime
requirement visible in the proof model.

### Precise limits

- Mutex/condvar semantics, `Arc` identity, affine guard lifetimes and properly
  scoped token attachments are the primitive/model boundary. Fair scheduling,
  native weak-memory refinement and all panic/unwind paths are not established.
- `Turn.duplicate_ordering` composes arbitrary-length mutex handoff chains with
  the existing duplicate ordering theorem. It explicitly requires each helper's
  writes to finish and synchronize before its owning turn is released, plus
  sequencing of accesses within the copying turn. Exclusive turn ownership
  alone does not prove that its own helpers have stopped.
- The stop-token lifecycle follows `start_thinking` transferring the attachment
  to `main_thread_loop`, which drops it before sending the result, and the caller
  receiving the result before releasing its turn. That source order is reviewed;
  this addition does not prove a refinement of every native worker execution or
  the timer protocol. Reusing a token by explicit reattachment is intentionally
  allowed to cancel a later search.
- Copied bytes, allocation/pointer validity and complete TT memory safety remain
  separate obligations. The source harness checks control flow, not the internals
  of the native copy implementation.

## Where things live

- `NeuralReversi/`: Lean 4 models and proofs.
- [`NeuralReversi/Registry.lean`](NeuralReversi/Registry.lean): Registered properties (run `verification/lean/.lake/build/bin/revmodel registry` for JSON).
- [`check.py`](check.py), [`DiffMain.lean`](DiffMain.lean), [`difftest/`](difftest/Cargo.toml): Main verification driver and weight-free Rust differential fixtures.
- [`scripts/`](scripts/): Audit/policy checkers, MIR extractors, mutant checks and differential harnesses.

## Scope and assumptions

- **Outside Lean**: target ISA code generation (AVX2, AVX-512, BMI2, NEON), `unsafe` memory layout and pointer provenance, `const` table generation outside `difftest/`, OS allocator and large-page APIs, and crates other than `reversi-core`.
- **Trace and concurrency premises**: PVS, TT, evaluation-cache, PV, and deadline proofs assume matched atomic read-from, publication, and call histories. Relating every compiled Rust execution to these primitive trace events remains open.
- **Key side conditions**:
  - AArch64 NEON-SHA3 move generation and batch `flip2`–`flip4` proofs require disjoint bitboards (enforced in Rust by `Board::from_bitboards`).
  - Feature-transformer row lookups require every pattern lane to be below its pattern size (the kernels index with `get_unchecked` and do not check it).
  - `EvalCache` key uniqueness requires at least `2^18` entries.
  - ProbCut full-game bounds are conditional on the shallow overestimate fitting the verification margin.
  - `AlignedBuffer` drop proofs cover normal drops and a single unwind, not a double panic or `panic = "abort"`.

## Proof policy and maintenance

- **Axioms**: [`Audit.lean`](Audit.lean) restricts every project declaration to Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
- **Forbidden shortcuts**: [`scripts/check_policy.py`](scripts/check_policy.py) and [`AuditCore.lean`](NeuralReversi/AuditCore.lean) reject `sorry`, `sorryAx`, `admit`, `axiom`, `native_decide`, `bv_decide`, `ofReduceBool`, `ofReduceNat`, `trustCompiler`, `implemented_by`, `extern`, `unsafe`, and `partial` (allowing only compiler-generated `._unsafe_rec` and `ctorIdx._impl`).
- **Compiler replacements**: [`Audit.lean`](Audit.lean) permits only the reviewed `[csimp]` entries in [`NeuralReversi/CSimpAudit.lean`](NeuralReversi/CSimpAudit.lean).
- **Fresh clone / editing `.lean` files**: when adding, renaming, or removing `.lean` files, update `roots` in [`lakefile.toml`](lakefile.toml) if adding a top-level root and rerun `python3 verification/lean/check.py`. To run `lake build` directly on a fresh clone before `check.py`, first generate the untracked audit files:

  ```bash
  python3 verification/lean/scripts/audit_modules.py --write
  ```

- When changing a covered `reversi-core` file, update the matching Lean model and rerun `python3 verification/lean/check.py` (and `check_endgame_mir.py` for endgame/search changes).
