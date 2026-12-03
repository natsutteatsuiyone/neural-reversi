# Quint -> TLC -> Lean witness replay suite

Bounded Quint models compiled to TLA+ (via Apalache `0.62.4`), model-checked with TLC, and replayed through the Lean 4 interleaving proofs under [`verification/lean/`](../../lean/README.md).
Each driver verifies the unmodified model's safety invariant in TLC and extracts positive and negative (mutant) JSON witnesses that the corresponding `Replay*.lean` script accepts or rejects in Lean.

## Run

Run from the repository root with Java 21 or later, Node.js, and the repository's Rust and Lean toolchains on `PATH`:

```bash
npm exec --yes --package=@informalsystems/quint@0.34.0 -- python3 verification/tla/lean-witnesses/check.py
npm exec --yes --package=@informalsystems/quint@0.34.0 -- python3 verification/tla/lean-witnesses/check.py --suite cut-boundary --suite tt-readback
```

Individual drivers can also be invoked directly (`check_<name>.py`).
Shared compilation, TLC witness extraction, and Lean replay helpers live in [`../quint_tlc.py`](../quint_tlc.py); generated TLA+, TLC logs, and JSON witnesses are written under `target/tla/<group>/`.

## Suites

| Suite (`--suite`) | Quint model | Lean replay | Focus and mutants |
| --- | --- | --- | --- |
| `tt-readback` | [`TTReadback.qnt`](TTReadback.qnt) | [`ReplayTTReadback.lean`](ReplayTTReadback.lean) | Candidate write identities for a relaxed TT payload load across concurrent writes with duplicate values; rejects latest-write-only rules and missing same-worker upper bounds. |
| `cut-boundary` | [`CutBoundary.qnt`](CutBoundary.qnt) | [`ReplayCutBoundary.lean`](ReplayCutBoundary.lean) | Key-mismatch SeqLock cut closure (HB-only vs RF+HB closure) and complete writer publication before handoff; rejects `hbOnlyCut` and `undrainedHandoff`. |
