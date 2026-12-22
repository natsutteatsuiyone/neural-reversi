# ThreadPool lifecycle and shutdown model (TLA+)

Bounded PlusCal/TLA+ model of pool dispatch, `thinking` pre-wake, Lazy SMP and ABDADA helper jobs, `WorkerSlot` condvar sleep/wakeup, and shutdown when the last pool reference is dropped.

See [`../README.md`](../README.md) for prerequisites, shared runner behavior, CI coverage, and `trace.py`.

## Run

```bash
python3 verification/tla/thread-pool/check.py            # default bounds (N=3, MaxSearches=2)
python3 verification/tla/thread-pool/check.py --deep     # 3 alternating searches (N=3, MaxSearches=3)
python3 verification/tla/thread-pool/check.py --mutants  # verify every mutant fails its target property
python3 verification/tla/thread-pool/check.py --all      # clean + deep + all mutants
```

## Model overview

| Model element (`ThreadPool.tla`) | Rust implementation |
| --- | --- |
| `C_Loop` / `C_AfterSend`, `msgQueue`, `result` | `ThreadPool::start_thinking`, `Message::{StartThinking, Exit}` ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs)), `Search::run_in_turn` ([`search.rs`](../../../crates/reversi-core/src/search.rs)) |
| `M_Recv` / `M_Wake`, `thinking` | `Thread::main_thread_loop` sets `pool.thinking` and calls `ThreadPool::wake_workers` before `search_root`, clearing it before dropping `pool` ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs), [`thread.rs`](../../../crates/reversi-core/src/search/threading/thread.rs)). |
| `M_Dispatch` through `M_WaitNext`, `helperJob`, `searching` | `ThreadPool::start_helpers` and `stop_helpers` book each worker under `Thread::worker`, notify `worker_wake`, request cancellation, and wait on `worker_done` ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs), [`thread.rs`](../../../crates/reversi-core/src/search/threading/thread.rs)). |
| `M_Handoff`, `phase` | Midgame helpers drain before `solve_root` starts the endgame workers ([`midgame.rs`](../../../crates/reversi-core/src/search/midgame.rs), [`workers.rs`](../../../crates/reversi-core/src/search/endgame/workers.rs)). |
| `W_Loop` / `W_TakeJob` / `W_SleepCheck` / `W_Wait` | `Thread::idle_loop` reads the fast-path flags, locks the slot to take work, and checks the sleep predicate when waiting on `worker_wake` ([`thread.rs`](../../../crates/reversi-core/src/search/threading/thread.rs)). |
| `W_RunHelper` through `W_DropJob` | `idle_loop` takes the booked job, `FinishJob::drop` clears `slot.running` and notifies `worker_done`, and the worker releases the closure ([`thread.rs`](../../../crates/reversi-core/src/search/threading/thread.rs)). |
| `RunExit` (`EX_Enter`..`EX_Done`), `joining` | `Drop for ThreadPool` -> `ThreadPool::exit` with `signal_exit` and the `handle.thread().id() != current` self-join guard ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs)) |

The caller can dispatch up to `MaxSearches` searches. Workers may enter `idle_loop` before or after the first booking or shutdown without a startup barrier. A job can hold a pool reference until the worker releases it, exercising the self-join guard when the caller, main thread, or a worker releases the last reference.

## Checked properties

### Safety invariants

- `TypeOK`: all state variables stay within their declared domains (including `Len(msgQueue) <= 2`).
- `WorkersAwakeDuringSearch`: once `wake_workers` finishes and a search phase begins, `thinking` stays `TRUE` and no worker sleeps until the search finishes.
- `JobsMatchPhase` checks that every booked or running job belongs to the current search phase and that a running worker has no second booking.
- `JobFlagMatchesSlot` checks that booking and both paths for taking a job keep the fast-path flag in sync with the slot at mutex boundaries.
- `FailedWorkersIdle` checks that a panic clears the worker assignment and that subsequent searches skip that worker.
- `MainLivesUntilShutdown` checks that the main thread stays alive after returning either a search result or a panic payload.
- `NoExitWhileRefHeld`: `ThreadPool::exit` never starts while any `Arc<ThreadPool>` reference is held (`exiting => RefCount = 0`).
- `NoUseAfterExit` checks that `thinking` is cleared and neither the main thread nor any worker is searching or booked when shutdown starts.
- `NoSelfJoin`: no pool thread attempts to `join()` itself (`\A t \in Threads : joining[t] # t`).

### Liveness and deadlock

- Deadlock freedom (`check_deadlock=True`): all processes terminate without hanging on condvar waits, channel receives, or thread joins.
- `EventuallyExits == <>AllExited`: under weak fairness (`fair process`), every pool thread eventually reaches `exited[t] = TRUE`.

## Mutants

| Mutant | Simulated regression | Expected catch |
| --- | --- | --- |
| `panic_keeps_searching` | A panicking job returns without clearing `slot.running` | `FailedWorkersIdle` |
| `panic_exits_main` | The main thread exits after reporting a panic | `MainLivesUntilShutdown` |
| `rebook_failed_worker` | A later search books a worker whose thread unwound | `FailedWorkersIdle` |
| `book_skips_fast_flag` | A worker spinning during search cannot see a booking because the main thread omits the `has_job` store | `JobFlagMatchesSlot` |
| `start_skips_wake` | `main_thread_loop` skips `wake_workers()` on `StartThinking` | `WorkersAwakeDuringSearch` |
| `sleep_ignores_thinking` | `idle_loop` omits the `!thinking` check under `Thread::worker` before waiting | `WorkersAwakeDuringSearch` |
| `skip_drain_before_endgame` | Starts endgame booking while a midgame helper is still booked or running | `JobsMatchPhase` |
| `exit_before_zero_refs` | Caller calls `exit()` with `RefCount > 0` | `NoExitWhileRefHeld` |
| `drop_pool_before_finish_search` | Main drops `pool` before finishing the root search | `NoUseAfterExit` |
| `drop_pool_before_clear_thinking` | Main drops `pool` before clearing `thinking` | `NoUseAfterExit` |
| `drop_last_ref_self_join` | Omits the `j # self` self-join guard in `RunExit` | `NoSelfJoin` |
| `exit_skips_notify` | Skips `worker_wake.notify_one()` in `signal_exit` (sleeping worker lost wakeup) | `Deadlock` |
| `exit_skips_main_msg` | Skips `Message::Exit` send in `RunExit` (main stuck in `recv`) | `Deadlock` |
| `worker_ignores_exit_flag` | Worker omits `!slot.exit` check in `idle_loop` | `Temporal` (`EventuallyExits`) |

## Scope and assumptions

The root outcome is chosen after helper cleanup. This models delivery and reuse of the pool under unwinding and assumes the helper guards drain their jobs. It does not model panic payloads, a second panic during cleanup, or process aborts.

- **Memory ordering**: PlusCal steps are sequentially consistent and do not model weak-memory reorderings.
- The model covers normal returns, cancellation and helper panic unwinding. It abstracts the search inside each job. The [root-epoch suite](../abdada-root/AbdadaRoot.tla) covers endgame result publication and counter snapshots. The [stop-abort suite](../stop-abort/README.md) covers abort generations and timer threads.
