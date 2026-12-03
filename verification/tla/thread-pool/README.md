# ThreadPool lifecycle and shutdown model (TLA+)

Bounded PlusCal/TLA+ model of pool startup, Lazy SMP and ABDADA helper jobs, condvar sleep/wakeup, and shutdown when the last pool reference is dropped.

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
| `C_WaitReady`, `ready`, `poolReady` | `ThreadPool::init`, `wait_for_threads_ready`, `all_threads_ready` ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs)), `Thread::idle_loop` ready store ([`thread.rs`](../../../crates/reversi-core/src/search/threading/thread.rs)) |
| `C_Loop` / `C_AfterSend`, `msgQueue`, `thinking`, `resultReady` | `ThreadPool::start_thinking`, `Message::{StartThinking, Exit}` ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs)), `Search::execute_search` ([`search.rs`](../../../crates/reversi-core/src/search.rs)) |
| `M_Dispatch` through `M_WaitNext`, `helperJob`, `searching` | `ThreadPool::start_helpers` and `stop_helpers` book each worker, request cancellation and wait for each job to return ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs)). |
| `M_Handoff`, `phase` | Midgame helpers drain before `solve_root` starts the endgame workers ([`midgame.rs`](../../../crates/reversi-core/src/search/midgame.rs), [`abdada.rs`](../../../crates/reversi-core/src/search/endgame/abdada.rs)). |
| `W_RunHelper` through `W_DropJob` | `idle_loop` takes the booked job, `FinishJob::drop` clears `searching` and the worker releases the closure ([`thread.rs`](../../../crates/reversi-core/src/search/threading/thread.rs)). |
| `W_SleepCheck` / `W_Wait`, `sleeping` | `Thread::idle_loop` condvar wait, `Thread::notify_one` ([`thread.rs`](../../../crates/reversi-core/src/search/threading/thread.rs)), `ThreadPool::notify_all` ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs)) |
| `RunExit` (`EX_Enter`..`EX_Done`), `joining` | `Drop for ThreadPool` -> `ThreadPool::exit` with the `handle.thread().id() != current` self-join guard ([`pool.rs`](../../../crates/reversi-core/src/search/threading/pool.rs)) |

The caller can dispatch up to `MaxSearches` searches. A job can hold a pool reference until the worker releases it. This exercises the self-join guard when the caller, main thread or a worker releases the last reference.

## Checked properties

### Safety invariants

- `TypeOK`: all state variables stay within their declared domains (including `Len(msgQueue) <= 2`).
- `ReadyBeforeSearch`: once `poolReady` holds or any search has been dispatched, every thread `0..N-1` has signaled `ready[t] = TRUE`.
- `JobsMatchPhase` checks that every booked or running job belongs to the current search phase and that a running worker has no second booking.
- `FailedWorkersIdle` checks that a panic clears the worker assignment and that subsequent searches skip that worker.
- `NoExitWhileRefHeld`: `ThreadPool::exit` never starts while any `Arc<ThreadPool>` reference is held (`exiting => RefCount = 0`).
- `NoUseAfterExit` checks that thinking has stopped and every worker is idle when shutdown starts.
- `NoSelfJoin`: no pool thread attempts to `join()` itself (`\A t \in Threads : joining[t] # t`).

### Liveness and deadlock

- Deadlock freedom (`check_deadlock=True`): all processes terminate without hanging on condvar waits, channel receives, or thread joins.
- `EventuallyExits == <>AllExited`: under weak fairness (`fair process`), every pool thread eventually reaches `exited[t] = TRUE`.

## Mutants

| Mutant | Simulated regression | Expected catch |
| --- | --- | --- |
| `panic_keeps_searching` | A panicking job returns without clearing its assignment | `FailedWorkersIdle` |
| `rebook_failed_worker` | A later search books a worker whose thread unwound | `FailedWorkersIdle` |
| `skip_wait_ready` | Omits `wait_for_threads_ready` | `ReadyBeforeSearch` |
| `skip_drain_before_endgame` | Starts endgame booking while a midgame helper is still booked or running | `JobsMatchPhase` |
| `exit_before_zero_refs` | Caller calls `exit()` with `RefCount > 0` | `NoExitWhileRefHeld` |
| `drop_pool_before_clear_thinking` | Main drops `pool` before clearing `thinking` | `NoUseAfterExit` |
| `drop_last_ref_self_join` | Omits the `j # self` self-join guard in `RunExit` | `NoSelfJoin` |
| `exit_skips_notify` | Skips `notify_all()` in `RunExit` (sleeping worker lost wakeup) | `Deadlock` |
| `exit_skips_main_msg` | Skips `Message::Exit` send in `RunExit` (main stuck in `recv`) | `Deadlock` |
| `worker_ignores_exit_flag` | Worker omits outer `!exit` check in `idle_loop` | `Temporal` (`EventuallyExits`) |

## Scope and assumptions

- **Memory ordering**: PlusCal steps are sequentially consistent and do not model weak-memory reorderings.
- The model covers normal returns, cancellation and helper panic unwinding. It abstracts the search inside each job. The [root-epoch suite](../abdada-root/AbdadaRoot.tla) covers endgame result publication and counter snapshots. The [stop-abort suite](../stop-abort/README.md) covers abort generations and timer threads.
