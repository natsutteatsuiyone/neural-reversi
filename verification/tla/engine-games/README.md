# Engine game admission and callback locking

[EngineGames.tla](EngineGames.tla) models [Engine::start, Engine::resize_tt, and Engine::reset](../../../crates/reversi-core/src/engine/games.rs).
TLC interleaves two move searches, one resize, and one reset on game 1
with a move search on game 2 of the same engine. Each search holds its game's
place and the engine's turn until after the final callback and any move recording.
A resize waits for its game's place and replaces the table under the record lock.
A reset takes its game's place, waits for the engine's turn, then locks the
record. A callback on game 2 can still read game 1 while the reset waits.

The request locks the record separately to decide whether to split the table,
prepare the search, publish the search state, and optionally record the move.
It releases the lock before `begin`, before running the search, and before the
final progress callback. The model includes a same-game query in `begin`,
one during a representative iteration, and one in the final callback.
The iteration callback on game 2 also queries game 1. Each query represents
`timed_out` or `tt_usage_rate` on an open game and needs that game's record
lock. The model treats the read of game 1 by game 2 as one atomic step
that waits for the lock to become free.

The snapshot counts table replacements at the split decision. A resize
replaces the table. A reset clears it in place. The model checks that the
decision remains valid through the search, that searches and resets keep
their place and turn, and that each actor releases its resources before
completion. The terminal self-loop requires all five
actors to finish, so a blocked callback cannot count as completion.

| [Mutant](check.py) | Expected failure |
| --- | --- |
| `hold_lock_in_begin` | TLC reaches a deadlock when the callback tries to acquire its own record lock. |
| `hold_lock_in_iteration` | The iteration query deadlocks on the lock held since search preparation. |
| `hold_lock_in_final` | The final query deadlocks on the lock held since publication. |
| `reset_locks_before_turn` | The reset holds game 1's lock while it waits for the turn. Game 2 holds the turn while its callback waits for game 1's lock. |
| `resize_skips_line` | `TableStable` detects a replacement between the split decision and search. |
| `release_line_before_begin` | `KeepsPlace` detects a lost game reservation. |
| `release_turn_before_begin` | `KeepsTurn` detects a lost engine turn. |

The model starts with accepted requests and open games. It assumes mutex
critical sections and terminating search bodies. It excludes cancellation,
closing a game during a query, arbitrary callback code, scheduling fairness,
table contents, and the values returned by queries.
[Lean and the Rust harness](../../lean/README.md#connection-to-the-source)
cover admission and check the guard lifetimes at selected points in the source.

Run the clean model and all mutants from the repository root.

```sh
python3 verification/tla/check.py --suite engine-games --all
```
