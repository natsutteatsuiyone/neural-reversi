# GGS move searches and pondering

With `--ponder`, the CLI can use the shared search pool while opponents are thinking. Before starting a move search on any board, the session emits a stop for every registered ponder. It starts new ponders once all live boards are confirmed to be on the opponent's turn, all move workers have reported back (including retired workers), and all resync requests prompted by unreadable boards have been resolved. [Session](../../../crates/cli/src/ggs/session.rs) · [Action dispatch](../../../crates/cli/src/ggs.rs)

| Event | What the model checks |
| --- | --- |
| A match is admitted or an unreadable board requires resync | Pondering stops. An unreadable Synchro board that requires resync invalidates both cached child boards. A verbose reply for one child cannot confirm the other. |
| A board becomes ours to move | All ponder stops precede the move-search start in the action list. The game's next opponent turn needs confirmation even after the client sends its move. |
| A search fails, a retired worker returns, or an unrelated resync ends | The same event schedules eligible ponders. A remaining worker, pending resync, or unconfirmed live board still blocks new starts. |
| Both Synchro children are waiting | After a local move in one child, the sibling is the preferred board until the next local move in that match. Playing in a different match preserves that choice. With no local move history, both confirmed boards are eligible. |

TLC explores two ordinary games, or one Synchro pair alongside an ordinary game. An additional unidentified match can enter and leave resync. Each game can have one current move worker and one outstanding retired callback. A separate observer derives eligible boards from board events and sent moves. The model checks both the eligibility of each newly emitted start and the presence of a ponder registration for each eligible board. A terminal snapshot blocks new starts until the game's end, and can leave a previously registered ponder on another board in place. [Model](GgsPonder.tla) · [Invariants](GgsPonder.cfg) · [Mutants](check.py)

The model treats a queued, running or naturally finished ponder as one session registration. The action-order check ends at dispatch. Thread-pool acquisition, time for a stopped worker to exit, clock accuracy, and server delivery are outside its scope. The [play model](../ggs-play/README.md) checks worker IDs and delayed results. The [admission model](../ggs-admission/README.md) checks how unresolved matches are admitted or rejected.

The session also requests a board refresh after a server error. That path leaves the set of pending resync requests unchanged and is outside this model. After a child search fails, the session excludes that child from ponder scheduling. The reference server applies its resignation to the whole Synchro match. The session processes the sibling's end when the server reports it.

## Regressions

A loopback peer gave the release CLI a confirmed opponent turn on `.5`, sent an unreadable update for an unrelated `.6`, then announced the end of `.6`. The client requested `moves .6`. Before the fix it logged one ponder start on `.5`. After the fix it logged a second start immediately after processing the end. Session tests also exercise spectator and capacity resolution, failure of a move search on a second board, and a regular game's move while a Synchro pair waits.

The Rust regression test for unsupported variants checks a separate path. Rejecting a match before admission preserves ponders on other boards. Late snapshots for either Synchro child are ignored until the parent ends.

```sh
python verification/tla/check.py --suite ggs-ponder --all
cargo test --release -p cli --bin cli ponder
```
