# GGS Synchro child games

A Synchro match has a parent ID such as `.5` and two playable game IDs, `.5.0` and `.5.1`. Two distinct players exchange colors between the games. The client learns its color from a snapshot for each child. A snapshot without a color can use a previously reported color for that same child. [Session implementation](../../../crates/cli/src/ggs/session.rs)

The model checks which child may start a search and which child a completed search may address. Two workers can be outstanding and their callbacks can arrive in either order. After a child end, the surviving child's current worker can still issue its command. After a parent end, delayed callbacks for both children must be discarded. A resignation in this model denotes the command sent by the client. The reference server applies a resignation to the entire match even when the command names a child. [Model](GgsSynchro.tla) · [TLC configuration](GgsSynchro.cfg)

| Invariant | What TLC checks |
| --- | --- |
| `ColorFromOwnReport` | A child has a known color exactly when the client has received a color report for it. The cached color matches its assignment. |
| `StartOnReportedChild` | Search starts agree with the color reports and turns observed for each child. |
| `WorkersMatchLiveTurns` | The active worker slots match the children still authorized to complete a search, including immediately after either kind of end notification. |
| `DeliverToCurrentChild` | Each authorized callback produces the expected command for its original child. Other callbacks produce no command. |

The mutants exercise shared color state, serializing the two starts, routing errors, and incorrect cleanup after an end notification. [Mutants](check.py)

The scope is one admitted two-player match, one nonterminal position per child, and at most one move search per child. Either color assignment is possible. The [single-game model](../ggs-play/README.md) covers board replacement, terminal positions and game ID reuse. Both models consume parsed events. Wire decoding, engine scheduling, and delivery guarantees are outside these checks.

## Replay through the release CLI

A loopback replay gave `.5.0` (Black) a board filled with black discs except for an empty A1 and a white B1. The other child, `.5.1` (White), received a board filled with white discs except for a black G8 and an empty H8. Each child had one legal move. Both snapshots and the optional end notification were delivered before the same `READY` boundary. This makes the CLI process the end notification before it handles either worker completion.

| End notification | Observed `tell /os play` targets and squares | Worker results discarded |
| --- | --- | --- |
| None | `.5.0 a1`, `.5.1 h8` | None |
| `end .5.0` | `.5.1 h8` | `.5.0` |
| `end .5.1` | `.5.0 a1` | `.5.1` |
| `- match .5` | None | `.5.0`, `.5.1` |

Run the formal checks and the Rust session tests from the repository root.

```sh
python verification/tla/check.py --suite ggs-synchro --all
cargo test --release -p cli ggs::session::tests::
```
