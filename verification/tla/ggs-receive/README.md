# GGS receive ordering

The CLI receives complete server lines and search completions on the same event channel. When it dequeues a nonboundary line, even a blank one, it holds automatic move-search results until it processes `READY` or `ALERT`. At the boundary it applies every parsed service message in wire order, then passes the deferred results to the session in dequeue order. A result received between chunks can be processed immediately. [Event loop](../../../crates/cli/src/ggs.rs) · [Line accumulator](../../../crates/cli/src/ggs/connection.rs) · [Message parser](../../../crates/cli/src/ggs/protocol.rs)

This order matters for a search that finishes while an update is being received. A board change or match end in the chunk can retire the search. The session must see that event before it decides whether to send the worker's move. The [single-game model](../ggs-play/README.md) checks the session's decision once it receives the event.

## What TLC checks

The model starts with two current searches. Each can complete once, in either order. Each chunk contains up to three nonboundary lines. The input alphabet distinguishes a board change that retires search A, a match end that retires search B, a blank line, and a body line. The last two hold the boundary open without changing search eligibility. The board change and end represent already-understood notifications. Parsing their payloads and handling unrelated or unknown events are outside the model. [Model](GgsReceive.tla) · [Bounds](GgsReceive.cfg)

| Invariant | What it establishes |
| --- | --- |
| `SessionCallsInOrder` | At each event, compare the calls to the session against an independent journal of input events. Until the boundary, a partial chunk releases no calls. At the boundary, each modeled notification is dispatched in wire order, then each deferred completion exactly once in dequeue order. A completion between chunks is dispatched immediately. |
| `OnlyCurrentCommands` | The accepted completions match the searches that remain eligible after all notifications in the batch. This checks both that a stale result is discarded and that a still-current result is delivered. |

The mutants cover early draining, ignoring a blank line or `ALERT`, losing or reordering messages or callbacks, and authorizing a command from the state that preceded the batch. [Mutants](check.py)

## Release CLI replay

A local TCP peer gave the CLI a position with only A1 legal, then withheld the next boundary for 800 ms. A command sent through stdin and received by the peer confirmed that the event loop continued processing input while the chunk was open. The replay checked the outbound socket for premature play or resignation and the client log for discarded results. All three cases were replayed with each boundary marker.

| Lines before the boundary | Observed automatic action after the boundary |
| --- | --- |
| Whitespace only | Play A1 once. |
| A chat message followed by a match end | Discard the A1 result and send no move. |
| A chat message followed by a board with only H8 legal | Discard the A1 result and play H8 once. |

The ordering guarantee starts when the event loop dequeues the first complete line of a chunk. A partial TCP line or a server event still waiting in the channel cannot retire a search yet. The guard applies to automatic search results. Operator commands and keepalives can still be sent while a chunk is open. A peer that never sends the boundary can leave results deferred indefinitely. The replay observes commands and discard logs; the internal order of dequeues is checked by the model.

Run the model, its mutants, and the corresponding Rust tests from the repository root.

```sh
python verification/tla/check.py --suite ggs-receive --all
cargo test --release -p cli ggs::
```
