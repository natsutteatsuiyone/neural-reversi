# GGS match play

This suite checks when the CLI may send `tell /os play` (square or PASS) or `tell /os resign` in response to a move-search completion. It follows one ordinary game or one Synchro child by its full ID, from admission through end and reuse of the ID. The event loop serializes server events and worker completions. A stopped worker may still report its result. [Session handlers](../../../crates/cli/src/ggs/session.rs) · [Event loop and worker callbacks](../../../crates/cli/src/ggs.rs)

| Property | Checked behavior |
| --- | --- |
| `StartOnEligibleSnapshot` | A snapshot starts exactly one new search when it is our turn in a live game and the position needs a search. A forced pass still needs a search. A terminal position starts none, even before the end notification. A repeated snapshot preserves the current search or suppresses a play already sent for that turn. A failed search suppresses further starts until the game ends. |
| `WorkerOnCurrentBoard` | An active move search belongs to the latest accepted own-turn board. A changed board or an opponent turn retires the old search. |
| `CurrentResultOnly` | A delayed success or failure for a retired search cannot issue a play or resignation, including after reuse of the game ID. |
| `CurrentResultDelivered` | A current worker's square, pass, or failure issues the corresponding play, PASS, or resignation command. |

**Why a retired result stays retired.** The session stores at most one move worker per game ID. Starting a search allocates a fresh session-wide search ID and the adapter captures both IDs in its callback. A changed position, an opponent turn, or the end of the game removes the old worker from the slot. For either success or failure, a retired ID is discarded first. Otherwise `take_current_search` consumes the slot only if both IDs match. Each later start installs a fresh ID, including starts for a reused game ID. By induction over subsequent events, the retired worker can never reclaim the slot. This argument assumes the session's `u64` ID counter does not wrap.

TLC explores arbitrary event ordering over two nonterminal board identities, one terminal board, and at most three search starts. Completions may arrive in any order. The model keeps each outstanding callback deliverable after retirement, child end, parent end, and readmission. An independent observer tracks the last playable own-turn board, its play or resignation, and the search ID authorized by that event history. The properties compare the handler's actual decisions with that observer. Mutating the handler leaves the observer intact. [Model](GgsPlay.tla) · [Bounds and properties](GgsPlay.cfg) · [Mutants](check.py)

**Protocol boundaries.** Turn ownership comes from the color resolved for this particular game. A supported but unreadable state or a server error can clear the duplicate-play marker while a move search remains current. A new accepted position also clears the marker, so an undo can make the same board searchable again. End means the session processed the notification. A Synchro child end leaves a tombstone until the parent ends. Admission, decoding, sibling interactions, ponder scheduling, network delivery, and board legality are outside this projection. A resignation here means the CLI issued the command. On the reference server, resigning either Synchro child resigns the match.

**Terminal update before match end.** The reference server's `Game::play` prepares a final board update and `Match::play` sends it before deleting a finished ordinary match. The update still names a side to move. The CLI displays the board and waits for the official result when neither side has a legal move. The model takes terminality as an input. The `search_terminal_board` mutant reproduces the former decision to start a move search, which could send PASS before the end notification arrived.

Run the bounded checks and the corresponding Rust tests from the repository root.

```sh
python verification/tla/check.py --suite ggs-play --all
cargo test --release -p cli ggs::
```
