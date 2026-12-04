# GGS match admission and reconnect

The CLI reserves capacity when it accepts a direct offer or asks for a missing board. A Synchro match occupies one slot for its parent, including while either child is awaiting a verbose board. A refresh of an already active match also uses its existing slot. When the player role is confirmed, the parent can move from unresolved to active without competing for its own reservation. [Rust session](../../../crates/cli/src/ggs/session.rs) · [TLA+ model](GgsAdmission.tla)

| Event | Expected behavior |
| --- | --- |
| Direct offer | Count both pending requests and occupied match slots. A repeated offer with the same live request ID produces no second acceptance. |
| Request withdrawal | Hold the reservation through the grace period so a late match creation can consume it. A correlated request error, expiry or reuse of a withdrawn request ID releases the old reservation. |
| Authoritative creation or player recovery | Count other active or unresolved parents. Unrelated pending offers cannot displace a match the server already started. A verbose spectator state releases its provisional slot. |
| Child end during resync | Carry the observed child end into the recovered Synchro parent. The surviving child remains eligible. |
| Rejected admission | After sending a capacity resignation, exclude that parent and both children from recovery. A delayed snapshot cannot start a search or reserve another slot. The parent's end releases its ID for reuse. |

TLC explores one ordinary parent and one Synchro parent with two children, with capacities of one and two. It compares the actual active parents and reservations with a separate history of admissions, pending offers, observed child ends and refusals. The bound applies to **active matches**. Several unclassified reconnects can arrive together, and an existing match can take priority over an unrelated pending offer, so the combined reservation count can exceed the configured capacity. [Configuration](GgsAdmission.cfg) · [Mutants and second capacity](check.py)

## Protocol assumptions

The reference server creates a match before withdrawing the accepted request. The reverse order within the withdrawal grace period is also modeled. A new match announces itself with `+ match`. Rejoining an existing match and `/os moves` send board snapshots. They do not announce a new match between a child end and its board replay. The model begins a new use of a parent ID after the previous parent's end.

The model uses two supported direct requests with distinct opponent/variant pairs. Expiry represents the next cleanup after the grace period. Each parent has a fixed variant, and a compact Synchro board carries a child ID. Learning the variant of an unresolved parent, correlating ambiguous requests, outgoing/global offers, and elapsed wall time are outside this model. The model checks admission for an explicitly colored own-turn board. Per-game color caching and actual search dispatch are covered by the [play](../ggs-play/README.md) and [Synchro](../ggs-synchro/README.md) models.

The child-end guarantee starts when the session observes the end for an active or unresolved parent. A fresh client can miss a child timeout while disconnected. A verbose reconnect snapshot gives the clocks and board, and a timed-out board can still have legal moves. It cannot establish the missing end from board legality alone.

## Reproduced regression

With `--max-games 1`, a loopback peer sent compact states for `.5.0` and `.6`, an end for `.5.0`, and a verbose state for `.5.1`. The client resigned `.5.1` because the unresolved `.6` occupied the slot. The peer then identified `.6` as a spectator game, replayed `.5.0` on our turn, and offered another game. Before the fix the release CLI declined the offer and played on `.5.0`. After the fix it accepted the offer and sent no move for the rejected match.

```sh
python verification/tla/check.py --suite ggs-admission --all
cargo test --release -p cli ggs::session::tests::
```
