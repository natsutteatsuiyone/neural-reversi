--------------------------- MODULE AbdadaClaims ---------------------------
EXTENDS Naturals, FiniteSets
CONSTANTS Ways, Workers, Limit, Mutant
Slots == 1..Ways
W == 1..Workers
Empty == <<0,0>>
Idle == [pc |-> "idle", tag |-> 0, fresh |-> FALSE, idx |-> 1,
         empty |-> 0, slot |-> 0, expected |-> Empty]
VARIABLES slots, worker
vars == <<slots, worker>>
Init == /\ slots = [s \in Slots |-> Empty] /\ worker = [w \in W |-> Idle]

\* One bucket; tags are after tag_of. Repeat operations to allow slot reuse.
Begin(w) ==
    /\ worker[w].pc = "idle"
    /\ \E t \in {1,2}, fresh \in BOOLEAN :
        worker' = [worker EXCEPT ![w] = [Idle EXCEPT !.pc = "scan",
                                                     !.tag = t, !.fresh = fresh]]
    /\ UNCHANGED slots

\* lookup_slot loads each way separately and remembers the first empty.
Scan(w) ==
    LET p == worker[w] IN
    /\ p.pc = "scan"
    /\ IF p.idx > Ways
       THEN worker' = [worker EXCEPT ![w] = IF p.empty = 0 THEN Idle ELSE
                [p EXCEPT !.pc = "cas", !.slot = p.empty, !.expected = Empty]]
       ELSE LET val == slots[p.idx] IN
            IF val[1] = p.tag
            THEN worker' = [worker EXCEPT ![w] =
                    IF p.fresh \/ val[2] = Limit THEN Idle ELSE
                    [p EXCEPT !.pc = "cas", !.slot = p.idx, !.expected = val]]
            ELSE worker' = [worker EXCEPT ![w].idx = @ + 1,
                         ![w].empty = IF p.empty = 0 /\ val = Empty THEN p.idx ELSE p.empty]
    /\ UNCHANGED slots

Acquire(w) ==
    LET p == worker[w] IN
    /\ p.pc = "cas"
    /\ IF slots[p.slot] = p.expected \/ Mutant = "blind_acquire"
       THEN /\ slots' = [slots EXCEPT ![p.slot] = <<p.tag, p.expected[2] + 1>>]
            /\ worker' = [worker EXCEPT ![w].pc = "owned"]
       ELSE /\ worker' = [worker EXCEPT ![w] = Idle] /\ UNCHANGED slots

\* The first release (including release inside Drop) consumes the slot
\* reference. Keep the spent handle so other workers can reuse the slot
\* before a later Drop calls release again. A direct Drop can retire the
\* spent handle immediately. Only the mutant retains the old reference.
Spent(p) ==
    IF Mutant = "retain_released"
    THEN [Idle EXCEPT !.pc = "spent", !.slot = p.slot, !.tag = p.tag]
    ELSE [Idle EXCEPT !.pc = "spent"]

ReadRelease(w) ==
    LET p == worker[w] IN
    /\ p.pc \in {"owned", "spent"}
    /\ IF p.slot = 0
       THEN worker' = [worker EXCEPT ![w] = Idle]
       ELSE LET val == slots[p.slot] IN
            IF val[1] # p.tag \/ val[2] = 0
            THEN worker' = [worker EXCEPT ![w] = Idle]
            ELSE worker' = [worker EXCEPT ![w].pc =
                                IF p.pc = "owned" THEN "release" ELSE "drop",
                                         ![w].expected = val]
    /\ UNCHANGED slots

Release(w) ==
    LET p == worker[w] IN
    /\ p.pc \in {"release", "drop"}
    /\ IF slots[p.slot] = p.expected
       THEN /\ slots' = [slots EXCEPT ![p.slot] =
                    IF p.expected[2] = 1 \/ Mutant = "clear_shared"
                    THEN Empty ELSE <<p.tag, p.expected[2] - 1>>]
            /\ worker' = [worker EXCEPT ![w] = IF p.pc = "drop" THEN Idle ELSE Spent(p)]
       ELSE /\ UNCHANGED slots
            /\ worker' = [worker EXCEPT ![w].pc =
                              IF p.pc = "drop" THEN "spent" ELSE "owned"]

Next == \E w \in W : Begin(w) \/ Scan(w) \/ Acquire(w) \/ ReadRelease(w) \/ Release(w)
Spec == Init /\ [][Next]_vars
Owners(s) == {w \in W : worker[w].pc \in {"owned","release"} /\ worker[w].slot = s}
CountsMatchGuards ==
    \A s \in Slots :
        /\ slots[s][2] = Cardinality(Owners(s))
        /\ slots[s][2] <= Limit
        /\ (Owners(s) = {}) = (slots[s] = Empty)
        /\ \A w \in Owners(s) : slots[s][1] = worker[w].tag
=============================================================================
