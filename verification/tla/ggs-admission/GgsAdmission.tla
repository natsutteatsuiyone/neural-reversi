--------------------------- MODULE GgsAdmission ---------------------------
EXTENDS Naturals, FiniteSets
CONSTANTS Limit, Mutant
Parents == {"regular", "synchro"}
Children == {"left", "right"}
Boards == {"regular"} \cup Children
Parent(b) == IF b \in Children THEN "synchro" ELSE b
Under(p, ids) == {id \in ids : Parent(id) = p}
ParentIds(ids) == {Parent(id) : id \in ids}

\* Each request key represents a distinct supported opponent/variant pair.
\* Match IDs and request IDs are separate namespaces even for the same key.
VARIABLES players, started, active, refresh, knownPlayer, ignored,
          pending, withdrawn, pendingEnds, activeEnds,
          admitted, waiting, leases, observedEnds, refused, viewers, actual, expected
vars == <<players, started, active, refresh, knownPlayer, ignored,
          pending, withdrawn, pendingEnds, activeEnds,
          admitted, waiting, leases, observedEnds, refused, viewers, actual, expected>>
Quiet == /\ actual' = "none" /\ expected' = "none"
Used(a, r) == Cardinality(a) +
              Cardinality({id \in r : Mutant = "charge_active_refresh" \/ Parent(id) \notin a})
Occupied == admitted \cup waiting

Init ==
    /\ players \in SUBSET Parents /\ started = {}
    /\ active = {} /\ refresh = {} /\ knownPlayer = {} /\ ignored = {}
    /\ pending = {} /\ withdrawn = {} /\ pendingEnds = {} /\ activeEnds = {}
    /\ admitted = {} /\ waiting = {} /\ leases = {} /\ observedEnds = {} /\ refused = {} /\ viewers = {}
    /\ actual = "none" /\ expected = "none"

Offer(k) ==
    LET before == IF k \in withdrawn THEN pending \ {k} ELSE pending
        oldLeases == IF k \in withdrawn THEN leases \ {k} ELSE leases
        room == Used(active, refresh) +
                (IF Mutant = "ignore_pending_offers" THEN 0 ELSE Cardinality(before)) < Limit
        grant == k \notin before /\ room
        shouldGrant == k \notin oldLeases /\ Cardinality(Occupied) + Cardinality(oldLeases) < Limit
    IN /\ pending' = IF grant THEN before \cup {k} ELSE before
       /\ leases' = IF shouldGrant THEN oldLeases \cup {k} ELSE oldLeases
       /\ withdrawn' = withdrawn \ {k}
       /\ actual' = IF k \in before THEN "none" ELSE IF grant THEN "accept" ELSE "decline"
       /\ expected' = IF k \in oldLeases THEN "none" ELSE IF shouldGrant THEN "accept" ELSE "decline"
       /\ UNCHANGED <<players, started, active, refresh, knownPlayer, ignored, pendingEnds,
                      activeEnds, waiting, observedEnds, refused, viewers, admitted>>

Withdraw(k) ==
    /\ k \in pending /\ withdrawn' = withdrawn \cup {k}
    /\ pending' = IF Mutant = "release_on_withdrawal" THEN pending \ {k} ELSE pending
    /\ Quiet /\ UNCHANGED <<players, started, active, refresh, knownPlayer, ignored, leases,
                            pendingEnds, activeEnds, waiting, observedEnds, refused, viewers, admitted>>

Release(k, cause) ==
    /\ (cause = "grace_expired" => k \in withdrawn)
    /\ k \in pending /\ pending' = pending \ {k} /\ leases' = leases \ {k}
    /\ withdrawn' = withdrawn \ {k} /\ Quiet
    /\ UNCHANGED <<players, started, active, refresh, knownPlayer, ignored, pendingEnds,
                   activeEnds, waiting, observedEnds, refused, viewers, admitted>>

Compact(b, identified) ==
    LET p == Parent(b)
        key == IF Mutant = "reserve_per_child" THEN b ELSE p
    IN /\ p \notin ignored
       /\ (identified => p \in players)
       /\ started' = started \cup {p}
       /\ refresh' = refresh \cup {key} /\ waiting' = waiting \cup {p}
       /\ knownPlayer' = IF identified THEN knownPlayer \cup {p} ELSE knownPlayer
       /\ actual' = IF key \in refresh THEN "none" ELSE "moves"
       /\ expected' = IF p \in waiting THEN "none" ELSE "moves"
       /\ UNCHANGED <<players, active, ignored, pending, withdrawn, leases,
                      pendingEnds, activeEnds, observedEnds, refused, viewers, admitted>>

\* Admission checks remove this parent's own resync reservation first. Offers
\* for unrelated opponents/variants remain reserved but cannot displace a match.
Admit(p, fromCreate, wantsPlay) ==
    LET hadResync == Under(p, refresh) # {}
        remaining == refresh \ Under(p, refresh)
        consume == p \notin active /\ (fromCreate \/ ~hadResync)
        before == IF consume THEN pending \ {p} ELSE pending
        allowed == p \in active \/ Used(active, remaining) +
                   (IF Mutant = "charge_pending_on_create" THEN Cardinality(before) ELSE 0) < Limit
        shouldAllow == p \in admitted \/ Cardinality(Occupied \ {p}) < Limit
        admit == allowed /\ p \in players
        ended == IF p \in active THEN activeEnds
                 ELSE IF fromCreate \/ Mutant = "lose_child_end_on_recovery" THEN {}
                 ELSE pendingEnds
    IN /\ active' = IF admit /\ Mutant # "drop_admission" THEN active \cup {p} ELSE active
       /\ admitted' = IF shouldAllow THEN admitted \cup {p} ELSE admitted
       /\ refresh' = remaining /\ waiting' = waiting \ {p} /\ knownPlayer' = knownPlayer \ {p}
       /\ pending' = before /\ withdrawn' = withdrawn \cap before
       /\ leases' = IF p \notin admitted /\ (fromCreate \/ p \notin waiting) THEN leases \ {p} ELSE leases
       /\ activeEnds' = IF admit /\ p = "synchro" THEN ended ELSE activeEnds
       /\ pendingEnds' = IF p = "synchro" THEN {} ELSE pendingEnds
       /\ actual' = IF ~allowed THEN "resign" ELSE IF wantsPlay \in Boards /\ wantsPlay \notin ended
                    THEN "eligible" ELSE "none"
       /\ expected' = IF ~shouldAllow THEN "resign" ELSE IF wantsPlay \in Boards /\ wantsPlay \notin observedEnds
                      THEN "eligible" ELSE "none"
       /\ refused' = IF shouldAllow THEN refused ELSE refused \cup {p}
       /\ ignored' = IF ~allowed /\ Mutant # "forget_rejection" THEN ignored \cup {p} ELSE ignored
       /\ started' = started \cup {p} /\ UNCHANGED <<players, observedEnds, viewers>>

Create(p) ==
    \* +match starts an incarnation. On reconnect GGS sends joins without +match.
    /\ p \in players /\ (p \notin started \/ p \in admitted)
    /\ Admit(p, TRUE, "")

Board(b, hasColor) ==
    LET p == Parent(b)
    IN /\ p \in players /\ p \notin ignored
       /\ hasColor \/ p \in admitted \/ p \in knownPlayer \/ (p \notin started /\ p \in leases)
       /\ Admit(p, FALSE, IF hasColor THEN b ELSE "")

Spectate(p) ==
    /\ p \notin players /\ started' = started \cup {p}
    /\ viewers' = viewers \cup {p}
    /\ ignored' = IF Mutant = "forget_spectator" THEN ignored ELSE ignored \cup {p}
    /\ refresh' = refresh \ Under(p, refresh) /\ waiting' = waiting \ {p}
    /\ knownPlayer' = knownPlayer \ {p}
    /\ pendingEnds' = IF p = "synchro" THEN {} ELSE pendingEnds
    /\ Quiet /\ UNCHANGED <<players, active, pending, withdrawn, activeEnds, leases, observedEnds, refused, admitted>>

IgnoredSnapshot(b) ==
    LET p == Parent(b)
    IN /\ p \in ignored \/ (p \in waiting /\ p \notin knownPlayer /\ p \notin active)
       /\ Quiet
       /\ UNCHANGED <<players, started, active, refresh, knownPlayer, ignored, pending,
                      withdrawn, pendingEnds, activeEnds, waiting, leases, observedEnds, refused, viewers, admitted>>

EndChild(b) ==
    /\ b \in Children /\ "synchro" \in Occupied
    /\ pendingEnds' = IF "synchro" \notin active THEN pendingEnds \cup {b} ELSE pendingEnds
    /\ activeEnds' = IF "synchro" \in active THEN activeEnds \cup {b} ELSE activeEnds
    /\ observedEnds' = observedEnds \cup {b}
    /\ Quiet /\ UNCHANGED <<players, started, active, refresh, knownPlayer, ignored,
                            pending, withdrawn, waiting, leases, refused, viewers, admitted>>

EndParent(p) ==
    /\ p \in started /\ started' = started \ {p} /\ active' = active \ {p}
    /\ admitted' = admitted \ {p}
    /\ refresh' = refresh \ Under(p, refresh) /\ waiting' = waiting \ {p}
    /\ knownPlayer' = knownPlayer \ {p} /\ ignored' = ignored \ {p}
    /\ pendingEnds' = IF p = "synchro" THEN {} ELSE pendingEnds
    /\ activeEnds' = IF p = "synchro" THEN {} ELSE activeEnds
    /\ refused' = refused \ {p} /\ viewers' = viewers \ {p}
    /\ players' \in {players \ {p}, players \cup {p}}
    /\ observedEnds' = IF p = "synchro" THEN {} ELSE observedEnds
    /\ Quiet /\ UNCHANGED <<pending, withdrawn, leases>>

Next ==
    \/ \E p \in Parents : Offer(p) \/ Withdraw(p) \/ Create(p) \/ Spectate(p) \/ EndParent(p) \/
                      (\E cause \in {"error", "grace_expired"} : Release(p, cause))
    \/ \E b \in Boards : IgnoredSnapshot(b) \/ EndChild(b) \/
                         (\E flag \in BOOLEAN : Compact(b, flag) \/ Board(b, flag))
Spec == Init /\ [][Next]_vars

IgnoredParentsStayInactive == (refused \cup viewers) \cap (active \cup ParentIds(refresh)) = {}
AdmittedParents == active = admitted
OneReservationPerParent == Used(active, refresh) = Cardinality(active \cup waiting)
RequestReservations == pending = leases
AdmissionDecision == actual = expected
EndedChildStaysClosed == "synchro" \in active => observedEnds \subseteq activeEnds
ActiveWithinLimit == Cardinality(active) <= Limit
=============================================================================
