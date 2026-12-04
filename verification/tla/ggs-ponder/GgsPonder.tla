------------------------------ MODULE GgsPonder ------------------------------
EXTENDS FiniteSets

CONSTANT Mutant
Children == {"A", "B"}
Outside == "outside"
NoGame == "none"

\* Two normal matches or one Synchro match alongside one normal match.
\* An additional match may require resync before its player role is known.
VARIABLES synchro, live, waiting, searching, retired, pending, last, pondering,
          turn, clocked, startsAllowed, stoppedBeforeMove
vars == <<synchro, live, waiting, searching, retired, pending, last, pondering,
          turn, clocked, startsAllowed, stoppedBeforeMove>>

Games == IF synchro THEN Children \cup {"C"} ELSE {"A", "B"}
IsChild(g) == synchro /\ g \in Children
Owner(g) == IF IsChild(g) THEN "parent" ELSE g
Family(g) == IF IsChild(g) THEN Children ELSE {g}

Init ==
    /\ synchro \in BOOLEAN
    /\ live = {} /\ waiting = {} /\ searching = {} /\ retired = {}
    /\ pending = {} /\ last = NoGame /\ pondering = {}
    /\ turn = [g \in Games |-> "absent"]
    /\ clocked = Children
    /\ startsAllowed = TRUE /\ stoppedBeforeMove = TRUE

\* turn observes server events and sent moves/resignations. clocked records
\* which sibling's move the opponent may now play after a Synchro send.
\* The modeled scheduler reads only its live slots and cached waiting boards.
Expected(t, workers, oldWorkers, requests, onClock) ==
    LET open == {g \in Games : t[g] \notin {"absent", "failed"}}
    IN IF workers = {} /\ oldWorkers = {} /\ requests = {} /\
          (\A g \in open : t[g] = "opponent")
       THEN IF synchro /\ Children \subseteq open THEN (open \ Children) \cup onClock ELSE open
       ELSE {}

\* Project the action vector to StopPonder, StartSearch and StartPonder.
\* A set is one group of stops: HashMap iteration order within it is immaterial.
Dispatch(stop, move, reconsider) ==
    LET remaining == pondering \ stop
        candidates == waiting' \cap live'
        allWaiting == Cardinality(candidates) = Cardinality(live')
        schedule == reconsider /\ searching' = {} /\
                    (retired' = {} \/ Mutant = "ignore_retired") /\
                    (pending' = {} \/ Mutant = "ignore_resync") /\
                    (allWaiting \/ Mutant = "allow_partial_wait")
        skipped == IF synchro /\ Children \subseteq waiting' /\ Mutant # "ignore_sibling"
                   THEN Children \cap {last'} ELSE {}
        starts == IF schedule THEN candidates \ (remaining \cup skipped) ELSE {}
        earlyStops == IF move # NoGame /\ Mutant = "stop_after_move" THEN {} ELSE stop
    IN /\ UNCHANGED synchro
       /\ pondering' = remaining \cup starts
       /\ startsAllowed' = (starts \subseteq Expected(turn', searching', retired', pending', clocked'))
       /\ stoppedBeforeMove' = (move = NoGame \/ pondering \subseteq earlyStops)

Admit(g) ==
    /\ \A h \in Family(g) : turn[h] = "absent"
    /\ live' = live \cup Family(g)
    /\ turn' = [h \in Games |-> IF h \in Family(g) THEN "unknown" ELSE turn[h]]
    /\ pending' = pending \ {Owner(g)}
    /\ last' = IF IsChild(g) THEN NoGame ELSE last
    /\ clocked' = IF IsChild(g) THEN Children ELSE clocked
    /\ UNCHANGED <<waiting, searching, retired>>
    /\ Dispatch(IF Mutant = "skip_admission_preemption" THEN {} ELSE pondering, NoGame, TRUE)

\* Each snapshot supplies an authoritative color. "ours" authorizes a new
\* search, including replacement on a changed board. "sameOwn" retains the
\* current worker. Duplicate suppression after a sent move is in GgsPlay.
Snapshot(g, report) ==
    /\ g \in live
    /\ report = "sameOwn" => g \in searching
    /\ LET displaced == IF report = "sameOwn" THEN {} ELSE searching \cap {g}
       IN /\ displaced \cap retired = {}
          /\ retired' = retired \cup displaced
    /\ searching' = IF report \in {"ours", "sameOwn"} THEN searching \cup {g} ELSE searching \ {g}
    /\ waiting' = IF report = "opponent" THEN waiting \cup {g} ELSE waiting \ {g}
    /\ turn' = [turn EXCEPT ![g] = IF report = "sameOwn" THEN "ours" ELSE report]
    /\ pending' = pending \ {Owner(g)}
    /\ UNCHANGED <<live, last, clocked>>
    /\ IF report = "ours"
       THEN Dispatch(pondering, g, TRUE)
       ELSE Dispatch(IF report = "sameOwn" THEN {} ELSE {g}, NoGame, TRUE)

\* Compact state invalidates every formerly confirmed board of the match.
\* Delivery of one verbose child report clears the parent request, but cannot
\* confirm the sibling. A move worker on the compact match can still finish.
Unavailable(g) ==
    LET affected == IF g = Outside THEN {} ELSE Family(g)
        owner == IF g = Outside THEN Outside ELSE Owner(g)
        dropped == IF Mutant = "retain_sibling_cache" THEN {g} ELSE affected
    IN /\ g = Outside \/ g \in live
       /\ pending' = pending \cup {owner}
       /\ waiting' = waiting \ dropped
       /\ turn' = [h \in Games |-> IF h \in affected \cap live THEN "unknown" ELSE turn[h]]
       /\ UNCHANGED <<live, searching, retired, last, clocked>>
       /\ Dispatch(pondering, NoGame, TRUE)

\* The outside match is resolved without admitting any game to the session.
ResolveOutside(ended) ==
    /\ Outside \in pending
    /\ pending' = pending \ {Outside}
    /\ UNCHANGED <<live, turn, waiting, searching, retired, last, clocked>>
    /\ Dispatch({}, NoGame, IF ended THEN Mutant # "skip_unknown_end_resume"
                            ELSE Mutant # "skip_spectator_resume")

FinishMove(g, failed) ==
    /\ g \in searching
    /\ searching' = searching \ {g}
    /\ waiting' = waiting \ {g}
    /\ live' = IF failed THEN live \ {g} ELSE live
    /\ turn' = [turn EXCEPT ![g] = IF failed THEN "failed" ELSE "unknown"]
    /\ last' = IF ~failed /\ (IsChild(g) \/ Mutant = "global_last_play") THEN g ELSE last
    /\ clocked' = IF ~failed /\ IsChild(g) THEN Children \ {g} ELSE clocked
    /\ UNCHANGED <<pending, retired>>
    /\ Dispatch({}, NoGame, ~failed \/ Mutant # "skip_failed_resume")

\* One outstanding retired callback per game. Success and failure both drop
\* the old ticket and then reconsider waiting boards using the current state.
FinishRetired(g) ==
    /\ g \in retired /\ retired' = retired \ {g}
    /\ UNCHANGED <<live, turn, waiting, searching, pending, last, clocked>>
    /\ Dispatch({}, NoGame, Mutant # "skip_retired_resume")

EndGame(g, wholeMatch) ==
    LET ends == IF wholeMatch THEN Family(g) ELSE {g}
        displaced == searching \cap ends
    IN /\ turn[g] # "absent" /\ displaced \cap retired = {}
       /\ retired' = retired \cup displaced /\ searching' = searching \ ends
       /\ live' = live \ ends /\ waiting' = waiting \ ends
       /\ turn' = [h \in Games |-> IF h \in ends THEN "absent" ELSE turn[h]]
       /\ pending' = IF ~IsChild(g) \/ wholeMatch THEN pending \ {Owner(g)} ELSE pending
       /\ UNCHANGED <<last, clocked>>
       /\ Dispatch(ends, NoGame, TRUE)

Next ==
    \/ \E g \in Games :
        \/ Admit(g)
        \/ \E report \in {"ours", "sameOwn", "opponent", "terminal"} : Snapshot(g, report)
        \/ \E failed \in BOOLEAN : FinishMove(g, failed)
        \/ FinishRetired(g)
        \/ \E wholeMatch \in BOOLEAN : EndGame(g, wholeMatch)
    \/ \E g \in Games \cup {Outside} : Unavailable(g)
    \/ \E ended \in BOOLEAN : ResolveOutside(ended)

Spec == Init /\ [][Next]_vars

OnlyConfirmedStarts == startsAllowed
PreemptBeforeSearch == stoppedBeforeMove
NoPonderWhileBlocked ==
    (searching # {} \/ retired # {} \/ pending # {} \/
     (\E g \in Games : turn[g] \in {"unknown", "ours"})) => pondering = {}
\* Terminal boards remain counted as live until end. They prevent new starts;
\* an already queued ponder on another game may survive a terminal snapshot.
ReadyGamesPonder == Expected(turn, searching, retired, pending, clocked) \subseteq pondering

=============================================================================
