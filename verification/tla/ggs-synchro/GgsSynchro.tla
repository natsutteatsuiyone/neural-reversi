------------------------------ MODULE GgsSynchro ------------------------------
EXTENDS Naturals, Sequences
CONSTANT Mutant

Games == {".5.0", ".5.1"}
Colors == {"black", "white"}
Other(g) == IF g = ".5.0" THEN ".5.1" ELSE ".5.0"
Idle == <<"none", "">>

VARIABLES blackGame, parentOpen, ended, cache, slot, jobs,
          seenColor, phase, actual, expected
vars == <<blackGame, parentOpen, ended, cache, slot, jobs,
          seenColor, phase, actual, expected>>
Owner(g) == IF g = blackGame THEN "black" ELSE "white"
EmptySlots == [g \in Games |-> 0]
Silent == /\ actual' = Idle /\ expected' = Idle

Init ==
    /\ blackGame \in Games /\ parentOpen = TRUE
    /\ ended = {} /\ cache = [g \in Games |-> "?"]
    /\ slot = EmptySlots /\ jobs = <<>>
    /\ seenColor = {} /\ phase = [g \in Games |-> "watching"]
    /\ actual = Idle /\ expected = Idle

\* One nonterminal turn opportunity per child. While watching, snapshots may
\* omit the clock line or announce the opponent to move any number of times.
\* During search, repeated own-turn snapshots leave the worker authorized.
Snapshot(g, turn, reportsColor) ==
    /\ parentOpen /\ phase[g] # "spent"
    /\ LET accept == g \notin ended
           color == IF reportsColor THEN Owner(g) ELSE cache[g]
           start == accept /\ turn = color /\ slot[g] = 0 /\
                    (Mutant # "require_sibling_idle" \/ slot[Other(g)] = 0)
           retire == accept /\ color # "?" /\ turn # color
           learned == reportsColor /\ accept
           \* The observer derives ownership from server reports for this child.
           shouldStart == phase[g] = "watching" /\ turn = Owner(g) /\
                          (reportsColor \/ g \in seenColor)
       IN /\ cache' = IF learned
                      THEN [h \in Games |-> IF h = g \/ Mutant = "share_color"
                                             THEN color ELSE cache[h]]
                      ELSE cache
          /\ slot' = IF start THEN [slot EXCEPT ![g] = Len(jobs) + 1]
                     ELSE IF retire THEN [slot EXCEPT ![g] = 0] ELSE slot
          /\ jobs' = IF start THEN Append(jobs, g) ELSE jobs
          /\ seenColor' = IF reportsColor /\ phase[g] # "closed"
                          THEN seenColor \cup {g} ELSE seenColor
          /\ phase' = IF shouldStart THEN [phase EXCEPT ![g] = "thinking"]
                      ELSE IF phase[g] = "thinking" /\ turn # Owner(g)
                           THEN [phase EXCEPT ![g] = "spent"]
                      ELSE phase
          /\ actual' = IF start THEN <<"start", g>> ELSE Idle
          /\ expected' = IF shouldStart THEN <<"start", g>> ELSE Idle
    /\ UNCHANGED <<blackGame, parentOpen, ended>>

\* jobs[i] records the child that launched search i. Retiring a slot does
\* not prevent its callback from arriving after either end notification.
Finish(i, outcome) ==
    /\ jobs[i] \in Games
    /\ LET origin == jobs[i]
           received == IF Mutant = "misroute_callback" THEN Other(origin) ELSE origin
           current == slot[received] = i
           target == IF Mutant = "send_to_sibling" THEN Other(received) ELSE received
           authorized == phase[origin] = "thinking"
       IN /\ actual' = IF current THEN <<outcome, target>> ELSE Idle
          /\ expected' = IF authorized THEN <<outcome, origin>> ELSE Idle
          /\ slot' = IF current THEN [slot EXCEPT ![received] = 0] ELSE slot
          /\ phase' = IF authorized THEN [phase EXCEPT ![origin] = "spent"] ELSE phase
    /\ jobs' = [jobs EXCEPT ![i] = ""]
    /\ UNCHANGED <<blackGame, parentOpen, ended, cache, seenColor>>

ChildEnd(g) ==
    /\ parentOpen
    /\ ended' = ended \cup {g}
    /\ slot' = CASE Mutant = "child_end_stops_sibling" -> EmptySlots
                 [] Mutant = "keep_ended_worker" -> slot
                 [] OTHER -> [slot EXCEPT ![g] = 0]
    /\ phase' = [phase EXCEPT ![g] = "closed"]
    /\ Silent /\ UNCHANGED <<blackGame, parentOpen, cache, jobs, seenColor>>

ParentEnd ==
    /\ parentOpen /\ parentOpen' = FALSE
    /\ ended' = Games
    /\ slot' = IF Mutant = "parent_end_keeps_child" THEN [slot EXCEPT ![".5.0"] = 0]
               ELSE EmptySlots
    /\ phase' = [g \in Games |-> "closed"]
    /\ cache' = [g \in Games |-> "?"] /\ seenColor' = {}
    /\ Silent /\ UNCHANGED <<blackGame, jobs>>

Next ==
    \/ \E g \in Games, turn \in Colors, reportsColor \in BOOLEAN : Snapshot(g, turn, reportsColor)
    \/ \E i \in DOMAIN jobs, outcome \in {"move", "pass", "resign"} : Finish(i, outcome)
    \/ \E g \in Games : ChildEnd(g)
    \/ ParentEnd
    \/ ~parentOpen /\ (\A i \in DOMAIN jobs : jobs[i] = "") /\ UNCHANGED vars

Spec == Init /\ [][Next]_vars

StartOnReportedChild == actual[1] = "start" \/ expected[1] = "start" => actual = expected
ColorFromOwnReport == \A g \in Games : cache[g] = IF g \in seenColor THEN Owner(g) ELSE "?"
DeliverToCurrentChild ==
    actual[1] \in {"move", "pass", "resign"} \/ expected[1] \in {"move", "pass", "resign"}
        => actual = expected
WorkersMatchLiveTurns == \A g \in Games : (slot[g] # 0) = (phase[g] = "thinking")
=============================================================================
