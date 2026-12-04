------------------------------ MODULE GgsReceive ------------------------------
EXTENDS Naturals, Sequences
CONSTANTS MaxLines, Mutant

Headers == {"changeA", "endB"}
Lines == Headers \cup {"blank", "body"}
Boundaries == {"READY", "ALERT"}
Results == {"resultA", "resultB"}
Retires(r) == IF r = "resultA" THEN "changeA" ELSE "endB"
Items(s) == {s[i] : i \in DOMAIN s}
Reverse(s) == [i \in 1..Len(s) |-> s[Len(s) + 1 - i]]

\* Run the session calls in dispatch order. Both searches are current initially.
\* Applying a changed board or an end retires the corresponding old ticket.
RECURSIVE Dispatch(_, _)
Dispatch(calls, current) ==
    IF calls = <<>> THEN [live |-> current, commands |-> <<>>]
    ELSE LET event == Head(calls)
             rest == Dispatch(Tail(calls),
                              {r \in current : event # r /\ event # Retires(r)})
             sent == IF event \in current THEN <<event>> ELSE <<>>
         IN [live |-> rest.live, commands |-> sent \o rest.commands]

VARIABLES lines, finished, live, remaining, journal, eligible,
          calls, commands, expectedCalls, expectedCommands
vars == <<lines, finished, live, remaining, journal, eligible,
          calls, commands, expectedCalls, expectedCommands>>

Init ==
    /\ lines = <<>> /\ finished = <<>> /\ live = Results /\ remaining = Results
    /\ journal = <<>> /\ eligible = Results
    /\ calls = <<>> /\ commands = <<>> /\ expectedCalls = <<>> /\ expectedCommands = <<>>

Receive(e) ==
    /\ e \in Results => e \in remaining
    /\ e \in Lines => Len(SelectSeq(journal, LAMBDA x : x \in Lines)) < MaxLines
    /\ e \in Lines => Len(lines) < MaxLines
    /\ LET boundary == e \in Boundaries /\ (e # "ALERT" \/ Mutant # "skip_alert")
           nextLines == IF boundary THEN <<>>
                        ELSE IF e \in Lines THEN Append(lines, e) ELSE lines
           headers == IF boundary THEN SelectSeq(lines, LAMBDA x : x \in Headers) ELSE <<>>
           parsed == IF Mutant = "first_message_only" /\ headers # <<>> THEN <<Head(headers)>>
                     ELSE IF Mutant = "reverse_messages" THEN Reverse(headers) ELSE headers
           queued == IF e \in Results THEN Append(finished, e) ELSE finished
           drain == nextLines = <<>> \/ Mutant = "drain_early" \/
                    (Mutant = "ignore_blank_pending" /\ Items(nextLines) \subseteq {"blank"})
           drained == IF ~drain THEN <<>>
                      ELSE IF Mutant = "reverse_results" THEN Reverse(queued)
                      ELSE IF Mutant = "drop_tail" /\ queued # <<>> THEN <<Head(queued)>> ELSE queued
           events == IF Mutant = "drain_before_messages" THEN drained \o parsed
                     ELSE parsed \o drained
           run == Dispatch(events, live)
           \* Reference: collect both input streams in one journal. At the boundary,
           \* stable partitions determine the calls. Eligibility depends on every
           \* invalidation in this batch, independently of the dispatch simulation.
           batch == Append(journal, e)
           release == e \in Boundaries \/ (journal = <<>> /\ e \in Results)
           messages == IF release THEN SelectSeq(batch, LAMBDA x : x \in Headers) ELSE <<>>
           results == IF release THEN SelectSeq(batch, LAMBDA x : x \in Results) ELSE <<>>
           valid == {r \in eligible : Retires(r) \notin Items(messages)}
       IN /\ lines' = nextLines /\ finished' = IF drain THEN <<>> ELSE queued
          /\ remaining' = remaining \ {e} /\ live' = run.live
          /\ calls' = events
          /\ commands' = IF Mutant = "use_pre_batch_state" THEN Dispatch(drained, live).commands
                         ELSE run.commands
          /\ journal' = IF release THEN <<>> ELSE batch
          /\ expectedCalls' = messages \o results
          /\ expectedCommands' = SelectSeq(results, LAMBDA r : r \in valid)
          /\ eligible' = valid \ Items(results)

Next == \E e \in Lines \cup Boundaries \cup Results : Receive(e)
Spec == Init /\ [][Next]_vars
SessionCallsInOrder == calls = expectedCalls
OnlyCurrentCommands == commands = expectedCommands
=============================================================================
