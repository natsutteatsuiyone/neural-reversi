--------------------------- MODULE AbdadaMoves ---------------------------
EXTENDS Integers
CONSTANTS Moves, Mutant
M == 1..Moves
Scores == -1..2
Max(a,b) == IF a >= b THEN a ELSE b
Bound(v,a,b,r) == /\ (r <= a => v <= r)
                  /\ (r >= b => r <= v)
                  /\ (a < r /\ r < b => r = v)
VARIABLES value, pv, lo, beta, alpha, best, cursor, pending, visited, phase
vars == <<value,pv,lo,beta,alpha,best,cursor,pending,visited,phase>>
Init ==
    /\ value \in [M -> Scores] /\ pv \in BOOLEAN /\ lo \in {-1,0}
    /\ beta \in IF pv THEN {2,3} ELSE {lo+1}
    /\ alpha = lo /\ best = -2 /\ cursor = 1 /\ pending = {} /\ visited = {}
    /\ phase = "scan"

Result(i,r) ==
    \/ pv /\ i = 1 /\ Bound(value[i],alpha,beta,r)
    \/ \E scout \in Scores :
        /\ Bound(value[i],alpha,alpha+1,scout)
        /\ IF pv /\ scout > alpha /\ Mutant # "skip_pv_retry"
           THEN Bound(value[i],alpha,beta,r)
           ELSE r = scout
    \* A deferred PV move can use an eligible exact or fail-high hit directly.
    \/ /\ phase = "replay"
       /\ \E child \in {-v : v \in Scores}, exact \in BOOLEAN :
           /\ Bound(-value[i],-alpha-1,-alpha,child)
           /\ exact => child = -value[i]
           /\ LET score == IF Mutant = "wrong_tt_sign" THEN child ELSE -child IN
              IF pv /\ alpha < score /\ score < beta /\ ~exact /\ Mutant # "trust_pv_bound"
              THEN Bound(value[i],alpha,beta,r)
              ELSE r = score

Record(i) ==
    \E r \in Scores :
        /\ Result(i,r)
        /\ visited' = visited \cup {i} /\ best' = Max(best,r)
        /\ alpha' = IF pv /\ alpha < r /\ r < beta THEN r ELSE alpha
        /\ phase' = IF r >= beta THEN "done" ELSE phase

Scan ==
    /\ phase = "scan" /\ cursor <= Moves /\ cursor' = cursor + 1
    /\ \/ /\ ~(pv /\ 1 \in pending) /\ Record(cursor) /\ UNCHANGED pending
       \/ /\ pending' = IF Mutant = "discard_busy" THEN pending ELSE pending \cup {cursor}
          /\ UNCHANGED <<alpha,best,visited,phase>>
    /\ UNCHANGED <<value,pv,lo,beta>>

StartReplay ==
    /\ phase = "scan" /\ cursor > Moves /\ phase' = "replay"
    /\ UNCHANGED <<value,pv,lo,beta,alpha,best,cursor,pending,visited>>

\* Any sibling may currently have least load. Waiting for a busy leaf
\* eventually falls back to search. Speculative prefill never records a move.
Replay ==
    /\ phase = "replay"
    /\ \E i \in pending :
        /\ (pv /\ 1 \in pending /\ Mutant # "sibling_before_eldest") => i = 1
        /\ Record(i) /\ pending' = pending \ {i}
    /\ UNCHANGED <<value,pv,lo,beta,cursor>>

Finish ==
    /\ phase = "replay" /\ pending = {} /\ phase' = "done"
    /\ UNCHANGED <<value,pv,lo,beta,alpha,best,cursor,pending,visited>>
Step == Scan \/ StartReplay \/ Replay \/ Finish
Spec == Init /\ [][Step \/ (phase = "done" /\ UNCHANGED vars)]_vars /\ WF_vars(Step)
EldestFirst == pv /\ 1 \in pending => visited = {}
Partition == pending \intersect visited = {} /\ pending \union visited = 1..(cursor-1)
CompletedCoverage == phase = "done" /\ best < beta => visited = M
NodeValue == CHOOSE v \in {value[i] : i \in M} : \A i \in M : value[i] <= v
ReturnedBound == phase = "done" => Bound(NodeValue,lo,beta,best)
EventuallyReturns == <>(phase = "done")
=============================================================================
