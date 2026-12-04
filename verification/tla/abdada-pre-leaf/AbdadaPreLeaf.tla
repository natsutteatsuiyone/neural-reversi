--------------------------- MODULE AbdadaPreLeaf ---------------------------
EXTENDS Integers, Sequences, FiniteSets
CONSTANTS MaxMoves, Mutant
VARIABLES n, value, tt, buf, queue, slots, seen, best, phase
vars == <<n,value,tt,buf,queue,slots,seen,best,phase>>
Scores == -1..2
M == 1..n
Elems(s) == {s[i] : i \in DOMAIN s}
NodeValue == CHOOSE v \in {value[i] : i \in M} : \A i \in M : value[i] <= v
\* Parent window [0,1], child window [-1,0]. Scores are in parent perspective.
Sound(v,a,b,r) == /\ (r <= a => v <= r) /\ (r >= b => r <= v)
                   /\ (a < r /\ r < b => r = v)
Init ==
    /\ n \in 1..MaxMoves /\ value \in [M -> Scores] /\ tt \in 0..n
    /\ buf = SelectSeq([i \in M |-> i], LAMBDA i : i # tt)
    /\ queue = <<>> /\ slots = {} /\ seen = {} /\ best = -2
    /\ phase = IF tt # 0 \/ n = 1 THEN "first" ELSE "scan"

Record(i,r,next) ==
    /\ seen' = seen \cup {i} /\ best' = IF r > best THEN r ELSE best
    /\ phase' = IF r >= 1 THEN "done" ELSE next
Child(i,r) ==
    \E c \in {-v : v \in Scores} :
        /\ Sound(-value[i],-1,0,c)
        /\ r = IF Mutant = "child_sign" THEN c ELSE -c
First ==
    /\ phase = "first"
    /\ LET i == IF tt = 0 THEN 1 ELSE tt IN
       /\ LET next == CASE n = 1 -> "done"
                        [] n = 2 /\ Mutant # "queue_single" -> "second"
                        [] OTHER -> "scan"
          IN \E r \in Scores : Child(i,r) /\ Record(i,r,next)
       /\ buf' = CASE n = 1 -> <<>>
                    [] n = 2 -> <<IF Mutant = "repeat_tt" THEN i ELSE 3-i>>
                    [] OTHER -> buf
    /\ UNCHANGED <<queue,slots>>

\* claim_or_wait_single_leaf resolves the other child directly. A busy
\* child can supply a TT cutoff after the wait or be searched normally.
Second ==
    /\ phase = "second"
    /\ \E r \in Scores : Child(Head(buf),r) /\ Record(Head(buf),r,"done")
    /\ buf' = <<>> /\ UNCHANGED <<queue,slots>>

\* Any remaining slot can win the value comparison. Rust copies the first
\* element over that slot and excludes the first slot on the next iteration.
Scan ==
    /\ phase = "scan" /\ Len(buf) > 0
    /\ \E j \in DOMAIN buf :
        /\ buf' = IF Mutant = "drop_first" THEN Tail(buf)
                  ELSE Tail([buf EXCEPT ![j] = buf[1]])
        /\ \/ /\ \E r \in Scores : Child(buf[j],r) /\ Record(buf[j],r,"scan")
              /\ UNCHANGED <<queue,slots>>
           \/ /\ queue' = Append(queue,buf[j])
              /\ slots' = slots \cup {Len(queue')}
              /\ UNCHANGED <<seen,best,phase>>
Replay ==
    /\ phase = "scan" /\ buf = <<>> /\ slots # {}
    /\ \E slot \in slots :
        /\ slots' = slots \ {slot}
        /\ LET i == queue[IF Mutant = "wrong_slot" THEN 1 ELSE slot] IN
           \E r \in Scores : Child(i,r) /\ Record(i,r,"scan")
    /\ UNCHANGED <<buf,queue>>
Finish ==
    /\ phase = "scan" /\ buf = <<>> /\ slots = {} /\ phase' = "done"
    /\ UNCHANGED <<buf,queue,slots,seen,best>>
Step == (First \/ Second \/ Scan \/ Replay \/ Finish) /\ UNCHANGED <<n,value,tt>>
Spec == Init /\ [][Step \/ (phase = "done" /\ UNCHANGED vars)]_vars /\ WF_vars(Step)
Pending == {queue[s] : s \in slots}
FirstMove == IF phase = "first" /\ tt # 0 THEN {tt} ELSE {}
Coverage == /\ slots \subseteq DOMAIN queue
            /\ seen \union FirstMove \union Elems(buf) \union Pending = M
            /\ Cardinality(seen) + Cardinality(FirstMove) + Len(buf) + Cardinality(slots) = n
ReturnedBound == phase = "done" => Sound(NodeValue,0,1,best)
SingleChildDirect == n = 2 /\ tt # 0 => queue = <<>>
EventuallyReturns == <>(phase = "done")
=============================================================================
