------------------------- MODULE AbdadaRootMoves -------------------------
EXTENDS Integers, TLC
CONSTANTS Moves, Mutant

\* Name each square by its position in the main thread's root list. Thus
\* a permutation for the helper covers every relative main/helper order.
\* k is Rust's pv_idx (a count of excluded moves); indices here start at 1.
VARIABLES n, k, order, scan, excluded, helperScores, rootScore,
          phase, outcome, mainRows, returned
vars == <<n, k, order, scan, excluded, helperScores, rootScore,
          phase, outcome, mainRows, returned>>
Squares == 1..n
Mask == (k+1)..n
Invalid == -1
Scores == {Invalid, 0, 1}

\* Opaque PV payloads distinguish stale main lines from helper lines.
\* RootMove::reset_scores_from_pv_idx invalidates only the score.
OldRows == [sq \in Squares |-> [score |-> 2, pv |-> <<sq>>]]
HelperRow(sq) == [score |-> helperScores[sq], pv |-> <<sq, n+1>>]

Init ==
    /\ n \in 1..Moves /\ k \in 0..(n-1) /\ order \in Permutations(Squares)
    /\ helperScores \in [Squares -> Scores]
    /\ rootScore \in {0, 1}
    \* Search is opaque. Vary the returned bound and row scores independently.
    /\ scan = 1 /\ excluded = 0
    /\ phase = IF k = 0 THEN "select" ELSE "prepare"
    /\ outcome = <<>> /\ mainRows = OldRows /\ returned = Invalid

\* RootMoves::prepare_for_mask: the helper sees a published mask and
\* swaps each excluded row with the first included row in the scanned part.
Prepare ==
    /\ phase = "prepare"
    /\ IF order[scan] \notin Mask
       THEN /\ excluded' = excluded + 1
            /\ order' = IF Mutant = "skip_swap" THEN order ELSE
                  [order EXCEPT ![excluded+1] = order[scan],
                                 ![scan] = order[excluded+1]]
       ELSE /\ UNCHANGED <<excluded, order>>
    /\ scan' = scan + 1 /\ phase' = IF scan = n THEN "select" ELSE "prepare"
    /\ UNCHANGED <<n, k, helperScores, rootScore, outcome, mainRows, returned>>

\* run_helper sorts the suffix stably by decreasing score and calls
\* current_pv(). Its first row is the leftmost maximum of that suffix.
SelectWinner ==
    /\ phase = "select"
    /\ LET first == IF Mutant = "global_winner" THEN 1 ELSE k+1
           pos == CHOOSE j \in first..n :
                     /\ \A i \in first..n : helperScores[order[i]] <= helperScores[order[j]]
                     /\ LET ties == IF Mutant = "last_tie" THEN (j+1)..n ELSE first..(j-1) IN
                        \A i \in ties : helperScores[order[i]] < helperScores[order[j]]
           sq == order[pos]
       IN outcome' = [score |-> rootScore, sq |-> sq, row |-> HelperRow(sq)]
    /\ phase' = "apply"
    /\ UNCHANGED <<n, k, order, scan, excluded, helperScores, rootScore, mainRows, returned>>

\* apply_outcome resets suffix scores and updates the winner by square in
\* the main list. search_root separately returns the helper's search score.
Apply ==
    /\ phase = "apply"
    /\ LET reset == [sq \in Squares |-> IF sq \in Mask \/ Mutant = "reset_prefix"
                         THEN [mainRows[sq] EXCEPT !.score = Invalid] ELSE mainRows[sq]]
           target == IF Mutant = "write_by_rank" THEN k+1 ELSE outcome.sq
           row == IF Mutant = "copy_root_score" THEN [outcome.row EXCEPT !.score = outcome.score]
                  ELSE outcome.row
       IN mainRows' = [reset EXCEPT ![target] = row]
    /\ returned' = outcome.score /\ phase' = "done"
    /\ UNCHANGED <<n, k, order, scan, excluded, helperScores, rootScore, outcome>>

Step == Prepare \/ SelectWinner \/ Apply
Spec == Init /\ [][Step \/ (phase = "done" /\ UNCHANGED vars)]_vars /\ WF_vars(Step)

Partition ==
    /\ {order[i] : i \in Squares} = Squares
    /\ \A i \in 1..excluded : order[i] \notin Mask
    /\ \A i \in (excluded+1)..(scan-1) : order[i] \in Mask
    /\ phase # "prepare" => excluded = k /\ {order[i] : i \in (k+1)..n} = Mask

EligibleWinner == phase \in {"apply", "done"} =>
    /\ outcome.sq \in Mask
    /\ outcome.row = HelperRow(outcome.sq)
    /\ \A sq \in Mask : helperScores[sq] <= outcome.row.score

\* The helper's stable suffix sort must retain its own order among ties.
StableWinner == phase \in {"apply", "done"} /\ outcome.sq \in Mask =>
    \E j \in (k+1)..n :
        /\ order[j] = outcome.sq
        /\ \A i \in (k+1)..(j-1) : helperScores[order[i]] < outcome.row.score

Transferred == phase = "done" =>
    /\ returned = rootScore
    /\ \A sq \in Squares :
           mainRows[sq] = CASE sq \notin Mask -> OldRows[sq]
                            [] sq = outcome.sq -> HelperRow(sq)
                            [] OTHER -> [OldRows[sq] EXCEPT !.score = Invalid]

EventuallyApplied == <>(phase = "done")
=============================================================================
