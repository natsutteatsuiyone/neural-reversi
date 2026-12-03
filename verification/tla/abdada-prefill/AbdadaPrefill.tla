------------------------- MODULE AbdadaPrefill -------------------------
EXTENDS Integers
CONSTANTS Frames, Mutant
Scores == -2..2
NoCut == 0
Sentinel == Frames+1
Dummy == [score |-> 0, valid |-> FALSE]
Result(r) == [score |-> r, valid |-> TRUE]
Miss == [kind |-> "none", score |-> 0, valid |-> FALSE]
Sound(v,a,b,r) == /\ (r <= a => v <= r)
                  /\ (r >= b => r <= v)
                  /\ (a < r /\ r < b => r = v)

VARIABLES value, guess, alpha, frame, mark, cutScore, ret, tt, stopped, phase, answer
vars == <<value,guess,alpha,frame,mark,cutScore,ret,tt,stopped,phase,answer>>
\* Frame 1 is the sibling in child perspective. The window of the
\* speculative NonPV call is [-(guess+1), -guess]. Each deeper negamax
\* frame reflects the window and value. Model one finishing child per
\* frame (other moves and their bounds belong to the move-loop suite).
Value(i) == IF i % 2 = 1 THEN -value ELSE value
Beta(i) == IF i % 2 = 1 THEN -guess ELSE guess+1
WideBeta == alpha+2

Init ==
    /\ value \in Scores /\ guess \in {-2,0,2} /\ alpha \in {-1,0,1}
    /\ frame = Frames /\ mark = NoCut /\ cutScore = 0 /\ ret = Dummy
    /\ tt = [i \in 1..Frames |-> Miss]
    /\ stopped = FALSE /\ phase = "leaf" /\ answer = Dummy

\* check_periodic_unwind can find an eligible TT bound for a real
\* ancestor, or see that speculation should end. Either returns ZERO.
\* A completed leaf can also return a genuine zero, with no marker.
Leaf ==
    /\ phase = "leaf" /\ phase' = "unwind"
    /\ \/ /\ \E r \in Scores : Sound(Value(Frames+1),Beta(Frames+1)-1,Beta(Frames+1),r)
                            /\ ret' = Result(r)
          /\ UNCHANGED <<mark,cutScore>>
       \/ /\ mark' = Sentinel /\ ret' = Dummy /\ UNCHANGED cutScore
       \/ /\ mark' \in 1..Frames /\ ret' = Dummy /\ cutScore' \in Scores
          /\ Sound(Value(mark'),Beta(mark')-1,Beta(mark'),cutScore')
    /\ UNCHANGED <<frame,tt,stopped,answer>>

\* check_child_exit + exit_early bypass the normal record/classify/store
\* path until a real matching mark supplies the node's cutoff. The scope
\* sentinel matches no frame. A stop has priority over either marker.
Return ==
    /\ phase = "unwind" /\ frame > 0
    /\ IF stopped \/ (mark # NoCut /\ Mutant # "store_unwind")
       THEN /\ ret' = IF ~stopped /\ mark = frame THEN Result(cutScore) ELSE Dummy
            /\ mark' = IF mark = frame THEN NoCut ELSE mark
            /\ UNCHANGED tt
       ELSE LET r == -ret.score IN
            /\ ret' = [ret EXCEPT !.score = r] /\ UNCHANGED mark
            /\ tt' = [tt EXCEPT ![frame] =
                    [kind |-> IF r >= Beta(frame) THEN "lower" ELSE "upper",
                     score |-> r, valid |-> ret.valid]]
    /\ frame' = frame-1 /\ phase' = IF frame = 1 THEN "cleanup" ELSE phase
    /\ UNCHANGED <<cutScore,stopped,answer>>

\* prefill_pv_sibling_tt undoes the move, clears its sentinel and discards
\* the raw return. The sibling was already queued before starting prefill.
Cleanup ==
    /\ phase = "cleanup"
    /\ mark' = IF mark = Sentinel /\ Mutant # "keep_sentinel" THEN NoCut ELSE mark
    /\ IF stopped THEN /\ phase' = "aborted" /\ UNCHANGED answer
       ELSE IF Mutant = "use_prefill_score"
            THEN /\ phase' = "done" /\ answer' = [ret EXCEPT !.score = -@]
            ELSE /\ phase' = "replay" /\ UNCHANGED answer
    /\ UNCHANGED <<frame,cutScore,ret,tt,stopped>>

\* Deferred replay after an eldest that did not cut. The speculative TT
\* entry for this board/depth is usable only on the correct side of the
\* live child scout threshold. Its non-exact in-window improvement needs
\* a wide re-search. A miss (including eviction) runs normal search.
Replay ==
    /\ phase = "replay" /\ phase' = "done"
    /\ LET e == tt[1]
           hit == (e.kind = "lower" /\ e.score >= -alpha) \/
                  (e.kind = "upper" /\ e.score < -alpha)
           r == -e.score
       IN \/ /\ hit /\ (r <= alpha \/ r >= WideBeta \/ Mutant = "trust_in_window")
             /\ answer' = Result(r)
          \/ /\ \E s \in Scores : Sound(value,alpha,WideBeta,s) /\ answer' = Result(s)
    /\ UNCHANGED <<frame,mark,cutScore,ret,tt,stopped>>

\* Asynchronous root epoch completion/abort can race the recursive calls.
\* A stop observed by the wrapper returns Stopped to its caller.
Stop ==
    /\ phase \in {"leaf","unwind","cleanup"} /\ ~stopped /\ stopped' = TRUE
    /\ UNCHANGED <<phase,frame,mark,cutScore,ret,tt,answer>>
Step == (Leaf \/ Return \/ Cleanup \/ Replay \/ Stop) /\ UNCHANGED <<value,guess,alpha>>
Finished == phase \in {"done","aborted"}
Spec == Init /\ [][Step \/ (Finished /\ UNCHANGED vars)]_vars /\ WF_vars(Step)

PublishedBounds ==
    \A i \in 1..Frames : LET e == tt[i] IN
        e.kind # "none" => /\ e.valid
                           /\ (e.kind = "lower" => e.score <= Value(i))
                           /\ (e.kind = "upper" => e.score >= Value(i))
ReturnedBound == phase = "done" => answer.valid /\ Sound(value,alpha,WideBeta,answer.score)
ScopeClosed == phase \in {"replay","done","aborted"} => mark = NoCut
EventuallyReturns == <>Finished
=============================================================================
