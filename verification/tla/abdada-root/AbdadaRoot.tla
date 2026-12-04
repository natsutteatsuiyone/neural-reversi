--------------------------- MODULE AbdadaRoot ---------------------------
EXTENDS Naturals, FiniteSets
CONSTANTS Helpers, Epochs, Mutant
H == 1..Helpers
NoResult == <<0,0>>
VARIABLES epoch, running, main, winner, returned, abort, phase, seen,
          active, joined, merged, snapshot
vars == <<epoch, running, main, winner, returned, abort, phase, seen,
          active, joined, merged, snapshot>>

\* Epochs number successive JobSpecs. The atomic word is odd while running
\* (2*epoch-1) and even after finish (2*epoch). Zero denotes no outcome.
Init ==
    /\ epoch = 0 /\ running = FALSE /\ main = "start" /\ abort = FALSE
    /\ winner = NoResult /\ returned = NoResult /\ snapshot = FALSE
    /\ phase = [h \in H |-> "poll"] /\ seen = [h \in H |-> 0]
    /\ active = {} /\ joined = {} /\ merged = {}

Start ==
    /\ main = "start" /\ ~abort /\ epoch < Epochs
    /\ epoch' = epoch + 1 /\ running' = TRUE /\ main' = "search"
    /\ winner' = NoResult /\ returned' = NoResult /\ snapshot' = FALSE
    /\ UNCHANGED <<abort, phase, seen, active, joined, merged>>

Poll(h) ==
    /\ phase[h] = "poll" /\ running /\ ~abort /\ seen[h] # epoch
    /\ seen' = [seen EXCEPT ![h] = epoch]
    /\ phase' = [phase EXCEPT ![h] = "join"]
    /\ UNCHANGED <<epoch, running, main, winner, returned, abort, active, joined, merged, snapshot>>

Join(h) ==
    /\ phase[h] = "join"
    /\ IF running /\ seen[h] = epoch
       THEN /\ phase' = [phase EXCEPT ![h] = "search"]
            /\ active' = active \cup {h} /\ joined' = joined \cup {<<h, epoch>>}
       ELSE /\ phase' = [phase EXCEPT ![h] = "poll"] /\ UNCHANGED <<active, joined>>
    /\ UNCHANGED <<epoch, running, main, winner, returned, abort, seen, merged, snapshot>>

\* The stop check after search and complete_from_helper under the mutex can race
\* with completion, cancellation, and publication of a later job.
Search(h) ==
    /\ phase[h] = "search"
    /\ phase' = [phase EXCEPT ![h] =
        IF running /\ seen[h] = epoch /\ ~abort THEN "complete" ELSE "stopped"]
    /\ UNCHANGED <<epoch, running, main, winner, returned, abort, seen, active, joined, merged, snapshot>>

Merge(h) ==
    /\ phase[h] \in {"complete", "stopped"}
    /\ phase' = [phase EXCEPT ![h] = IF @ = "complete" THEN "publish" ELSE "drop"]
    /\ merged' = merged \cup {<<h,seen[h]>>}
    /\ UNCHANGED <<epoch, running, main, winner, returned, abort, seen, active, joined, snapshot>>

Publish(h) ==
    /\ phase[h] = "publish"
    /\ IF running /\ (seen[h] = epoch \/ Mutant = "stale_completion")
       THEN /\ running' = FALSE /\ winner' = <<seen[h],h>>
       ELSE UNCHANGED <<running, winner>>
    /\ phase' = [phase EXCEPT ![h] = "drop"]
    /\ UNCHANGED <<epoch, main, returned, abort, seen, active, joined, merged, snapshot>>

Drop(h) ==
    /\ phase[h] = "drop"
    /\ phase' = [phase EXCEPT ![h] = "poll"] /\ active' = active \ {h}
    /\ UNCHANGED <<epoch, running, main, winner, returned, abort, seen, joined, merged, snapshot>>

MainSearch ==
    /\ main = "search"
    /\ main' = IF running /\ ~abort THEN "complete" ELSE "stopped"
    /\ UNCHANGED <<epoch, running, winner, returned, abort, phase, seen, active, joined, merged, snapshot>>

\* finish_from_main closes the job under its mutex. The caller then checks
\* the global abort flag outside the lock if its own search was stopped.
FinishFromMain ==
    /\ main \in {"complete","stopped"}
    /\ running' = FALSE
    /\ main' = CASE main = "complete" -> "readComplete"
                 [] Mutant = "cache_abort" /\ ~abort -> "cachedClear"
                 [] OTHER -> "readStopped"
    /\ UNCHANGED <<epoch, winner, returned, abort, phase, seen, active, joined, merged, snapshot>>

Resolve ==
    /\ main \in {"readComplete","readStopped","cachedClear"}
    /\ returned' = IF main = "readStopped" /\ abort THEN NoResult
                   ELSE IF main = "readComplete" /\ (winner = NoResult \/ Mutant = "ignore_winner")
                        THEN <<epoch,0>> ELSE winner
    /\ main' = "resolved"
    /\ UNCHANGED <<epoch, running, winner, abort, phase, seen, active, joined, merged, snapshot>>

Snapshot ==
    /\ main = "resolved" /\ ~snapshot /\ (active = {} \/ Mutant = "skip_drain")
    /\ snapshot' = TRUE /\ UNCHANGED <<epoch, running, main, winner, returned, abort, phase, seen, active, joined, merged>>

Advance ==
    /\ main = "resolved" /\ main' = "start"
    /\ UNCHANGED <<epoch, running, winner, returned, abort, phase, seen, active, joined, merged, snapshot>>
Abort ==
    /\ ~abort /\ abort' = TRUE
    /\ UNCHANGED <<epoch, running, main, winner, returned, phase, seen, active, joined, merged, snapshot>>
Done == main = "start" /\ (epoch = Epochs \/ abort) /\ \A h \in H : phase[h] = "poll"
Step == Start \/ Abort \/ MainSearch \/ FinishFromMain \/ Resolve \/ Snapshot \/ Advance
        \/ \E h \in H : Poll(h) \/ Join(h) \/ Search(h) \/ Merge(h) \/ Publish(h) \/ Drop(h)
Spec == Init /\ [][Step \/ (Done /\ UNCHANGED vars)]_vars /\ WF_vars(Step)
CurrentWinner == winner = NoResult \/ winner[1] = epoch
CurrentReturn == main = "resolved" =>
    \/ abort /\ returned = NoResult
    \/ returned = (IF winner = NoResult THEN <<epoch,0>> ELSE winner)
SnapshotComplete == snapshot => joined = merged
StoppedAbortWins == [][(main \in {"readStopped","cachedClear"} /\ abort /\ main' = "resolved")
                      => returned' = NoResult]_vars
EventuallyDrained == <>Done
=============================================================================
