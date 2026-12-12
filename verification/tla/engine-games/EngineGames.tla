--------------------------- MODULE EngineGames ---------------------------
EXTENDS Naturals, FiniteSets

CONSTANT Mutant

Games == 1..2
Requests == 1..3
Resize == 4
Reset == 5
Actors == Requests \cup {Resize, Reset}
Game(a) == IF a = 3 THEN 2 ELSE 1
Free == 0
RecordFirst == Mutant = "reset_locks_before_turn"

\* Two moves on game 1, one move on game 2, and a resize and reset of game 1.
\* generation counts table replacements by resize, independent of a split.
VARIABLES pc, line, turn, mutex, generation, snapshot
vars == <<pc, line, turn, mutex, generation, snapshot>>

Init ==
    /\ pc = [a \in Actors |-> "queued"]
    /\ line = [g \in Games |-> Free]
    /\ turn = Free
    /\ mutex = [g \in Games |-> Free]
    /\ generation = [g \in Games |-> 0]
    /\ snapshot = [r \in Requests |-> 0]

TakePlace(a) ==
    LET skip == a = Resize /\ Mutant = "resize_skips_line"
    IN /\ pc[a] = "queued"
       /\ (skip \/ line[Game(a)] = Free)
       /\ line' = IF skip THEN line ELSE [line EXCEPT ![Game(a)] = a]
       /\ pc' = [pc EXCEPT ![a] = CASE a = Resize -> "resize"
                                    [] a = Reset /\ RecordFirst -> "lockFirst"
                                    [] OTHER -> "waitTurn"]
       /\ UNCHANGED <<turn, mutex, generation, snapshot>>

TakeTurn(r, dst) ==
    /\ pc[r] = "waitTurn" /\ turn = Free
    /\ turn' = r
    /\ pc' = [pc EXCEPT ![r] = dst]
    /\ UNCHANGED <<line, mutex, generation, snapshot>>

Lock(r, src, dst) ==
    /\ pc[r] = src /\ mutex[Game(r)] = Free
    /\ mutex' = [mutex EXCEPT ![Game(r)] = r]
    /\ pc' = [pc EXCEPT ![r] = dst]
    /\ UNCHANGED <<line, turn, generation, snapshot>>

FinishSplit(r) ==
    /\ pc[r] = "splitting"
    /\ snapshot' = [snapshot EXCEPT ![r] = generation[Game(r)]]
    /\ mutex' = IF Mutant = "hold_lock_in_begin" THEN mutex
                ELSE [mutex EXCEPT ![Game(r)] = Free]
    /\ line' = IF Mutant = "release_line_before_begin"
               THEN [line EXCEPT ![Game(r)] = Free] ELSE line
    /\ turn' = IF Mutant = "release_turn_before_begin" THEN Free ELSE turn
    /\ pc' = [pc EXCEPT ![r] = "begin"]
    /\ UNCHANGED generation

Unlock(r, src, dst) ==
    LET hold == \/ dst = "iteration" /\ Mutant = "hold_lock_in_iteration"
                \/ dst = "final" /\ Mutant = "hold_lock_in_final"
    IN /\ pc[r] = src /\ mutex[Game(r)] = r
       /\ mutex' = IF hold THEN mutex ELSE [mutex EXCEPT ![Game(r)] = Free]
       /\ pc' = [pc EXCEPT ![r] = dst]
       /\ UNCHANGED <<line, turn, generation, snapshot>>

FinishRun(r) ==
    /\ pc[r] = "release"
    /\ line' = [line EXCEPT ![Game(r)] = Free]
    /\ turn' = Free
    /\ pc' = [pc EXCEPT ![r] = "done"]
    /\ UNCHANGED <<mutex, generation, snapshot>>

\* The resize critical section takes the record lock and replaces the table.
Replace ==
    /\ pc[Resize] = "resize" /\ mutex[Game(Resize)] = Free
    /\ generation' = [generation EXCEPT ![Game(Resize)] = @ + 1]
    /\ line' = IF line[Game(Resize)] = Resize
               THEN [line EXCEPT ![Game(Resize)] = Free] ELSE line
    /\ pc' = [pc EXCEPT ![Resize] = "done"]
    /\ UNCHANGED <<turn, mutex, snapshot>>

ResetStep ==
    \/ RecordFirst /\ Lock(Reset, "lockFirst", "waitTurn")
    \/ TakeTurn(Reset, IF RecordFirst THEN "resetting" ELSE "lockAfterTurn")
    \/ Lock(Reset, "lockAfterTurn", "resetting")
    \/ Unlock(Reset, "resetting", "release")
    \/ FinishRun(Reset)

\* Game 2's iteration callback also reads game 1 under its record lock.
\* This query takes no other locks, so its critical section is atomic.
ReadOther(r) ==
    /\ pc[r] = "queryOther" /\ mutex[Game(Reset)] = Free
    /\ pc' = [pc EXCEPT ![r] = "publish"]
    /\ UNCHANGED <<line, turn, mutex, generation, snapshot>>

SearchStep(r) ==
    \/ TakeTurn(r, "split")
    \/ Lock(r, "split", "splitting")
    \/ FinishSplit(r)
    \/ Lock(r, "begin", "readingBegin")
    \/ Unlock(r, "readingBegin", "ready")
    \/ Lock(r, "ready", "preparing")
    \/ Unlock(r, "preparing", "iteration")
    \/ Lock(r, "iteration", "readingIteration")
    \/ Unlock(r, "readingIteration", IF Game(r) = 2 THEN "queryOther" ELSE "publish")
    \/ ReadOther(r)
    \/ Lock(r, "publish", "publishing")
    \/ Unlock(r, "publishing", "final")
    \/ Lock(r, "final", "readingFinal")
    \/ Unlock(r, "readingFinal", "release")
    \/ Unlock(r, "readingFinal", "record")
    \/ Lock(r, "record", "recording")
    \/ Unlock(r, "recording", "release")
    \/ FinishRun(r)

Next ==
    \/ \E a \in Actors : TakePlace(a)
    \/ \E r \in Requests : SearchStep(r)
    \/ Replace
    \/ ResetStep
    \/ (\A a \in Actors : pc[a] = "done") /\ UNCHANGED vars

Spec == Init /\ [][Next]_vars

Active == {r \in Requests : pc[r] \notin {"queued", "waitTurn", "done"}}
KeepsPlace ==
    /\ \A r \in Active : line[Game(r)] = r
    /\ pc[Reset] \notin {"queued", "done"} => line[Game(Reset)] = Reset
KeepsTurn ==
    /\ Cardinality(Active) <= 1 /\ \A r \in Active : turn = r
    /\ pc[Reset] \in {"lockAfterTurn", "resetting", "release"} => turn = Reset
TableStable ==
    \A r \in Active : pc[r] \notin {"split", "splitting"}
                      => snapshot[r] = generation[Game(r)]

\* TLC checks self-deadlocks and wait cycles between games.
NoForeignHolder ==
    \A r \in Requests : pc[r] \in {"begin", "iteration", "final"}
                        => mutex[Game(r)] \in {Free, r}

DoneReleased ==
    \A r \in Actors : pc[r] = "done" =>
        (line[Game(r)] # r /\ turn # r /\ mutex[Game(r)] # r)
=============================================================================
