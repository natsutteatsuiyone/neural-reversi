------------------------------- MODULE GgsPlay -------------------------------
EXTENDS Naturals, Sequences
CONSTANTS Boards, TerminalBoard, MaxStarts, Mutant
ASSUME /\ Boards \subseteq Nat /\ 0 \notin Boards /\ Boards # {}
       /\ TerminalBoard \in Nat \ (Boards \cup {0})
       /\ MaxStarts \in Nat \ {0}

\* One admitted ordinary game or one synchro child, indexed by its full ID.
\* tickets[i] is the board captured by the ith worker, or 0 after its callback.
\* Removing a worker from the session's slot does not cancel its queued callback.
VARIABLES life, slot, playedBoard, failed, tickets,
          ownBoard, disposition, authorized, actual, expected
vars == <<life, slot, playedBoard, failed, tickets,
          ownBoard, disposition, authorized, actual, expected>>

Init ==
    /\ life = "absent" /\ slot = 0 /\ playedBoard = 0 /\ failed = FALSE
    /\ tickets = <<>>
    /\ ownBoard = 0 /\ disposition = "fresh" /\ authorized = 0
    /\ actual = "none" /\ expected = "none"

\* ownBoard, disposition and authorized observe snapshots and command history.
\* They are never consulted by the modeled Rust handlers.
NoCommand == /\ actual' = "none" /\ expected' = "none"

Admit ==
    /\ life = "absent" /\ life' = "live" /\ NoCommand
    /\ UNCHANGED <<slot, playedBoard, failed, tickets, ownBoard, disposition, authorized>>

EndGame(nextLife) ==
    /\ life # "absent" /\ life' = nextLife
    /\ slot' = 0 /\ playedBoard' = 0 /\ failed' = FALSE
    /\ ownBoard' = 0 /\ disposition' = "fresh" /\ authorized' = 0
    /\ UNCHANGED tickets /\ NoCommand

Snapshot(board, ours) ==
    /\ life # "absent"
    /\ LET accepts == life = "live" \/ Mutant = "forget_child_end"
           duplicate == ours /\ playedBoard = board /\ Mutant # "ignore_played_board"
           retire == IF slot = 0 THEN FALSE
                     ELSE (tickets[slot] # board /\
                           (Mutant # "ignore_board_change" \/ board = TerminalBoard)) \/
                          (~ours /\ Mutant # "keep_search_on_opponent_turn")
           retained == IF accepts /\ ~duplicate /\ retire THEN 0 ELSE slot
           start == accepts /\ ~duplicate /\ ours /\ retained = 0 /\
                    (board # TerminalBoard \/ Mutant = "search_terminal_board") /\
                    (~failed \/ Mutant = "retry_after_resign")
           id == Len(tickets) + 1
           playableTurn == ours /\ board # TerminalBoard
           sameTurn == playableTurn /\ ownBoard = board
           needSearch == life = "live" /\ playableTurn /\ disposition # "resigned" /\
                         ~(sameTurn /\ (authorized # 0 \/ disposition = "played"))
       IN /\ start => id <= MaxStarts
          /\ slot' = IF start THEN id ELSE retained
          /\ tickets' = IF start THEN Append(tickets, board) ELSE tickets
          /\ playedBoard' = IF accepts /\ ~duplicate THEN 0 ELSE playedBoard
          /\ actual' = IF start THEN "start" ELSE "none"
          /\ expected' = IF needSearch THEN "start" ELSE "none"
          /\ ownBoard' = IF life = "live" /\ playableTurn THEN board ELSE 0
          /\ disposition' = IF disposition = "resigned" \/ sameTurn
                            THEN disposition ELSE "fresh"
          /\ authorized' = IF life # "live" THEN 0
                           ELSE IF needSearch THEN id
                           ELSE IF sameTurn THEN authorized ELSE 0
    /\ UNCHANGED <<life, failed>>

\* For unique search IDs the retired-set check followed by take_current_search
\* accepts exactly the current slot. Worker outcomes arrive in any order.
Finish(id, outcome) ==
    /\ tickets[id] # 0
    /\ LET current == slot = id \/ (Mutant = "accept_replaced_worker" /\ slot # 0)
           command == IF ~current \/ (outcome = "pass" /\ Mutant = "drop_pass")
                      THEN "none" ELSE outcome
       IN /\ actual' = command
          /\ expected' = IF authorized = id THEN outcome ELSE "none"
          /\ slot' = IF current THEN 0 ELSE slot
          /\ playedBoard' = IF command \in {"move", "pass"} THEN tickets[id] ELSE playedBoard
          /\ failed' = (failed \/ command = "resign")
          /\ authorized' = IF authorized = id THEN 0 ELSE authorized
          /\ disposition' = IF authorized # id THEN disposition
                            ELSE IF outcome = "resign" THEN "resigned" ELSE "played"
    /\ tickets' = [tickets EXCEPT ![id] = 0]
    /\ UNCHANGED <<life, ownBoard>>

\* Server errors and a supported unavailable state clear the duplicate marker;
\* neither invalidates a move worker. Ponder and refresh commands are projected out.
AllowRetry ==
    /\ life = "live" /\ playedBoard' = 0
    /\ disposition' = IF disposition = "played" THEN "fresh" ELSE disposition
    /\ UNCHANGED <<life, slot, failed, tickets, ownBoard, authorized>> /\ NoCommand

Next ==
    \/ Admit
    \/ EndGame("absent")
    \/ life = "live" /\ EndGame("endedChild")
    \/ \E board \in Boards \cup {TerminalBoard}, ours \in BOOLEAN : Snapshot(board, ours)
    \/ \E id \in DOMAIN tickets, outcome \in {"move", "pass", "resign"} : Finish(id, outcome)
    \/ AllowRetry

Spec == Init /\ [][Next]_vars

StartOnEligibleSnapshot == (actual = "start") = (expected = "start")
WorkerOnCurrentBoard == life = "live" /\ slot # 0 => tickets[slot] = ownBoard
CurrentResultOnly == actual \in {"move", "pass", "resign"} => actual = expected
CurrentResultDelivered == expected \in {"move", "pass", "resign"} => actual = expected

=============================================================================
