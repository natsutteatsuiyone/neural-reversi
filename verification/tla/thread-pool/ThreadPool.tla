---------------------------- MODULE ThreadPool ----------------------------
EXTENDS Integers, FiniteSets, Sequences, TLC

CONSTANTS
    N,
    MaxSearches,
    Mutant

ASSUME N >= 2 /\ MaxSearches >= 1

MainId == 0
Workers == 1..(N - 1)
Threads == 0..(N - 1)
CallerId == N
AllActors == Threads \cup {CallerId}
NONE == -1
SearchKinds == {"Midgame", "Endgame", "MidToEnd"}
Messages == SearchKinds \cup {"Exit"}
WorkModes == {"idle", "Midgame", "Endgame"}

(* --algorithm ThreadPool

variables
    thinking = FALSE,
    msgQueue = <<>>,
    result = "pending",
    searchesSent = 0,
    searching = [t \in Threads |-> FALSE],
    helperJob = [w \in Workers |-> "idle"],
    hasJob = [w \in Workers |-> FALSE],
    helperJobAborted = [w \in Workers |-> FALSE],
    failed = [w \in Workers |-> FALSE],
    workMode = [w \in Workers |-> "idle"],
    phase = "idle",
    sleeping = [w \in Workers |-> FALSE],
    exitFlag = [w \in Workers |-> FALSE],
    exited = [t \in Threads |-> FALSE],
    exiting = FALSE,
    exitOwner = NONE,
    joining = [a \in AllActors |-> NONE],
    holdsRef = [a \in AllActors |-> (a = CallerId)];

define
    RefCount == Cardinality({a \in AllActors : holdsRef[a]})
    OtherRefs(a) == {x \in AllActors : x # a /\ holdsRef[x]}

    TypeOK ==
        /\ thinking \in BOOLEAN
        /\ msgQueue \in Seq(Messages)
        /\ Len(msgQueue) <= 2
        /\ result \in {"pending", "ok", "panic"}
        /\ searchesSent \in 0..MaxSearches
        /\ searching \in [Threads -> BOOLEAN]
        /\ helperJob \in [Workers -> WorkModes]
        /\ hasJob \in [Workers -> BOOLEAN]
        /\ helperJobAborted \in [Workers -> BOOLEAN]
        /\ failed \in [Workers -> BOOLEAN]
        /\ workMode \in [Workers -> WorkModes]
        /\ phase \in WorkModes
        /\ sleeping \in [Workers -> BOOLEAN]
        /\ exitFlag \in [Workers -> BOOLEAN]
        /\ exited \in [Threads -> BOOLEAN]
        /\ exiting \in BOOLEAN
        /\ exitOwner \in AllActors \cup {NONE}
        /\ joining \in [AllActors -> Threads \cup {NONE}]
        /\ holdsRef \in [AllActors -> BOOLEAN]

    \* Once wake_workers() finishes and a search phase begins, thinking stays TRUE
    \* and no worker sleeps until the search finishes.
    WorkersAwakeDuringSearch ==
        phase # "idle" => thinking /\ (\A w \in Workers : ~sleeping[w])

    JobsMatchPhase ==
        \A w \in Workers :
            /\ helperJob[w] \in {"idle", phase}
            /\ workMode[w] \in {"idle", phase}
            /\ (helperJob[w] # "idle" => workMode[w] = "idle")

    JobFlagMatchesSlot == \A w \in Workers : hasJob[w] = (helperJob[w] # "idle")

    FailedWorkersIdle ==
        \A w \in Workers : failed[w] => ~searching[w] /\ helperJob[w] = "idle" /\ workMode[w] = "idle"

    MainLivesUntilShutdown == exited[MainId] => exiting

    \* ThreadPool::exit() never begins while any Arc<ThreadPool> reference is held.
    NoExitWhileRefHeld ==
        exiting => RefCount = 0

    \* No search or helper job is active or starts once exit begins.
    NoUseAfterExit ==
        exiting =>
            /\ ~thinking
            /\ ~searching[MainId]
            /\ \A w \in Workers : ~searching[w] /\ workMode[w] = "idle" /\ helperJob[w] = "idle"

    \* A thread never attempts to join() itself during shutdown.
    NoSelfJoin ==
        \A t \in Threads : joining[t] # t

    \* Liveness: once all searches finish and the external ref is dropped, every
    \* thread in the pool reaches the exited state.
    AllExited == \A t \in Threads : exited[t]
    EventuallyExits == <>AllExited
end define;

procedure RunExit()
variables j = 0;
begin
EX_Enter:
    exiting := TRUE;
    exitOwner := self;
    j := 1;
EX_Notify:
    while j < N do
        exitFlag[j] := TRUE;
        if Mutant # "exit_skips_notify" then
            sleeping[j] := FALSE;
        end if;
        j := j + 1;
    end while;
EX_Send:
    if Mutant # "exit_skips_main_msg" then
        msgQueue := Append(msgQueue, "Exit");
    end if;
    j := 0;
EX_JoinLoop:
    while j < N do
        if Mutant = "drop_last_ref_self_join" \/ j # self then
            joining[self] := j;
EX_JoinWait:
            await exited[j];
            joining[self] := NONE;
        end if;
EX_Next:
        j := j + 1;
    end while;
EX_Done:
    return;
end procedure;

fair process Caller = CallerId
begin
C_Loop:
    if searchesSent < MaxSearches then
        either
            with k \in SearchKinds do
                holdsRef[MainId] := TRUE;
                msgQueue := Append(msgQueue, k);
                searchesSent := searchesSent + 1;
            end with;
            goto C_AfterSend;
        or
            goto C_DropRef;
        end either;
    else
        goto C_DropRef;
    end if;
C_AfterSend:
    either
        await result # "pending";
        result := "pending";
        goto C_Loop;
    or
        goto C_DropRef;
    end either;
C_DropRef:
    holdsRef[CallerId] := FALSE;
    if Mutant = "exit_before_zero_refs" \/ OtherRefs(CallerId) = {} then
        call RunExit();
    end if;
C_Done:
    skip;
end process;

fair process Main = MainId
variables curMsg = "Exit", worker = 1;
begin
M_Recv:
    await Len(msgQueue) > 0;
    curMsg := Head(msgQueue);
    msgQueue := Tail(msgQueue);
    if curMsg = "Exit" then
        goto M_Exit;
    else
        searching[MainId] := TRUE;
        thinking := TRUE;
        worker := 1;
    end if;
M_Wake:
    while worker < N do
        if Mutant # "start_skips_wake" then
            sleeping[worker] := FALSE;
        end if;
        worker := worker + 1;
    end while;
M_Dispatch:
    phase := IF curMsg = "Endgame" THEN "Endgame" ELSE "Midgame";
M_Book:
    worker := 1;
M_BookNext:
    while worker < N do
        \* Under Thread::worker mutex: book slot and notify worker_wake.
        if (~failed[worker] /\ ~exitFlag[worker]) \/ Mutant = "rebook_failed_worker" then
            helperJob[worker] := phase;
            if Mutant # "book_skips_fast_flag" then
                hasJob[worker] := TRUE;
            end if;
            searching[worker] := TRUE;
            sleeping[worker] := FALSE;
        end if;
        worker := worker + 1;
    end while;
M_StopHelpers:
    if Mutant = "skip_drain_before_endgame" /\ curMsg = "MidToEnd" /\ phase = "Midgame" then
        goto M_Handoff;
    end if;
M_StartAbort:
    worker := 1;
M_AbortNext:
    while worker < N do
        helperJobAborted[worker] := TRUE;
        worker := worker + 1;
    end while;
M_StartWait:
    worker := 1;
M_WaitNext:
    while worker < N do
        await ~searching[worker];
        helperJobAborted[worker] := FALSE;
        worker := worker + 1;
    end while;
    if curMsg = "MidToEnd" /\ phase = "Midgame" then
        goto M_Handoff;
    end if;
M_EndPhase:
    phase := "idle";
    goto M_FinishSearch;
M_Handoff:
    phase := "Endgame";
    goto M_Book;
M_FinishSearch:
    if Mutant # "drop_pool_before_finish_search" then
        searching[MainId] := FALSE;
    end if;
    if Mutant # "drop_pool_before_clear_thinking" then
        thinking := FALSE;
    end if;
    holdsRef[MainId] := FALSE;
    if OtherRefs(MainId) = {} then
        call RunExit();
    end if;
M_SendResult:
    if Mutant = "drop_pool_before_finish_search" then
        searching[MainId] := FALSE;
    end if;
    if Mutant = "drop_pool_before_clear_thinking" then
        thinking := FALSE;
    end if;
    either
        result := "ok";
        goto M_Recv;
    or
        result := "panic";
        if Mutant = "panic_exits_main" then
            goto M_Exit;
        else
            goto M_Recv;
        end if;
    end either;
M_Exit:
    exited[MainId] := TRUE;
end process;

fair process Worker \in Workers
begin
W_Loop:
    \* Lock-free fast path: check exit, has_job, and thinking.
    if Mutant # "worker_ignores_exit_flag" /\ exitFlag[self] then
        goto W_Exit;
    elsif hasJob[self] then
        goto W_TakeJob;
    elsif ~thinking then
        goto W_SleepCheck;
    else
        await hasJob[self] \/ ~thinking \/ exitFlag[self];
        goto W_Loop;
    end if;
W_TakeJob:
    \* Only this worker removes a booked job. Recheck shutdown under the lock.
    if Mutant # "worker_ignores_exit_flag" /\ exitFlag[self] then
        goto W_Exit;
    else
        hasJob[self] := FALSE;
        workMode[self] := helperJob[self];
        helperJob[self] := "idle";
        goto W_RunHelper;
    end if;
W_SleepCheck:
    \* Under Thread::worker mutex: re-check exit, slot.job, and thinking;
    \* otherwise wait on worker_wake.
    if Mutant # "worker_ignores_exit_flag" /\ exitFlag[self] then
        goto W_Exit;
    elsif helperJob[self] # "idle" then
        workMode[self] := helperJob[self];
        helperJob[self] := "idle";
        hasJob[self] := FALSE;
        goto W_RunHelper;
    elsif (~thinking \/ Mutant = "sleep_ignores_thinking") /\ ~exitFlag[self] then
        sleeping[self] := TRUE;
        goto W_Wait;
    else
        goto W_Loop;
    end if;
W_Wait:
    await ~sleeping[self];
    goto W_SleepCheck;
W_RunHelper:
    either
        holdsRef[self] := TRUE;
    or
        skip;
    end either;
W_Execute:
    either
        await helperJobAborted[self];
    or
        skip;
    or
        goto W_Unwind;
    end either;
W_FinishJob:
    workMode[self] := "idle";
    searching[self] := FALSE;
    goto W_DropJob;
W_Unwind:
    failed[self] := TRUE;
    workMode[self] := "idle";
    if Mutant # "panic_keeps_searching" then
        searching[self] := FALSE;
    end if;
W_DropJob:
    \* The job closure may own a pool reference until the worker drops it.
    if holdsRef[self] then
        holdsRef[self] := FALSE;
        if OtherRefs(self) = {} then
            call RunExit();
        end if;
    end if;
W_AfterDrop:
    if failed[self] then
        goto W_Exit;
    else
        goto W_Loop;
    end if;
W_Exit:
    exited[self] := TRUE;
end process;

end algorithm; *)
\* BEGIN TRANSLATION
\* END TRANSLATION
=============================================================================
