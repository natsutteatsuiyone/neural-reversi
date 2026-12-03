module
public import NeuralReversi.PvsParallel.HistoryProgress
public import NeuralReversi.PvsParallel.HistoryRootMask

@[expose] public section

namespace NeuralReversi.PvsParallel.RootEpochResult

open Aspiration (SoundResult Window)
open Bitboard.Moves (X86Config)
open PvsBoardTree (Position GeneratedSquare minimax)
open History (State Reachable)

/-- A later Multi-PV line has its own objective on the remaining root moves. -/
inductive Target (mc : X86Config) (root : Position) where
  | full
  | remaining (moves : List (GeneratedSquare mc root.val))

def Target.value (fc : Cutoffs.FlipConfig) : Target mc root → Int
  | .full => minimax mc fc root
  | .remaining moves => HistoryRootMask.value mc fc root moves

def Target.Completed (s : State workers) (fc : Cutoffs.FlipConfig) (w : Fin workers)
    (a b score : Int) : Target mc root → Prop
  | .full => s.Has w root a b score
  | .remaining moves => HistoryRootMask.Call mc fc root moves workers s w a b score

theorem Target.completed_sound (target : Target mc root) (trace : Reachable mc fc s)
    (done : target.Completed s fc w a b score) : SoundResult (target.value fc) a b score := by
  cases target with
  | full => exact trace.completed_sound done
  | remaining moves => exact HistoryRootMask.Call.sound done trace

structure Job (mc : X86Config) (root : Position) where
  target : Target mc root
  alpha : Int
  beta : Int

structure Completion (workers : Nat) where
  epoch : Nat
  worker : Fin workers
  score : Int

/-- A single finite interleaving of search and submission events. A report
    takes its score from the submitting worker at that point in the trace.
    Later cancellations may clear that worker's completed frames. -/
inductive Reports (mc : X86Config) (fc : Cutoffs.FlipConfig) (root : Position) (workers : Nat)
    (jobs : Nat → Job mc root) : State workers → List (Completion workers) → Prop where
  | start : Reports mc fc root workers jobs (State.empty workers) []
  | advance : Reports mc fc root workers jobs s arrivals → History.Step mc fc s w next →
      Reports mc fc root workers jobs next arrivals
  | submit (c : Completion workers) : Reports mc fc root workers jobs s arrivals →
      (jobs c.epoch).target.Completed s fc c.worker (jobs c.epoch).alpha (jobs c.epoch).beta c.score →
      Reports mc fc root workers jobs s (arrivals ++ [c])

theorem Reports.reachable (run : Reports mc fc root workers jobs s arrivals) : Reachable mc fc s := by
  induction run with
  | start => exact .empty
  | advance _ act ih => exact .step ih act
  | submit _ _ _ ih => exact ih

theorem Reports.before_first {s : State workers} (run : Reachable mc fc s) (jobs : Nat → Job mc root) :
    Reports mc fc root workers jobs s [] := by
  induction run with
  | empty => exact .start
  | step _ act ih => exact .advance ih act

theorem Reports.score_sound (run : Reports mc fc root workers jobs s arrivals) (c : Completion workers)
    (seen : c ∈ arrivals) :
    SoundResult ((jobs c.epoch).target.value fc) (jobs c.epoch).alpha (jobs c.epoch).beta c.score := by
  induction run with
  | start => simp at seen
  | advance _ _ ih => exact ih seen
  | submit packet past complete ih =>
    rcases List.mem_append.mp seen with earlier | added
    · exact ih earlier
    · obtain rfl := List.mem_singleton.mp added
      exact (jobs c.epoch).target.completed_sound past.reachable complete

/-- Mutex order of completion attempts for one exact root epoch.
    The board is fixed for a solve. An epoch identifies one immutable set of
    candidates and one search window. The physical word identifying a job
    cannot be reused while an old participant can still submit a result. -/
structure Race (mc : X86Config) (fc : Cutoffs.FlipConfig) (root : Position) (target : Target mc root)
    (workers epoch : Nat) (alpha beta : Int) where
  jobs : Nat → Job mc root
  current : jobs epoch = ⟨target, alpha, beta⟩
  finalState : State workers
  arrivals : List (Completion workers)
  schedule : Reports mc fc root workers jobs finalState arrivals
  aborted : Bool

/-- When a helper wins, the main worker reads its outcome. When the main
    worker wins, it returns its own score. Both select the first matching
    completion in mutex order. An aborted trial or a finite prefix without
    a winner cannot supply a score to the aspiration loop. -/
def Race.trial (r : Race mc fc root target workers epoch alpha beta) :
    Aspiration.Trial (Option (Fin workers)) :=
  if r.aborted then ⟨0, none, true⟩
  else match r.arrivals.find? (fun c => c.epoch == epoch) with
    | none => ⟨0, none, true⟩
    | some c => ⟨c.score, some c.worker, false⟩

theorem Race.trial_sound (r : Race mc fc root target workers epoch alpha beta)
    (ok : r.trial.aborted = false) :
    SoundResult (Target.value fc target) alpha beta r.trial.score := by
  cases aborted : r.aborted with
  | true => simp [Race.trial, aborted] at ok
  | false =>
    cases found : r.arrivals.find? (fun c => c.epoch == epoch) with
    | none => simp [Race.trial, aborted, found] at ok
    | some c =>
      have selected : (c.epoch == epoch) = true :=
        List.find?_some (p := fun (x : Completion workers) => x.epoch == epoch) found
      have same : c.epoch = epoch := eq_of_beq selected
      have completed := r.schedule.score_sound c (List.mem_of_find?_eq_some found)
      simpa [same, r.current, Race.trial, aborted, found] using completed

/-- Every chosen worker can actually report the full-window minimax value
    in a finite modeled execution beginning with the empty shared table. -/
theorem fullWindowWinner (mc : X86Config) (fc : Cutoffs.FlipConfig) (root : Position)
    (w : Fin workers) :
    ∃ r : Race mc fc root .full workers 0 (-32767) 32767,
      r.trial = ⟨minimax mc fc root, some w, false⟩ := by
  obtain ⟨s, run, done⟩ := HistoryProgress.contract_proven workers w mc fc root
  let jobs := fun (_ : Nat) => (⟨.full, -32767, 32767⟩ : Job mc root)
  let packet : Completion workers := ⟨0, w, minimax mc fc root⟩
  have reports := Reports.submit (jobs := jobs) packet (Reports.before_first run jobs) done
  exact ⟨⟨jobs, rfl, s, [packet], reports, false⟩, rfl⟩

abbrev Races (mc : X86Config) (fc : Cutoffs.FlipConfig) (root : Position)
    (target : Target mc root) (workers : Nat) :=
  ∀ (epoch : Nat) (alpha beta : Int), Race mc fc root target workers epoch alpha beta

def trials (runs : Races mc fc root target workers) : Aspiration.Trials (Option (Fin workers)) :=
  fun epoch alpha beta => (runs epoch alpha beta).trial

/-- For any finite budget of exact aspiration attempts, an accepted epoch
    returns the minimax value of its candidate set. All attempts may have different
    winners, and any non-winning worker may stop. -/
def Contract : Prop :=
  ∀ mc fc root target workers (runs : Races mc fc root target workers) fuel alpha beta delta result,
    Window alpha beta → 0 < delta →
    Aspiration.runWith (trials runs) fuel 0 alpha beta delta = some result →
    result.trial.score = Target.value fc target

theorem contract_proven : Contract := by
  intro mc fc root target workers runs fuel alpha beta delta result window positive accepted
  have w := Aspiration.runWith_witness (trials runs) window positive accepted
  have live : (runs result.index result.alpha result.beta).trial.aborted = false := by
    simpa only [w.source, trials] using w.completed
  have correct : SoundResult (Target.value fc target) result.alpha result.beta result.trial.score := by
    rw [w.source]
    exact (runs result.index result.alpha result.beta).trial_sound live
  exact correct.exact w.inside.1 w.inside.2

/-- Starting with an arbitrary valid window, the endgame delta of one disc
    suffices for acceptance within eleven completed attempts. This makes no
    progress assumption about a worker that loses a race. -/
def CompletedAttemptsContract : Prop :=
  ∀ mc fc root workers (runs : Races mc fc root .full workers) alpha beta,
    Window alpha beta →
    (∀ i a b, Window a b → (runs i a b).trial.aborted = false) →
    ∃ result, Aspiration.runWith (trials runs) 11 0 alpha beta 256 = some result ∧
      result.trial.score = minimax mc fc root

theorem completedAttemptsContract_proven : CompletedAttemptsContract := by
  intro mc fc root workers runs alpha beta window completed
  have range := PvsMoveLoop.minimax_range (PvsBoardTree.build mc fc root)
  change -16384 ≤ minimax mc fc root ∧ minimax mc fc root ≤ 16384 at range
  obtain ⟨result, accepted, _, score⟩ :=
    Aspiration.acceptedContract_proven _ (trials runs) (minimax mc fc root) alpha beta
      (fun i a b _ live => (runs i a b).trial_sound live) (by omega) (by omega) window completed
  exact ⟨result, accepted, score⟩

end NeuralReversi.PvsParallel.RootEpochResult
