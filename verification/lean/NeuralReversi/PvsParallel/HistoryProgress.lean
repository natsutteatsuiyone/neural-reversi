module
public import NeuralReversi.PvsParallel.History

@[expose] public section

namespace NeuralReversi.PvsParallel.HistoryProgress

open Bitboard.Moves (X86Config)
open PvsBoardTree (Position GeneratedSquare minimax legalSquares play pass)
open Aspiration (Window)
open PvsMoveLoop (ChildSearch MoveCalls ScanCalls scoreInf)
open History (State Reachable)
open HistoryKernel (LocalStep Supplies)
open Cutoffs (FlipConfig)

/-- Only ordinary completed nodes are added in this witness schedule. -/
private abbrev Keeps (s t : State n) (w : Fin n) :=
  ∀ b a z r, s.Has w b a z r → t.Has w b a z r

private theorem record (hs : Reachable mc fc s) (step : LocalStep mc fc (s.Has w) b a z r) :
    ∃ t, Reachable mc fc t ∧ Keeps s t w ∧ t.Has w b a z r := by
  refine ⟨s.record w ⟨b,a,z,r⟩, .step hs (.complete (.search step)), ?_, ?_⟩
  · intro q lo hi v old
    simp [State.Has, State.record]
    exact .inr old
  · simp [State.Has, State.record]

private abbrev Full (s : State n) (w : Fin n) (mc : X86Config) (fc : FlipConfig) (b : Position) :=
  s.Has w b (-scoreInf) scoreInf (minimax mc fc b)

/-- Build each child in the same execution, retaining certificates for the
    earlier siblings while subsequent siblings complete. -/
private theorem gather {M : Type} (moves : List M) (child : M → Position)
    (s : State n) (w : Fin n) (hs : Reachable mc fc s)
    (one : ∀ m ∈ moves, ∀ (t : State n), Reachable mc fc t →
      ∃ u, Reachable mc fc u ∧ Keeps t u w ∧ Full u w mc fc (child m)) :
    ∃ t, Reachable mc fc t ∧ Keeps s t w ∧ ∀ m ∈ moves, Full t w mc fc (child m) := by
  induction moves generalizing s with
  | nil => exact ⟨s, hs, fun _ _ _ _ h => h, by simp⟩
  | cons m tail ih =>
    obtain ⟨t, ht, retain, head⟩ := one m (by simp) s hs
    obtain ⟨u, hu, keep, rest⟩ := ih t ht (fun x found => one x (List.mem_cons_of_mem _ found))
    refine ⟨u, hu, fun _ _ _ _ h => keep _ _ _ _ (retain _ _ _ _ h), ?_⟩
    intro x found
    rcases List.mem_cons.mp found with rfl | later
    · exact keep _ _ _ _ head
    · exact rest _ later

private theorem fullCalls (mc : X86Config) (fc : FlipConfig) (b : Position) (s : State n) (w : Fin n)
    (moves : List (GeneratedSquare mc b.val)) (first : Bool) (alpha beta best : Int)
    (window : Window alpha beta) (ready : ∀ m ∈ moves, Full s w mc fc (play mc fc b m).val) :
    let reply : ChildSearch (GeneratedSquare mc b.val) := fun m _ _ _ => minimax mc fc (play mc fc b m).val
    ScanCalls (fun m _ a z r => Supplies (s.Has w) (play mc fc b m).val a z r)
      reply true beta moves first alpha best := by
  induction moves generalizing first alpha best with
  | nil => trivial
  | cons m tail ih =>
    have present := ready m List.mem_cons_self
    have answer (a z : Int) (win : Window a z) :
        Supplies (s.Has w) (play mc fc b m).val a z (minimax mc fc (play mc fc b m).val) :=
      ⟨_, _, present, win.lower, win.upper⟩
    refine ⟨?_, ?_⟩
    · dsimp only [MoveCalls]
      split
      · exact answer _ _ (PvsMoveLoop.reflectedWindow window)
      · exact ⟨answer _ _ (PvsMoveLoop.scoutWindow window),
          fun _ => answer _ _ (PvsMoveLoop.reflectedWindow window)⟩
    · let reply : ChildSearch (GeneratedSquare mc b.val) := fun m _ _ _ => minimax mc fc (play mc fc b m).val
      let r := PvsMoveLoop.moveScore true first reply m alpha beta
      change match PvsMoveLoop.nextScanState true beta alpha best r with
        | none => True
        | some (a, k) => ScanCalls _ reply true beta tail false a k
      cases next : PvsMoveLoop.nextScanState true beta alpha best r with
      | none => trivial
      | some pair =>
        obtain ⟨a,k⟩ := pair
        have nextWindow : Window a beta := by
          unfold PvsMoveLoop.nextScanState at next
          split at next
          · split at next
            · split at next
              · cases next; exact ⟨by have := window.lower; omega, by omega, window.upper⟩
              · contradiction
            · cases next; exact window
          · cases next; exact window
        exact ih false a k nextWindow (fun x found => ready x (List.mem_cons_of_mem _ found))

private theorem compute (mc : X86Config) (fc : FlipConfig) (b : Position)
    (s : State n) (w : Fin n) (hs : Reachable mc fc s) :
    ∃ t, Reachable mc fc t ∧ Keeps s t w ∧ Full t w mc fc b := by
  have window : Window (-scoreInf) scoreInf := ⟨by decide, by decide, by decide⟩
  cases legal : legalSquares mc b.val with
  | nil =>
    cases mobile : Board.hasLegalMoves mc (pass b).val with
    | false =>
      rw [show (∃ t, Reachable mc fc t ∧ Keeps s t w ∧ Full t w mc fc b) ↔
          ∃ t, Reachable mc fc t ∧ Keeps s t w ∧ t.Has w b (-scoreInf) scoreInf (256 * Board.AwardedScore b.val) by
            simp only [Full, PvsBoardTree.terminal_value mc fc b legal mobile]]
      exact record hs (.terminal b _ _ legal mobile)
    | true =>
      obtain ⟨t, ht, keep, child⟩ := compute mc fc (pass b) s w hs
      have passed : t.Has w (pass b) (-scoreInf) (-(-scoreInf)) (minimax mc fc (pass b)) := by
        simpa using child
      obtain ⟨u, hu, retain, root⟩ := record ht (.forcedPass b (-scoreInf) scoreInf _ window legal mobile passed)
      exact ⟨u, hu, fun _ _ _ _ h => retain _ _ _ _ (keep _ _ _ _ h),
        by simpa only [Full, PvsBoardTree.minimax_pass mc fc b legal mobile] using root⟩
  | cons m tail =>
    let child := fun move => (play mc fc b move).val
    obtain ⟨t, ht, keep, ready⟩ := gather (m :: tail) child s w hs (fun move _ u hu =>
      compute mc fc (child move) u w hu)
    let reply : ChildSearch (GeneratedSquare mc b.val) := fun move _ _ _ => minimax mc fc (child move)
    have step := LocalStep.moves (mc := mc) (fc := fc) (done := t.Has w) b true (-scoreInf) scoreInf
      (m :: tail) reply (by simp) (by rw [legal]) window (by simp)
      (fullCalls mc fc b t w (m :: tail) true _ _ _ window ready)
    obtain ⟨u, hu, retain, root⟩ := record ht step
    have result := hu.completed_sound root
    have exactScore := result.exact result.lower result.upper
    exact ⟨u, hu, fun _ _ _ _ h => retain _ _ _ _ (keep _ _ _ _ h), by simpa only [Full, ← exactScore] using root⟩
termination_by Board.playRank mc b.val
decreasing_by
  · exact Board.legalCheckedStep_strict mc (.pass ⟨PvsBoardTree.stuck_of_nil legal, mobile⟩) b.property
  · exact (play mc fc b _).property

/-- For every well-formed board and any chosen worker, there exists a finite
    modeled execution from empty state completing its full-window root. The
    witness constructs terminal, pass and legal-child results bottom-up. It
    does not assume an evaluator for unknown leaves or scheduler fairness. -/
def Contract : Prop :=
  ∀ n (w : Fin n) mc fc (b : Position), ∃ s : State n,
    Reachable mc fc s ∧ s.Has w b (-scoreInf) scoreInf (minimax mc fc b)

theorem contract_proven : Contract := by
  intro n w mc fc b
  obtain ⟨s, trace, _, result⟩ := compute mc fc b (State.empty n) w .empty
  exact ⟨s, trace, result⟩

end NeuralReversi.PvsParallel.HistoryProgress
