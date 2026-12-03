module
public import NeuralReversi.EndgameSearch.Abdada
public import NeuralReversi.PvsParallel.History

@[expose] public section

namespace NeuralReversi.PvsParallel.HistoryRootMask

open Aspiration (SoundResult Window)
open Bitboard.Moves (X86Config)
open EndgameSearch.Abdada
open History (State Reachable)
open HistoryKernel (Supplies move_upper bestValue_of_wipeout)
open PvsBoardTree (Position GeneratedSquare minimax play)
open PvsMoveLoop (bestValue ChildSearch ScanCalls scoreInf scoreMax)

/-- Best exact score among the main worker's remaining Multi-PV rows. -/
def value (mc : X86Config) (fc : Cutoffs.FlipConfig) (root : Position)
    (remaining : List (GeneratedSquare mc root.val)) : Int :=
  bestValue (fun m => -minimax mc fc (play mc fc root m).val) remaining (-scoreInf)

def retained {M : Type} [DecidableEq M] (remaining helper : List M) : List M :=
  (RootMask.scan (fun m => decide (m ∈ remaining)) [] helper).2

/-- A completed root scan for this candidate list. Its worker may reorder
    the retained moves. Only full-board child results enter the shared
    history model. The restricted root score is returned to this job. -/
inductive Call (mc : X86Config) (fc : Cutoffs.FlipConfig) (root : Position)
    (remaining : List (GeneratedSquare mc root.val)) (workers : Nat) (s : State workers) (w : Fin workers)
    (alpha beta : Int) : Int → Prop where
  | complete (fixed helper order : List (GeneratedSquare mc root.val))
      (reply : ChildSearch (GeneratedSquare mc root.val))
      (distinct : (fixed ++ remaining).Nodup)
      (same : helper.Perm (fixed ++ remaining)) (nonempty : remaining ≠ [])
      (picked : order.Perm (retained remaining helper))
      (window : Window alpha beta)
      (calls : ScanCalls (fun m _ a z r => Supplies (s.Has w) (play mc fc root m).val a z r)
        reply true beta order true alpha (-scoreInf)) :
      Call mc fc root remaining workers s w alpha beta (PvsMoveLoop.scan true reply beta order true alpha (-scoreInf))

  | wipeout (fixed helper : List (GeneratedSquare mc root.val)) (m : GeneratedSquare mc root.val)
      (distinct : (fixed ++ remaining).Nodup) (same : helper.Perm (fixed ++ remaining))
      (present : m ∈ retained remaining helper)
      (wiped : Flip.Dispatch.resultValue fc m.val root.val.player root.val.opponent = root.val.opponent) :
      Call mc fc root remaining workers s w alpha beta scoreMax

theorem Call.sound (call : Call mc fc root remaining workers s w alpha beta score)
    (trace : Reachable mc fc s) :
    SoundResult (value mc fc root remaining) alpha beta score := by
  cases call with
  | complete fixed helper order reply distinct same nonempty picked window calls =>
    have covered := picked.trans (RootMask.contract_proven fixed remaining helper distinct same).2
    have visited : order ≠ [] := fun empty => nonempty (List.perm_nil.mp (empty ▸ covered.symm))
    let moveValue := fun m => -minimax mc fc (play mc fc root m).val
    have result := PvsMoveLoop.selectedContract_proven _ true reply moveValue _ order alpha beta
      visited window (by simp) (fun m _ => move_upper mc fc root m) calls (fun m _ _ _ _ _ win _ ready =>
        by simpa only [moveValue, Int.neg_neg] using ready.sound (fun _ _ _ _ => trace.completed_sound) win)
    rwa [PvsMoveLoop.bestValue_eq_of_same_moves moveValue (-scoreInf) (fun _ => covered.mem_iff)] at result

  | wipeout fixed helper m distinct same present wiped =>
    have included : m ∈ remaining := (RootMask.contract_proven fixed remaining helper distinct same).2.mem_iff.mp present
    rw [value, bestValue_of_wipeout mc fc root remaining m included wiped]
    exact ⟨by decide, by decide, fun _ => Int.le_refl _, fun _ => Int.le_refl _, fun _ _ => rfl⟩

def Contract : Prop :=
  ∀ mc fc root remaining workers s w alpha beta score, Reachable mc fc s →
    Call mc fc root remaining workers s w alpha beta score →
    SoundResult (value mc fc root remaining) alpha beta score

theorem contract_proven : Contract := fun _ _ _ _ _ _ _ _ _ _ trace call => call.sound trace

end NeuralReversi.PvsParallel.HistoryRootMask
