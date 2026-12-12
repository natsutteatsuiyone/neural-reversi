module
public import NeuralReversi.Board.Counting

@[expose] public section

namespace NeuralReversi.Engine.Admission
open Board

def accepts (empty : Nat) : Bool := decide (empty ≤ 60)

def poolSize (cpus : Nat) (requested : Option Nat) : Nat :=
  min 64 (max 1 (min (requested.getD cpus) cpus))

/-- A successful checked atomic update returns the old value and publishes its successor.
    At exhaustion the update fails before publishing or issuing an ID. -/
def allocate (next : Nat) : Option (Nat × Nat) :=
  if next + 1 < 2 ^ 64 then some (next, next + 1) else none

/-- Newest first, in atomic modification order across engines. Closing a game
    does not erase the issuance from the history. -/
inductive Issued : Nat → List (Nat × Nat) → Prop where
  | initial : Issued 0 []
  | issue {next history id after} (owner : Nat) (prior : Issued next history)
      (success : allocate next = some (id, after)) :
      Issued after ((owner, id) :: history)

theorem fresh {next history} (h : Issued next history) :
    (history.map Prod.snd).Nodup ∧ (∀ id ∈ history.map Prod.snd, id < next) ∧
      next < 2 ^ 64 := by
  induction h with
  | initial => simp
  | @issue next history id after owner _ success ih =>
    unfold allocate at success
    split at success
    · simp only [Option.some.injEq, Prod.mk.injEq] at success
      obtain ⟨rfl, rfl⟩ := success
      simp only [List.map_cons, List.nodup_cons, List.mem_cons]
      refine ⟨⟨fun mem => Nat.lt_irrefl _ (ih.2.1 _ mem), ih.1⟩, ?_, by assumption⟩
      intro i mem
      rcases mem with rfl | old
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt (ih.2.1 i old)
    · contradiction

def Contract : Prop :=
  (∀ b : Board, wellFormed b →
    (accepts (emptyCount b).toNat = true ↔
      4 ≤ (playerCount b).toNat + (opponentCount b).toNat)) ∧
  (∀ cpus requested, 0 < cpus →
    let size := poolSize cpus requested
    1 ≤ size ∧ size ≤ cpus ∧ size ≤ 64 ∧
      size = min (max 1 (requested.getD cpus)) (min cpus 64)) ∧
  (∀ next history, Issued next history →
    (history.map Prod.snd).Nodup ∧ next < 2 ^ 64) ∧
  (∀ next, allocate next = none ↔ 2 ^ 64 - 1 ≤ next)

theorem contract_proven : Contract := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro b disjoint
    have counts := countConservation_proven b disjoint
    simp only [accepts, decide_eq_true_eq]
    omega
  · intro cpus requested positive
    unfold poolSize
    omega
  · intro next history h
    exact ⟨(fresh h).1, (fresh h).2.2⟩
  · intro next
    unfold allocate
    split <;> simp <;> omega

end NeuralReversi.Engine.Admission
