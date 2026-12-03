module
public import NeuralReversi.PrincipalVariation.Buffer

@[expose] public section

namespace NeuralReversi.PrincipalVariation

def reSearch (alpha scout : Int) : Bool := decide (alpha < -scout)

def serialChild (root first aborted : Bool) (alpha scout wide : Int)
    (previous completed : Buffer) : Option Buffer :=
  let widened := first || reSearch alpha scout
  let score := if widened then -wide else -scout
  if !aborted && ((root && first) || decide (alpha < score)) then
    some (if widened then completed else previous)
  else none

def SerialContract : Prop :=
  ∀ (root first aborted : Bool) (alpha scout wide : Int) (previous completed carried : Buffer),
    (aborted = true → serialChild root first aborted alpha scout wide previous completed = none) ∧
    (serialChild root first aborted alpha scout wide previous completed = some carried →
      (first = true ∨ reSearch alpha scout = true) ∧ carried = completed)

theorem serialContract_proven : SerialContract := by
  intro root first aborted alpha scout wide previous completed carried
  refine ⟨fun stopped => by simp [serialChild, stopped], ?_⟩
  intro got
  by_cases searched : (first || reSearch alpha scout) = true
  · refine ⟨by simpa only [Bool.or_eq_true] using searched, ?_⟩
    unfold serialChild at got
    simp only [searched, ite_true] at got
    split at got
    · exact (Option.some.inj got).symm
    · cases got
  · have noSearch := (Bool.or_eq_false_iff.mp (Bool.eq_false_iff.mpr searched))
    have low : -scout ≤ alpha := by simpa [reSearch, Int.not_lt] using noSearch.2
    simp [serialChild, noSearch.1, noSearch.2, Int.not_lt_of_ge low] at got

end NeuralReversi.PrincipalVariation
