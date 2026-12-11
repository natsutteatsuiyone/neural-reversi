module

@[expose] public section

namespace NeuralReversi.Eval.SmallNetwork

def releaseOffset (modulus ply : Nat) : Nat :=
  if ply ≥ 30 then ply - 30 else modulus - (30 - ply)

/-- The shared input table serves all 20 output layers. Even with debug assertions
    disabled, indexing by the wrapping offset admits exactly plies 30 to 49. -/
def RouteContract : Prop :=
  ∀ modulus ply, 50 ≤ modulus → ply < modulus →
    (releaseOffset modulus ply < 20 ↔ 30 ≤ ply ∧ ply < 50) ∧
    (∀ head, head < 20 → (releaseOffset modulus ply = head ↔ ply = 30 + head))

theorem routeContract_proven : RouteContract := by
  intro modulus ply large below
  unfold releaseOffset
  split <;> exact ⟨by omega, fun _ _ => by omega⟩

end NeuralReversi.Eval.SmallNetwork
