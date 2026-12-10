module

@[expose] public section

namespace NeuralReversi.Eval.SmallNetwork

def releaseOffset (modulus ply : Nat) : Nat :=
  if ply ≥ 30 then ply - 30 else modulus - (30 - ply)

/-- `output_weights[ply - ENDGAME_START_PLY]` and
    `input_layers[(ply - ENDGAME_START_PLY) / INPUT_LAYER_SEGMENT_SIZE]`: with the debug
    assertions compiled out the wrapping subtraction still admits exactly plies 30 to 59. -/
def RouteContract : Prop :=
  ∀ modulus ply, 60 ≤ modulus → ply < modulus →
    (releaseOffset modulus ply / 10 < 3 ↔ 30 ≤ ply ∧ ply < 60) ∧
    (releaseOffset modulus ply / 10 < 3 →
      releaseOffset modulus ply = ply - 30 ∧ releaseOffset modulus ply < 30 ∧
      ∀ bank, releaseOffset modulus ply / 10 = bank ↔
        30 + 10 * bank ≤ ply ∧ ply < 30 + 10 * (bank + 1))

theorem routeContract_proven : RouteContract := by
  intro modulus ply large below
  unfold releaseOffset
  split
  · refine ⟨by omega, fun bankOk => ⟨rfl, by omega, fun _ => by omega⟩⟩
  · exact ⟨by omega, by omega⟩

end NeuralReversi.Eval.SmallNetwork
