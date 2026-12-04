module
public import NeuralReversi.Eval.OutputLayer.Arithmetic
public import NeuralReversi.MidgameScoreRange.Domain

@[expose] public section

namespace NeuralReversi.Eval.OutputLayer

def scaledRaw (raw : BitVec 32) : Int :=
  (raw.sshiftRight 6).toInt

def networkScore (raw : BitVec 32) : Int :=
  MidgameScoreRange.evalClamp (scaledRaw raw)

def ScaledScoreContract : Prop :=
  ∀ raw : BitVec 32,
    scaledRaw raw = raw.toInt / 64 ∧
    -33554432 ≤ scaledRaw raw ∧ scaledRaw raw ≤ 33554431

theorem scaledScoreContract_proven : ScaledScoreContract := by
  intro raw
  unfold scaledRaw
  rw [BitVec.toInt_sshiftRight, Int.shiftRight_eq_div_pow]
  have low := BitVec.le_toInt raw
  have high := BitVec.toInt_lt (x := raw)
  exact ⟨rfl, by omega, by omega⟩

def NetworkScoreContract : Prop :=
  ∀ raw : BitVec 32,
    networkScore raw = MidgameScoreRange.evalClamp (raw.toInt / 64) ∧
    MidgameAspiration.FiniteScore (networkScore raw)

theorem networkScoreContract_proven : NetworkScoreContract := by
  intro raw
  unfold networkScore
  refine ⟨?_, MidgameScoreRange.eval_clamp_finite _⟩
  rw [(scaledScoreContract_proven raw).1]

end NeuralReversi.Eval.OutputLayer
