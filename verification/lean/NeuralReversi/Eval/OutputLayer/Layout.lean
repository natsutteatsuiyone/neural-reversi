module

@[expose] public section

namespace NeuralReversi.Eval.OutputLayer

/-- `LO_INPUT_DIMS`: `a1` (32), `a2` (64), then the skip connection `l1_input` (64). -/
def inputDims : Nat := 160

def a2Offset : Nat := 32

def skipOffset : Nat := 96

def SegmentsContract : Prop :=
  a2Offset = 32 ∧ skipOffset = a2Offset + 64 ∧ inputDims = skipOffset + 64 ∧
  (∀ i, i < inputDims → i < a2Offset ∨ (a2Offset ≤ i ∧ i < skipOffset) ∨ skipOffset ≤ i)

theorem segmentsContract_proven : SegmentsContract := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  intro i _
  unfold a2Offset skipOffset
  omega

/-- Every register load of the fused kernels stays inside the `i16` weights (or their NEON byte
    halves) and keeps the alignment of the 64-byte aligned base. -/
def WeightWindowsContract : Prop :=
  (∀ k, k < 5 → 64 * k + 64 ≤ 2 * inputDims) ∧
  (∀ k, k < 10 → 32 * k + 32 ≤ 2 * inputDims) ∧
  (∀ k, k < 10 → 16 * k + 16 ≤ inputDims) ∧
  (∀ k, k < 20 → 2 * (8 * k) + 16 ≤ 2 * inputDims) ∧
  (∀ base k, 64 ∣ base → 64 ∣ base + 64 * k ∧ 32 ∣ base + 32 * k) ∧
  (2 * a2Offset = 64 * 1 ∧ 2 * (a2Offset + 32) = 64 * 2 ∧ 2 * skipOffset = 64 * 3 ∧
    a2Offset = 16 * 2 ∧ skipOffset = 16 * 6)

theorem weightWindowsContract_proven : WeightWindowsContract := by
  unfold WeightWindowsContract inputDims a2Offset skipOffset
  refine ⟨by omega, by omega, by omega, by omega, ?_, by omega⟩
  intro base k aligned
  exact ⟨Nat.dvd_add aligned ⟨k, rfl⟩, Nat.dvd_add (Nat.dvd_trans ⟨2, rfl⟩ aligned) ⟨k, rfl⟩⟩

end NeuralReversi.Eval.OutputLayer
