module
public import NeuralReversi.Eval.Activations
public import NeuralReversi.Eval.OutputLayer.Score

@[expose] public section

namespace NeuralReversi.Eval.LayerStack

open LinearLayer (sumPrefix DotKernel)
open Activations (Backend)

/-- One `LayerStack` in file order: row-major `i8` matrices with their `i32` biases
    (`L1 64->16`, `L2 32->32`) and the `i16` output weights over 160 activations. -/
structure Weights where
  l1Bias : Nat → Int
  l1 : Nat → Int
  l2Bias : Nat → Int
  l2 : Nat → Int
  outBias : Int
  out : Nat → Int

def l1Row (w : Weights) (x : Nat → Int) (row : Nat) : Int :=
  (LinearLayer.scalarForward 64 16 row (w.l1Bias row) x w.l1).toInt

def a1 (w : Weights) (x : Nat → Int) : Nat → Int := Activations.canonical16 (l1Row w x)

def l2Row (w : Weights) (x : Nat → Int) (row : Nat) : Int :=
  (LinearLayer.scalarForward 32 8 row (w.l2Bias row) (a1 w x) w.l2).toInt

def a2 (w : Weights) (x : Nat → Int) : Nat → Int := Activations.canonical32 (l2Row w x)

/-- `forward_default` before the final shift: every tensor in file order. -/
def canonicalRaw (w : Weights) (x : Nat → Int) : BitVec 32 :=
  OutputLayer.wrapPrefix (fun i => OutputLayer.fusedInput (a1 w x) (a2 w x) x i * w.out i)
    (BitVec.ofInt 32 w.outBias) 160

def score (w : Weights) (x : Nat → Int) : Int := OutputLayer.networkScore (canonicalRaw w x)

def l1Kernel (first : DotKernel) (w : Weights) (x : Nat → Int) (row : Nat) : Int :=
  (LinearLayer.simdForward first 64 16 16 16 row (w.l1Bias row) x w.l1).toInt

/-- `a1` as the backend leaves it in its register or buffer. -/
def storedA1 (backend : Backend) (first : DotKernel) (w : Weights) (x : Nat → Int) : Nat → Int :=
  Activations.paired16Output backend (l1Kernel first w x)

/-- L2 reads the stored `a1` through weights loaded with the matching input order. -/
def l2Kernel (backend : Backend) (first second : DotKernel) (w : Weights) (x : Nat → Int)
    (row : Nat) : Int :=
  (LinearLayer.simdForward second 32 8 32 8 row (w.l2Bias row) (storedA1 backend first w x)
    (LinearLayer.reorderedDisk 8 (Activations.paired16StoreOrder backend) w.l2)).toInt

def storedA2 (backend : Backend) (first second : DotKernel) (w : Weights) (x : Nat → Int) :
    Nat → Int :=
  Activations.paired32Output backend (l2Kernel backend first second w x)

/-- The fused register paths: stored activations against the output weights permuted by
    `LayerStack::load`. -/
def dispatchedRaw (backend : Backend) (first second : DotKernel) (w : Weights) (x : Nat → Int) :
    BitVec 32 :=
  OutputLayer.wrapPrefix (fun i =>
      OutputLayer.fusedInput (storedA1 backend first w x) (storedA2 backend first second w x) x i *
        OutputLayer.storedWeights (Activations.paired16StoreOrder backend)
          (Activations.paired32StoreOrder backend) w.out i)
    (BitVec.ofInt 32 w.outBias) 160

def ByteInput (x : Nat → Int) : Prop := ∀ i, i < 64 → 0 ≤ x i ∧ x i ≤ 255

def ByteWeights (m : Nat → Int) : Prop := ∀ i, -128 ≤ m i ∧ m i ≤ 127

private theorem canonical16_congr {f g : Nat → Int} (h : ∀ j, j < 16 → f j = g j) (j : Nat)
    (hj : j < 32) : Activations.canonical16 f j = Activations.canonical16 g j := by
  unfold Activations.canonical16
  split
  · rw [h j (by omega)]
  · rw [h (j - 16) (by omega)]

private theorem canonical32_congr {f g : Nat → Int} (h : ∀ j, j < 32 → f j = g j) (j : Nat)
    (hj : j < 64) : Activations.canonical32 f j = Activations.canonical32 g j := by
  unfold Activations.canonical32
  split
  · rw [h j (by omega)]
  · rw [h (j - 32) (by omega)]

/-- Every backend and dot-product kernel computes the canonical raw output: the store order of
    each activation block is undone by the input order of its consumer's weights. -/
def StackContract : Prop :=
  ∀ (backend : Backend) (first second : DotKernel) (w : Weights) (x : Nat → Int),
    ByteInput x → ByteWeights w.l1 → ByteWeights w.l2 →
    dispatchedRaw backend first second w x = canonicalRaw w x

private theorem threeBlocks (f g : Nat → Int)
    (h1 : sumPrefix f 32 = sumPrefix g 32)
    (h2 : sumPrefix (fun i => f (32 + i)) 64 = sumPrefix (fun i => g (32 + i)) 64)
    (h3 : ∀ i, i < 64 → f (96 + i) = g (96 + i)) : sumPrefix f 160 = sumPrefix g 160 := by
  have split (t : Nat → Int) : sumPrefix t 160 = sumPrefix t 32 +
      (sumPrefix (fun i => t (32 + i)) 64 + sumPrefix (fun i => t (32 + (64 + i))) 64) := by
    rw [show 160 = 32 + (64 + 64) from rfl, LinearLayer.sumPrefix_split,
      LinearLayer.sumPrefix_split]
  have last : sumPrefix (fun i => f (32 + (64 + i))) 64 =
      sumPrefix (fun i => g (32 + (64 + i))) 64 := by
    apply LinearLayer.sumPrefix_congr
    intro i hi
    have at96 : 32 + (64 + i) = 96 + i := by omega
    simp only [at96]
    exact h3 i hi
  rw [split, split, h1, h2, last]

theorem stackContract_proven : StackContract := by
  intro backend first second w x hx h1 h2
  have l1eq (row : Nat) (hr : row < 16) : l1Kernel first w x row = l1Row w x row := by
    unfold l1Kernel l1Row
    rw [LinearLayer.denseForwardContract_proven first 64 16 16 16 row (w.l1Bias row) x w.l1 hr
      (Nat.le_refl _) (by decide) (fun i hi => hx i (by omega)) (fun i _ => h1 i)]
  have a1eq (i : Nat) (hi : i < 32) :
      storedA1 backend first w x i = a1 w x (Activations.paired16StoreOrder backend i) ∧
        0 ≤ storedA1 backend first w x i ∧ storedA1 backend first w x i ≤ 255 := by
    obtain ⟨src, eq, lo, up⟩ :=
      Activations.paired16Contract_proven backend (l1Kernel first w x) i hi
    refine ⟨?_, lo, up⟩
    unfold storedA1 a1
    rw [eq]
    exact canonical16_congr l1eq _ src
  have l2eq (row : Nat) (hr : row < 32) :
      l2Kernel backend first second w x row = l2Row w x row := by
    unfold l2Kernel l2Row
    rw [LinearLayer.denseForwardContract_proven second 32 8 32 8 row (w.l2Bias row)
      (storedA1 backend first w x)
      (LinearLayer.reorderedDisk 8 (Activations.paired16StoreOrder backend) w.l2) hr
      (Nat.le_refl _) (by decide) (fun i hi => (a1eq i (by omega)).2)
      (fun i _ => by unfold LinearLayer.reorderedDisk; exact h2 _)]
    unfold LinearLayer.scalarForward
    congr 3
    refine Eq.trans (LinearLayer.sumPrefix_congr 32 _ _ ?_)
      (LinearLayer.sumPrefix_perm _ _ 32 (Activations.paired16StoreOrder_perm backend))
    intro i hi
    rw [(a1eq i hi).1,
      (LinearLayer.orderedLoadContract_proven 32 8 32 _ w.l2).2.2 row i (by omega)]
  have a2eq (i : Nat) (hi : i < 64) :
      storedA2 backend first second w x i = a2 w x (Activations.paired32StoreOrder backend i) := by
    obtain ⟨src, eq, _, _⟩ :=
      Activations.paired32Contract_proven backend (l2Kernel backend first second w x) i hi
    unfold storedA2 a2
    rw [eq]
    exact canonical32_congr l2eq _ src
  obtain ⟨w1, w2, w3⟩ := OutputLayer.permuteRangeContract_proven
    (Activations.paired16StoreOrder backend) (Activations.paired32StoreOrder backend) w.out
  unfold dispatchedRaw canonicalRaw
  rw [OutputLayer.wrappingDotContract_proven, OutputLayer.wrappingDotContract_proven]
  refine congrArg (fun s => BitVec.ofInt 32 (w.outBias + s)) (threeBlocks _ _ ?_ ?_ ?_)
  · refine Eq.trans (LinearLayer.sumPrefix_congr 32 _ _ ?_)
      (LinearLayer.sumPrefix_perm _ _ 32 (Activations.paired16StoreOrder_perm backend))
    intro i hi
    obtain ⟨src, _⟩ := Activations.paired16Contract_proven backend (l1Kernel first w x) i hi
    have bound : Activations.paired16StoreOrder backend i < 32 := src
    unfold OutputLayer.fusedInput
    rw [w1 i hi, ite_eq_left hi, ite_eq_left bound, (a1eq i hi).1]
  · refine Eq.trans (LinearLayer.sumPrefix_congr 64 _ _ ?_)
      (LinearLayer.sumPrefix_perm _ _ 64 (Activations.paired32StoreOrder_perm backend))
    intro i hi
    obtain ⟨src, _⟩ :=
      Activations.paired32Contract_proven backend (l2Kernel backend first second w x) i hi
    have bound : Activations.paired32StoreOrder backend i < 64 := src
    unfold OutputLayer.fusedInput
    rw [w2 i hi, ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_right (by omega),
      ite_eq_left (by omega), Nat.add_sub_cancel_left, Nat.add_sub_cancel_left, a2eq i hi]
  · intro i hi
    unfold OutputLayer.fusedInput
    rw [w3 (96 + i) (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega)]

/-- The score every backend returns: the canonical raw output shifted by
    `OUTPUT_WEIGHT_SCALE_BITS` and clamped strictly inside the game-score range. -/
def StackScoreContract : Prop :=
  ∀ (backend : Backend) (first second : DotKernel) (w : Weights) (x : Nat → Int),
    ByteInput x → ByteWeights w.l1 → ByteWeights w.l2 →
    OutputLayer.networkScore (dispatchedRaw backend first second w x) =
        MidgameScoreRange.evalClamp ((canonicalRaw w x).toInt / 64) ∧
      MidgameAspiration.FiniteScore (score w x)

theorem stackScoreContract_proven : StackScoreContract := by
  intro backend first second w x hx h1 h2
  rw [stackContract_proven backend first second w x hx h1 h2]
  exact OutputLayer.networkScoreContract_proven (canonicalRaw w x)

end NeuralReversi.Eval.LayerStack
