module
public import NeuralReversi.Eval.Activations
public import NeuralReversi.Eval.LinearLayer.Forward
public import NeuralReversi.Eval.MainScratch
public import NeuralReversi.Eval.OutputLayer.Score

@[expose] public section

namespace NeuralReversi.Eval.MainForward

open MainScratch

structure DenseWeights where
  bias : Nat → Int
  disk : Nat → BitVec 8

def dense (kernel : LinearLayer.DotKernel) (inputs chunks outputs row : Nat)
    (weights : DenseWeights) (input : Nat → Int) : Int32 :=
  Int32.ofBitVec (LinearLayer.simdForward kernel inputs chunks outputs chunks row
    (weights.bias row) input (fun i => (weights.disk i).toInt))

def rowMajor (inputs chunks row : Nat) (weights : DenseWeights) (input : Nat → Int) : Int32 :=
  Int32.ofBitVec (LinearLayer.scalarForward inputs chunks row (weights.bias row)
    input (fun i => (weights.disk i).toInt))

private theorem dense_eq_rowMajor (kernel inputs chunks outputs row weights input)
    (columnBounds : inputs ≤ 4 * chunks) (rowBounds : row < outputs)
    (inputBounds : ∀ i, i < 4 * chunks → 0 ≤ input i ∧ input i ≤ 255) :
    dense kernel inputs chunks outputs row weights input = rowMajor inputs chunks row weights input := by
  unfold dense rowMajor
  rw [LinearLayer.denseForwardContract_proven _ _ _ _ _ _ _ _ _ rowBounds
    (Nat.le_refl _) columnBounds inputBounds]
  intro i _
  have low := BitVec.le_toInt (weights.disk i)
  have high := BitVec.toInt_lt (x := weights.disk i)
  omega

structure StackWeights where
  l1 : DenseWeights
  l2 : DenseWeights
  outputBias : BitVec 32
  outputWeights : Nat → BitVec 32

def paddedFeatures (features : FeatureInput) (i : Nat) : Int :=
  if h : i < 256 then (features ⟨i, h⟩).toNat else 0

def canonicalL1Input (features : FeatureInput) (mobility : Nat) (i : Nat) : Int :=
  if h : i < 256 then (features ⟨i, h⟩).toNat
  else if i = 256 then 7 * (mobility : Int)
  else 0

private theorem paddedFeaturesBounds (features : FeatureInput) (i : Nat) :
    0 ≤ paddedFeatures features i ∧ paddedFeatures features i ≤ 255 := by
  unfold paddedFeatures
  split
  · have h := (features ⟨i, ‹_›⟩).isLt
    omega
  · decide

/-- Leading 256 feature columns extracted per row by `LinearLayer::load_with_trailing::<288, _>`. -/
def l1FeatureWeights (l1 : DenseWeights) : DenseWeights where
  bias := l1.bias
  disk := fun slot => l1.disk ((slot / 256) * 288 + slot % 256)

/-- Column-256 mobility weight extracted per row by `LinearLayer::load_with_trailing::<288, _>`. -/
def l1MobilityRawWeight (l1 : DenseWeights) (row : Nat) : Byte :=
  l1.disk (row * 288 + 256)

/-- Default / NEON split L1 forward: 64-chunk dense dot over `[0..256)` plus
    `mobility * (7 * w_256)` in wrapping 32-bit arithmetic. -/
def l1SplitDefault (kernel : LinearLayer.DotKernel) (l1 : DenseWeights)
    (features : FeatureInput) (mobility : Nat) (row : Nat) : Int32 :=
  let base := LinearLayer.simdForward kernel 256 64 16 64 row (l1.bias row)
    (paddedFeatures features) (fun i => ((l1FeatureWeights l1).disk i).toInt)
  let mob := BitVec.ofInt 32 ((mobility : Int) * preScaledMobilityWeight (l1MobilityRawWeight l1 row))
  Int32.ofBitVec (base + mob)

/-- Fused x86-64 L1 forward: 64-chunk dense dot over `[0..256)` with mobility folded
    via `VPMADDWD(broadcast_i32(mobility), pre_scaled_weights)`. -/
def l1SplitFusedX86 (kernel : LinearLayer.DotKernel) (l1 : DenseWeights)
    (features : FeatureInput) (mobility : Nat) (row : Nat) : Int32 :=
  let base := LinearLayer.simdForward kernel 256 64 16 64 row (l1.bias row)
    (paddedFeatures features) (fun i => ((l1FeatureWeights l1).disk i).toInt)
  let mob := vpmaddwd32 (BitVec.ofNat 32 mobility)
    (BitVec.ofInt 32 (preScaledMobilityWeight (l1MobilityRawWeight l1 row)))
  Int32.ofBitVec (base + mob)

private theorem sumPrefix_congr_local (n : Nat) (f g : Nat → Int)
    (h : ∀ i, i < n → f i = g i) : LinearLayer.sumPrefix f n = LinearLayer.sumPrefix g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [LinearLayer.sumPrefix, LinearLayer.sumPrefix, ih (fun i hi => h i (by omega)),
      h n (by omega)]

private theorem l1FeaturePrefix_eq_canonical (l1 : DenseWeights) (features : FeatureInput)
    (mobility row : Nat) :
    LinearLayer.sumPrefix
        (fun i => paddedFeatures features i * ((l1FeatureWeights l1).disk (row * 256 + i)).toInt)
        256 =
      LinearLayer.sumPrefix
        (fun i => canonicalL1Input features mobility i * (l1.disk (row * 288 + i)).toInt)
        256 := by
  apply sumPrefix_congr_local
  intro i hi
  have hdiv : (row * 256 + i) / 256 = row := by omega
  have hmod : (row * 256 + i) % 256 = i := by omega
  simp only [paddedFeatures, canonicalL1Input, hi, ↓reduceDIte, l1FeatureWeights, hdiv, hmod]

private theorem l1SplitDefault_eq_rowMajor (kernel : LinearLayer.DotKernel) (l1 : DenseWeights)
    (features : FeatureInput) (mobility : Nat) (row : Nat) (hrow : row < 16) :
    l1SplitDefault kernel l1 features mobility row =
      rowMajor 257 72 row l1 (canonicalL1Input features mobility) := by
  unfold l1SplitDefault rowMajor
  dsimp only
  rw [LinearLayer.denseForwardContract_proven kernel 256 64 16 64 row (l1.bias row)
    (paddedFeatures features) (fun i => ((l1FeatureWeights l1).disk i).toInt) hrow (by decide)
    (by decide) (fun k _ => paddedFeaturesBounds features k) (by
      intro i _
      have low := BitVec.le_toInt ((l1FeatureWeights l1).disk i)
      have high := BitVec.toInt_lt (x := (l1FeatureWeights l1).disk i)
      omega)]
  unfold LinearLayer.scalarForward
  dsimp only
  rw [show 4 * 64 = 256 by decide, show 4 * 72 = 288 by decide, ← BitVec.ofInt_add,
    l1FeaturePrefix_eq_canonical l1 features mobility row]
  congr 2
  have h257 : ∀ f : Nat → Int, LinearLayer.sumPrefix f 257 = LinearLayer.sumPrefix f 256 + f 256 :=
    fun _ => rfl
  rw [h257, Int.add_assoc]
  have hterm : (mobility : Int) * preScaledMobilityWeight (l1MobilityRawWeight l1 row) =
      canonicalL1Input features mobility 256 * (l1.disk (row * 288 + 256)).toInt := by
    simp only [canonicalL1Input, show ¬ (256 : Nat) < 256 by decide, ↓reduceDIte, ↓reduceIte,
      preScaledMobilityWeight, l1MobilityRawWeight]
    rw [← Int.mul_assoc, Int.mul_comm (mobility : Int) 7]
  rw [hterm]

private theorem l1SplitFusedX86_eq_rowMajor (kernel : LinearLayer.DotKernel) (l1 : DenseWeights)
    (features : FeatureInput) (mobility : Nat) (hm : mobility < 256) (row : Nat) (hrow : row < 16) :
    l1SplitFusedX86 kernel l1 features mobility row =
      rowMajor 257 72 row l1 (canonicalL1Input features mobility) := by
  unfold l1SplitFusedX86
  rw [(mobilityColumnContract_proven mobility (l1MobilityRawWeight l1 row) hm).2.2.1]
  exact l1SplitDefault_eq_rowMajor kernel l1 features mobility row hrow

def fusedSpec (hidden : Fin 16 → Int32) (i : Fin 32) : Int :=
  let x := (hidden ⟨i.val % 16, Nat.mod_lt _ (by decide)⟩).toInt
  if i.val < 16 then Activations.squareSpec x else Activations.reluSpec x

private theorem fusedSpecBounds (hidden : Fin 16 → Int32) (i : Fin 32) :
    0 ≤ fusedSpec hidden i ∧ fusedSpec hidden i ≤ 255 := by
  unfold fusedSpec
  split
  · unfold Activations.squareSpec
    change 0 ≤ min (max 0 _) 255 ∧ min (max 0 _) 255 ≤ 255
    omega
  · unfold Activations.reluSpec
    change 0 ≤ min (max 0 _) 255 ∧ min (max 0 _) 255 ≤ 255
    omega

def l2Inputs (activation : Fin 32 → Int) (i : Nat) : Int :=
  if h : i < 32 then activation ⟨i, h⟩ else 0

def l2Spec (weights : StackWeights) (features : FeatureInput) (mobility : Nat) (i : Nat) : Int32 :=
  rowMajor 32 8 i weights.l2
    (l2Inputs (fusedSpec (fun j =>
      rowMajor 257 72 j.val weights.l1 (canonicalL1Input features mobility))))

def l2Dispatched (weights : StackWeights) (features : FeatureInput) (mobility : Nat)
    (first second : LinearLayer.DotKernel) (activation : Activations.Backend) (i : Nat) : Int32 :=
  dense second 32 8 64 i weights.l2
    (l2Inputs (Activations.fusedOutput activation
      (fun j => l1SplitDefault first weights.l1 features mobility j.val)))

def DenseStackContract : Prop :=
  ∀ weights features mobility first second activation i, i < 64 →
    l2Dispatched weights features mobility first second activation i =
      l2Spec weights features mobility i

theorem denseStackContract_proven : DenseStackContract := by
  intro weights features mobility first second activation i inBounds
  have l1 : (fun j : Fin 16 => l1SplitDefault first weights.l1 features mobility j.val) =
      fun j : Fin 16 => rowMajor 257 72 j.val weights.l1 (canonicalL1Input features mobility) := by
    funext j
    exact l1SplitDefault_eq_rowMajor first weights.l1 features mobility j.val j.isLt
  have activations (hidden : Fin 16 → Int32) :
      Activations.fusedOutput activation hidden = fusedSpec hidden := by
    funext j
    exact Activations.fusedContract_proven activation hidden j
  unfold l2Dispatched l2Spec
  rw [l1, activations]
  apply dense_eq_rowMajor _ _ _ _ _ _ _ (by decide) inBounds
  intro j hj
  have valid : j < 32 := hj
  simpa only [l2Inputs, dite_eq_left valid] using fusedSpecBounds
    (fun k => rowMajor 257 72 k.val weights.l1 (canonicalL1Input features mobility)) ⟨j, valid⟩

def bypassDot (weights : StackWeights) (features : FeatureInput) : BitVec 32 :=
  ((List.range 256).map (fun i =>
    BitVec.ofInt 32 (paddedFeatures features i) * weights.outputWeights (64 + i))).sum

def canonicalRaw (weights : StackWeights) (features : FeatureInput) (mobility : Nat) : BitVec 32 :=
  weights.outputBias + ((List.range 64).map (fun i =>
    BitVec.ofInt 32 (Activations.scReluSpec (l2Spec weights features mobility i).toInt) *
      weights.outputWeights i)).sum + bypassDot weights features

def dispatchedRaw (weights : StackWeights) (features : FeatureInput) (mobility : Nat)
    (first second : LinearLayer.DotKernel) (activation : Activations.Backend) : BitVec 32 :=
  let hidden := l2Dispatched weights features mobility first second activation
  weights.outputBias + ((List.range 64).map (fun i =>
    BitVec.ofInt 32 (Activations.scReluOutput activation 64 hidden i) *
      weights.outputWeights (Activations.scReluStoreOrder activation 64 i))).sum +
    bypassDot weights features

def RawStackContract : Prop :=
  ∀ weights features mobility first second activation,
    dispatchedRaw weights features mobility first second activation =
      canonicalRaw weights features mobility

theorem rawStackContract_proven : RawStackContract := by
  intro weights features mobility first second activation
  dsimp only [dispatchedRaw, canonicalRaw]
  rw [Activations.leadingDotProductContract_proven]
  congr 3
  apply List.map_congr_left
  intro i member
  rw [denseStackContract_proven _ _ _ _ _ _ _ (List.mem_range.mp member)]

def MainScoreContract : Prop :=
  ∀ weights first second activation base phase mobility,
    let features := prepareFeatures base phase
    let raw := dispatchedRaw weights features mobility first second activation
    OutputLayer.networkScore raw =
        MidgameScoreRange.evalClamp ((canonicalRaw weights features mobility).toInt / 64) ∧
      MidgameAspiration.FiniteScore (OutputLayer.networkScore raw)

theorem mainScoreContract_proven : MainScoreContract := by
  intro weights first second activation base phase mobility
  dsimp
  rw [rawStackContract_proven]
  exact OutputLayer.networkScoreContract_proven _

private theorem wordSum_perm {xs ys : List (BitVec 32)} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [List.sum_cons, ih]
  | swap x y l =>
    simp only [List.sum_cons]
    rw [← BitVec.add_assoc, ← BitVec.add_assoc, BitVec.add_comm x y]
  | trans _ _ left right => exact left.trans right

private theorem bitVecSum_eq_sumPrefix (f : Nat → Int) (n : Nat) :
    ((List.range n).map (fun i => BitVec.ofInt 32 (f i))).sum =
      BitVec.ofInt 32 (LinearLayer.sumPrefix f n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, List.map_singleton,
      List.sum_singleton, LinearLayer.sumPrefix, BitVec.ofInt_add]

inductive FusedX86Backend where
  | avx512
  | avx2

def fusedX86ActivationBackend : FusedX86Backend → Activations.Backend
  | .avx512 => .avx512
  | .avx2 => .avx2

def fusedX86ChunkOrder : FusedX86Backend → Fin 8 → Fin 8
  | .avx512 => Activations.avx512FusedChunkOrder
  | .avx2 => Activations.avx2FusedChunkOrder

def fusedX86PackedL1 : FusedX86Backend → (Fin 16 → Int32) → Fin 32 → Int
  | .avx512 => Activations.avx512PackedOutput
  | .avx2 => Activations.avx2PackedOutput

/-- Fused x86-64 L2 evaluates the 8 four-byte chunks in the register slot order
    emitted by `VPACKUSWB` without permuting the L1 activation or L2 weights,
    after L1 computes its 64 feature chunks and folds mobility via `VPMADDWD`. -/
def l2FusedX86 (backend : FusedX86Backend) (weights : StackWeights)
    (features : FeatureInput) (mobility : Nat)
    (first second : LinearLayer.DotKernel) (row : Nat) : Int32 :=
  let l1Out : Fin 16 → Int32 := fun j =>
    l1SplitFusedX86 first weights.l1 features mobility j.val
  let packed := fusedX86PackedL1 backend l1Out
  let chunkTerm (slot : Nat) : BitVec 32 :=
    if h : slot < 8 then
      let c := (fusedX86ChunkOrder backend ⟨slot, h⟩).val
      BitVec.ofInt 32 (LinearLayer.kernelDot second
        (fun lane => if hl : lane < 4 then packed ⟨4 * slot + lane, by omega⟩ else 0)
        (fun lane => LinearLayer.loadedWeight 32 8 64
          (fun i => (weights.l2.disk i).toInt) (LinearLayer.packedSlot 64 c row lane)))
    else 0
  Int32.ofBitVec (BitVec.ofInt 32 (weights.l2.bias row) + ((List.range 8).map chunkTerm).sum)

def fusedX86Raw (backend : FusedX86Backend) (weights : StackWeights)
    (features : FeatureInput) (mobility : Nat)
    (first second : LinearLayer.DotKernel) : BitVec 32 :=
  let actBackend := fusedX86ActivationBackend backend
  let hidden := l2FusedX86 backend weights features mobility first second
  weights.outputBias + ((List.range 64).map (fun i =>
    BitVec.ofInt 32 (Activations.scReluU16Output actBackend 64 hidden i) *
      weights.outputWeights (Activations.scReluU16StoreOrder actBackend 64 i))).sum +
    bypassDot weights features

def FusedX86StackContract : Prop :=
  ∀ backend weights features mobility first second, mobility < 256 →
    fusedX86Raw backend weights features mobility first second =
      canonicalRaw weights features mobility

private theorem l2FusedX86_eq_l2Spec (backend : FusedX86Backend) (weights : StackWeights)
    (features : FeatureInput) (mobility : Nat) (hm : mobility < 256)
    (first second : LinearLayer.DotKernel) (row : Nat) (inBounds : row < 64) :
    l2FusedX86 backend weights features mobility first second row =
      l2Spec weights features mobility row := by
  let l1Spec : Fin 16 → Int32 :=
    fun j => rowMajor 257 72 j.val weights.l1 (canonicalL1Input features mobility)
  let canonIn := l2Inputs (fusedSpec l1Spec)
  let canonTerm (c : Nat) : Int :=
    LinearLayer.kernelDot second
      (fun lane => canonIn (4 * c + lane))
      (fun lane => LinearLayer.loadedWeight 32 8 64
        (fun i => (weights.l2.disk i).toInt) (LinearLayer.packedSlot 64 c row lane))
  have hl1 : (fun j : Fin 16 => l1SplitFusedX86 first weights.l1 features mobility j.val) =
      l1Spec := by
    funext j
    exact l1SplitFusedX86_eq_rowMajor first weights.l1 features mobility hm j.val j.isLt
  have hslot : ∀ slot ∈ List.range 8,
      (if h : slot < 8 then
        let c := (fusedX86ChunkOrder backend ⟨slot, h⟩).val
        BitVec.ofInt 32 (LinearLayer.kernelDot second
          (fun lane => if hl : lane < 4 then fusedX86PackedL1 backend l1Spec ⟨4 * slot + lane, by omega⟩ else 0)
          (fun lane => LinearLayer.loadedWeight 32 8 64
            (fun i => (weights.l2.disk i).toInt) (LinearLayer.packedSlot 64 c row lane)))
      else 0) =
      BitVec.ofInt 32 (canonTerm (if h : slot < 8 then (fusedX86ChunkOrder backend ⟨slot, h⟩).val else slot)) := by
    intro slot mem
    have hs : slot < 8 := List.mem_range.mp mem
    simp only [hs, ↓reduceDIte]
    congr 1
    let c := (fusedX86ChunkOrder backend ⟨slot, hs⟩).val
    have hc : c < 8 := (fusedX86ChunkOrder backend ⟨slot, hs⟩).isLt
    have heqIn : ∀ lane, lane < 4 →
        (if hl : lane < 4 then fusedX86PackedL1 backend l1Spec ⟨4 * slot + lane, by omega⟩ else 0) =
          canonIn (4 * c + lane) := by
      intro lane hl
      have hidx : 4 * c + lane < 32 := by omega
      simp only [hl, ↓reduceDIte, canonIn, l2Inputs, hidx, fusedSpec]
      cases backend with
      | avx512 => exact Activations.avx512PackedOutput_chunk l1Spec ⟨slot, hs⟩ ⟨lane, hl⟩
      | avx2 => exact Activations.avx2PackedOutput_chunk l1Spec ⟨slot, hs⟩ ⟨lane, hl⟩
    have hdot : ∀ (a b w : Nat → Int), (∀ l, l < 4 → a l = b l) →
        LinearLayer.kernelDot second a w = LinearLayer.kernelDot second b w := by
      intro a b w heq
      cases second <;>
        simp only [LinearLayer.kernelDot, LinearLayer.byteDot, LinearLayer.x86EmulatedDot,
          LinearLayer.sdotEmulatedDot, LinearLayer.widenedDot,
          heq 0 (by decide), heq 1 (by decide), heq 2 (by decide), heq 3 (by decide)]
    exact hdot _ _ _ heqIn
  have hperm : List.Perm
      ((List.range 8).map (fun s => if h : s < 8 then (fusedX86ChunkOrder backend ⟨s, h⟩).val else s))
      (List.range 8) := by
    cases backend with
    | avx512 => exact Activations.avx512FusedChunkOrder_perm
    | avx2 => exact Activations.avx2FusedChunkOrder_perm
  unfold l2FusedX86
  dsimp only []
  rw [hl1]
  have hmap : ((List.range 8).map (fun slot =>
      if h : slot < 8 then
        let c := (fusedX86ChunkOrder backend ⟨slot, h⟩).val
        BitVec.ofInt 32 (LinearLayer.kernelDot second
          (fun lane => if hl : lane < 4 then fusedX86PackedL1 backend l1Spec ⟨4 * slot + lane, by omega⟩ else 0)
          (fun lane => LinearLayer.loadedWeight 32 8 64
            (fun i => (weights.l2.disk i).toInt) (LinearLayer.packedSlot 64 c row lane)))
      else 0)).sum =
      ((List.range 8).map (fun c => BitVec.ofInt 32 (canonTerm c))).sum := by
    rw [List.map_congr_left hslot]
    have hcomp :
        (List.range 8).map (fun slot => BitVec.ofInt 32 (canonTerm
          (if h : slot < 8 then (fusedX86ChunkOrder backend ⟨slot, h⟩).val else slot))) =
        ((List.range 8).map (fun s => if h : s < 8 then (fusedX86ChunkOrder backend ⟨s, h⟩).val else s)).map
          (fun c => BitVec.ofInt 32 (canonTerm c)) := by
      rw [List.map_map]
      rfl
    rw [hcomp]
    exact wordSum_perm (hperm.map (fun c => BitVec.ofInt 32 (canonTerm c)))
  rw [hmap, bitVecSum_eq_sumPrefix, ← BitVec.ofInt_add]
  have hcanon :
      Int32.ofBitVec (BitVec.ofInt 32 (weights.l2.bias row + LinearLayer.sumPrefix canonTerm 8)) =
        dense second 32 8 64 row weights.l2 canonIn := rfl
  rw [hcanon]
  unfold l2Spec
  exact dense_eq_rowMajor second 32 8 64 row weights.l2 canonIn (by decide) inBounds (by
    intro j hj
    have valid : j < 32 := hj
    simpa only [canonIn, l2Inputs, dite_eq_left valid] using fusedSpecBounds l1Spec ⟨j, valid⟩)

theorem fusedX86StackContract_proven : FusedX86StackContract := by
  intro backend weights features mobility first second hm
  dsimp only [fusedX86Raw, canonicalRaw]
  rw [Activations.leadingU16DotProductContract_proven]
  apply congrArg (fun s => weights.outputBias + s + bypassDot weights features)
  apply congrArg List.sum
  apply List.map_congr_left
  intro i member
  rw [l2FusedX86_eq_l2Spec backend weights features mobility hm first second i
    (List.mem_range.mp member)]

end NeuralReversi.Eval.MainForward
