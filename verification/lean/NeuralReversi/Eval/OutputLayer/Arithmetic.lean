module
public import NeuralReversi.Eval.LinearLayer.Forward
public import NeuralReversi.Eval.OutputLayer.Layout

@[expose] public section

namespace NeuralReversi.Eval.OutputLayer

open LinearLayer (sumPrefix sumPrefix_split)

def lowByte (w : Int) : Int := w % 256

def highByte (w : Int) : Int := (w / 256) % 256

def signedByte (b : Int) : Int := if b < 128 then b else b - 256

def WeightBytesContract : Prop :=
  ∀ w : Int, -32768 ≤ w → w ≤ 32767 →
    (0 ≤ lowByte w ∧ lowByte w ≤ 255) ∧
    (-128 ≤ signedByte (highByte w) ∧ signedByte (highByte w) ≤ 127) ∧
    lowByte w + 256 * signedByte (highByte w) = w

theorem weightBytesContract_proven : WeightBytesContract := by
  intro w lo hi
  unfold lowByte highByte signedByte
  split <;> omega

private theorem productBounds (a w : Int) (ha : 0 ≤ a ∧ a ≤ 255)
    (hw : -32768 ≤ w ∧ w ≤ 32767) :
    -8355840 ≤ a * w ∧ a * w ≤ 8355585 := by
  have p := Int.mul_le_mul_of_nonneg_left hw.1 ha.1
  have q := Int.mul_le_mul_of_nonneg_left hw.2 ha.1
  omega

def WidePairContract : Prop :=
  ∀ a b w x : Int,
    (0 ≤ a ∧ a ≤ 255) → (0 ≤ b ∧ b ≤ 255) →
    (-32768 ≤ w ∧ w ≤ 32767) → (-32768 ≤ x ∧ x ≤ 32767) →
    -16711680 ≤ a * w + b * x ∧ a * w + b * x ≤ 16711170 ∧
      (BitVec.ofInt 32 (a * w + b * x)).toInt = a * w + b * x

theorem widePairContract_proven : WidePairContract := by
  intro a b w x ha hb hw hx
  have p := productBounds a w ha hw
  have q := productBounds b x hb hx
  refine ⟨by omega, by omega, ?_⟩
  apply BitVec.toInt_ofInt_eq_self (by decide)
  all_goals simp <;> omega

private theorem sumPrefix_add (f g : Nat → Int) (n : Nat) :
    sumPrefix (fun i => f i + g i) n = sumPrefix f n + sumPrefix g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumPrefix, sumPrefix, sumPrefix, ih]
    omega

private theorem sumPrefix_scale (f : Nat → Int) (k : Int) (n : Nat) :
    sumPrefix (fun i => k * f i) n = k * sumPrefix f n := by
  induction n with
  | zero => simp [sumPrefix]
  | succ n ih => rw [sumPrefix, sumPrefix, ih, Int.mul_add]

private theorem sumPrefix_congr (f g : Nat → Int) (n : Nat)
    (h : ∀ i, i < n → f i = g i) : sumPrefix f n = sumPrefix g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumPrefix, sumPrefix, h n (by omega), ih (fun i hi => h i (by omega))]

def I8mmRecombineContract : Prop :=
  ∀ (input weight : Nat → Int) n,
    (∀ i, i < n → -32768 ≤ weight i ∧ weight i ≤ 32767) →
    BitVec.ofInt 32 (sumPrefix (fun i => input i * lowByte (weight i)) n) +
      (BitVec.ofInt 32 (sumPrefix (fun i => input i * signedByte (highByte (weight i))) n) <<< 8) =
      BitVec.ofInt 32 (sumPrefix (fun i => input i * weight i) n)

theorem i8mmRecombineContract_proven : I8mmRecombineContract := by
  intro input weight n valid
  let lo (i : Nat) := input i * lowByte (weight i)
  let hi (i : Nat) := input i * signedByte (highByte (weight i))
  change BitVec.ofInt 32 (sumPrefix lo n) + (BitVec.ofInt 32 (sumPrefix hi n) <<< 8) = _
  rw [BitVec.shiftLeft_eq_mul_twoPow]
  change BitVec.ofInt 32 (sumPrefix lo n) +
    BitVec.ofInt 32 (sumPrefix hi n) * BitVec.ofInt 32 256 = _
  rw [BitVec.mul_comm, ← BitVec.ofInt_mul, ← BitVec.ofInt_add, ← sumPrefix_scale, ← sumPrefix_add]
  congr 1
  apply sumPrefix_congr
  intro i ih
  obtain ⟨lower, upper⟩ := valid i ih
  have code := (weightBytesContract_proven (weight i) lower upper).2.2
  change input i * lowByte (weight i) + 256 * (input i * signedByte (highByte (weight i))) = _
  rw [Int.mul_left_comm 256, ← Int.mul_add, code]

def wrapPrefix (term : Nat → Int) (bias : BitVec 32) : Nat → BitVec 32
  | 0 => bias
  | n + 1 => wrapPrefix term bias n + BitVec.ofInt 32 (term n)

def WrappingDotContract : Prop :=
  ∀ (term : Nat → Int) bias n,
    wrapPrefix term (BitVec.ofInt 32 bias) n = BitVec.ofInt 32 (bias + sumPrefix term n)

theorem wrappingDotContract_proven : WrappingDotContract := by
  intro term bias n
  induction n with
  | zero => simp [wrapPrefix, sumPrefix]
  | succ n ih => rw [wrapPrefix, ih, ← BitVec.ofInt_add, sumPrefix, Int.add_assoc]

private theorem sumPrefix_groups (f : Nat → Int) (width count : Nat) :
    sumPrefix (fun chunk => sumPrefix (fun lane => f (chunk * width + lane)) width) count =
      sumPrefix f (count * width) := by
  induction count with
  | zero => simp [sumPrefix]
  | succ n ih => rw [sumPrefix, ih, Nat.succ_mul, sumPrefix_split]

private theorem sumPrefix_zero (n : Nat) : sumPrefix (fun _ => 0) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumPrefix, ih]; rfl

private theorem sumPrefix_transpose (f : Nat → Nat → Int) (rows cols : Nat) :
    sumPrefix (fun j => sumPrefix (fun i => f i j) rows) cols =
      sumPrefix (fun i => sumPrefix (f i) cols) rows := by
  induction rows with
  | zero => exact sumPrefix_zero cols
  | succ r ih =>
    have e : (fun j => sumPrefix (fun i => f i j) (r + 1)) =
        fun j => sumPrefix (fun i => f i j) r + f r j := rfl
    rw [e, sumPrefix_add, ih, sumPrefix]

def laneSum (term : Nat → Int) (lanes group chunks : Nat) : Int :=
  sumPrefix (fun lane => sumPrefix (fun chunk =>
    sumPrefix (fun j => term (chunk * (lanes * group) + (lane * group + j))) group) chunks) lanes

def LaneReductionContract : Prop :=
  ∀ term lanes group chunks,
    laneSum term lanes group chunks = sumPrefix term (chunks * (lanes * group))

theorem laneReductionContract_proven : LaneReductionContract := by
  intro term lanes group chunks
  unfold laneSum
  rw [sumPrefix_transpose]
  calc
    _ = sumPrefix (fun i => sumPrefix (fun j => term (i * (lanes * group) + j)) (lanes * group))
          chunks := by
      apply sumPrefix_congr
      intro i _
      exact sumPrefix_groups (fun j => term (i * (lanes * group) + j)) group lanes
    _ = _ := sumPrefix_groups term (lanes * group) chunks

/-- `lo_input`: `a1`, `a2`, then the skip connection. -/
def fusedInput (a1 a2 skip : Nat → Int) (i : Nat) : Int :=
  if i < 32 then a1 i else if i < 96 then a2 (i - 32) else skip (i - 96)

/-- The fused kernels reduce the three register groups lane by lane; the result is the scalar
    wrapping dot product over the 160 concatenated activations. -/
def FusedForwardContract : Prop :=
  ∀ (a1 a2 skip weights : Nat → Int) (bias : Int) (lanes group chunks₁ chunks₂ : Nat),
    32 = chunks₁ * (lanes * group) → 64 = chunks₂ * (lanes * group) →
    BitVec.ofInt 32 (bias +
      laneSum (fun i => a1 i * weights i) lanes group chunks₁ +
      laneSum (fun i => a2 i * weights (32 + i)) lanes group chunks₂ +
      laneSum (fun i => skip i * weights (96 + i)) lanes group chunks₂) =
      wrapPrefix (fun i => fusedInput a1 a2 skip i * weights i) (BitVec.ofInt 32 bias) 160

theorem fusedForwardContract_proven : FusedForwardContract := by
  intro a1 a2 skip weights bias lanes group chunks₁ chunks₂ fits₁ fits₂
  rw [laneReductionContract_proven, laneReductionContract_proven, laneReductionContract_proven,
    ← fits₁, ← fits₂, wrappingDotContract_proven, show 160 = 32 + (64 + 64) from rfl,
    sumPrefix_split, sumPrefix_split]
  congr 1
  have first : sumPrefix (fun i => fusedInput a1 a2 skip i * weights i) 32 =
      sumPrefix (fun i => a1 i * weights i) 32 := by
    apply sumPrefix_congr
    intro i hi
    simp [fusedInput, hi]
  have second : sumPrefix (fun i => fusedInput a1 a2 skip (32 + i) * weights (32 + i)) 64 =
      sumPrefix (fun i => a2 i * weights (32 + i)) 64 := by
    apply sumPrefix_congr
    intro i hi
    have h₁ : ¬ 32 + i < 32 := by omega
    have h₂ : 32 + i < 96 := by omega
    simp [fusedInput, h₁, h₂]
  have third : sumPrefix (fun i => fusedInput a1 a2 skip (32 + (64 + i)) * weights (32 + (64 + i))) 64 =
      sumPrefix (fun i => skip i * weights (96 + i)) 64 := by
    apply sumPrefix_congr
    intro i _
    rw [show 32 + (64 + i) = 96 + i by omega]
    unfold fusedInput
    rw [ite_eq_right (by omega), ite_eq_right (by omega), Nat.add_sub_cancel_left]
  rw [first, second, third]
  omega

/-- NEON+DotProd: `UDOT` on the low bytes, `SDOT` of `x ^ 0x80` on the high bytes, with
    `32768 * Σ w_hi` folded into `bias_sdot` at load time. -/
def SdotRecombineContract : Prop :=
  ∀ (input weight : Nat → Int) (bias : Int) n,
    (∀ i, i < n → -32768 ≤ weight i ∧ weight i ≤ 32767) →
    BitVec.ofInt 32 (bias + 32768 * sumPrefix (fun i => signedByte (highByte (weight i))) n) +
      (BitVec.ofInt 32 (sumPrefix (fun i => input i * lowByte (weight i)) n) +
        (BitVec.ofInt 32
          (sumPrefix (fun i => (input i - 128) * signedByte (highByte (weight i))) n) <<< 8)) =
      BitVec.ofInt 32 (bias + sumPrefix (fun i => input i * weight i) n)

theorem sdotRecombineContract_proven : SdotRecombineContract := by
  intro input weight bias n valid
  have folded : 32768 * sumPrefix (fun i => signedByte (highByte (weight i))) n +
      (sumPrefix (fun i => input i * lowByte (weight i)) n +
        256 * sumPrefix (fun i => (input i - 128) * signedByte (highByte (weight i))) n) =
      sumPrefix (fun i => input i * weight i) n := by
    induction n with
    | zero => simp [sumPrefix]
    | succ n ih =>
      have rest := ih (fun i hi => valid i (by omega))
      obtain ⟨lower, upper⟩ := valid n (by omega)
      have code := (weightBytesContract_proven (weight n) lower upper).2.2
      have product : input n * weight n = input n * lowByte (weight n) +
          256 * (input n * signedByte (highByte (weight n))) := by
        rw [Int.mul_left_comm 256, ← Int.mul_add, code]
      rw [sumPrefix, sumPrefix, sumPrefix, sumPrefix, Int.sub_mul, product]
      omega
  rw [BitVec.shiftLeft_eq_mul_twoPow]
  change _ + (_ + BitVec.ofInt 32 _ * BitVec.ofInt 32 256) = _
  rw [BitVec.mul_comm, ← BitVec.ofInt_mul, ← BitVec.ofInt_add, ← BitVec.ofInt_add]
  congr 1
  omega

/-- `permute_weights_range`: index `offset + i` takes the weight previously at
    `offset + order i`. -/
def permuteRange (offset len : Nat) (order : Nat → Nat) (weights : Nat → Int) (i : Nat) : Int :=
  if offset ≤ i ∧ i < offset + len then weights (offset + order (i - offset)) else weights i

/-- The weights as `LayerStack::load` leaves them: both activation blocks follow their store
    order and the skip block keeps the file order. -/
def storedWeights (order16 order32 : Nat → Nat) (weights : Nat → Int) : Nat → Int :=
  permuteRange 32 64 order32 (permuteRange 0 32 order16 weights)

def PermuteRangeContract : Prop :=
  ∀ (order16 order32 : Nat → Nat) (weights : Nat → Int),
    (∀ i, i < 32 → storedWeights order16 order32 weights i = weights (order16 i)) ∧
    (∀ i, i < 64 → storedWeights order16 order32 weights (32 + i) = weights (32 + order32 i)) ∧
    (∀ i, 96 ≤ i → storedWeights order16 order32 weights i = weights i)

theorem permuteRangeContract_proven : PermuteRangeContract := by
  intro order16 order32 weights
  refine ⟨?_, ?_, ?_⟩
  · intro i hi
    unfold storedWeights permuteRange
    rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.zero_add, Nat.sub_zero]
  · intro i hi
    unfold storedWeights permuteRange
    rw [ite_eq_left (by omega), Nat.add_sub_cancel_left, ite_eq_right (by omega)]
  · intro i hi
    unfold storedWeights permuteRange
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]

end NeuralReversi.Eval.OutputLayer
