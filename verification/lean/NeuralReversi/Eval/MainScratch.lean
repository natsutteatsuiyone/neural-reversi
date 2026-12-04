module
public import NeuralReversi.Eval.InputLayer.Layout
public import NeuralReversi.AlignedBuffer.Subarray

@[expose] public section

namespace NeuralReversi.Eval.MainScratch

abbrev Byte := BitVec 8
abbrev FeatureInput := Fin 256 → Byte
abbrev Transform := Fin 128 → Byte

def FeatureDimensionsContract : Prop :=
  let featureDims := 128 + 128
  let serializedPadded := 32 * ((featureDims + 1 + 31) / 32)
  featureDims = 256 ∧
    serializedPadded = 288 ∧
    AlignedBuffer.admittedSubarray featureDims 0 128 ∧
    AlignedBuffer.admittedSubarray featureDims 128 128 ∧
    64 ∣ featureDims ∧
    64 ∣ (256 * 16) ∧
    64 ∣ (16 * 4) ∧
    64 ∣ (32 * 64) ∧
    64 ∣ (320 * 2)

theorem featureDimensionsContract_proven : FeatureDimensionsContract := by
  unfold FeatureDimensionsContract AlignedBuffer.admittedSubarray AlignedBuffer.roundToLine
    AlignedBuffer.cacheLine
  decide

def prepareFeatures (base phase : Transform) : FeatureInput :=
  fun i =>
    if b : i.val < 128 then base ⟨i.val, b⟩
    else phase ⟨i.val - 128, by omega⟩

def PrepareContract : Prop :=
  ∀ base phase mobility,
    let features := prepareFeatures base phase
    (∀ i : Fin 128, features ⟨i.val, by omega⟩ = base i) ∧
    (∀ i : Fin 128, features ⟨128 + i.val, by omega⟩ = phase i) ∧
    (mobility ≤ 35 →
      (BitVec.ofNat 8 mobility).toNat = mobility ∧
      7 * mobility ≤ 245 ∧
      (BitVec.ofNat 8 (7 * mobility)).toNat = 7 * mobility)

theorem prepareContract_proven : PrepareContract := by
  intro base phase mobility
  refine ⟨?_, ?_, ?_⟩
  · intro i
    simp [prepareFeatures, i.isLt]
  · intro i
    have sub : 128 + i.val - 128 = i.val := by omega
    simp [prepareFeatures, sub, show ¬ 128 + i.val < 128 by omega]
  · intro bounded
    refine ⟨?_, by omega, ?_⟩
    · simp [Nat.mod_eq_of_lt (show mobility < 256 by omega)]
    · simp [Nat.mod_eq_of_lt (show 7 * mobility < 256 by omega)]

def bypass (features : FeatureInput) (i : Fin 256) : Byte := features i

def BypassContract : Prop :=
  ∀ base phase (i : Fin 128),
    bypass (prepareFeatures base phase) ⟨i.val, by omega⟩ = base i ∧
    bypass (prepareFeatures base phase) ⟨128 + i.val, by omega⟩ = phase i

theorem bypassContract_proven : BypassContract := by
  intro base phase i
  exact ⟨(prepareContract_proven base phase 0).1 i,
    (prepareContract_proven base phase 0).2.1 i⟩

/-- Exact lane-level semantics of x86 `VPMADDWD` on one 32-bit lane: multiply the
    two signed 16-bit half-word pairs and sum them into a 32-bit lane. -/
def vpmaddwd32 (a b : BitVec 32) : BitVec 32 :=
  let aLo := (a.extractLsb' 0 16).toInt
  let aHi := (a.extractLsb' 16 16).toInt
  let bLo := (b.extractLsb' 0 16).toInt
  let bHi := (b.extractLsb' 16 16).toInt
  BitVec.ofInt 32 (aLo * bLo + aHi * bHi)

def preScaledMobilityWeight (w : Byte) : Int :=
  7 * w.toInt

def MobilityColumnContract : Prop :=
  ∀ (mobility : Nat) (w : Byte), mobility < 256 →
    let scaled := preScaledMobilityWeight w;
    (-896 ≤ scaled) ∧ scaled ≤ 889 ∧
    vpmaddwd32 (BitVec.ofNat 32 mobility) (BitVec.ofInt 32 scaled) =
      BitVec.ofInt 32 ((mobility : Int) * scaled) ∧
    BitVec.ofInt 32 ((mobility : Int) * scaled) =
      BitVec.ofInt 32 ((7 * (mobility : Int)) * w.toInt)

private theorem extractLo16_ofInt32_toInt (x : Int) (hlo : -32768 ≤ x) (hhi : x < 32768) :
    ((BitVec.ofInt 32 x).extractLsb' 0 16).toInt = x := by
  simp only [BitVec.toInt_eq_toNat_cond, BitVec.extractLsb', BitVec.toNat_ofNat,
    BitVec.toNat_ofInt, Nat.shiftRight_eq_div_pow]
  omega

private theorem extractLo16_ofNat32_toInt (m : Nat) (hm : m < 256) :
    ((BitVec.ofNat 32 m).extractLsb' 0 16).toInt = (m : Int) := by
  simp only [BitVec.toInt_eq_toNat_cond, BitVec.extractLsb', BitVec.toNat_ofNat,
    Nat.shiftRight_eq_div_pow]
  omega

private theorem extractHi16_ofNat32_toInt (m : Nat) (hm : m < 256) :
    ((BitVec.ofNat 32 m).extractLsb' 16 16).toInt = 0 := by
  simp only [BitVec.toInt_eq_toNat_cond, BitVec.extractLsb', BitVec.toNat_ofNat,
    Nat.shiftRight_eq_div_pow]
  omega

theorem mobilityColumnContract_proven : MobilityColumnContract := by
  intro mobility w hm
  have wLow := BitVec.le_toInt w
  have wHigh := BitVec.toInt_lt (x := w)
  have sLow : -896 ≤ preScaledMobilityWeight w := by
    unfold preScaledMobilityWeight
    omega
  have sHigh : preScaledMobilityWeight w ≤ 889 := by
    unfold preScaledMobilityWeight
    omega
  refine ⟨sLow, sHigh, ?_, ?_⟩
  · unfold vpmaddwd32
    dsimp only
    rw [extractLo16_ofNat32_toInt mobility hm,
      extractHi16_ofNat32_toInt mobility hm,
      extractLo16_ofInt32_toInt (preScaledMobilityWeight w) (by omega) (by omega),
      Int.zero_mul, Int.add_zero]
  · unfold preScaledMobilityWeight
    congr 1
    rw [← Int.mul_assoc, Int.mul_comm (mobility : Int) 7]

end NeuralReversi.Eval.MainScratch
