module
public import NeuralReversi.Eval.SmallNetwork.Layout
public import NeuralReversi.Eval.OutputLayer.Score
public import NeuralReversi.Eval.FeatureTransformer.Forward

@[expose] public section

namespace NeuralReversi.Eval.SmallNetwork

open LinearLayer (sumPrefix)

inductive Kernel where
  | scalar | x86 | neon

/-- The 16-term output dot product: the scalar wrapping loop, one `VPMADDWD` reduced by
    `m256_hadd`, or two `SMULL`/`SMLAL` accumulators reduced by `ADDV`. -/
def dot (kernel : Kernel) (term : Nat → Int) : BitVec 32 :=
  match kernel with
  | .scalar => OutputLayer.wrapPrefix term (BitVec.ofInt 32 0) 16
  | .x86 => BitVec.ofInt 32 (OutputLayer.laneSum term 8 2 1)
  | .neon => BitVec.ofInt 32 (OutputLayer.laneSum term 8 1 2)

def DotContract : Prop :=
  ∀ (kernel : Kernel) (term : Nat → Int), dot kernel term = BitVec.ofInt 32 (sumPrefix term 16)

theorem dotContract_proven : DotContract := by
  intro kernel term
  cases kernel
  · unfold dot
    rw [OutputLayer.wrappingDotContract_proven, Int.zero_add]
  · exact congrArg (BitVec.ofInt 32) (OutputLayer.laneReductionContract_proven term 8 2 1)
  · exact congrArg (BitVec.ofInt 32) (OutputLayer.laneReductionContract_proven term 8 1 2)

/-- The hidden units are the pooled `OrbitD4SmallTable` outputs; they fit a non-negative `i16`
    lane, so each `VPMADDWD` pair sum is exact, and the NEON rounding shift of the pooled `u16`
    sum cannot wrap. -/
def HiddenContract : Prop :=
  ∀ (accs : List Int) (other weight weight' : Int), accs.length = 8 →
    0 ≤ other → other ≤ 254 → -32768 ≤ weight → weight ≤ 32767 →
    -32768 ≤ weight' → weight' ≤ 32767 →
    let hidden : Int := (FeatureTransformer.smallOutput accs : Nat)
    0 ≤ hidden ∧ hidden ≤ 254 ∧ FeatureTransformer.pooled accs + 128 < 2 ^ 16 ∧
      (BitVec.ofInt 32 (hidden * weight + other * weight')).toInt =
        hidden * weight + other * weight'

theorem hiddenContract_proven : HiddenContract := by
  intro accs other weight weight' len oLo oHi wLo wHi wLo' wHi'
  obtain ⟨_, noWrap, _, small⟩ := FeatureTransformer.poolRangeContract_proven accs len
  refine ⟨by omega, by omega, noWrap, ?_⟩
  exact (OutputLayer.widePairContract_proven _ other weight weight' ⟨by omega, by omega⟩
    ⟨oLo, by omega⟩ ⟨wLo, wHi⟩ ⟨wLo', wHi'⟩).2.2

/-- `NetworkSmall::evaluate` after the table lookup: `finalize_score` of the dot product. -/
def evaluate (kernel : Kernel) (hidden : Nat → Nat) (weight : Nat → Int) (bias : Int) : Int :=
  OutputLayer.networkScore
    (dot kernel (fun i => (hidden i : Int) * weight i) + BitVec.ofInt 32 bias)

def reference (hidden : Nat → Nat) (weight : Nat → Int) (bias : Int) : Int :=
  MidgameScoreRange.evalClamp
    ((BitVec.ofInt 32 (bias + sumPrefix (fun i => (hidden i : Int) * weight i) 16)).toInt / 64)

/-- Every backend adds the bias in wrapping `i32`, shifts by `OUTPUT_WEIGHT_SCALE_BITS` and
    clamps strictly inside the game-score range. -/
def ForwardContract : Prop :=
  ∀ (kernel : Kernel) (hidden : Nat → Nat) (weight : Nat → Int) (bias : Int),
    evaluate kernel hidden weight bias = reference hidden weight bias ∧
      MidgameAspiration.FiniteScore (evaluate kernel hidden weight bias)

theorem forwardContract_proven : ForwardContract := by
  intro kernel hidden weight bias
  unfold evaluate reference
  rw [dotContract_proven, ← BitVec.ofInt_add, Int.add_comm]
  exact OutputLayer.networkScoreContract_proven _

end NeuralReversi.Eval.SmallNetwork
