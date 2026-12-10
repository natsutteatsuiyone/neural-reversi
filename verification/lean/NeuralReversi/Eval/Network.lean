module
public import NeuralReversi.Eval.LayerStack
public import NeuralReversi.Eval.FeatureTransformer.Forward
public import NeuralReversi.Eval.Nrw1

@[expose] public section

namespace NeuralReversi.Eval.Network

/-- `ceil_to_multiple`. -/
def ceilToMultiple (n base : Nat) : Nat := (n + base - 1) / base * base

/-- The dimension constants of `network.rs`, and the tensors `LayerStack::load` reads for each
    of the sixty stacks that follow the seven input tables. -/
def DimensionsContract : Prop :=
  let l1Input := 32 + 32
  let l2Input := 16 * 2
  let l2Act := 32 * 2
  l1Input = 64 ∧ ceilToMultiple l1Input 32 = l1Input ∧ ceilToMultiple 16 16 = 16 ∧
  ceilToMultiple l2Input 32 = l2Input ∧ ceilToMultiple 32 32 = 32 ∧
  l2Input + l2Act + l1Input = OutputLayer.inputDims ∧ 60 / 6 = 10 ∧
  Nrw1.mainFields.drop 14 = (List.replicate 60 [Nrw1.Field.rawI32 16, .riceI8 (16 * l1Input),
    .rawI32 32, .riceI8 (32 * l2Input), .rawI32 1, .riceI16 OutputLayer.inputDims]).flatten

theorem dimensionsContract_proven : DimensionsContract := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- `layer_stacks[ply]` and `input_tables[ply / PHASED_INPUT_BUCKET_SIZE]` are in bounds exactly
    for the sixty plies, and each phase table serves ten consecutive plies. -/
def RouteContract : Prop :=
  ∀ ply : Nat, (ply / 10 < 6 ↔ ply < 60) ∧
    (∀ bucket, ply / 10 = bucket ↔ 10 * bucket ≤ ply ∧ ply < 10 * (bucket + 1))

theorem routeContract_proven : RouteContract := by
  intro ply
  exact ⟨by omega, fun _ => by omega⟩

/-- `l1_input`: byte `i` pools the eight view accumulators of unit `i` (the 32 shared units, then
    the 32 units of the ply's phase table). -/
def l1Input (views : Nat → List Int) (i : Nat) : Int :=
  (FeatureTransformer.mainOutput (views i) : Nat)

/-- `Network::evaluate` for one ply: the canonical layer stack on the pooled input bytes. -/
def evaluate (stack : LayerStack.Weights) (views : Nat → List Int) : Int :=
  LayerStack.score stack (l1Input views)

/-- The pooled bytes satisfy the input range the dense kernels need, so every backend returns
    the canonical score, and that score is finite. -/
def EvaluateContract : Prop :=
  ∀ (backend : Activations.Backend) (first second : LinearLayer.DotKernel)
    (stack : LayerStack.Weights) (views : Nat → List Int),
    LayerStack.ByteWeights stack.l1 → LayerStack.ByteWeights stack.l2 →
    LayerStack.ByteInput (l1Input views) ∧
    OutputLayer.networkScore
        (LayerStack.dispatchedRaw backend first second stack (l1Input views)) =
      evaluate stack views ∧
    MidgameAspiration.FiniteScore (evaluate stack views)

theorem evaluateContract_proven : EvaluateContract := by
  intro backend first second stack views h1 h2
  have bytes : LayerStack.ByteInput (l1Input views) := by
    intro i _
    unfold l1Input FeatureTransformer.mainOutput
    omega
  refine ⟨bytes, ?_, (LayerStack.stackScoreContract_proven backend first second stack _ bytes h1 h2).2⟩
  rw [LayerStack.stackContract_proven backend first second stack _ bytes h1 h2]
  rfl

end NeuralReversi.Eval.Network
