module

public import NeuralReversi.Eval.FeatureTransformer.Views

@[expose] public section

namespace NeuralReversi.Eval.FeatureTransformer

def wrapI16 (x : Int) : Int := (x + 32768) % 65536 - 32768

/-- `acc.clamp(0, 255)` of a wrapping `i16` accumulator. -/
def clampAct (acc : Int) : Nat :=
  if wrapI16 acc < 0 then 0 else if 255 < wrapI16 acc then 255 else (wrapI16 acc).toNat

def poolTerm (acc : Int) : Nat := (clampAct acc * clampAct acc + 4) / 8

def pooled (accs : List Int) : Nat := (accs.map poolTerm).sum

/-- `CompactD4PairTable` output: `min((pooled + 64) >> 7, 255)`. -/
def mainOutput (accs : List Int) : Nat := min ((pooled accs + 64) / 128) 255

/-- `OrbitD4SmallTable` output: `(pooled + 128) >> 8`. -/
def smallOutput (accs : List Int) : Nat := (pooled accs + 128) / 256

def accumulate (weight : Nat → Int) (bias : Int) (rows : List Nat) : Int :=
  bias + (rows.map weight).sum

/-- The accumulation loop: one wrapping `i16` addition per row. -/
def stepwise (weight : Nat → Int) (bias : Int) (rows : List Nat) : Int :=
  rows.foldl (fun acc row => wrapI16 (acc + weight row)) bias

def WrapContract : Prop :=
  ∀ weight bias rows, wrapI16 (stepwise weight bias rows) = wrapI16 (accumulate weight bias rows)

theorem wrapContract_proven : WrapContract := by
  intro weight bias rows
  induction rows generalizing bias with
  | nil => simp [stepwise, accumulate]
  | cons row rest ih =>
    have step := ih (wrapI16 (bias + weight row))
    simp only [stepwise, accumulate, List.foldl_cons, List.map_cons, List.sum_cons] at step ⊢
    rw [step]
    unfold wrapI16
    omega

private theorem poolTerm_le (acc : Int) : poolTerm acc ≤ 8128 := by
  have clamp : clampAct acc ≤ 255 := by
    unfold clampAct
    split
    · omega
    · split <;> omega
  have square := Nat.mul_le_mul clamp clamp
  unfold poolTerm
  omega

private theorem sum_le (terms : List Nat) (bound : Nat) (each : ∀ x ∈ terms, x ≤ bound) :
    terms.sum ≤ terms.length * bound := by
  induction terms with
  | nil => simp
  | cons x rest ih =>
    have head := each x (by simp)
    have tail := ih (fun y hy => each y (by simp [hy]))
    simp only [List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]
    omega

/-- The eight pooled terms and both rounding offsets fit `u16`, and both outputs fit `u8`. -/
def PoolRangeContract : Prop :=
  ∀ accs : List Int, accs.length = 8 →
    pooled accs ≤ 65024 ∧ pooled accs + 128 < 2 ^ 16 ∧ mainOutput accs ≤ 255 ∧
    smallOutput accs ≤ 254

theorem poolRangeContract_proven : PoolRangeContract := by
  intro accs len
  have bound : pooled accs ≤ 65024 := by
    have total := sum_le (accs.map poolTerm) 8128 (fun x hx => by
      obtain ⟨acc, _, rfl⟩ := List.mem_map.mp hx
      exact poolTerm_le acc)
    rw [List.length_map, len] at total
    exact total
  refine ⟨bound, by omega, Nat.min_le_right _ _, ?_⟩
  unfold smallOutput
  omega

theorem sum_perm {xs ys : List Int} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [List.sum_cons, ih]
  | swap x y l =>
    simp only [List.sum_cons]
    omega
  | trans _ _ left right => exact left.trans right

/-- Accumulators of the eight views for one output unit. -/
def unitViews (target : Nat → Nat → Nat × List Nat) (weight : Nat → Int) (bias : Int)
    (feature : Nat → Nat) : List Int :=
  (List.range 8).map fun v => accumulate weight bias (viewRows (fun p => target p v) feature)

def mainUnit (weight : Nat → Int) (bias : Int) (feature : Nat → Nat) : Nat :=
  mainOutput (unitViews target weight bias feature)

def smallUnit (weight : Nat → Int) (bias : Int) (feature : Nat → Nat) : Nat :=
  smallOutput (unitViews smallTarget weight bias feature)

/-- Board-level meaning of one output unit: pool the plain accumulators of the eight symmetric
    images of the board. -/
def boardViews (weight : Nat → Int) (bias : Int) (images : Nat → Nat → Nat) (view : Nat → Nat) :
    List Int :=
  (List.range 8).map fun v => accumulate weight bias (plainRows (images (view v)))

def SymmetryPoolingContract : Prop :=
  ∀ (weight : Nat → Int) (bias : Int) (d : Nat → Nat) (images : Nat → Nat → Nat),
    (∀ q, d q ≤ 2) →
    (∀ sym, sym < 8 → ∀ q, q < 64 → images sym (symSquare sym q) = d q) →
    mainUnit weight bias (fun p => codeNat d (patternAt p)) =
      mainOutput (boardViews weight bias images id) ∧
    smallUnit weight bias (fun p => codeNat d (patternAt p)) =
      smallOutput (boardViews weight bias images smallView)

theorem symmetryPoolingContract_proven : SymmetryPoolingContract := by
  intro weight bias d images digits moved
  have views : ∀ v, v < 8 → smallView v < 8 := by decide
  constructor
  · unfold mainUnit unitViews boardViews
    congr 1
    apply List.map_congr_left
    intro v mem
    have hv := List.mem_range.mp mem
    unfold accumulate
    rw [sum_perm (((symmetricViewContract_proven d (images v) v hv digits).1 (moved v hv)).map _)]
    rfl
  · unfold smallUnit unitViews boardViews
    congr 1
    apply List.map_congr_left
    intro v mem
    have hv := List.mem_range.mp mem
    unfold accumulate
    rw [sum_perm (((symmetricViewContract_proven d (images (smallView v)) v hv digits).2
      (moved _ (views v hv))).map _)]

end NeuralReversi.Eval.FeatureTransformer
