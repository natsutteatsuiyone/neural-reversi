module

@[expose] public section

namespace NeuralReversi.Eval.Activations

def satU8 (x : Int) : Int := min (max 0 x) 255
def satI16 (x : Int) : Int := min (max (-32768) x) 32767
def satI32 (x : Int) : Int := min (max (-2147483648) x) 2147483647

/-- Nearest-rounded clipped ReLU: `(x + 32) >> 6` clamped to a byte. -/
def reluSpec (x : Int) : Int := satU8 ((x + 32) / 64)

/-- Nearest-rounded square: `(x^2 + 2^19) >> 20` capped at 255. -/
def squareSpec (x : Int) : Int := satU8 ((x * x + 524288) / 1048576)

/-- `i32::saturating_add` of the rounding term, arithmetic shift, clamp. -/
def scalarRelu (x : Int) : Int := satU8 (satI32 (x + 32) / 64)

def scalarSquare (x : Int) : Int :=
  let s := satI16 x
  min ((s * s + 524288) / 1048576) 255

/-- PMULHW, PADDW with the rounding term, PSRLW by four, then PACKUSWB. -/
def x86Square (x : Int) : Int :=
  let s := satI16 x
  satU8 ((s * s / 65536 + 8) / 16)

/-- PADDSW with the rounding term, PSRAW by six, then PACKUSWB. -/
def x86Relu (x : Int) : Int := satU8 (satI16 (satI16 x + 32) / 64)

/-- The i16 register variant clamps with PMINSW instead of packing. -/
def x86SquareWord (x : Int) : Int :=
  let s := satI16 x
  min ((s * s / 65536 + 8) / 16) 255

def x86ReluWord (x : Int) : Int := max (min (satI16 (satI16 x + 32) / 64) 255) 0

/-- SQDMULH doubles the product and saturates its high half; SQRSHRUN rounds, shifts and saturates. -/
def neonSquare (x : Int) : Int :=
  let s := satI16 x
  satU8 ((satI16 (2 * (s * s) / 65536) + 16) / 32)

def neonRelu (x : Int) : Int := satU8 ((satI16 x + 32) / 64)

private theorem satU8_bounds (x : Int) : 0 ≤ satU8 x ∧ satU8 x ≤ 255 := by
  unfold satU8
  omega

private theorem satI16_bounds (x : Int) : -32768 ≤ satI16 x ∧ satI16 x ≤ 32767 := by
  unfold satI16
  omega

private theorem satI16_eq_self {x : Int} (lo : -32768 ≤ x) (hi : x ≤ 32767) :
    satI16 x = x := by
  unfold satI16
  omega

private theorem square_le_square {a b : Int} (hn : 0 ≤ a) (hle : a ≤ b) : a * a ≤ b * b :=
  Int.le_trans (Int.mul_le_mul_of_nonneg_left hle hn)
    (Int.mul_le_mul_of_nonneg_right hle (Int.le_trans hn hle))

private theorem square_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

private theorem satI16_square_bounds (x : Int) :
    0 ≤ satI16 x * satI16 x ∧ satI16 x * satI16 x ≤ 1073741824 := by
  obtain ⟨lo, hi⟩ := satI16_bounds x
  refine ⟨square_nonneg _, ?_⟩
  by_cases hn : 0 ≤ satI16 x
  · exact square_le_square hn (by omega : satI16 x ≤ 32768)
  · have bound := square_le_square (a := -satI16 x) (b := 32768) (by omega) (by omega)
    simpa only [Int.neg_mul_neg, show (32768 : Int) * 32768 = 1073741824 from rfl] using bound

/-- The scalar sum fits u64, and the x86 word stays below the sign bit, so PADDW cannot wrap and the
    logical PSRLW equals an arithmetic shift. -/
theorem squareIntermediateBounds (x : Int) :
    0 ≤ satI16 x * satI16 x + 524288 ∧ satI16 x * satI16 x + 524288 < 2^64 ∧
    0 ≤ satI16 x * satI16 x / 65536 + 8 ∧ satI16 x * satI16 x / 65536 + 8 ≤ 16392 := by
  obtain ⟨lo, hi⟩ := satI16_square_bounds x
  omega

private theorem square_ge_at_clip (x : Int) (h : x < -32768 ∨ 32767 < x) :
    32767 * 32767 ≤ x * x := by
  rcases h with low | high
  · have hmul := square_le_square (a := 32767) (b := -x) (by decide) (by omega)
    simpa only [Int.neg_mul_neg] using hmul
  · exact square_le_square (by decide) (by omega)

theorem scalarRelu_sound (x : Int) : scalarRelu x = reluSpec x := by
  unfold scalarRelu reluSpec satI32 satU8
  omega

theorem scalarSquare_sound (x : Int) : scalarSquare x = squareSpec x := by
  obtain low | high | mid : x < -32768 ∨ 32767 < x ∨ (-32768 ≤ x ∧ x ≤ 32767) := by omega
  · have saturated : satI16 x = -32768 := by unfold satI16; omega
    have big := square_ge_at_clip x (.inl low)
    simp only [scalarSquare, squareSpec, satU8, saturated]
    omega
  · have saturated : satI16 x = 32767 := by unfold satI16; omega
    have big := square_ge_at_clip x (.inr high)
    simp only [scalarSquare, squareSpec, satU8, saturated]
    omega
  · have nn := square_nonneg x
    simp only [scalarSquare, squareSpec, satI16_eq_self mid.1 mid.2, satU8]
    omega

theorem x86Square_sound (x : Int) : x86Square x = squareSpec x := by
  rw [← scalarSquare_sound x]
  have nn := square_nonneg (satI16 x)
  simp only [x86Square, scalarSquare, satU8]
  omega

theorem x86SquareWord_sound (x : Int) : x86SquareWord x = squareSpec x := by
  rw [← x86Square_sound x]
  have nn := square_nonneg (satI16 x)
  simp only [x86Square, x86SquareWord, satU8]
  omega

theorem x86Relu_sound (x : Int) : x86Relu x = reluSpec x := by
  unfold x86Relu reluSpec satI16 satU8
  omega

theorem x86ReluWord_sound (x : Int) : x86ReluWord x = reluSpec x := by
  unfold x86ReluWord reluSpec satI16 satU8
  omega

theorem neonSquare_sound (x : Int) : neonSquare x = squareSpec x := by
  rw [← scalarSquare_sound x]
  obtain ⟨nn, hi⟩ := satI16_square_bounds x
  simp only [neonSquare, scalarSquare, satU8]
  generalize satI16 x * satI16 x = n at *
  unfold satI16
  omega

theorem neonRelu_sound (x : Int) : neonRelu x = reluSpec x := by
  unfold neonRelu reluSpec satI16 satU8
  omega

inductive Backend where
  | scalar | avx2 | avx512 | neon

/-- PACKSSDW packs within 128-bit lanes: result word `w` reads this i32 of the two operands laid
    end to end, where one operand holds `half` values. -/
def packsSource (half w : Nat) : Nat := w % 8 / 4 * half + w / 8 * 4 + w % 4

/-- The 16-lane kernel as stored: PACKUSWB places eight squares then eight ReLUs in each lane. -/
def paired16Output (backend : Backend) (input : Nat → Int) (i : Nat) : Int :=
  match backend with
  | .scalar => if i < 16 then scalarSquare (input i) else scalarRelu (input (i - 16))
  | .neon => if i < 16 then neonSquare (input i) else neonRelu (input (i - 16))
  | .avx512 =>
    let x := input (i / 16 * 8 + i % 8)
    if i % 16 < 8 then x86Square x else x86Relu x
  | .avx2 =>
    let x := input (packsSource 8 (i / 16 * 8 + i % 8))
    if i % 16 < 8 then x86Square x else x86Relu x

def avx512Paired16Order : List Nat :=
  [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15, 24,
    25, 26, 27, 28, 29, 30, 31]

def avx2Paired16Order : List Nat :=
  [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27, 4, 5, 6, 7, 12, 13, 14, 15, 20,
    21, 22, 23, 28, 29, 30, 31]

def paired16StoreOrder (backend : Backend) (i : Nat) : Nat :=
  match backend with
  | .avx512 => avx512Paired16Order.getD i i
  | .avx2 => avx2Paired16Order.getD i i
  | .scalar | .neon => i

/-- Canonical order: sixteen squares followed by sixteen ReLUs. -/
def canonical16 (input : Nat → Int) (j : Nat) : Int :=
  if j < 16 then squareSpec (input j) else reluSpec (input (j - 16))

private theorem avx512Paired16_selection : ∀ i : Fin 32,
    let o := avx512Paired16Order.getD i.val i.val
    o < 32 ∧ (i.val % 16 < 8 → o < 16 ∧ i.val / 16 * 8 + i.val % 8 = o) ∧
      (¬ i.val % 16 < 8 → ¬ o < 16 ∧ i.val / 16 * 8 + i.val % 8 = o - 16) := by
  decide

private theorem avx2Paired16_selection : ∀ i : Fin 32,
    let o := avx2Paired16Order.getD i.val i.val
    o < 32 ∧ (i.val % 16 < 8 → o < 16 ∧ packsSource 8 (i.val / 16 * 8 + i.val % 8) = o) ∧
      (¬ i.val % 16 < 8 → ¬ o < 16 ∧ packsSource 8 (i.val / 16 * 8 + i.val % 8) = o - 16) := by
  decide

private theorem canonical16_bounds (input : Nat → Int) (j : Nat) :
    0 ≤ canonical16 input j ∧ canonical16 input j ≤ 255 := by
  unfold canonical16
  split
  · exact satU8_bounds _
  · exact satU8_bounds _

private theorem paired16_eq (backend : Backend) (input : Nat → Int) (i : Nat) (within : i < 32) :
    paired16StoreOrder backend i < 32 ∧
      paired16Output backend input i = canonical16 input (paired16StoreOrder backend i) := by
  cases backend with
  | scalar =>
    refine ⟨within, ?_⟩
    change (if i < 16 then scalarSquare (input i) else scalarRelu (input (i - 16))) =
      canonical16 input i
    unfold canonical16
    rw [scalarSquare_sound, scalarRelu_sound]
  | neon =>
    refine ⟨within, ?_⟩
    change (if i < 16 then neonSquare (input i) else neonRelu (input (i - 16))) =
      canonical16 input i
    unfold canonical16
    rw [neonSquare_sound, neonRelu_sound]
  | avx512 =>
    have sel := avx512Paired16_selection ⟨i, within⟩
    dsimp only at sel
    refine ⟨sel.1, ?_⟩
    by_cases h : i % 16 < 8
    · obtain ⟨lt, src⟩ := sel.2.1 h
      simp only [paired16Output, paired16StoreOrder, canonical16, h, lt, ↓reduceIte, src,
        x86Square_sound]
    · obtain ⟨nlt, src⟩ := sel.2.2 h
      simp only [paired16Output, paired16StoreOrder, canonical16, h, nlt, ↓reduceIte, src,
        x86Relu_sound]
  | avx2 =>
    have sel := avx2Paired16_selection ⟨i, within⟩
    dsimp only at sel
    refine ⟨sel.1, ?_⟩
    by_cases h : i % 16 < 8
    · obtain ⟨lt, src⟩ := sel.2.1 h
      simp only [paired16Output, paired16StoreOrder, canonical16, h, lt, ↓reduceIte, src,
        x86Square_sound]
    · obtain ⟨nlt, src⟩ := sel.2.2 h
      simp only [paired16Output, paired16StoreOrder, canonical16, h, nlt, ↓reduceIte, src,
        x86Relu_sound]

def Paired16Contract : Prop :=
  ∀ (backend : Backend) (input : Nat → Int) (i : Nat), i < 32 →
    let source := paired16StoreOrder backend i
    source < 32 ∧ paired16Output backend input i = canonical16 input source ∧
      0 ≤ paired16Output backend input i ∧ paired16Output backend input i ≤ 255

theorem paired16Contract_proven : Paired16Contract := by
  intro backend input i within
  obtain ⟨bound, equal⟩ := paired16_eq backend input i within
  exact ⟨bound, equal, equal ▸ canonical16_bounds input _⟩

/-- Input lane feeding position `p` of one 32-lane half of the i16 register kernels. -/
def paired32Word (backend : Backend) (p : Nat) : Nat :=
  match backend with
  | .avx512 => packsSource 16 p
  | .avx2 => p / 16 * 16 + packsSource 8 (p % 16)
  | .scalar | .neon => p

/-- The 32-lane kernel as consumed by the output layer: all squares, then all ReLUs. -/
def paired32Output (backend : Backend) (input : Nat → Int) (i : Nat) : Int :=
  let x := input (paired32Word backend (i % 32))
  match backend with
  | .scalar => if i < 32 then scalarSquare x else scalarRelu x
  | .neon => if i < 32 then neonSquare x else neonRelu x
  | .avx2 | .avx512 => if i < 32 then x86SquareWord x else x86ReluWord x

def paired32StoreOrder (backend : Backend) (i : Nat) : Nat :=
  match backend with
  | .avx512 => i / 32 * 32 + i % 32 % 8 / 4 * 16 + i % 32 / 8 * 4 + i % 32 % 8 % 4
  | .avx2 =>
    i / 32 * 32 + i % 32 / 16 * 16 + i % 32 % 16 % 8 / 4 * 8 + i % 32 % 16 / 8 * 4 +
      i % 32 % 16 % 4
  | .scalar | .neon => i

def canonical32 (input : Nat → Int) (j : Nat) : Int :=
  if j < 32 then squareSpec (input j) else reluSpec (input (j - 32))

private theorem paired32_selection (backend : Backend) : ∀ i : Fin 64,
    let o := paired32StoreOrder backend i.val
    o < 64 ∧ (i.val < 32 → o < 32 ∧ paired32Word backend (i.val % 32) = o) ∧
      (¬ i.val < 32 → ¬ o < 32 ∧ paired32Word backend (i.val % 32) = o - 32) := by
  cases backend <;> decide

private theorem canonical32_bounds (input : Nat → Int) (j : Nat) :
    0 ≤ canonical32 input j ∧ canonical32 input j ≤ 255 := by
  unfold canonical32
  split
  · exact satU8_bounds _
  · exact satU8_bounds _

private theorem paired32_eq (backend : Backend) (input : Nat → Int) (i : Nat) (within : i < 64) :
    paired32StoreOrder backend i < 64 ∧
      paired32Output backend input i = canonical32 input (paired32StoreOrder backend i) := by
  have sel := paired32_selection backend ⟨i, within⟩
  dsimp only at sel
  refine ⟨sel.1, ?_⟩
  by_cases h : i < 32
  · obtain ⟨lt, src⟩ := sel.2.1 h
    cases backend <;>
      simp only [paired32Output, canonical32, h, lt, ↓reduceIte, src, scalarSquare_sound,
        neonSquare_sound, x86SquareWord_sound]
  · obtain ⟨nlt, src⟩ := sel.2.2 h
    cases backend <;>
      simp only [paired32Output, canonical32, h, nlt, ↓reduceIte, src, scalarRelu_sound,
        neonRelu_sound, x86ReluWord_sound]

def Paired32Contract : Prop :=
  ∀ (backend : Backend) (input : Nat → Int) (i : Nat), i < 64 →
    let source := paired32StoreOrder backend i
    source < 64 ∧ paired32Output backend input i = canonical32 input source ∧
      0 ≤ paired32Output backend input i ∧ paired32Output backend input i ≤ 255

theorem paired32Contract_proven : Paired32Contract := by
  intro backend input i within
  obtain ⟨bound, equal⟩ := paired32_eq backend input i within
  exact ⟨bound, equal, equal ▸ canonical32_bounds input _⟩

theorem paired16StoreOrder_perm (backend : Backend) :
    List.Perm ((List.range 32).map (paired16StoreOrder backend)) (List.range 32) := by
  cases backend <;> decide

theorem paired32StoreOrder_perm (backend : Backend) :
    List.Perm ((List.range 64).map (paired32StoreOrder backend)) (List.range 64) := by
  cases backend <;> decide

theorem wordSum_perm {xs ys : List (BitVec 32)} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [List.sum_cons, ih]
  | swap x y l =>
    simp only [List.sum_cons]
    rw [← BitVec.add_assoc, ← BitVec.add_assoc, BitVec.add_comm x y]
  | trans _ _ left right => exact left.trans right

/-- A consumer whose physical weight `i` is the canonical weight `order i` reads the stored
    activations as if both were in canonical order. -/
def PermutedDotContract : Prop :=
  ∀ (backend : Backend) (input : Nat → Int) (weights : Nat → BitVec 32),
    ((List.range 32).map fun i =>
        BitVec.ofInt 32 (paired16Output backend input i) * weights (paired16StoreOrder backend i)).sum =
      ((List.range 32).map fun j => BitVec.ofInt 32 (canonical16 input j) * weights j).sum ∧
    ((List.range 64).map fun i =>
        BitVec.ofInt 32 (paired32Output backend input i) * weights (paired32StoreOrder backend i)).sum =
      ((List.range 64).map fun j => BitVec.ofInt 32 (canonical32 input j) * weights j).sum

theorem permutedDotContract_proven : PermutedDotContract := by
  intro backend input weights
  constructor
  · have eq : ((List.range 32).map fun i =>
        BitVec.ofInt 32 (paired16Output backend input i) * weights (paired16StoreOrder backend i)) =
        ((List.range 32).map (paired16StoreOrder backend)).map
          (fun j => BitVec.ofInt 32 (canonical16 input j) * weights j) := by
      rw [List.map_map]
      apply List.map_congr_left
      intro i mem
      simp only [Function.comp_apply, (paired16_eq backend input i (List.mem_range.mp mem)).2]
    rw [eq]
    exact wordSum_perm ((paired16StoreOrder_perm backend).map _)
  · have eq : ((List.range 64).map fun i =>
        BitVec.ofInt 32 (paired32Output backend input i) * weights (paired32StoreOrder backend i)) =
        ((List.range 64).map (paired32StoreOrder backend)).map
          (fun j => BitVec.ofInt 32 (canonical32 input j) * weights j) := by
      rw [List.map_map]
      apply List.map_congr_left
      intro i mem
      simp only [Function.comp_apply, (paired32_eq backend input i (List.mem_range.mp mem)).2]
    rw [eq]
    exact wordSum_perm ((paired32StoreOrder_perm backend).map _)

end NeuralReversi.Eval.Activations
