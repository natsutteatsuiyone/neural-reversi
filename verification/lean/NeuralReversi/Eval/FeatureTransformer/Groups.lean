module

public import NeuralReversi.Eval.FeatureTransformer.Orbits

@[expose] public section

namespace NeuralReversi.Eval.FeatureTransformer

def rev10Pos : List Nat := [7, 6, 5, 4, 3, 2, 1, 0, 9, 8]
def transposePos : List Nat := [0, 3, 6, 1, 4, 7, 2, 5, 8]
def rev8Pos : List Nat := [7, 6, 5, 4, 3, 2, 1, 0]
def flipHPos : List Nat := [3, 2, 1, 0, 7, 6, 5, 4]
def flipVPos : List Nat := [4, 5, 6, 7, 0, 1, 2, 3]
def rev7Pos : List Nat := [6, 5, 4, 3, 2, 1, 0]

def rev10Pairs : Nat := (3 ^ 10 + 3 ^ 5) / 2
def transposePairs : Nat := (3 ^ 9 + 3 ^ 6) / 2
def rev8Pairs : Nat := (3 ^ 8 + 3 ^ 4) / 2
def kleinOrbits : Nat := (3 ^ 8 + 3 * 3 ^ 4) / 4
def rev7Pairs : Nat := (3 ^ 7 + 3 ^ 4) / 2

/-- One D4 orbit group of `CompactD4PairTable`: `per` patterns starting at `first`, the digit
    orders of its orientations, and its first 64-byte row (`pair_layout::G*_OFF`). -/
structure Group where
  first : Nat
  per : Nat
  digits : Nat
  poss : List (List Nat)
  rowBase : Nat
deriving DecidableEq

def g0 : Group := ⟨0, 4, 10, [List.range 10, rev10Pos], 0⟩
def g1 : Group := ⟨4, 8, 10, [List.range 10], g0.rowBase + rev10Pairs * 8⟩
def g2 : Group := ⟨12, 4, 9, [List.range 9, transposePos], g1.rowBase + 3 ^ 10 * 8⟩
def g3 : Group := ⟨16, 4, 9, [List.range 9, transposePos], g2.rowBase + transposePairs * 8⟩
def g4 : Group := ⟨20, 4, 8, [List.range 8, flipHPos], g3.rowBase + transposePairs * 8⟩
def g5 : Group := ⟨24, 2, 8, [List.range 8, rev8Pos], g4.rowBase + rev8Pairs * 8⟩
def g6 : Group :=
  ⟨26, 2, 8, [List.range 8, flipHPos, flipVPos, rev8Pos], (g5.rowBase + rev8Pairs * 4 + 7) / 8 * 8⟩
def g7 : Group := ⟨28, 4, 7, [List.range 7, rev7Pos], g6.rowBase + kleinOrbits * 8⟩

def totalRows : Nat := g7.rowBase + rev7Pairs * 8

def groups : List Group := [g0, g1, g2, g3, g4, g5, g6, g7]

def groupOf (p : Nat) : Group :=
  if p < 4 then g0 else if p < 12 then g1 else if p < 16 then g2 else if p < 20 then g3
  else if p < 24 then g4 else if p < 26 then g5 else if p < 28 then g6 else g7

/-- `pair_layout::VIEW_SLOT_BYTES` in 64-byte rows. -/
def viewSlots : List (List Nat) :=
  [[0, 3, 5, 6, 1, 4, 2, 7], [1, 2, 4, 7, 0, 5, 3, 6], [2, 4, 7, 1, 6, 3, 0, 5], [3, 5, 6, 0, 7, 2, 1, 4],
   [0, 6, 3, 5, 2, 1, 4, 7], [1, 7, 2, 4, 3, 0, 5, 6], [2, 4, 1, 7, 0, 3, 6, 5], [3, 5, 0, 6, 1, 2, 7, 4],
   [4, 1, 7, 2, 5, 6, 0, 3], [5, 0, 6, 3, 4, 7, 1, 2], [6, 3, 5, 0, 7, 4, 2, 1], [7, 2, 4, 1, 6, 5, 3, 0],
   [0, 5, 3, 6, 2, 1, 4, 7], [1, 7, 2, 4, 3, 0, 6, 5], [2, 4, 1, 7, 0, 3, 5, 6], [3, 6, 0, 5, 1, 2, 7, 4],
   [0, 5, 3, 6, 2, 1, 4, 7], [1, 7, 2, 4, 3, 0, 6, 5], [2, 4, 1, 7, 0, 3, 5, 6], [3, 6, 0, 5, 1, 2, 7, 4],
   [0, 3, 5, 6, 1, 4, 2, 7], [1, 2, 4, 7, 0, 5, 3, 6], [2, 4, 7, 1, 6, 3, 0, 5], [3, 5, 6, 0, 7, 2, 1, 4],
   [0, 1, 2, 3, 3, 1, 0, 2], [1, 2, 3, 0, 2, 0, 3, 1], [0, 5, 6, 3, 4, 2, 1, 7], [1, 2, 7, 4, 3, 5, 0, 6],
   [0, 3, 5, 6, 7, 2, 1, 4], [1, 2, 4, 7, 6, 3, 0, 5], [2, 4, 7, 1, 5, 0, 6, 3], [3, 5, 6, 0, 4, 1, 7, 2]]

def slotOf (p v : Nat) : Nat := (viewSlots.getD p []).getD v 0

def GroupShapeContract : Prop :=
  (∀ p, groupOf p ∈ groups) ∧
  (∀ g ∈ groups, PosGroup g.digits g.poss ∧ Shape g.poss.length g.per ∧
    g.rowBase % (g.poss.length * g.per) = 0) ∧
  ∀ p, p < 32 → ∀ v, v < 8 → slotOf p v < (groupOf p).poss.length * (groupOf p).per

theorem groupShapeContract_proven : GroupShapeContract := by
  refine ⟨?_, by decide, by decide⟩
  intro p
  unfold groupOf
  repeat' split
  all_goals decide

/-- Group offsets are contiguous, byte offsets fit `u32` and canon entries fit `u16`. -/
def LayoutContract : Prop :=
  g1.rowBase = 237168 ∧ g2.rowBase = 709560 ∧ g3.rowBase = 791208 ∧ g4.rowBase = 872856 ∧
  g5.rowBase = 899424 ∧ g5.rowBase + rev8Pairs * 4 ≤ g6.rowBase ∧ g6.rowBase = 912712 ∧
  g7.rowBase = 926320 ∧ totalRows = 935392 ∧ totalRows * 64 < 2 ^ 32 ∧
  2 * rev10Pairs ≤ 2 ^ 16 ∧ 4 * kleinOrbits ≤ 2 ^ 16

theorem layoutContract_proven : LayoutContract := by
  unfold LayoutContract
  decide

private def rev10Fast (x : Nat) : Nat :=
  (((((((((x / 9 % 3) * 3 + x / 27 % 3) * 3 + x / 81 % 3) * 3 + x / 243 % 3) * 3 + x / 729 % 3)
    * 3 + x / 2187 % 3) * 3 + x / 6561 % 3) * 3 + x / 19683 % 3) * 3 + x % 3) * 3 + x / 3 % 3

private theorem rev10Fast_eq (x : Nat) : remap 10 rev10Pos x = rev10Fast x := by
  simp [remap, rev10Pos, digitAt, rev10Fast]

private def transposeFast (x : Nat) : Nat :=
  ((((((((x / 6561 % 3) * 3 + x / 243 % 3) * 3 + x / 9 % 3) * 3 + x / 2187 % 3) * 3 + x / 81 %
    3) * 3 + x / 3 % 3) * 3 + x / 729 % 3) * 3 + x / 27 % 3) * 3 + x % 3

private theorem transposeFast_eq (x : Nat) : remap 9 transposePos x = transposeFast x := by
  simp [remap, transposePos, digitAt, transposeFast]

private def rev8Fast (x : Nat) : Nat :=
  (((((((x % 3) * 3 + x / 3 % 3) * 3 + x / 9 % 3) * 3 + x / 27 % 3) * 3 + x / 81 % 3) * 3 + x /
    243 % 3) * 3 + x / 729 % 3) * 3 + x / 2187 % 3

private theorem rev8Fast_eq (x : Nat) : remap 8 rev8Pos x = rev8Fast x := by
  simp [remap, rev8Pos, digitAt, rev8Fast]

private def flipHFast (x : Nat) : Nat :=
  (((((((x / 81 % 3) * 3 + x / 243 % 3) * 3 + x / 729 % 3) * 3 + x / 2187 % 3) * 3 + x % 3) * 3
    + x / 3 % 3) * 3 + x / 9 % 3) * 3 + x / 27 % 3

private theorem flipHFast_eq (x : Nat) : remap 8 flipHPos x = flipHFast x := by
  simp [remap, flipHPos, digitAt, flipHFast]

private def flipVFast (x : Nat) : Nat :=
  (((((((x / 27 % 3) * 3 + x / 9 % 3) * 3 + x / 3 % 3) * 3 + x % 3) * 3 + x / 2187 % 3) * 3 + x
    / 729 % 3) * 3 + x / 243 % 3) * 3 + x / 81 % 3

private theorem flipVFast_eq (x : Nat) : remap 8 flipVPos x = flipVFast x := by
  simp [remap, flipVPos, digitAt, flipVFast]

private def rev7Fast (x : Nat) : Nat :=
  ((((((x % 3) * 3 + x / 3 % 3) * 3 + x / 9 % 3) * 3 + x / 27 % 3) * 3 + x / 81 % 3) * 3 + x /
    243 % 3) * 3 + x / 729 % 3

private theorem rev7Fast_eq (x : Nat) : remap 7 rev7Pos x = rev7Fast x := by
  simp [remap, rev7Pos, digitAt, rev7Fast]

private theorem isMin_one (n x : Nat) (hx : x < 3 ^ n) : isMin n [List.range n] x = true := by
  have e : isMin n [List.range n] x = (decide (x ≤ remap n (List.range n) x) && true) := rfl
  rw [e, remap_identity n x hx]
  simp

private theorem isMin_two (n : Nat) (a : List Nat) (x : Nat) (hx : x < 3 ^ n) :
    isMin n [List.range n, a] x = decide (x ≤ remap n a x) := by
  have e : isMin n [List.range n, a] x =
      (decide (x ≤ remap n (List.range n) x) && (decide (x ≤ remap n a x) && true)) := rfl
  rw [e, remap_identity n x hx]
  simp

private theorem count_two (n : Nat) (a : List Nat) (fast : Nat → Nat)
    (fastEq : ∀ x, remap n a x = fast x) :
    rank n [List.range n, a] (3 ^ n) = sumBlock (fun x => decide (x ≤ fast x)) n 0 := by
  unfold rank
  rw [sumBlock_eq]
  apply countFrom_congr
  intro x _ hx
  rw [isMin_two n a x (by omega), fastEq]

private theorem count_klein :
    rank 8 g6.poss (3 ^ 8) = sumBlock
      (fun x => decide (x ≤ flipHFast x) && (decide (x ≤ flipVFast x) && decide (x ≤ rev8Fast x)))
      8 0 := by
  unfold rank
  rw [sumBlock_eq]
  apply countFrom_congr
  intro x _ hx
  have e : isMin 8 g6.poss x =
      (decide (x ≤ remap 8 (List.range 8) x) && (decide (x ≤ remap 8 flipHPos x) &&
        (decide (x ≤ remap 8 flipVPos x) && (decide (x ≤ remap 8 rev8Pos x) && true)))) := rfl
  rw [e, remap_identity 8 x (by omega), flipHFast_eq, flipVFast_eq, rev8Fast_eq]
  simp

/-- Every builder returns the orbit count its `assert_eq!` expects, and those counts size the
    groups. -/
def OrbitCountContract : Prop :=
  rank 10 g0.poss (3 ^ 10) = rev10Pairs ∧ rank 10 g1.poss (3 ^ 10) = 3 ^ 10 ∧
  rank 9 g2.poss (3 ^ 9) = transposePairs ∧ rank 8 g4.poss (3 ^ 8) = rev8Pairs ∧
  rank 8 g5.poss (3 ^ 8) = rev8Pairs ∧ rank 8 g6.poss (3 ^ 8) = kleinOrbits ∧
  rank 7 g7.poss (3 ^ 7) = rev7Pairs

theorem orbitCountContract_proven : OrbitCountContract := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [show g0.poss = [List.range 10, rev10Pos] from rfl, count_two 10 _ _ rev10Fast_eq]
    decide +kernel
  · exact countFrom_all _ _ (fun x hx => isMin_one 10 x hx)
  · rw [show g2.poss = [List.range 9, transposePos] from rfl, count_two 9 _ _ transposeFast_eq]
    decide +kernel
  · rw [show g4.poss = [List.range 8, flipHPos] from rfl, count_two 8 _ _ flipHFast_eq]
    decide +kernel
  · rw [show g5.poss = [List.range 8, rev8Pos] from rfl, count_two 8 _ _ rev8Fast_eq]
    decide +kernel
  · rw [count_klein]
    decide +kernel
  · rw [show g7.poss = [List.range 7, rev7Pos] from rfl, count_two 7 _ _ rev7Fast_eq]
    decide +kernel

/-- Group `4..12` has no canon table: its canon index is the code itself (`val << 9`). -/
theorem canon_identity (n val : Nat) (hv : val < 3 ^ n) : canon n [List.range n] val = val := by
  have m : orbitMin n [List.range n] val = val := by
    have e : orbitMin n [List.range n] val = min val (remap n (List.range n) val) := rfl
    rw [e, remap_identity n val hv, Nat.min_self]
  have o := orientation_lt n [List.range n] val val (Nat.zero_lt_succ 0)
  have r : rank n [List.range n] val = val :=
    countFrom_all _ val (fun x hx => isMin_one n x (by omega))
  unfold canon
  rw [m, r]
  simp only [List.length_cons, List.length_nil] at o ⊢
  omega

theorem groupRows_fit (g : Group) (member : g ∈ groups) :
    g.rowBase + g.poss.length * g.per * rank g.digits g.poss (3 ^ g.digits) ≤ totalRows := by
  obtain ⟨c0, c1, c2, c4, c5, c6, c7⟩ := orbitCountContract_proven
  simp only [groups, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · rw [show rank g0.digits g0.poss (3 ^ g0.digits) = rev10Pairs from c0]
    decide
  · rw [show rank g1.digits g1.poss (3 ^ g1.digits) = 3 ^ 10 from c1]
    decide
  · rw [show rank g2.digits g2.poss (3 ^ g2.digits) = transposePairs from c2]
    decide
  · rw [show rank g3.digits g3.poss (3 ^ g3.digits) = transposePairs from c2]
    decide
  · rw [show rank g4.digits g4.poss (3 ^ g4.digits) = rev8Pairs from c4]
    decide
  · rw [show rank g5.digits g5.poss (3 ^ g5.digits) = rev8Pairs from c5]
    decide
  · rw [show rank g6.digits g6.poss (3 ^ g6.digits) = kleinOrbits from c6]
    decide
  · rw [show rank g7.digits g7.poss (3 ^ g7.digits) = rev7Pairs from c7]
    decide

end NeuralReversi.Eval.FeatureTransformer
