module

public import NeuralReversi.Eval.FeatureTransformer.Orbits

@[expose] public section

namespace NeuralReversi.Eval.FeatureTransformer

def rev10Pos : List Nat := [7, 6, 5, 4, 3, 2, 1, 0, 9, 8]
def flipH10Pos : List Nat := [3, 2, 1, 0, 7, 6, 5, 4, 9, 8]
def transposePos : List Nat := [0, 3, 6, 1, 4, 7, 2, 5, 8]
def rev9Pos : List Nat := [6, 5, 4, 3, 2, 1, 0, 8, 7]
def rev8Pos : List Nat := [7, 6, 5, 4, 3, 2, 1, 0]
def flipHPos : List Nat := [3, 2, 1, 0, 7, 6, 5, 4]
def flipVPos : List Nat := [4, 5, 6, 7, 0, 1, 2, 3]

def rev10Pairs : Nat := (3 ^ 10 + 3 ^ 5) / 2
def flipH10Pairs : Nat := (3 ^ 10 + 3 ^ 5) / 2
def transposePairs : Nat := (3 ^ 9 + 3 ^ 6) / 2
def rev9Pairs : Nat := (3 ^ 9 + 3 ^ 5) / 2
def rev8Pairs : Nat := (3 ^ 8 + 3 ^ 4) / 2
def kleinOrbits : Nat := (3 ^ 8 + 3 * 3 ^ 4) / 4

/-- `pair_layout::PERM_G025`. -/
def permG025 : List Nat := [0, 5, 2, 7, 4, 1, 6, 3]

/-- `pair_layout::PERM_G134`. -/
def permG134 : List Nat := [0, 2, 3, 1, 4, 6, 7, 5]

/-- One D4 orbit group of `CompactD4PairTable`: `per` patterns starting at `first`, the digit
    orders of its orientations, the stored row of each block slot, and its first 64-byte row
    (`pair_layout::G*_OFF`). -/
structure Group where
  first : Nat
  per : Nat
  digits : Nat
  poss : List (List Nat)
  perm : List Nat
  rowBase : Nat
deriving DecidableEq

def g0 : Group := ⟨0, 4, 10, [List.range 10, rev10Pos], permG025, 0⟩
def g1 : Group := ⟨4, 8, 10, [List.range 10], permG134, g0.rowBase + rev10Pairs * 8⟩
def g2 : Group := ⟨12, 4, 10, [List.range 10, flipH10Pos], permG025, g1.rowBase + 3 ^ 10 * 8⟩
def g3 : Group :=
  ⟨16, 4, 9, [List.range 9, transposePos], permG134, g2.rowBase + flipH10Pairs * 8⟩
def g4 : Group :=
  ⟨20, 4, 9, [List.range 9, transposePos], permG134, g3.rowBase + transposePairs * 8⟩
def g5 : Group := ⟨24, 4, 9, [List.range 9, rev9Pos], permG025, g4.rowBase + transposePairs * 8⟩
def g6 : Group := ⟨28, 2, 8, [List.range 8, rev8Pos], List.range 4, g5.rowBase + rev9Pairs * 8⟩
def g7 : Group :=
  ⟨30, 2, 8, [List.range 8, flipHPos, flipVPos, rev8Pos], List.range 8,
    (g6.rowBase + rev8Pairs * 4 + 7) / 8 * 8⟩

def totalRows : Nat := g7.rowBase + kleinOrbits * 8

def groups : List Group := [g0, g1, g2, g3, g4, g5, g6, g7]

def groupOf (p : Nat) : Group :=
  if p < 4 then g0 else if p < 12 then g1 else if p < 16 then g2 else if p < 20 then g3
  else if p < 24 then g4 else if p < 28 then g5 else if p < 30 then g6 else g7

/-- Block slots of `pair_layout::VIEW_SLOT_BYTES` before `slots_perm` reorders them. -/
def viewSlots : List (List Nat) :=
  [[0, 3, 5, 6, 1, 4, 2, 7], [1, 2, 4, 7, 0, 5, 3, 6], [2, 4, 7, 1, 6, 3, 0, 5], [3, 5, 6, 0, 7, 2, 1, 4],
   [0, 6, 3, 5, 2, 1, 4, 7], [1, 7, 2, 4, 3, 0, 5, 6], [2, 4, 1, 7, 0, 3, 6, 5], [3, 5, 0, 6, 1, 2, 7, 4],
   [4, 1, 7, 2, 5, 6, 0, 3], [5, 0, 6, 3, 4, 7, 1, 2], [6, 3, 5, 0, 7, 4, 2, 1], [7, 2, 4, 1, 6, 5, 3, 0],
   [0, 3, 5, 6, 1, 4, 2, 7], [1, 2, 4, 7, 0, 5, 3, 6], [2, 4, 7, 1, 6, 3, 0, 5], [3, 5, 6, 0, 7, 2, 1, 4],
   [0, 5, 3, 6, 2, 1, 4, 7], [1, 7, 2, 4, 3, 0, 6, 5], [2, 4, 1, 7, 0, 3, 5, 6], [3, 6, 0, 5, 1, 2, 7, 4],
   [0, 5, 3, 6, 2, 1, 4, 7], [1, 7, 2, 4, 3, 0, 6, 5], [2, 4, 1, 7, 0, 3, 5, 6], [3, 6, 0, 5, 1, 2, 7, 4],
   [0, 3, 5, 6, 7, 2, 1, 4], [1, 2, 4, 7, 6, 3, 0, 5], [2, 4, 7, 1, 5, 0, 6, 3], [3, 5, 6, 0, 4, 1, 7, 2],
   [0, 1, 2, 3, 3, 1, 0, 2], [1, 2, 3, 0, 2, 0, 3, 1], [0, 5, 6, 3, 4, 2, 1, 7], [1, 2, 7, 4, 3, 5, 0, 6]]

def slotOf (p v : Nat) : Nat := (viewSlots.getD p []).getD v 0

def GroupShapeContract : Prop :=
  (∀ p, groupOf p ∈ groups) ∧
  (∀ g ∈ groups, PosGroup g.digits g.poss ∧ Shape g.poss.length g.per ∧
    SlotOrder g.poss.length g.per g.perm ∧ g.rowBase % (g.poss.length * g.per) = 0) ∧
  ∀ p, p < 32 → ∀ v, v < 8 → slotOf p v < (groupOf p).poss.length * (groupOf p).per

theorem groupShapeContract_proven : GroupShapeContract := by
  refine ⟨?_, by decide, by decide⟩
  intro p
  unfold groupOf
  repeat' split
  all_goals decide

/-- Group offsets are contiguous, byte offsets fit `u32` and canon entries fit `u16`. -/
def LayoutContract : Prop :=
  g1.rowBase = 237168 ∧ g2.rowBase = 709560 ∧ g3.rowBase = 946728 ∧ g4.rowBase = 1028376 ∧
  g5.rowBase = 1110024 ∧ g6.rowBase = 1189728 ∧ g6.rowBase + rev8Pairs * 4 ≤ g7.rowBase ∧
  g7.rowBase = 1203016 ∧ totalRows = 1216624 ∧ totalRows * 64 < 2 ^ 32 ∧
  2 * rev10Pairs ≤ 2 ^ 16 ∧ 2 * flipH10Pairs ≤ 2 ^ 16 ∧ 4 * kleinOrbits ≤ 2 ^ 16

theorem layoutContract_proven : LayoutContract := by
  unfold LayoutContract
  decide

/-- An involution fixes a code exactly when each swapped pair of positions shares a digit.
    Keep the lower index of each pair and every position fixed by the map. -/
private def representatives (a : List Nat) : List Nat :=
  (List.range a.length).filter fun i => decide (i ≤ a.getD i 0)

private def expand (a : List Nat) : List Nat :=
  (List.range a.length).map fun i => (representatives a).idxOf (min i (a.getD i 0))

/-- Project each fixed code to one digit per position orbit. Repeating those digits recovers the code. -/
private abbrev FixedDigits (a : List Nat) : Prop :=
  let pick := representatives a
  let fill := expand a
  (∀ p ∈ a, p < a.length) ∧ fill.length = a.length ∧
  (∀ i ∈ pick, i < a.length) ∧ (∀ i ∈ fill, i < pick.length) ∧
  a.map (fun j => fill.getD j 0) = fill ∧
  pick.map (fun j => fill.getD j 0) = List.range pick.length ∧
  fill.map (fun j => pick.getD j 0) = (List.range a.length).map (fun i => min i (a.getD i 0))

private theorem fixed_count (a : List Nat) (valid : FixedDigits a) :
    (List.range (3 ^ a.length)).countP (fun x => decide (remap a.length a x = x)) =
      3 ^ (representatives a).length := by
  let pick := representatives a
  let fill := expand a
  obtain ⟨inside, len, pickBound, fillBound, inv, project, lift⟩ := valid
  rw [List.countP_eq_length_filter]
  have perm : ((List.range (3 ^ pick.length)).map (remap pick.length fill)).Perm
      ((List.range (3 ^ a.length)).filter (fun x => decide (remap a.length a x = x))) := by
    apply map_range_perm _ (remap a.length pick) (List.Pairwise.filter _ List.nodup_range)
    · intro i hi
      simp only [List.mem_filter, List.mem_range, decide_eq_true_eq]
      refine ⟨⟨len ▸ remap_lt pick.length fill i, ?_⟩, ?_⟩
      · rw [remap_comp _ _ _ _ len inside, inv]
      · rw [remap_comp _ _ _ _ len pickBound, project, remap_identity _ _ hi]
    · intro x hx
      simp only [List.mem_filter, List.mem_range, decide_eq_true_eq] at hx
      refine ⟨remap_lt _ _ _, ?_⟩
      rw [remap_comp _ _ _ _ rfl fillBound, lift, remap_eq_codeNat, codeNat_map]
      apply Eq.trans _ (codeNat_digits _ _ hx.1)
      apply codeNat_congr
      intro i hi
      have eq := digitAt_codeNat (digitAt a.length x) a (fun q _ => digitAt_le _ _ q)
        i (List.mem_range.mp hi)
      rw [← remap_eq_codeNat, hx.2] at eq
      rw [Nat.min_def]
      split <;> simp [eq]
  rw [← perm.length_eq, List.length_map, List.length_range]

private theorem orbit_count {n : Nat} {poss : List (List Nat)} (g : PosGroup n poss)
    (nonempty : 0 < poss.length) (valid : ∀ a ∈ poss, FixedDigits a) :
    rank n poss (3 ^ n) =
      ((List.range poss.length).map fun k => 3 ^ (representatives (poss.getD k [])).length).sum /
        poss.length := by
  let codes := List.range (3 ^ n)
  let ks := List.range poss.length
  have fix (k : Nat) (hk : k ∈ ks) :
      3 ^ (representatives (poss.getD k [])).length =
        codes.countP (fun x => decide (act n poss k x = x)) := by
    have inRange := List.mem_range.mp hk
    have ok : poss.getD k [] ∈ poss := by simp [List.getD, inRange]
    have count := fixed_count _ (valid _ ok)
    rw [(g.2 k inRange k inRange).1] at count
    exact count.symm
  rw [rank_eq_average_fixed g nonempty, List.map_congr_left fix]

/-- Every builder returns the orbit count its `assert_eq!` expects, and those counts size the
    groups. -/
def OrbitCountContract : Prop :=
  rank 10 g0.poss (3 ^ 10) = rev10Pairs ∧ rank 10 g1.poss (3 ^ 10) = 3 ^ 10 ∧
  rank 10 g2.poss (3 ^ 10) = flipH10Pairs ∧ rank 9 g3.poss (3 ^ 9) = transposePairs ∧
  rank 9 g5.poss (3 ^ 9) = rev9Pairs ∧ rank 8 g6.poss (3 ^ 8) = rev8Pairs ∧
  rank 8 g7.poss (3 ^ 8) = kleinOrbits

theorem orbitCountContract_proven : OrbitCountContract := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    rw [orbit_count (by decide) (by decide) (by decide)] <;> decide

/-- Group `4..12` has no canon table: its canon index is the code itself (`val << 9`). -/
theorem canon_identity (n val : Nat) (hv : val < 3 ^ n) : canon n [List.range n] val = val := by
  have m : orbitMin n [List.range n] val = val := by
    have e : orbitMin n [List.range n] val = min val (remap n (List.range n) val) := rfl
    rw [e, remap_identity n val hv, Nat.min_self]
  have o := orientation_lt n [List.range n] val val (Nat.zero_lt_succ 0)
  have r : rank n [List.range n] val = val :=
    countFrom_all _ val (fun x hx => by
      simp [isMin, act, List.range_succ, remap_identity n x (Nat.lt_trans hx hv)])
  unfold canon
  rw [m, r]
  simp only [List.length_cons, List.length_nil] at o ⊢
  omega

theorem groupRows_fit (g : Group) (member : g ∈ groups) :
    g.rowBase + g.poss.length * g.per * rank g.digits g.poss (3 ^ g.digits) ≤ totalRows := by
  obtain ⟨c0, c1, c2, c3, c5, c6, c7⟩ := orbitCountContract_proven
  simp only [groups, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · rw [show rank g0.digits g0.poss (3 ^ g0.digits) = rev10Pairs from c0]
    decide
  · rw [show rank g1.digits g1.poss (3 ^ g1.digits) = 3 ^ 10 from c1]
    decide
  · rw [show rank g2.digits g2.poss (3 ^ g2.digits) = flipH10Pairs from c2]
    decide
  · rw [show rank g3.digits g3.poss (3 ^ g3.digits) = transposePairs from c3]
    decide
  · rw [show rank g4.digits g4.poss (3 ^ g4.digits) = transposePairs from c3]
    decide
  · rw [show rank g5.digits g5.poss (3 ^ g5.digits) = rev9Pairs from c5]
    decide
  · rw [show rank g6.digits g6.poss (3 ^ g6.digits) = rev8Pairs from c6]
    decide
  · rw [show rank g7.digits g7.poss (3 ^ g7.digits) = kleinOrbits from c7]
    decide

end NeuralReversi.Eval.FeatureTransformer
