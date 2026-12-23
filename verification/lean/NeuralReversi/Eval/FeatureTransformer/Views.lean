module

public import NeuralReversi.Eval.FeatureTransformer.Groups
public import NeuralReversi.Eval.PatternUpdate.Tables

@[expose] public section

namespace NeuralReversi.Eval.FeatureTransformer

/-- `apply_symmetry_to_square`. -/
def symSquare (sym sq : Nat) : Nat :=
  let swapped := (0xCA >>> sym) % 2 = 1
  let row := if swapped then sq % 8 else sq / 8
  let col := if swapped then sq / 8 else sq % 8
  (if (0x9C >>> sym) % 2 = 1 then 7 - row else row) * 8 +
    (if (0xA6 >>> sym) % 2 = 1 then 7 - col else col)

def SymmetryBijectionContract : Prop :=
  ∀ sym, sym < 8 → ((List.range 64).map (symSquare sym)).Perm (List.range 64)

theorem symmetryBijectionContract_proven : SymmetryBijectionContract := by
  unfold SymmetryBijectionContract
  decide +kernel

def patternAt (p : Nat) : List Nat := PatternUpdate.patterns.toList.getD p []

/-- `PATTERN_FEATURE_OFFSETS`: first row of pattern `p` in the unpacked weight table. -/
def patternOffset (p : Nat) : Nat := ((List.range p).map fun i => 3 ^ (patternAt i).length).sum

def PatternOffsetContract : Prop :=
  patternOffset 32 = 1207224 ∧ ∀ p, p < 32 → ∀ q ∈ patternAt p, q < 64

theorem patternOffsetContract_proven : PatternOffsetContract := by
  unfold PatternOffsetContract
  decide +kernel

/-- Source row the main table holds for pattern `p` in view `v`: the pattern whose weights are
    read and the digit order applied to the code of `p`. -/
def target (p v : Nat) : Nat × List Nat :=
  ((groupOf p).first + slotOf p v % (groupOf p).per,
    (groupOf p).poss.getD (slotOf p v / (groupOf p).per) [])

/-- `OrbitD4SmallTable::pack_weights`: `(lo, hi)` source rows of each slot of a group. -/
def smallSlots (p : Nat) : List ((Nat × List Nat) × (Nat × List Nat)) :=
  if p < 4 then
    [((0, List.range 10), (1, rev10Pos)),
     ((1, List.range 10), (0, rev10Pos)),
     ((2, List.range 10), (3, rev10Pos)),
     ((3, List.range 10), (2, rev10Pos))]
  else if p < 12 then
    [((4, List.range 10), (7, List.range 10)),
     ((5, List.range 10), (6, List.range 10)),
     ((8, List.range 10), (11, List.range 10)),
     ((9, List.range 10), (10, List.range 10))]
  else if p < 16 then
    [((12, List.range 10), (13, flipH10Pos)),
     ((13, List.range 10), (12, flipH10Pos)),
     ((14, List.range 10), (15, flipH10Pos)),
     ((15, List.range 10), (14, flipH10Pos))]
  else if p < 20 then
    [((16, List.range 9), (19, List.range 9)),
     ((17, List.range 9), (18, List.range 9)),
     ((16, transposePos), (19, transposePos)),
     ((17, transposePos), (18, transposePos))]
  else if p < 24 then
    [((20, List.range 9), (23, List.range 9)),
     ((21, List.range 9), (22, List.range 9)),
     ((20, transposePos), (23, transposePos)),
     ((21, transposePos), (22, transposePos))]
  else if p < 28 then
    [((24, List.range 9), (25, rev9Pos)),
     ((25, List.range 9), (24, rev9Pos)),
     ((26, List.range 9), (27, rev9Pos)),
     ((27, List.range 9), (26, rev9Pos))]
  else if p < 30 then
    [((28, List.range 8), (28, rev8Pos)),
     ((29, List.range 8), (29, rev8Pos))]
  else
    [((30, List.range 8), (30, rev8Pos)),
     ((30, flipVPos), (30, flipHPos)),
     ((31, List.range 8), (31, rev8Pos)),
     ((31, flipVPos), (31, flipHPos))]

/-- `OrbitD4SmallTable::forward_scalar::MAP`: `(slot, swapped)` per view pair. -/
def smallMap : List (List (Nat × Bool)) :=
  [[(0, false), (3, false), (1, false), (2, false)],
   [(1, false), (2, false), (0, false), (3, false)],
   [(2, false), (1, true), (3, true), (0, false)],
   [(3, false), (0, true), (2, true), (1, false)],
   [(0, false), (3, true), (1, true), (2, false)],
   [(1, false), (2, true), (0, true), (3, false)],
   [(1, true), (2, false), (0, false), (3, true)],
   [(0, true), (3, false), (1, false), (2, true)],
   [(2, false), (1, false), (3, false), (0, false)],
   [(3, false), (0, false), (2, false), (1, false)],
   [(3, true), (0, true), (2, true), (1, true)],
   [(2, true), (1, true), (3, true), (0, true)],
   [(0, false), (3, false), (1, false), (2, false)],
   [(1, false), (2, false), (0, false), (3, false)],
   [(2, false), (1, true), (3, true), (0, false)],
   [(3, false), (0, true), (2, true), (1, false)],
   [(0, false), (3, false), (1, true), (2, false)],
   [(1, false), (2, true), (0, true), (3, true)],
   [(1, true), (2, false), (0, false), (3, false)],
   [(0, true), (3, true), (1, false), (2, true)],
   [(0, false), (3, false), (1, true), (2, false)],
   [(1, false), (2, true), (0, true), (3, true)],
   [(1, true), (2, false), (0, false), (3, false)],
   [(0, true), (3, true), (1, false), (2, true)],
   [(0, false), (3, false), (2, true), (1, false)],
   [(1, false), (2, false), (3, true), (0, false)],
   [(2, false), (1, true), (0, true), (3, true)],
   [(3, false), (0, true), (1, true), (2, true)],
   [(0, false), (1, false), (1, true), (0, false)],
   [(1, false), (0, true), (0, true), (1, true)],
   [(0, false), (3, false), (1, false), (2, false)],
   [(2, false), (1, true), (3, true), (0, false)]]

/-- Board symmetry accumulated by small-table accumulator `a`. -/
def smallView (a : Nat) : Nat := [0, 2, 1, 3, 4, 5, 6, 7].getD a 0

def smallEntry (p a : Nat) : Nat × Bool := (smallMap.getD p []).getD (a / 2) (0, false)

def smallTarget (p a : Nat) : Nat × List Nat :=
  let slot := (smallSlots p).getD (smallEntry p a).1 ((0, []), (0, []))
  if (a % 2 == 1) == (smallEntry p a).2 then slot.1 else slot.2

/-- A lookup table agrees with the board symmetry `sym`: square `j` of the pattern it reads is
    the image of square `pos[j]` of the pattern being looked up. -/
def Geometric (target : Nat → Nat × List Nat) (sym : Nat) : Prop :=
  (∀ p, p < 32 →
    (∀ j ∈ (target p).2, j < (patternAt p).length) ∧
    patternAt (target p).1 = (target p).2.map fun j => symSquare sym ((patternAt p).getD j 0)) ∧
  ((List.range 32).map fun p => (target p).1).Perm (List.range 32)

instance (target : Nat → Nat × List Nat) (sym : Nat) : Decidable (Geometric target sym) := by
  unfold Geometric
  infer_instance

/-- Each view slot of `VIEW_SLOT_BYTES` reads the rows of one board symmetry. -/
def MainGeometryContract : Prop :=
  (∀ p, p < 32 → (patternAt p).length = (groupOf p).digits) ∧
  ∀ v, v < 8 → Geometric (fun p => target p v) v

theorem mainGeometryContract_proven : MainGeometryContract := by
  unfold MainGeometryContract
  decide +kernel

/-- Each accumulator of the small table reads the rows of one board symmetry, from a slot its
    group owns. -/
def SmallGeometryContract : Prop :=
  (∀ p, p < 32 → ∀ a, a < 8 → (smallEntry p a).1 < (smallSlots p).length) ∧
  ∀ a, a < 8 → Geometric (fun p => smallTarget p a) (smallView a)

theorem smallGeometryContract_proven : SmallGeometryContract := by
  unfold SmallGeometryContract
  decide +kernel

/-- `small_layout`: slots per code of each group and the packed table size. -/
def SmallLayoutContract : Prop :=
  (∀ p, p < 32 → (smallSlots p).length = if 28 ≤ p ∧ p < 30 then 2 else 4) ∧
  (3 ^ 10 * 4 + 3 ^ 10 * 4 + 3 ^ 10 * 4 + 3 ^ 9 * 4 + 3 ^ 9 * 4 + 3 ^ 9 * 4 + 3 ^ 8 * 2 +
    3 ^ 8 * 4) * 32 = 31492800

theorem smallLayoutContract_proven : SmallLayoutContract := by
  unfold SmallLayoutContract
  decide

/-- `pack_orbit_weights`: every group fills its orbit blocks with `(pattern, code)` rows. -/
def PackedRows (table : Nat → Nat × Nat) : Prop :=
  ∀ g ∈ groups, GroupRows g.digits g.poss g.perm g.first g.per g.rowBase table

/-- `base_off[p] ^ VIEW_SLOT_BYTES[p][v]` for a pattern whose code is `val`. -/
def rowByteOffset (p v val : Nat) : Nat :=
  (64 * (groupOf p).rowBase +
    canon (groupOf p).digits (groupOf p).poss val * (64 * (groupOf p).per)) ^^^
      (64 * (groupOf p).perm.getD (slotOf p v) 0)

/-- Every lookup of the forward pass lands on a whole row inside the table, and that row holds
    the weights of `target p v` for the remapped code. -/
def MainLookupContract : Prop :=
  ∀ table, PackedRows table → ∀ p, p < 32 → ∀ v, v < 8 → ∀ val, val < 3 ^ (groupOf p).digits →
    ∃ row, rowByteOffset p v val = 64 * row ∧ row < totalRows ∧
      table row = ((target p v).1, remap (groupOf p).digits (target p v).2 val)

theorem mainLookupContract_proven : MainLookupContract := by
  intro table packed p hp v hv val hval
  obtain ⟨member, shapes, slots⟩ := groupShapeContract_proven
  obtain ⟨posGroup, shape, order, aligned⟩ := shapes _ (member p)
  obtain ⟨row, offset, bound, content⟩ := group_lookup table posGroup shape order aligned
    (packed _ (member p)) val (slotOf p v) hval (slots p hp v hv)
  exact ⟨row, offset, Nat.lt_of_lt_of_le bound (groupRows_fit _ (member p)), content⟩

/-- Feature rows of a board in the unpacked table, one per pattern. -/
def plainRows (d : Nat → Nat) : List Nat :=
  (List.range 32).map fun p => patternOffset p + codeNat d (patternAt p)

/-- Rows a lookup table reads for the pattern codes `feature`. -/
def viewRows (target : Nat → Nat × List Nat) (feature : Nat → Nat) : List Nat :=
  (List.range 32).map fun p =>
    patternOffset (target p).1 + remap (patternAt p).length (target p).2 (feature p)

private theorem getD_lt (l : List Nat) (all : ∀ q ∈ l, q < 64) (j : Nat) : l.getD j 0 < 64 := by
  induction l generalizing j with
  | nil => simp
  | cons q rest ih =>
    cases j with
    | zero => simpa using all q (by simp)
    | succ j => simpa using ih (fun i hi => all i (by simp [hi])) j

theorem viewRows_perm (target : Nat → Nat × List Nat) (sym : Nat) (geometric : Geometric target sym)
    (d moved : Nat → Nat) (digits : ∀ q, d q ≤ 2)
    (image : ∀ q, q < 64 → moved (symSquare sym q) = d q) :
    (viewRows target fun p => codeNat d (patternAt p)).Perm (plainRows moved) := by
  obtain ⟨each, perm⟩ := geometric
  have code : ∀ p, p < 32 →
      remap (patternAt p).length (target p).2 (codeNat d (patternAt p)) =
        codeNat moved (patternAt (target p).1) := by
    intro p hp
    obtain ⟨inside, squares⟩ := each p hp
    rw [squares, codeNat_map, remap_codeNat d (patternAt p) _ (fun q _ => digits q) inside,
      codeNat_map]
    apply codeNat_congr
    intro j _
    exact (image _ (getD_lt _ (patternOffsetContract_proven.2 p hp) j)).symm
  have rows : (viewRows target fun p => codeNat d (patternAt p)) =
      ((List.range 32).map fun p => (target p).1).map
        fun q => patternOffset q + codeNat moved (patternAt q) := by
    unfold viewRows
    rw [List.map_map]
    apply List.map_congr_left
    intro p mem
    simp only [Function.comp_apply]
    rw [code p (List.mem_range.mp mem)]
  rw [rows]
  exact perm.map _

/-- View `v` of either table reads exactly the feature rows of the board moved by symmetry `v`
    (`smallView a` for the small table), in some order. -/
def SymmetricViewContract : Prop :=
  ∀ (d moved : Nat → Nat) (v : Nat), v < 8 → (∀ q, d q ≤ 2) →
    ((∀ q, q < 64 → moved (symSquare v q) = d q) →
      (viewRows (fun p => target p v) fun p => codeNat d (patternAt p)).Perm (plainRows moved)) ∧
    ((∀ q, q < 64 → moved (symSquare (smallView v) q) = d q) →
      (viewRows (fun p => smallTarget p v) fun p => codeNat d (patternAt p)).Perm
        (plainRows moved))

theorem symmetricViewContract_proven : SymmetricViewContract := by
  intro d moved v hv digits
  exact ⟨viewRows_perm _ v (mainGeometryContract_proven.2 v hv) d moved digits,
    viewRows_perm _ (smallView v) (smallGeometryContract_proven.2 v hv) d moved digits⟩

end NeuralReversi.Eval.FeatureTransformer
