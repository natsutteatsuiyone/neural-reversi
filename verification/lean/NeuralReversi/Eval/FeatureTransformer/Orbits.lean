module

public import NeuralReversi.Eval.FeatureTransformer.Digits

@[expose] public section

namespace NeuralReversi.Eval.FeatureTransformer

/-- Orientation `k` of an orbit group: the digit map `poss[k]` on `n`-digit codes. -/
def act (n : Nat) (poss : List (List Nat)) (k x : Nat) : Nat := remap n (poss.getD k []) x

/-- The orientations are digit maps closed under composition, indexed so that composing
    orientations `a` and `b` gives orientation `a ^^^ b`. -/
def PosGroup (n : Nat) (poss : List (List Nat)) : Prop :=
  poss.getD 0 [] = List.range n ∧
  ∀ a, a < poss.length → ∀ b, b < poss.length →
    (poss.getD a []).length = n ∧ (∀ p ∈ poss.getD a [], p < n) ∧ a ^^^ b < poss.length ∧
    (poss.getD a []).map (fun j => (poss.getD b []).getD j 0) = poss.getD (a ^^^ b) []

instance (n : Nat) (poss : List (List Nat)) : Decidable (PosGroup n poss) := by
  unfold PosGroup
  infer_instance

theorem act_zero {n : Nat} {poss : List (List Nat)} (g : PosGroup n poss) (x : Nat)
    (hx : x < 3 ^ n) : act n poss 0 x = x := by
  unfold act
  rw [g.1]
  exact remap_identity n x hx

theorem act_comp {n : Nat} {poss : List (List Nat)} (g : PosGroup n poss) (a b x : Nat)
    (ha : a < poss.length) (hb : b < poss.length) :
    act n poss a (act n poss b x) = act n poss (a ^^^ b) x := by
  obtain ⟨_, inside, _, comp⟩ := g.2 a ha b hb
  unfold act
  rw [remap_comp n _ _ x (g.2 b hb b hb).1 inside, comp]

private theorem foldMin_le (f : Nat → Nat) (l : List Nat) (seed : Nat) :
    l.foldl (fun acc k => min acc (f k)) seed ≤ seed ∧
      ∀ k ∈ l, l.foldl (fun acc k => min acc (f k)) seed ≤ f k := by
  induction l generalizing seed with
  | nil => simp
  | cons q rest ih =>
    obtain ⟨low, each⟩ := ih (min seed (f q))
    simp only [List.foldl_cons, List.mem_cons, forall_eq_or_imp]
    exact ⟨Nat.le_trans low (Nat.min_le_left _ _), Nat.le_trans low (Nat.min_le_right _ _), each⟩

private theorem foldMin_mem (f : Nat → Nat) (l : List Nat) (seed : Nat) :
    l.foldl (fun acc k => min acc (f k)) seed = seed ∨
      ∃ k, k ∈ l ∧ l.foldl (fun acc k => min acc (f k)) seed = f k := by
  induction l generalizing seed with
  | nil => simp
  | cons q rest ih =>
    simp only [List.foldl_cons, List.mem_cons]
    rcases ih (min seed (f q)) with same | ⟨k, mem, eq⟩
    · rcases Nat.le_total seed (f q) with le | le
      · left
        rw [same, Nat.min_eq_left le]
      · right
        exact ⟨q, Or.inl rfl, by rw [same, Nat.min_eq_right le]⟩
    · right
      exact ⟨k, Or.inr mem, eq⟩

/-- Smallest code in the orbit of `x`: the value the canon builders visit first. -/
def orbitMin (n : Nat) (poss : List (List Nat)) (x : Nat) : Nat :=
  (List.range poss.length).foldl (fun acc k => min acc (act n poss k x)) x

def isMin (n : Nat) (poss : List (List Nat)) (x : Nat) : Bool :=
  (List.range poss.length).all fun k => decide (x ≤ act n poss k x)

/-- First orientation that maps the orbit minimum `m` to `val`. -/
def orientation (n : Nat) (poss : List (List Nat)) (m val : Nat) : Nat :=
  ((List.range poss.length).find? fun k => act n poss k m == val).getD 0

def countFrom (p : Nat → Bool) (lo : Nat) : Nat → Nat
  | 0 => 0
  | len + 1 => countFrom p lo len + if p (lo + len) then 1 else 0

/-- Orbits opened before `val`: the running `pair_id` / `orbit_id` of the builders. -/
def rank (n : Nat) (poss : List (List Nat)) (val : Nat) : Nat := countFrom (isMin n poss) 0 val

/-- `build_involution_canon` / `build_klein4_canon`: `(orbit_id << log2 order) | orientation`. -/
def canon (n : Nat) (poss : List (List Nat)) (val : Nat) : Nat :=
  poss.length * rank n poss (orbitMin n poss val) + orientation n poss (orbitMin n poss val) val

theorem orientation_lt (n : Nat) (poss : List (List Nat)) (m val : Nat) (nonempty : 0 < poss.length) :
    orientation n poss m val < poss.length := by
  unfold orientation
  cases found : (List.range poss.length).find? fun k => act n poss k m == val with
  | none => exact nonempty
  | some k => exact List.mem_range.mp (List.mem_of_find?_eq_some found)

theorem canon_spec {n : Nat} {poss : List (List Nat)} (g : PosGroup n poss)
    (nonempty : 0 < poss.length) (val : Nat) (hv : val < 3 ^ n) :
    ∃ k, k < poss.length ∧
      canon n poss val = poss.length * rank n poss (orbitMin n poss val) + k ∧
      act n poss k (orbitMin n poss val) = val ∧ orbitMin n poss val < 3 ^ n ∧
      isMin n poss (orbitMin n poss val) = true := by
  obtain ⟨low, each⟩ := foldMin_le (fun k => act n poss k val) (List.range poss.length) val
  have source : ∃ j, j < poss.length ∧ orbitMin n poss val = act n poss j val := by
    rcases foldMin_mem (fun k => act n poss k val) (List.range poss.length) val with
      same | ⟨k, mem, eq⟩
    · exact ⟨0, nonempty, by rw [act_zero g val hv]; exact same⟩
    · exact ⟨k, List.mem_range.mp mem, eq⟩
  obtain ⟨j, hj, eq⟩ := source
  have below : orbitMin n poss val ≤ val := low
  have back : act n poss j (orbitMin n poss val) = val := by
    rw [eq, act_comp g j j val hj hj, Nat.xor_self, act_zero g val hv]
  have minimal : isMin n poss (orbitMin n poss val) = true := by
    unfold isMin
    rw [List.all_eq_true]
    intro k mem
    have hk := List.mem_range.mp mem
    have le : orbitMin n poss val ≤ act n poss (k ^^^ j) val :=
      each (k ^^^ j) (List.mem_range.mpr (g.2 k hk j hj).2.2.1)
    rw [decide_eq_true_eq]
    calc orbitMin n poss val ≤ act n poss (k ^^^ j) val := le
      _ = act n poss k (act n poss j val) := (act_comp g k j val hk hj).symm
      _ = act n poss k (orbitMin n poss val) := by rw [eq]
  have found : ((List.range poss.length).find? fun k =>
      act n poss k (orbitMin n poss val) == val).isSome = true := by
    rw [List.find?_isSome]
    exact ⟨j, List.mem_range.mpr hj, by simp [back]⟩
  cases hfind : (List.range poss.length).find? fun k =>
      act n poss k (orbitMin n poss val) == val with
  | none =>
    rw [hfind] at found
    simp at found
  | some k =>
    have holds := List.find?_some hfind
    refine ⟨k, List.mem_range.mp (List.mem_of_find?_eq_some hfind), ?_, by simpa using holds,
      Nat.lt_of_le_of_lt below hv, minimal⟩
    unfold canon orientation
    rw [hfind]
    rfl

theorem countFrom_mono (p : Nat → Bool) (lo : Nat) {a b : Nat} (h : a ≤ b) :
    countFrom p lo a ≤ countFrom p lo b := by
  induction b with
  | zero =>
    have zero : a = 0 := by omega
    subst zero
    exact Nat.le_refl _
  | succ b ih =>
    rcases Nat.lt_or_ge a (b + 1) with lt | ge
    · have prev := ih (by omega)
      simp only [countFrom]
      omega
    · have same : a = b + 1 := by omega
      subst same
      exact Nat.le_refl _

theorem countFrom_lt (p : Nat → Bool) (m limit : Nat) (holds : p m = true) (hm : m < limit) :
    countFrom p 0 m < countFrom p 0 limit := by
  have step : countFrom p 0 (m + 1) = countFrom p 0 m + 1 := by simp [countFrom, holds]
  have mono := countFrom_mono p 0 (show m + 1 ≤ limit from hm)
  omega

theorem countFrom_add (p : Nat → Bool) (lo a b : Nat) :
    countFrom p lo (a + b) = countFrom p lo a + countFrom p (lo + a) b := by
  induction b with
  | zero => rfl
  | succ b ih =>
    change countFrom p lo (a + b) + (if p (lo + (a + b)) then 1 else 0) =
      countFrom p lo a + (countFrom p (lo + a) b + if p (lo + a + b) then 1 else 0)
    rw [ih, Nat.add_assoc, Nat.add_assoc]

theorem countFrom_congr (p q : Nat → Bool) (lo len : Nat)
    (h : ∀ x, lo ≤ x → x < lo + len → p x = q x) : countFrom p lo len = countFrom q lo len := by
  induction len with
  | zero => rfl
  | succ len ih =>
    simp only [countFrom]
    rw [ih (fun x a b => h x a (by omega)), h (lo + len) (by omega) (by omega)]

theorem countFrom_all (p : Nat → Bool) (len : Nat) (h : ∀ x, x < len → p x = true) :
    countFrom p 0 len = len := by
  induction len with
  | zero => rfl
  | succ len ih =>
    simp only [countFrom, Nat.zero_add]
    rw [ih (fun x a => h x (by omega)), h len (by omega)]
    simp

/-- `countFrom` over a block of `3 ^ depth` values as a ternary tree, so that the kernel can
    evaluate it without deep recursion. -/
def sumBlock (p : Nat → Bool) : Nat → Nat → Nat
  | 0, lo => if p lo then 1 else 0
  | depth + 1, lo =>
    sumBlock p depth lo + sumBlock p depth (lo + 3 ^ depth) + sumBlock p depth (lo + 2 * 3 ^ depth)

theorem sumBlock_eq (p : Nat → Bool) (depth lo : Nat) :
    sumBlock p depth lo = countFrom p lo (3 ^ depth) := by
  induction depth generalizing lo with
  | zero => simp [sumBlock, countFrom]
  | succ depth ih =>
    have split : 3 ^ (depth + 1) = 3 ^ depth + 3 ^ depth + 3 ^ depth := by
      rw [Nat.pow_succ]
      omega
    have shift : lo + 2 * 3 ^ depth = lo + (3 ^ depth + 3 ^ depth) := by omega
    rw [sumBlock, ih, ih, ih, split, countFrom_add, countFrom_add, shift]

theorem xor_low (w high a b : Nat) (ha : a < 2 ^ w) (hb : b < 2 ^ w) :
    (2 ^ w * high + a) ^^^ b = 2 ^ w * high + (a ^^^ b) := by
  apply Nat.eq_of_testBit_eq
  intro j
  have hab : a ^^^ b < 2 ^ w := Nat.xor_lt_two_pow ha hb
  rw [Nat.testBit_xor, Nat.testBit_two_pow_mul_add _ ha, Nat.testBit_two_pow_mul_add _ hab,
    Nat.testBit_xor]
  by_cases h : j < w
  · simp [h]
  · have clear : b.testBit j = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hb (Nat.pow_le_pow_right (by decide) (by omega)))
    simp [h, clear]

/-- Rows of one orbit group as the packer fills them: in the block of the orbit whose minimum
    is `m`, row `r` holds pattern `first + r % per` in orientation `r / per`. -/
def GroupRows (n : Nat) (poss : List (List Nat)) (first per base : Nat)
    (table : Nat → Nat × Nat) : Prop :=
  ∀ m, m < 3 ^ n → isMin n poss m = true → ∀ r, r < poss.length * per →
    table (base + poss.length * per * rank n poss m + r) =
      (first + r % per, act n poss (r / per) m)

/-- Orbit order and patterns per orientation of the block shapes the table uses. -/
def Shape (order per : Nat) : Prop :=
  (order = 2 ∧ per = 4) ∨ (order = 1 ∧ per = 8) ∨ (order = 2 ∧ per = 2) ∨ (order = 4 ∧ per = 2)

instance (order per : Nat) : Decidable (Shape order per) := by
  unfold Shape
  infer_instance

/-- XOR-ing the view slot into the canonical block offset stays inside the block and reads the
    source row of the requested orientation. -/
theorem group_lookup {n : Nat} {poss : List (List Nat)} {first per base : Nat}
    (table : Nat → Nat × Nat) (g : PosGroup n poss) (shape : Shape poss.length per)
    (aligned : base % (poss.length * per) = 0) (rows : GroupRows n poss first per base table)
    (val slot : Nat) (hv : val < 3 ^ n) (hs : slot < poss.length * per) :
    ∃ row, (64 * base + canon n poss val * (64 * per)) ^^^ (64 * slot) = 64 * row ∧
      row < base + poss.length * per * rank n poss (3 ^ n) ∧
      table row = (first + slot % per, act n poss (slot / per) val) := by
  have nonempty : 0 < poss.length := by
    unfold Shape at shape
    omega
  have perPos : 0 < per := by
    unfold Shape at shape
    omega
  obtain ⟨k, hk, hcanon, hact, hm, hmin⟩ := canon_spec g nonempty val hv
  generalize orbitMin n poss val = m at hcanon hact hm hmin
  have hsub : slot / per < poss.length := (Nat.div_lt_iff_lt_mul perPos).mpr hs
  have closed := (g.2 k hk (slot / per) hsub).2.2.1
  have rankLt : rank n poss m < rank n poss (3 ^ n) := countFrom_lt _ m _ hmin hm
  have comp : act n poss (k ^^^ (slot / per)) m = act n poss (slot / per) val := by
    rw [← hact, act_comp g _ _ m hsub hk, Nat.xor_comm]
  have rem := Nat.mod_lt slot perPos
  have inner : per * (k ^^^ (slot / per)) + slot % per < poss.length * per := by
    have scaled := Nat.mul_le_mul_left per (Nat.succ_le_of_lt closed)
    rw [Nat.mul_add_one, Nat.mul_comm per poss.length] at scaled
    omega
  refine ⟨base + poss.length * per * rank n poss m + (per * (k ^^^ (slot / per)) + slot % per),
    ?_, ?_, ?_⟩
  · rw [hcanon]
    unfold Shape at shape
    rcases shape with ⟨len, rfl⟩ | ⟨len, rfl⟩ | ⟨len, rfl⟩ | ⟨len, rfl⟩
    · rw [len] at hk hs aligned ⊢
      have xs : ∀ k, k < 2 → ∀ slot, slot < 2 * 4 →
          (256 * k) ^^^ (64 * slot) = 64 * (4 * (k ^^^ (slot / 4)) + slot % 4) := by decide
      have e : 64 * base + (2 * rank n poss m + k) * (64 * 4) =
          2 ^ 9 * (base / 8 + rank n poss m) + 256 * k := by omega
      rw [e, xor_low 9 _ _ _ (by omega) (by omega), xs k hk slot hs]
      omega
    · rw [len] at hk hs aligned ⊢
      have xs : ∀ k, k < 1 → ∀ slot, slot < 1 * 8 →
          (512 * k) ^^^ (64 * slot) = 64 * (8 * (k ^^^ (slot / 8)) + slot % 8) := by decide
      have e : 64 * base + (1 * rank n poss m + k) * (64 * 8) =
          2 ^ 9 * (base / 8 + rank n poss m) + 512 * k := by omega
      rw [e, xor_low 9 _ _ _ (by omega) (by omega), xs k hk slot hs]
      omega
    · rw [len] at hk hs aligned ⊢
      have xs : ∀ k, k < 2 → ∀ slot, slot < 2 * 2 →
          (128 * k) ^^^ (64 * slot) = 64 * (2 * (k ^^^ (slot / 2)) + slot % 2) := by decide
      have e : 64 * base + (2 * rank n poss m + k) * (64 * 2) =
          2 ^ 8 * (base / 4 + rank n poss m) + 128 * k := by omega
      rw [e, xor_low 8 _ _ _ (by omega) (by omega), xs k hk slot hs]
      omega
    · rw [len] at hk hs aligned ⊢
      have xs : ∀ k, k < 4 → ∀ slot, slot < 4 * 2 →
          (128 * k) ^^^ (64 * slot) = 64 * (2 * (k ^^^ (slot / 2)) + slot % 2) := by decide
      have e : 64 * base + (4 * rank n poss m + k) * (64 * 2) =
          2 ^ 9 * (base / 8 + rank n poss m) + 128 * k := by omega
      rw [e, xor_low 9 _ _ _ (by omega) (by omega), xs k hk slot hs]
      omega
  · have scaled := Nat.mul_le_mul_left (poss.length * per) (Nat.succ_le_of_lt rankLt)
    rw [Nat.mul_add_one] at scaled
    omega
  · rw [rows m hm hmin _ inner, Nat.mul_add_mod, Nat.mod_mod, Nat.mul_add_div perPos,
      Nat.div_eq_of_lt rem, Nat.add_zero, comp]

end NeuralReversi.Eval.FeatureTransformer
