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

private theorem act_lt {n k : Nat} {poss : List (List Nat)} (g : PosGroup n poss)
    (hk : k < poss.length) (x : Nat) : act n poss k x < 3 ^ n := by
  simpa only [act, (g.2 k hk k hk).1] using remap_lt n (poss.getD k []) x

private theorem act_twice {n k x : Nat} {poss : List (List Nat)} (g : PosGroup n poss)
    (hk : k < poss.length) (hx : x < 3 ^ n) : act n poss k (act n poss k x) = x := by
  rw [act_comp g k k x hk hk, Nat.xor_self, act_zero g x hx]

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
    rw [eq, act_twice g hj hv]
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

theorem countFrom_all (p : Nat → Bool) (len : Nat) (h : ∀ x, x < len → p x = true) :
    countFrom p 0 len = len := by
  induction len with
  | zero => rfl
  | succ len ih =>
    simp only [countFrom, Nat.zero_add]
    rw [ih (fun x a => h x (by omega)), h len (by omega)]
    simp

theorem map_range_perm {N : Nat} {ys : List Nat} (f g : Nat → Nat)
    (uniq : ys.Nodup)
    (left : ∀ i, i < N → f i ∈ ys ∧ g (f i) = i)
    (right : ∀ y ∈ ys, g y < N ∧ f (g y) = y) :
    ((List.range N).map f).Perm ys := by
  have distinct : ((List.range N).map f).Nodup := by
    apply List.pairwise_map.mpr
    refine List.Pairwise.imp_of_mem ?_ List.nodup_range
    intro a b ha hb ne eq
    apply ne
    rw [← (left a (List.mem_range.mp ha)).2, eq, (left b (List.mem_range.mp hb)).2]
  apply (List.perm_ext_iff_of_nodup distinct uniq).mpr
  intro y
  rw [List.mem_map]
  exact ⟨fun ⟨i, hi, eq⟩ => eq ▸ (left i (List.mem_range.mp hi)).1,
    fun hy => ⟨g y, List.mem_range.mpr (right y hy).1, (right y hy).2⟩⟩

private theorem countFrom_eq_countP (p : Nat → Bool) (n : Nat) :
    countFrom p 0 n = (List.range n).countP p := by
  induction n with
  | zero => rfl
  | succ n ih => simp [List.range_succ, countFrom, ih, List.countP_cons]

private theorem countP_swap (xs ys : List Nat) (p : Nat → Nat → Bool) :
    (xs.map fun x => ys.countP (p x)).sum =
    (ys.map fun y => xs.countP fun x => p x y).sum := by
  induction xs with
  | nil => simp [List.map_const', List.sum_replicate_nat]
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, ih]
    clear ih
    induction ys with
    | nil => simp
    | cons y ys ih =>
      simp only [List.countP_cons, List.map_cons, List.sum_cons] at ih ⊢
      omega

private theorem perm_involution {m : Nat} (f : Nat → Nat)
    (step : ∀ x, x < m → f x < m ∧ f (f x) = x) :
    ((List.range m).map f).Perm (List.range m) :=
  map_range_perm f f List.nodup_range (by simpa using step) (by simpa using step)

/-- If orientation `j` maps `x` to its minimum, XOR with `j` pairs the orientations fixing
    `x` with the orientations mapping it to that minimum. -/
private theorem count_fixed_eq_count_min {n : Nat} {poss : List (List Nat)} (g : PosGroup n poss)
    (nonempty : 0 < poss.length) (x : Nat) (hx : x < 3 ^ n) :
    (List.range poss.length).countP (fun k => decide (act n poss k x = x)) =
    (List.range poss.length).countP (fun k => isMin n poss (act n poss k x)) := by
  obtain ⟨j, hj, _, back, hm, minimal⟩ := canon_spec g nonempty x hx
  have toMin : act n poss j x = orbitMin n poss x :=
    (congrArg (act n poss j) back.symm).trans (act_twice g hj hm)
  have shift := perm_involution (m := poss.length) (fun k => j ^^^ k) (fun k hk =>
    ⟨(g.2 j hj k hk).2.2.1, by rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]⟩)
  rw [← shift.countP_eq (fun k => isMin n poss (act n poss k x)), List.countP_map]
  apply List.countP_congr
  intro k hk
  have bound := List.mem_range.mp hk
  simp only [Function.comp_apply, decide_eq_true_eq]
  constructor
  · intro h
    rw [← act_comp g _ _ x hj bound, h, toMin]
    exact minimal
  · intro h
    have le (y : Nat) (hy : isMin n poss y = true) : y ≤ act n poss k y :=
      of_decide_eq_true (List.all_eq_true.mp hy k hk)
    have eq : act n poss (j ^^^ k) x = orbitMin n poss x := by
      rw [Nat.xor_comm, ← act_comp g _ _ _ bound hj, toMin] at h ⊢
      apply Nat.le_antisymm _ (le _ minimal)
      simpa only [act_twice g bound hm] using le _ h
    have acted := congrArg (act n poss j) eq
    rwa [← act_comp g _ _ x hj bound, act_twice g hj (act_lt g bound x), back] at acted

/-- Burnside's lemma for the digit maps. Count pairs of a code and an orientation fixing
    it, then count pairs whose image is minimal. Each orientation visits every code once. -/
theorem rank_eq_average_fixed {n : Nat} {poss : List (List Nat)} (g : PosGroup n poss)
    (nonempty : 0 < poss.length) :
    rank n poss (3 ^ n) =
      ((List.range poss.length).map fun k =>
        (List.range (3 ^ n)).countP fun x => decide (act n poss k x = x)).sum / poss.length := by
  let codes := List.range (3 ^ n)
  let ks := List.range poss.length
  have same (k : Nat) (hk : k ∈ ks) :
      codes.countP (fun x => isMin n poss (act n poss k x)) = rank n poss (3 ^ n) := by
    have bound := List.mem_range.mp hk
    have perm := perm_involution (m := 3 ^ n) (act n poss k) (fun x hx =>
      ⟨act_lt g bound x, act_twice g bound hx⟩)
    rw [rank, countFrom_eq_countP, ← perm.countP_eq (isMin n poss), List.countP_map]
    rfl
  rw [countP_swap ks codes (fun k x => decide (act n poss k x = x)),
    List.map_congr_left (fun x hx => count_fixed_eq_count_min g nonempty x (List.mem_range.mp hx)),
    countP_swap codes ks (fun x k => isMin n poss (act n poss k x)), List.map_congr_left same,
    List.map_const', List.sum_replicate_nat, List.length_range, Nat.mul_div_cancel_left _ nonempty]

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
    is `m`, slot `r` holds pattern `first + r % per` in orientation `r / per` and is stored in
    row `perm[r]`. -/
def GroupRows (n : Nat) (poss : List (List Nat)) (perm : List Nat) (first per base : Nat)
    (table : Nat → Nat × Nat) : Prop :=
  ∀ m, m < 3 ^ n → isMin n poss m = true → ∀ r, r < poss.length * per →
    table (base + poss.length * per * rank n poss m + perm.getD r 0) =
      (first + r % per, act n poss (r / per) m)

/-- Orbit order and patterns per orientation of the block shapes the table uses. -/
def Shape (order per : Nat) : Prop :=
  (order = 2 ∧ per = 4) ∨ (order = 1 ∧ per = 8) ∨ (order = 2 ∧ per = 2) ∨ (order = 4 ∧ per = 2)

instance (order per : Nat) : Decidable (Shape order per) := by
  unfold Shape
  infer_instance

/-- The slot order `perm` uses every row of a block once, and XOR-ing a canonical orientation
    into a stored slot gives the stored slot of the composed orientation. -/
def SlotOrder (order per : Nat) (perm : List Nat) : Prop :=
  perm.Perm (List.range (order * per)) ∧
  ∀ k, k < order → ∀ slot, slot < order * per →
    perm.getD slot 0 < order * per ∧
    (64 * per * k) ^^^ (64 * perm.getD slot 0) =
      64 * perm.getD (per * (k ^^^ (slot / per)) + slot % per) 0

instance (order per : Nat) (perm : List Nat) : Decidable (SlotOrder order per perm) := by
  unfold SlotOrder
  infer_instance

/-- XOR-ing the view slot into the canonical block offset stays inside the block and reads the
    source row of the requested orientation. -/
theorem group_lookup {n : Nat} {poss : List (List Nat)} {perm : List Nat} {first per base : Nat}
    (table : Nat → Nat × Nat) (g : PosGroup n poss) (shape : Shape poss.length per)
    (order : SlotOrder poss.length per perm) (aligned : base % (poss.length * per) = 0)
    (rows : GroupRows n poss perm first per base table)
    (val slot : Nat) (hv : val < 3 ^ n) (hs : slot < poss.length * per) :
    ∃ row, (64 * base + canon n poss val * (64 * per)) ^^^ (64 * perm.getD slot 0) = 64 * row ∧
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
  have stored := (order.2 k hk _ inner).1
  obtain ⟨low, flip⟩ := order.2 k hk slot hs
  refine ⟨base + poss.length * per * rank n poss m +
    perm.getD (per * (k ^^^ (slot / per)) + slot % per) 0, ?_, ?_, ?_⟩
  · rw [hcanon]
    unfold Shape at shape
    generalize perm.getD (per * (k ^^^ (slot / per)) + slot % per) 0 = target at flip stored ⊢
    generalize perm.getD slot 0 = source at flip low ⊢
    rcases shape with ⟨len, rfl⟩ | ⟨len, rfl⟩ | ⟨len, rfl⟩ | ⟨len, rfl⟩
    · rw [len] at hk low aligned ⊢
      have e : 64 * base + (2 * rank n poss m + k) * (64 * 4) =
          2 ^ 9 * (base / 8 + rank n poss m) + 64 * 4 * k := by omega
      rw [e, xor_low 9 _ _ _ (by omega) (by omega), flip]
      omega
    · rw [len] at hk low aligned ⊢
      have e : 64 * base + (1 * rank n poss m + k) * (64 * 8) =
          2 ^ 9 * (base / 8 + rank n poss m) + 64 * 8 * k := by omega
      rw [e, xor_low 9 _ _ _ (by omega) (by omega), flip]
      omega
    · rw [len] at hk low aligned ⊢
      have e : 64 * base + (2 * rank n poss m + k) * (64 * 2) =
          2 ^ 8 * (base / 4 + rank n poss m) + 64 * 2 * k := by omega
      rw [e, xor_low 8 _ _ _ (by omega) (by omega), flip]
      omega
    · rw [len] at hk low aligned ⊢
      have e : 64 * base + (4 * rank n poss m + k) * (64 * 2) =
          2 ^ 9 * (base / 8 + rank n poss m) + 64 * 2 * k := by omega
      rw [e, xor_low 9 _ _ _ (by omega) (by omega), flip]
      omega
  · have scaled := Nat.mul_le_mul_left (poss.length * per) (Nat.succ_le_of_lt rankLt)
    rw [Nat.mul_add_one] at scaled
    omega
  · rw [rows m hm hmin _ inner, Nat.mul_add_mod, Nat.mod_mod, Nat.mul_add_div perPos,
      Nat.div_eq_of_lt rem, Nat.add_zero, comp]

end NeuralReversi.Eval.FeatureTransformer
