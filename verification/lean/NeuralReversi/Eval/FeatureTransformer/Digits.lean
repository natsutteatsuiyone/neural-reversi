module

@[expose] public section

namespace NeuralReversi.Eval.FeatureTransformer

/-- Ternary pattern code, first square most significant. -/
def codeNat (d : Nat → Nat) : List Nat → Nat
  | [] => 0
  | q :: rest => 3 ^ rest.length * d q + codeNat d rest

/-- Digit `i` of an `n`-digit code, counted from the most significant. -/
def digitAt (n x i : Nat) : Nat := x / 3 ^ (n - 1 - i) % 3

/-- `fill_digit_remap_table`: output digit `j` is input digit `pos[j]`. -/
def remap (n : Nat) (pos : List Nat) (x : Nat) : Nat :=
  pos.foldl (fun acc p => acc * 3 + digitAt n x p) 0

theorem codeNat_congr (squares : List Nat) (f g : Nat → Nat)
    (eq : ∀ q ∈ squares, f q = g q) : codeNat f squares = codeNat g squares := by
  induction squares with
  | nil => rfl
  | cons q rest ih =>
    rw [codeNat, codeNat, eq q (by simp), ih (fun i hi => eq i (by simp [hi]))]

theorem codeNat_map (d : Nat → Nat) (g : Nat → Nat) (l : List Nat) :
    codeNat d (l.map g) = codeNat (fun j => d (g j)) l := by
  induction l with
  | nil => rfl
  | cons q rest ih => simp only [List.map_cons, codeNat, List.length_map, ih]

theorem codeNat_lt (d : Nat → Nat) (squares : List Nat) (valid : ∀ q ∈ squares, d q ≤ 2) :
    codeNat d squares < 3 ^ squares.length := by
  induction squares with
  | nil => simp [codeNat]
  | cons q rest ih =>
    have head := valid q (by simp)
    have tail := ih (fun i hi => valid i (by simp [hi]))
    have scaled : 3 ^ rest.length * d q ≤ 3 ^ rest.length * 2 := Nat.mul_le_mul_left _ head
    simp only [codeNat, List.length_cons, Nat.pow_succ]
    omega

private theorem horner_seed (g : Nat → Nat) (l : List Nat) (seed : Nat) :
    l.foldl (fun acc p => acc * 3 + g p) seed = 3 ^ l.length * seed + codeNat g l := by
  induction l generalizing seed with
  | nil => simp [codeNat]
  | cons q rest ih =>
    rw [List.foldl_cons, ih, Nat.mul_comm seed 3]
    simp only [codeNat, List.length_cons, Nat.pow_succ, Nat.mul_add, Nat.mul_assoc]
    omega

theorem remap_eq_codeNat (n : Nat) (pos : List Nat) (x : Nat) :
    remap n pos x = codeNat (digitAt n x) pos := by
  unfold remap
  rw [horner_seed]
  simp

theorem digitAt_le (n x i : Nat) : digitAt n x i ≤ 2 := by
  have := Nat.mod_lt (x / 3 ^ (n - 1 - i)) (by decide : 0 < 3)
  unfold digitAt
  omega

theorem remap_lt (n : Nat) (pos : List Nat) (x : Nat) : remap n pos x < 3 ^ pos.length := by
  rw [remap_eq_codeNat]
  exact codeNat_lt _ _ (fun q _ => digitAt_le n x q)

/-- Each digit of a code is the digit function at the square in that position. -/
theorem digitAt_codeNat (d : Nat → Nat) :
    ∀ (squares : List Nat), (∀ q ∈ squares, d q ≤ 2) → ∀ j, j < squares.length →
      digitAt squares.length (codeNat d squares) j = d (squares.getD j 0) := by
  intro squares
  induction squares with
  | nil => intro _ j hj; simp at hj
  | cons q rest ih =>
    intro valid j hj
    have tail := codeNat_lt d rest (fun i hi => valid i (by simp [hi]))
    have head := valid q (by simp)
    have pos : 0 < 3 ^ rest.length := Nat.pow_pos (by decide)
    cases j with
    | zero =>
      simp only [digitAt, codeNat, List.length_cons, Nat.add_sub_cancel, Nat.sub_zero,
        List.getD_cons_zero]
      rw [Nat.mul_add_div pos, Nat.div_eq_of_lt tail]
      omega
    | succ j =>
      have inner : j < rest.length := by simpa using hj
      have step := ih (fun i hi => valid i (by simp [hi])) j inner
      simp only [List.getD_cons_succ]
      rw [← step]
      simp only [digitAt, codeNat, List.length_cons, Nat.add_sub_cancel]
      have split : 3 ^ rest.length = 3 ^ (rest.length - 1 - j) * 3 ^ (j + 1) := by
        rw [← Nat.pow_add]
        congr 1
        omega
      have exponent : rest.length - (j + 1) = rest.length - 1 - j := by omega
      rw [exponent]
      generalize 3 ^ (rest.length - 1 - j) = w at split ⊢
      have wpos : 0 < w := by
        rcases Nat.eq_zero_or_pos w with zero | positive
        · rw [zero, Nat.zero_mul] at split
          omega
        · exact positive
      rw [split, Nat.mul_assoc, Nat.mul_add_div wpos, Nat.pow_succ, Nat.mul_assoc,
        Nat.mul_comm (3 ^ j), Nat.mul_assoc, Nat.mul_add_mod]

/-- Remapping a pattern code reads the same digit function on the reordered squares. -/
theorem remap_codeNat (d : Nat → Nat) (squares pos : List Nat)
    (valid : ∀ q ∈ squares, d q ≤ 2) (inside : ∀ p ∈ pos, p < squares.length) :
    remap squares.length pos (codeNat d squares) =
      codeNat d (pos.map fun j => squares.getD j 0) := by
  rw [remap_eq_codeNat, codeNat_map]
  exact codeNat_congr pos _ _ (fun p hp => digitAt_codeNat d squares valid p (inside p hp))

/-- Every `n`-digit value is the code of its own digits. -/
theorem codeNat_digits : ∀ (n x : Nat), x < 3 ^ n →
    codeNat (digitAt n x) (List.range n) = x := by
  intro n
  induction n with
  | zero =>
    intro x hx
    simp only [Nat.pow_zero] at hx
    simp only [List.range_zero, codeNat]
    omega
  | succ n ih =>
    intro x hx
    have pos : 0 < 3 ^ n := Nat.pow_pos (by decide)
    have low : x % 3 ^ n < 3 ^ n := Nat.mod_lt _ pos
    have high : x / 3 ^ n < 3 := by
      rw [Nat.div_lt_iff_lt_mul pos, Nat.mul_comm]
      rw [Nat.pow_succ] at hx
      omega
    rw [List.range_succ_eq_map, codeNat, List.length_map, List.length_range, codeNat_map]
    have first : digitAt (n + 1) x 0 = x / 3 ^ n := by
      simp only [digitAt, Nat.add_sub_cancel, Nat.sub_zero]
      exact Nat.mod_eq_of_lt high
    have rest : codeNat (fun j => digitAt (n + 1) x (j + 1)) (List.range n) =
        codeNat (digitAt n (x % 3 ^ n)) (List.range n) := by
      apply codeNat_congr
      intro j hj
      have inner : j < n := List.mem_range.mp hj
      simp only [digitAt, Nat.add_sub_cancel]
      have exponent : n - (j + 1) = n - 1 - j := by omega
      have split : 3 ^ n = 3 ^ (n - 1 - j) * 3 ^ (j + 1) := by
        rw [← Nat.pow_add]
        congr 1
        omega
      rw [exponent, split, Nat.mod_mul_right_div_self, Nat.pow_succ,
        Nat.mod_mul_left_mod]
    rw [first, rest, ih _ low]
    exact (Nat.div_add_mod x (3 ^ n))

theorem remap_identity (n x : Nat) (small : x < 3 ^ n) : remap n (List.range n) x = x := by
  rw [remap_eq_codeNat]
  exact codeNat_digits n x small

/-- A remap can change the number of digits. The second map indexes the output of the first. -/
theorem remap_comp {m : Nat} (n : Nat) (a b : List Nat) (x : Nat) (len : b.length = n)
    (inside : ∀ p ∈ a, p < n) :
    remap n a (remap m b x) = remap m (a.map fun j => b.getD j 0) x := by
  subst len
  rw [remap_eq_codeNat m b x,
    remap_codeNat (digitAt m x) b a (fun q _ => digitAt_le _ x q) inside,
    remap_eq_codeNat]

theorem remap_involutive (n : Nat) (pos : List Nat) (x : Nat) (len : pos.length = n)
    (inside : ∀ p ∈ pos, p < n) (self : (pos.map fun j => pos.getD j 0) = List.range n)
    (small : x < 3 ^ n) : remap n pos (remap n pos x) = x := by
  rw [remap_comp n pos pos x len inside, self]
  exact remap_identity n x small

end NeuralReversi.Eval.FeatureTransformer
