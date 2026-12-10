module

@[expose] public section

namespace NeuralReversi.Threading.Placement

structure Cpu where
  id : Nat
  group : Nat
  index : Nat
  core : Nat
  llc : Nat
  l3Size : Nat
  deriving DecidableEq

/-- Lexicographic `≤`, the order Rust derives for tuples. -/
def lexLe : List Int → List Int → Bool
  | [], _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs => decide (a < b) || (decide (a = b) && lexLe as bs)

theorem lexLe_total : ∀ a b : List Int, (lexLe a b || lexLe b a) = true
  | [], _ => by simp [lexLe]
  | _ :: _, [] => by simp [lexLe]
  | a :: as, b :: bs => by
    have ih := lexLe_total as bs
    rcases Int.lt_trichotomy a b with h | h | h
    · simp [lexLe, h]
    · subst h
      simpa [lexLe] using ih
    · simp [lexLe, h]

theorem lexLe_trans : ∀ a b c : List Int,
    lexLe a b = true → lexLe b c = true → lexLe a c = true
  | [], _, _ => by simp [lexLe]
  | _ :: _, [], _ => by simp [lexLe]
  | _ :: _, _ :: _, [] => by simp [lexLe]
  | a :: as, b :: bs, c :: cs => by
    have ih := lexLe_trans as bs cs
    simp only [lexLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
    rintro (h1 | ⟨h1, t1⟩) (h2 | ⟨h2, t2⟩)
    · exact Or.inl (by omega)
    · exact Or.inl (by omega)
    · exact Or.inl (by omega)
    · exact Or.inr ⟨by omega, ih t1 t2⟩

theorem lexLe_antisymm : ∀ a b : List Int, lexLe a b = true → lexLe b a = true → a = b
  | [], [] => fun _ _ => rfl
  | [], _ :: _ => by simp [lexLe]
  | _ :: _, [] => by simp [lexLe]
  | a :: as, b :: bs => by
    have ih := lexLe_antisymm as bs
    simp only [lexLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
    rintro (h1 | ⟨h1, t1⟩) (h2 | ⟨h2, t2⟩)
    · omega
    · omega
    · omega
    · rw [h1, ih t1 t2]

def coreKey (c : Cpu) : List Int := [c.group, c.core, c.index]
def coreLe (a b : Cpu) : Bool := lexLe (coreKey a) (coreKey b)
def sameCore (a b : Cpu) : Bool := decide (a.group = b.group ∧ a.core = b.core)

/-- The sibling counter of `fill_order`: it restarts whenever the previous CPU of the
sorted list belongs to another core. -/
def rankSiblings : Option Cpu → Nat → List Cpu → List (Nat × Cpu)
  | _, _, [] => []
  | prev, sibling, cpu :: rest =>
    let rank := match prev with
      | some p => if sameCore p cpu then sibling + 1 else 0
      | none => 0
    (rank, cpu) :: rankSiblings (some cpu) rank rest

/-- `(sibling, Reverse(l3_size), group, llc, index)` followed by the identifier. -/
def fillKey (e : Nat × Cpu) : List Int :=
  [e.1, -(e.2.l3Size : Int), e.2.group, e.2.llc, e.2.index, e.2.id]

def fillLe (a b : Nat × Cpu) : Bool := lexLe (fillKey a) (fillKey b)

def fillOrder (cpus : List Cpu) : List Nat :=
  ((rankSiblings none 0 (cpus.mergeSort coreLe)).mergeSort fillLe).map (·.2.id)

/-- Each CPU paired with the number of earlier CPUs on its core. -/
def rankSpec (earlier : List Cpu) : List Cpu → List (Nat × Cpu)
  | [] => []
  | cpu :: rest => (earlier.countP (sameCore cpu), cpu) :: rankSpec (earlier ++ [cpu]) rest

private def lastRank (earlier : List Cpu) : Nat :=
  match earlier.getLast? with
  | some p => earlier.dropLast.countP (sameCore p)
  | none => 0

private theorem sameCore_between {x p c : Cpu} (lo : coreLe x p = true) (hi : coreLe p c = true)
    (same : sameCore c x = true) : sameCore p c = true := by
  simp only [coreLe, coreKey, lexLe, sameCore, Bool.or_eq_true, Bool.and_eq_true,
    decide_eq_true_eq, Bool.and_true] at *
  omega

private theorem sameCore_congr {p c : Cpu} (same : sameCore p c = true) (x : Cpu) :
    sameCore c x = sameCore p x := by
  simp only [sameCore, decide_eq_true_eq] at same
  simp only [sameCore, same.1, same.2]

private theorem sameCore_symm {p c : Cpu} (same : sameCore p c = true) : sameCore c p = true := by
  simp only [sameCore, decide_eq_true_eq] at *
  exact ⟨same.1.symm, same.2.symm⟩

private theorem coreLe_refl (p : Cpu) : coreLe p p = true := by
  simpa [coreLe] using lexLe_total (coreKey p) (coreKey p)

private theorem rankSiblings_eq_spec : ∀ (l earlier : List Cpu),
    (earlier ++ l).Pairwise (fun a b => coreLe a b = true) →
    rankSiblings earlier.getLast? (lastRank earlier) l = rankSpec earlier l
  | [], _, _ => rfl
  | c :: rest, earlier, sorted => by
    have next : ((earlier ++ [c]) ++ rest).Pairwise (fun a b => coreLe a b = true) := by
      simpa using sorted
    have ih := rankSiblings_eq_spec rest (earlier ++ [c]) next
    have rank : (match earlier.getLast? with
        | some p => if sameCore p c then lastRank earlier + 1 else 0
        | none => 0) = earlier.countP (sameCore c) := by
      rcases List.eq_nil_or_concat earlier with rfl | ⟨pre, p, shape⟩
      · rfl
      · rw [List.concat_eq_append] at shape
        subst shape
        obtain ⟨before, _, cross⟩ := List.pairwise_append.mp sorted
        obtain ⟨_, _, below⟩ := List.pairwise_append.mp before
        have pc : coreLe p c = true := cross p (by simp) c (by simp)
        simp only [lastRank, List.getLast?_concat, List.dropLast_concat]
        by_cases same : sameCore p c = true
        · rw [ite_eq_left same, List.countP_append, List.countP_singleton, sameCore_symm same,
            ite_eq_left rfl]
          congr 1
          exact List.countP_congr fun x _ => by rw [sameCore_congr same x]
        · rw [ite_eq_right same]
          symm
          apply List.countP_eq_zero.mpr
          intro x member hit
          apply same
          rcases List.mem_append.mp member with inPre | last
          · exact sameCore_between (below x inPre p (by simp)) pc hit
          · rw [List.mem_singleton.mp last] at hit
            exact sameCore_symm hit
    simp only [rankSiblings, rankSpec, rank]
    simp only [lastRank, List.getLast?_concat, List.dropLast_concat] at ih
    rw [ih]

private theorem rankSiblings_values : ∀ (l : List Cpu) (prev : Option Cpu) (sibling : Nat),
    (rankSiblings prev sibling l).map (·.2) = l
  | [], _, _ => rfl
  | c :: rest, _, _ => by
    simp only [rankSiblings, List.map_cons, rankSiblings_values rest]

private theorem coreLe_sorted (cpus : List Cpu) :
    (cpus.mergeSort coreLe).Pairwise (fun a b => coreLe a b = true) :=
  List.pairwise_mergeSort (le := coreLe)
    (fun a b c => lexLe_trans (coreKey a) (coreKey b) (coreKey c))
    (fun a b => lexLe_total (coreKey a) (coreKey b)) cpus

private theorem fillLe_sorted (keyed : List (Nat × Cpu)) :
    (keyed.mergeSort fillLe).Pairwise (fun a b => fillLe a b = true) :=
  List.pairwise_mergeSort (le := fillLe)
    (fun a b c => lexLe_trans (fillKey a) (fillKey b) (fillKey c))
    (fun a b => lexLe_total (fillKey a) (fillKey b)) keyed

private theorem fillLe_order {a b : Nat × Cpu} (le : fillLe a b = true) :
    a.1 ≤ b.1 ∧ (a.1 = b.1 → b.2.l3Size ≤ a.2.l3Size) := by
  simp only [fillLe, fillKey, lexLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq,
    Bool.and_true] at le
  omega

private theorem fillKey_id (e : Nat × Cpu) : ((fillKey e)[5]?.getD 0).toNat = e.2.id := by
  simp [fillKey]

private theorem sorted_ids_unique {l₁ l₂ : List (Nat × Cpu)} (perm : l₁.Perm l₂)
    (s₁ : l₁.Pairwise (fun a b => fillLe a b = true))
    (s₂ : l₂.Pairwise (fun a b => fillLe a b = true)) :
    l₁.map (·.2.id) = l₂.map (·.2.id) := by
  have keys : l₁.map fillKey = l₂.map fillKey :=
    List.Perm.eq_of_pairwise (le := fun a b => lexLe a b = true)
      (fun a b _ _ h1 h2 => lexLe_antisymm a b h1 h2)
      (List.pairwise_map.mpr s₁) (List.pairwise_map.mpr s₂) (perm.map fillKey)
  have ids := congrArg (List.map fun key : List Int => (key[5]?.getD 0).toNat) keys
  simpa only [List.map_map, Function.comp_def, fillKey_id] using ids

/-- `sort_unstable` may return any sorted permutation; the clauses on `other` show that the
merge sort used here is the only one whenever no two CPUs share `(group, core, index)`. -/
def FillOrderContract : Prop :=
  ∀ cpus : List Cpu,
    let sorted := cpus.mergeSort coreLe
    let keyed := (rankSpec [] sorted).mergeSort fillLe
    fillOrder cpus = keyed.map (·.2.id) ∧
    (fillOrder cpus).Perm (cpus.map (·.id)) ∧
    keyed.Pairwise (fun a b => a.1 ≤ b.1 ∧ (a.1 = b.1 → b.2.l3Size ≤ a.2.l3Size)) ∧
    (∀ other : List Cpu, other.Perm cpus → other.Pairwise (fun a b => coreLe a b = true) →
      (∀ a ∈ cpus, ∀ b ∈ cpus, coreKey a = coreKey b → a = b) → other = sorted) ∧
    (∀ other : List (Nat × Cpu), other.Perm (rankSpec [] sorted) →
      other.Pairwise (fun a b => fillLe a b = true) → other.map (·.2.id) = fillOrder cpus)

theorem fillOrderContract_proven : FillOrderContract := by
  intro cpus sorted keyed
  have spec : rankSiblings none 0 sorted = rankSpec [] sorted :=
    rankSiblings_eq_spec sorted [] (by simpa using coreLe_sorted cpus)
  have order : fillOrder cpus = keyed.map (·.2.id) := by
    unfold fillOrder
    rw [show cpus.mergeSort coreLe = sorted from rfl, spec]
  refine ⟨order, ?_, ?_, ?_, ?_⟩
  · have values := (List.mergeSort_perm (rankSiblings none 0 sorted) fillLe).map (·.2)
    rw [rankSiblings_values] at values
    have ids := (values.trans (List.mergeSort_perm cpus coreLe)).map (·.id)
    unfold fillOrder
    simpa only [List.map_map, Function.comp_def] using ids
  · exact (fillLe_sorted _).imp fillLe_order
  · intro other perm ordered inj
    exact List.Perm.eq_of_pairwise
      (fun a b ha hb h1 h2 => inj a (perm.mem_iff.mp ha) b
        ((List.mergeSort_perm cpus coreLe).mem_iff.mp hb) (lexLe_antisymm _ _ h1 h2))
      ordered (coreLe_sorted cpus) (perm.trans (List.mergeSort_perm cpus coreLe).symm)
  · intro other perm ordered
    rw [order]
    exact sorted_ids_unique (perm.trans (List.mergeSort_perm _ fillLe).symm) ordered
      (fillLe_sorted _)

end NeuralReversi.Threading.Placement
