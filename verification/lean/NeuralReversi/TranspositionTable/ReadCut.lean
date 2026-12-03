module

@[expose] public section

namespace NeuralReversi.TranspositionTable.ReadCut

/-- Compute the minimal cut `k' ≥ k` (bounded by `n`) that is closed under BOTH
    `hbEdges` and `rfEdges` (excluding initial sentinel sources `≥ n`). -/
def stepCut (edges : List (Nat × Nat)) (n k : Nat) : Nat :=
  edges.foldl (fun acc e => if e.2 < acc && e.1 < n then max acc (e.1 + 1) else acc) k

def iterateCut (edges : List (Nat × Nat)) (n : Nat) : Nat → Nat → Nat
  | 0, k => min k n
  | fuel + 1, k =>
    let next := min (stepCut edges n k) n
    if next = k then k else iterateCut edges n fuel next

def minimalCut (hbEdges rfEdges : List (Nat × Nat)) (n k : Nat) : Nat :=
  iterateCut (hbEdges ++ rfEdges) n n (min k n)

private theorem stepCut_ge (edges : List (Nat × Nat)) (n k : Nat) : k ≤ stepCut edges n k := by
  unfold stepCut
  induction edges generalizing k with
  | nil => exact Nat.le_refl _
  | cons e rest ih =>
    simp only [List.foldl_cons]
    refine Nat.le_trans ?_ (ih _)
    split <;> omega

private theorem stepCut_le (edges : List (Nat × Nat)) (n k : Nat) (hk : k ≤ n) :
    stepCut edges n k ≤ n := by
  unfold stepCut
  induction edges generalizing k with
  | nil => exact hk
  | cons e rest ih =>
    simp only [List.foldl_cons]
    apply ih
    split
    · rename_i cond
      simp only [Bool.and_eq_true,decide_eq_true_eq] at cond
      omega
    · exact hk

private theorem stepCut_mem (edges : List (Nat × Nat)) (n k : Nat) {u v : Nat}
    (mem : (u,v) ∈ edges) (vk : v < k) (un : u < n) : u < stepCut edges n k := by
  induction edges generalizing k with
  | nil => cases mem
  | cons e rest ih =>
    change u < stepCut rest n (if e.2 < k && e.1 < n then max k (e.1 + 1) else k)
    rcases List.mem_cons.mp mem with rfl | tail
    · have cond : (v < k && u < n) = true := by simp [vk,un]
      simp only [cond,↓reduceIte]
      have ge := stepCut_ge rest n (max k (u + 1))
      omega
    · have geStep : k ≤ (if e.2 < k && e.1 < n then max k (e.1 + 1) else k) := by split <;> omega
      exact ih _ tail (Nat.lt_of_lt_of_le vk geStep)

private theorem iterateCut_props (edges : List (Nat × Nat)) (n fuel k : Nat)
    (hk : k ≤ n) (enough : n - k ≤ fuel) :
    let out := iterateCut edges n fuel k
    k ≤ out ∧ out ≤ n ∧ ∀ u v, (u,v) ∈ edges → v < out → u < n → u < out := by
  induction fuel generalizing k with
  | zero =>
    have eqN : k = n := by omega
    subst k
    simp only [iterateCut,Nat.min_self]
    exact ⟨Nat.le_refl _,Nat.le_refl _,fun _ _ _ _ un => un⟩
  | succ f ih =>
    simp only [iterateCut]
    have leN : stepCut edges n k ≤ n := stepCut_le edges n k hk
    have minEq : min (stepCut edges n k) n = stepCut edges n k := Nat.min_eq_left leN
    rw [minEq]
    have geK : k ≤ stepCut edges n k := stepCut_ge edges n k
    by_cases fixed : stepCut edges n k = k
    · simp only [fixed,↓reduceIte]
      refine ⟨Nat.le_refl _,hk,fun u v mem vk un => ?_⟩
      rw [←fixed]
      exact stepCut_mem edges n k mem vk un
    · simp only [fixed,↓reduceIte]
      have gtK : k < stepCut edges n k := Nat.lt_of_le_of_ne geK (Ne.symm fixed)
      have ⟨r1,r2,r3⟩ := ih (stepCut edges n k) leN (by omega)
      exact ⟨Nat.le_trans geK r1,r2,r3⟩

/-- `minimalCut` always returns a cut `k'` with `min k n ≤ k' ≤ n` that is closed
    under every HB and RF edge whose source lies inside `< n`. -/
def MinimalCutContract : Prop :=
  ∀ (hbEdges rfEdges : List (Nat × Nat)) (n k : Nat),
    let k' := minimalCut hbEdges rfEdges n k
    min k n ≤ k' ∧ k' ≤ n ∧
    (∀ u v, (u,v) ∈ hbEdges → v < k' → u < n → u < k') ∧
    (∀ u v, (u,v) ∈ rfEdges → v < k' → u < n → u < k')

theorem minimalCut_sound : MinimalCutContract := by
  intro hbEdges rfEdges n k
  have hk : min k n ≤ n := Nat.min_le_right k n
  have ⟨r1,r2,r3⟩ := iterateCut_props (hbEdges ++ rfEdges) n n (min k n) hk (by omega)
  exact ⟨r1,r2,
    fun u v m => r3 u v (List.mem_append_left _ m),
    fun u v m => r3 u v (List.mem_append_right _ m)⟩

end NeuralReversi.TranspositionTable.ReadCut
