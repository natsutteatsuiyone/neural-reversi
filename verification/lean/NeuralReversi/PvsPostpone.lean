module

@[expose] public section

namespace NeuralReversi.PvsPostpone

variable {α : Type}

structure Queue (α : Type) where
  firstIsPvEldest : Bool
  fresh : List α
  eldest : Option α
  siblings : List α

def Queue.pending (q : Queue α) : List α := q.fresh ++ q.eldest.toList ++ q.siblings

def Queue.budget (q : Queue α) : Nat := q.pending.length + q.fresh.length

/-- The input order is the observed fresh scan. The defer decision includes
    eligibility and the outcome of the claim or eldest-cap check. Counts are
    the observations used by the final selection before a move is taken. -/
def step (defer : Bool) (count : α → Nat) (q : Queue α) : Option (Option α × Queue α) :=
  match q.fresh, q.eldest with
  | move :: rest, some eldest =>
    some (none, ⟨false, rest, some eldest, q.siblings ++ [move]⟩)
  | move :: rest, none =>
    if !defer then some (some move, ⟨false, rest, none, q.siblings⟩)
    else if q.firstIsPvEldest then some (none, ⟨false, rest, some move, q.siblings⟩)
    else some (none, ⟨false, rest, none, q.siblings ++ [move]⟩)
  | [], some eldest => some (some eldest, ⟨false, [], none, q.siblings⟩)
  | [], none =>
    if empty : q.siblings = [] then none
    else
      let slot := q.siblings.minIdxOn count empty
      let move := q.siblings[slot]'(List.minIdxOn_lt_length empty)
      some (some move, ⟨false, [], none, q.siblings.eraseIdx slot⟩)

private theorem takeSlot_perm (xs : List α) (i : Nat) (ok : i < xs.length) :
    List.Perm (xs[i] :: xs.eraseIdx i) xs := by
  rw [List.eraseIdx_eq_take_drop_succ]
  have split : xs.take i ++ xs[i] :: xs.drop (i + 1) = xs := by
    rw [← List.drop_eq_getElem_cons ok, List.take_append_drop]
  have perm := (List.perm_middle (a := xs[i]) (l₁ := xs.take i) (l₂ := xs.drop (i + 1))).symm
  rwa [split] at perm

def AdvanceContract : Prop :=
  ∀ (α : Type) (q : Queue α) defer count,
    (step defer count q = none ↔ q.pending = []) ∧
    ∀ taken next, step defer count q = some (taken, next) →
      List.Perm (taken.toList ++ next.pending) q.pending ∧ next.budget < q.budget ∧
      (taken = none → next.fresh.length + 1 = q.fresh.length)

private theorem advanceContract_proven : AdvanceContract := by
  rintro α ⟨first, fresh, eldest, siblings⟩ defer count
  cases fresh with
  | nil =>
    cases eldest with
    | some eldest => simp [step, Queue.pending, Queue.budget]
    | none =>
      by_cases empty : siblings = []
      · simp [step, Queue.pending, empty]
      · have ok := List.minIdxOn_lt_length (f := count) empty
        simp [step, Queue.pending, Queue.budget, empty, List.length_eraseIdx_of_lt ok]
        exact ⟨by simpa using takeSlot_perm siblings _ ok, by omega⟩
  | cons move rest =>
    have push (before after : List α) :
        (before ++ (after ++ [move])).Perm (move :: (before ++ after)) := by
      simpa [List.append_assoc] using List.perm_append_singleton move (before ++ after)
    cases eldest with
    | some eldest =>
      simp [step, Queue.pending, Queue.budget, List.append_assoc]
      exact ⟨by simpa using push rest (eldest :: siblings), by omega⟩
    | none =>
      cases defer <;> cases first <;>
        simp [step, Queue.pending, Queue.budget, List.append_assoc, push, List.perm_middle] <;> omega

def ReplayContract : Prop :=
  ∀ (α : Type) (count : α → Nat) defer first (siblings : List α),
    (∀ eldest, step defer count ⟨first, [], some eldest, siblings⟩ =
      some (some eldest, ⟨false, [], none, siblings⟩)) ∧
    (siblings ≠ [] → ∃ (i : Nat) (hi : i < siblings.length),
      step defer count ⟨first, [], none, siblings⟩ =
        some (some siblings[i], ⟨false, [], none, siblings.eraseIdx i⟩) ∧
      (∀ j, (_ : j < siblings.length) → count siblings[i] ≤ count siblings[j]) ∧
      (∀ j, (_ : j < i) → count siblings[i] < count siblings[j]))

def StepContract : Prop := AdvanceContract ∧ ReplayContract

theorem stepContract_proven : StepContract := by
  refine ⟨advanceContract_proven, ?_⟩
  intro α count defer first siblings
  refine ⟨fun _ => rfl, ?_⟩
  intro nonempty
  obtain ⟨hi, minimal, firstMinimum⟩ := (List.minIdxOn_eq_iff (f := count) nonempty).mp rfl
  exact ⟨_, hi, by simp [step, nonempty], minimal, firstMinimum⟩

inductive Run (defer : Nat → Bool) (count : Nat → α → Nat) : Nat → Queue α → List α → Nat → Prop
  | done (empty : q.pending = []) : Run defer count iteration q [] 0
  | next (advance : step (defer iteration) (count iteration) q = some (taken, next)) :
      Run defer count (iteration + 1) next visited steps →
      Run defer count iteration q (taken.toList ++ visited) (steps + 1)

private theorem run_exists (defer : Nat → Bool) (count : Nat → α → Nat) (iteration : Nat) (q : Queue α) :
    ∃ visited steps, Run defer count iteration q visited steps := by
  cases h : step (defer iteration) (count iteration) q with
  | none => exact ⟨[], 0, .done ((advanceContract_proven α q _ _).1.mp h)⟩
  | some result =>
    obtain ⟨taken, next⟩ := result
    have decreases := ((advanceContract_proven α q _ _).2 taken next h).2.1
    obtain ⟨visited, steps, run⟩ := run_exists defer count (iteration + 1) next
    exact ⟨taken.toList ++ visited, steps + 1, .next h run⟩
termination_by q.budget

private theorem run_preserves (run : Run defer count iteration q visited steps) :
    List.Perm visited q.pending ∧ steps ≤ q.budget := by
  induction run with
  | done empty =>
    rw [empty]
    exact ⟨List.Perm.refl _, Nat.zero_le _⟩
  | next advance _ ih =>
    obtain ⟨perm, decrease, _⟩ := (advanceContract_proven _ _ _ _).2 _ _ advance
    exact ⟨(ih.1.append_left _).trans perm, by omega⟩

def CompletionContract : Prop :=
  ∀ (α : Type) (defer : Nat → Bool) (count : Nat → α → Nat) first (moves : List α),
    let q : Queue α := ⟨first, moves, none, []⟩
    (∃ visited steps, Run defer count 0 q visited steps) ∧
    ∀ visited steps, Run defer count 0 q visited steps →
      List.Perm visited moves ∧ steps ≤ 2 * moves.length

theorem completionContract_proven : CompletionContract := by
  intro α defer count first moves q
  refine ⟨run_exists defer count 0 q, ?_⟩
  intro visited steps run
  have result := run_preserves run
  exact ⟨by simpa [q, Queue.pending] using result.1,
    by simpa [q, Queue.budget, Queue.pending, Nat.two_mul] using result.2⟩

end NeuralReversi.PvsPostpone
