module

@[expose] public section

namespace NeuralReversi.Engine.SharedTable

structure State where
  members : Nat := 0
  owner : Option Nat := none
  lastLeft : Option (Nat × Nat) := none
  diverged : Bool := false
  deriving DecidableEq, Repr

def initial : State := {}

def WellFormed (s : State) : Prop :=
  s.members ≤ 2 ∧ (s.owner = none ↔ s.members = 0)

inductive JoinResult where
  | full
  | wrongOwner
  | admitted (state : State) (member : Nat)
  deriving DecidableEq, Repr

def join (s : State) (engine : Nat) : JoinResult :=
  if s.members = 2 then .full
  else if s.owner = none ∨ s.owner = some engine then
    .admitted { s with members := s.members + 1, owner := some engine } s.members
  else .wrongOwner

def leaves (s : State) (member board : Nat) : Bool :=
  match s.lastLeft with
  | none => false
  | some (byMember, left) => decide (byMember ≠ member ∧ left ≠ board)

structure StepResult where
  state : State
  copied : Bool
  deriving DecidableEq, Repr

structure RunResult where
  state : State
  copies : Nat
  deriving DecidableEq, Repr

def split (s : State) (engine member board : Nat) (sourceAlive : Bool) :
    Option StepResult :=
  if s.owner = some engine then
    let departed := !s.diverged && leaves s member board
    some {
      state := { s with diverged := s.diverged || departed }
      copied := departed && sourceAlive
    }
  else none

def record (s : State) (member board : Nat) : State :=
  if s.diverged then s else { s with lastLeft := some (member, board) }

def dissolve (s : State) : State := { s with diverged := true }

inductive Action where
  | join (engine : Nat)
  | record (member board : Nat)
  | dissolve
  | split (engine member board : Nat) (sourceAlive : Bool)
  deriving Repr

def step (s : State) : Action → Option StepResult
  | .join engine =>
    match join s engine with
    | .admitted next _ => some { state := next, copied := false }
    | .full => some { state := s, copied := false }
    | .wrongOwner => none
  | .record member board => some { state := record s member board, copied := false }
  | .dissolve => some { state := dissolve s, copied := false }
  | .split engine member board sourceAlive =>
    split s engine member board sourceAlive

def run (s : State) : List Action → Option RunResult
  | [] => some { state := s, copies := 0 }
  | action :: rest =>
    (step s action).bind fun after =>
      (run after.state rest).map fun final =>
        { state := final.state, copies := after.copied.toNat + final.copies }

theorem initial_wellFormed : WellFormed initial := by
  simp [WellFormed, initial]

theorem join_admitted {s next : State} {engine member : Nat}
    (valid : WellFormed s) (accepted : join s engine = .admitted next member) :
    WellFormed next ∧ member = s.members ∧ member < 2 ∧
      next.members = s.members + 1 ∧ next.owner = some engine ∧
      (s.owner = none ∨ s.owner = some engine) := by
  unfold join at accepted
  split at accepted
  · contradiction
  · rename_i notFull
    split at accepted
    · rename_i owner
      cases accepted
      refine ⟨?_, rfl, by have := valid.1; omega, rfl, rfl, owner⟩
      constructor
      · dsimp
        have := valid.1
        omega
      · simp
    · contradiction

theorem split_owner {s : State} {engine member board : Nat} {alive : Bool} {res : StepResult}
    (accepted : split s engine member board alive = some res) :
    s.owner = some engine := by
  unfold split at accepted
  split at accepted
  · assumption
  · contradiction

theorem split_exact (s : State) (engine member board : Nat) (alive : Bool)
    (owner : s.owner = some engine) :
    (split s engine member board alive).map StepResult.copied =
      some (!s.diverged && leaves s member board && alive) := by
  simp [split, owner]

theorem record_after_divergence (s : State) (member board : Nat)
    (departed : s.diverged = true) : record s member board = s := by
  simp [record, departed]

theorem step_wellFormed {s : State} {action : Action} {res : StepResult}
    (valid : WellFormed s) (accepted : step s action = some res) :
    WellFormed res.state := by
  cases action with
  | join engine =>
    cases result : join s engine with
    | full =>
      simp [step, result] at accepted
      cases accepted
      exact valid
    | wrongOwner => simp [step, result] at accepted
    | admitted next member =>
      simp [step, result] at accepted
      cases accepted
      exact (join_admitted valid result).1
  | record member board =>
    simp [step] at accepted
    cases accepted
    cases stopped : s.diverged <;> simpa [record, stopped, WellFormed] using valid
  | dissolve =>
    simp [step] at accepted
    cases accepted
    simpa [dissolve, WellFormed] using valid
  | split engine member board alive =>
    by_cases owner : s.owner = some engine
    · simp [step, split, owner] at accepted
      cases accepted
      simpa [WellFormed, owner] using valid
    · simp [step, split, owner] at accepted

theorem run_wellFormed {s : State} {actions : List Action} {final : RunResult}
    (valid : WellFormed s) (accepted : run s actions = some final) :
    WellFormed final.state := by
  induction actions generalizing s final with
  | nil =>
    simp [run] at accepted
    cases accepted
    exact valid
  | cons action rest ih =>
    simp only [run] at accepted
    cases first : step s action with
    | none => simp [first] at accepted
    | some after =>
      simp only [first, Option.bind_some] at accepted
      cases later : run after.state rest with
      | none => simp [later] at accepted
      | some tail =>
        simp only [later, Option.map_some, Option.some.injEq] at accepted
        cases accepted
        dsimp
        exact ih (step_wellFormed valid first) later

def copyBudget (s : State) : Nat := if s.diverged then 0 else 1

theorem step_budget {s : State} {action : Action} {res : StepResult}
    (accepted : step s action = some res) :
    res.copied.toNat + copyBudget res.state ≤ copyBudget s := by
  cases action with
  | join engine =>
    by_cases full : s.members = 2
    · simp [step, join, full] at accepted
      cases accepted
      simp
    · by_cases owner : s.owner = none ∨ s.owner = some engine
      · simp [step, join, full, owner] at accepted
        cases accepted
        simp [copyBudget]
      · simp [step, join, full, owner] at accepted
  | record member board =>
    simp [step] at accepted
    cases accepted
    cases departed : s.diverged <;> simp [record, copyBudget, departed]
  | dissolve =>
    simp [step] at accepted
    cases accepted
    cases departed : s.diverged <;> simp [dissolve, copyBudget, departed]
  | split engine member board alive =>
    by_cases owner : s.owner = some engine
    · simp [step, split, owner] at accepted
      cases accepted
      cases departed : s.diverged <;> cases left : leaves s member board <;> cases alive <;>
        simp [copyBudget, departed]
    · simp [step, split, owner] at accepted

theorem run_budget {s : State} {actions : List Action} {final : RunResult}
    (accepted : run s actions = some final) :
    final.copies + copyBudget final.state ≤ copyBudget s := by
  induction actions generalizing s final with
  | nil =>
    simp [run] at accepted
    cases accepted
    simp
  | cons action rest ih =>
    simp only [run] at accepted
    cases first : step s action with
    | none => simp [first] at accepted
    | some after =>
      simp only [first, Option.bind_some] at accepted
      cases later : run after.state rest with
      | none => simp [later] at accepted
      | some tail =>
        simp only [later, Option.map_some, Option.some.injEq] at accepted
        cases accepted
        have h1 := step_budget first
        have h2 := ih later
        dsimp
        omega

theorem at_most_one_copy {s : State} {actions : List Action} {final : RunResult}
    (accepted : run s actions = some final) :
    final.copies ≤ 1 := by
  have bound := run_budget accepted
  have budget : copyBudget s ≤ 1 := by unfold copyBudget; split <;> omega
  omega

theorem divergence_persists {s : State} {actions : List Action} {final : RunResult}
    (departed : s.diverged = true) (accepted : run s actions = some final) :
    final.state.diverged = true ∧ final.copies = 0 := by
  have bound := run_budget accepted
  have exhausted : copyBudget s = 0 := by simp [copyBudget, departed]
  rw [exhausted] at bound
  have zero : final.copies = 0 := by omega
  refine ⟨?_, zero⟩
  cases finalDiv : final.state.diverged
  · simp [copyBudget, finalDiv] at bound
  · rfl

theorem foreign_join_rejected {s : State} {engine : Nat}
    (notFull : s.members ≠ 2) (hasOwner : s.owner ≠ none) (foreign : s.owner ≠ some engine) :
    step s (.join engine) = none := by
  simp [step, join, notFull, hasOwner, foreign]

theorem valid_split_trace :
    run initial [.join 7, .join 7, .record 0 1, .split 7 1 2 true, .split 7 0 3 true] =
      some { state := { members := 2, owner := some 7, lastLeft := some (0, 1), diverged := true },
             copies := 1 } := by decide

def SharingContract : Prop :=
  (∀ actions final, run initial actions = some final → WellFormed final.state) ∧
  (∀ s actions final, run s actions = some final → final.copies ≤ 1) ∧
  (∀ s actions final, s.diverged = true → run s actions = some final →
    final.state.diverged = true ∧ final.copies = 0) ∧
  (∀ s engine, s.members ≠ 2 → s.owner ≠ none → s.owner ≠ some engine →
    step s (.join engine) = none) ∧
  (∀ s engine member board alive, s.owner ≠ some engine →
    split s engine member board alive = none)

theorem sharingContract_proven : SharingContract := by
  refine ⟨fun _ _ accepted => run_wellFormed initial_wellFormed accepted,
    fun _ _ _ accepted => at_most_one_copy accepted,
    fun _ _ _ departed accepted => divergence_persists departed accepted,
    fun _ _ notFull hasOwner foreign => foreign_join_rejected notFull hasOwner foreign, ?_⟩
  intro s engine member board alive other
  simp [split, other]

end NeuralReversi.Engine.SharedTable
