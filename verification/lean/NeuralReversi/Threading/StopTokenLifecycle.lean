module
public import NeuralReversi.Threading.StopToken

@[expose] public section

namespace NeuralReversi.Threading.StopTokenLifecycle

open SearchAbort (generation Stopped)
open StopToken (Token Run transition deliver)

structure Pool where
  word : BitVec 64
  live : Bool
  attachment : Option Nat

structure State where
  pools : Nat → Pool
  tokens : Nat → Token

def initial : State :=
  ⟨fun _ => ⟨0xffffffff#64, false, none⟩, fun _ => ⟨false, []⟩⟩

def update (f : Nat → α) (key : Nat) (value : α) : Nat → α :=
  fun other => if other = key then value else f other

def registration (state : State) (pool : Nat) : Run :=
  ⟨pool, generation (state.pools pool).word⟩

inductive Action where
  | begin (pool : Nat)
  | attach (pool token : Nat)
  | detach (pool token : Nat)
  | finish (pool : Nat)
  | stop (token : Nat)
  deriving DecidableEq

def Allowed (state : State) : Action → Prop
  | .begin pool => (state.pools pool).live = false
  | .attach pool _ => (state.pools pool).live = true ∧ (state.pools pool).attachment = none
  | .detach pool token => (state.pools pool).attachment = some token
  | .finish pool => (state.pools pool).live = true ∧ (state.pools pool).attachment = none
  | .stop _ => True

def step (state : State) : Action → State
  | .begin pool =>
    { state with
      pools := update state.pools pool ⟨SearchAbort.begin (state.pools pool).word, true, none⟩ }
  | .attach pool token =>
    let (next, requests) := transition (state.tokens token) (.attach (registration state pool))
    { pools := update state.pools pool
        (⟨requests.foldl (fun word run => deliver run pool word) (state.pools pool).word,
          (state.pools pool).live, some token⟩)
      tokens := update state.tokens token next }
  | .detach pool token =>
    { pools := update state.pools pool { state.pools pool with attachment := none }
      tokens := update state.tokens token
        (transition (state.tokens token) (.detach (registration state pool))).1 }
  | .finish pool =>
    { state with pools := update state.pools pool { state.pools pool with live := false } }
  | .stop token =>
    let (next, requests) := transition (state.tokens token) .stop
    { pools := fun pool => { state.pools pool with
        word := requests.foldl (fun word run => deliver run pool word) (state.pools pool).word }
      tokens := update state.tokens token next }

def Valid (state : State) : Prop :=
  (∀ pool token, (state.pools pool).attachment = some token → (state.pools pool).live = true) ∧
  ∀ token run, run ∈ (state.tokens token).attached ↔
    (state.pools run.pool).attachment = some token ∧
      run.generation = generation (state.pools run.pool).word

theorem deliver_generation (run : Run) (pool : Nat) (word : BitVec 64) :
    generation (deliver run pool word) = generation word := by
  by_cases samePool : run.pool = pool
  · by_cases sameGeneration : generation word = run.generation
    · have sent := (SearchAbort.generationWordContract_proven word).2.2.2.2.1 run.generation
      simp only [sameGeneration, ite_true] at sent
      simpa [deliver, samePool, sent] using
        (SearchAbort.generationWordContract_proven word).2.2.1
    · simp [deliver, samePool, SearchAbort.requestFor, sameGeneration]
  · simp [deliver, samePool]

theorem deliver_stopped (run : Run) (pool : Nat) (word : BitVec 64) :
    Stopped (deliver run pool word) ↔
      Stopped word ∨ (run.pool = pool ∧ run.generation = generation word) := by
  by_cases samePool : run.pool = pool
  · by_cases sameGeneration : generation word = run.generation
    · have stops := (StopToken.deliveryContract_proven run pool word).2 samePool sameGeneration
      simp [stops, samePool, sameGeneration]
    · rw [(StopToken.deliveryContract_proven run pool word).1 (.inr sameGeneration)]
      simp [Ne.symm sameGeneration]
  · rw [(StopToken.deliveryContract_proven run pool word).1 (.inl samePool)]
    simp [samePool]

theorem deliveries_generation (requests : List Run) (pool : Nat) (word : BitVec 64) :
    generation (requests.foldl (fun w r => deliver r pool w) word) = generation word := by
  induction requests generalizing word with
  | nil => rfl
  | cons run rest ih => rw [List.foldl_cons, ih, deliver_generation]

theorem deliveries_stopped (requests : List Run) (pool : Nat) (word : BitVec 64) :
    Stopped (requests.foldl (fun w r => deliver r pool w) word) ↔
      Stopped word ∨ ∃ run ∈ requests, run.pool = pool ∧ run.generation = generation word := by
  induction requests generalizing word with
  | nil => simp
  | cons run rest ih =>
    rw [List.foldl_cons, ih, deliver_stopped, deliver_generation]
    simp only [List.mem_cons, exists_eq_or_imp, or_assoc]

theorem deliveries_unchanged (requests : List Run) (pool : Nat) (word : BitVec 64)
    (absent : ∀ run ∈ requests, run.pool ≠ pool) :
    requests.foldl (fun w r => deliver r pool w) word = word := by
  induction requests generalizing word with
  | nil => rfl
  | cons run rest ih =>
    rw [List.foldl_cons,
      (StopToken.deliveryContract_proven run pool word).1 (.inl (absent run (by simp)))]
    exact ih word (fun r member => absent r (by simp [member]))

theorem initial_valid : Valid initial := by
  constructor
  · simp [initial]
  · simp [initial]

private theorem begin_valid (state : State) (pool : Nat) (valid : Valid state)
    (allowed : Allowed state (.begin pool)) : Valid (step state (.begin pool)) := by
  have unattached : ∀ token, (state.pools pool).attachment ≠ some token := by
    intro token attached
    have live := valid.1 pool token attached
    simp only [Allowed] at allowed
    rw [allowed] at live
    contradiction
  constructor
  · intro p token attached
    by_cases same : p = pool
    · simp [step, update, same] at attached
    · simpa [step, update, same] using
        valid.1 p token (by simpa [step, update, same] using attached)
  · intro token run
    by_cases same : run.pool = pool
    · have absent : run ∉ (state.tokens token).attached := by
        intro member
        exact unattached token (same ▸ (valid.2 token run).1 member |>.1)
      simp [step, update, same, absent]
    · simpa [step, update, same] using valid.2 token run

private theorem attach_valid (state : State) (pool token : Nat) (valid : Valid state)
    (allowed : Allowed state (.attach pool token)) : Valid (step state (.attach pool token)) := by
  obtain ⟨live, empty⟩ := allowed
  constructor
  · intro p t attached
    by_cases same : p = pool
    · simpa [step, update, same] using live
    · simpa [step, update, same] using
        valid.1 p t (by simpa [step, update, same] using attached)
  · intro t run
    by_cases sameToken : t = token <;> by_cases samePool : run.pool = pool
    · subst t
      rw [show (step state (.attach pool token)).tokens token =
        (transition (state.tokens token) (.attach (registration state pool))).1 by simp [step, update]]
      rw [(StopToken.registrationContract_proven.2.1 (state.tokens token) (registration state pool) run).2]
      have absent : run ∉ (state.tokens token).attached := by
        intro member
        have bound := ((valid.2 token run).1 member).1
        rw [samePool, empty] at bound
        contradiction
      have eq : run = registration state pool ↔ run.pool = pool ∧
          run.generation = generation (state.pools pool).word := by
        cases run
        simp [registration, Run.mk.injEq]
      simp only [absent, false_or, eq, samePool, true_and]
      simp [step, update, deliveries_generation]
    · subst t
      rw [show (step state (.attach pool token)).tokens token =
        (transition (state.tokens token) (.attach (registration state pool))).1 by simp [step, update]]
      rw [(StopToken.registrationContract_proven.2.1 (state.tokens token) (registration state pool) run).2]
      have unequal : run ≠ registration state pool := by
        intro eq
        exact samePool (congrArg Run.pool eq)
      simpa [step, update, samePool, unequal] using valid.2 token run
    · have absent : run ∉ (state.tokens t).attached := by
        intro member
        have bound := ((valid.2 t run).1 member).1
        rw [samePool, empty] at bound
        contradiction
      simp [step, update, sameToken, samePool, absent, Ne.symm sameToken]
    · simpa [step, update, sameToken, samePool] using valid.2 t run

private theorem detach_valid (state : State) (pool token : Nat) (valid : Valid state)
    (allowed : Allowed state (.detach pool token)) : Valid (step state (.detach pool token)) := by
  constructor
  · intro p t attached
    by_cases same : p = pool
    · simp [step, update, same] at attached
    · simpa [step, update, same] using
        valid.1 p t (by simpa [step, update, same] using attached)
  · intro t run
    by_cases sameToken : t = token <;> by_cases samePool : run.pool = pool
    · subst t
      have eq : run ∈ (state.tokens token).attached → run = registration state pool := by
        intro member
        have gen := ((valid.2 token run).1 member).2
        cases run
        simp_all [registration]
      simp only [step, update, ↓reduceIte]
      rw [StopToken.registrationContract_proven.2.2]
      simp only [samePool, ↓reduceIte, reduceCtorEq, false_and, iff_false, not_and]
      exact fun member => by simp [eq member]
    · subst t
      have unequal : run ≠ registration state pool := by
        intro eq
        exact samePool (congrArg Run.pool eq)
      simpa [step, update, transition, samePool, unequal] using valid.2 token run
    · have absent : run ∉ (state.tokens t).attached := by
        intro member
        have bound := ((valid.2 t run).1 member).1
        change (state.pools pool).attachment = some token at allowed
        have conflict : some token = some t := by simpa [samePool, allowed] using bound
        exact sameToken (Option.some.inj conflict).symm
      simp [step, update, sameToken, samePool, absent]
    · simpa [step, update, sameToken, samePool] using valid.2 t run

private theorem finish_valid (state : State) (pool : Nat) (valid : Valid state)
    (allowed : Allowed state (.finish pool)) : Valid (step state (.finish pool)) := by
  obtain ⟨_, empty⟩ := allowed
  constructor
  · intro p token attached
    by_cases same : p = pool
    · simp [step, update, same, empty] at attached
    · simpa [step, update, same] using
        valid.1 p token (by simpa [step, update, same] using attached)
  · intro token run
    by_cases same : run.pool = pool <;> simpa [step, update, same] using valid.2 token run

private theorem stop_valid (state : State) (token : Nat) (valid : Valid state) :
    Valid (step state (.stop token)) := by
  constructor
  · exact valid.1
  · intro t run
    have generationSame := deliveries_generation (state.tokens token).attached run.pool
      (state.pools run.pool).word
    by_cases same : t = token <;>
      simpa [step, update, transition, same, generationSame] using valid.2 t run

theorem step_valid (valid : Valid state) (allowed : Allowed state action) :
    Valid (step state action) := by
  cases action with
  | begin pool => exact begin_valid state pool valid allowed
  | attach pool token => exact attach_valid state pool token valid allowed
  | detach pool token => exact detach_valid state pool token valid allowed
  | finish pool => exact finish_valid state pool valid allowed
  | stop token => exact stop_valid state token valid

inductive Execute : State → List Action → State → Prop
  | done : Execute state [] state
  | next (allowed : Allowed state action) : Execute (step state action) rest final →
      Execute state (action :: rest) final

theorem execute_valid (valid : Valid state) (execution : Execute state actions final) : Valid final := by
  induction execution with
  | done => exact valid
  | next allowed _ ih => exact ih (step_valid valid allowed)

def LifecycleContract : Prop :=
  ∀ actions state, Execute initial actions state → Valid state

theorem lifecycleContract_proven : LifecycleContract :=
  fun _ _ execution => execute_valid initial_valid execution

theorem stop_iff (valid : Valid state) (pool token : Nat) :
    Stopped ((step state (.stop token)).pools pool).word ↔
      Stopped (state.pools pool).word ∨ (state.pools pool).attachment = some token := by
  rw [show ((step state (.stop token)).pools pool).word =
    (state.tokens token).attached.foldl (fun w r => deliver r pool w) (state.pools pool).word by rfl,
    deliveries_stopped]
  apply or_congr_right
  constructor
  · rintro ⟨run, member, same, _⟩
    exact same ▸ ((valid.2 token run).1 member).1
  · intro attached
    exact ⟨registration state pool, (valid.2 token _).2 ⟨attached, rfl⟩, rfl, rfl⟩

theorem stop_unattached (valid : Valid state) (unattached : (state.pools pool).attachment ≠ some token) :
    ((step state (.stop token)).pools pool).word = (state.pools pool).word := by
  apply deliveries_unchanged
  intro run member same
  exact unattached (same ▸ ((valid.2 token run).1 member).1)

private theorem not_reattached (unattached : (state.pools pool).attachment ≠ some token)
    (different : action ≠ .attach pool token) :
    ((step state action).pools pool).attachment ≠ some token := by
  cases action with
  | begin p => by_cases same : pool = p <;> simp [step, update, same, unattached]
  | attach p t =>
    by_cases same : pool = p
    · subst p
      have other : t ≠ token := by intro eq; subst t; exact different rfl
      simp [step, update, other]
    · simp [step, update, same, unattached]
  | detach p t => by_cases same : pool = p <;> simp [step, update, same, unattached]
  | finish p =>
    by_cases same : pool = p
    · subst p; simpa [step, update] using unattached
    · simpa [step, update, same] using unattached
  | stop t => exact unattached

theorem execute_unattached (execution : Execute state actions final)
    (unattached : (state.pools pool).attachment ≠ some token)
    (noReattach : .attach pool token ∉ actions) :
    (final.pools pool).attachment ≠ some token := by
  induction execution with
  | done => exact unattached
  | next allowed _ ih =>
    simp only [List.mem_cons, not_or] at noReattach
    exact ih (not_reattached unattached (Ne.symm noReattach.1)) noReattach.2

def DetachedContract : Prop :=
  ∀ earlier state pool token later final,
    Execute initial earlier state → Allowed state (.detach pool token) →
    Execute (step state (.detach pool token)) later final → .attach pool token ∉ later →
      ((step final (.stop token)).pools pool).word = (final.pools pool).word

theorem detachedContract_proven : DetachedContract := by
  intro earlier state pool token later final reached allowed execution noReattach
  have valid := execute_valid (step_valid (lifecycleContract_proven earlier state reached) allowed) execution
  apply stop_unattached valid
  apply execute_unattached execution _ noReattach
  simp [step, update]

def leakedRegistration : State :=
  { pools := fun _ => ⟨0xffffffff#64, true, none⟩
    tokens := fun token => if token = 0 then ⟨false, [⟨0, 0#32⟩]⟩ else ⟨false, []⟩ }

theorem leaked_registration_aborts :
    (leakedRegistration.pools 0).attachment = none ∧
    ¬ Stopped (leakedRegistration.pools 0).word ∧
    Stopped ((step leakedRegistration (.stop 0)).pools 0).word := by decide

theorem leaked_registration_invalid : ¬ Valid leakedRegistration := by
  intro valid
  have member : (⟨0, 0#32⟩ : Run) ∈ (leakedRegistration.tokens 0).attached := by decide
  have attached := ((valid.2 0 _).1 member).1
  simp [leakedRegistration] at attached

end NeuralReversi.Threading.StopTokenLifecycle
