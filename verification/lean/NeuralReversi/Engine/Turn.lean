module
public import NeuralReversi.TranspositionTable.Duplicate

@[expose] public section

namespace NeuralReversi.Engine.Turn

inductive Phase where
  | ready
  | waiting
  | holding
  | returned
  | cancelled
  deriving DecidableEq, Repr

structure State where
  busy : Bool
  phase : Nat → Phase

def initial : State := ⟨false, fun _ => .ready⟩

def setPhase (s : State) (request : Nat) (phase : Phase) : State :=
  { s with phase := fun other => if other = request then phase else s.phase other }

inductive Event where
  | poll (request : Nat) (stopped : Bool)
  | wake (request : Nat)
  | release (request : Nat)
  | notifyAll
  deriving DecidableEq, Repr

def step (s : State) : Event → Option State
  | .poll request stopped =>
    if s.phase request = .ready then
      if stopped then some (setPhase s request .cancelled)
      else if s.busy then some (setPhase s request .waiting)
      else some { setPhase s request .holding with busy := true }
    else none
  | .wake request =>
    if s.phase request = .waiting then some (setPhase s request .ready) else none
  | .release request =>
    if s.phase request = .holding then
      some { setPhase s request .returned with busy := false }
    else none
  | .notifyAll =>
    some { s with phase := (fun request =>
      if s.phase request = .waiting then .ready else s.phase request) }

def runFrom (s : State) : List Event → Option State
  | [] => some s
  | event :: rest => (step s event).bind (fun next => runFrom next rest)

def run (events : List Event) : Option State := runFrom initial events

def Holds (s : State) (request : Nat) : Prop := s.phase request = .holding

def Safe (s : State) : Prop :=
  (s.busy = true ↔ ∃ request, Holds s request) ∧
    ∀ first second, Holds s first → Holds s second → first = second

theorem initial_safe : Safe initial := by
  simp [Safe, initial, Holds]

private theorem set_nonholder (safe : Safe s) (before : s.phase request ≠ .holding)
    (after : phase ≠ .holding) : Safe (setPhase s request phase) := by
  have same : ∀ other, Holds (setPhase s request phase) other ↔ Holds s other := by
    intro other
    by_cases equal : other = request
    · subst other
      simp [Holds, setPhase, before, after]
    · simp [Holds, setPhase, equal]
  refine ⟨⟨?_, ?_⟩, fun a b ha hb => safe.2 a b ((same a).mp ha) ((same b).mp hb)⟩
  · intro busy
    obtain ⟨other, holding⟩ := safe.1.mp busy
    exact ⟨other, (same other).mpr holding⟩
  · rintro ⟨other, holding⟩
    exact safe.1.mpr ⟨other, (same other).mp holding⟩

private theorem acquire_safe (safe : Safe s) (free : s.busy = false) :
    Safe { setPhase s request .holding with busy := true } := by
  have empty : ∀ other, ¬ Holds s other := by
    intro other holding
    have busy := safe.1.mpr ⟨other, holding⟩
    simp [free] at busy
  have holder : ∀ other,
      Holds { setPhase s request .holding with busy := true } other ↔ other = request := by
    intro other
    by_cases equal : other = request
    · simp [Holds, setPhase, equal]
    · have never : s.phase other ≠ .holding := empty other
      simp [Holds, setPhase, equal, never]
  refine ⟨⟨fun _ => ⟨request, (holder request).mpr rfl⟩, fun _ => rfl⟩, ?_⟩
  intro a b ha hb
  exact ((holder a).mp ha).trans ((holder b).mp hb).symm

private theorem release_safe (safe : Safe s) (held : Holds s request) :
    Safe { setPhase s request .returned with busy := false } := by
  have empty : ∀ other, ¬ Holds { setPhase s request .returned with busy := false } other := by
    intro other holding
    by_cases equal : other = request
    · simp [Holds, setPhase, equal] at holding
    · have old : Holds s other := by simpa [Holds, setPhase, equal] using holding
      exact equal (safe.2 other request old held)
  exact ⟨⟨fun impossible => Bool.noConfusion impossible,
    fun ⟨other, holding⟩ => (empty other holding).elim⟩,
    fun a _ ha _ => (empty a ha).elim⟩

private theorem notify_safe (safe : Safe s) :
    Safe { s with phase := (fun request =>
      if s.phase request = .waiting then .ready else s.phase request) } := by
  have same : ∀ other,
      Holds { s with phase := (fun request =>
        if s.phase request = .waiting then .ready else s.phase request) } other ↔ Holds s other := by
    intro other
    unfold Holds
    by_cases waiting : s.phase other = .waiting <;> simp [waiting]
  refine ⟨⟨?_, ?_⟩, fun a b ha hb => safe.2 a b ((same a).mp ha) ((same b).mp hb)⟩
  · intro busy
    obtain ⟨other, holding⟩ := safe.1.mp busy
    exact ⟨other, (same other).mpr holding⟩
  · rintro ⟨other, holding⟩
    exact safe.1.mpr ⟨other, (same other).mp holding⟩

theorem step_safe (safe : Safe s) (performed : step s event = some next) : Safe next := by
  cases event with
  | poll request stopped =>
    simp only [step] at performed
    split at performed
    next ready =>
      have notHolding : s.phase request ≠ .holding := by simp [ready]
      split at performed
      next =>
        cases performed
        exact set_nonholder safe notHolding (by decide)
      next =>
        split at performed
        next =>
          cases performed
          exact set_nonholder safe notHolding (by decide)
        next notBusy =>
          cases performed
          exact acquire_safe safe (Bool.eq_false_iff.mpr notBusy)
    next => cases performed
  | wake request =>
    simp only [step] at performed
    split at performed
    next waiting =>
      cases performed
      exact set_nonholder safe (by simp [waiting]) (by decide)
    next => cases performed
  | release request =>
    simp only [step] at performed
    split at performed
    next holding =>
      cases performed
      exact release_safe safe holding
    next => cases performed
  | notifyAll =>
    cases performed
    exact notify_safe safe

theorem runFrom_safe (safe : Safe s) (performed : runFrom s events = some final) : Safe final := by
  induction events generalizing s with
  | nil => cases performed; exact safe
  | cons event events ih =>
    simp only [runFrom] at performed
    cases transition : step s event with
    | none => simp [transition] at performed
    | some next =>
      simp only [transition, Option.bind_some] at performed
      exact ih (step_safe safe transition) performed

def Contract : Prop := ∀ events final, run events = some final → Safe final

theorem contract_proven : Contract :=
  fun _ _ performed => runFrom_safe initial_safe performed

theorem exclusive (performed : run events = some final)
    (firstHeld : Holds final first) (secondHeld : Holds final second) : first = second :=
  (contract_proven events final performed).2 first second firstHeld secondHeld

theorem stopped_preserves (ready : s.phase request = .ready) :
    step s (.poll request true) = some (setPhase s request .cancelled) ∧
    (setPhase s request .cancelled).busy = s.busy ∧
    ¬ Holds (setPhase s request .cancelled) request := by
  simp [step, ready, setPhase, Holds]

theorem wake_rechecks (waiting : s.phase request = .waiting) :
    step s (.wake request) = some (setPhase s request .ready) ∧
    (setPhase s request .ready).busy = s.busy ∧
    ¬ Holds (setPhase s request .ready) request := by
  simp [step, waiting, setPhase, Holds]

theorem release_requires_guard (performed : step s (.release request) = some next) :
    Holds s request := by
  simp only [step] at performed
  split at performed
  · assumption
  · cases performed

private theorem holder_survives_step (held : Holds s owner)
    (notRelease : event ≠ .release owner) (performed : step s event = some next) :
    Holds next owner := by
  cases event with
  | poll request stopped =>
    simp only [step] at performed
    split at performed
    next ready =>
      have distinct : owner ≠ request := by
        intro same
        subst owner
        simp [Holds, ready] at held
      split at performed
      next =>
        cases performed
        simpa [Holds, setPhase, distinct] using held
      next =>
        split at performed <;> cases performed <;>
          simpa [Holds, setPhase, distinct] using held
    next => cases performed
  | wake request =>
    simp only [step] at performed
    split at performed
    next waiting =>
      have distinct : owner ≠ request := by
        intro same
        subst owner
        simp [Holds, waiting] at held
      cases performed
      simpa [Holds, setPhase, distinct] using held
    next => cases performed
  | release request =>
    have distinct : owner ≠ request := by
      intro same
      exact notRelease (congrArg Event.release same.symm)
    simp only [step] at performed
    split at performed
    next =>
      cases performed
      simpa [Holds, setPhase, distinct] using held
    next => cases performed
  | notifyAll =>
    cases performed
    have holding : s.phase owner = .holding := held
    simp [Holds, holding]

theorem holder_survives (held : Holds s owner) (notReleased : .release owner ∉ events)
    (performed : runFrom s events = some final) : Holds final owner := by
  induction events generalizing s with
  | nil => cases performed; exact held
  | cons event events ih =>
    have notHead : event ≠ .release owner := by
      intro same
      exact notReleased (List.mem_cons.mpr (Or.inl same.symm))
    have notTail : .release owner ∉ events := fun member =>
      notReleased (List.mem_cons.mpr (Or.inr member))
    simp only [runFrom] at performed
    cases transition : step s event with
    | none => simp [transition] at performed
    | some next =>
      simp only [transition, Option.bind_some] at performed
      exact ih (holder_survives_step held notHead transition) notTail performed

theorem acquisition_requires_free (performed : step s (.poll request stopped) = some next)
    (acquired : Holds next request) : stopped = false ∧ s.busy = false := by
  simp only [step] at performed
  split at performed
  next =>
    split at performed
    next =>
      cases performed
      simp [Holds, setPhase] at acquired
    next notStopped =>
      split at performed
      next =>
        cases performed
        simp [Holds, setPhase] at acquired
      next notBusy =>
        exact ⟨Bool.eq_false_iff.mpr notStopped, Bool.eq_false_iff.mpr notBusy⟩
  next => cases performed

theorem acquisition_needs_release (safe : Safe s) (held : Holds s owner)
    (middle : runFrom s events = some before)
    (acquire : step before (.poll request stopped) = some next)
    (acquired : Holds next request) : .release owner ∈ events := by
  by_cases present : .release owner ∈ events
  · exact present
  · have remained := holder_survives held present middle
    have busy := (runFrom_safe safe middle).1.mpr ⟨owner, remained⟩
    have free := (acquisition_requires_free acquire acquired).2
    simp [free] at busy

theorem contended_stop_handoff :
    (run [.poll 10 false, .poll 20 false, .wake 20, .poll 20 false,
      .poll 30 true, .release 10, .notifyAll, .poll 20 false]).map
      (fun s => (s.busy, s.phase 10, s.phase 20, s.phase 30)) =
    some (true, .returned, .holding, .cancelled) := by decide

theorem double_release_rejected :
    run [.poll 0 false, .release 0, .release 0] = none := rfl

structure HandoffTrace {Action : Type} (hb : Action → Action → Prop) where
  count : Nat
  enter : Nat → Action
  leave : Nat → Action
  inside : ∀ i, i < count → hb (enter i) (leave i)
  handoff : ∀ i, i + 1 < count → hb (leave i) (enter (i + 1))

theorem HandoffTrace.orders (trace : HandoffTrace hb)
    (trans : ∀ {a b c}, hb a b → hb b c → hb a c)
    (ordered : first < later) (within : later < trace.count) :
    hb (trace.leave first) (trace.enter later) := by
  induction later generalizing first with
  | zero => omega
  | succ later ih =>
    by_cases adjacent : first = later
    · subst first
      exact trace.handoff later within
    · have prior := ih (first := first) (by omega) (by omega)
      exact trans prior (trans (trace.inside later (by omega)) (trace.handoff later within))

inductive SourceWrite {Action : Type} (hb : Action → Action → Prop)
    (trace : HandoffTrace hb) (owner : Nat) (copyBegin copyEnd write : Action) : Prop
  | localBefore : hb write copyBegin → SourceWrite hb trace owner copyBegin copyEnd write
  | localAfter : hb copyEnd write → SourceWrite hb trace owner copyBegin copyEnd write
  | other (request : Nat) (within : request < trace.count) (different : request ≠ owner)
      (afterEntry : hb (trace.enter request) write)
      (beforeRelease : hb write (trace.leave request)) :
      SourceWrite hb trace owner copyBegin copyEnd write

theorem duplicate_ordering {Action : Type} (hb : Action → Action → Prop)
    (trace : HandoffTrace hb) (owner : Nat) (copyBegin copyEnd sample : Action)
    (writes : List Action)
    (trans : ∀ {a b c}, hb a b → hb b c → hb a c)
    (within : owner < trace.count)
    (afterEntry : hb (trace.enter owner) copyBegin)
    (beforeRelease : hb copyEnd (trace.leave owner))
    (sampleAfter : hb copyBegin sample) (sampleBefore : hb sample copyEnd)
    (accesses : ∀ write ∈ writes, SourceWrite hb trace owner copyBegin copyEnd write) :
    ∀ write ∈ writes, hb write sample ∨ hb sample write := by
  apply TranspositionTable.Duplicate.orderingContract_proven hb copyBegin copyEnd sample
    writes trans sampleAfter sampleBefore
  intro write member
  cases accesses write member with
  | localBefore prior => exact Or.inl prior
  | localAfter later => exact Or.inr later
  | other request bounded different begin finish =>
    by_cases earlier : request < owner
    · exact Or.inl (trans finish (trans (trace.orders trans earlier within) afterEntry))
    · exact Or.inr (trans beforeRelease (trans (trace.orders trans (by omega) bounded) begin))

end NeuralReversi.Engine.Turn
