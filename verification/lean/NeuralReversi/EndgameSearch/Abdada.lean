module

@[expose] public section

namespace NeuralReversi.EndgameSearch.Abdada

/-- Each entry is the result of the depth, bound and selectivity check for one
    tracked ancestor, ordered from the root towards the current node. -/
def firstCut : Nat → List (Option Int) → Option (Nat × Int)
  | _, [] => none
  | idx, some score :: _ => some (idx, score)
  | idx, none :: rest => firstCut (idx + 1) rest

theorem firstEligible (idx : Nat) (misses : Nat) (score : Int) (rest : List (Option Int)) :
    firstCut idx (List.replicate misses none ++ some score :: rest) =
      some (idx + misses, score) := by
  induction misses generalizing idx with
  | zero => rfl
  | succ n ih =>
    simp only [List.replicate_succ, List.cons_append, firstCut, ih]
    rw [show idx + 1 + n = idx + (n + 1) by omega]

/-- The caller saves the previous length on a successful push. Untracked
    frames (including overflow at capacity) hold no mark. -/
structure Stack where
  len : Nat
  cutoff : Option (Nat × Int)
  deriving DecidableEq

def pop (s : Stack) (mark : Option Nat) : Stack × Option Int :=
  match mark with
  | none => (s, none)
  | some idx =>
    match s.cutoff with
    | some (target, score) =>
      if target = idx then (⟨idx, none⟩, some score)
      else (⟨idx, s.cutoff⟩, none)
    | none => (⟨idx, none⟩, none)

/-- Scores actually delivered while unwinding, in return order. -/
def unwind (s : Stack) : List (Option Nat) → Stack × List Int
  | [] => (s, [])
  | mark :: rest =>
    let (next, out) := pop s mark
    let (last, later) := unwind next rest
    (last, out.toList ++ later)

theorem emptyUnwind (len : Nat) (marks : List (Option Nat)) :
    (unwind ⟨len, none⟩ marks).2 = [] := by
  induction marks generalizing len with
  | nil => rfl
  | cons m ms ih => cases m <;> simp [unwind, pop, ih]

theorem popBelow (len target : Nat) (score : Int) (mark : Option Nat)
    (other : mark ≠ some target) :
    pop ⟨len, some (target, score)⟩ mark =
      (⟨mark.getD len, some (target, score)⟩, none) := by
  cases mark with
  | none => rfl
  | some idx =>
    have h : target ≠ idx := fun eq => other (congrArg some eq.symm)
    simp [pop, h]

/-- Arbitrarily many intervening frames, including untracked frames, can
    return. Exactly the selected frame gets the saved score, once. -/
theorem unwindToTarget (len target : Nat) (score : Int) (below above : List (Option Nat))
    (distinct : some target ∉ below) :
    (unwind ⟨len, some (target, score)⟩ (below ++ some target :: above)).2 = [score] := by
  induction below generalizing len with
  | nil => simp [unwind, pop, emptyUnwind]
  | cons m ms ih =>
    simp only [List.mem_cons, not_or] at distinct
    cases m with
    | none => simpa [unwind, pop] using ih len distinct.2
    | some idx =>
      have other : target ≠ idx := fun eq => distinct.1 (congrArg some eq)
      simpa [unwind, pop, other] using ih idx distinct.2

/-- Marks in this model are zero-based. The byte 255 therefore denotes 254. -/
def speculationMark : Nat := 254

def triggerSpeculation (s : Stack) : Stack :=
  { s with cutoff := s.cutoff.orElse fun _ => some (speculationMark, 0) }

def clearSpeculation (s : Stack) : Stack :=
  { s with cutoff := s.cutoff.filter (fun c => c.1 != speculationMark) }

def SpeculationUnwindContract : Prop :=
  (∀ len frames, (∀ i, some i ∈ frames → i < 32) →
    let result := unwind (triggerSpeculation ⟨len, none⟩) frames
    result.2 = [] ∧ result.1.cutoff = some (speculationMark, 0) ∧
      (clearSpeculation result.1).cutoff = none) ∧
  (∀ len target score, target < 32 →
    clearSpeculation (triggerSpeculation ⟨len, some (target, score)⟩) =
      ⟨len, some (target, score)⟩)

theorem speculationUnwindContract_proven : SpeculationUnwindContract := by
  constructor
  · intro len frames valid
    change (unwind ⟨len, some (speculationMark, 0)⟩ frames).2 = [] ∧ _
    induction frames generalizing len with
    | nil => exact ⟨rfl, rfl, rfl⟩
    | cons mark rest ih =>
      have other : mark ≠ some speculationMark := by
        rintro rfl
        exact (by decide : ¬ speculationMark < 32) (valid _ (by simp))
      simpa only [triggerSpeculation, Option.orElse, unwind, popBelow _ _ _ _ other,
        Option.toList, List.nil_append] using
        ih (mark.getD len) (fun i hi => valid i (List.mem_cons_of_mem _ hi))
  · intro len target score small
    have h : target ≠ speculationMark := by unfold speculationMark; omega
    simp [triggerSpeculation, clearSpeculation, h]

def publish (word : BitVec 64) := (word + 1) ||| 1
def retire (active : BitVec 64) := active + 1

/-- RootEpochState publishes an odd nonzero word and retires it to an even
    word, including u64 wraparound. -/
theorem epochEncoding (word : BitVec 64) :
    publish word ≠ 0 ∧ (publish word).setWidth 1 = 1 ∧
      (retire (publish word)).setWidth 1 = 0 := by
  have odd : (publish word).setWidth 1 = 1 := by
    rw [publish, BitVec.setWidth_or]
    exact BitVec.or_allOnes
  refine ⟨fun zero => ?_, odd, ?_⟩
  · simp [zero] at odd
  · rw [retire, BitVec.setWidth_add _ _ (by decide), odd]
    decide

/-- The only even disc score strictly inside a narrow PV aspiration window,
    in units of 1/256 of a disc (pvs.rs::unique_even_disc_score). -/
def speculationGuess (alpha beta : Int) : Option Int :=
  let guess := (beta - 1) / 512 * 512
  if beta - alpha ≤ 512 ∧ alpha < guess then some guess else none

theorem speculationWindow (alpha beta : Int) (narrow : beta - alpha ≤ 512) (k : Int) :
    speculationGuess alpha beta = some (512 * k) ↔ alpha < 512 * k ∧ 512 * k < beta := by
  simp only [speculationGuess, narrow, true_and]
  split <;> simp_all <;> omega

/-! In-flight table (`threading/in_flight.rs`). A slot word is a tag, whose
    low byte is zero, plus the number of threads searching the position. -/
namespace InFlight

def tagOf (hash : Nat) : Nat :=
  if hash / 256 = 0 then 256 else hash / 256 * 256

def bucketOf (hash : Nat) : Nat := hash % 16384

def tag (word : Nat) : Nat := word / 256 * 256
def count (word : Nat) : Nat := word % 256

inductive Outcome where
  | owned (way : Nat)
  | busy
  | untracked
  deriving DecidableEq, Repr

/-- `lookup_slot` prefers a way holding the tag to an empty way. -/
def hit (bucket : List Nat) (t : Nat) : Option Nat := bucket.findIdx? (tag · == t)
def vacant (bucket : List Nat) : Option Nat := bucket.findIdx? (· == 0)

def claimFresh (bucket : List Nat) (hash : Nat) : List Nat × Outcome :=
  match hit bucket (tagOf hash), vacant bucket with
  | some _, _ => (bucket, .busy)
  | none, some way => (bucket.set way (tagOf hash + 1), .owned way)
  | none, none => (bucket, .untracked)

def enter (bucket : List Nat) (hash : Nat) : List Nat × Outcome :=
  match hit bucket (tagOf hash), vacant bucket with
  | some way, _ =>
    let word := bucket.getD way 0
    if count word = 0 ∨ count word = 255 then (bucket, .untracked)
    else (bucket.set way (word + 1), .owned way)
  | none, some way => (bucket.set way (tagOf hash + 1), .owned way)
  | none, none => (bucket, .untracked)

def release (bucket : List Nat) (hash : Nat) : Outcome → List Nat
  | .owned way =>
    let word := bucket.getD way 0
    if tag word ≠ tagOf hash ∨ count word = 0 then bucket
    else bucket.set way (if count word = 1 then 0 else word - 1)
  | _ => bucket

def activeCount (bucket : List Nat) (hash : Nat) : Nat :=
  match hit bucket (tagOf hash) with
  | some way => count (bucket.getD way 0)
  | none => 0

/-- No tag equals the empty word, and a tag plus a count below 256 keeps
    both readable. -/
theorem packed (hash guards : Nat) (small : guards < 256) :
    tagOf hash ≠ 0 ∧ tag (tagOf hash + guards) = tagOf hash ∧
      count (tagOf hash + guards) = guards := by
  unfold tagOf tag count
  split <;> omega

/-- Words one slot takes for one tag, with the number of live guards. A
    fresh claim needs an empty slot, a join needs a live unsaturated count,
    and the last release empties the slot. -/
inductive Reachable (t : Nat) : Nat → Nat → Prop
  | empty : Reachable t 0 0
  | fresh (before : Reachable t 0 0) : Reachable t (t + 1) 1
  | join (before : Reachable t word guards) (live : count word ≠ 0)
      (room : count word ≠ 255) : Reachable t (word + 1) (guards + 1)
  | leave (before : Reachable t word (guards + 1)) :
      Reachable t (if count word = 1 then 0 else word - 1) guards

/-- The slot is empty exactly when no guard is live, and otherwise holds the
    tag plus the number of live guards, which never exceeds 255. -/
theorem slotCounts (hash word guards : Nat) (reachable : Reachable (tagOf hash) word guards) :
    (word = 0 ∧ guards = 0) ∨
      (word = tagOf hash + guards ∧ 1 ≤ guards ∧ guards ≤ 255) := by
  induction reachable with
  | empty => exact .inl ⟨rfl, rfl⟩
  | fresh _ _ => exact .inr ⟨rfl, by omega, by omega⟩
  | @join word guards _ live room ih =>
    rcases ih with ⟨rfl, _⟩ | ⟨rfl, low, high⟩
    · simp [count] at live
    · have shape := (packed hash guards (by omega)).2.2
      exact .inr ⟨by omega, by omega, by omega⟩
  | @leave word guards _ ih =>
    rcases ih with ⟨_, none⟩ | ⟨rfl, _, high⟩
    · omega
    · have shape := (packed hash (guards + 1) (by omega)).2.2
      by_cases last : guards = 0
      · subst last
        exact .inl ⟨by simp [shape], rfl⟩
      · have more : count (tagOf hash + (guards + 1)) ≠ 1 := by omega
        exact .inr ⟨by split <;> omega, by omega, by omega⟩

end InFlight

namespace RootMask

/-- Scan the unread portion of the helper's root list. The classified prefix
    consists of excluded rows followed by `active`. On exclusion Rust swaps
    the current row with the first active row. That row moves to the end of
    the active block; an empty block makes the swap a no-op. -/
def scan (allowed : α → Bool) (active : List α) : List α → List α × List α
  | [] => ([], active)
  | row :: rest =>
    if allowed row then scan allowed (active ++ [row]) rest
    else
      let rotated := match active with
        | [] => []
        | first :: tail => tail ++ [first]
      let (excluded, kept) := scan allowed rotated rest
      (row :: excluded, kept)

private theorem scan_partition (allowed : α → Bool) (active unread : List α) :
    (scan allowed active unread).1 = unread.filter (fun row => !allowed row) ∧
    (scan allowed active unread).2.Perm (active ++ unread.filter allowed) := by
  induction unread generalizing active with
  | nil => simp [scan]
  | cons row rest ih =>
    cases keep : allowed row with
    | true =>
      simpa [scan, keep, List.filter_cons, List.append_assoc] using ih (active ++ [row])
    | false =>
      cases active with
      | nil => simpa [scan, keep, List.filter_cons] using ih []
      | cons first tail =>
        obtain ⟨front, back⟩ := ih (tail ++ [first])
        have rotated : (tail ++ [first]).Perm (first :: tail) := List.perm_append_comm
        exact ⟨by simp [scan, keep, front],
          by simpa [scan, keep, List.filter_cons] using
            back.trans (rotated.append_right _)⟩

/-- The main thread publishes the mask of its remaining root squares. For
    any helper ordering of the same distinct legal squares and any Multi-PV
    split, the helper excludes exactly the fixed lines and retains each
    eligible move once. The length of the excluded block is thus pv_idx. -/
def Contract : Prop :=
  ∀ {α : Type} [DecidableEq α] (fixed remaining helper : List α),
    (fixed ++ remaining).Nodup → helper.Perm (fixed ++ remaining) →
    let allowed := fun row => decide (row ∈ remaining)
    let prepared := scan allowed [] helper
    prepared.1.Perm fixed ∧ prepared.2.Perm remaining

theorem contract_proven : Contract := by
  intro α _ fixed remaining helper distinct same
  let allowed := fun row => decide (row ∈ remaining)
  have outside (row) (h : row ∈ fixed) : row ∉ remaining :=
    fun inside => (List.nodup_append.mp distinct).2.2 row h row inside rfl
  have dropFixed : fixed.filter allowed = [] := List.filter_eq_nil_iff.mpr
    (fun row h => by simpa [allowed] using outside row h)
  have keepRemaining : remaining.filter allowed = remaining := List.filter_eq_self.mpr
    (fun row h => by simp [allowed, h])
  have keepFixed : fixed.filter (fun row => !allowed row) = fixed := List.filter_eq_self.mpr
    (fun row h => by simp [allowed, outside row h])
  have dropRemaining : remaining.filter (fun row => !allowed row) = [] := List.filter_eq_nil_iff.mpr
    (fun row h => by simp [allowed, h])
  obtain ⟨front, back⟩ := scan_partition allowed [] helper
  change (scan allowed [] helper).1.Perm fixed ∧ (scan allowed [] helper).2.Perm remaining
  rw [front]
  constructor
  · simpa only [List.filter_append, keepFixed, dropRemaining, List.append_nil] using
      same.filter (fun row => !allowed row)
  · simp only [List.nil_append] at back
    exact back.trans (by simpa only [List.filter_append, dropFixed, keepRemaining,
      List.nil_append] using same.filter allowed)

end RootMask

def Contract : Prop :=
  (∀ idx misses score rest, firstCut idx (List.replicate misses none ++ some score :: rest) =
    some (idx + misses, score)) ∧
  (∀ len target score below above, some target ∉ below →
    (unwind ⟨len, some (target, score)⟩ (below ++ some target :: above)).2 = [score]) ∧
  (∀ word, publish word ≠ 0 ∧ (publish word).setWidth 1 = 1 ∧
    (retire (publish word)).setWidth 1 = 0) ∧
  (∀ alpha beta, beta - alpha ≤ 512 → ∀ k, speculationGuess alpha beta = some (512 * k) ↔
    alpha < 512 * k ∧ 512 * k < beta) ∧
  (∀ hash guards, guards < 256 → InFlight.tagOf hash ≠ 0 ∧
    InFlight.tag (InFlight.tagOf hash + guards) = InFlight.tagOf hash ∧
    InFlight.count (InFlight.tagOf hash + guards) = guards) ∧
  (∀ hash word guards, InFlight.Reachable (InFlight.tagOf hash) word guards →
    (word = 0 ∧ guards = 0) ∨
      (word = InFlight.tagOf hash + guards ∧ 1 ≤ guards ∧ guards ≤ 255))

theorem contract_proven : Contract :=
  ⟨firstEligible, unwindToTarget, epochEncoding, speculationWindow, InFlight.packed,
    InFlight.slotCounts⟩

end NeuralReversi.EndgameSearch.Abdada
