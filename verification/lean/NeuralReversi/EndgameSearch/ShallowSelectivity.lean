module

@[expose] public section

/-! Selectivity of endgame TT entries at and below the null-window leaf depth.

Models every non-test write of an endgame TT entry in reversi-core and the
`mark_selective_event` calls that make `endgame::pvs::search` keep `ctx.selectivity`
instead of `Selectivity::None`. An endgame entry is stored at
`depth == empties` of its board, so a read in the subtree of a node at
`depth` sees entries of depth at most `depth`. The history keeps every entry
ever written, so reads may observe any past write. -/

namespace NeuralReversi.EndgameSearch.ShallowSelectivity

/-- `Selectivity::None`. -/
def exact : Nat := 5
/-- `endgame::DEPTH_TO_NWS`. -/
def depthToNws : Nat := 12
/-- `endgame::probcut::MIN_PROBCUT_DEPTH`. -/
def minProbcutDepth : Nat := depthToNws + 1
/-- `endgame::pvs::MIN_ETC_DEPTH`. -/
def minEtcDepth : Nat := depthToNws + 2
/-- `ancestors::ANCESTOR_MIN_DEPTH`. -/
def ancestorMinDepth : Nat := 16
/-- `endgame::MAX_NWS_EMPTIES`, the deepest leaf depth of a wide exact search. -/
def maxNwsEmpties : Nat := depthToNws + 3

structure Entry where
  depth : Nat
  sel : Nat
  endgame : Bool
deriving DecidableEq

abbrev History := List Entry

/-- `Selectivity::is_enabled`. -/
def enabled (sel : Nat) : Bool := sel != exact

/-- `endgame::probcut::result_selectivity`. -/
def resultSel (pv : Bool) (depth sel : Nat) : Nat :=
  if !pv && decide (depth < minProbcutDepth) then exact else sel

/-- Selectivity stored at the end of `endgame::pvs::search`. -/
def nodeStoreSel (pv : Bool) (depth sel : Nat) (events lowerExactCutoff : Bool) : Nat :=
  if enabled sel then
    if !events then exact
    else if lowerExactCutoff then exact
    else resultSel pv depth sel
  else resultSel pv depth sel

/-- `ctx.abdada.leaf_depth`: `leaf_depth()` is at most `DEPTH_TO_NWS`, and
`search_root_with_leaf` widens it up to `MAX_NWS_EMPTIES` only for an exact search. -/
def LeafConfig (leaf sel : Nat) : Prop :=
  leaf ≤ depthToNws ∨ (leaf ≤ maxNwsEmpties ∧ sel = exact)

/-- A `mark_selective_event` call in the subtree of a node at `depth`, searched
at selectivity `sel`. -/
inductive Mark (h : History) (sel depth : Nat) : Prop
  /-- A TT cut on a non-exact endgame entry: the node's own entry (NonPV hit,
  `parent_tt_cutoff`, exact PV hit), a child entry (`wait_leaf_slow`, deferred
  moves, pre-leaf deferred hits) or `evaluate_shallow`. Each read checks
  `is_endgame` and `selectivity >= ctx.selectivity`. -/
  | ttHit (e : Entry) (mem : e ∈ h) (endgame : e.endgame = true) (inTree : e.depth ≤ depth)
      (eligible : sel ≤ e.sel) (selective : e.sel ≠ exact)
  /-- A ProbCut cut (`endgame::pvs::search` or `search_pre_leaf`). -/
  | probcut (k : Nat) (inTree : k ≤ depth) (deep : minProbcutDepth ≤ k) (on : enabled sel = true)
  /-- An endgame enhanced transposition cutoff or its hints. -/
  | etc (k : Nat) (inTree : k ≤ depth) (deep : minEtcDepth ≤ k)
  /-- `exit_early` at the ancestor an unwind returns to. -/
  | ancestor (k : Nat) (inTree : k ≤ depth) (deep : ancestorMinDepth ≤ k)

/-- Every non-test write of a TT entry. -/
inductive Write (h : History) : Entry → Prop
  /-- Midgame stores (`is_endgame == false`). -/
  | midgame (depth sel : Nat) (bounded : sel ≤ exact) : Write h ⟨depth, sel, false⟩
  /-- The final store of `endgame::pvs::search`, PV, NonPV and root.
  `events` is `ctx.selective_events != events_before`. -/
  | node (pv : Bool) (depth sel : Nat) (events lowerExactCutoff : Bool) (bounded : sel ≤ exact)
      (marked : events = true → Mark h sel depth) :
      Write h ⟨depth, nodeStoreSel pv depth sel events lowerExactCutoff, true⟩
  /-- ProbCut stores in `endgame::pvs::search` and `search_pre_leaf`. -/
  | probcut (depth sel : Nat) (deep : minProbcutDepth ≤ depth) (bounded : sel ≤ exact) :
      Write h ⟨depth, sel, true⟩
  /-- Endgame ETC stores: a child's or the minimum child selectivity. -/
  | etc (depth sel : Nat) (deep : minEtcDepth ≤ depth) (bounded : sel ≤ exact) :
      Write h ⟨depth, sel, true⟩
  /-- `search_pre_leaf`: the endgame-cache cutoff (`EndGameCaches::SELECTIVITY`)
  and the final store. -/
  | preLeaf (depth : Nat) : Write h ⟨depth, exact, true⟩
  /-- `store_boundary_tt` from `evaluate_shallow` / `evaluate_shallow_leaf` at the leaf depth. -/
  | boundary (depth sel : Nat) (leaf : LeafConfig depth sel) (bounded : sel ≤ exact) :
      Write h ⟨depth, resultSel false depth sel, true⟩

inductive Reachable : History → Prop
  | nil : Reachable []
  | step {h : History} {e : Entry} : Reachable h → Write h e → Reachable (h ++ [e])

/-- Endgame entries at or below `DEPTH_TO_NWS` are exact. -/
def ShallowExact (h : History) : Prop :=
  ∀ e ∈ h, e.endgame = true → e.depth ≤ depthToNws → e.sel = exact

def Bounded (h : History) : Prop := ∀ e ∈ h, e.sel ≤ exact

theorem no_mark_below_probcut {h : History} {sel depth : Nat} (inv : ShallowExact h)
    (shallow : depth ≤ depthToNws) : ¬Mark h sel depth := by
  intro m
  cases m with
  | ttHit e mem endgame inTree _ selective =>
    exact selective (inv e mem endgame (Nat.le_trans inTree shallow))
  | probcut k inTree deep _ => simp [minProbcutDepth] at deep; omega
  | etc k inTree deep => simp [minEtcDepth] at deep; omega
  | ancestor k inTree deep => simp [ancestorMinDepth, depthToNws] at deep shallow; omega

theorem write_bounded {h : History} {e : Entry} (w : Write h e) : e.sel ≤ exact := by
  cases w with
  | midgame _ _ bounded => exact bounded
  | node pv depth sel events cut bounded _ =>
    simp only [nodeStoreSel, resultSel]
    split <;> (try split) <;> (try split) <;> (try split) <;> simp_all [exact]
  | probcut _ _ _ bounded => exact bounded
  | etc _ _ _ bounded => exact bounded
  | preLeaf _ => exact Nat.le_refl _
  | boundary depth sel _ bounded =>
    simp only [resultSel]; split <;> simp_all [exact]

theorem write_shallowExact {h : History} {e : Entry} (inv : ShallowExact h) (w : Write h e)
    (endgame : e.endgame = true) (shallow : e.depth ≤ depthToNws) : e.sel = exact := by
  cases w with
  | midgame _ _ _ => simp at endgame
  | node pv depth sel events cut _ marked =>
    have quiet : events = false := by
      cases events with
      | false => rfl
      | true => exact absurd (marked rfl) (no_mark_below_probcut inv shallow)
    subst quiet
    have below : depth < minProbcutDepth := by simp [minProbcutDepth]; exact Nat.lt_succ_of_le shallow
    simp only [nodeStoreSel, resultSel]
    cases pv <;> by_cases on : enabled sel = true <;> simp_all [enabled]
  | probcut depth _ deep _ => simp [minProbcutDepth] at deep; simp at shallow; omega
  | etc depth _ deep _ => simp [minEtcDepth] at deep; simp at shallow; omega
  | preLeaf _ => rfl
  | boundary depth sel _ _ =>
    have below : depth < minProbcutDepth := by
      simp [minProbcutDepth]; exact Nat.lt_succ_of_le shallow
    simp [resultSel, below]

theorem reachable_invariants {h : History} (r : Reachable h) : ShallowExact h ∧ Bounded h := by
  induction r with
  | nil => exact ⟨by simp [ShallowExact], by simp [Bounded]⟩
  | @step h e _ w ih =>
    obtain ⟨inv, bnd⟩ := ih
    refine ⟨?_, ?_⟩
    · intro x mem endgame shallow
      rcases List.mem_append.mp mem with old | new
      · exact inv x old endgame shallow
      · rw [List.mem_singleton.mp new] at endgame shallow ⊢
        exact write_shallowExact inv w endgame shallow
    · intro x mem
      rcases List.mem_append.mp mem with old | new
      · exact bnd x old
      · rw [List.mem_singleton.mp new]; exact write_bounded w

/-- No reachable TT holds a selective endgame entry at 12 empties, the
precondition of both review findings. -/
theorem no_selective_entry_at_depth_to_nws {h : History} (r : Reachable h) (sel : Nat)
    (selective : sel ≠ exact) : ⟨depthToNws, sel, true⟩ ∉ h := by
  intro mem
  exact selective ((reachable_invariants r).1 _ mem rfl (Nat.le_refl _))

/-- Finding 2: every TT entry that `evaluate_shallow_leaf` can cut on is exact,
so the missing `mark_selective_event` would never fire. -/
theorem leaf_hit_is_exact {h : History} (r : Reachable h) {leaf sel : Nat}
    (config : LeafConfig leaf sel) (e : Entry) (mem : e ∈ h) (endgame : e.endgame = true)
    (atLeaf : e.depth = leaf) (eligible : sel ≤ e.sel) : e.sel = exact := by
  obtain ⟨inv, bnd⟩ := reachable_invariants r
  rcases config with shallow | ⟨wide, exactSel⟩
  · exact inv e mem endgame (atLeaf ▸ shallow)
  · subst exactSel; exact Nat.le_antisymm (bnd e mem) eligible

/-- The marks `evaluate_shallow_leaf` would add with the proposed fix. -/
def leafHitMarks (e : Entry) : Nat := if e.sel ≠ exact then 1 else 0

theorem leaf_hit_fix_adds_no_marks {h : History} (r : Reachable h) {leaf sel : Nat}
    (config : LeafConfig leaf sel) (e : Entry) (mem : e ∈ h) (endgame : e.endgame = true)
    (atLeaf : e.depth = leaf) (eligible : sel ≤ e.sel) : leafHitMarks e = 0 := by
  simp [leafHitMarks, leaf_hit_is_exact r config e mem endgame atLeaf eligible]

/-- No mark can occur below a pre-leaf node (`search_pre_leaf` only runs when
`frame.depth = leaf + 1 < MIN_ETC_DEPTH`): in its children at `leaf` empties
and their null-window solves. -/
theorem no_mark_under_pre_leaf {h : History} (r : Reachable h) {leaf sel : Nat}
    (config : LeafConfig leaf sel) (belowEtc : leaf + 1 < minEtcDepth) : ¬Mark h sel leaf := by
  obtain ⟨inv, bnd⟩ := reachable_invariants r
  rcases config with shallow | ⟨_, exactSel⟩
  · exact no_mark_below_probcut inv shallow
  · subst exactSel
    intro m
    cases m with
    | ttHit e mem _ _ eligible selective => exact selective (Nat.le_antisymm (bnd e mem) eligible)
    | probcut _ _ _ on => simp [enabled] at on
    | etc k inTree deep => omega
    | ancestor k inTree deep => simp [ancestorMinDepth, minEtcDepth, depthToNws] at deep belowEtc; omega

/-- Finding 1's proposed fix: keep `ctx.selectivity` when a child marked an event. -/
def preLeafFixedSel (sel : Nat) (events : Bool) : Nat := if events then sel else exact

/-- Finding 1: the proposed fix stores the same selectivity as the current code. -/
theorem pre_leaf_fix_is_noop {h : History} (r : Reachable h) {leaf sel : Nat}
    (config : LeafConfig leaf sel) (belowEtc : leaf + 1 < minEtcDepth)
    (events : Bool) (marked : events = true → Mark h sel leaf) :
    preLeafFixedSel sel events = exact := by
  cases events with
  | false => rfl
  | true => exact absurd (marked rfl) (no_mark_under_pre_leaf r config belowEtc)

/-! Mutant: a PV node that keeps `ctx.selectivity` without the event check
publishes a selective entry at 12 empties, and both findings become real. -/

inductive MutantWrite (h : History) : Entry → Prop
  | base {e : Entry} : Write h e → MutantWrite h e
  | pvUnchecked (depth sel : Nat) (bounded : sel ≤ exact) :
      MutantWrite h ⟨depth, resultSel true depth sel, true⟩

inductive MutantReachable : History → Prop
  | nil : MutantReachable []
  | step {h : History} {e : Entry} : MutantReachable h → MutantWrite h e →
      MutantReachable (h ++ [e])

def level2 : Nat := 2

theorem mutant_breaks_pre_leaf :
    ∃ h, MutantReachable h ∧ Mark h level2 depthToNws ∧
      preLeafFixedSel level2 true ≠ exact := by
  refine ⟨[] ++ [⟨depthToNws, level2, true⟩], ?_, ?_, ?_⟩
  · exact MutantReachable.step MutantReachable.nil
      (MutantWrite.pvUnchecked depthToNws level2 (by decide))
  · exact Mark.ttHit ⟨depthToNws, level2, true⟩ (by simp) rfl (Nat.le_refl _)
      (Nat.le_refl _) (by decide)
  · decide

end NeuralReversi.EndgameSearch.ShallowSelectivity
