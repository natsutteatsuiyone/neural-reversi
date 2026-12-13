module
public import NeuralReversi.MidgameProbCutModel
public import NeuralReversi.EndgameProbCut

@[expose] public section

namespace NeuralReversi.MidgameProbCut

open Aspiration (SoundResult Window)
open PvsMoveLoop (scoreInf scoreMax)

def DepthContract : Prop :=
  ∀ depth, depth < 2 ^ 32 →
    shallowDepth depth < 2 ^ 32 ∧
    shallowDepth depth % 2 = 0 ∧
    (0 < depth → shallowDepth depth < depth) ∧
    (shallowDepth depth = 0 ↔ depth < 6)

theorem depthContract_proven : DepthContract := by
  intro depth small
  unfold shallowDepth
  refine ⟨by omega, by omega, fun pos => by omega, ?_⟩
  constructor <;> omega

inductive Reached : Bool → Nat → Nat → Prop where
  | root : ply + depth ≤ 60 → Reached true ply depth
  | pass : Reached root ply depth → Reached root ply depth
  | reduce : Reached root ply depth → next ≤ depth → Reached root ply next
  | place : Reached root ply depth → next < depth → Reached false (ply + 1) next
  | verify : Reached false ply depth → 4 ≤ depth → Reached false ply (shallowDepth depth)

def ReachContract : Prop :=
  ∀ root ply depth, Reached root ply depth →
    ply + depth ≤ 60 ∧ (root = false → 0 < ply) ∧
    (root = false → 4 ≤ depth → ply < 60 ∧ depth < 60)

theorem reachContract_proven : ReachContract := by
  intro root ply depth reached
  have bounds : ply + depth ≤ 60 ∧ (root = false → 0 < ply) := by
    induction reached with
    | root h => exact ⟨h, by simp⟩
    | pass _ ih => exact ih
    | reduce _ smaller ih => exact ⟨by have := ih.1; omega, ih.2⟩
    | place _ smaller ih => exact ⟨by have := ih.1; omega, by omega⟩
    | @verify ply depth _ deep ih =>
      have reduction := (depthContract_proven depth (by have := ih.1; omega)).2.2.1 (by omega)
      exact ⟨by have := ih.1; omega, ih.2⟩
  exact ⟨bounds.1, bounds.2, fun nonroot gate => by have := bounds.2 nonroot; have := bounds.1; omega⟩

def boardPly (board : PvsBoardTree.Position) : Nat :=
  60 - (Board.emptyCount board.val).toNat

def BoardPlyContract : Prop :=
  ∀ (mc : Bitboard.Moves.X86Config) (fc : Flip.Dispatch.X86Config)
    (board : PvsBoardTree.Position) (move : PvsBoardTree.GeneratedSquare mc board.val),
    (Board.emptyCount board.val).toNat ≤ 60 →
    boardPly (PvsBoardTree.pass board) = boardPly board ∧
    boardPly (PvsBoardTree.play mc fc board move).val = boardPly board + 1 ∧
    ∀ requested, Reached true (boardPly board) (min (max 1 requested) (Board.emptyCount board.val).toNat)

theorem boardPlyContract_proven : BoardPlyContract := by
  intro mc fc board move fits
  have accepted := (Board.precomputedMoveContract_proven mc fc true true
    board.val move.val board.property move.property).1
  have consumes := (Board.checkedPlacementProgress_proven true _ _ _ _ board.property accepted).2
  change (Board.emptyCount (PvsBoardTree.play mc fc board move).val.val).toNat + 1 =
    (Board.emptyCount board.val).toNat at consumes
  refine ⟨?_, ?_, fun requested => .root ?_⟩
  · change 60 - (Board.emptyCount (Board.switchPlayers board.val)).toNat = boardPly board
    rw [Board.switchPlayers_emptyCount]
    rfl
  · unfold boardPly
    omega
  · unfold boardPly
    omega

def ThresholdContract : Prop :=
  ∀ (beta verification screen : Int), -scoreInf < beta → beta ≤ scoreInf →
    0 ≤ verification →
    let built := thresholds beta verification screen
    built.verification = min scoreMax (beta + verification) ∧
    built.screen = EndgameProbCut.clamp (-scoreMax) scoreMax (beta + screen) ∧
    (-scoreMax ≤ built.screen ∧ built.screen ≤ scoreMax) ∧
    (built.verification < scoreMax →
      beta ≤ built.verification ∧ Window (built.verification - 1) built.verification) ∧
    (-scoreMax ≤ beta → screen ≤ verification → built.screen ≤ built.verification)

theorem thresholdContract_proven : ThresholdContract := by
  exact EndgameProbCut.thresholdContract_proven

open EndgameProbCut (fastScreenFloor roundedUnits)

def FastScreenContract : Prop :=
  ∀ (cutNode : Bool) (beta verification screenUnits : Int),
    0 ≤ verification →
    fastScreenOffset cutNode * EndgameTiming.quantum ≤ screenUnits →
    let floor := fastScreenFloor beta (fastScreenOffset cutNode)
    let window := thresholds beta verification (roundedUnits false screenUnits)
    floor ≤ window.screen ∧
    (∀ evaluation, -scoreMax ≤ evaluation → evaluation < floor → evaluation < window.verification)

set_option exponentiation.threshold 4096 in
theorem fastScreenContract_proven : FastScreenContract := by
  intro cutNode beta verification screenUnits nonneg lower floor window
  let q : Int := EndgameTiming.quantum
  have exactOffset : roundedUnits false (fastScreenOffset cutNode * q) = fastScreenOffset cutNode := by
    change EndgameProbCut.satI32 (fastScreenOffset cutNode * q / q) = fastScreenOffset cutNode
    rw [Int.mul_ediv_cancel _ (show q ≠ 0 by decide)]
    cases cutNode <;> decide
  constructor
  · have ordered := EndgameProbCut.fastScreenContract_proven.1 _ _ lower
    rw [exactOffset] at ordered
    exact EndgameProbCut.fastScreenContract_proven.2.1 _ _ _ _ ordered
  · intro evaluation bounded rejected
    have offset : fastScreenOffset cutNode ≤ 0 := by cases cutNode <;> decide
    dsimp [floor, window, fastScreenFloor, thresholds, EndgameProbCut.thresholds,
      EndgameProbCut.satI32, EndgameProbCut.clamp, scoreMax] at bounded rejected ⊢
    omega

structure Call where
  depth : Nat
  alpha : Int
  beta : Int
  selectivity : Nat
  cutNode : Bool
  deriving DecidableEq

inductive Plan where
  | skip
  | evalOnly (threshold : Int)
  | verify (call : Call)
  deriving DecidableEq

def plan (pv : Bool) (depth selectivity : Nat) (ttFailLow : Bool) (evaluation : Int)
    (threshold : EndgameProbCut.Thresholds) : Plan :=
  if pv = true ∨ depth < 4 ∨ selectivity = 5 ∨ ttFailLow = true then .skip
  else if scoreMax ≤ threshold.verification then .skip
  else if shallowDepth depth = 0 then .evalOnly threshold.verification
  else if evaluation < threshold.screen then .skip
  else .verify ⟨shallowDepth depth, threshold.verification - 1, threshold.verification, 5, true⟩

structure Outcome where
  call : Option Call
  selectivity : Nat
  cutoff : Option Int
  deriving DecidableEq

def run (selectivity : Nat) (beta evaluation : Int) (verify : Call → Int) : Plan → Outcome
  | .skip => ⟨none, selectivity, none⟩
  | .evalOnly threshold => ⟨none, selectivity, if threshold ≤ evaluation then some beta else none⟩
  | .verify call => ⟨some call, selectivity, if call.beta ≤ verify call then some beta else none⟩

def CallContract : Prop :=
  ∀ (pv : Bool) (depth selectivity : Nat) (ttFailLow : Bool)
    (beta evaluation verification screen : Int) (verify : Call → Int),
    depth < 2 ^ 32 → -scoreInf < beta → beta ≤ scoreInf → 0 ≤ verification →
    let threshold := thresholds beta verification screen
    let expected := plan pv depth selectivity ttFailLow evaluation threshold
    let result := run selectivity beta evaluation verify expected
    result.selectivity = selectivity ∧
    (∀ call, result.call = some call →
      ttFailLow = false ∧
      call.depth = shallowDepth depth ∧ 0 < call.depth ∧ call.depth < depth ∧
      call.beta = call.alpha + 1 ∧ Window call.alpha call.beta ∧
      call.selectivity = 5 ∧ call.cutNode = true ∧
      ∀ d, plan false d call.selectivity false evaluation threshold = .skip)

theorem callContract_proven : CallContract := by
  intro pv depth selectivity ttFailLow beta evaluation verification screen verify small low high nonneg
    threshold expected result
  dsimp only [result, expected, plan]
  split
  · simp [run]
  · split
    · simp [run]
    · split
      · simp [run]
      · split
        · simp [run]
        · rename_i eligible fits nonzero screened
          refine ⟨rfl, ?_⟩
          intro call actual
          simp only [run, Option.some.injEq] at actual
          subst call
          have depthProps := depthContract_proven depth small
          have notFailLow : ttFailLow = false := by cases ttFailLow <;> simp_all
          have posDepth : 0 < depth := by
            have : 4 ≤ depth := Nat.le_of_not_lt fun short => eligible (.inr (.inl short))
            omega
          have lessDepth := depthProps.2.2.1 posDepth
          have posShallow : 0 < shallowDepth depth := Nat.pos_of_ne_zero nonzero
          have window := (thresholdContract_proven beta verification screen low high nonneg).2.2.2.1
            (by dsimp only [threshold] at fits; omega)
          refine ⟨notFailLow, rfl, posShallow, lessDepth, ?_, window.2, rfl, rfl, ?_⟩
          · dsimp only
            omega
          · intro d
            simp

def CutContract : Prop :=
  ∀ (pv : Bool) (depth selectivity : Nat) (ttFailLow : Bool)
    (beta evaluation verification screen returned : Int) (verify : Call → Int) (shallow : Int),
    -scoreInf < beta → beta ≤ scoreInf → 0 ≤ verification →
    (∀ call, Window call.alpha call.beta → SoundResult shallow call.alpha call.beta (verify call)) →
    let threshold := thresholds beta verification screen
    let expected := plan pv depth selectivity ttFailLow evaluation threshold
    let result := run selectivity beta evaluation verify expected
    let observed := if shallowDepth depth = 0 then evaluation else shallow
    (result.cutoff = some returned ↔
      pv = false ∧ 4 ≤ depth ∧ selectivity ≠ 5 ∧ ttFailLow = false ∧
      threshold.verification < scoreMax ∧
      (shallowDepth depth = 0 ∨ threshold.screen ≤ evaluation) ∧
      threshold.verification ≤ observed ∧ returned = beta) ∧
    (∀ full, result.cutoff = some returned →
      observed - verification ≤ full →
      returned ≤ full)

theorem cutContract_proven : CutContract := by
  intro pv depth selectivity ttFailLow beta evaluation verification screen returned verify shallow
    low high nonneg sound threshold expected result observed
  have built := thresholdContract_proven beta verification screen low high nonneg
  have decision : result.cutoff = some returned ↔
      pv = false ∧ 4 ≤ depth ∧ selectivity ≠ 5 ∧ ttFailLow = false ∧
      threshold.verification < scoreMax ∧
      (shallowDepth depth = 0 ∨ threshold.screen ≤ evaluation) ∧
      threshold.verification ≤ observed ∧ returned = beta := by
    by_cases eligible : pv = true ∨ depth < 4 ∨ selectivity = 5 ∨ ttFailLow = true
    · have excluded : ¬ (pv = false ∧ 4 ≤ depth ∧ selectivity ≠ 5 ∧ ttFailLow = false) := by
        rcases eligible with isPV | short | exactLevel | failLow <;> simp_all <;> omega
      simp only [result, expected, plan, ite_eq_left eligible, run, reduceCtorEq]
      exact (iff_false_intro fun h => excluded ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1⟩).symm
    · have groups : pv = false ∧ 4 ≤ depth ∧ selectivity ≠ 5 ∧ ttFailLow = false := by
        cases pv <;> cases ttFailLow <;> simp_all <;> omega
      dsimp only [result, expected, plan]
      rw [ite_eq_right eligible]
      by_cases capped : scoreMax ≤ threshold.verification
      · simp only [ite_eq_left capped, run, reduceCtorEq]
        apply (iff_false_intro ?_).symm
        rintro ⟨_, _, _, _, uncapped, _⟩
        exact Int.not_le_of_gt uncapped capped
      · have covers : threshold.verification < scoreMax := by omega
        rw [ite_eq_right capped]
        by_cases staticOnly : shallowDepth depth = 0
        · rw [ite_eq_left staticOnly]
          simp [run, observed, staticOnly, groups.1, groups.2.1, groups.2.2.1, groups.2.2.2, covers, eq_comm]
        · rw [ite_eq_right staticOnly]
          by_cases missed : evaluation < threshold.screen
          · simp only [ite_eq_left missed, run, reduceCtorEq]
            apply (iff_false_intro ?_).symm
            rintro ⟨_, _, _, _, _, gate, _⟩
            rcases gate with zero | passed
            · exact staticOnly zero
            · exact Int.not_lt_of_ge passed missed
          · have passed : threshold.screen ≤ evaluation := by omega
            rw [ite_eq_right missed]
            have searched :
                let call : Call := ⟨shallowDepth depth, threshold.verification - 1,
                  threshold.verification, 5, true⟩
                threshold.verification ≤ verify call ↔ threshold.verification ≤ shallow := by
              intro call
              have obs := sound call (built.2.2.2.1 covers).2
              exact ShallowSearch.reachesThreshold _ _ _ obs
            simp [run, observed, staticOnly, searched, groups.1, groups.2.1, groups.2.2.1, groups.2.2.2,
              covers, passed, eq_comm]
  exact ⟨decision, fun full pass margin => by
    obtain ⟨_, _, _, _, available, _, reached, equal⟩ := decision.mp pass
    have eqVerif : threshold.verification = min scoreMax (beta + verification) := built.1
    omega⟩

example :
    plan false 4 0 false 0 ⟨0, -100⟩ = .evalOnly 0 ∧
    plan false 5 0 false 0 ⟨0, -100⟩ = .evalOnly 0 ∧
    plan false 6 0 false 0 ⟨0, -100⟩ = .verify ⟨2, -1, 0, 5, true⟩ ∧
    plan false 12 0 false 0 ⟨0, -100⟩ = .verify ⟨4, -1, 0, 5, true⟩ ∧
    plan false 6 5 false 0 ⟨0, -100⟩ = .skip ∧
    plan false 6 0 true 0 ⟨0, -100⟩ = .skip ∧
    plan false 6 0 false 0 ⟨16384, -100⟩ = .skip := by decide

end NeuralReversi.MidgameProbCut
