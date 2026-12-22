module
public import NeuralReversi.Solve2.Control
public import NeuralReversi.Bitboard.CornerProperties
public import NeuralReversi.Board.Move.Model
public import NeuralReversi.Board.MovesModel
public import NeuralReversi.MidgameAspiration.Model

@[expose] public section

namespace NeuralReversi.LateMoveReduction

structure Node where
  depth : Nat
  moveCount : Nat
  moves : Nat
  /-- Set for nodes of `endgame::pvs`, which has no reductions. -/
  endgame : Bool
  pv : Bool
  selective : Bool
  hasTtMove : Bool

def eligibleMove (n : Node) : Bool :=
  let minMove := if n.hasTtMove then 3 else 2
  minMove ≤ n.moveCount && minMove < n.moves

def disabled (n : Node) : Bool :=
  n.endgame || n.pv || !n.selective || n.depth < 4 || !eligibleMove n

def maxReduction (depth : Nat) : Nat :=
  depth - 1

def reduction (n : Node) (proposed : Int) : Nat :=
  if disabled n then 0 else
    min proposed.toNat (maxReduction n.depth)

abbrev Search := Nat → Int → Int → Bool → Int

def scout (search : Search) (depth r : Nat) (alpha : Int) (cut : Bool) : Int :=
  -search (depth - 1 - r) (-(alpha + 1)) (-alpha) (decide (0 < r) || !cut)

def searchMove (search : Search) (depth r : Nat) (alpha : Int) (cut : Bool) : Int :=
  let first := scout search depth r alpha cut
  if 0 < r ∧ alpha < first then
    -search (depth - 1) (-(alpha + 1)) (-alpha) (!cut)
  else first

def Contract : Prop :=
  ∀ (n : Node) (proposed : Int), 0 < n.depth →
    let r := reduction n proposed
    let child := n.depth - 1 - r
    (n.depth < 2^32 → maxReduction n.depth < 2^32) ∧
    (disabled n = true → r = 0) ∧
    r ≤ n.depth - 1 ∧ child + r + 1 = n.depth ∧ child < n.depth ∧
    ∀ (search : Search) (alpha : Int) (cut : Bool),
      let first := scout search n.depth r alpha cut
      let fullChild := search (n.depth - 1) (-(alpha + 1)) (-alpha) (!cut)
      let result := searchMove search n.depth r alpha cut
      (first ≤ alpha → result = first) ∧
      (alpha < first → result = -fullChild) ∧
      (alpha < result → result = -fullChild ∧
        ∀ value, Solve2.NWS (-(alpha + 1)) value fullChild → result ≤ -value)

theorem contract_proven : Contract := by
  intro n proposed positive
  dsimp only
  let r := reduction n proposed
  have bounds : r ≤ n.depth - 1 ∧ n.depth - 1 - r + r + 1 = n.depth ∧
      n.depth - 1 - r < n.depth := by
    dsimp [r, reduction, maxReduction]
    split
    · omega
    · omega
  refine ⟨by simp only [maxReduction]; omega, fun h => by simp [reduction, h], bounds.1, bounds.2.1, bounds.2.2, ?_⟩
  intro search alpha cut
  generalize reduction n proposed = k
  by_cases zero : k = 0
  · simp [zero, searchMove, scout]
    intro high value sound
    have upper := sound.1 (by omega)
    omega
  · have pos : 0 < k := Nat.pos_of_ne_zero zero
    by_cases high : alpha < scout search n.depth k alpha cut
    · simp [searchMove, pos, high, Int.not_le.mpr high]
      intro above value sound
      have upper := sound.1 (by omega)
      omega
    · simp [searchMove, pos, high]

def logTable : Array Nat :=
  #[   0,    0,  177,  281,  355,  412,  459,  498,  532,  562,
     589,  614,  636,  657,  676,  693,  710,  725,  740,  754,
     767,  779,  791,  803,  814,  824,  834,  844,  853,  862,
     871,  879,  887,  895,  903,  910,  917,  924,  931,  938,
     944,  951,  957,  963,  969,  975,  980,  986,  991,  996,
    1001, 1007, 1012, 1016, 1021, 1026, 1030, 1035, 1039, 1044,
    1048]

def logAt (n : Nat) : Nat :=
  logTable[min n 60]'(by simp [logTable]; omega)

private theorem logAt_bound (n : Nat) : logAt n ≤ 1048 := by
  have entries : ∀ i : Fin 61, logTable[i.val]'i.isLt ≤ 1048 := by
    decide
  exact entries ⟨min n 60, by omega⟩

def curve (depth moveCount : Nat) : Nat := 128 + logAt depth * logAt moveCount / 640

def CurveContract : Prop :=
  (∀ n, 60 ≤ n → logAt n = 1048) ∧
  ∀ depth moveCount,
    logAt depth * logAt moveCount ≤ 1098304 ∧
    128 ≤ curve depth moveCount ∧ curve depth moveCount ≤ 1844

theorem curveContract_proven : CurveContract := by
  refine ⟨?_, ?_⟩
  · intro n high
    simp [logAt, Nat.min_eq_right high, logTable]
  · intro depth moveCount
    have product := Nat.mul_le_mul (logAt_bound depth) (logAt_bound moveCount)
    exact ⟨product, by unfold curve; omega, by unfold curve; omega⟩

open MidgameAspiration (FiniteScore)

def ttMoveValue : Int := 2 ^ 30
def midgameOrderingValue (estimate : Int) (mobility potential : BitVec 64) : Int :=
  estimate - (Bitboard.cornerWeightedCount mobility).toNat * 64 -
    (Bitboard.cornerWeightedCount potential).toNat * 32

def OrderingContract : Prop :=
  ∀ estimate mobility potential, FiniteScore estimate →
    let first := estimate - (Bitboard.cornerWeightedCount mobility).toNat * (64 : Int)
    let value := midgameOrderingValue estimate mobility potential
    (-39294 : Int) ≤ value ∧ value ≤ first ∧ first ≤ estimate ∧ estimate < ttMoveValue

theorem orderingContract_proven : OrderingContract := by
  intro estimate mobility potential finite first value
  have mobilityBound := (Bitboard.cornerWeightedCountContract_proven mobility).2.1
  have potentialBound := (Bitboard.cornerWeightedCountContract_proven potential).2.1
  unfold FiniteScore at finite
  dsimp [value, first, midgameOrderingValue, ttMoveValue]
  omega

def margin (shortfall : Int) : Int := min (max ((shortfall - 1024) / 2) (-512)) 1536
def pvCredit (ttPv : Bool) : Int := if ttPv then 256 else 0

def fastReduction (ttPv : Bool) (alpha : Int) (staticEval : Option Int) : Nat :=
  match staticEval with
  | some se => if !ttPv && decide (se ≤ alpha + 512) then 1 else 0
  | none => 0

def proposedReduction (n : Node) (ttPv : Bool) (alpha moveValue : Int) : Int :=
  ((curve n.depth n.moveCount : Int) + margin (alpha - moveValue) - pvCredit ttPv) / 256

def scheduled (n : Node) (ttPv : Bool) (alpha moveValue : Int) (staticEval : Option Int) : Nat :=
  if disabled n then 0
  else if n.depth < 5 then fastReduction ttPv alpha staticEval
  else reduction n (proposedReduction n ttPv alpha moveValue)

def ArithmeticContract : Prop :=
  ∀ n ttPv alpha moveValue staticEval,
    (-32767 : Int) ≤ alpha → alpha ≤ 32767 → -39294 ≤ moveValue → moveValue ≤ ttMoveValue →
    let shortfall : Int := alpha - moveValue
    let centered : Int := shortfall - 1024
    let fixed : Int := (curve n.depth n.moveCount : Int) + margin shortfall - pvCredit ttPv
    (-2147483648 : Int) ≤ shortfall ∧ shortfall ≤ 2147483647 ∧
    (-2147483648 : Int) ≤ centered ∧ centered ≤ 2147483647 ∧
    (-2147483648 : Int) ≤ alpha + 512 ∧ alpha + 512 ≤ 2147483647 ∧
    -640 ≤ fixed ∧ fixed ≤ 3380 ∧
    -3 ≤ proposedReduction n ttPv alpha moveValue ∧
    scheduled n ttPv alpha moveValue staticEval ≤ 13 ∧
    (disabled n = true → scheduled n ttPv alpha moveValue staticEval = 0)

theorem arithmeticContract_proven : ArithmeticContract := by
  intro n ttPv alpha moveValue staticEval alphaLo alphaHi lo hi shortfall centered fixed
  have curveBound := (curveContract_proven.2 n.depth n.moveCount).2
  have marginBound : -512 ≤ margin shortfall ∧ margin shortfall ≤ 1536 := by
    unfold margin
    omega
  have creditBound : 0 ≤ pvCredit ttPv ∧ pvCredit ttPv ≤ 256 := by
    cases ttPv <;> decide
  have shortfallBound : -2147483648 ≤ shortfall ∧ shortfall ≤ 2147483647 := by
    dsimp [shortfall]
    unfold ttMoveValue at hi
    omega
  have centeredBound : -2147483648 ≤ centered ∧ centered ≤ 2147483647 := by
    dsimp [centered, shortfall]
    unfold ttMoveValue at hi
    omega
  have fastBound : -2147483648 ≤ alpha + 512 ∧ alpha + 512 ≤ 2147483647 := by omega
  have fixedBound : -640 ≤ fixed ∧ fixed ≤ 3380 := by
    dsimp [fixed]
    omega
  have pliesBound : -3 ≤ fixed / 256 ∧ fixed / 256 ≤ 13 := by omega
  have proposal : -3 ≤ proposedReduction n ttPv alpha moveValue ∧
      proposedReduction n ttPv alpha moveValue ≤ 13 := by
    unfold proposedReduction
    exact pliesBound
  refine ⟨shortfallBound.1, shortfallBound.2, centeredBound.1, centeredBound.2,
    fastBound.1, fastBound.2, fixedBound.1, fixedBound.2, proposal.1, ?_, ?_⟩
  · unfold scheduled
    split
    · omega
    · split
      · unfold fastReduction
        cases staticEval with
        | none => simp
        | some se => by_cases h : !ttPv && decide (se ≤ alpha + 512) <;> simp [h]
      · unfold reduction
        split <;> omega
  · intro hdis
    simp [scheduled, hdis]

private theorem fits_i32 (value : Int) (lo : -2147483648 ≤ value) (hi : value < 2147483648) :
    (BitVec.ofInt 32 value).toInt = value :=
  BitVec.toInt_ofInt_eq_self (by decide) lo hi

private theorem bmod_i32 (value : Int) (lo : -2147483648 ≤ value) (hi : value < 2147483648) :
    value.bmod (2 ^ 32) = value := by
  rw [← BitVec.toInt_ofInt (n := 32)]
  exact fits_i32 value lo hi

def WordContract : Prop :=
  (∀ alpha moveValue : Int,
    (-32767 : Int) ≤ alpha → alpha ≤ 32767 → -39294 ≤ moveValue → moveValue ≤ ttMoveValue →
    (((BitVec.ofInt 32 alpha - BitVec.ofInt 32 moveValue) - BitVec.ofInt 32 1024).sshiftRight 1).toInt =
      (alpha - moveValue - 1024) / 2) ∧
  (∀ (depth moveCount : Nat) (shortfall : Int) (ttPv : Bool),
    let base : Int := curve depth moveCount
    let credit := pvCredit ttPv
    let fixed := base + margin shortfall - credit
    ((BitVec.ofInt 32 base + BitVec.ofInt 32 (margin shortfall) -
      BitVec.ofInt 32 credit).sshiftRight 8).toInt = fixed / 256) ∧
  (∀ alpha : Int, (-32767 : Int) ≤ alpha → alpha ≤ 32767 →
    (BitVec.ofInt 32 alpha + BitVec.ofInt 32 512).toInt = alpha + 512)

theorem wordContract_proven : WordContract := by
  refine ⟨?_, ?_, ?_⟩
  · intro alpha value alphaLo alphaHi valueLo valueHi
    unfold ttMoveValue at valueHi
    rw [BitVec.toInt_sshiftRight, BitVec.toInt_sub, BitVec.toInt_sub,
      fits_i32 alpha (by omega) (by omega), fits_i32 value (by omega) (by omega),
      fits_i32 1024 (by omega) (by omega)]
    rw [bmod_i32 (alpha - value) (by omega) (by omega),
      bmod_i32 (alpha - value - 1024) (by omega) (by omega), Int.shiftRight_eq_div_pow]
    rfl
  · intro depth moveCount shortfall ttPv base credit fixed
    have baseBound : 128 ≤ base ∧ base ≤ 1844 := by
      have := (curveContract_proven.2 depth moveCount).2
      dsimp [base]
      omega
    have marginBound : -512 ≤ margin shortfall ∧ margin shortfall ≤ 1536 := by
      unfold margin
      omega
    have creditBound : 0 ≤ credit ∧ credit ≤ 256 := by cases ttPv <;> decide
    rw [BitVec.toInt_sshiftRight, BitVec.toInt_sub, BitVec.toInt_add,
      fits_i32 base (by omega) (by omega), fits_i32 (margin shortfall) (by omega) (by omega),
      fits_i32 credit (by omega) (by omega)]
    rw [bmod_i32 (base + margin shortfall) (by omega) (by omega)]
    change fixed.bmod (2 ^ 32) >>> 8 = fixed / 256
    rw [bmod_i32 fixed (by dsimp [fixed]; omega) (by dsimp [fixed]; omega), Int.shiftRight_eq_div_pow]
    rfl
  · intro alpha alphaLo alphaHi
    rw [BitVec.toInt_add, fits_i32 alpha (by omega) (by omega), fits_i32 512 (by omega) (by omega)]
    exact bmod_i32 (alpha + 512) (by omega) (by omega)

def OrderingChildPlyContract : Prop :=
  ∀ ply empties remaining : Nat, ply + empties = 60 → 1 < remaining → remaining ≤ empties →
    ply + 1 < 60

theorem orderingChildPlyContract_proven : OrderingChildPlyContract := by
  intro ply empties remaining numbering plural available
  omega

def OrderingRouteContract : Prop :=
  ∀ (n : Node), disabled n = false → 5 ≤ n.depth →
    let presearched := if n.hasTtMove then 1 else 0
    n.endgame = false ∧ 1 < n.moves - presearched ∧ 5 ≤ n.depth

theorem orderingRouteContract_proven : OrderingRouteContract := by
  intro n enabled deep presearched
  have midgame : n.endgame = false := by
    cases phase : n.endgame
    · rfl
    · simp [disabled, phase] at enabled
  simp [disabled, eligibleMove] at enabled
  refine ⟨midgame, ?_, deep⟩
  dsimp [presearched]
  cases h : n.hasTtMove <;> simp [h] at enabled ⊢ <;> omega

theorem terminal_child_with_empty_squares :
    let board : Board.Board := ⟨132096, 9223372036854776320⟩
    let next : Board.Board := ⟨9223372036854775808, 132864⟩
    Board.getMoves ⟨false, false⟩ board = 258 ∧
    Board.makeMove ⟨false, false, false⟩ true true board ⟨8, by decide⟩ = .ok next ∧
    Board.emptyCount next = 59 ∧ Board.isGameOver ⟨false, false⟩ next = true := by
  dsimp only
  exact ⟨by decide, rfl, by decide, by decide⟩

end NeuralReversi.LateMoveReduction
