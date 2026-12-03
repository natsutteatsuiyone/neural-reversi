module
public import NeuralReversi.PvsBoardTree
public import NeuralReversi.Board.Move.Wipeout

@[expose] public section

namespace NeuralReversi.PvsParallel.HistoryKernel

open Aspiration (SoundResult Window)
open Bitboard.Moves (X86Config)
open PvsBoardTree (Position GeneratedSquare legalSquares play pass minimax)
open PvsMoveLoop (ChildSearch MoveCalls ScanCalls scoreInf scoreMax)

theorem move_upper (mc : X86Config) (fc : Flip.Dispatch.X86Config)
    (root : Position) (m : GeneratedSquare mc root.val) :
    -minimax mc fc (play mc fc root m).val ≤ scoreMax := by
  have h := (PvsMoveLoop.minimax_range (PvsBoardTree.build mc fc (play mc fc root m).val)).1
  change -scoreMax ≤ minimax mc fc (play mc fc root m).val at h
  omega

private theorem wiped_value (mc : X86Config) (fc : Flip.Dispatch.X86Config)
    (root : Position) (m : GeneratedSquare mc root.val)
    (wiped : Flip.Dispatch.resultValue fc m.val root.val.player root.val.opponent = root.val.opponent) :
    -minimax mc fc (play mc fc root m).val = scoreMax := by
  let child := (play mc fc root m).val
  have made : Board.makeMove fc true true root.val m.val = .ok child.val :=
    (Board.precomputedMoveContract_proven mc fc true true root.val m.val root.property m.property).2
  obtain ⟨b, played, over, solved⟩ := Board.wipeoutScoreContract_proven mc fc true true
    root.val m.val root.property m.property wiped
  rw [made] at played
  cases played
  have stuck : Board.hasLegalMoves mc child.val = false ∧
      Board.hasLegalMoves mc (Board.switchPlayers child.val) = false := by
    simpa [Board.isGameOver] using over
  have terminal := PvsBoardTree.terminal_value mc fc child (PvsBoardTree.nil_of_stuck stuck.1) stuck.2
  have awarded := ScoreRefresh.BoardBridge.solve_scaled_awarded child.val child.property
  rw [solved] at awarded
  have loss : (-(16384 : Int)) = 256 * Board.AwardedScore child.val := Except.ok.inj awarded
  change -minimax mc fc child = scoreMax
  rw [terminal, ← loss]
  decide

/-- A legal move flipping all opposing discs attains the highest possible
    score among any list of root or interior candidates containing it. -/
theorem bestValue_of_wipeout (mc : X86Config) (fc : Flip.Dispatch.X86Config)
    (root : Position) (moves : List (GeneratedSquare mc root.val)) (m : GeneratedSquare mc root.val)
    (present : m ∈ moves)
    (wiped : Flip.Dispatch.resultValue fc m.val root.val.player root.val.opponent = root.val.opponent) :
    PvsMoveLoop.bestValue (fun x => -minimax mc fc (play mc fc root x).val) moves (-scoreInf) = scoreMax := by
  have reaches := PvsMoveLoop.bestValue_ge_move (fun x => -minimax mc fc (play mc fc root x).val)
    moves (-scoreInf) present
  rw [wiped_value mc fc root m wiped] at reaches
  exact Int.le_antisymm (PvsMoveLoop.bestValue_le _ _ _ _ (by decide) (fun x _ => move_upper mc fc root x)) reaches

/-- Any completed child result can answer a request for the same board and
    window, or a narrower window. This allows a checked deferred wide-window
    result to stand for both calls of an ordinary PVS sibling. -/
def Supplies (done : Position → Int → Int → Int → Prop) (child : Position)
    (alpha beta score : Int) : Prop :=
  ∃ a b, done child a b score ∧ a ≤ alpha ∧ beta ≤ b

theorem Supplies.sound {done : Position → Int → Int → Int → Prop}
    (supplied : Supplies done child alpha beta score)
    (soundDone : ∀ board a b r, done board a b r → SoundResult (minimax mc fc board) a b r)
    (window : Window alpha beta) : SoundResult (minimax mc fc child) alpha beta score := by
  obtain ⟨a, b, ready, _, _⟩ := supplied
  have result := soundDone _ _ _ _ ready
  have bound := PvsMoveLoop.Bound.ofSoundResult result
  apply PvsMoveLoop.Bound.toSoundResult window _ result.lower result.upper
  exact ⟨fun hi => bound.1 (by omega), fun lo => bound.2 (by omega)⟩

/-- A direct completed child result can supply a PVS record without any
    second recursive search. Its score is negated exactly once in the parent. -/
theorem directMove (done : Position → Int → Int → Int → Prop)
    (mc : X86Config) (fc : Flip.Dispatch.X86Config) (board : Position)
    (move : GeneratedSquare mc board.val) (pv first : Bool) (alpha beta raw : Int)
    (w : Window alpha beta) (ready : done (play mc fc board move).val (-beta) (-alpha) raw) :
    let completed := fun m _ a b s => Supplies done (play mc fc board m).val a b s
    let reply : ChildSearch (GeneratedSquare mc board.val) := fun _ _ _ _ => raw
    MoveCalls completed reply pv first move alpha beta ∧
      PvsMoveLoop.moveScore pv first reply move alpha beta = -raw := by
  have atWide : Supplies done (play mc fc board move).val (-beta) (-alpha) raw :=
    ⟨_, _, ready, Int.le_refl _, Int.le_refl _⟩
  have atScout : Supplies done (play mc fc board move).val (-(alpha+1)) (-alpha) raw :=
    ⟨_, _, ready, by have := w.ordered; omega, Int.le_refl _⟩
  dsimp only [MoveCalls, PvsMoveLoop.moveScore]
  split
  · exact ⟨atWide, rfl⟩
  · exact ⟨⟨atScout, fun _ => atWide⟩, by simp⟩

/-- Returning from a board frame consumes evidence for the child requests
    selected by the fail-soft scan. Sibling order may vary with contention.
    A beta or maximum-score cutoff may leave part of that order unsearched. -/
inductive LocalStep (mc : X86Config) (fc : Flip.Dispatch.X86Config)
    (done : Position → Int → Int → Int → Prop) : Position → Int → Int → Int → Prop where
  | terminal (board : Position) (alpha beta : Int)
      (stuck : legalSquares mc board.val = [])
      (other : Board.hasLegalMoves mc (pass board).val = false) :
      LocalStep mc fc done board alpha beta (256 * Board.AwardedScore board.val)
  | wipeout (board : Position) (alpha beta : Int) (m : GeneratedSquare mc board.val)
      (present : m ∈ legalSquares mc board.val)
      (wiped : Flip.Dispatch.resultValue fc m.val board.val.player board.val.opponent = board.val.opponent) :
      LocalStep mc fc done board alpha beta scoreMax
  | forcedPass (board : Position) (alpha beta r : Int) (w : Window alpha beta)
      (stuck : legalSquares mc board.val = [])
      (other : Board.hasLegalMoves mc (pass board).val = true)
      (ready : done (pass board) (-beta) (-alpha) r) :
      LocalStep mc fc done board alpha beta (-r)
  | moves (board : Position) (pv : Bool) (alpha beta : Int)
      (order : List (GeneratedSquare mc board.val))
      (reply : ChildSearch (GeneratedSquare mc board.val))
      (nonempty : order ≠ []) (covered : order.Perm (legalSquares mc board.val))
      (w : Window alpha beta) (narrow : pv = false → beta = alpha + 1)
      (calls : ScanCalls (fun m _ a b s => Supplies done (play mc fc board m).val a b s)
        reply pv beta order true alpha (-scoreInf)) :
      LocalStep mc fc done board alpha beta (PvsMoveLoop.scan pv reply beta order true alpha (-scoreInf))

theorem LocalStep.sound {done : Position → Int → Int → Int → Prop}
    (step : LocalStep mc fc done board alpha beta r)
    (soundDone : ∀ b a z s, done b a z s → SoundResult (minimax mc fc b) a z s) :
    SoundResult (minimax mc fc board) alpha beta r := by
  cases step with
  | terminal alpha beta stuck other =>
    have truth := PvsBoardTree.terminal_value mc fc board stuck other
    rw [← truth]
    have range := PvsMoveLoop.minimax_range (PvsBoardTree.build mc fc board)
    change -scoreMax ≤ minimax mc fc board ∧ minimax mc fc board ≤ scoreMax at range
    exact ⟨by unfold scoreMax at range; omega, by unfold scoreMax at range; omega,
      fun _ => Int.le_refl _, fun _ => Int.le_refl _, fun _ _ => rfl⟩
  | wipeout alpha beta m present wiped =>
    cases legal : legalSquares mc board.val with
    | nil => simp [legal] at present
    | cons first rest =>
      rw [PvsBoardTree.minimax_moves mc fc board first rest legal]
      rw [legal] at present
      rw [bestValue_of_wipeout mc fc board (first :: rest) m present wiped]
      exact ⟨by decide, by decide, fun _ => Int.le_refl _, fun _ => Int.le_refl _, fun _ _ => rfl⟩
  | forcedPass alpha beta r w stuck other ready =>
    have child := soundDone _ _ _ _ ready
    rw [PvsBoardTree.minimax_pass mc fc board stuck other]
    exact (PvsMoveLoop.Bound.ofSoundResult child).negate.toSoundResult w
      (by have := child.upper; unfold scoreInf; omega)
      (by have := child.lower; unfold scoreInf; omega)
  | moves pv alpha beta order reply nonempty covered w narrow calls =>
    let value := fun m => -minimax mc fc (play mc fc board m).val
    have result := PvsMoveLoop.selectedContract_proven _ pv reply value _ order alpha beta nonempty
      w narrow (fun m _ => move_upper mc fc board m) calls (fun m _ _ _ _ _ window _ supplied =>
        by simpa only [value, Int.neg_neg] using supplied.sound soundDone window)
    cases legal : legalSquares mc board.val with
    | nil => rw [legal] at covered; exact (nonempty (List.perm_nil.mp covered)).elim
    | cons first rest =>
      rw [PvsBoardTree.minimax_moves mc fc board first rest legal]
      rw [legal] at covered
      have reorder := PvsMoveLoop.bestValue_eq_of_same_moves value (-scoreInf) (fun _ => covered.mem_iff)
      rwa [reorder] at result

end NeuralReversi.PvsParallel.HistoryKernel
