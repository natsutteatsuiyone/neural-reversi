module
public import NeuralReversi.TranspositionTable.ReaderMir.SequenceCycle
public import NeuralReversi.TranspositionTable.ReaderMir.ProbeProgram
public import NeuralReversi.Board.Hash
public import NeuralReversi.PvsParallel.Cutoffs
meta import NeuralReversi.PvsParallel.Cutoffs
meta import NeuralReversi.TranspositionTable.Clear
meta import NeuralReversi.TranspositionTable.ReaderMir.SequenceCycle
meta import NeuralReversi.Board.Hash

@[expose] public section

namespace NeuralReversi.TranspositionTable.ReaderMir.SequenceCycleRegression

open PvsBoardTree
open PvsParallel.Cutoffs (exactSelectivity)
open SeqLock (Word)
open ReaderMir.SequenceCycle

def mc : Bitboard.Moves.X86Config := ⟨false,false⟩
def fc : Flip.Dispatch.X86Config := ⟨false,false,false⟩

def first : Position := ⟨⟨0x7f7f676b527a40f8,0x00809894ad85bf07⟩,rfl⟩
def last : Position := ⟨⟨0xc0c0f0f4daded280,0x3f3f070b25212d7f⟩,rfl⟩
private def moveA : GeneratedSquare mc first.val := ⟨63,by decide⟩
private def moveB : GeneratedSquare mc last.val := ⟨43,by decide⟩

private theorem solved (b : Position) (m : GeneratedSquare mc b.val)
    (onlyMove : legalSquares mc b.val = [m])
    (stuck : Board.hasLegalMoves mc (play mc fc b m).val.val = false)
    (other : Board.hasLegalMoves mc (Board.switchPlayers (play mc fc b m).val.val) = false) :
    minimax mc fc b = max (-PvsMoveLoop.scoreInf) (-(256 * Board.AwardedScore (play mc fc b m).val.val)) := by
  rw [minimax_moves mc fc b m [] onlyMove]
  simp only [PvsMoveLoop.bestValue,terminal_value mc fc _ (nil_of_stuck stuck) other]

set_option maxRecDepth 8192 in
private theorem valueA : minimax mc fc first = 6656 := by
  rw [solved first moveA (by decide) (by decide) (by decide)]
  decide
set_option maxRecDepth 8192 in
private theorem valueB : minimax mc fc last = -512 := by
  rw [solved last moveB (by decide) (by decide) (by decide)]
  decide

def scoreA := Packing.newData ⟨6656⟩ (some 63) .exact 1 exactSelectivity 0 true true
def scoreB := Packing.newData ⟨-512⟩ (some 43) .exact 1 exactSelectivity 0 true true

#guard Clear.getClusterIdx (Board.Hash.hash false first.val) 16 == 28
#guard Clear.getClusterIdx (Board.Hash.hash false last.val) 16 == 28
#guard match canCut true scoreA ⟨0⟩ 1 exactSelectivity true with | .ok true => true | _ => false
#guard match canCut true scoreB ⟨0⟩ 1 exactSelectivity true with | .ok true => true | _ => false

def firstSlot (out : Outcome) : Pass :=
  let seen := out.returned.map fun s => ((s.player,s.opponent),Packing.unpack false s.metadata)
  probePass 0 (ProbeRetry.classify (last.val.player,last.val.opponent) seen) .busy

#guard (schedule false first.val.player first.val.opponent last.val.player last.val.opponent scoreA scoreB 128).any
  fun r => r.1.2.isNone && r.2.returned.isNone

/-- Both entries have the correct minimax scores before publication. Lookup
    and the first slot of probe accept the other board's exact entry. -/
theorem wrong_hits :
    scoreA.score.toInt = minimax mc fc first ∧ scoreB.score.toInt = minimax mc fc last ∧
    ∃ r, schedule false first.val.player first.val.opponent last.val.player last.val.opponent scoreA scoreB (2^63) = some r ∧
      r.1.2 = some scoreB ∧ scoreB.score.toInt ≠ minimax mc fc first ∧
      (firstSlot r.2).effects = [.read 0] ∧ (firstSlot r.2).exit = .done (.hit 0 scoreA) ∧
      scoreA.score.toInt ≠ minimax mc fc last := by
  refine ⟨valueA.symm,valueB.symm,_,full_cycle _ _ _ _ _ _ _ rfl rfl,rfl,?_,rfl,rfl,?_⟩
  · rw [valueA]; decide
  · rw [valueB]; decide

end NeuralReversi.TranspositionTable.ReaderMir.SequenceCycleRegression
