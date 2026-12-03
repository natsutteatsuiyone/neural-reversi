module
public import NeuralReversi.PvsParallel.PvEntryMir.Program
public import NeuralReversi.PvsParallel.Cutoffs
public import NeuralReversi.MoveList.Generation

@[expose] public section

namespace NeuralReversi.PvsParallel.PvEntryMir

open PvsBoardTree (Position GeneratedSquare legalSquares build pass terminalScore)
open Bitboard.Moves (X86Config)
open Cutoffs (FlipConfig)
open MoveList
open ScoreRefresh.BoardBridge (solve)

def generated (mc : X86Config) (fc : FlipConfig) (b : Position) (paired : Bool)
    (mem : MoveList.Initialization.Memory Move.Move) :=
  Generation.fill false paired fc b.val (Board.getMoves mc b.val) mem

theorem generated_count (mc : X86Config) (fc : FlipConfig) (b : Position) (paired : Bool) (mem) :
    (generated mc fc b paired mem).len = some (legalSquares mc b.val).length := by
  have count := (Generation.generationContract_proven mc fc b.val (Board.getMoves mc b.val) false paired mem
    b.property (fun _ h => h) (by simp)).1
  have squares := congrArg List.length (PvsBoardTree.legalSquares_values mc b.val)
  apply count.trans
  apply congrArg some
  simpa [Generation.records, Generation.squares, Function.comp_def] using squares.symm

theorem cached_wipe (mc : X86Config) (fc : FlipConfig) (b : Position) (paired : Bool) (mem)
    (found : (generated mc fc b paired mem).wipeout = some (some square)) :
    ∃ m : GeneratedSquare mc b.val, m ∈ legalSquares mc b.val ∧
      EndgameCutoffs.wipesOut fc b.val m.val = true := by
  have cache := (Generation.generationContract_proven mc fc b.val (Board.getMoves mc b.val) false paired mem
    b.property (fun _ h => h) (by simp)).2.2.2.2
  rw [show (Generation.fill false paired fc b.val (Board.getMoves mc b.val) mem).wipeout = _ from found] at cache
  obtain ⟨candidate, result, _⟩ := Option.map_eq_some_iff.mp (Option.some.inj cache).symm
  have comparison := List.find?_some result
  have entryMem := List.mem_reverse.mp (List.mem_of_find?_eq_some result)
  obtain ⟨entry, included, rfl⟩ := List.mem_map.mp entryMem
  obtain ⟨sq, member, rfl⟩ := List.mem_map.mp included
  have bit : (Board.getMoves mc b.val).getLsbD sq.val = true := (List.mem_filter.mp member).2
  obtain ⟨m, legal, same⟩ := (PvsBoardTree.legalSquares_complete mc b.val sq).mpr
    ((Board.getMoves_exact mc b.val sq.val).mp bit)
  exact ⟨m, legal, same ▸ comparison⟩

theorem physicalMoves (mc : X86Config) (fc : FlipConfig) (b : Position) (paired : Bool)
    (mem : MoveList.Initialization.Memory Move.Move) (i : Nat) (valid : i < (legalSquares mc b.val).length) :
    (generated mc fc b paired mem).slots i = some (MoveList.Generation.entry fc b.val
      (legalSquares mc b.val)[i].val) := by
  have values := PvsBoardTree.legalSquares_values mc b.val
  change (legalSquares mc b.val).map Subtype.val = MoveList.Generation.squares (Board.getMoves mc b.val) at values
  have same : MoveList.Generation.records fc b.val (Board.getMoves mc b.val) =
      (legalSquares mc b.val).map (fun m => MoveList.Generation.entry fc b.val m.val) := by
    simp only [MoveList.Generation.records, ← values, List.map_map, Function.comp_def]
  have slot := (MoveList.Generation.generationContract_proven mc fc b.val (Board.getMoves mc b.val)
    false paired mem b.property (fun _ h => h) (by simp)).2.1 i
  change (generated mc fc b paired mem).slots i = _ at slot
  simpa [same, valid] using slot

end NeuralReversi.PvsParallel.PvEntryMir
