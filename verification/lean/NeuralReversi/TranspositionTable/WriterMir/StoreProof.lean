module
public import NeuralReversi.TranspositionTable.WriterMir.Store
public import NeuralReversi.TranspositionTable.WriterMir.SourceProof

@[expose] public section

namespace NeuralReversi.TranspositionTable.WriterMir


theorem makeData_agrees (score move bound depth selectivity generation endgame pv) :
    makeData score move bound depth selectivity generation endgame pv =
      Packing.newData score move bound depth selectivity generation endgame pv := by
  cases endgame <;> cases pv <;> rfl

theorem store_input {σ β : Type} (slot : σ) (board : β)
    (score bound depth move selectivity generation endgame pv) :
    storeInput slot board score bound depth move selectivity generation endgame pv =
      if score.raw.toInt.natAbs < 32767 then
        some (slot,board,Packing.newData score move bound depth selectivity generation endgame pv)
      else none := by
  have mask : (generation &&& 127#8) &&& 127#8 = generation &&& 127#8 := by rw [BitVec.and_assoc, BitVec.and_self]
  simp [storeInput, makeData_agrees, Packing.newData, mask]


end NeuralReversi.TranspositionTable.WriterMir
