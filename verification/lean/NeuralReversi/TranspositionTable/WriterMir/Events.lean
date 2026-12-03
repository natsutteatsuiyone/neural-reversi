module
public import NeuralReversi.TranspositionTable.WriterMir.StoreProof

@[expose] public section

namespace NeuralReversi.TranspositionTable.WriterMir

open SeqLock (Word)

theorem decode_success {event endian current step req call}
    (hit : publishRound event endian current step = some (req,call)) :
    requested step.ops = some req ∧ req.expected &&& 1 = 0 ∧ current = req.expected ∧
      call.expected = req.expected ∧ call.payload = ⟨req.player, req.opponent, Packing.pack endian req.entry⟩ := by
  unfold publishRound at hit
  cases issued : requested step.ops with
  | none => simp [issued] at hit
  | some candidate =>
    rw [issued] at hit
    change (if even : candidate.expected &&& 1 = 0 then (publication event (writeStable endian ⟨_,even⟩
      candidate.player candidate.opponent candidate.entry (decide (current = candidate.expected)))).bind
      (fun c => some (candidate,c)) else none) = some (req,call) at hit
    split at hit <;> try contradiction
    rename_i even
    by_cases fresh : current = candidate.expected
    · simp [fresh, published] at hit
      obtain ⟨rfl,rfl⟩ := hit
      exact ⟨rfl,even,fresh,rfl,rfl⟩
    · simp [fresh, writeStable, publication] at hit

theorem clear_event {event endian current more seq metadata last req call}
    (hit : publishRound event endian current
      (clearStep endian more (decide (current = seq)) seq metadata last) = some (req,call)) :
    call.payload = ⟨0, 0, 0⟩ := by
  obtain ⟨issued,_,_,_,words⟩ := decode_success hit
  rw [clear_request] at issued
  split at issued <;> cases issued
  simpa [Packing.pack_unpack] using words


end NeuralReversi.TranspositionTable.WriterMir
