module
public import NeuralReversi.TranspositionTable.WriterMir.SourceSyntax

@[expose] public section

namespace NeuralReversi.TranspositionTable.WriterMir

open SeqLock (Word)

def probedStep (cas : Bool) (seq p o : Word) (entry old : EntryData) : SourceStep :=
  let step0 : SourceStep := ⟨[.claim ⟨seq, p, o, entry⟩], false⟩
  let step1 : SourceStep := ⟨[.claim ⟨seq, p, o, entry⟩], true⟩
  let step2 : SourceStep := if cas then step0 else step1
  let step3 : SourceStep := ⟨[], true⟩
  let step4 : SourceStep := if entry.generation ≠ old.generation then step2 else step3
  let step5 : SourceStep := if old.depth.toNat ≤ (entry.depth.setWidth 32 + 4).toNat then step2 else step4
  let step6 : SourceStep := if selectivityRank old.selectivity < entry.selectivity.toNat then step5 else step4
  let step7 : SourceStep := if old.depth.toNat ≤ (entry.depth.setWidth 32 + 2).toNat then step2 else step6
  let step8 : SourceStep := if entry ≠ old then step7 else step3
  let step9 : SourceStep := if old.bestMove = Packing.noMove then step8 else step3
  let step10 : SourceStep := if entry.bestMove ≠ Packing.noMove then step8 else step9
  let step11 : SourceStep := if old.bound ≠ 0 then step10 else step2
  let step12 : SourceStep := if entry.bound = Packing.boundByte .exact then step2 else step11
  let step13 : SourceStep := if seq &&& 1 = 0 then step12 else step3
  step13

def saveStep (more found cas : Bool) (p o : Word) (entry : EntryData) (saved : SeqLock.Snapshot) (old : EntryData) : SourceStep :=
  let step0 : SourceStep := ⟨[.exact p o entry], false⟩
  let step1 : SourceStep := ⟨[.snapshot], false⟩
  let step2 : SourceStep := ⟨[.snapshot, .claim ⟨saved.sequence, p, o, entry⟩], false⟩
  let step3 : SourceStep := ⟨[.snapshot, .claim ⟨saved.sequence, p, o, entry⟩, .spin], true⟩
  let step4 : SourceStep := if cas then step2 else step3
  let step5 : SourceStep := if entry = old then step1 else step4
  let step6 : SourceStep := ⟨[.snapshot, .claim ⟨saved.sequence, p, o, (Packing.withBestMoveOf entry old)⟩], false⟩
  let step7 : SourceStep := ⟨[.snapshot, .claim ⟨saved.sequence, p, o, (Packing.withBestMoveOf entry old)⟩, .spin], true⟩
  let step8 : SourceStep := if cas then step6 else step7
  let step9 : SourceStep := if (Packing.withBestMoveOf entry old) = old then step1 else step8
  let step10 : SourceStep := if entry.bestMove ≠ Packing.noMove then step5 else step9
  let step11 : SourceStep := if entry.generation ≠ old.generation then step10 else step1
  let step12 : SourceStep := if old.depth.toNat ≤ (entry.depth.setWidth 32 + 4).toNat then step10 else step11
  let step13 : SourceStep := if selectivityRank old.selectivity < entry.selectivity.toNat then step12 else step11
  let step14 : SourceStep := if old.depth.toNat ≤ (entry.depth.setWidth 32 + 2).toNat then step10 else step13
  let step15 : SourceStep := if sameBoardBits p o saved.player saved.opponent then step14 else step4
  let step16 : SourceStep := if old.bound ≠ 0 then step15 else step4
  let step17 : SourceStep := ⟨[.snapshot, .spin], true⟩
  let step18 : SourceStep := if found then step16 else step17
  let step19 : SourceStep := ⟨[], false⟩
  let step20 : SourceStep := if more then step18 else step19
  let step21 : SourceStep := if entry.bound = Packing.boundByte .exact then step0 else step20
  step21

def exactStep (more cas : Bool) (seq p o : Word) (entry : EntryData) : SourceStep :=
  let step0 : SourceStep := ⟨[.load .sequence .acquire, .spin], true⟩
  let step1 : SourceStep := ⟨[.load .sequence .acquire, .claim ⟨seq, p, o, entry⟩], false⟩
  let step2 : SourceStep := ⟨[.load .sequence .acquire, .claim ⟨seq, p, o, entry⟩, .spin], true⟩
  let step3 : SourceStep := if cas then step1 else step2
  let step4 : SourceStep := if seq &&& 1 ≠ 0 then step0 else step3
  let step5 : SourceStep := ⟨[], false⟩
  let step6 : SourceStep := if more then step4 else step5
  step6

def clearStep (endian more cas : Bool) (seq metadata last : Word) : SourceStep :=
  let step0 : SourceStep := ⟨[.load .sequence .acquire, .spin], true⟩
  let step1 : SourceStep := ⟨[.load .sequence .acquire, .load (.payload .metadata) .relaxed, .fence .acquire, .load .sequence .relaxed], false⟩
  let step2 : SourceStep := ⟨[.load .sequence .acquire, .load (.payload .metadata) .relaxed, .fence .acquire, .load .sequence .relaxed, .spin], true⟩
  let step3 : SourceStep := if last = seq then step1 else step2
  let step4 : SourceStep := ⟨[.load .sequence .acquire, .load (.payload .metadata) .relaxed, .claim ⟨seq, 0, 0, (Packing.unpack endian 0)⟩], false⟩
  let step5 : SourceStep := ⟨[.load .sequence .acquire, .load (.payload .metadata) .relaxed, .claim ⟨seq, 0, 0, (Packing.unpack endian 0)⟩, .spin], true⟩
  let step6 : SourceStep := if cas then step4 else step5
  let step7 : SourceStep := if metadata = 0 then step3 else step6
  let step8 : SourceStep := if seq &&& 1 ≠ 0 then step0 else step7
  let step9 : SourceStep := ⟨[], false⟩
  let step10 : SourceStep := if more then step8 else step9
  step10

def penaltyStep (found : Bool) (p o : Word) (entry : EntryData) (saved : SeqLock.Snapshot) (old : EntryData) : SourceStep :=
  let step0 : SourceStep := ⟨[], false⟩
  let step1 : SourceStep := ⟨[.snapshot], false⟩
  let step2 : SourceStep := ⟨[.snapshot, .claim ⟨saved.sequence, p, o, (Packing.penalized entry)⟩], false⟩
  let step3 : SourceStep := if sameBoardBits p o saved.player saved.opponent then step2 else step1
  let step4 : SourceStep := if old ≠ entry then step1 else step3
  let step5 : SourceStep := if found then step4 else step1
  let step6 : SourceStep := if entry.depth = 0 then step0 else step5
  step6

end NeuralReversi.TranspositionTable.WriterMir
