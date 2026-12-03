module
public import NeuralReversi.Threading.AtomicWord

@[expose] public section

namespace NeuralReversi.Threading.AtomicHistory

export AtomicWord (Event SequencedBefore)

abbrev EpochWrite := AtomicWord.Write
abbrev EpochRead := AtomicWord.Read

structure FlagWrite where
  event : Event
  value : Bool

structure FlagRead (flags : Nat → List FlagWrite) where
  slot : Nat
  event : Event
  source : Fin (flags slot).length

def FlagRead.value (read : FlagRead flags) : Bool :=
  (flags read.slot).get read.source |>.value

structure History where
  epochs : List EpochWrite
  flags : Nat → List FlagWrite
  epochReads : List (EpochRead epochs)
  flagReads : List (FlagRead flags)
  otherSync : Event → Event → Prop

def InReleaseSequence (history : History) (head source : Fin history.epochs.length) : Prop :=
  AtomicWord.InReleaseSequence history.epochs head source

inductive HappensBefore (history : History) : Event → Event → Prop
  | sequenced : SequencedBefore a b → HappensBefore history a b
  | synchronized (head : Fin history.epochs.length) (read : EpochRead history.epochs) :
      read ∈ history.epochReads → read.acquire = true →
      InReleaseSequence history head read.source →
      HappensBefore history (history.epochs.get head).event read.event
  | other : history.otherSync a b → HappensBefore history a b
  | trans : HappensBefore history a b → HappensBefore history b c → HappensBefore history a c

structure Coherent (history : History) : Prop where
  epochReadRead : ∀ a ∈ history.epochReads, ∀ b ∈ history.epochReads,
    HappensBefore history a.event b.event → a.source.val ≤ b.source.val
  flagWriteRead : ∀ r ∈ history.flagReads, ∀ w : Fin (history.flags r.slot).length,
    HappensBefore history ((history.flags r.slot).get w).event r.event → w.val ≤ r.source.val
  flagReadWrite : ∀ r ∈ history.flagReads, ∀ w : Fin (history.flags r.slot).length,
    HappensBefore history r.event ((history.flags r.slot).get w).event → r.source.val < w.val

end NeuralReversi.Threading.AtomicHistory
