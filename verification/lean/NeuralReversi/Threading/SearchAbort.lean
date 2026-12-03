module
public import NeuralReversi.Threading.AtomicWord

@[expose] public section

namespace NeuralReversi.Threading.SearchAbort

def generation (word : BitVec 64) : BitVec 32 :=
  word.extractLsb' 32 32

def requested (word : BitVec 64) : BitVec 32 :=
  word.extractLsb' 0 32

def highMask : BitVec 64 := BitVec.allOnes 32 ++ (0 : BitVec 32)

def lowMask : BitVec 64 := (0 : BitVec 32) ++ BitVec.allOnes 32

def begin (word : BitVec 64) : BitVec 64 :=
  (generation word + 1) ++ generation word

def request (word : BitVec 64) : BitVec 64 :=
  (word &&& highMask) ||| (word >>> (32 : Nat))

def requestFor (word : BitVec 64) (target : BitVec 32) : Option (BitVec 64) :=
  if generation word = target then some ((word &&& highMask) ||| ((0 : BitVec 32) ++ target))
  else none

def Stopped (word : BitVec 64) : Prop :=
  (word >>> (32 : Nat)) = word &&& lowMask

instance (word : BitVec 64) : Decidable (Stopped word) :=
  inferInstanceAs (Decidable (_ = _))

private theorem halves (word : BitVec 64) : generation word ++ requested word = word :=
  BitVec.extractLsb'_append_extractLsb'

private theorem high_word (word : BitVec 64) :
    word >>> (32 : Nat) = (0 : BitVec 32) ++ generation word := by
  rw [BitVec.ushiftRight_eq_extractLsb'_of_lt (by decide)]
  rfl

private theorem packed_high_mask (epoch marker : BitVec 32) :
    (epoch ++ marker) &&& highMask = epoch ++ (0 : BitVec 32) := by
  change ((epoch ++ marker) &&& (BitVec.allOnes 32 ++ 0#32)) = (epoch ++ 0#32)
  rw [BitVec.and_append, BitVec.and_allOnes, BitVec.and_zero]

private theorem packed_low_mask (epoch marker : BitVec 32) :
    (epoch ++ marker) &&& lowMask = (0 : BitVec 32) ++ marker := by
  change ((epoch ++ marker) &&& (0#32 ++ BitVec.allOnes 32)) = (0#32 ++ marker)
  rw [BitVec.and_append, BitVec.and_zero, BitVec.and_allOnes]

private theorem packed_request (epoch marker : BitVec 32) :
    request (epoch ++ marker) = epoch ++ epoch := by
  unfold request
  rw [packed_high_mask, high_word, generation, BitVec.extractLsb'_append_eq_left,
    BitVec.or_append]
  change ((epoch ||| 0#32) ++ (0#32 ||| epoch)) = epoch ++ epoch
  rw [BitVec.or_zero, BitVec.zero_or]

private theorem packed_stopped (epoch marker : BitVec 32) :
    Stopped (epoch ++ marker) ↔ epoch = marker := by
  unfold Stopped
  rw [high_word, packed_low_mask, generation, BitVec.extractLsb'_append_eq_left]
  constructor
  · intro same
    have low := congrArg requested same
    unfold requested at low
    rwa [BitVec.extractLsb'_append_eq_right, BitVec.extractLsb'_append_eq_right] at low
  · intro same
    simp [same]

theorem stopped_iff (word : BitVec 64) : Stopped word ↔ generation word = requested word :=
  calc
    Stopped word ↔ Stopped (generation word ++ requested word) := by rw [halves]
    _ ↔ _ := packed_stopped (generation word) (requested word)

theorem request_stops (word : BitVec 64) : Stopped (request word) := by
  rw [← halves word, packed_request]
  exact (packed_stopped _ _).2 rfl

def GenerationWordContract : Prop :=
  ∀ word : BitVec 64,
    generation (begin word) = generation word + 1 ∧ requested (begin word) = generation word ∧
    generation (request word) = generation word ∧ Stopped (request word) ∧
    (∀ target, if generation word = target then requestFor word target = some (request word)
      else requestFor word target = none) ∧
    ¬ Stopped (begin word)

theorem generationWordContract_proven : GenerationWordContract := by
  intro word
  have stops : request word = generation word ++ generation word := calc
    request word = request (generation word ++ requested word) := congrArg request (halves word).symm
    _ = _ := packed_request (generation word) (requested word)
  refine ⟨BitVec.extractLsb'_append_eq_left, BitVec.extractLsb'_append_eq_right, ?_,
    request_stops word, ?_, ?_⟩
  · rw [stops]
    exact BitVec.extractLsb'_append_eq_left
  · intro target
    by_cases same : generation word = target
    · simp [requestFor, request, high_word, ← same]
    · simp [requestFor, same]
  · rw [begin, packed_stopped]
    intro same
    exact (by decide : (1 : BitVec 32) ≠ 0) (BitVec.add_right_eq_self.mp same)

end NeuralReversi.Threading.SearchAbort
