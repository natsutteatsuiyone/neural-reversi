module
public import NeuralReversi.TranspositionTable.SeqLock

@[expose] public section

namespace NeuralReversi.TranspositionTable.Readback

open SeqLock (Word)

/-- Matching writes between the inclusive lower and exclusive upper coherence bounds.
    Index zero is the initial value of the payload word. -/
def candidates (words : List Word) (seen : Word) (lo hi : Nat) : List Nat :=
  (List.range words.length).filter fun i => lo ≤ i && i < hi && words[i]? == some seen

theorem includes_source (m : SeqLock.Memory ε) (loc : SeqLock.Location) (r : ε)
    (words : List Word) (source lo hi : Nat)
    (observed : m.rf (m.write loc source) r)
    (recorded : words[source]? = some (m.writeValue loc source))
    (lower : lo = 0 ∨ m.hb (m.write loc lo) r)
    (upper : words.length ≤ hi ∨ m.hb r (m.write loc hi))
    (readWrite : ∀ i j, m.rf (m.write loc i) r → m.hb r (m.write loc j) → i < j) :
    source ∈ candidates words (m.readValue r) lo hi := by
  have inside : source < words.length := (List.getElem?_eq_some_iff.mp recorded).1
  have left : lo ≤ source := lower.elim (fun h => h ▸ Nat.zero_le _) (fun h => m.write_read h observed)
  have right := upper.elim (Nat.lt_of_lt_of_le inside) (readWrite source hi observed)
  have value := (List.getElem?_eq_some_iff.mp recorded).2
  simp [candidates, inside, left, right, value, m.rf_value observed]

end NeuralReversi.TranspositionTable.Readback
