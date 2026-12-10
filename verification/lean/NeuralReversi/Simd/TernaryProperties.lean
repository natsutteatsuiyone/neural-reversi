module
public import NeuralReversi.Simd.TernaryModel

@[expose] public section

namespace NeuralReversi.Simd.X86

theorem ternaryBit_f8 : ∀ a b c, ternaryBit 0xf8 a b c = (a || (b && c)) := by decide

theorem wordFromBits_bit (bits : Fin 64 → Bool) (i : Nat) (hi : i < 64) :
    (wordFromBits bits).getLsbD i = bits ⟨i,hi⟩ := by
  simp only [wordFromBits,BitVec.getLsbD_cast,BitVec.getLsbD_ofBoolListLE,List.getD_eq_getElem?_getD]
  rw [List.getElem?_eq_getElem (by simpa only [List.length_ofFn] using hi),List.getElem_ofFn]
  rfl

theorem ternaryWord_f8 (a b c : Word) : ternaryWord a b c 0xf8 = a ||| (b &&& c) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [ternaryWord,wordFromBits_bit _ i hi,ternaryBit_f8]
  simp only [BitVec.getLsbD_or,BitVec.getLsbD_and]

theorem ternaryBit_e0 : ∀ a b c, ternaryBit 0xE0 a b c = (a && (c || b)) := by decide
theorem ternaryBit_10 : ∀ a b c, ternaryBit 0x10 a b c = (a && !(b || c)) := by decide
theorem ternaryBit_54 : ∀ a b c, ternaryBit 0x54 a b c = ((a || b) && !c) := by decide
theorem ternaryBit_ef : ∀ a b c, ternaryBit 0xEF a b c = (!a || (b || c)) := by decide

theorem ternaryWord_e0 (a b c : Word) : ternaryWord a b c 0xE0 = a &&& (c ||| b) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [ternaryWord,wordFromBits_bit _ i hi,ternaryBit_e0]
  simp only [BitVec.getLsbD_or,BitVec.getLsbD_and]

theorem ternaryWord_10 (a b c : Word) : ternaryWord a b c 0x10 = ~~~(b ||| c) &&& a := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [ternaryWord,wordFromBits_bit _ i hi,ternaryBit_10]
  simp only [BitVec.getLsbD_or,BitVec.getLsbD_and,BitVec.getLsbD_not,hi,decide_true,Bool.true_and,
    Bool.and_comm]

theorem ternaryWord_54 (a b c : Word) : ternaryWord a b c 0x54 = ~~~c &&& (a ||| b) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [ternaryWord,wordFromBits_bit _ i hi,ternaryBit_54]
  simp only [BitVec.getLsbD_or,BitVec.getLsbD_and,BitVec.getLsbD_not,hi,decide_true,Bool.true_and,
    Bool.and_comm]

theorem ternaryWord_ef (a b c : Word) :
    ternaryWord a b c 0xEF = (a ^^^ BitVec.allOnes 64) ||| (b ||| c) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [ternaryWord,wordFromBits_bit _ i hi,ternaryBit_ef]
  simp only [BitVec.getLsbD_or,BitVec.getLsbD_xor,BitVec.getLsbD_allOnes,hi,decide_true,
    Bool.xor_true]

theorem ternarylogicEpi64_f8 (a b c : Vec256) :
    ternarylogicEpi64 a b c 0xf8 = or256 a (and256 b c) := by
  funext lane
  exact ternaryWord_f8 (a lane) (b lane) (c lane)

end NeuralReversi.Simd.X86
