module
public import NeuralReversi.Flip.Avx2.Spec
public import NeuralReversi.Flip.Avx2.Assembly

@[expose] public section

namespace NeuralReversi.Flip.Avx2
open NeuralReversi.Flip

def leftDirection (l : Fin 4) : Fin 8 := ⟨l.val, by have := l.isLt; omega⟩
def rightDirection (l : Fin 4) : Fin 8 := ⟨4 + l.val, by have := l.isLt; omega⟩

def stride (l : Fin 4) : Nat :=
  match l.val with | 0 => 1 | 1 => 8 | 2 => 9 | _ => 7

theorem rightStep_lane : ∀ l : Fin 4, rightStep (rightDirection l) = stride l := by decide

theorem inputLane_left (l : Fin 4) : inputLane (leftDirection l) = l := by
  apply Fin.ext
  exact Nat.mod_eq_of_lt l.isLt

theorem inputLane_right (l : Fin 4) : inputLane (rightDirection l) = l := by
  apply Fin.ext
  change (4 + l.val) % 4 = l.val
  have := l.isLt
  omega

def derivedLane (sq : Square) (pp oo : Lanes) (l : Fin 4) : Word :=
  leftWord (mask sq (leftDirection l)) (pp l) (oo l) |||
    rightWord (mask sq (rightDirection l)) (pp l) (oo l) (stride l)

def directionInputWord (sq : Square) (pp oo : Lanes) (d : Fin 8) : Word :=
  lane sq d (pp (inputLane d)) (oo (inputLane d))

theorem derivedLane_parts (sq : Square) (pp oo : Lanes) (l : Fin 4) :
  derivedLane sq pp oo l =
    directionInputWord sq pp oo (leftDirection l) |||
      directionInputWord sq pp oo (rightDirection l) := by
  simp only [derivedLane, directionInputWord, inputLane_left, inputLane_right, lane]
  have hl : (leftDirection l).val < 4 := l.isLt
  have hr : ¬ (rightDirection l).val < 4 := by simp only [rightDirection]; omega
  rw [ite_eq_left hl, ite_eq_right hr, rightStep_lane]

def lowLane (j : Fin 2) : Fin 4 := ⟨j.val, by have := j.isLt; omega⟩
def highLane (j : Fin 2) : Fin 4 := ⟨j.val + 2, by have := j.isLt; omega⟩

def derivedPrepared (sq : Square) (pp oo : Lanes) : Pair := fun j =>
  derivedLane sq pp oo (lowLane j) ||| derivedLane sq pp oo (highLane j)

theorem direction_routing (j : Fin 2) (P : Fin 8 → Prop) :
    ((P (leftDirection (lowLane j)) ∨ P (rightDirection (lowLane j))) ∨
      (P (leftDirection (highLane j)) ∨ P (rightDirection (highLane j)))) ↔
      ∃ d : Fin 8, d.val % 2 = j.val ∧ P d := by
  constructor
  · rintro ((h | h) | (h | h))
    · exact ⟨leftDirection (lowLane j), by simp only [leftDirection, lowLane]; have := j.isLt; omega, h⟩
    · exact ⟨rightDirection (lowLane j), by simp only [rightDirection, lowLane]; have := j.isLt; omega, h⟩
    · exact ⟨leftDirection (highLane j), by simp only [leftDirection, highLane]; have := j.isLt; omega, h⟩
    · exact ⟨rightDirection (highLane j), by simp only [rightDirection, highLane]; have := j.isLt; omega, h⟩
  · rintro ⟨d, hd, hP⟩
    have hcases : d.val = j.val ∨ d.val = 4 + j.val ∨
        d.val = j.val + 2 ∨ d.val = 4 + (j.val + 2) := by
      have := j.isLt
      have := d.isLt
      omega
    rcases hcases with h | h | h | h
    · have heq : d = leftDirection (lowLane j) := Fin.ext h
      exact .inl (.inl (heq ▸ hP))
    · have heq : d = rightDirection (lowLane j) := Fin.ext h
      exact .inl (.inr (heq ▸ hP))
    · have heq : d = leftDirection (highLane j) := Fin.ext h
      exact .inr (.inl (heq ▸ hP))
    · have heq : d = rightDirection (highLane j) := Fin.ext h
      exact .inr (.inr (heq ▸ hP))

theorem prepared_pair_bit (sq : Square) (pp oo : Lanes) (j : Fin 2) (i : Nat) :
    (derivedPrepared sq pp oo j).getLsbD i = true ↔ PairBitSpec sq pp oo j i := by
  simp only [derivedPrepared, derivedLane_parts, BitVec.getLsbD_or, Bool.or_eq_true,
    directionInputWord, lane_raw]
  exact direction_routing j (fun d => LaneSpec sq d (pp (inputLane d)) (oo (inputLane d)) i)

def broadcast (word : Word) : Lanes := fun _ => word

theorem broadcast_public_reduction (sq : Square) (player opponent : Word) :
    derivedPrepared sq (broadcast player) (broadcast opponent) 0 |||
      derivedPrepared sq (broadcast player) (broadcast opponent) 1 =
      summary sq player opponent := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  apply Bool.eq_iff_iff.mpr
  rw [BitVec.getLsbD_or]
  simp only [Bool.or_eq_true, prepared_pair_bit, PairBitSpec, broadcast,
    Fin.val_zero, Fin.val_one]
  rw [summary_raw]
  constructor
  · rintro (⟨d, _, hd⟩ | ⟨d, _, hd⟩) <;> exact ⟨d, hd⟩
  · rintro ⟨d, hd⟩
    rcases Nat.mod_two_eq_zero_or_one d.val with h | h
    · exact .inl ⟨d, h, hd⟩
    · exact .inr ⟨d, h, hd⟩

end NeuralReversi.Flip.Avx2
