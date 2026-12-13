module
public import NeuralReversi.Flip.Avx512.Model
public import NeuralReversi.Flip.Avx512.Word
public import NeuralReversi.Flip.Properties
public import NeuralReversi.Simd.X86Properties

@[expose] public section

namespace NeuralReversi.Flip.Avx512
open NeuralReversi.Flip
open NeuralReversi.Simd.X86 (horizontalOrU64 horizontalOrU64_exact)

theorem word_kernel (sq : Square) (player opponent : Word) :
    flip sq player opponent = horizontalOrU64 (fun lane =>
      NeuralReversi.Flip.Avx512.Algebra.combinedCmp (loadLeft sq lane) (loadRight sq lane)
        player (~~~opponent)) := rfl

theorem flip_eq_scalarValue (sq : Square) (player opponent : Word) :
    flip sq player opponent = value sq player opponent := by
  rw [word_kernel, horizontalOrU64_exact]
  simp only [NeuralReversi.Flip.Avx512.Algebra.combinedCmp_scalar]
  simp only [value, loadLeft, loadRight, mask]
  ac_rfl

theorem flip_coordinate (sq : Square) (player opponent : Word) (i : Nat) :
    (flip sq player opponent).getLsbD i = true ↔ CoordinateBit sq player opponent i := by
  rw [flip_eq_scalarValue]
  exact value_coordinate sq player opponent i

theorem flip_eq_scalar (checks : Bool) (sq : Square) (player opponent : Word) :
    NeuralReversi.Flip.flip checks sq player opponent = .ok (flip sq player opponent) := by
  rw [flip_eq_scalarValue]
  exact operational_eq_value checks sq player opponent

def FlipContract : Prop := ∀ sq player opponent i,
  (flip sq player opponent).getLsbD i = true ↔ CoordinateBit sq player opponent i

theorem flipContract_proven : FlipContract := flip_coordinate

end NeuralReversi.Flip.Avx512
