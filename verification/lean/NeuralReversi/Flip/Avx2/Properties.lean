module
public import NeuralReversi.Flip.Avx2.Bridge

@[expose] public section

namespace NeuralReversi.Flip.Avx2
open NeuralReversi.Simd.X86

def PreparedContract : Prop :=
  ∀ pp oo (sq : Square) (j : Fin 2) (i : Nat),
    (mmFlipPrepared pp oo sq j).getLsbD i = true ↔
      PairBitSpec sq pp oo j i

theorem preparedContract_proven : PreparedContract := by
  intro pp oo sq j i
  rw [mmFlipPrepared_eq_derived]
  exact prepared_pair_bit sq pp oo j i

def PublicContract : Prop :=
  (∀ sq player opponent i,
    (flip sq player opponent).getLsbD i = true ↔ RawSpec sq player opponent i) ∧
  (∀ sq player opponent, player &&& opponent = 0 →
    flip sq player opponent = NeuralReversi.Flip.value sq player opponent)

theorem publicContract_proven : PublicContract := by
  constructor
  · intro sq player opponent i
    rw [flip_eq_summary]
    exact summary_raw sq player opponent i
  · intro sq player opponent disjoint
    rw [flip_eq_summary]
    exact disjoint_scalar_equality sq player opponent disjoint

theorem flip3_eq (sq0 sq1 sq2 : Square) (player opponent : Word) :
    (newContext player opponent).flip3 sq0 sq1 sq2 =
      (flip sq0 player opponent, flip sq1 player opponent, flip sq2 player opponent) := rfl

theorem flip4_eq (sq0 sq1 sq2 sq3 : Square) (player opponent : Word) :
    (newContext player opponent).flip4 sq0 sq1 sq2 sq3 =
      (flip sq0 player opponent, flip sq1 player opponent,
        flip sq2 player opponent, flip sq3 player opponent) := rfl

end NeuralReversi.Flip.Avx2
