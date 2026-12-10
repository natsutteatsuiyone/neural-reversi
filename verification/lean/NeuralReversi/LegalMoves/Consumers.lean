module
public import NeuralReversi.LegalMoves.Encoding

@[expose] public section

namespace NeuralReversi.LegalMoves.MoveBound

open Bitboard (Bits)
open Bitboard.Moves (legalMovesTarget)
open Std.Tactic.BVDecide.LRAT (IntAction)

def Check35 (proof : Array IntAction) : Prop :=
  Std.Tactic.BVDecide.LRAT.check proof (dimacsFormula 35) = true

def GeneratedWrapperContract : Prop :=
  ∀ proof, Check35 proof → ∀ config (p o : Bits), p &&& o = 0#64 →
    let moves := legalMovesTarget config p o
    (∀ debug, fromGenerated debug moves = .ok ⟨moves⟩) ∧
      ∀ filters, bounded (applyFilters filters ⟨moves⟩)

theorem generatedWrapperContract_proven : GeneratedWrapperContract := by
  intro proof checked config p o disjoint
  have bound := certifiedBoundContract_proven 35 proof (by decide) checked config p o disjoint
  refine ⟨?_, fun filters => filters_bounded filters _ bound⟩
  intro debug
  cases debug
  · exact release_unconditional _
  · exact (debug_success_iff _ _).mpr ⟨rfl, bound⟩

end NeuralReversi.LegalMoves.MoveBound
