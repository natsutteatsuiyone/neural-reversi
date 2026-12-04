module
public import NeuralReversi.LegalMoves.Encoding
public import NeuralReversi.Eval.MainScratch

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

open Eval.MainScratch

def MobilityByteContract : Prop :=
  ∀ proof, Check35 proof → ∀ config (p o : Bits), p &&& o = 0#64 →
    let mobility := LegalMoves.count ⟨legalMovesTarget config p o⟩
    (BitVec.ofNat 8 mobility).toNat = mobility ∧
      7 * mobility ≤ 245 ∧
      ∀ w : BitVec 8,
        vpmaddwd32 (BitVec.ofNat 32 (BitVec.ofNat 8 mobility).toNat)
          (BitVec.ofInt 32 (preScaledMobilityWeight w)) =
          BitVec.ofInt 32 ((7 * (mobility : Int)) * w.toInt)

theorem mobilityByteContract_proven : MobilityByteContract := by
  intro proof checked config p o disjoint
  have bound := certifiedBoundContract_proven 35 proof (by decide) checked config p o disjoint
  let mobility := LegalMoves.count ⟨legalMovesTarget config p o⟩
  have prep := (prepareContract_proven (fun _ => 0) (fun _ => 0) mobility).2.2 bound
  refine ⟨prep.1, prep.2.1, fun w => ?_⟩
  rw [prep.1]
  have col := mobilityColumnContract_proven mobility w (by omega)
  exact col.2.2.1.trans col.2.2.2

end NeuralReversi.LegalMoves.MoveBound
