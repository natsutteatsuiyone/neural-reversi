module
public import NeuralReversi.Simd.Avx512FlipModel
public import NeuralReversi.Flip.LrmaskModel

@[expose] public section

namespace NeuralReversi.Flip.Avx512
open NeuralReversi.Flip (Square lrmask)
open NeuralReversi.Simd.X86

def loadLeft (sq : Square) : Vec256 := fun lane =>
  (lrmask.get sq).get ⟨lane.val, by omega⟩

def loadRight (sq : Square) : Vec256 := fun lane =>
  (lrmask.get sq).get ⟨4 + lane.val, by omega⟩

def flipPrepared (sq : Square) (pp no zero msb : Vec256) : Word :=
  let rightMask := loadRight sq
  let rightBit := lzcntEpi64 (and256 no rightMask)
  let leftMask := loadLeft sq
  let leftBit := and256 no leftMask
  let leftBit := ternarylogicEpi64 leftBit (subEpi64 zero leftBit) pp 0x80
  let leftFlank := subEpi64 (cmpeqEpi64 leftBit zero) leftBit
  let rightBit := and256 (rawSrlvEpi64 msb rightBit) pp
  let rightFlips := ternarylogicEpi64 (subEpi64 zero rightBit) rightBit rightMask 0x28
  let flips := ternarylogicEpi64 rightFlips leftFlank leftMask 0xf2
  let half := or128 (cast256Si128 flips) (extractI128 flips 1)
  cvtsi128Si64 (or128 half (shuffleEpi32 half 0x4e))

def flip (sq : Square) (player opponent : Word) : Word :=
  let pp := set1Epi64x player
  let no := set1Epi64x (~~~opponent)
  let zero := set1Epi64x 0
  let msb := set1Epi64x 0x8000000000000000#64
  flipPrepared sq pp no zero msb

end NeuralReversi.Flip.Avx512
