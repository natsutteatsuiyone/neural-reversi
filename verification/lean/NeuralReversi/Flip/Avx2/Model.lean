module
public import NeuralReversi.Simd.FlipModel
public import NeuralReversi.Flip.LrmaskModel

@[expose] public section

namespace NeuralReversi.Flip.Avx2
open NeuralReversi.Simd.X86

def loadLeft (sq : Square) : Vec256 := fun lane =>
  (lrmask.get sq).get ⟨lane.val, by omega⟩

def loadRight (sq : Square) : Vec256 := fun lane =>
  (lrmask.get sq).get ⟨4 + lane.val, by omega⟩

def mmFlipPrepared (pp oo : Vec256) (sq : Square) : Vec128 :=
  let rightMask := loadRight sq
  let leftMask := loadLeft sq
  let lo := andnot256 oo leftMask
  let lo := and256 (xor256 (addEpi64 lo (set1Epi64x (-1#64))) lo) leftMask
  let rp := and256 pp rightMask
  let rs := or256 rp (srlvEpi64 rp (setEpi64x 7 9 8 1))
  let lf := andnot256 pp lo
  let leftFlip := andnot256 (cmpeqEpi64 lf lo) lf
  let rs := or256 rs (srlvEpi64 rs (setEpi64x 14 18 16 2))
  let rs := or256 rs (srlvEpi64 rs (setEpi64x 28 36 32 4))
  let re := xor256 (andnot256 oo rightMask) rp
  let rightFlip := andnot256 rs (and256 rightMask (cmpgtEpi64 rp re))
  let flips := or256 rightFlip leftFlip
  or128 (cast256Si128 flips) (extractI128 flips 1)

def flipPrepared (pp oo : Vec256) (sq : Square) : Word :=
  let half := mmFlipPrepared pp oo sq
  cvtsi128Si64 (or128 half (shuffleEpi32 half 0x4e))

structure BoardCtx where
  pp : Vec256
  oo : Vec256

def newContext (player opponent : Word) : BoardCtx :=
  ⟨set1Epi64x player, set1Epi64x opponent⟩

def flip1 (context : BoardCtx) (sq : Square) : Word :=
  flipPrepared context.pp context.oo sq

def BoardCtx.flip3 (context : BoardCtx) (sq0 sq1 sq2 : Square) : Word × Word × Word :=
  (flip1 context sq0, flip1 context sq1, flip1 context sq2)

def BoardCtx.flip4 (context : BoardCtx) (sq0 sq1 sq2 sq3 : Square) :
    Word × Word × Word × Word :=
  (flip1 context sq0, flip1 context sq1, flip1 context sq2, flip1 context sq3)

def flip (sq : Square) (player opponent : Word) : Word :=
  flip1 (newContext player opponent) sq

end NeuralReversi.Flip.Avx2
