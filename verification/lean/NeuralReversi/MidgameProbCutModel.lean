module
public import NeuralReversi.EndgameProbCutModel

@[expose] public section

namespace NeuralReversi.MidgameProbCut

def shallowDepth (depth : Nat) : Nat :=
  2 * (depth / 6)

/-- The zero-margin screen offsets for 3 and 7.5 discs at 256 units per disc. -/
def fastScreenOffset (cutNode : Bool) : Int := if cutNode then -1920 else -768

def thresholds (beta verification screen : Int) : EndgameProbCut.Thresholds :=
  EndgameProbCut.thresholds beta verification screen

def nativeThresholds (beta : Int) (verification screen : BitVec 64) : EndgameProbCut.Thresholds :=
  EndgameProbCut.nativeThresholds beta verification screen

end NeuralReversi.MidgameProbCut
