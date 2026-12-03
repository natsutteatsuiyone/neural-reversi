import Lean.Data.Json
import NeuralReversi.TranspositionTable.ReadCut
import NeuralReversi.TranspositionTable.WriterMir

namespace CutBoundaryReplay

open Lean NeuralReversi.TranspositionTable
open ReadCut (minimalCut)

structure Snapshot where
  phase : String
  cutK : Int
  rfClosed : Bool
  session1Drained : Bool
  session2ReadInherited : Bool
  deriving FromJson

private def litmusHB : List (Nat × Nat) := [(0,1),(1,2),(2,6),(3,4),(4,5)]
private def litmusRF : List (Nat × Nat) := [(6,4)]

private def require (p : Bool) (message : String) : Except String Unit :=
  unless p do throw message

private def replay (mode : String) (trace : List Snapshot) : Except String String := do
  let some last := trace.getLast? | throw "empty TLC trace"
  let k : Nat := last.cutK.toNat
  let closedK := minimalCut litmusHB litmusRF 7 k
  let hbOnlyK := minimalCut litmusHB [] 7 k
  let (actions, success) := WriterMir.writeStable false ⟨0, rfl⟩ 0 0 (Packing.unpack false 0) true
  let recorded := if last.session1Drained then actions else actions.take 3
  let drainedOK := (WriterMir.publication id (recorded, success)).isSome
  let cutValid := (k == closedK) && drainedOK
  match mode with
  | "step" =>
    require (last.phase == "done" && cutValid && last.rfClosed && last.session1Drained)
      "normal CutBoundary trace failed Lean RF+HB closure or drained handoff check"
    return s!"normal: cutK={k}, minimalCut={closedK}, drained={drainedOK}, inheritedHit={last.session2ReadInherited}"
  | "hbOnlyCut" =>
    require (k == 6 && hbOnlyK == 6 && closedK == 7 && !cutValid)
      "expected HB-only cut k=6 to violate RF closure and expand to k'=7"
    return s!"hbOnlyCut k={k} rejected (hbOnly={hbOnlyK}, minimalCut expands to {closedK})"
  | "undrainedHandoff" =>
    require (!last.session1Drained && !drainedOK && !cutValid)
      "expected undrained session handoff to be has no complete writer publication"
    return "undrainedHandoff has no complete Lean writer publication"
  | _ => throw s!"unknown mode {mode}"

def main (args : List String) : IO Unit := do
  let [mode,path] := args | throw (IO.userError "expected mode and TLC snapshots")
  let json ← IO.ofExcept (← Json.parse <$> IO.FS.readFile path)
  IO.println (← IO.ofExcept (fromJson? json >>= replay mode))

end CutBoundaryReplay

def main := CutBoundaryReplay.main
