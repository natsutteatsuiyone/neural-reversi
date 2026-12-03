import Lean.Data.Json
import NeuralReversi.TranspositionTable.Readback
open Lean NeuralReversi.TranspositionTable

structure Observation where
  workers : List Nat
  words : List Nat
  cut : Nat
  source : Nat
  candidates : List Nat
  deriving FromJson

private def replay (o : Observation) (mode : String) : Except String (List Nat) := do
  unless o.workers.length == 3 && o.words.length == 4 && o.words.head? == some 0 &&
      o.cut ≤ 3 && o.source ≤ 3 && (o.workers ++ o.words).all (· ≤ 1) do
    throw "invalid one-word transcript"
  let words := o.words.map (BitVec.ofNat 64)
  let seen := words[o.source]?.getD 0
  let own := o.workers.zipIdx.filterMap fun (worker, i) => if worker == 0 then some (i + 1) else none
  let lo := ((own.filter (· ≤ o.cut)).getLast?).getD 0
  let hi := (own.find? (o.cut < ·)).getD words.length
  let exact := Readback.candidates words seen lo hi
  unless exact.contains o.source do throw "Lean excluded the semantic source"
  let decoded ← match mode with
    | "step" => pure exact
    | "latestOnly" => pure (exact.filter (· == o.cut))
    | "omitUpper" => pure (Readback.candidates words seen lo words.length)
    | _ => throw "unknown replay policy"
  unless o.candidates == decoded do throw "candidate indices disagree with Lean"
  unless (exact == o.candidates) == (mode == "step") do throw "expected a decoder difference"
  return exact

def main (args : List String) : IO Unit := do
  let [mode,path] := args | throw (IO.userError "expected policy and final TLC state")
  let raw ← IO.FS.readFile path
  let outcome : Except String (List Nat) := do
    let o : Observation ← fromJson? (← Json.parse raw)
    replay o mode
  match outcome with
  | .ok indices => IO.println s!"Lean readers retained {indices}"
  | .error reason => throw (IO.userError reason)
