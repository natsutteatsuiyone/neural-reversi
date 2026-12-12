module
public import NeuralReversi.Engine.Admission
public import NeuralReversi.Engine.SharedTable

@[expose] public section

namespace NeuralReversi.Engine.SourceCases

def admissionRows : Array String := Id.run do
  let mut rows := #[]
  for cpus in [1, 2, 63, 64, 65, 128] do
    for request in [none, some 0, some 1, some 2, some 63, some 64, some 65, some 128] do
      let input := (request.map toString).getD "default"
      rows := rows.push s!"pool {cpus} {input} {Admission.poolSize cpus request}"
  for empty in [:65] do
    rows := rows.push s!"board {empty} {Admission.accepts empty}"
  for (start, count) in [(0, 3), (2 ^ 64 - 2, 2)] do
    let mut next := start
    for _ in [:count] do
      match Admission.allocate next with
      | some (id, after) =>
        rows := rows.push s!"id {id}"
        next := after
      | none => rows := rows.push "exhausted"
  return rows

def checkAdmission (lines : Array String) : Except String Unit := do
  let expected := admissionRows
  unless lines.size == expected.size do
    throw s!"expected {expected.size} engine admission cases, got {lines.size}"
  for line in lines, row in expected do
    unless line.trimAscii.toString == row do
      throw s!"engine admission mismatch: Rust '{line}', Lean '{row}'"

structure SplitInput where
  diverged : Bool
  hasLast : Bool
  lastMember : Bool
  lastBoard : Bool
  member : Bool
  board : Bool
  alive : Bool
  deriving DecidableEq, Repr

def SplitInput.toState (input : SplitInput) : SharedTable.State :=
  { members := 2
    owner := some 0
    diverged := input.diverged
    lastLeft := if input.hasLast then some (input.lastMember.toNat, input.lastBoard.toNat) else none }

def SplitInput.all : List SplitInput :=
  [false, true].flatMap fun diverged =>
  [false, true].flatMap fun hasLast =>
  [false, true].flatMap fun lastMember =>
  [false, true].flatMap fun lastBoard =>
  [false, true].flatMap fun member =>
  [false, true].flatMap fun board =>
  [false, true].map fun alive =>
    { diverged, hasLast, lastMember, lastBoard, member, board, alive }

def flag (field : String) : Except String Bool :=
  match field with
  | "0" => .ok false
  | "1" => .ok true
  | _ => .error s!"invalid engine flag: {field}"

def checkLine (line : String) : Except String SplitInput := do
  let ["split", diverged, hasLast, lastMember, lastBoard, member, board, alive,
      copied, nextDiverged, calls] := line.trimAscii.toString.splitOn " "
    | throw s!"invalid shared-table case: {line}"
  let input : SplitInput := {
    diverged := ← flag diverged
    hasLast := ← flag hasLast
    lastMember := ← flag lastMember
    lastBoard := ← flag lastBoard
    member := ← flag member
    board := ← flag board
    alive := ← flag alive
  }
  let copied ← flag copied
  let nextDiverged ← flag nextDiverged
  let calls ← flag calls
  let some result := SharedTable.split input.toState 0 input.member.toNat input.board.toNat input.alive
    | throw "same-engine split was rejected by the model"
  unless copied == result.copied && calls == result.copied && nextDiverged == result.state.diverged do
    throw s!"shared-table mismatch: {line}; Lean copy={result.copied}, diverged={result.state.diverged}"
  return input

def check (lines : Array String) : Except String Unit := do
  let seen ← lines.foldlM (fun (seen : List SplitInput) line => do
    let input ← checkLine line
    if seen.contains input then
      throw s!"duplicate shared-table input: {repr input}"
    pure (input :: seen)) []
  if let some missing := SplitInput.all.find? (!seen.contains ·) then
    throw s!"missing shared-table input: {repr missing}"

end NeuralReversi.Engine.SourceCases
