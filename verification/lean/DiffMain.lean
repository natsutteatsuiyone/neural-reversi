module
public import NeuralReversi.RegistryData
public import NeuralReversi.AlignedBuffer.Cleanup
public import NeuralReversi.AlignedBuffer.LargePages
public import NeuralReversi.Aspiration
public import NeuralReversi.Binary64Arithmetic
public import NeuralReversi.Bitboard.DispatchModel
public import NeuralReversi.Board.Counting
public import NeuralReversi.Board.Hash
public import NeuralReversi.Board.InitializationModel
public import NeuralReversi.Board.MovesModel
public import NeuralReversi.Empties
public import NeuralReversi.EndgameSearch.Abdada
public import NeuralReversi.EndgameProbCutModel
public import NeuralReversi.EndgameProgress
public import NeuralReversi.EndgameTiming
public import NeuralReversi.Engine.SourceCases
public import NeuralReversi.Eval.Activations
public import NeuralReversi.Eval.FeatureTransformer.Forward
public import NeuralReversi.Eval.Network
public import NeuralReversi.Eval.SmallNetwork.Forward
public import NeuralReversi.Eval.PatternUpdate.Storage
public import NeuralReversi.Eval.Nrw1
public import NeuralReversi.EvalCache.Publications
public import NeuralReversi.Flip.Dispatch.Model
public import NeuralReversi.Flip.Model
public import NeuralReversi.GameAnalysisModel
public import NeuralReversi.LateMoveReduction
public import NeuralReversi.LazySmp.Schedule
public import NeuralReversi.LazySmp.Voting
public import NeuralReversi.LegalMoves.Encoding
public import NeuralReversi.MidgameAspiration.Arithmetic
public import NeuralReversi.MidgameProbCutModel
public import NeuralReversi.MidgameScoreRange.Domain
public import NeuralReversi.MoveList.BestFirst
public import NeuralReversi.MoveList.GenerationModel
public import NeuralReversi.MoveList.Ordering
public import NeuralReversi.MoveList.Retain
public import NeuralReversi.Obf
public import NeuralReversi.PerftModel
public import NeuralReversi.PrincipalVariation.StackAccessModel
public import NeuralReversi.SearchCounters
public import NeuralReversi.Stability.CutoffModel
public import NeuralReversi.Threading.Placement
public import NeuralReversi.Threading.StopToken
public import NeuralReversi.TimeSettings
public import NeuralReversi.TranspositionTable.Access
public import NeuralReversi.TranspositionTable.LookupCut
public import NeuralReversi.TranspositionTable.Save
public import Std.Tactic.BVDecide.LRAT.Parser

public section

open NeuralReversi NeuralReversi.Bitboard NeuralReversi.Board

private def hexNibble (c : Char) : Except String Nat :=
  let n := c.toNat
  if 48 ≤ n ∧ n ≤ 57 then .ok (n - 48)
  else if 97 ≤ n ∧ n ≤ 102 then .ok (n - 87)
  else if 65 ≤ n ∧ n ≤ 70 then .ok (n - 55)
  else .error "invalid hex digit"

private def decodeHexBytes : List Char → Except String (List UInt8)
  | [] => .ok []
  | high :: low :: rest => do
    let high ← hexNibble high
    let low ← hexNibble low
    let tail ← decodeHexBytes rest
    pure (UInt8.ofNat (16 * high + low) :: tail)
  | [_] => .error "odd hex input length"

private def decodeText (encoded : String) : Except String String := do
  if encoded == "-" then return ""
  let bytes ← decodeHexBytes encoded.toList
  match String.fromUTF8? (ByteArray.mk bytes.toArray) with
  | some text => pure text
  | none => throw "invalid UTF-8 protocol input"

private def encodeText (text : String) : String :=
  String.ofList (text.toUTF8.data.toList.flatMap fun byte =>
    let digit (n : Nat) := Char.ofNat (if n < 10 then 48 + n else 87 + n)
    [digit (byte.toNat / 16), digit (byte.toNat % 16)])

private def parseNat (label field : String) : Except String Nat :=
  match field.toNat? with
  | some n => .ok n
  | none => .error s!"invalid {label}: {field}"

private def parseInt (label field : String) : Except String Int :=
  match field.toInt? with
  | some n => .ok n
  | none => .error s!"invalid {label}: {field}"

private def parseU64 (label field : String) : Except String (BitVec 64) := do
  let n ← parseNat label field
  if n < 2 ^ 64 then pure (BitVec.ofNat 64 n)
  else throw s!"out-of-range {label}: {field}"

private def parseFlag (label field : String) : Except String Bool :=
  match field with
  | "0" => .ok false
  | "1" => .ok true
  | _ => .error s!"invalid {label}: {field}"

private def parseCsv (field : String) : List String :=
  if field == "-" then [] else field.splitOn ","

private def parseSquare (label field : String) : Except String Square.Square := do
  let n ← parseNat label field
  if h : n < 64 then pure ⟨n, h⟩
  else throw s!"square out of range ({label}): {field}"

private def boolBit (b : Bool) : String := if b then "1" else "0"

private structure CaseOutput where
  exitCode : UInt32
  stdout : String := ""
  stderr : String := ""

private def emitCaseOutput (out : CaseOutput) : IO UInt32 := do
  if !out.stdout.isEmpty then
    (← IO.getStdout).putStr out.stdout
  if !out.stderr.isEmpty then
    (← IO.getStderr).putStr out.stderr
  return out.exitCode

private def runCaseFileWith (label : String) (check : String → Except String Unit)
    (expectedCount : Option Nat) (summary : Option String) (path : String) : IO CaseOutput := do
  let cases ← IO.FS.lines path
  match expectedCount with
  | some n =>
    unless cases.size == n do
      throw (IO.userError s!"expected {n} {label} cases, got {cases.size}")
  | none =>
    if cases.isEmpty then throw (IO.userError s!"missing {label} cases")
  for line in cases do
    IO.ofExcept (check line)
  let desc := summary.getD s!"{label} cases"
  return { exitCode := 0, stdout := s!"{cases.size} {desc}, 0 mismatches\n" }

private def runCaseFile (label : String) (check : String → Except String Unit) :
    String → IO CaseOutput :=
  runCaseFileWith label check none none

private def runHeaderCaseFile {α : Type} (label : String)
    (parseHeader : String → Except String (α × (Nat → String)))
    (check : α → String → Except String Unit) (path : String) : IO CaseOutput := do
  let lines ← IO.FS.lines path
  let some header := lines[0]? | throw (IO.userError s!"missing {label} header")
  let (cfg, formatSummary) ← IO.ofExcept (parseHeader header.trimAscii.toString)
  let cases := lines.extract 1 lines.size
  if cases.isEmpty then throw (IO.userError s!"missing {label} cases")
  for line in cases do
    IO.ofExcept (check cfg line)
  return { exitCode := 0, stdout := formatSummary cases.size ++ "\n" }

structure FlipScalarCase where
  sq : Square.Square
  masks : Fin 8 → Flip.Word
  player : Flip.Word
  opponent : Flip.Word
  expected : Flip.Word

private def parseFlipScalarCase (line : String) : Except String FlipScalarCase := do
  let normalized := line.trimAscii.toString.replace "\t" " "
  let fields := (normalized.splitOn " ").filter (· != "")
  let sqField :: wordFields := fields | throw s!"unparsable line: {line}"
  let sq ← parseSquare "flip scalar square" sqField
  let words ← wordFields.mapM (parseU64 "flip scalar word")
  let [m0, m1, m2, m3, m4, m5, m6, m7, player, opponent, expected] := words
    | throw s!"unparsable line: {line}"
  let maskVec : Vector Flip.Word 8 := ⟨#[m0, m1, m2, m3, m4, m5, m6, m7], rfl⟩
  pure { sq, masks := fun d => maskVec.get d, player, opponent, expected }

private def formatFlipOutcome : Except String Flip.Word → String
  | .ok w => toString w.toNat
  | .error msg => s!"error:{msg}"

private def runFlipScalarCases (path : String) : IO CaseOutput := do
  let rawLines ← try
    IO.FS.lines path
  catch err =>
    return { exitCode := 2, stderr := s!"failed to read {path}: {err}\n" }
  let lines := (rawLines.map (·.trimAscii.toString)).filter (· != "")
  let mut mismatches := 0
  let mut errLines : Array String := #[]
  for line in lines do
    let c ← match parseFlipScalarCase line with
      | .ok c => pure c
      | .error msg =>
        return { exitCode := 2, stderr := msg ++ "\n" }
    let maskMismatch? := (List.finRange 8).find? fun d => Flip.mask c.sq d != c.masks d
    let releaseGot := Flip.flip false c.sq c.player c.opponent
    let checkedGot := Flip.flip true c.sq c.player c.opponent
    let matchesExpected := fun
      | .ok w => w == c.expected
      | .error _ => false
    let releaseOk := matchesExpected releaseGot
    let checkedOk := matchesExpected checkedGot
    if maskMismatch?.isSome || !releaseOk || !checkedOk then
      mismatches := mismatches + 1
      if mismatches ≤ 10 then
        if let some d := maskMismatch? then
          errLines := errLines.push s!"square {c.sq.val}: mask[{d.val}] model {(Flip.mask c.sq d).toNat}, Rust {(c.masks d).toNat}"
        if !releaseOk then
          errLines := errLines.push s!"square {c.sq.val}, player {c.player.toNat}, opponent {c.opponent.toNat}: release model {formatFlipOutcome releaseGot}, Rust {c.expected.toNat}"
        if !checkedOk then
          errLines := errLines.push s!"square {c.sq.val}, player {c.player.toNat}, opponent {c.opponent.toNat}: checked model {formatFlipOutcome checkedGot}, Rust {c.expected.toNat}"
  let stderrText := if errLines.isEmpty then "" else String.intercalate "\n" errLines.toList ++ "\n"
  return {
    exitCode := if mismatches == 0 && lines.size > 0 then 0 else 1
    stdout := s!"{lines.size} cases, {mismatches} mismatches\n"
    stderr := stderrText
  }

private def moveCasesHeader (backend : String) :
    Except String (Flip.Dispatch.TargetConfig × (Nat → String)) := do
  let cfg ← match backend with
    | "neon-sha3" => .ok (.aarch64 true true)
    | "neon" => .ok (.aarch64 true false)
    | "avx512" => .ok (.x86_64 ⟨false, true, false⟩)
    | "avx2" => .ok (.x86_64 ⟨false, false, true⟩)
    | "portable" => .ok .other
    | _ => .error s!"unknown move generation backend: {backend}"
  pure (cfg, fun n => s!"{backend}: {n} move generation cases, 0 mismatches")

private def checkMoveCase (cfg : Flip.Dispatch.TargetConfig) (line : String) :
    Except String Unit := do
  let ws ← (line.trimAscii.toString.splitOn " ").mapM (parseU64 "move generation word")
  let [p, o, rustLegal, rustCombined, rustPotential] := ws
    | throw s!"invalid move generation case: {line}"
  let legal := Moves.legalMovesTarget cfg p o
  let (combined, potential) := Moves.legalMovesAndPotentialTarget cfg p o
  unless (legal, combined, potential) == (rustLegal, rustCombined, rustPotential) do
    throw s!"move generation mismatch: {line}; model {legal.toNat} {combined.toNat} {potential.toNat}"

open NeuralReversi.Eval.Activations in
private def activationBackend (name : String) : Except String Backend :=
  match name with
  | "scalar" => .ok .scalar
  | "avx2" => .ok .avx2
  | "avx512" => .ok .avx512
  | "neon" => .ok .neon
  | _ => .error s!"unknown activation backend: {name}"

open NeuralReversi.Eval.Activations in
private def activationHeader (header : String) : Except String (Backend × (Nat → String)) := do
  let backend ← activationBackend header
  pure (backend, fun n => s!"{header}: {n} activation cases, 0 mismatches")

private def parseActivationValues (text : String) : Except String (Array Int) :=
  ((text.splitOn " ").filter (· != "")).toArray.mapM (parseInt "activation value")

open NeuralReversi.Eval.Activations in
private def checkActivationCase (backend : Backend) (line : String) : Except String Unit := do
  let compare (lanes : Nat) (output : (Nat → Int) → Nat → Int) (order : Nat → Nat)
      (input result indices : String) : Except String Unit := do
    let xs ← parseActivationValues input
    let ys ← parseActivationValues result
    let stored ← parseActivationValues indices
    unless xs.size == lanes && ys.size == 2 * lanes && stored.size == 2 * lanes do
      throw s!"wrong paired activation length: {line}"
    unless xs.all (fun n => -(2^31) ≤ n && n < 2^31) do throw s!"input outside i32 domain: {line}"
    for i in [:2 * lanes] do
      let want := output (fun j => xs[j]!) i
      unless stored[i]! == Int.ofNat (order i) && ys[i]! == want do
        throw s!"paired activation mismatch at {i}: Rust index {stored[i]!}, value {ys[i]!}; model index {order i}, value {want}: {line}"
  match line.trimAscii.toString.splitOn "|" with
  | ["a16", input, result, indices] =>
    compare 16 (paired16Output backend) (paired16StoreOrder backend) input result indices
  | ["a32", input, result, indices] =>
    compare 32 (paired32Output backend) (paired32StoreOrder backend) input result indices
  | _ => throw s!"invalid activation case: {line}"

private def syntheticMix (row unit salt : Nat) : Nat :=
  let h := (row * 0x9E3779B1 + unit * 0x85EBCA77 + salt * 0xC2B2AE3D) % 2 ^ 32
  let h := h ^^^ (h >>> 15)
  let h := (h * 0x2C1B3C6D) % 2 ^ 32
  h ^^^ (h >>> 12)

private def syntheticWeight (salt unit row : Nat) : Int :=
  let h := syntheticMix row unit salt
  if h % 16 == 0 then
    let byte := (h >>> 8) % 256
    if byte < 128 then Int.ofNat byte else Int.ofNat byte - 256
  else Int.ofNat ((h >>> 8) % 31) - 15

private def syntheticBias (salt unit : Nat) : Int :=
  if unit % 16 == 5 then 32760 - Int.ofNat unit
  else if unit % 16 == 11 then -32768 + 3 * Int.ofNat unit
  else Int.ofNat ((syntheticMix (2 ^ 20) unit salt >>> 4) % 240) - 60

private def backendHeader (label : String) (header : String) :
    Except String (Unit × (Nat → String)) := do
  unless ["avx512", "avx2", "neon", "scalar"].contains header do
    throw s!"invalid {label} backend: {header}"
  pure ((), fun n => s!"{header}: {n} {label} cases, 0 mismatches")

/-- Plain feature rows of the eight symmetric images of a board. -/
private def symmetricRows (b : Board) : Array (List Nat) :=
  let inverses := (Array.range 8).map fun sym => (Array.range 64).map fun image =>
    ((List.range 64).find? fun q => Eval.FeatureTransformer.symSquare sym q == image).getD 0
  let images (sym q : Nat) : Nat :=
    (Eval.PatternUpdate.digit b ((inverses.getD sym #[]).getD q 0)).toNat
  (Array.range 8).map fun sym => Eval.FeatureTransformer.plainRows (images sym)

/-- `boardViews` of one synthetic unit over precomputed image rows. -/
private def unitAccumulators (rows : Array (List Nat)) (salt unit : Nat) (view : Nat → Nat) :
    List Int :=
  (List.range 8).map fun v =>
    Eval.FeatureTransformer.accumulate (syntheticWeight salt unit) (syntheticBias salt unit)
      (rows.getD (view v) [])

open Eval.FeatureTransformer in
private def checkFeatureTransformerCase (_ : Unit) (line : String) : Except String Unit := do
  let [player, opponent, main, small] := line.trimAscii.toString.splitOn " "
    | throw s!"malformed feature transformer case: {line}"
  let b : Board := ⟨← parseU64 "feature bitboard" player, ← parseU64 "feature bitboard" opponent⟩
  let rows := symmetricRows b
  let mainExpected := (List.range 64).map fun u =>
    mainOutput (unitAccumulators rows (u / 32) (u % 32) id)
  let smallExpected := (List.range 16).map fun u =>
    smallOutput (unitAccumulators rows 2 u smallView)
  let values (text : String) := (text.splitOn ",").mapM (parseNat "feature transformer output")
  unless (← values main) == mainExpected do
    throw s!"main feature transformer differs: model {mainExpected} in {line}"
  unless (← values small) == smallExpected do
    throw s!"small feature transformer differs: model {smallExpected} in {line}"

private def signedBits (bits n : Nat) : Int :=
  let value := n % 2 ^ bits
  if value < 2 ^ (bits - 1) then Int.ofNat value else Int.ofNat value - Int.ofNat (2 ^ bits)

private def denseWeight (full : Bool) (salt stack index : Nat) : Int :=
  let h := syntheticMix index stack salt
  if full then signedBits 8 (h >>> 8) else Int.ofNat ((h >>> 8) % 33) - 16

private def denseBias (salt stack row : Nat) : Int :=
  Int.ofNat ((syntheticMix row stack salt >>> 4) % 8001) - 4000

private def headBias (salt head : Nat) : Int :=
  let h := syntheticMix 0 head salt
  if head % 10 == 0 then 2147483647 - Int.ofNat (h % 1000)
  else if head % 10 == 1 then Int.ofNat (h % 1000) - 2147483648
  else Int.ofNat ((h >>> 4) % 200001) - 100000

private def headWeight (salt head index : Nat) : Int :=
  let h := syntheticMix index head salt
  if head % 6 == 0 then signedBits 16 (h >>> 8) else Int.ofNat ((h >>> 8) % 401) - 200

open Eval in
private def checkNetworkCase (_ : Unit) (line : String) : Except String Unit := do
  let [player, opponent, ply, main, small] := line.trimAscii.toString.splitOn " "
    | throw s!"malformed network case: {line}"
  let b : Board := ⟨← parseU64 "network bitboard" player, ← parseU64 "network bitboard" opponent⟩
  let ply ← parseNat "network ply" ply
  unless ply < 60 do throw s!"network ply out of range: {line}"
  let rows := symmetricRows b
  let l1 := (Array.range 1024).map (denseWeight (ply % 2 == 1) 100 ply)
  let l2 := (Array.range 1024).map (denseWeight (ply / 2 % 2 == 1) 102 ply)
  let out := (Array.range 160).map (headWeight 105 ply)
  let stack : LayerStack.Weights :=
    { l1Bias := denseBias 101 ply
      l1 := fun i => l1.getD i 0
      l2Bias := denseBias 103 ply
      l2 := fun i => l2.getD i 0
      outBias := headBias 104 ply
      out := fun i => out.getD i 0 }
  -- `Network.evaluate` with its `l1Input` bytes computed once per case.
  let input := (Array.range 64).map (Network.l1Input fun u =>
    unitAccumulators rows (if u < 32 then 0 else 1 + ply / 10) (u % 32) id)
  let mainExpected := LayerStack.score stack fun i => input.getD i 0
  unless (← parseInt "network score" main) == mainExpected do
    throw s!"main network differs: model {mainExpected} in {line}"
  if ply < 30 ∨ ply ≥ 50 then
    unless small == "-" do throw s!"unexpected small network score: {line}"
  else
    let head := ply - 30
    let hidden := (Array.range 16).map fun u =>
      FeatureTransformer.smallOutput
        (unitAccumulators rows 10 u FeatureTransformer.smallView)
    let smallExpected := SmallNetwork.reference (fun u => hidden.getD u 0)
      (headWeight 107 head) (headBias 106 head)
    unless (← parseInt "small network score" small) == smallExpected do
      throw s!"small network differs: model {smallExpected} in {line}"

open NeuralReversi.EndgameTiming in
private def checkEndgameTimingCase (line : String) : Except String Unit := do
  let values ← (line.trimAscii.toString.splitOn " ").mapM (parseU64 "timing value")
  let [elapsed, budget, factorBits, elapsedBits, budgetBits, productBits, permits] := values
    | throw s!"invalid endgame timing case: {line}"
  let some factor := decode factorBits
    | throw s!"unsupported negative factor: {line}"
  unless decode elapsedBits = some (.finite (castUnits elapsed.toNat)) do
    throw s!"elapsed cast disagrees with the binary64 model: {line}"
  unless decode budgetBits = some (.finite (castUnits budget.toNat)) do
    throw s!"budget cast disagrees with the binary64 model: {line}"
  unless decode productBits = some (elapsedProduct elapsed.toNat factor) do
    throw s!"projected time disagrees with the binary64 model: {line}"
  unless permits.toNat = (if underBudget budget.toNat elapsed.toNat factor then 1 else 0) do
    throw s!"budget decision disagrees with the binary64 model: {line}"

private def timeModeOutput : TimeSettings.Mode → String
  | .infinite => "infinite"
  | .byoyomi time => s!"byo {time}"
  | .fischer main increment => s!"fischer {main} {increment}"
  | .japaneseByo main time => s!"japanese {main} {time}"

private def checkTimeSettingsCase (line : String) : Except String Unit := do
  let [input, fields, initial, perMove] := line.trimAscii.toString.splitOn "|"
    | throw s!"malformed time settings case: {line}"
  let parameters ← (input.splitOn " ").mapM (parseNat "time setting")
  let [main, extra, stones, remaining, left] := parameters
    | throw s!"malformed time settings input: {input}"
  let settings := TimeSettings.fromGtpSecs main extra stones
  let (bank, period, encodedStones) := TimeSettings.gtpFields settings
  let enabled := boolBit (TimeSettings.enabled settings)
  let expected := s!"{enabled} {bank} {period} {encodedStones}"
  let expectedInitial := timeModeOutput (TimeSettings.initialMode settings)
  let expectedMove := timeModeOutput (TimeSettings.moveMode remaining left settings)
  unless fields == expected && initial == expectedInitial && perMove == expectedMove do
    throw s!"time settings differ: {line}, Lean returned {expected}|{expectedInitial}|{expectedMove}"

private def fixedEndgameHeader (header : String) : Except String (Unit × (Nat → String)) := do
  let expected := String.intercalate " " (EndgameProgress.ladder.map toString)
  unless header == expected do
    throw s!"Rust endgame ladder differs: {header}, expected {expected}"
  pure ((), fun n => s!"{n} fixed endgame cases, 0 mismatches")

private def checkFixedEndgameCase (line : String) : Except String Unit := do
  let fields := line.trimAscii.toString.splitOn " "
  let [empties, firstCap, secondCap, d1, d2, d3, d4, d5, result] := fields
    | throw s!"malformed fixed endgame case: {line}"
  let values ← [empties, firstCap, secondCap, d1, d2, d3, d4, d5].mapM fun field => do
    let n ← parseNat "fixed endgame value" field
    if n < 2 ^ 32 then pure n else throw s!"outside u32 range: {field}"
  let [empties, firstCap, secondCap, d1, d2, d3, d4, d5] := values
    | throw s!"invalid fixed endgame case: {line}"
  let observed ← if result == "-" then pure none else some <$> parseNat "endgame result" result
  let depths := [d1, d2, d3, d4, d5]
  let expected := EndgameProgress.endSelectivity (min firstCap secondCap)
    (fun step => depths[step - 1]?.getD 0) empties
  unless observed == expected do
    throw s!"fixed endgame cutoff differs: {line}, Lean returned {expected}"

private def checkGameAnalysisCase (line : String) : Except String Unit := do
  let [input, outcome, progress] := line.trimAscii.toString.splitOn "|"
    | throw s!"malformed game analysis case: {line}"
  let [player, opponent, history, cancellation, mode] := input.splitOn " "
    | throw s!"malformed game analysis input: {input}"
  let p ← parseU64 "player bits" player
  let o ← parseU64 "opponent bits" opponent
  let cancelAt ← parseNat "cancellation poll" cancellation
  let moves ← (parseCsv history).mapM fun token => do
    if token == "p" then return GameAnalysis.Action.pass
    return GameAnalysis.Action.play (← parseSquare "game analysis action" token)
  let board : Board := ⟨p, o⟩
  let probe : GameAnalysis.Search :=
    fun _ searched =>
      if mode == "error" then .error "fixture"
      else
        let player := (playerCount searched).toNat
        let opponent := (opponentCount searched).toNat
        let index := 3 * player + opponent
        let first : Square.Square := ⟨index % 64, Nat.mod_lt _ (by decide)⟩
        let next : Square.Square := ⟨(index + 17) % 64, Nat.mod_lt _ (by decide)⟩
        let score : BitVec 32 := if mode == "invalid" then 0x80000000#32
          else BitVec.ofInt 32 (64 * ((player : Int) - opponent) + 17)
        .ok ⟨⟨score⟩, first, [first, next]⟩
  let model := GameAnalysis.reportGame ⟨false, false⟩ ⟨false, false, false⟩
    (fun index => probe (index.getD 0)) (fun poll => decide (cancelAt ≤ poll)) board moves
  let (expected, emitted) := match model with
    | .error (.illegalMove square) => (s!"illegal:{square.val}", "")
    | .error (.illegalMoveAt index square) => (s!"illegal:{index}:{square.val}", "")
    | .error .passWithLegalMoves => ("pass-with-moves", "")
    | .error .passAfterGameOver => ("pass-after-game", "")
    | .ok report =>
      let status := match report.outcome with
        | .complete | .cancelled => "ok"
        | .searchError message => s!"search:{message}"
        | .invalidScore raw => s!"invalid:{raw}"
      let encoded := report.progress.map fun move =>
        let pv := String.intercalate "," (move.pv.map fun square => toString square.val)
        s!"{move.index},{move.best},{move.played},{move.loss},{move.bestMove.val}:{pv}"
      (status, String.intercalate ";" encoded)
  unless outcome == expected && progress == emitted do
    throw s!"game analysis disagrees: {line}, Lean returned {expected}|{emitted}"

private def obfOption {α : Type} [ToString α] (value : Option α) : String :=
  value.map toString |>.getD "-"

private def observeObf : Except Obf.Error (Option Obf.Position) → String
  | .ok none => "blank"
  | .ok (some pos) =>
    let white := boolBit (pos.side == .white)
    let passing := boolBit (Obf.isPass pos)
    let expected := obfOption (Obf.expectedScore pos)
    let best := String.intercalate "," ((Obf.bestMoves pos).map (fun sq => toString sq.val))
    let scores := String.intercalate "," ((List.finRange 64).map fun sq =>
      s!"{obfOption (Obf.scoreOf pos sq)}:{obfOption (Obf.rankOf pos sq)}")
    s!"ok {pos.board.player.toNat} {pos.board.opponent.toNat} {white} {passing} {expected}|{best}|{scores}"
  | .error error =>
    let category := match error with
      | .nonAsciiHeader _ => "non-ascii"
      | .shortHeader _ => "short"
      | .invalidSide _ => "side"
      | .invalidBoard _ => "board"
      | .invalidSegment _ => "segment"
      | .invalidMove _ _ => "move"
      | .invalidScore _ _ => "score"
    let cause := (error.sourceMessage.map encodeText).getD "-"
    s!"error {category}|{encodeText error.message}|{cause}"

private def checkObfCase (line : String) : Except String Unit := do
  let input :: observed := line.trimAscii.toString.splitOn "|"
    | throw s!"malformed OBF comparison: {line}"
  let text ← decodeText input
  let predicted := observeObf (Obf.parse text)
  unless (String.intercalate "|" observed) == predicted do
    throw s!"OBF disagrees on {repr text}: Rust returned {String.intercalate "|" observed}, Lean returned {predicted}"

private def checkPerftCase (line : String) : Except String Unit := do
  let [depthField, leavesField] := line.trimAscii.toString.splitOn " "
    | throw s!"malformed perft case: {line}"
  let depth ← parseNat "perft depth" depthField
  let leaves ← parseNat "perft leaves" leavesField
  unless depth ≤ 6 do throw s!"perft depth out of range: {line}"
  let predicted := Perft.countRaw ⟨false, false⟩ ⟨false, false, false⟩ Board.newBoard depth
  unless predicted == leaves do
    throw s!"perft disagrees at depth {depth}: Rust returned {leaves}, Lean returned {predicted}"

private def emptiesOutput (s : Empties.State) : String :=
  String.intercalate " " (toString s.count.toNat :: (Empties.squares s.mask).map (fun sq => toString sq.val))

private def checkEmptiesCase (line : String) : Except String Unit := do
  let input :: observed := line.trimAscii.toString.splitOn "|" | throw "missing empties input"
  let [empty, removed] := input.splitOn " " | throw s!"malformed empties input: {input}"
  let bits ← parseU64 "empty mask" empty
  let n ← parseNat "removed square" removed
  let state : Empties.State := ⟨Empties.encode bits, BitVec.ofNat 32 (Empties.squares (Empties.encode bits)).length⟩
  let odd := Empties.oddQuadrants bits
  let initial := [emptiesOutput state, toString odd.toNat]
  let expected ← if fits : n < 64 then do
    let sq : Square.Square := ⟨n, fits⟩
    unless bits.getLsbD n do throw s!"removed square is not empty: {input}"
    let child := bits &&& ~~~Bitboard.squareMask sq
    pure (initial ++ [emptiesOutput (state.without sq), toString (odd ^^^ Empties.quadrant sq).toNat,
      toString (Empties.oddQuadrants child).toNat])
  else if n == 64 && bits == 0 then pure initial
  else throw s!"invalid empties action: {input}"
  unless observed == expected do
    throw s!"empties differ for {input}: Lean returned {String.intercalate "|" expected}"

private def counterSnapshotOutput (enabled : Bool) (s : SearchCounters.Snapshot) : String :=
  let stats := if enabled then (List.finRange 10).map (fun i => (s.stats i).toNat) else []
  String.intercalate " " ((s.nodes.toNat :: stats).map toString)

private def checkCounterCase (line : String) : Except String Unit := do
  let input :: observed := line.trimAscii.toString.splitOn "|" | throw "missing counter case input"
  let [flag, nodes, otherNodes, mask, otherMask] := input.splitOn " "
    | throw s!"invalid counter case input: {input}"
  let enabled ← parseFlag "counter flag" flag
  let nodes ← parseU64 "counter nodes" nodes
  let otherNodes ← parseU64 "counter nodes" otherNodes
  let mask ← parseNat "counter mask" mask
  let otherMask ← parseNat "counter mask" otherMask
  unless mask < 1024 && otherMask < 1024 do
    throw s!"counter input out of range: {input}"
  let incremented (mask : Nat) := (List.finRange 10).foldl (fun state (i : Fin 10) =>
    if mask.testBit i.val then SearchCounters.increment enabled state i else state) (fun _ => 0)
  let current := SearchCounters.withNodes enabled nodes (incremented mask)
  let other := SearchCounters.withNodes enabled otherNodes (incremented otherMask)
  let total := SearchCounters.merge enabled current other
  let updated := SearchCounters.withNodes enabled current.nodes total.stats
  let delta := if enabled then counterSnapshotOutput enabled (SearchCounters.deltaSince total current) else "-"
  let expected := [counterSnapshotOutput enabled current, counterSnapshotOutput enabled total,
    counterSnapshotOutput enabled updated, delta]
  unless observed == expected do
    throw s!"search counters differ for {input}: Rust returned {observed}, Lean returned {expected}"

private def checkBoardHashCase (line : String) : Except String Unit := do
  let [endian, player, opponent, observed] := line.trimAscii.toString.splitOn " "
    | throw s!"invalid board hash case: {line}"
  let bigEndian ← parseFlag "board hash endianness" endian
  let board : Board := ⟨← parseU64 "board hash player" player, ← parseU64 "board hash opponent" opponent⟩
  let observed ← parseU64 "board hash value" observed
  let predicted := Board.Hash.hash bigEndian board
  unless predicted == observed do
    throw s!"board hash comparison failed: {line}, Lean returned {predicted.toNat}"

private def parseStopAction (input : String) : Except String Threading.StopToken.FixtureAction := do
  if input == "s" then return .stop
  let [verb, poolCode] := input.toList | throw s!"invalid stop action: {input}"
  let pool : Fin 2 ← match poolCode with
    | '0' => pure 0
    | '1' => pure 1
    | _ => throw s!"invalid stop pool: {input}"
  match verb with
  | 'b' => pure (.begin pool)
  | 'a' => pure (.attach pool)
  | 'd' => pure (.detach pool)
  | _ => throw s!"invalid stop action: {input}"

private def checkStopTimeline (state : Threading.StopToken.FixtureState) :
    List String → Except String Unit
  | [] => .ok ()
  | action :: bits :: rest => do
    let step ← parseStopAction action
    let next ← Threading.StopToken.fixtureStep state step
    let expected := Threading.StopToken.fixtureBits next
    unless bits.toNat? == some expected do
      throw s!"stop action {action}: native abort bits {bits}, Lean abort bits {expected}"
    checkStopTimeline next rest
  | _ => .error "missing observed stop bits"

private def checkStopTokenCase (line : String) : Except String Unit :=
  (checkStopTimeline Threading.StopToken.fixtureStart (line.trimAscii.toString.splitOn " ")).mapError
    fun error => s!"{error} in {line}"

private def runEngineAdmissionCases (path : String) : IO CaseOutput := do
  let rows ← IO.FS.lines path
  IO.ofExcept (Engine.SourceCases.checkAdmission rows)
  return { exitCode := 0, stdout := s!"{rows.size} engine admission cases, 0 mismatches\n" }

private def runEngineSharedTableCases (path : String) : IO CaseOutput := do
  IO.ofExcept (Engine.SourceCases.check (← IO.FS.lines path))
  return { exitCode := 0, stdout := "128 engine shared-table cases, 0 mismatches\n" }

private def checkRootEpochCase (line : String) : Except String Unit := do
  let [previous, active, idle] ← (line.trimAscii.toString.splitOn " ").mapM (parseU64 "epoch") |
    throw s!"invalid root epoch case: {line}"
  let next := EndgameSearch.Abdada.publish previous
  unless active == next && idle == EndgameSearch.Abdada.retire next do
    throw s!"root epoch disagrees with Rust: {line}"

private def checkInFlightCase (line : String) : Except String Unit := do
  let fields := (line.trimAscii.toString.splitOn " ").toArray
  unless fields.size ≥ 6 && (fields.size - 6) % 9 == 0 do
    throw s!"malformed in-flight case: {line}"
  let hashes ← (fields.extract 0 6).mapM (parseNat "in-flight hash")
  let bucketOf (table : List (Nat × List Nat)) (hash : Nat) : List Nat :=
    (List.lookup (EndgameSearch.Abdada.InFlight.bucketOf hash) table).getD [0, 0, 0, 0]
  let store (table : List (Nat × List Nat)) (hash : Nat) (bucket : List Nat) :=
    (EndgameSearch.Abdada.InFlight.bucketOf hash, bucket) :: table
  let mut table : List (Nat × List Nat) := []
  let mut claims : Array (Nat × EndgameSearch.Abdada.InFlight.Outcome) := #[]
  for op in [0:(fields.size - 6) / 9] do
    let base := 6 + 9 * op
    let operand ← parseNat "in-flight operand" fields[base + 1]!
    let mut acquired := "1"
    match fields[base]! with
    | "F" =>
      let hash := hashes[operand]!
      let (bucket, outcome) := EndgameSearch.Abdada.InFlight.claimFresh (bucketOf table hash) hash
      table := store table hash bucket
      if outcome == .busy then acquired := "0" else claims := claims.push (hash, outcome)
    | "E" =>
      let hash := hashes[operand]!
      let (bucket, outcome) := EndgameSearch.Abdada.InFlight.enter (bucketOf table hash) hash
      table := store table hash bucket
      claims := claims.push (hash, outcome)
    | "R" =>
      let some (hash, outcome) := claims[operand]? |
        throw s!"in-flight release of an unknown claim in {line}"
      table := store table hash
        (EndgameSearch.Abdada.InFlight.release (bucketOf table hash) hash outcome)
    | other => throw s!"invalid in-flight operation {other} in {line}"
    unless fields[base + 2]! == acquired do
      throw s!"in-flight outcome of operation {op} differs from Lean {acquired} in {line}"
    for way in [0:6] do
      let count ← parseNat "in-flight count" fields[base + 3 + way]!
      let hash := hashes[way]!
      unless count == EndgameSearch.Abdada.InFlight.activeCount (bucketOf table hash) hash do
        throw s!"in-flight count of hash {way} differs after operation {op} in {line}"

private def checkAncestorCase (line : String) : Except String Unit := do
  let head :: tokens := line.trimAscii.toString.splitOn " " |
    throw s!"malformed ancestor case: {line}"
  unless head == "A" do throw s!"malformed ancestor case: {line}"
  let mut entries : List (Nat × Int) := []
  let mut frames : List (Option Nat) := []
  let mut reason : Option EndgameSearch.Abdada.UnwindReason := none
  let mut nextCheck := 1024
  let mut table : List (Nat × Int) := []
  for token in tokens do
    match token.splitOn "," with
    | ["N"] => frames := none :: frames
    | ["S", hash, score] =>
      let hash ← parseNat "ancestor hash" hash
      let score ← parseInt "ancestor score" score
      table := (hash, score) :: table
    | ["P", hash, beta, tracked] =>
      let hash ← parseNat "ancestor hash" hash
      let beta ← parseInt "ancestor beta" beta
      let tracked ← parseFlag "ancestor mark" tracked
      let mark := if entries.length < 32 then some entries.length else none
      unless tracked == mark.isSome do throw s!"ancestor capacity differs in {line}"
      if mark.isSome then entries := entries ++ [(hash, beta)]
      frames := mark :: frames
    | ["T", flag] | ["F", flag] =>
      let stack := (⟨entries.length, reason⟩ : EndgameSearch.Abdada.Stack)
      reason := (if token.startsWith "T," then EndgameSearch.Abdada.triggerSpeculation stack
                 else EndgameSearch.Abdada.clearSpeculation stack).reason
      unless (← parseFlag "unwinding" flag) == reason.isSome do
        throw s!"speculation cutoff differs in {line}"
    | ["C", nodes, due, flag] =>
      let nodes ← parseNat "ancestor nodes" nodes
      let due ← parseFlag "ancestor check due" due
      unless due == decide (nodes ≥ nextCheck) do throw s!"ancestor check interval differs in {line}"
      if due then nextCheck := nodes + (if entries.length ≥ 8 then 2048 else 1024)
      let flag ← parseFlag "ancestor cut" flag
      let eligible := entries.map fun (hash, beta) =>
        (List.lookup hash table).filter fun score => decide (beta ≤ score)
      let found := if due then EndgameSearch.Abdada.firstCut 0 eligible else none
      unless flag == found.isSome do throw s!"ancestor cut differs in {line}"
      if found.isSome then reason := found
    | ["O", delivered] =>
      let mark :: rest := frames | throw s!"ancestor pop without a frame in {line}"
      let (next, score) :=
        EndgameSearch.Abdada.pop (⟨entries.length, reason⟩ : EndgameSearch.Abdada.Stack) mark
      let expected := match score with
        | some score => toString score
        | none => "-"
      unless delivered == expected do
        throw s!"ancestor delivery differs: native {delivered}, Lean {expected} in {line}"
      frames := rest
      entries := entries.take next.len
      reason := next.reason
    | _ => throw s!"invalid ancestor step {token} in {line}"

private def checkSpeculationGuessCase (line : String) : Except String Unit := do
  let [alpha, beta, guess] := line.trimAscii.toString.splitOn " " |
    throw s!"malformed speculation guess case: {line}"
  let alpha ← parseInt "speculation bound" alpha
  let beta ← parseInt "speculation bound" beta
  let expected := match EndgameSearch.Abdada.speculationGuess alpha beta with
    | some score => toString score
    | none => "-"
  unless guess == expected do
    throw s!"speculation guess differs: native {guess}, Lean {expected} in {line}"

private def checkLmrCase (line : String) : Except String Unit := do
  let (expected, actual) ← match line.splitOn " " with
    | ["log", index, value] =>
      let i ← parseNat "LMR natural number" index
      unless i ≤ 60 do throw s!"invalid LMR log index: {line}"
      pure (LateMoveReduction.logAt i, ← parseNat "LMR natural number" value)
    | ["curve", depth, ordinal, value] =>
      pure (LateMoveReduction.curve (← parseNat "LMR natural number" depth)
        (← parseNat "LMR natural number" ordinal), ← parseNat "LMR natural number" value)
    | ["reduce", depth, ordinal, total, flags, alpha, value, staticEval, result] =>
      let bits ← parseNat "LMR natural number" flags
      unless bits < 32 do throw s!"invalid LMR flags: {line}"
      let node : LateMoveReduction.Node :=
        ⟨← parseNat "LMR natural number" depth, ← parseNat "LMR natural number" ordinal,
          ← parseNat "LMR natural number" total, bits.testBit 4, bits.testBit 3, bits.testBit 0,
          bits.testBit 1⟩
      let se : Option Int ← if staticEval == "-" then pure none
        else pure (some (← parseInt "LMR integer" staticEval))
      let resultLean :=
        LateMoveReduction.scheduled node (bits.testBit 2)
          (← parseInt "LMR integer" alpha) (← parseInt "LMR integer" value) se
      pure (resultLean, ← parseNat "LMR natural number" result)
    | _ => throw s!"malformed LMR case: {line}"
  unless actual == expected do
    throw s!"LMR result differs: native {actual}, Lean {expected} in {line}"

private def checkLargePageCase (line : String) : Except String Unit := do
  let [width, bytes, boundary, flags, allocated, requested, observed] := line.splitOn " " |
    throw s!"malformed Windows large-page case: {line}"
  let bits ← parseNat "pointer width" width
  let size ← parseNat "request size" bytes
  let page ← parseNat "page size" boundary
  let mask ← parseNat "reply flags" flags
  unless (bits == 32 || bits == 64) && size < 2 ^ bits && page < 2 ^ bits && mask < 64 do
    throw s!"out-of-range Windows large-page case: {line}"
  let reply : LargePages.WindowsReply :=
    ⟨mask.testBit 0, mask.testBit 1, mask.testBit 2, mask.testBit 3, mask.testBit 4, mask.testBit 5⟩
  let (ok, calls) := LargePages.windowsRun (LargePages.requestSize bits size page) reply true
  let actualBytes := calls.findSome? fun
    | .alloc size => some size
    | _ => none
  let code : LargePages.WindowsCall → Char
    | .openToken => 'o'
    | .lookup => 'l'
    | .enable => 'a'
    | .lastError => 'e'
    | .alloc _ => 'v'
    | .restore changed => if changed then 's' else 'r'
    | .close => 'c'
    | .free => 'f'
  let trace := if calls.isEmpty then "-" else String.ofList (calls.map code)
  unless allocated == boolBit ok &&
      requested == (actualBytes.map toString).getD "-" && observed == trace do
    throw s!"Windows large-page outcome differs: Lean {ok}, {actualBytes}, {trace} in {line}"

private def parseHexBytes (text : String) : Except String (List Nat) := do
  let digit (c : Char) : Except String Nat :=
    if '0' ≤ c ∧ c ≤ '9' then pure (c.toNat - 48)
    else if 'a' ≤ c ∧ c ≤ 'f' then pure (c.toNat - 87)
    else throw s!"invalid hex digit: {c}"
  let rec pairs : List Char → Except String (List Nat)
    | hi :: lo :: rest => do pure (((← digit hi) * 16 + (← digit lo)) :: (← pairs rest))
    | [] => pure []
    | [_] => throw "odd number of hex digits"
  if text == "-" then pure [] else pairs text.toList

open Eval.Nrw1 in
private def checkNrw1Case (line : String) : Except String Unit := do
  let [layout, hex, outcome] := line.trimAscii.toString.splitOn " "
    | throw s!"malformed NRW1 case: {line}"
  let fields ← if layout == "-" then pure [] else (layout.splitOn ",").mapM fun item => do
    let count ← parseNat "NRW1 element count" (String.ofList (item.toList.drop 1))
    match item.toList.head? with
    | some 'b' => pure (Field.riceI8 count)
    | some 'w' => pure (Field.riceI16 count)
    | some 'd' => pure (Field.rawI32 count)
    | _ => throw s!"invalid NRW1 field: {item}"
  let row (values : List Int) : String :=
    if values.isEmpty then "-" else ",".intercalate (values.map toString)
  let expected := match load fields (← parseHexBytes hex) with
    | .ok tensors => "ok:" ++ ";".intercalate (tensors.map row)
    | .error .eof => "eof"
    | .error .invalid => "invalid"
  unless expected == outcome do
    throw s!"NRW1 load differs: Lean {expected.take 80} in {line.take 400}"

private def checkMoveStorageCase (line : String) : Except String Unit := do
  match line.splitOn " " with
  | ["order", values, sorted, selected, leaf] =>
    let scores ← (parseCsv values).mapM fun token => do
      let value ← parseInt "ordering value" token
      unless -2147483648 ≤ value && value ≤ 2147483647 do throw s!"out-of-range score: {line}"
      pure (Int32.ofInt value)
    let ids := List.range scores.length
    let input := ids.zip scores
    let sorted ← (parseCsv sorted).mapM (parseNat "move storage integer")
    let best ← (parseCsv selected).mapM (parseNat "move storage integer")
    let expected := MoveList.Ordering.sortByKeyDesc (fun row => row.2.toInt) input
    let expectedBest := (MoveList.BestFirst.ordered Prod.snd input).map Prod.fst
    if scores.length ≤ 13 then
      let leafIds ← (parseCsv leaf).mapM (parseNat "pre-leaf move")
      unless leafIds == expectedBest do throw s!"pre-leaf selection differs: {line}"
    else unless leaf == "skip" do throw s!"pre-leaf capacity differs: {line}"
    if scores.length ≤ 3 then
      unless sorted == expected.map Prod.fst do throw s!"small move sort differs: {line}"
    else
      unless sorted.mergeSort == ids &&
          sorted.filterMap (fun i => scores[i]?) == expected.map Prod.snd do
        throw s!"large move sort differs: {line}"
    unless best == expectedBest do throw s!"best-first selection differs: Lean {expectedBest} in {line}"
  | ["retain", count, pattern, retained] =>
    let len ← parseNat "move storage integer" count
    let mask ← parseNat "move storage integer" pattern
    unless len ≤ 35 && mask < 2 ^ 64 do
      throw s!"out-of-range retain case: {line}"
    let visible := MoveList.Retain.compact (fun i => mask.testBit i) len 0 0 (fun i => some i)
    let expected := (List.range visible.len).filterMap visible.memory
    let actual ← (parseCsv retained).mapM (parseNat "move storage integer")
    unless actual == expected do
      throw s!"retained moves differ: Lean {expected} in {line}"
  | _ => throw s!"malformed move storage case: {line}"

private def moveGenerationHeader (header : String) : Except String (Bool × (Nat → String)) := do
  let ["backend", backend] := header.splitOn " "
    | throw "missing move generation backend"
  unless ["avx512", "avx2", "neon", "portable"].contains backend do
    throw "invalid move generation backend"
  pure (backend == "avx512", fun n => s!"{n} move generation cases ({backend}), 0 mismatches")

private def checkMoveGenerationCase (paired : Bool) (line : String) : Except String Unit := do
  let p :: o :: mask :: mode :: output := line.splitOn " "
    | throw s!"malformed move generation case: {line}"
  let board : Board.Board :=
    ⟨← parseU64 "move generation player bits" p, ← parseU64 "move generation opponent bits" o⟩
  let filter ← parseU64 "move generation mask" mask
  unless board.player &&& board.opponent == 0 do throw s!"overlapping board: {line}"
  let selected := Board.getMoves ⟨false, false⟩ board &&& filter
  unless (mode == "new" && filter == -1) || mode == "subset" || (mode == "nonempty" && selected != 0) do
    throw s!"invalid move generation input: {line}"
  let generated := MoveList.Generation.fill (mode == "nonempty") paired ⟨false, false, false⟩
    board selected (fun _ => none)
  let some length := generated.len | throw "move generation left length uninitialized"
  let some wipeout := generated.wipeout | throw "move generation left wipeout cache uninitialized"
  let square (sq : Option (Fin 64)) := toString ((sq.map Fin.val).getD 64)
  let header := [toString length, square ((generated.slots 0).map Move.Move.sq), square wipeout]
  let moves ← (List.range length).mapM fun i => do
    let some mv := generated.slots i | throw s!"move generation left slot {i} uninitialized"
    pure s!"{mv.sq.val}:{mv.flipped.toNat}:{mv.value.toInt}"
  unless output == header ++ moves do
    throw s!"move generation differs: Lean {String.intercalate " " (header ++ moves)} in {line}"

open TranspositionTable in
private def checkTtSaveCase (line : String) : Except String Unit := do
  let [endian, seq, oldPlayer, oldOpponent, oldData, newPlayer, newOpponent, newData,
      access, snapshot, lookup, afterSeq, afterPlayer, afterOpponent, afterData] := line.splitOn " "
    | throw s!"malformed TT save case: {line}"
  let bigEndian ← parseFlag "TT save byte order" endian
  let seq ← parseU64 "TT save word" seq
  let old : SeqLock.Payload :=
    ⟨← parseU64 "TT save word" oldPlayer, ← parseU64 "TT save word" oldOpponent,
      ← parseU64 "TT save word" oldData⟩
  let key := (← parseU64 "TT save word" newPlayer, ← parseU64 "TT save word" newOpponent)
  let data := Packing.unpack bigEndian (← parseU64 "TT save word" newData)
  let readMetadata (entry : EntryData) :=
    let square := ((Packing.decodeBestMove entry.bestMove).map Fin.val).getD 64
    let endgame := boolBit (isEndgame entry)
    let pv := boolBit (Access.isPv entry)
    s!"{entry.score.toInt}:{entry.bound.toNat}:{entry.depth.toNat}:{selectivityRank entry.selectivity}:{entry.generation.toNat}:{endgame}:{pv}:{square}"
  let expectedAccess := s!"{readMetadata (Packing.unpack bigEndian old.metadata)}|{readMetadata data}"
  unless access == expectedAccess do
    throw s!"TT metadata access differs (Lean {expectedAccess}): {line}"
  let expectedSnapshot := (Snapshot.read bigEndian seq seq old).map fun snap =>
    s!"{snap.player.toNat}:{snap.opponent.toNat}:{snap.sequence.toNat}:{snap.metadata.toNat}"
  unless snapshot == expectedSnapshot.getD "-" do
    throw s!"TT snapshot differs (Lean {(expectedSnapshot.getD "-")}): {line}"
  let expectedLookup := (LookupCut.readOccupied bigEndian seq seq old key.1 key.2).map fun entry =>
    toString (Packing.pack bigEndian entry).toNat
  unless lookup == expectedLookup.getD "-" do
    throw s!"TT lookup differs (Lean {(expectedLookup.getD "-")}): {line}"
  let obs : Save.Observation := ⟨seq, seq, old, seq⟩
  let chosen := Save.run bigEndian key data (List.replicate 4 obs)
  let expected := match chosen.map (Save.attempt bigEndian key data) with
    | some (.written next entry) => (next, key.1, key.2, Packing.pack bigEndian entry)
    | _ => (seq, old.player, old.opponent, old.metadata)
  let actual := (← parseU64 "TT save word" afterSeq, ← parseU64 "TT save word" afterPlayer,
    ← parseU64 "TT save word" afterOpponent, ← parseU64 "TT save word" afterData)
  unless actual == expected do throw s!"TT saved payload differs (Lean {repr expected}): {line}"

private def checkProbCutCase (offset : Bool → Int) (checkWindow : String → Except String Unit)
    (line : String) : Except String Unit := do
  if let ["fast", cutNode, beta, floor, screenBeta] := line.splitOn " " then
    let cutNode ← parseFlag "ProbCut node kind" cutNode
    let beta ← parseInt "ProbCut beta" beta
    let floor ← parseInt "fast screen floor" floor
    let screenBeta ← parseInt "screen threshold" screenBeta
    unless EndgameProbCut.fastScreenFloor beta (offset cutNode) == floor do
      throw s!"fast screen floor disagrees with the model: {line}"
    unless floor ≤ screenBeta do
      throw s!"fast screen floor exceeds the screen threshold: {line}"
    return
  checkWindow line

private def checkEndgameProbCutWindow (line : String) : Except String Unit := do
  let [beta, verificationBits, screenBits, upperDelta, lowerDelta, pcBeta, screenBeta] :=
    line.splitOn " " | throw s!"malformed ProbCut window case: {line}"
  let beta ← parseInt "ProbCut beta" beta
  let verification ← parseU64 "verification margin" verificationBits
  let screen ← parseU64 "screen margin" screenBits
  unless some (EndgameProbCut.roundedMargin true verification) == upperDelta.toInt? do
    throw s!"verification ceil and cast disagree with the model: {line}"
  unless some (EndgameProbCut.roundedMargin false screen) == lowerDelta.toInt? do
    throw s!"screen floor and cast disagree with the model: {line}"
  let expected := EndgameProbCut.nativeThresholds beta verification screen
  unless some expected.verification == pcBeta.toInt? && some expected.screen == screenBeta.toInt? do
    throw s!"ProbCut thresholds disagree with the model: {line}"

private def checkMidgameProbCutWindow (line : String) : Except String Unit := do
  let [depth, shallow, beta, verificationBits, screenBits, upperDelta, lowerDelta, pcBeta, screenBeta] :=
    line.splitOn " " | throw s!"malformed midgame ProbCut case: {line}"
  let depth ← parseNat "deep depth" depth
  unless depth < 2 ^ 32 && some (MidgameProbCut.shallowDepth depth) == shallow.toNat? do
    throw s!"midgame ProbCut shallow depth disagrees with the model: {line}"
  let beta ← parseInt "midgame ProbCut beta" beta
  let verification ← parseU64 "midgame verification margin" verificationBits
  let screen ← parseU64 "midgame screen margin" screenBits
  unless some (EndgameProbCut.roundedMargin true verification) == upperDelta.toInt? do
    throw s!"midgame verification ceil and cast disagree with the model: {line}"
  unless some (EndgameProbCut.roundedMargin false screen) == lowerDelta.toInt? do
    throw s!"midgame screen floor and cast disagree with the model: {line}"
  let expected := MidgameProbCut.nativeThresholds beta verification screen
  unless some expected.verification == pcBeta.toInt? && some expected.screen == screenBeta.toInt? do
    throw s!"midgame ProbCut thresholds disagree with the model: {line}"

open PrincipalVariation in
private def checkPvStackCase (line : String) : Except String Unit := do
  let [op, ply, square, parent, child, nextParent, nextChild] :=
    line.splitOn " " | throw s!"malformed PV stack case: {line}"
  let ply ← parseNat "PV stack ply" ply
  unless ply < capacity do throw s!"PV ply out of range: {line}"
  let square ← parseNat "PV square" square
  let parseRow (row : String) : Except String Buffer := do
    let entries := row.splitOn ","
    unless entries.length = capacity do throw s!"wrong PV row length: {row}"
    entries.mapM fun entry => do
      let index ← parseNat "PV entry" entry
      if fits : index < 64 then pure (some ⟨index, fits⟩)
      else if index = 64 then pure none
      else throw s!"invalid PV entry: {entry}"
  let parent ← parseRow parent
  let child ← parseRow child
  let actualParent ← parseRow nextParent
  let actualChild ← parseRow nextChild
  let stack := (StackAccess.initial.set ply parent).set (ply + 1) child
  let next ← match op with
    | "u" =>
      if fits : square < 64 then do
        let some next := StackAccess.promote stack ply ⟨square, fits⟩ | throw "cannot prepend without a child row"
        pure next
      else throw "invalid placement square"
    | "p" => do
      let some next := StackAccess.prepareAt stack ply | throw "cannot prepare an absent parent row"
      pure next
    | "b" =>
      if fits : square < 64 then do
        let some first := StackAccess.promote stack ply 0 | throw "cannot publish first sibling"
        let some cleared := StackAccess.clearAt first (ply + 1) | throw "cannot clear sibling row"
        let some next := StackAccess.promote cleared ply ⟨square, fits⟩ | throw "cannot publish second sibling"
        pure next
      else throw "invalid placement square"
    | _ => throw s!"unknown PV operation: {op}"
  unless next[ply]? == some actualParent do throw s!"parent PV buffer disagrees with the model: {line}"
  unless next[ply+1]?.getD child == actualChild do throw s!"child PV buffer disagrees with the model: {line}"

open MidgameAspiration in
private def midgameAspirationTrial (style abortAt : Nat) : Aspiration.Trials Unit := fun i a b =>
  if i = abortAt then ⟨32767, (), true⟩
  else
    let score := match style with
      | 0 => 0
      | 1 => max a (-32766)
      | 2 => min b 32766
      | _ => if i % 2 = 0 then min b 32766 else max a (-32766)
    ⟨score, (), false⟩

open MidgameAspiration in
private def midgameAttemptWindows (search : Aspiration.Trials Unit) :
    Nat → Nat → Attempt → List String
  | 0, _, _ => []
  | fuel + 1, i, current =>
    let trial := search i current.alpha current.beta
    let rest := if trial.aborted then [] else
      match current.retry trial.score with
      | none => []
      | some next => midgameAttemptWindows search fuel (i + 1) next
    s!"{current.alpha},{current.beta}" :: rest

open MidgameAspiration in
private def checkMidgameAspirationCase (line : String) : Except String Unit := do
  match line.splitOn " " with
  | ["w", depth, helper, raw, a, b, d] =>
    let history ← if raw = "none" then pure none else do
      let [avg, mss] := raw.splitOn "," | throw s!"invalid root score history: {raw}"
      pure (some ⟨← parseInt "aspiration integer" avg, ← parseInt "aspiration integer" mss⟩)
    let start := initial (← parseNat "aspiration natural" depth) history
      (← parseNat "aspiration natural" helper)
    unless start == ⟨← parseInt "aspiration integer" a, ← parseInt "aspiration integer" b,
        ← parseInt "aspiration integer" d⟩ do
      throw s!"initial aspiration window disagrees with the model: {line}"
  | ["r", lo, hi, width, style, abortAt, a, b, score, clean, windows] =>
    let start : Attempt :=
      ⟨← parseInt "aspiration integer" lo, ← parseInt "aspiration integer" hi,
        ← parseInt "aspiration integer" width⟩
    let trials := midgameAspirationTrial (← parseNat "aspiration natural" style)
      (← parseNat "aspiration natural" abortAt)
    let some result := run trials 16 0 start | throw s!"aspiration retries exhausted: {line}"
    unless result.attempt.alpha == (← parseInt "aspiration integer" a) &&
        result.attempt.beta == (← parseInt "aspiration integer" b) &&
        result.trial.score == (← parseInt "aspiration integer" score) &&
        boolBit result.clean == clean do
      throw s!"final aspiration result disagrees with the model: {line}"
    unless ";".intercalate (midgameAttemptWindows trials 16 0 start) == windows do
      throw s!"aspiration attempt windows disagree with the model: {line}"
  | _ => throw s!"invalid midgame aspiration case: {line}"

private def checkEndgameAspirationCase (line : String) : Except String Unit := do
  let lo :: hi :: finalLo :: finalHi :: result :: records := line.splitOn " " |
    throw s!"invalid endgame aspiration case: {line}"
  let initial := (← parseInt "endgame aspiration integer" lo, ← parseInt "endgame aspiration integer" hi)
  let final := (← parseInt "endgame aspiration integer" finalLo, ← parseInt "endgame aspiration integer" finalHi)
  let result ← parseInt "endgame aspiration integer" result
  let trials ← records.toArray.mapM fun record => do
    let [a, b, s, flag] := record.splitOn "," | throw s!"invalid aspiration trial: {record}"
    let aborted ← parseFlag "stop flag" flag
    pure ((← parseInt "endgame aspiration integer" a, ← parseInt "endgame aspiration integer" b),
      (⟨← parseInt "endgame aspiration integer" s, (), aborted⟩ : Aspiration.Trial Unit))
  let some (last, trial) := trials.back? | throw s!"empty aspiration trace: {line}"
  let mut window := initial
  let mut delta := 256
  for i in [:trials.size] do
    let some (observed, current) := trials[i]? | throw s!"missing aspiration trial {i}: {line}"
    unless observed == window do throw s!"aspiration window mismatch at trial {i}: {line}"
    let next := if current.aborted then none else Aspiration.widen current.score window.1 window.2 delta
    match next with
    | none =>
      unless i + 1 == trials.size && observed == final && current.score == result do
        throw s!"aspiration return mismatch at trial {i}: {line}"
    | some widened =>
      unless i + 1 < trials.size do throw s!"missing aspiration retry: {line}"
      window := widened
      delta := delta + delta
  let search i _ _ := (trials[i]?.map Prod.snd).getD ⟨0, (), true⟩
  let accepted := Aspiration.runWith search 11 0 initial.1 initial.2 256
  match accepted with
  | none => unless trial.aborted do throw s!"completed aspiration modeled as aborted: {line}"
  | some chosen =>
    unless !trial.aborted && chosen.index + 1 == trials.size &&
        (chosen.alpha, chosen.beta) == last && chosen.trial.score == result do
      throw s!"accepted aspiration trial disagrees with the model: {line}"

open LazySmp in
private def checkLazySmpCase (line : String) : Except String Unit := do
  match line.splitOn " " with
  | ["s", helper, depth, skipped] =>
    let helper ← parseNat "helper index" helper
    let depth ← parseNat "helper depth plus ply" depth
    unless boolBit (skipsDepth helper depth) == skipped do
      throw s!"Lazy SMP schedule disagrees with the model: {line}"
  | "v" :: picked :: entries =>
    let ballots ← entries.mapM fun entry => do
      let [square, score, depth] := entry.splitOn "," | throw s!"invalid ballot: {entry}"
      pure (⟨← parseSquare "vote square" square, ← parseInt "vote score" score,
        ← parseNat "vote depth" depth⟩ : Ballot)
    let expected := (winner ballots).map (fun result => toString result.1)
    unless expected.getD "-" == picked do throw s!"Lazy SMP winner disagrees with the model: {line}"
  | _ => throw s!"invalid Lazy SMP case: {line}"

private def checkFiniteScoreCase (line : String) : Except String Unit := do
  let [score, actual] := line.splitOn " " | throw s!"invalid finite score case: {line}"
  let score ← parseInt "i32 score" score
  unless -(2^31 : Int) ≤ score && score < (2^31 : Int) do
    throw s!"score outside i32 domain: {line}"
  unless boolBit (MidgameScoreRange.isFinite (BitVec.ofInt 32 score)) == actual do
    throw s!"finite score admission disagrees with the model: {line}"

open EvalCache in
private def checkEvalCacheCase (line : String) : Except String Unit := do
  match line.splitOn " " with
  | ["g", pointerBits, size, key, count, index, way] =>
    let size ← parseNat "cache integer" size
    let key ← parseU64 "cache word" key
    unless checkedCount (← parseNat "cache integer" pointerBits) size ==
          some (← parseNat "cache integer" count) &&
        bucket size key == (← parseNat "cache integer" index) &&
        victim key == (← parseNat "cache integer" way) do
      throw s!"evaluation cache address disagrees with the model: {line}"
  | ["e", key, signed, payload] =>
    let score ← parseInt "cache score" signed
    unless encode (← parseU64 "cache word" key) (BitVec.ofInt 32 score) ==
        some (← parseU64 "cache word" payload) do
      throw s!"evaluation cache encoding disagrees with the model: {line}"
  | ["p", key, replacement, a, b, c, d, way, score] =>
    let replacement ← parseNat "cache integer" replacement
    let layout : Vector Word 4 := #v[← parseU64 "cache word" a, ← parseU64 "cache word" b,
      ← parseU64 "cache word" c, ← parseU64 "cache word" d]
    if fits : replacement < 4 then
      let (slot, signed) := match select (← parseU64 "cache word" key) (fun i => layout[i]) ⟨replacement, fits⟩ with
        | .hit i value => (i.val, toString value)
        | .miss i => (i.val, "-")
      unless slot == (← parseNat "cache integer" way) && signed == score do
        throw s!"evaluation cache probe disagrees with the model: {line}"
    else throw s!"cache victim way is out of range: {line}"
  | _ => throw s!"invalid evaluation cache case: {line}"

open AlignedBuffer in
private def checkAlignedBufferCase (line : String) : Except String Unit := do
  let indices (field : String) := (parseCsv field).mapM (parseNat "buffer integer")
  match line.splitOn " " with
  | ["l", pointerBits, count, itemSize, result, bytes] =>
    let model := checkedLayout (← parseNat "buffer integer" pointerBits)
      (← parseNat "buffer integer" count) (← parseNat "buffer integer" itemSize)
    let (expected, size) := match model with
      | .multiplyOverflow => ("overflow", 0)
      | .noBytes => ("empty", 0)
      | .invalidLayout => ("layout", 0)
      | .allocated value => ("alloc", value)
    unless expected == result && size == (← parseNat "buffer integer" bytes) do
      throw s!"aligned buffer layout disagrees with the model: {line}"
  | ["f", large, count, ending, stop, failingDrop, ready, panic, allocs, freed, pages, values, drops] =>
    let status ← match ending with
      | "all" | "drop-panic" => pure FillStatus.complete
      | "short" => pure FillStatus.short
      | "panic" => pure FillStatus.panic
      | _ => throw s!"invalid buffer iterator outcome: {ending}"
    let actual : Observation :=
      ⟨← parseFlag "buffer flag" ready, ← parseFlag "buffer flag" panic,
        ← parseNat "buffer integer" allocs, ← parseNat "buffer integer" freed,
        ← parseNat "buffer integer" pages, ← indices values, ← indices drops⟩
    let expected := fixture (← parseFlag "buffer flag" large) (← parseNat "buffer integer" count)
      status (← parseNat "buffer integer" stop) (← parseNat "buffer integer" failingDrop)
      (ending == "drop-panic")
    unless expected == actual do throw s!"aligned buffer cleanup disagrees with the model: {line}"
  | _ => throw s!"invalid aligned buffer case: {line}"

private def patternLanes (text : String) : Except String (Array Nat) := do
  let lanes ← (text.splitOn ",").toArray.mapM (parseNat "pattern feature value")
  unless lanes.size == 32 && lanes.all (· < 65536) do throw "invalid u16 pattern vector"
  return lanes

private def patternLocation (sq flip side ply : String) :
    Except String (Square.Square × Bits × Bool) := do
  let placed ← parseSquare "pattern update square" sq
  let bits ← parseU64 "pattern bitboard" flip
  let opponentMoves ← parseFlag "pattern update side" side
  let ply ← parseNat "pattern feature value" ply
  unless Eval.PatternUpdate.updateAllowed ply bits do throw "invalid pattern update"
  return (placed, bits, opponentMoves)

open Eval.PatternUpdate in
private def checkPatternFeatureCase (line : String) : Except String Unit := do
  match (line.splitOn " ").filter (· != "") with
  | ["geometry", index, coords] =>
    let index ← parseNat "pattern feature value" index
    let actual ← (coords.splitOn ",").mapM (parseNat "pattern feature value")
    if hi : index < 32 then
      unless pattern ⟨index, hi⟩ == actual do throw s!"pattern geometry disagrees: {line}"
    else throw "invalid pattern index"
  | ["board", player, opponent, sq, flip, side, ply, p₀, o₀, p₁, o₁, child] =>
    let b : Board := ⟨← parseU64 "pattern bitboard" player, ← parseU64 "pattern bitboard" opponent⟩
    let (placed, flipped, opponentMoves) ← patternLocation sq flip side ply
    let actor := moverBoard opponentMoves b
    if (actor.player &&& actor.opponent) != 0 || (actor.player ||| actor.opponent).getLsbD placed.val ||
        (flipped &&& ~~~actor.opponent) != 0 then
      throw s!"invalid board delta: {line}"
    let after := rootAfter opponentMoves b placed flipped
    let codes (pos : Board) : Array Nat × Array Nat :=
      let pairs := (List.finRange 32).toArray.map fun i => pairedCode (pattern i) pos
      (pairs.map (·.1.toNat), pairs.map (·.2.toNat))
    let beforeActual := (← patternLanes p₀, ← patternLanes o₀)
    let afterActual := (← patternLanes p₁, ← patternLanes o₁)
    let childExpected := (List.finRange 32).toArray.map fun i =>
      (code (digit (NeuralReversi.Board.place actor flipped placed)) (pattern i)).toNat
    unless (← patternLanes child) == childExpected do
      throw s!"one-sided child features disagree with board encoding: {line}"
    unless beforeActual == codes b && afterActual == codes after do
      throw s!"incremental features disagree with board encoding: {line}"
  | ["raw", sq, flip, side, ply, p₀, o₀, p₁, o₁] =>
    let (placed, flipped, opponentMoves) ← patternLocation sq flip side ply
    let p ← patternLanes p₀
    let o ← patternLanes o₀
    let afterP ← patternLanes p₁
    let afterO ← patternLanes o₁
    for i in List.finRange 32 do
      let squares := pattern i
      let f := lookupWeight placed.val squares
      let s := flipCode squares flipped
      let want := wordPair (updatePair opponentMoves p[i.val]! o[i.val]! f s)
      unless want.1.toNat == afterP[i.val]! && want.2.toNat == afterO[i.val]! do
        throw s!"wrapping pattern update disagrees at lane {i.val}: {line}"
  | _ => throw s!"invalid pattern feature case: {line}"

private def checkStabilityCase (table : Stability.Edge.EdgeTable) (line : String) :
    Except String Unit := do
  let tag :: fields := line.splitOn " " | throw s!"missing stability case tag: {line}"
  let word := BitVec.ofNat 64
  let byte := BitVec.ofNat 8
  if tag == "cut" then
    let [p, o, n, alpha, margin, cutoff] := fields | throw s!"invalid cutoff case: {line}"
    let p := word (← parseNat "stability value" p)
    let o := word (← parseNat "stability value" o)
    let value ← parseInt "disc score" alpha
    let alpha : Stability.Cutoff.DiscScore := ⟨value⟩
    let expected := Stability.Cutoff.cutoffAtEmptyCountExec p o (← parseNat "stability value" n) alpha
    let enough := Stability.Cutoff.hasEnoughOpponentDiscsForCutoff
      (Stability.Cutoff.popcount o) alpha
    let expectedMargin := if alpha.value < 6 then "-" else boolBit enough
    unless expectedMargin == margin && ((expected.map (toString ·.value)).getD "-") == cutoff do
      throw s!"stability cutoff disagrees: {line}"
    return
  let values ← fields.mapM (parseNat "stability value")
  let agrees : Bool :=
    match tag, values with
    | "table", [p, o, index, stable] =>
      decide (p < 256 ∧ o < 256) &&
        Stability.Edge.edgeIndex (byte p) (byte o) == index &&
        (Stability.Edge.edgeStabilityOcc table (byte p) (byte o)).toNat == stable
    | "move", [p, o, sq, bit, nextP, nextO] =>
      if valid : sq < 8 then
        let (p', o') := Stability.Edge.applyEdgeMove ⟨sq, valid⟩ (byte p) (byte o)
        (Stability.Edge.bit8 sq).toNat == bit && p'.toNat == nextP && o'.toNat == nextO
      else false
    | "pack", [p, a, h] =>
      (Stability.Semantics.packA1A8 (word p)).toNat == a &&
        (Stability.Semantics.packH1H8 (word p)).toNat == h
    | "unpack", [x, a, h] =>
      let xb := byte x
      ((Stability.Semantics.unpackA2A7 xb).toNat == a &&
          (Stability.Semantics.unpackH2H7 xb).toNat == h) ||
        ((Stability.Semantics.unpackFileABmi2 xb).toNat == a &&
          (Stability.Semantics.unpackFileHBmi2 xb).toNat == h)
    | "board", [p, o, edge, h, v, d7, d9, intersection, stable] =>
      let p := word p
      let o := word o
      let full := Stability.getFullLines (p ||| o)
      (Stability.Semantics.getStableEdge table p o).toNat == edge &&
        full == ⟨word h, word v, word d7, word d9⟩ && full.intersection.toNat == intersection &&
        (Stability.Cutoff.getStableDiscsExec p o).toNat == stable
    | "contact", [central, seed, h, v, d7, d9, stable] =>
      (Stability.getStableByContact (word central) (word seed)
        ⟨word h, word v, word d7, word d9⟩).toNat == stable
    | _, _ => false
  unless agrees do throw s!"stability case disagrees: {line}"

private def runStabilityCases (path : String) : IO CaseOutput := do
  let cases ← IO.FS.lines path
  let table := Stability.Edge.initEdgeStability
  let mut tables := 0
  let mut moves := 0
  for line in cases do
    IO.ofExcept (checkStabilityCase table line)
    if line.startsWith "table " then tables := tables + 1
    if line.startsWith "move " then moves := moves + 1
  unless tables == 65536 && moves == 17496 && cases.size == 105280 do
    throw (IO.userError s!"incomplete stability fixture: {tables} entries, {moves} moves, {cases.size} cases")
  return { exitCode := 0, stdout := s!"{cases.size} stability cases, 0 mismatches\n" }

open NeuralReversi.Threading.Placement in
private def checkPlacementCase (line : String) : Except String Unit := do
  let [input, output] := line.trimAscii.toString.splitOn "|"
    | throw s!"malformed placement case: {line}"
  let cpus ← (if input == "-" then [] else input.splitOn ";").mapM fun record => do
    let fields ← (record.splitOn ",").mapM (parseNat "CPU field")
    let [id, group, index, core, llc, l3Size] := fields
      | throw s!"malformed CPU record: {record}"
    pure ({ id, group, index, core, llc, l3Size } : Cpu)
  let expected ← (parseCsv output).mapM (parseNat "CPU identifier")
  unless fillOrder cpus == expected do
    throw s!"fill order differs: {line}, Lean returned {fillOrder cpus}"

private def caseCommands : List (String × (String → IO CaseOutput)) := [
  ("activation-cases", runHeaderCaseFile "activation backend" activationHeader checkActivationCase),
  ("move-cases", runHeaderCaseFile "move generation backend" moveCasesHeader checkMoveCase),
  ("endgame-timing-cases", runCaseFile "endgame timing" checkEndgameTimingCase),
  ("time-settings-cases", runCaseFile "time settings" checkTimeSettingsCase),
  ("fixed-endgame-cases", runHeaderCaseFile "fixed endgame ladder" fixedEndgameHeader
    (fun _ => checkFixedEndgameCase)),
  ("game-analysis-cases", runCaseFile "game analysis" checkGameAnalysisCase),
  ("obf-cases", runCaseFile "OBF" checkObfCase),
  ("empties-cases", runCaseFile "empties" checkEmptiesCase),
  ("search-counter-cases", runCaseFile "search counter" checkCounterCase),
  ("board-hash-cases", runCaseFile "board hash" checkBoardHashCase),
  ("perft-cases", runCaseFileWith "perft" checkPerftCase (some 7) none),
  ("move-storage-cases", runCaseFile "move storage" checkMoveStorageCase),
  ("move-generation-cases", runHeaderCaseFile "move generation" moveGenerationHeader
    checkMoveGenerationCase),
  ("tt-save-cases", runCaseFileWith "TT save" checkTtSaveCase (some 1008)
    (some "TT snapshot, lookup and save cases")),
  ("stability-cases", runStabilityCases),
  ("stop-token-cases", runCaseFile "stop token" checkStopTokenCase),
  ("placement-cases", runCaseFile "thread placement" checkPlacementCase),
  ("root-epoch-cases", runCaseFile "root epoch" checkRootEpochCase),
  ("engine-admission-cases", runEngineAdmissionCases),
  ("engine-shared-table-cases", runEngineSharedTableCases),
  ("in-flight-cases", runCaseFile "in-flight" checkInFlightCase),
  ("ancestor-cases", runCaseFile "ancestor cutoff" checkAncestorCase),
  ("speculation-guess-cases", runCaseFileWith "speculation guess" checkSpeculationGuessCase
    (some 1024) none),
  ("endgame-probcut-cases", runCaseFile "endgame ProbCut"
    (checkProbCutCase EndgameProbCut.fastScreenOffset checkEndgameProbCutWindow)),
  ("midgame-probcut-cases", runCaseFile "midgame ProbCut"
    (checkProbCutCase MidgameProbCut.fastScreenOffset checkMidgameProbCutWindow)),
  ("pv-stack-cases", runCaseFile "PV stack" checkPvStackCase),
  ("midgame-aspiration-cases", runCaseFile "midgame aspiration" checkMidgameAspirationCase),
  ("endgame-aspiration-cases", runCaseFile "endgame aspiration" checkEndgameAspirationCase),
  ("lazy-smp-cases", runCaseFile "Lazy SMP" checkLazySmpCase),
  ("lmr-cases", runCaseFile "LMR" checkLmrCase),
  ("finite-score-cases", runCaseFile "finite score" checkFiniteScoreCase),
  ("eval-cache-cases", runCaseFile "evaluation cache" checkEvalCacheCase),
  ("aligned-buffer-cases", runCaseFile "aligned buffer" checkAlignedBufferCase),
  ("large-page-cases", runCaseFileWith "Windows large-page" checkLargePageCase none
    (some "Windows large-page cases with modeled Win32 replies")),
  ("nrw1-cases", runCaseFile "NRW1 container" checkNrw1Case),
  ("feature-transformer-cases", runHeaderCaseFile "feature transformer backend"
    (backendHeader "feature transformer") checkFeatureTransformerCase),
  ("network-cases", runHeaderCaseFile "network backend" (backendHeader "network") checkNetworkCase),
  ("pattern-feature-cases", runCaseFileWith "pattern feature" checkPatternFeatureCase
    (some 2592) none),
  ("flip-scalar-cases", runFlipScalarCases)
]

private def parseBatchPairs : List String → Except String (List (String × String))
  | [] => .ok []
  | name :: path :: rest => do
    let tail ← parseBatchPairs rest
    pure ((name, path) :: tail)
  | [_] => .error "usage: revmodel batch <name1> <path1> [<name2> <path2> ...]"

private def runBatch (args : List String) : IO UInt32 := do
  if args.isEmpty then
    (← IO.getStderr).putStrLn "usage: revmodel batch <name1> <path1> [<name2> <path2> ...]"
    return 2
  let pairs ← match parseBatchPairs args with
    | .ok ps => pure ps
    | .error msg =>
      (← IO.getStderr).putStrLn msg
      return 2
  let mut jobs : Array (String × String × (String → IO CaseOutput)) := #[]
  for (name, path) in pairs do
    match caseCommands.lookup name with
    | some run => jobs := jobs.push (name, path, run)
    | none =>
      (← IO.getStderr).putStrLn s!"unknown command: {name}"
      return 2
  let mut tasks : Array (String × String × Task (Except IO.Error CaseOutput)) := #[]
  for (name, path, run) in jobs do
    let task ← IO.asTask (run path)
    tasks := tasks.push (name, path, task)
  let mut exitCode : UInt32 := 0
  for (name, path, task) in tasks do
    match ← IO.wait task with
    | .ok out =>
      let code ← emitCaseOutput out
      if code != 0 && exitCode == 0 then
        exitCode := code
    | .error err =>
      (← IO.getStderr).putStrLn s!"{name} ({path}): {err}"
      if exitCode == 0 then
        exitCode := 1
  return exitCode

def main (args : List String) : IO UInt32 := do
  let stdout ← IO.getStdout
  match args with
  | ["registry"] =>
    stdout.putStrLn (entriesToJsonCompact entries)
    return 0
  | "batch" :: rest =>
    return ← runBatch rest
  | ["move-bound-cnf", boundText] =>
    if let some bound := boundText.toNat? then
      if bound < 64 then
        stdout.putStr (LegalMoves.MoveBound.dimacsFormula bound).dimacs
        return 0
    (← IO.getStderr).putStrLn "usage: revmodel move-bound-cnf <bound 0..63> or move-bound-check <bound 0..63> <proof.lrat>"
    return 2
  | ["move-bound-check", boundText, path] =>
    if let some bound := boundText.toNat? then
      if bound < 64 then
        let formula := LegalMoves.MoveBound.dimacsFormula bound
        let proof ← Std.Tactic.BVDecide.LRAT.loadLRATProof path
        if Std.Tactic.BVDecide.LRAT.check proof formula then
          stdout.putStrLn s!"LRAT verified: at most {bound} legal moves"
          return 0
        (← IO.getStderr).putStrLn "LRAT rejected for this move bound"
        return 1
    (← IO.getStderr).putStrLn "usage: revmodel move-bound-cnf <bound 0..63> or move-bound-check <bound 0..63> <proof.lrat>"
    return 2
  | "move-bound-cnf" :: _ | "move-bound-check" :: _ =>
    (← IO.getStderr).putStrLn "usage: revmodel move-bound-cnf <bound 0..63> or move-bound-check <bound 0..63> <proof.lrat>"
    return 2
  | ["perft-root", depth] =>
    if let some n := depth.toNat? then
      if n ≤ 9 then
        stdout.putStrLn (toString (Perft.countRaw ⟨false, false⟩ ⟨false, false, false⟩ Board.newBoard n))
        return 0
    (← IO.getStderr).putStrLn "usage: revmodel perft-root <depth 0..9>"
    return 2
  | "perft-root" :: _ =>
    (← IO.getStderr).putStrLn "usage: revmodel perft-root <depth 0..9>"
    return 2
  | [name, path] =>
    if let some run := caseCommands.lookup name then
      return ← emitCaseOutput (← run path)
    (← IO.getStderr).putStrLn s!"unknown command: {name}"
    return 2
  | name :: _ =>
    if (caseCommands.lookup name).isSome then
      (← IO.getStderr).putStrLn s!"usage: revmodel {name} <path>"
      return 2
    (← IO.getStderr).putStrLn s!"unknown command: {name}"
    return 2
  | [] =>
    (← IO.getStderr).putStrLn "usage: revmodel <command> [args...]"
    return 2
