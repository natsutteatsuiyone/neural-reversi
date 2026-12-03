module
public import NeuralReversi.PvsParallel.HistoryKernel
public import NeuralReversi.PvsParallel.Cutoffs
public import NeuralReversi.EndgameSearch.CacheState
public import NeuralReversi.EndgameCacheCutoff

@[expose] public section

namespace NeuralReversi.PvsParallel.History

open Bitboard.Moves (X86Config)
open PvsBoardTree (Position minimax legalSquares play GeneratedSquare)
open Aspiration (Window SoundResult)
open TranspositionTable
open Cutoffs (FlipConfig ExactEndgame exactSelectivity)

/-- A completed full-board call. A parent can only consume the score for
    this board and these endpoints. Interrupted frames produce no such row. -/
structure Node where
  board : Position
  alpha : Int
  beta : Int
  score : Int

structure State (n : Nat) where
  history : Cutoffs.History
  completed : Fin n → List Node

def State.empty (n : Nat) : State n := ⟨[], fun _ => []⟩

def State.Has (s : State n) (w : Fin n) (b : Position) (a z r : Int) : Prop :=
  ⟨b, a, z, r⟩ ∈ s.completed w

def State.record (s : State n) (w : Fin n) (row : Node) : State n :=
  { s with completed := fun i => if i = w then row :: s.completed i else s.completed i }

def State.publish (s : State n) (b : Position) (e : EntryData) : State n :=
  { s with history := s.history ++ [(b,e)] }

/-- All matching publications observed so far are possible reads, including
    overwritten entries. A validated native read meets this premise via
    `Cutoffs.Lookup.source` under that theorem's SeqLock assumptions. -/
abbrev Seen (s : State n) (b : Position) (e : EntryData) := (b,e) ∈ s.history

abbrev NeedWide (pv : Bool) (e : EntryData) (a z : Int) :=
  pv = true ∧ a < -e.score.toInt ∧ -e.score.toInt < z ∧ e.bound ≠ 3

/-- Inputs to the deep exact solver. The thread's private cache is obtained
    from actual earlier shallow/deep calls, starting empty. -/
structure SolverCall where
  target : Flip.Dispatch.TargetConfig
  bmi2 : Bool
  address : EndgameTreeCache.Address
  prior : List EndgameSearch.CacheState.Call
  empties : EndgameSearch.Cancellation.EmptyState
  polls : EndgameSearch.Cancellation.Polling
  checked : Bool
  aborted : Bool

namespace SolverCall

open EndgameSearch (orderedOptions)
open EndgameSearch.CacheState (Call)
open EndgameSearch.Cancellation (run publish)

def input (c : SolverCall) (mc : X86Config) (fc : FlipConfig) : EndgameSearch.Cancellation.State :=
  let opts := orderedOptions c.target c.bmi2 mc fc c.address
  ⟨c.empties, c.prior.foldl (fun h call => call.historyAfter mc fc opts h) [], c.polls⟩

def answer (c : SolverCall) (mc : X86Config) (fc : FlipConfig)
    (b : Position) (a : ScoreRefresh.Score) : Except String (Option ScoreRefresh.Score) :=
  let opts := orderedOptions c.target c.bmi2 mc fc c.address
  let out := run mc fc opts b (ScoreRefresh.toDiscDiff a).raw.toInt (c.input mc fc)
  (ScoreRefresh.fromDiscDiff c.checked ⟨BitVec.ofInt 32 (out.score.getD 0)⟩).map
    (publish out c.aborted)

theorem input_sound (c : SolverCall) (mc : X86Config) (fc : FlipConfig) :
    EndgameTreeCache.soundHistory mc fc (c.input mc fc).history := by
  let opts := orderedOptions c.target c.bmi2 mc fc c.address
  have warm (calls : List Call) (h) (sound : EndgameTreeCache.soundHistory mc fc h) :
      EndgameTreeCache.soundHistory mc fc
        (calls.foldl (fun past call => call.historyAfter mc fc opts past) h) := by
    induction calls generalizing h with
    | nil => exact sound
    | cons call rest ih => exact ih _ (call.preserves (EndgameSearch.orderedOptions_correct ..) sound).1
  exact warm c.prior [] (by simp [EndgameTreeCache.soundHistory])

theorem answer_sound (c : SolverCall) (mc : X86Config) (fc : FlipConfig) (b : Position)
    (a z raw : ScoreRefresh.Score) (aligned : c.empties.matches b)
    (narrow : z.raw.toInt = a.raw.toInt + 1) (ret : c.answer mc fc b a = .ok (some raw)) :
    SoundResult (minimax mc fc b) a.raw.toInt z.raw.toInt raw.raw.toInt := by
  obtain ⟨_,_,_,r,converted,_,keep⟩ := EndgameSearch.Cancellation.boundaryContract_proven
    c.target c.bmi2 mc fc c.address b a z (c.input mc fc) c.checked c.aborted
    aligned (c.input_sound mc fc) narrow
  simp only [answer, converted, Except.map, Except.ok.injEq] at ret
  have same : r = raw := by
    unfold publish at ret
    split at ret <;> simp_all
  exact same ▸ keep (same ▸ ret)

/-- Scan the worker's deep endgame cache for fail-low scores on legal children,
    as in the exact pre-leaf shortcut and ordinary endgame cache cutoff. -/
def cacheCut (c : SolverCall) (mc : X86Config) (fc : FlipConfig) (b : Position)
    (z : ScoreRefresh.Score) (moves : List (GeneratedSquare mc b.val)) :=
  EndgameCacheCutoff.scan (EndgameTreeCache.entryFor c.address (c.input mc fc).history .deep) z
    (moves.map fun m => (m.val, (play mc fc b m).val.val))

theorem cacheCut_bound (c : SolverCall) (mc : X86Config) (fc : FlipConfig) (b : Position)
    (a : Int) (z raw : ScoreRefresh.Score) (window : Window a z.raw.toInt)
    (moves : List (GeneratedSquare mc b.val)) (sq : Bitboard.Square) (disc : Int)
    (hit : c.cacheCut mc fc b z moves = some (sq, disc))
    (converted : ScoreRefresh.fromDiscDiff c.checked ⟨BitVec.ofInt 32 disc⟩ = .ok raw) :
    -16640 ≤ raw.raw.toInt ∧ raw.raw.toInt ≤ 16640 ∧
      z.raw.toInt ≤ raw.raw.toInt ∧ raw.raw.toInt ≤ minimax mc fc b := by
  let writes := EndgameTreeCache.slotWrites c.address (c.input mc fc).history .deep
  let children : List EndgameCacheCutoff.MoveBoard := moves.map fun m => (m.val, (play mc fc b m).val.val)
  have valid child w (member : w ∈ writes child) : EndgameCache.StoreRange w.score ∧
      Solve2.NWS w.alpha (EndgameTreeCache.discValue mc fc w.board) w.score := by
    obtain ⟨event, found, selected⟩ := List.mem_filterMap.mp member
    split at selected
    · cases selected
      exact (c.input_sound mc fc) event found
    · contradiction
  have dominates (m) (mem : m ∈ children) :
      -(256 * EndgameTreeCache.discValue mc fc m.2) ≤ minimax mc fc b := by
    obtain ⟨move, _, rfl⟩ := List.mem_map.mp mem
    change -(256 * EndgameTreeCache.discValue mc fc (play mc fc b move).val.val) ≤ _
    rw [EndgameTreeCache.scaled_discValue]
    have legal := (Board.getMoves_exact mc b.val move.val.val).mp move.property
    obtain ⟨generated, member, same⟩ := (PvsBoardTree.legalSquares_complete mc b.val move.val).mpr legal
    have inList : move ∈ legalSquares mc b.val := Subtype.ext same ▸ member
    cases order : legalSquares mc b.val with
    | nil => simp [order] at inList
    | cons first rest =>
      rw [PvsBoardTree.minimax_moves mc fc b first rest order]
      rw [order] at inList
      exact PvsMoveLoop.bestValue_ge_move _ _ _ inList
  obtain ⟨score,_,cast,_,low,high,_,cut,bound,_⟩ := (EndgameCacheCutoff.contract_proven
    _ (EndgameTreeCache.discValue_range mc fc) writes valid z (by have := window.ordered; have := window.lower; omega)
    window.upper children _ dominates sq disc hit).2 c.checked
  cases Except.ok.inj (cast.symm.trans converted)
  exact ⟨low, high, cut, bound⟩

end SolverCall

/-- Replay is recorded in child perspective at the reflected parent window.
    This preserves the board/window identity when the parent consumes it. -/
inductive Return (mc : X86Config) (fc : FlipConfig) (s : State n) (w : Fin n) :
    Position → Int → Int → Int → Prop where
  | search : HistoryKernel.LocalStep mc fc (s.Has w) b a z r → Return mc fc s w b a z r
  | solver (c : SolverCall) (a z raw : ScoreRefresh.Score) :
      c.empties.matches b → z.raw.toInt = a.raw.toInt + 1 → c.answer mc fc b a = .ok (some raw) →
      Return mc fc s w b a.raw.toInt z.raw.toInt raw.raw.toInt
  | cacheCut {b : Position} (c : SolverCall) (a : Int) (z raw : ScoreRefresh.Score)
      (moves : List (GeneratedSquare mc b.val)) (sq : Bitboard.Square) (disc : Int) :
      Window a z.raw.toInt → c.cacheCut mc fc b z moves = some (sq, disc) →
      ScoreRefresh.fromDiscDiff c.checked ⟨BitVec.ofInt 32 disc⟩ = .ok raw →
      Return mc fc s w b a z.raw.toInt raw.raw.toInt
  | stability (a : ScoreRefresh.Score) (disc : Stability.Cutoff.DiscScore) :
      EndgameStability.tryCutoff b.val (Board.emptyCount b.val).toNat
        ⟨(ScoreRefresh.toDiscDiff a).raw.toInt⟩ = some disc →
      Return mc fc s w b a.raw.toInt (a.raw.toInt + 1) (256 * disc.value)
  | tt (a z : Score) (d : Depth) (checked : Bool) :
      Seen s b e → z.raw.toInt = a.raw.toInt + 1 → Window a.raw.toInt z.raw.toInt →
      canCut checked e z d exactSelectivity true = .ok true →
      Return mc fc s w b a.raw.toInt z.raw.toInt e.score.toInt
  | exactHit (d : Depth) :
      Seen s b e → Eligible e d exactSelectivity true → e.bound = 3 → Window a z →
      Return mc fc s w b a z e.score.toInt
  | deferred (pv : Bool) (threshold : Score) (d : Depth) (checked : Bool) (wideChild : Int) :
      Seen s b e → Window a z → (pv = false → z = a + 1) → threshold.raw.toInt = -a →
      canCut checked e threshold d exactSelectivity true = .ok true →
      (NeedWide pv e a z → s.Has w b (-z) (-a) wideChild) →
      Return mc fc s w b (-z) (-a) (-(Cutoffs.deferredHitScore pv e a z wideChild))
  | enhanced {b : Position} (q : PvsEnhancedCutoff.Query) (ps : List PvsEnhancedCutoff.Probe)
      (hit : PvsEnhancedCutoff.Hit) :
      q.selectivity = exactSelectivity → q.endgame = true →
      Window q.alpha.raw.toInt (q.alpha.raw.toInt + 1) →
      (∀ p ∈ ps, ∀ e, p.2 = some e → Eligible e (q.depth - 1) q.selectivity q.endgame →
        ∃ m : GeneratedSquare mc b.val, m ∈ legalSquares mc b.val ∧ m.val = p.1 ∧
          Seen s (play mc fc b m).val e) →
      PvsEnhancedCutoff.scan q ps = some hit →
      Return mc fc s w b q.alpha.raw.toInt (q.alpha.raw.toInt + 1) hit.2

/-- The packed scores of publications eligible for exact solving also fit
    strictly inside the sentinels. No range assumption on a TT read is needed. -/
def Fits (r : Int) : Prop := -32767 < r ∧ r < 32767

structure Valid (mc : X86Config) (fc : FlipConfig) (s : State n) : Prop where
  history : Cutoffs.SoundHistory mc fc s.history
  range : ∀ b e, Seen s b e → ExactEndgame e → Fits e.score.toInt
  localResults : ∀ w b a z r, s.Has w b a z r → SoundResult (minimax mc fc b) a z r

theorem Return.sound (result : Return mc fc s w b a z r) (ok : Valid mc fc s) :
    SoundResult (minimax mc fc b) a z r := by
  cases result with
  | search step => exact step.sound (ok.localResults w)
  | solver c a z raw aligned narrow ret => exact c.answer_sound _ _ _ _ _ _ aligned narrow ret
  | cacheCut c a z raw moves sq disc window hit converted =>
    obtain ⟨lo,hi,cut,bound⟩ := c.cacheCut_bound _ _ _ _ _ _ window moves sq disc hit converted
    have := window.ordered
    exact ⟨by omega, by omega, by omega, fun _ => bound, by omega⟩
  | stability a disc hit =>
    obtain ⟨lo,hi,upper,below⟩ := (EndgameStability.cutoffContract_proven mc fc b _ _).2 disc hit
    change disc.value ≤ (ScoreRefresh.toDiscDiff a).raw.toInt at below
    have := ScoreRefresh.disc_floor a
    exact ⟨by omega, by omega, fun _ => upper, by omega, by omega⟩
  | tt a z d checked seen narrow window cut =>
    have valid := Cutoffs.exactEndgame_of_eligible ((canCut_true_iff ..).mp cut).1
    have fits := ok.range _ _ seen valid
    exact (Cutoffs.cutBound _ _ _ _ _ _ narrow (ok.history _ _ seen valid) cut).toSoundResult
      window fits.1 fits.2
  | exactHit d seen eligible tag _ =>
    have valid := Cutoffs.exactEndgame_of_eligible eligible
    have bound := ok.history _ _ seen valid
    have eqv := Int.le_antisymm (bound.1 (by simp [tag])) (bound.2 (by simp [tag]))
    have fits := ok.range _ _ seen valid
    exact ⟨fits.1, fits.2, fun _ => Int.le_of_eq eqv.symm, fun _ => Int.le_of_eq eqv,
      fun _ _ => eqv⟩
  | @deferred e a z pv threshold d checked wide seen window null target cut retry =>
    have result := Cutoffs.deferredHitContract_proven mc fc s.history b e threshold d checked pv
      a z wide ok.history seen target window.ordered null cut (fun p lo hi tag =>
        PvsMoveLoop.Bound.ofSoundResult (ok.localResults _ _ _ _ _ (retry ⟨p,lo,hi,tag⟩)))
    have back : PvsMoveLoop.Bound (minimax mc fc b) (-z) (-a)
        (-(Cutoffs.deferredHitScore pv e a z wide)) := by
      exact ⟨fun below => by have := result.2 (by omega); omega,
        fun above => by have := result.1 (by omega); omega⟩
    apply back.toSoundResult (PvsMoveLoop.reflectedWindow window)
    all_goals
      by_cases needed : NeedWide pv e a z
      · have cert := ok.localResults _ _ _ _ _ (retry needed)
        simp only [NeedWide] at needed
        simp only [Cutoffs.deferredHitScore, ite_eq_left needed, Int.neg_neg]
        first | exact cert.lower | exact cert.upper
      · have fits := ok.range _ _ seen
          (Cutoffs.exactEndgame_of_eligible ((canCut_true_iff ..).mp cut).1)
        simp only [NeedWide] at needed
        simp only [Cutoffs.deferredHitScore, ite_eq_right needed, Int.neg_neg]
        first | exact fits.1 | exact fits.2
  | enhanced q ps hit sel eg window reads found =>
    have bound := Cutoffs.etcBoundFrom mc fc b q ps hit (by
      intro p member e obs eligible
      obtain ⟨m, legal, _, seen⟩ := reads p member e obs eligible
      exact ⟨m, legal, ok.history _ _ seen (Cutoffs.exactEndgame_of_eligible
        (by simpa only [sel,eg] using eligible))⟩) found
    obtain ⟨before,p,after,order,⟨e,obs,eligible,_,_,same⟩,_⟩ :=
      ((PvsEnhancedCutoff.contract_proven q ps).2.1 hit).mp found
    obtain ⟨m,_,_,seen⟩ := reads p (by simp [order]) e obs eligible
    obtain ⟨lo,hi⟩ := ok.range _ _ seen (Cutoffs.exactEndgame_of_eligible
      (by simpa only [sel,eg] using eligible))
    have score : hit.2 = -e.score.toInt := (congrArg Prod.snd same).symm
    apply bound.toSoundResult window <;> unfold PvsMoveLoop.scoreInf <;> omega

/-- An event is performed by one worker. A successful store must cite one
    of that worker's completed full-board calls. A rejected CAS, an abort,
    or discarding speculative work may leave the state unchanged. Cancel
    also permits forgetting all of that worker's call certificates. -/
inductive Step (mc : X86Config) (fc : FlipConfig) (s : State n) (w : Fin n) :
    State n → Prop where
  | complete : Return mc fc s w b a z r → Step mc fc s w (s.record w ⟨b,a,z,r⟩)
  | store (pv : Bool) (a z r : Score) (move : Option (Fin 64)) (depth : Depth)
      (gen : BitVec 8) (ttPv : Bool) (previousKey : Save.Key) (previous written : EntryData) :
      s.Has w b a.raw.toInt z.raw.toInt r.raw.toInt → Window a.raw.toInt z.raw.toInt →
      Save.proposal (Cutoffs.key b) previousKey
        (Packing.newData r move (classify pv r a z) depth Cutoffs.exactSelectivity gen true ttPv)
        previous = some written → Step mc fc s w (s.publish b written)
  | ineligible : ¬ExactEndgame e → Step mc fc s w (s.publish b e)
  | penalize : Seen s b e → 0 < e.depth.toNat → Step mc fc s w (s.publish b (Packing.penalized e))
  | skip : Step mc fc s w s
  | cancel : Step mc fc s w {s with completed := fun i => if i = w then [] else s.completed i}

/-- Both native cache-hit sites explicitly store Lower at the cache's exact
    selectivity, even when the surrounding search is selective. Neither the
    certificate nor the store requires the surrounding search's selectivity. -/
theorem Step.store_cache_cut {s : State n} (w : Fin n) (mc : X86Config) (fc : FlipConfig)
    (b : Position) (c : SolverCall) (a z raw : ScoreRefresh.Score)
    (moves : List (GeneratedSquare mc b.val)) (sq : Bitboard.Square) (disc : Int)
    (window : Window a.raw.toInt z.raw.toInt) (hit : c.cacheCut mc fc b z moves = some (sq, disc))
    (converted : ScoreRefresh.fromDiscDiff c.checked ⟨BitVec.ofInt 32 disc⟩ = .ok raw)
    (depth : Depth) (gen : BitVec 8) (ttPv : Bool) (oldKey : Save.Key) (old written : EntryData)
    (saved : Save.proposal (Cutoffs.key b) oldKey (Packing.newData ⟨raw.raw⟩ (some sq)
      .lower depth EndgameCacheCutoff.selectivity gen true ttPv) old = some written) :
    let finished := s.record w ⟨b,a.raw.toInt,z.raw.toInt,raw.raw.toInt⟩
    Step mc fc s w finished ∧ Step mc fc finished w (finished.publish b written) := by
  let high := (c.cacheCut_bound mc fc b _ _ _ window moves sq disc hit converted).2.2.1
  refine ⟨.complete (.cacheCut c _ _ _ moves sq disc window hit converted), ?_⟩
  apply Step.store false ⟨a.raw⟩ ⟨z.raw⟩ ⟨raw.raw⟩ (some sq) depth gen ttPv oldKey old written
  · simp [State.Has, State.record]
  · exact window
  · simpa only [classify, ite_eq_left high, EndgameCacheCutoff.selectivity, Cutoffs.exactSelectivity] using saved

private theorem validEmpty (mc : X86Config) (fc : FlipConfig) (n : Nat) :
    Valid mc fc (State.empty n) := by
  constructor <;> simp [State.empty, Seen, State.Has, Cutoffs.SoundHistory]

private theorem Valid.publish (ok : Valid mc fc s)
    (hist : Cutoffs.SoundHistory mc fc (s.history ++ [(b,e)]))
    (fits : ExactEndgame e → Fits e.score.toInt) : Valid mc fc (s.publish b e) := by
  refine ⟨hist, ?_, ok.localResults⟩
  intro board data present eligible
  rcases List.mem_append.mp present with prior | added
  · exact ok.range _ _ prior eligible
  · obtain ⟨rfl,rfl⟩ := Prod.mk.inj (List.mem_singleton.mp added)
    exact fits eligible

theorem Step.preserve (act : Step mc fc s w next) (ok : Valid mc fc s) :
    Valid mc fc next := by
  cases act with
  | @complete board lo hi score returned =>
    refine ⟨ok.history, ok.range, ?_⟩
    intro i b a z r member
    by_cases same : i = w
    · subst i
      have added : (⟨b,a,z,r⟩ : Node) ∈ ⟨board,lo,hi,score⟩ :: s.completed w := by
        simpa [State.Has, State.record] using member
      rcases List.mem_cons.mp added with eqn | past
      · cases eqn
        exact returned.sound ok
      · exact ok.localResults _ _ _ _ _ past
    · exact ok.localResults _ _ _ _ _ (by simpa [State.Has, State.record, same] using member)
  | store pv a z r move depth gen ttPv previousKey previous written finished window put =>
    have certified := ok.localResults _ _ _ _ _ finished
    have stored := Cutoffs.storeContract_proven mc fc s.history _ pv a z r move depth gen ttPv
      previousKey previous written ok.history window certified put
    exact ok.publish stored.2 (fun _ => stored.1 ▸ And.intro certified.lower certified.upper)
  | ineligible other =>
    exact ok.publish (ok.history.append_other _ _ other) (fun exactEntry => (other exactEntry).elim)
  | @penalize board e old _ =>
    exact ok.publish (ok.history.append_penalty _ _ old) (fun exactEntry => ok.range board e old exactEntry)
  | skip => exact ok
  | cancel =>
    refine ⟨ok.history, ok.range, ?_⟩
    intro i b a z r member
    by_cases same : i = w
    · simp [State.Has, same] at member
    · exact ok.localResults _ _ _ _ _ (by simpa [State.Has, same] using member)

/-- A finite interleaving of steps of any workers, starting with an empty
    shared history and empty local results. No fairness or termination is required. -/
inductive Reachable (mc : X86Config) (fc : FlipConfig) : State n → Prop where
  | empty : Reachable mc fc (State.empty n)
  | step : Reachable mc fc s → Step mc fc s w next → Reachable mc fc next

theorem Reachable.valid (run : Reachable mc fc s) : Valid mc fc s := by
  induction run with
  | empty => exact validEmpty _ _ _
  | step _ act ih => exact act.preserve ih

theorem Reachable.history_sound (run : Reachable mc fc s) : Cutoffs.SoundHistory mc fc s.history :=
  run.valid.history

theorem Reachable.completed_sound (run : Reachable mc fc s) (has : s.Has w b a z r) :
    SoundResult (minimax mc fc b) a z r :=
  run.valid.localResults _ _ _ _ _ has

/-- A worker can publish an inside-window PV result and another worker can
    actually pass the checked TT cutoff for any valid zero window. The entry
    is built by the same classifier and save proposal used by `Step.store`. -/
theorem Reachable.store_then_cut {s : State n} (run : Reachable mc fc s) (writer reader : Fin n)
    (b : Position) (a z r lo hi : Score) (depth : BitVec 8) (oldKey : Save.Key) (old : EntryData)
    (has : s.Has writer b a.raw.toInt z.raw.toInt r.raw.toInt)
    (window : Window a.raw.toInt z.raw.toInt) (lower : a.raw.toInt < r.raw.toInt)
    (upper : r.raw.toInt < z.raw.toInt) (query : Window lo.raw.toInt hi.raw.toInt)
    (narrow : hi.raw.toInt = lo.raw.toInt + 1) :
    ∃ e : EntryData, Step mc fc s writer (s.publish b e) ∧
      canCut true e hi (depth.setWidth 32) exactSelectivity true = .ok true ∧
      Step mc fc (s.publish b e) reader ((s.publish b e).record reader ⟨b,lo.raw.toInt,hi.raw.toInt,r.raw.toInt⟩) := by
  let d := depth.setWidth 32
  let e := Packing.newData r none .exact d exactSelectivity 0 true true
  have tag : classify true r a z = .exact := (classify_contract ..).2.1.mpr ⟨rfl,lower,upper⟩
  have put : Step mc fc s writer (s.publish b e) :=
    .store true a z r none d 0 true oldKey old e has window (by simp [tag, Save.proposal, e, Packing.newData])
  have cert := run.completed_sound has
  have score : e.score.toInt = r.raw.toInt := StoredBound.narrow_score r cert.lower cert.upper
  have eligible : Eligible e d exactSelectivity true := by
    refine ⟨Or.inr (by change ((1#8 ||| 2#8).getLsbD 0) = true; decide), ?_, by change 5 ≤ min (5#8).toNat 5; decide⟩
    simpa [e, d, Packing.newData] using (Nat.mod_le depth.toNat 4294967296)
  have cut : canCut true e hi d exactSelectivity true = .ok true := by
    apply (canCut_true_iff ..).mpr
    refine ⟨eligible, Or.inr (by rw [score]; have := cert.lower; omega), ?_⟩
    by_cases high : hi.raw.toInt ≤ e.score.toInt
    · exact Or.inl ⟨high, by change (3#8).getLsbD 0 = true; decide⟩
    · exact Or.inr ⟨by omega, by change (3#8).getLsbD 1 = true; decide⟩
  have seen : Seen (s.publish b e) b e := by simp [Seen, State.publish]
  refine ⟨e, put, cut, ?_⟩
  rw [← score]
  exact .complete (.tt lo hi d true seen narrow query cut)

def Contract : Prop :=
  ∀ n mc fc (s : State n), Reachable mc fc s →
    Cutoffs.SoundHistory mc fc s.history ∧
    ∀ w b a z r, s.Has w b a z r → a < r → r < z → r = minimax mc fc b

theorem contract_proven : Contract := by
  intro n mc fc s run
  exact ⟨run.history_sound, fun _ _ _ _ _ has lo hi => (run.completed_sound has).exact lo hi⟩

end NeuralReversi.PvsParallel.History
