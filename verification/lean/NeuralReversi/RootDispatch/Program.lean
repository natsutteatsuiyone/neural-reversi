module

@[expose] public section

namespace NeuralReversi.RootDispatch

inductive Phase where
  | midgame (maxDepth : Nat)
  | endgame (last : Nat)
  deriving DecidableEq

def timedPhase (empties : Nat) (tracked : Option Nat) (deadline cached : Bool) : Phase :=
  if empties ≤ 14 ∨ tracked.any (fun start => decide (empties ≤ start)) ∨
      (deadline && cached) then .endgame 5
  else .midgame empties

def updateTracking (empties : Nat) (tracked : Option Nat) (endgame : Bool) (selectivity : Nat) :
    Option Nat :=
  match tracked.filter (fun start => decide (empties ≤ start)) with
  | some start => some start
  | none => if 0 < empties ∧ endgame = true ∧ 2 ≤ selectivity then some (empties - 1) else none

end NeuralReversi.RootDispatch
