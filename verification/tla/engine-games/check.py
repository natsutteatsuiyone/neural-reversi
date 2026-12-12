"""Check the game line, engine turn and record lock across callbacks, resize and reset."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="engine-games",
    model_dir=Path(__file__).resolve().parent,
    tla_module="EngineGames",
    mutants={
        "hold_lock_in_begin": "Deadlock",
        "hold_lock_in_iteration": "Deadlock",
        "hold_lock_in_final": "Deadlock",
        "reset_locks_before_turn": "Deadlock",
        "resize_skips_line": "TableStable",
        "release_line_before_begin": "KeepsPlace",
        "release_turn_before_begin": "KeepsTurn",
    },
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
