"""Check the ABDADA helper's Multi-PV mask and result handoff."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="abdada-root-moves",
    model_dir=Path(__file__).resolve().parent,
    tla_module="AbdadaRootMoves",
    mutants={
        "skip_swap": "Partition",
        "last_tie": "StableWinner",
        "global_winner": "EligibleWinner",
        "reset_prefix": "Transferred",
        "write_by_rank": "Transferred",
        "copy_root_score": "Transferred",
    },
    deep_overrides={"Moves": "4"},
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
