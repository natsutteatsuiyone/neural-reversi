"""Bounded TLC checks for abdada-root."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="abdada-root",
    model_dir=Path(__file__).resolve().parent,
    tla_module="AbdadaRoot",
    mutants={
        "ignore_winner": "CurrentReturn",
        "cache_abort": "Property:StoppedAbortWins",
        "stale_completion": "CurrentWinner",
        "skip_drain": "SnapshotComplete",
    },
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
