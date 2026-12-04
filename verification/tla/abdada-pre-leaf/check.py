"""Check the pre-leaf move buffer and deferred replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="abdada-pre-leaf",
    model_dir=Path(__file__).resolve().parent,
    tla_module="AbdadaPreLeaf",
    mutants={
        "drop_first": "Coverage",
        "repeat_tt": "Coverage",
        "queue_single": "SingleChildDirect",
        "wrong_slot": "Coverage",
        "child_sign": "ReturnedBound",
    },
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
