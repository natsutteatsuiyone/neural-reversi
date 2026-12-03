"""Bounded TLC checks for abdada-moves."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="abdada-moves",
    model_dir=Path(__file__).resolve().parent,
    tla_module="AbdadaMoves",
    mutants={
        "discard_busy": "Partition",
        "wrong_tt_sign": "ReturnedBound",
        "skip_pv_retry": "ReturnedBound",
        "trust_pv_bound": "ReturnedBound",
        "sibling_before_eldest": "EldestFirst",
    },
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
