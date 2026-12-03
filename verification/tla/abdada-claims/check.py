"""Bounded TLC checks for abdada-claims."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="abdada-claims",
    model_dir=Path(__file__).resolve().parent,
    tla_module="AbdadaClaims",
    mutants={
        "blind_acquire": "CountsMatchGuards",
        "clear_shared": "CountsMatchGuards",
        "retain_released": "CountsMatchGuards",
    },
    deep_overrides={"Ways": "1", "Workers": "3"},
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
