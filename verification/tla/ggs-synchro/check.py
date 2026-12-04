"""Bounded TLC checks for GGS Synchro child isolation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="ggs-synchro",
    model_dir=Path(__file__).resolve().parent,
    tla_module="GgsSynchro",
    mutants={
        "share_color": "ColorFromOwnReport",
        "require_sibling_idle": "StartOnReportedChild",
        "send_to_sibling": "DeliverToCurrentChild",
        "misroute_callback": "DeliverToCurrentChild",
        "child_end_stops_sibling": "WorkersMatchLiveTurns",
        "keep_ended_worker": "WorkersMatchLiveTurns",
        "parent_end_keeps_child": "WorkersMatchLiveTurns",
    },
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
