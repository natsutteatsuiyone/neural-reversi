"""Bounded TLC checks for session-wide GGS move and ponder scheduling."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="ggs-ponder",
    model_dir=Path(__file__).resolve().parent,
    tla_module="GgsPonder",
    mutants={
        "allow_partial_wait": "OnlyConfirmedStarts",
        "ignore_retired": "OnlyConfirmedStarts",
        "ignore_resync": "OnlyConfirmedStarts",
        "retain_sibling_cache": "OnlyConfirmedStarts",
        "ignore_sibling": "OnlyConfirmedStarts",
        "global_last_play": "OnlyConfirmedStarts",
        "stop_after_move": "PreemptBeforeSearch",
        "skip_admission_preemption": "NoPonderWhileBlocked",
        "skip_failed_resume": "ReadyGamesPonder",
        "skip_retired_resume": "ReadyGamesPonder",
        "skip_unknown_end_resume": "ReadyGamesPonder",
        "skip_spectator_resume": "ReadyGamesPonder",
    },
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
