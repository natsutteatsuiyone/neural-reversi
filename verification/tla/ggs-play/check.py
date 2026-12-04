"""Bounded TLC checks for GGS session search and play decisions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="ggs-play",
    model_dir=Path(__file__).resolve().parent,
    tla_module="GgsPlay",
    mutants={
        "keep_search_on_opponent_turn": "WorkerOnCurrentBoard",
        "accept_replaced_worker": "CurrentResultOnly",
        "ignore_board_change": "StartOnEligibleSnapshot",
        "ignore_played_board": "StartOnEligibleSnapshot",
        "retry_after_resign": "StartOnEligibleSnapshot",
        "forget_child_end": "StartOnEligibleSnapshot",
        "drop_pass": "CurrentResultDelivered",
        "search_terminal_board": "StartOnEligibleSnapshot",
    },
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
