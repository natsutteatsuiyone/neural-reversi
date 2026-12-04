"""Bounded TLC checks for GGS message and search-completion ordering."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="ggs-receive",
    model_dir=Path(__file__).resolve().parent,
    tla_module="GgsReceive",
    mutants={
        "drain_early": "SessionCallsInOrder",
        "ignore_blank_pending": "SessionCallsInOrder",
        "skip_alert": "SessionCallsInOrder",
        "first_message_only": "SessionCallsInOrder",
        "reverse_messages": "SessionCallsInOrder",
        "drain_before_messages": "SessionCallsInOrder",
        "reverse_results": "SessionCallsInOrder",
        "drop_tail": "SessionCallsInOrder",
        "use_pre_batch_state": "OnlyCurrentCommands",
    },
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
