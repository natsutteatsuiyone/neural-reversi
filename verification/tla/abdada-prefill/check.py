"""Check speculative sibling TT production, interruption and deferred PV replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="abdada-prefill",
    model_dir=Path(__file__).resolve().parent,
    tla_module="AbdadaPrefill",
    mutants={
        "keep_sentinel": "ScopeClosed",
        "store_unwind": "PublishedBounds",
        "use_prefill_score": "ReturnedBound",
        "trust_in_window": "ReturnedBound",
    },
    deep_overrides={"Frames": "4"},
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
