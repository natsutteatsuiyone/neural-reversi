"""Bounded model checking of GGS request admission and match recovery."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlc_runner import SuiteSpec, run_suite_cli

SUITE = SuiteSpec(
    name="ggs-admission",
    model_dir=Path(__file__).resolve().parent,
    tla_module="GgsAdmission",
    mutants={
        "reserve_per_child": "OneReservationPerParent",
        "charge_active_refresh": "OneReservationPerParent",
        "release_on_withdrawal": "RequestReservations",
        "ignore_pending_offers": "AdmissionDecision",
        "charge_pending_on_create": "AdmissionDecision",
        "forget_spectator": "IgnoredParentsStayInactive",
        "lose_child_end_on_recovery": "EndedChildStaysClosed",
        "forget_rejection": "IgnoredParentsStayInactive",
        "drop_admission": "AdmittedParents",
    },
    deep_overrides={"Limit": "2"},
    pluscal=False,
)

if __name__ == "__main__":
    sys.exit(run_suite_cli(SUITE))
