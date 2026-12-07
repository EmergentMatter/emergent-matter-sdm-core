"""The ladder of example parts (`validity_examples`): each design as first written fails somewhere
in its domain, and every other version (fixed, constrained, baked) proves with no violation."""

from __future__ import annotations

import pytest

from software_defined_matter.validity import audit_part
from tests.validity_examples import RUNGS

CASES = [(rung.__name__, label, part) for rung in RUNGS for label, part in rung().versions]


@pytest.mark.parametrize(("rung", "label", "part"), CASES, ids=[f"{r}: {lb}" for r, lb, _ in CASES])
def test_a_first_draft_fails_somewhere_and_every_other_version_proves(rung, label, part) -> None:
    report = audit_part(part)
    violated = report.by_status("violated")
    if label.startswith("as first written"):
        assert violated, f"{rung} {label}: expected a violation"
    else:
        assert not violated, f"{rung} {label}: {[str(r) for r in violated]}"
        assert not report.by_status("undecided"), f"{rung} {label}: undecided rules"
