"""Model audits: check that a part is valid at every point of its declared domain.

See :mod:`software_defined_matter.validity.audit` for what each result claims.
"""

from __future__ import annotations

from software_defined_matter.validity.audit import (
    RuleResult,
    ValidityError,
    ValidityReport,
    assert_valid,
    audit_part,
)
from software_defined_matter.validity.rules import NODE_RULES, Rule

__all__ = [
    "NODE_RULES",
    "Rule",
    "RuleResult",
    "ValidityError",
    "ValidityReport",
    "assert_valid",
    "audit_part",
]
