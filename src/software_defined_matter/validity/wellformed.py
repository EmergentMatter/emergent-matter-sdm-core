"""Is a part well formed: are the numbers in its graph allowed to be what they are?

Three rules, in order of how much they matter:

1. **No typed-in number depends on a free param** (required). A number the builder computed
   from a free param keeps its nominal value when an optimizer or a slider moves the param, so
   the part off the nominal design is inconsistent and its gradient misses the dependence.
   Such a number must be a ``$ref`` or an expression. Checking it needs the builder
   (:func:`~software_defined_matter.validity.trace.trace_numbers`); from the graph
   alone the rule is reported as not checked.
2. **Every named constant has a source** (expected). A fixed param needs a pointer in
   ``metadata["sources"]["params"]`` (:mod:`software_defined_matter.provenance`) saying where it
   came from.
3. **What stays baked** (allowed, counted). A number that depends only on fixed inputs may stay
   a number until a core node can compute it, but it should say which inputs and which commit
   it was computed from. No section records that yet (sources hold only params and
   constraints), so this rule only counts.

Rule 1 is what makes optimization, live sliders and the validity audit true off the nominal
design. Rules 2 and 3 are provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from software_defined_matter.validity.coverage import CoverageReport, number_coverage

if TYPE_CHECKING:
    from software_defined_matter.model import Part
    from software_defined_matter.validity.trace import Explained, TraceReport


@dataclass
class WellFormedReport:
    coverage: CoverageReport
    #: rule 1: numbers that depend on a free param; None when no trace was given
    stale: list[Explained] | None
    #: rule 2: fixed params with no source pointer
    unsourced: list[str]
    #: rule 3: typed-in numbers that may stay baked (no free-param dependence), counted
    baked: int | None
    free_params: list[str] = field(default_factory=list)

    @property
    def b_ok(self) -> bool:
        """Rules 1 and 2 hold. Rule 1 unchecked counts as not ok."""
        return self.stale is not None and not self.stale and not self.unsourced

    def format(self) -> str:
        if self.stale is None:
            r1 = "not checked: needs the builder and its config (trace_numbers)"
        else:
            r1 = (
                "ok"
                if not self.stale
                else f"{len(self.stale)} typed-in numbers depend on a free param"
            )
        r2 = "ok" if not self.unsourced else "no source for " + ", ".join(self.unsourced)
        r3 = "unknown" if self.baked is None else f"{self.baked} numbers stay baked (no record yet)"
        return "\n".join(
            [
                f"well formed: {self.coverage.part_name}: {'yes' if self.b_ok else 'no'}",
                f"  1. no number depends on a free param: {r1}",
                f"  2. every named constant has a source: {r2}",
                f"  3. baked numbers: {r3}",
            ]
        )


def check_well_formed(part: Part, trace: TraceReport | None = None) -> WellFormedReport:
    """Rules 1 to 3 for ``part``; pass a trace of its magic numbers to check rule 1."""
    cov = number_coverage(part)
    free = sorted(n for n, p in part.params.items() if p.free and p.expr is None)
    if trace is None:
        return WellFormedReport(cov, None, cov.unsourced_constants(), None, free)
    free_fields = {f for f, p in trace.declared.items() if p in free}
    magic = {n.path for n in cov.magic()}
    traced = [e for path, e in trace.numbers.items() if path in magic]
    stale = [e for e in traced if set(e.slopes) & free_fields]
    baked = len(traced) - len(stale)
    return WellFormedReport(cov, stale, cov.unsourced_constants(), baked, free)
