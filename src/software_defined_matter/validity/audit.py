"""Audit a part's validity rules over its whole declared domain.

Each rule ends with one of these statuses, and each status says what backs it:

======== ============== ===================================================================
status   basis          meaning
======== ============== ===================================================================
proven   proof          an outward-rounded interval enclosure of the margin is positive on
                        every box covering the domain
violated counterexample a concrete parameter point inside the domain where the rule fails;
                        ``b_certain`` when interval evaluation at the point confirms it
                        beyond rounding
undecided evidence      the box budget ran out, the rule's own or the audit's total;
                        ``n_samples`` points were evaluated and none failed, which is
                        evidence and not proof
unbounded none          the rule reads a free param that has no bounds
unsupported none        the rule's expression has a node the evaluator cannot enclose, or
                        checking it raised (the message says what); one rule never stops the
                        audit of the others
======== ============== ===================================================================

What it does not claim: that the rule table is complete (unchecked node kinds are listed),
anything about geometry between nodes (two bodies touching, a wall thinner than a process
limit), or anything outside the box narrowed by the hard constraints it could evaluate. A soft
constraint (one whose source is a process rule or a requirement, ``provenance.SOFT_KINDS``) is
one a design may cross, so no proof assumes it: the report lists it as not used and says why.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from software_defined_matter.provenance import SOFT_KINDS, SourceError, constraint_source
from software_defined_matter.validity import dual
from software_defined_matter.validity.domain import (
    Domain,
    UnboundedParam,
    build_domain,
    dual_lookup,
    variables_of,
)
from software_defined_matter.validity.dual import UnsupportedExpr
from software_defined_matter.validity.interval import DomainError, Iv
from software_defined_matter.validity.rules import Rule, collect_rules
from software_defined_matter.validity.search import (
    BUDGET_SPENT,
    Budget,
    Margin,
    Outcome,
    search,
)

if TYPE_CHECKING:
    from software_defined_matter.model import Constraint, Part

N_MAX_BOXES = 20_000
BASIS = {
    "proven": "proof",
    "violated": "counterexample",
    "undecided": "evidence",
    "unbounded": "none",
    "unsupported": "none",
}


class ValidityError(AssertionError):
    """A part has rules that are violated or could not be proven."""


@dataclass(frozen=True)
class RuleResult:
    rule: Rule
    status: str
    outcome: Outcome | None
    detail: str = ""

    @property
    def basis(self) -> str:
        return BASIS[self.status]

    def __str__(self) -> str:
        head = f"[{self.status} / {self.basis}] {self.rule}"
        o = self.outcome
        if self.status == "violated" and o is not None and o.witness is not None:
            at = ", ".join(f"{k}={v:.6g}" for k, v in o.witness.items()) or "the nominal point"
            sure = "" if o.b_witness_certain else " (within rounding of zero)"
            return f"{head}\n    fails at {at}: margin {o.d_witness_margin:.6g}{sure}"
        if self.status == "undecided" and o is not None:
            low = (
                "no feasible sample"
                if o.d_min_sampled is None
                else f"lowest margin {o.d_min_sampled:.6g}"
            )
            return f"{head}\n    {o.detail}; {o.n_samples} sampled points, {low}"
        if self.status == "proven" and o is not None and o.enclosure is not None:
            return f"{head}\n    margin enclosure {o.enclosure} ({o.n_boxes} boxes)"
        return f"{head}\n    {self.detail}" if self.detail else head


@dataclass(frozen=True)
class ValidityReport:
    part_name: str
    domain: Domain
    results: list[RuleResult]
    covered: dict[str, int]
    unchecked: dict[str, int]
    unused_constraints: dict[str, str]
    findings: list[str]

    def by_status(self, status: str) -> list[RuleResult]:
        return [r for r in self.results if r.status == status]

    @property
    def b_proven(self) -> bool:
        return not self.findings and all(r.status == "proven" for r in self.results)

    def format(self) -> str:
        lines = [f"validity audit: {self.part_name}"]
        dims = ", ".join(
            f"{n} {b}" for n, b in zip(self.domain.names, self.domain.box, strict=True)
        )
        lines.append(f"  domain: {dims or '(no variables)'}")
        counts = {s: len(self.by_status(s)) for s in BASIS}
        lines.append("  rules: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n))
        lines += [f"  finding: {f}" for f in self.findings]
        lines += [f"  constraint not used: {k}: {v}" for k, v in self.unused_constraints.items()]
        if self.unchecked:
            lines.append(
                "  node kinds with no declared rules: "
                + ", ".join(f"{k} x{n}" for k, n in sorted(self.unchecked.items()))
            )
        order = ["violated", "undecided", "unbounded", "unsupported", "proven"]
        for status in order:
            lines += ["  " + str(r).replace("\n", "\n  ") for r in self.by_status(status)]
        return "\n".join(lines)


def _constraint_margin(c: Constraint) -> Margin:
    rhs = float(c.rhs)
    if c.op in (">", ">="):
        e: Any = {"type": "binop", "op": "-", "lhs": c.expr, "rhs": rhs}
    else:
        e = {"type": "binop", "op": "-", "lhs": rhs, "rhs": c.expr}
    return Margin(e, c.op in (">", "<"), float(c.tolerance), equality=c.op == "==")


def _not_assumed(part: Part, name: str) -> str | None:
    """Why no proof may assume constraint ``name``, or ``None`` when it is hard. A design may
    cross a soft one (its source's kind is in ``SOFT_KINDS``). A source that cannot be read
    cannot say the constraint is hard, so it is not assumed either."""
    try:
        source = constraint_source(part, name)
    except SourceError as exc:
        return f"its source could not be read, so no proof assumes it: {exc}"
    if source is not None and source.kind in SOFT_KINDS:
        return f"soft ({source.kind}): a design may cross it, so no proof assumes it"
    return None


def _usable_constraints(part: Part, domain: Domain) -> tuple[list[tuple[Margin, set[str]]], dict]:
    usable: list[tuple[Margin, set[str]]] = []
    unused: dict[str, str] = {}
    pts = domain.box
    for c in part.constraints:
        if (why := _not_assumed(part, c.name)) is not None:
            unused[c.name] = why
            continue
        try:
            m = _constraint_margin(c)
            names = variables_of(m.expr, domain)
            dual.evaluate(m.expr, dual_lookup(domain, domain.names, pts), len(domain.names))
        except (UnsupportedExpr, UnboundedParam) as exc:
            unused[c.name] = str(exc)
            continue
        except DomainError:
            pass  # undefined somewhere on the whole box; boxes will narrow it
        except Exception as exc:  # noqa: BLE001 - one odd constraint must not stop the audit
            unused[c.name] = f"could not be read: {type(exc).__name__}: {exc}"
            continue
        usable.append((m, names))
    return usable, unused


def _dims(rule_vars: set[str], usable: list[tuple[Margin, set[str]]]) -> tuple[set[str], list]:
    dims, picked = set(rule_vars), []
    grew = True
    while grew:
        grew = False
        for m, names in usable:
            if m not in picked and names & dims:
                picked.append(m)
                dims |= names
                grew = True
    return dims, picked


def _nominal_findings(part: Part, domain: Domain) -> list[str]:
    out = []
    for name, x, b in zip(domain.names, domain.nominal, domain.box, strict=True):
        if not b.lo <= x <= b.hi:
            out.append(f"param {name!r}: value {x:g} is outside its range {b}")
    return out


def check_rule(
    rule: Rule, domain: Domain, usable: list, n_max_boxes: int, budget: Budget | None = None
) -> RuleResult:
    """One rule's status. Anything raised while checking it (a missing field, a deep
    expression, a float error the evaluator does not expect) is that rule's ``unsupported``
    result with the message, never an error for the whole audit."""
    try:
        return _check_rule(rule, domain, usable, n_max_boxes, budget)
    except Exception as exc:  # noqa: BLE001 - the audit runs on a request path
        return RuleResult(
            rule, "unsupported", None, f"checking it raised {type(exc).__name__}: {exc}"
        )


def _check_rule(
    rule: Rule, domain: Domain, usable: list, n_max_boxes: int, budget: Budget | None
) -> RuleResult:
    margin = Margin(rule.margin, rule.strict)
    try:
        rule_vars = variables_of(margin.expr, domain)
    except UnboundedParam as exc:
        return RuleResult(rule, "unbounded", None, str(exc))
    except UnsupportedExpr as exc:
        return RuleResult(rule, "unsupported", None, str(exc))
    dims, picked = _dims(rule_vars, usable)
    ordered = tuple(n for n in domain.names if n in dims)
    try:
        outcome = search(margin, picked, domain, ordered, n_max_boxes, budget)
    except UnsupportedExpr as exc:
        return RuleResult(rule, "unsupported", None, str(exc))
    return RuleResult(rule, outcome.status, outcome)


def audit_part(
    part: Part,
    *,
    n_max_boxes: int = N_MAX_BOXES,
    n_total_boxes: int | None = None,
    seconds: float | None = None,
) -> ValidityReport:
    """Check every validity rule of ``part`` over its declared domain.

    ``n_max_boxes`` bounds each rule's search. ``n_total_boxes`` and ``seconds`` bound the
    whole audit, for a caller on a request path: once either runs out, every rule not yet
    checked is ``undecided`` and says why."""
    domain = build_domain(part)
    walked = collect_rules(part)
    usable, unused = _usable_constraints(part, domain)
    budget = Budget.of(n_total_boxes, seconds)
    results = []
    for r in walked.rules:
        if budget.spent():
            results.append(RuleResult(r, "undecided", None, f"not checked: {BUDGET_SPENT}"))
        else:
            results.append(check_rule(r, domain, usable, n_max_boxes, budget))
    results += [RuleResult(r, "unsupported", None, why) for r, why in walked.unreadable]
    return ValidityReport(
        part.name,
        domain,
        results,
        walked.covered,
        walked.unchecked,
        unused,
        _nominal_findings(part, domain),
    )


def assert_valid(part: Part, *, n_max_boxes: int = N_MAX_BOXES) -> ValidityReport:
    """Raise :class:`ValidityError` unless every rule is proven; return the report."""
    report = audit_part(part, n_max_boxes=n_max_boxes)
    if not report.b_proven:
        raise ValidityError(report.format())
    return report


__all__ = [
    "Iv",
    "RuleResult",
    "ValidityError",
    "ValidityReport",
    "assert_valid",
    "audit_part",
    "check_rule",
]
