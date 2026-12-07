"""Prove one rule over the domain, or find a point where it fails.

1. **Corners.** Evaluate the rule at the nominal point and at every corner of the box
   over the variables it reads (up to :data:`N_CORNER_DIMS` of them; beyond that, a
   seeded random :data:`N_CORNER_SAMPLES` corners). The worst feasible failure is the
   counterexample. Most validity failures of a parametric part sit at a corner.
2. **Branch and bound.** Enclose the rule's margin over a box. Positive everywhere: that
   box is proven. Negative everywhere on a box the constraints certainly allow: the box
   fails. Otherwise test the centre and split the box along its widest variable
   (relative to that variable's full range). Boxes the constraints certainly exclude are
   dropped. The search is best-first, lowest margin bound first, and stops at
   ``n_max_boxes``.

A :class:`Budget` bounds what one audit spends across all its rules (a box count, a
deadline, or both), so a part with many undecided rules cannot run on inside a request; a rule
cut short by it is undecided and says so.

The variables searched are the ones the rule reads, plus those of any constraint that
shares a variable with them (repeated until nothing new joins). Every other variable
stays at its nominal value, which is sound because the rule does not read it and no
usable constraint ties it to one the rule does.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from software_defined_matter.validity import dual
from software_defined_matter.validity.domain import Domain, dual_lookup, eval_float
from software_defined_matter.validity.interval import DomainError, Iv

N_CORNER_DIMS = 10
N_CORNER_SAMPLES = 1024
#: A box narrower than this fraction of the full range in every variable is not split.
D_MIN_REL_WIDTH = 1e-9


@dataclass(frozen=True)
class Margin:
    """A margin expression and whether zero counts as failing (strict) or passing."""

    expr: Any
    strict: bool
    tolerance: float = 0.0
    equality: bool = False

    def passes(self, m: float) -> bool:
        if self.equality:
            return abs(m) <= self.tolerance
        return m > -self.tolerance if self.strict else m >= -self.tolerance

    def proven(self, enc: Iv) -> bool:
        if self.equality:
            return -self.tolerance <= enc.lo and enc.hi <= self.tolerance
        return enc.lo > -self.tolerance if self.strict else enc.lo >= -self.tolerance

    def refuted(self, enc: Iv) -> bool:
        if self.equality:
            return enc.lo > self.tolerance or enc.hi < -self.tolerance
        return enc.hi <= -self.tolerance if self.strict else enc.hi < -self.tolerance


@dataclass
class Budget:
    """What one audit may spend across all its rules: boxes searched, a deadline (a
    ``time.monotonic()`` value), both or neither."""

    n_boxes: int | None = None
    deadline: float | None = None

    @classmethod
    def of(cls, n_boxes: int | None = None, seconds: float | None = None) -> Budget:
        return cls(n_boxes, None if seconds is None else time.monotonic() + seconds)

    def spent(self) -> bool:
        if self.n_boxes is not None and self.n_boxes <= 0:
            return True
        return self.deadline is not None and time.monotonic() >= self.deadline

    def take(self) -> None:
        if self.n_boxes is not None:
            self.n_boxes -= 1


#: What a rule cut short by the audit's budget says.
BUDGET_SPENT = "the audit's total budget ran out"


@dataclass(frozen=True)
class Outcome:
    status: str  # "proven" | "violated" | "undecided"
    witness: dict[str, float] | None
    d_witness_margin: float | None
    b_witness_certain: bool
    enclosure: Iv | None
    n_boxes: int
    n_samples: int
    d_min_sampled: float | None
    detail: str = ""


class _Search:
    def __init__(
        self, rule: Margin, constraints: list[Margin], domain: Domain, dims: tuple[str, ...]
    ) -> None:
        self.rule, self.constraints, self.domain, self.dims = rule, constraints, domain, dims
        self.root = tuple(domain.box[domain.index[d]] for d in dims)
        self.n_samples = 0
        self.d_min_sampled: float | None = None
        self.worst: tuple[float, dict[str, float]] | None = None

    # ── points ──
    def point_margin(self, point: Mapping[str, float]) -> float | None:
        """The rule's margin at a feasible point, ``-inf`` if undefined, None if infeasible."""
        for c in self.constraints:
            try:
                if not c.passes(eval_float(c.expr, point, self.domain)):
                    return None
            except ValueError:
                return None
        self.n_samples += 1
        try:
            m = eval_float(self.rule.expr, point, self.domain)
        except ValueError:
            m = -math.inf
        if self.d_min_sampled is None or m < self.d_min_sampled:
            self.d_min_sampled = m
        if not self.rule.passes(m) and (self.worst is None or m < self.worst[0]):
            self.worst = (m, dict(point))
        return m

    def corners(self) -> None:
        nominal = {d: self.domain.nominal[self.domain.index[d]] for d in self.dims}
        self.point_margin(nominal)
        ends = [(x.lo, x.hi) for x in self.root]
        if len(self.dims) <= N_CORNER_DIMS:
            picks: Any = itertools.product(*ends)
        else:
            rng = random.Random(0)
            picks = ([rng.choice(e) for e in ends] for _ in range(N_CORNER_SAMPLES))
        for corner in picks:
            self.point_margin(dict(zip(self.dims, corner, strict=True)))

    # ── boxes ──
    def at(self, m: Margin, box: tuple[Iv, ...]) -> dual.Dual:
        return dual.evaluate(m.expr, dual_lookup(self.domain, self.dims, box), len(self.dims))

    def enclose(self, m: Margin, box: tuple[Iv, ...]) -> Iv | None:
        centre = tuple(x.mid for x in box)
        try:
            at_box = self.at(m, box)
            at_c = self.at(m, tuple(Iv.point(c) for c in centre))
            enc = dual.enclose(at_box, at_c, box, centre)
            return self.monotone(m, at_box, box) or enc
        except DomainError:
            return None

    def monotone(self, m: Margin, at_box: dual.Dual, box: tuple[Iv, ...]) -> Iv | None:
        """The exact range when every partial has one sign on the box: min and max are corners.

        Plain and mean-value enclosures of a margin that is exactly zero at a corner come out
        an ulp below zero, so a rule met with equality at a bound could never be proven.
        """
        if at_box.g is None or not box or any(g.lo < 0.0 < g.hi for g in at_box.g):
            return None
        low = tuple(
            Iv.point(x.lo if g.lo >= 0.0 else x.hi) for g, x in zip(at_box.g, box, strict=True)
        )
        high = tuple(
            Iv.point(x.hi if g.lo >= 0.0 else x.lo) for g, x in zip(at_box.g, box, strict=True)
        )
        lo, hi = self.at(m, low).v.lo, self.at(m, high).v.hi
        return Iv(lo, hi) if lo <= hi else None

    def feasibility(self, box: tuple[Iv, ...]) -> str:
        """``"out"`` if a constraint certainly fails, ``"in"`` if all certainly hold."""
        certain = True
        for c in self.constraints:
            enc = self.enclose(c, box)
            if enc is not None and c.refuted(enc):
                return "out"
            certain = certain and enc is not None and c.proven(enc)
        return "in" if certain else "maybe"

    def split(self, box: tuple[Iv, ...]) -> list[tuple[Iv, ...]]:
        rel = [
            x.width / r.width if r.width > 0 else 0.0 for x, r in zip(box, self.root, strict=True)
        ]
        k = max(range(len(rel)), key=rel.__getitem__)
        if rel[k] < D_MIN_REL_WIDTH:
            return []
        mid = box[k].mid
        lo, hi = list(box), list(box)
        lo[k], hi[k] = Iv(box[k].lo, mid), Iv(mid, box[k].hi)
        return [tuple(lo), tuple(hi)]

    def step(self, box: tuple[Iv, ...], enc: Iv | None) -> list[tuple[Iv, ...]] | None:
        """Process one box: None if it is settled, else the boxes to look at next."""
        if enc is not None and self.rule.proven(enc):
            return None
        centre = dict(zip(self.dims, (x.mid for x in box), strict=True))
        self.point_margin(centre)
        if self.worst is not None:
            return None
        return self.split(box)


def search(
    rule: Margin,
    constraints: list[Margin],
    domain: Domain,
    dims: tuple[str, ...],
    n_max_boxes: int,
    budget: Budget | None = None,
) -> Outcome:
    s = _Search(rule, constraints, domain, dims)
    s.corners()
    root_enc = s.enclose(rule, s.root)
    if s.worst is not None:
        return _violated(s, root_enc)
    if not dims:
        return Outcome(
            "proven",
            None,
            None,
            False,
            None,
            0,
            s.n_samples,
            s.d_min_sampled,
            "the rule reads no variable; its value is a constant",
        )
    return _branch_and_bound(s, root_enc, n_max_boxes, budget or Budget())


def _branch_and_bound(s: _Search, root_enc: Iv | None, n_max_boxes: int, budget: Budget) -> Outcome:
    counter = itertools.count()
    heap: list[tuple[float, int, tuple[Iv, ...], Iv | None]] = []
    _push(heap, counter, s.root, root_enc)
    n_boxes, n_open_unsplittable = 0, 0
    while heap and n_boxes < n_max_boxes and not budget.spent():
        _, _, box, enc = heapq.heappop(heap)
        n_boxes += 1
        budget.take()
        if s.feasibility(box) == "out":
            continue
        nxt = s.step(box, enc)
        if s.worst is not None:
            return _violated(s, root_enc, n_boxes)
        if nxt is None:
            continue
        if not nxt:
            n_open_unsplittable += 1
        for b in nxt:
            _push(heap, counter, b, s.enclose(s.rule, b))
    if not heap and n_open_unsplittable == 0:
        return Outcome("proven", None, None, False, root_enc, n_boxes, s.n_samples, s.d_min_sampled)
    left = len(heap) + n_open_unsplittable
    return Outcome(
        "undecided",
        None,
        None,
        False,
        root_enc,
        n_boxes,
        s.n_samples,
        s.d_min_sampled,
        f"{left} boxes left open after {n_boxes}" + (f"; {BUDGET_SPENT}" if budget.spent() else ""),
    )


def _push(
    heap: list[Any], counter: itertools.count[int], box: tuple[Iv, ...], enc: Iv | None
) -> None:
    key = -math.inf if enc is None else enc.lo
    heapq.heappush(heap, (key, next(counter), box, enc))


def _violated(s: _Search, root_enc: Iv | None, n_boxes: int = 0) -> Outcome:
    assert s.worst is not None
    m, point = s.worst
    certain = _certain_at(s, point)
    return Outcome("violated", point, m, certain, root_enc, n_boxes, s.n_samples, s.d_min_sampled)


def _certain_at(s: _Search, point: Mapping[str, float]) -> bool:
    """Whether interval evaluation at the point confirms the failure beyond rounding."""
    enc = s.enclose(s.rule, tuple(Iv.point(point[d]) for d in s.dims))
    return enc is not None and s.rule.refuted(enc)
