"""Number coverage: every number in a part's graph is a param, an expression of params, or a
named constant with a source. The rest are magic numbers, reported like gaps in test coverage.

A well-formed part writes no dimension into its tree as a bare number: a reader can't tell what
a typed-in 9.52 is, an optimizer can't move it, and the validity audit can only check it at the
one value it has. This check reads the graph alone (any ``.sdm``), unlike tracing
(:mod:`.trace`), which rebuilds the part with each config field nudged.

Every number found is one of:

=========== ==================================================================================
ref         a ``$ref`` / ``param`` leaf naming a free or derived param
constant    a ``$ref`` to a fixed param: a named constant; ``sourced`` when
            ``metadata["sources"]["params"]`` points at where it came from
neutral     a bare 0 or ±1 in a node slot (no offset, unit scale, a handedness); counted, and
            kept apart from magic numbers because it carries no dimension
math        a constant inside an expression from :data:`MATH_CONSTANTS` (the 0.5 in
            ``r_in - 0.5 * plate``)
magic       any other bare number: in a node slot, a vector, an extension payload, or an
            expression (a derived param's, a constraint's, a declared rule's)
=========== ==================================================================================

Coverage is ``ref + constant`` over ``ref + constant + magic``. Strings and booleans are not
numbers and are skipped. So is a ``raster_field``'s grid: its origin, spacing and dims say where
its samples are, so they are the field's data like the payload, and sdm-core requires them literal
(the author has no param to put them in). A ``polygon_2d``'s ``curves`` marks are edge indices,
structure rather than dimensions, and are skipped too.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from software_defined_matter.provenance import METADATA_KEY, PARAMS_SECTION
from software_defined_matter.validity.nodes import children, label, region_roots

if TYPE_CHECKING:
    from software_defined_matter.model import Part

#: Constants an expression may use without naming them: halves, doubles, signs, pi.
MATH_CONSTANTS = frozenset({0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, math.pi, 2.0 * math.pi})
#: Node keys that hold structure, not values.
#: A bare number this close to zero is float noise (cos(pi/2) = 6e-17), not a dimension.
D_ZERO = 1e-12
_STRUCTURAL = frozenset({"type", "kind", "op", "transform", "modifier", "deform", "child",
                         "children", "fallback", "id", "version", "name"})  # fmt: skip
_EXPR_TYPES = frozenset({"num", "param", "unop", "binop", "reduce", "metric"})
KINDS = ("ref", "constant", "neutral", "math", "magic")
#: Primitives whose params are sampled data, not dimensions (see the module docstring).
SAMPLED = frozenset({"raster_field"})
#: Params that index into the node's own structure (``polygon_2d.curves`` lists edge indices), so
#: their integers are not dimensions.
STRUCTURAL_PARAMS = frozenset({"curves"})


@dataclass(frozen=True)
class Number:
    kind: str
    path: str
    value: float | None = None
    param: str | None = None


@dataclass
class CoverageReport:
    part_name: str
    numbers: list[Number] = field(default_factory=list)
    sourced_params: set[str] = field(default_factory=set)

    def count(self, kind: str) -> int:
        return sum(1 for n in self.numbers if n.kind == kind)

    @property
    def coverage(self) -> float:
        named = self.count("ref") + self.count("constant")
        total = named + self.count("magic")
        return 1.0 if total == 0 else named / total

    def magic(self) -> list[Number]:
        return [n for n in self.numbers if n.kind == "magic"]

    @property
    def sourced(self) -> float:
        """Named and sourced: like :attr:`coverage`, but a constant counts only with a source."""
        bad = {n.param for n in self.numbers if n.kind == "constant"} - self.sourced_params
        named = self.count("ref") + sum(
            1 for n in self.numbers if n.kind == "constant" and n.param not in bad
        )
        total = self.count("ref") + self.count("constant") + self.count("magic")
        return 1.0 if total == 0 else named / total

    def unsourced_constants(self) -> list[str]:
        names = {n.param for n in self.numbers if n.kind == "constant" and n.param}
        return sorted(str(x) for x in names - self.sourced_params)

    def by_value(self) -> list[tuple[float, int, str]]:
        """Magic numbers grouped by value: (value, how many, the first place it appears)."""
        groups: dict[float, list[str]] = {}
        for n in self.magic():
            groups.setdefault(round(float(n.value or 0.0), 9), []).append(n.path)
        return sorted(((v, len(p), p[0]) for v, p in groups.items()), key=lambda g: -g[1])

    def by_place(self) -> list[tuple[str, int]]:
        """Magic numbers grouped by node kind and slot, the place a fix would go."""
        groups: dict[str, int] = {}
        for n in self.magic():
            groups[_place(n.path)] = groups.get(_place(n.path), 0) + 1
        return sorted(groups.items(), key=lambda g: -g[1])

    def format(self, n_top: int = 12) -> str:
        counts = ", ".join(f"{self.count(k)} {k}" for k in KINDS)
        lines = [
            f"number coverage: {self.part_name}: {self.coverage:.1%} named, "
            f"{self.sourced:.1%} named and sourced ({counts})"
        ]
        lines += [f"  {n:5d} magic at {place}" for place, n in self.by_place()[:n_top]]
        lines += [f"  value {v:g} x{n}, e.g. {p}" for v, n, p in self.by_value()[:n_top]]
        if self.unsourced_constants():
            lines.append(
                "  named constants without a source: " + ", ".join(self.unsourced_constants())
            )
        return "\n".join(lines)


def _place(path: str) -> str:
    """``...child{screw_thread}.params.pitch`` -> ``screw_thread.pitch``."""
    kind = path.rsplit("{", 1)[-1].split("}", 1)[0] if "{" in path else "?"
    slot = path.rsplit("}", 1)[-1].lstrip(".").removeprefix("params.").removeprefix("payload.")
    return f"{kind}.{slot.split('[', 1)[0].split('.', 1)[0] or '?'}"


class _Walker:
    def __init__(self, part: Part, report: CoverageReport) -> None:
        self.part, self.report = part, report

    def ref(self, name: str, path: str) -> None:
        p = self.part.params.get(name)
        fixed = p is not None and p.expr is None and not p.free and p.bounds is None
        self.report.numbers.append(Number("constant" if fixed else "ref", path, param=name))

    def literal(self, x: float, path: str, *, in_expr: bool) -> None:
        if in_expr:
            kind = "math" if float(x) in MATH_CONSTANTS else "magic"
        else:
            neutral = abs(float(x)) < D_ZERO or float(x) in (1.0, -1.0)
            kind = "neutral" if neutral else "magic"
        self.report.numbers.append(Number(kind, path, float(x)))

    def value(self, v: Any, path: str, *, in_expr: bool = False) -> None:
        if isinstance(v, (bool, str)) or v is None:
            return
        if isinstance(v, (int, float)):
            self.literal(v, path, in_expr=in_expr)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                self.value(x, f"{path}[{i}]", in_expr=in_expr)
        elif isinstance(v, Mapping):
            self.mapping(v, path, in_expr=in_expr)

    def mapping(self, v: Mapping[str, Any], path: str, *, in_expr: bool) -> None:
        if isinstance(v.get("$ref"), str):
            self.ref(v["$ref"], path)
            return
        t = v.get("type")
        if t == "param":
            self.ref(v["name"], path)
        elif t == "num":
            self.literal(v["value"], path, in_expr=True)
        elif t in _EXPR_TYPES:
            for key in ("child", "lhs", "rhs", "children", "args"):
                if key in v:
                    self.value(v[key], f"{path}.{key}", in_expr=True)
        else:
            for key, x in v.items():
                self.value(x, f"{path}.{key}", in_expr=in_expr)

    def node(self, n: Any, path: str) -> None:
        # Every node is counted and descended, whatever its type, as the rule walk and the tree
        # report descend: a type with no rules still holds numbers and reads params.
        if not isinstance(n, Mapping):
            return
        here = f"{path}{{{label(n)}}}"
        data = n.get("type") == "primitive" and n.get("kind") in SAMPLED
        for key, x in n.items():
            if key == "params" and isinstance(x, Mapping) and not data:
                x = {k: v for k, v in x.items() if k not in STRUCTURAL_PARAMS}
            if key not in _STRUCTURAL and not (data and key == "params"):
                self.value(x, f"{here}.{key}")
        for child, child_path in children(n, here):
            self.node(child, child_path)


def number_coverage(part: Part) -> CoverageReport:
    """Classify every number in ``part``'s graph; see the module docstring."""
    meta = part.metadata or {}
    sources = (meta.get(METADATA_KEY) or {}).get(PARAMS_SECTION) or {}
    report = CoverageReport(part.name, sourced_params=set(sources))
    w = _Walker(part, report)
    roots = region_roots([r.name for r in part.materials])
    for region, root in zip(part.materials, roots, strict=True):
        w.node(region.sdf_tree, root)
    for name, p in part.params.items():
        if p.expr is not None:
            w.value(p.expr, f"params.{name}{{expr}}.expr", in_expr=True)
    for c in part.constraints:
        w.value(c.expr, f"constraints.{c.name}{{constraint}}.expr", in_expr=True)
        w.value(c.rhs, f"constraints.{c.name}{{constraint}}.rhs", in_expr=True)
    for i, rule in enumerate(part.metadata.get("validity") or []):
        for key in ("expr", "rhs"):
            w.value(rule.get(key), f"metadata.validity[{i}]{{rule}}.{key}", in_expr=True)
    return report
