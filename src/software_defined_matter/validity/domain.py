"""The declared domain of a part: which params vary, over what box, and what is fixed.

A param is a **variable** of the domain when it has ``bounds`` (free or not: a fixed param
with bounds is still a dimension a user may scale) or is a pose param with
``ui.explore_bounds``. A fixed param without bounds is a **constant** at its value. A
free param without bounds leaves the domain **unbounded** in that direction, and nothing
that reads it can be proven. A **derived** param (``expr``) is not a variable: every read of
it is replaced by its expression, so a check sees through it to the variables it comes from.

That replacement is the difference from public ``sdf.bbox.build_param_intervals``, which
pins a derived param without bounds to its cached value. For a bbox over the nominal
design that is fine; for a claim about the whole domain it would be unsound.

The part's hard ``constraints`` narrow the box. Constraints that read a metric cannot be
evaluated here, and a soft one (a process rule or a requirement) a design may cross; both are
listed as unused, and every result says the domain it covers is the box narrowed by the
usable constraints only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from software_defined_matter.validity import dual
from software_defined_matter.validity.dual import Dual, UnsupportedExpr
from software_defined_matter.validity.interval import Iv, float_exp, float_pow

if TYPE_CHECKING:
    from software_defined_matter.model import Param, Part


class UnboundedParam(ValueError):
    """An expression reads a free param that has no bounds."""


@dataclass(frozen=True)
class Domain:
    """Variables with their ranges and nominal values, constants and derived expressions."""

    names: tuple[str, ...]
    box: tuple[Iv, ...]
    nominal: tuple[float, ...]
    constants: Mapping[str, float]
    derived: Mapping[str, Any]
    unbounded: frozenset[str]
    index: Mapping[str, int] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", {n: i for i, n in enumerate(self.names)})


def _param_range(param: Param) -> tuple[float, float] | None:
    ui = param.ui or {}
    if ui.get("role") == "pose" and ui.get("explore_bounds"):
        lo, hi = (float(x) for x in ui["explore_bounds"])
        return (min(lo, hi), max(lo, hi))
    if param.bounds is not None:
        lo, hi = float(param.bounds[0]), float(param.bounds[1])
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        return (min(lo, hi), max(lo, hi))
    return None


def build_domain(part: Part) -> Domain:
    names: list[str] = []
    box: list[Iv] = []
    nominal: list[float] = []
    constants: dict[str, float] = {}
    derived: dict[str, Any] = {}
    unbounded: set[str] = set()
    for name, param in part.params.items():
        if param.expr is not None:
            derived[name] = param.expr
            continue
        rng = _param_range(param)
        if rng is not None:
            names.append(name)
            box.append(Iv(*rng))
            nominal.append(float(param.numeric_value()))
        elif param.free:
            unbounded.add(name)
        else:
            constants[name] = float(param.numeric_value())
    return Domain(
        tuple(names), tuple(box), tuple(nominal), constants, derived, frozenset(unbounded)
    )


def variables_of(tree: Any, domain: Domain, _seen: frozenset[str] = frozenset()) -> set[str]:
    """The domain variables an expression reads, through derived params."""
    from software_defined_matter.dsl.expr import expr_param_names  # imports JAX

    out: set[str] = set()
    for name in expr_param_names(tree):
        if name in domain.derived:
            if name in _seen:
                raise UnsupportedExpr(f"derived params form a cycle through {name!r}")
            out |= variables_of(domain.derived[name], domain, _seen | {name})
        elif name in domain.unbounded:
            raise UnboundedParam(f"param {name!r} is free and has no bounds")
        elif name in domain.index:
            out.add(name)
        elif name not in domain.constants:
            raise UnsupportedExpr(f"expression reads {name!r}, which is not a param of the part")
    return out


def dual_lookup(domain: Domain, dims: tuple[str, ...], box: tuple[Iv, ...]) -> dual.Lookup:
    """Resolve params to Duals on ``box`` over the variables ``dims``."""
    n = len(dims)
    pos = {d: i for i, d in enumerate(dims)}
    memo: dict[str, Dual] = {}

    def lookup(name: str) -> Dual:
        if name in memo:
            return memo[name]
        if name in pos:
            out = dual.var(box[pos[name]], pos[name], n)
        elif name in domain.derived:
            out = dual.evaluate(domain.derived[name], lookup, n)
        elif name in domain.index:
            # A variable outside ``dims``: the caller left it at its nominal value.
            out = dual.const(domain.nominal[domain.index[name]], n)
        else:
            out = dual.const(domain.constants[name], n)
        memo[name] = out
        return out

    return lookup


# ── plain float evaluation, for witnesses ───────────────────────────────────────────

# fmt: off
_F_UNARY: dict[str, Callable[[float], float]] = {
    "neg": lambda x: -x, "abs": abs, "square": lambda x: x * x, "sqrt": math.sqrt,
    "log": math.log, "exp": float_exp, "sin": math.sin, "cos": math.cos,
}
_F_BINARY: dict[str, Callable[[float, float], float]] = {
    "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
    "/": lambda a, b: a / b, "pow": lambda a, b: float(float_pow(a, b)), "min": min, "max": max,
}
_F_REDUCE: dict[str, Callable[[list[float]], float]] = {
    "sum": math.fsum, "mean": lambda xs: math.fsum(xs) / len(xs), "min": min, "max": max,
}
# fmt: on


def eval_float(node: Any, point: Mapping[str, float], domain: Domain) -> float:
    """Evaluate at ``point`` (variables) in plain floats; ValueError where undefined."""
    try:
        out = _eval_float(node, point, domain)
    except (ZeroDivisionError, OverflowError, TypeError) as exc:
        raise ValueError(f"expression undefined at this point: {exc}") from exc
    if math.isnan(out):
        raise ValueError("expression is NaN at this point")
    return out


def _param_float(name: str, point: Mapping[str, float], domain: Domain) -> float:
    if name in point:
        return point[name]
    if name in domain.derived:
        return _eval_float(domain.derived[name], point, domain)
    if name in domain.index:
        return domain.nominal[domain.index[name]]
    return domain.constants[name]


def _eval_float(node: Any, point: Mapping[str, float], domain: Domain) -> float:
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return float(node)
    if "$ref" in node:
        return _param_float(node["$ref"], point, domain)
    t = node["type"]
    if t == "num":
        return float(node["value"])
    if t == "param":
        return _param_float(node["name"], point, domain)
    if t == "unop":
        return _F_UNARY[node["op"]](_eval_float(node["child"], point, domain))
    if t == "binop":
        a = _eval_float(node["lhs"], point, domain)
        return _F_BINARY[node["op"]](a, _eval_float(node["rhs"], point, domain))
    return _F_REDUCE[node["op"]]([_eval_float(c, point, domain) for c in node["children"]])
