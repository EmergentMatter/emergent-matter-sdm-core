"""Validity rules: the conditions a part must meet at every point of its domain.

A rule is ``lhs <op> rhs`` over expression trees, with ``op`` one of ``> >= < <=``.
Rules come from four places:

- **node rules** (:data:`NODE_RULES`), declared per node kind: a sphere's radius is
  positive, a rounded box's rounding radius is at most its smallest half-extent. The
  table lists only conditions read off the node's formula in public
  ``sdf/sdf_shapes.py`` / ``sdf/sdf_ops.py``; a kind with no entry is reported as
  unchecked, not assumed valid.
- **pattern rules**: ``subtract`` of a sphere from a sphere, both at the same origin,
  has a wall ``r_outer - r_inner`` that must stay positive.
- **bounds of derived params**: a derived param that declares ``bounds`` must stay
  inside them.
- **declared rules** in ``Part.metadata["validity"]``: a list of
  ``{"name", "expr", "op", "rhs", "note"?}``, the same shape as a constraint. A constraint
  narrows the domain; a validity rule must hold on it. Metadata is open in every schema
  version, so this needs no schema change.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from software_defined_matter.validity.nodes import children, region_roots

if TYPE_CHECKING:
    from software_defined_matter.model import Part

RULE_OPS = (">", ">=", "<", "<=")
SDF_NODE_TYPES = frozenset(
    {"primitive", "op", "transform", "modifier", "deform", "2d_to_3d", "sweep", "loft"}
)
#: The key on an SDF node that names its kind, by node type.
KIND_KEY = {"primitive": "kind", "op": "op", "modifier": "modifier", "deform": "deform"}


@dataclass(frozen=True)
class Rule:
    """``lhs <op> rhs`` must hold everywhere in the domain."""

    name: str
    where: str
    origin: str
    lhs: Any
    op: str
    rhs: Any
    note: str = ""

    def __post_init__(self) -> None:
        if self.op not in RULE_OPS:
            raise ValueError(f"Rule {self.name!r}: op must be one of {RULE_OPS}, got {self.op!r}")

    @property
    def strict(self) -> bool:
        return self.op in (">", "<")

    @property
    def margin(self) -> Any:
        """An expression that is positive (or, for ``>=`` / ``<=``, non-negative) when met."""
        if self.op in (">", ">="):
            return _bin("-", self.lhs, self.rhs)
        return _bin("-", self.rhs, self.lhs)

    def __str__(self) -> str:
        return f"{self.name} at {self.where}"


def _bin(op: str, a: Any, b: Any) -> dict[str, Any]:
    return {"type": "binop", "op": op, "lhs": a, "rhs": b}


def _elem(value: Any, i: int) -> Any:
    """Element ``i`` of a vector slot; a scalar slot broadcasts."""
    return value[i] if isinstance(value, (list, tuple)) else value


def _n_elems(value: Any, n: int) -> int:
    return n if isinstance(value, (list, tuple)) else 1


# ── node rules ──────────────────────────────────────────────────────────────────────

Check = tuple[str, Any, str, Any]
NodeRule = Callable[[Mapping[str, Any]], list[Check]]


def positive(*slots: str) -> NodeRule:
    return lambda p: [(f"{s} > 0", p[s], ">", 0.0) for s in slots if s in p]


def non_negative(*slots: str) -> NodeRule:
    return lambda p: [(f"{s} >= 0", p[s], ">=", 0.0) for s in slots if s in p]


def positive_each(slot: str, n: int) -> NodeRule:
    def rule(p: Mapping[str, Any]) -> list[Check]:
        if slot not in p:
            return []
        v = p[slot]
        k = _n_elems(v, n)
        return [
            (f"{slot}[{i}] > 0" if k > 1 else f"{slot} > 0", _elem(v, i), ">", 0.0)
            for i in range(k)
        ]

    return rule


def _round_box(p: Mapping[str, Any]) -> list[Check]:
    b = p["b"]
    smallest = {"type": "reduce", "op": "min", "children": [_elem(b, i) for i in range(3)]}
    return [("r <= min(b): rounding fits inside the half-extents", p["r"], "<=", smallest)]


def _torus(p: Mapping[str, Any]) -> list[Check]:
    # The field is the tube about the ring, valid for any positive tube radius: a ring radius
    # below the tube's closes the hole, which a part that needs it open declares itself
    # (``metadata["validity"]``).
    return [("t[1] > 0: tube radius", _elem(p["t"], 1), ">", 0.0)]


def _capped_cone(p: Mapping[str, Any]) -> list[Check]:
    return [("r1 + r2 > 0", _bin("+", p["r1"], p["r2"]), ">", 0.0)]


def _screw_thread(p: Mapping[str, Any]) -> list[Check]:
    pitch = {"type": "unop", "op": "abs", "child": p["pitch"]}
    # sdf_shapes.screw_thread: "Keep [width] below pitch or adjacent teeth merge into a
    # plain cylinder"; and u / pitch is a division.
    return [
        ("|pitch| > 0", pitch, ">", 0.0),
        ("width < |pitch|: teeth stay apart", p["width"], "<", pitch),
    ]


def _annular_sector(p: Mapping[str, Any]) -> list[Check]:
    # sdf_shapes.annular_sector: the angular term is the larger of the two plane distances up
    # to pi/2 and the smaller past it. At pi the planes coincide and leave a seam through the
    # ring, and past pi the formula describes another solid. The radial term is negative only
    # between inner_r and outer_r.
    return [
        ("half_angle < pi: short of a full turn", p["half_angle"], "<", math.pi),
        ("inner_r < outer_r: the ring has width", p["inner_r"], "<", p["outer_r"]),
    ]


def _all(*rules: NodeRule) -> NodeRule:
    return lambda p: [c for r in rules for c in r(p)]


#: (node type, kind) -> the node's conditions.
NODE_RULES: dict[tuple[str, str], NodeRule] = {
    ("primitive", "sphere"): positive("r"),
    ("primitive", "box"): positive_each("b", 3),
    ("primitive", "round_box"): _all(positive_each("b", 3), non_negative("r"), _round_box),
    ("primitive", "ellipsoid"): positive_each("r", 3),
    ("primitive", "capped_cylinder"): positive("h", "r"),
    ("primitive", "capped_cone"): _all(positive("h"), non_negative("r1", "r2"), _capped_cone),
    # No rule on the end points: sdf_shapes.capsule guards |b - a|^2 = 0, and coincident ends
    # are a sphere at a.
    ("primitive", "capsule"): positive("r"),
    ("primitive", "torus"): _torus,
    ("primitive", "octahedron"): positive("s"),
    ("primitive", "screw_thread"): _all(
        positive("r_root", "depth", "width", "n_turns"), _screw_thread
    ),
    # No rule on inner_r alone: zero or below is no bore, a solid sector out from the axis.
    ("primitive", "annular_sector"): _all(
        positive("outer_r", "half_angle", "height"), _annular_sector
    ),
    # No rule for the smooth ops: k <= 0 is the hard boolean (sdf_ops._blend_k and the
    # jnp.where in each op), so every k is valid.
    # onion: |d| - thickness, so the shell is 2 * thickness thick.
    ("modifier", "onion"): positive("thickness"),
    # No rule for "round": it is d - r, a plain offset, and a negative r is an inward
    # offset that parts use on purpose (a wing insets its mold line by the skin).
    # scale: child(p / s) * s; a negative s turns the solid inside out.
    ("transform", "scale"): positive("s"),
}


def _kind(node: Mapping[str, Any]) -> str:
    key = KIND_KEY.get(node["type"])
    if key is not None:
        return str(node.get(key, ""))
    return str(node.get("transform", node.get("kind", "")))


def _concentric_wall(node: Mapping[str, Any]) -> list[Check]:
    """``subtract(sphere, sphere, ...)`` with bare spheres: the wall stays positive."""
    if node.get("type") != "op" or node.get("op") != "subtract":
        return []
    kids = node.get("children") or []
    bare = [k.get("type") == "primitive" and k.get("kind") == "sphere" for k in kids]
    if len(kids) < 2 or not all(bare):
        return []
    outer = kids[0]["params"]["r"]
    return [
        (
            f"wall to children[{i}] > 0: outer r minus cavity r",
            _bin("-", outer, k["params"]["r"]),
            ">",
            0.0,
        )
        for i, k in enumerate(kids[1:], start=1)
    ]


# ── walking a part ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Walked:
    rules: list[Rule]
    covered: dict[str, int]
    unchecked: dict[str, int]
    #: Rules that could not even be written down (a node missing a field its rule reads, a
    #: malformed declared rule), each with why. The audit reports them as unsupported.
    unreadable: list[tuple[Rule, str]] = field(default_factory=list)


def _unreadable(name: str, where: str, origin: str, exc: Exception) -> tuple[Rule, str]:
    return Rule(name, where, origin, None, ">=", None), f"{type(exc).__name__}: {exc}"


def _walk(node: Any, path: str, out: Walked) -> None:
    if not isinstance(node, Mapping):
        return
    if node.get("type") == "extension":
        out.unchecked[f"extension:{node.get('id', '?')} (payload and fallback)"] = (
            out.unchecked.get(f"extension:{node.get('id', '?')} (payload and fallback)", 0) + 1
        )
    elif node.get("type") in SDF_NODE_TYPES:
        try:
            _node_rules(node, path, out)
        except Exception as exc:  # noqa: BLE001 - one odd node must not stop the audit
            out.unreadable.append(_unreadable(f"{_kind(node)}: its rules", path, node["type"], exc))
    for child, child_path in children(node, path):
        _walk(child, child_path, out)


def _node_rules(node: Mapping[str, Any], path: str, out: Walked) -> None:
    label = f"{node['type']}:{_kind(node)}"
    rule = NODE_RULES.get((node["type"], _kind(node)))
    params = node.get("params") or {}
    checks = (rule(params) if rule else []) + _concentric_wall(node)
    tally = out.covered if rule else out.unchecked
    tally[label] = tally.get(label, 0) + 1
    for name, lhs, op, rhs in checks:
        origin = "pattern" if name.startswith("wall") else node["type"]
        out.rules.append(Rule(f"{_kind(node)}.{name}", path, origin, lhs, op, rhs))


def declared_rule(i: int, e: Any) -> Rule:
    """Entry ``i`` of ``metadata["validity"]`` as a rule. ValueError if it is malformed."""
    if not isinstance(e, Mapping):
        raise ValueError(f"metadata['validity'][{i}] must be a dict, got {type(e).__name__}")
    missing = {"name", "expr", "op", "rhs"} - set(e)
    if missing:
        raise ValueError(f"metadata['validity'][{i}] is missing {sorted(missing)}")
    where = f"metadata.validity[{i}]"
    return Rule(
        str(e["name"]), where, "declared", e["expr"], e["op"], e["rhs"], str(e.get("note", ""))
    )


def declared_rules(part: Part) -> list[Rule]:
    entries = part.metadata.get("validity") or []
    if not isinstance(entries, list):
        raise ValueError(f"metadata['validity'] must be a list, got {type(entries).__name__}")
    return [declared_rule(i, e) for i, e in enumerate(entries)]


def derived_bound_rules(part: Part) -> list[Rule]:
    out = []
    for name, p in part.params.items():
        if p.expr is None or p.bounds is None:
            continue
        ref = {"$ref": name}
        where = f"params.{name}"
        lo, hi = float(p.bounds[0]), float(p.bounds[1])
        out.append(Rule(f"{name} >= {lo:g} (its lower bound)", where, "derived", ref, ">=", lo))
        out.append(Rule(f"{name} <= {hi:g} (its upper bound)", where, "derived", ref, "<=", hi))
    return out


def _collect_declared(part: Part, out: Walked) -> None:
    """The declared rules one by one, so a malformed entry is reported and the rest checked."""
    entries = part.metadata.get("validity") or []
    if not isinstance(entries, list):
        exc = ValueError(f"metadata['validity'] must be a list, got {type(entries).__name__}")
        out.unreadable.append(
            _unreadable("metadata.validity", "metadata.validity", "declared", exc)
        )
        return
    for i, e in enumerate(entries):
        try:
            out.rules.append(declared_rule(i, e))
        except Exception as exc:  # noqa: BLE001 - one malformed entry must not stop the audit
            where = f"metadata.validity[{i}]"
            out.unreadable.append(_unreadable(where, where, "declared", exc))


def collect_rules(part: Part) -> Walked:
    out = Walked([], {}, {})
    roots = region_roots([r.name for r in part.materials])
    for region, root in zip(part.materials, roots, strict=True):
        _walk(region.sdf_tree, root, out)
    try:
        out.rules.extend(derived_bound_rules(part))
    except Exception as exc:  # noqa: BLE001
        out.unreadable.append(_unreadable("params: derived bounds", "params", "derived", exc))
    _collect_declared(part, out)
    return out
