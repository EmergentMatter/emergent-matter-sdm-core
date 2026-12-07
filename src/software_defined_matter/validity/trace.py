"""Trace each number in a part's graph back to what it really is, by asking its builder.

A number typed into a tree has lost its name. Matching its value against the params is a guess
(0.2 might be ``fin / 2`` or an unrelated 0.2). This asks the builder instead: every float
field of its config is nudged up and down on its own, the part is rebuilt, and each number's
change is measured (central difference). A number that moves with ``d_plate`` at slope 0.5
and nothing else, with nothing left over, *is* ``0.5 * d_plate``. A number that moves with
several fields is checked once more against a build with all of them nudged together, so a
cross-term (``d_w * d_h`` is linear in each field on its own) is caught rather than written as
a sum. One that moves with no field
is a constant of the builder's code, and the builder's module is searched for a named constant
or a literal of that value, so the report can give its name, line and comment.

Each traced number gets one of these explanations:

============ ======================================================================================
expression   a linear combination of config fields, checked for linearity both ways and, for
             several fields, against the joint nudge; written as the expression the graph
             should carry (``0.5*d_plate``)
nonlinear    it moves with fields but not linearly: the builder computes it (a spline, a
             trigonometric placement); the fields it depends on are listed
constant     it moves with nothing: a constant in the builder's code, with its name and source
             line when the module has one of that value
============ ======================================================================================

What is nudged: every float field, every element of a sequence of floats (``d_size[1]``), and an
int value in a ``d_`` field (a length that happens to be whole). What it cannot see: an int field
(a count) changes the tree's shape, so it is not nudged and is listed instead; an array field
and a nudge the config or the build refuses on both sides (a value at the bound its
``__post_init__`` checks) are listed with why; a nudge refused on one side only uses the other
side's slope. When the joint nudge is refused both ways or changes the tree's shape, a number
that moves with several fields cannot be confirmed linear and is reported nonlinear. A
constant that sits in another module than the builder's is reported without a
source line. Matches against the source are by value, so they are candidates.
"""

from __future__ import annotations

import dataclasses
import inspect
import io
import sys
import tokenize
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from software_defined_matter.validity.coverage import number_coverage

#: Relative nudge per field; the absolute step is this times max(|value|, 1).
D_REL_STEP = 1e-4
#: A number moved by less than this (relative to max(|value|, 1)) did not move.
D_MOVE_TOL = 1e-9
#: Relative mismatch between the up and down slopes above which a number is nonlinear.
D_LINEAR_TOL = 1e-5


@dataclass
class Explained:
    """What one number in the graph is."""

    path: str
    value: float
    kind: str
    slopes: dict[str, float] = field(default_factory=dict)
    offset: float = 0.0
    names: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    @property
    def expression(self) -> str:
        if self.kind == "constant":
            return self.names[0] if self.names else f"{self.value:g}"
        if self.kind == "nonlinear":
            return f"f({', '.join(self.slopes)})"
        out = ""
        for f, x in self.slopes.items():
            c = _nice(abs(x))
            term = f if c == "1" else f"{c}*{f}"
            out += (" - " if x < 0 else " + ") + term if out else ("-" if x < 0 else "") + term
        if abs(self.offset) > 1e-9 * max(1.0, abs(self.value)):
            out += f" {'-' if self.offset < 0 else '+'} {abs(self.offset):.6g}"
        return out

    def fix(self, declared: dict[str, str]) -> str:
        """What the graph should carry instead, given config field -> declared param names."""
        if self.kind == "constant":
            return "a named constant with a source" + (f" ({self.names[0]})" if self.names else "")
        missing = [f for f in self.slopes if f not in declared]
        if missing:
            return "declare " + ", ".join(missing) + " in the .sdm first"
        if self.kind == "nonlinear":
            return "an expression or node computing it from " + ", ".join(
                declared[f] for f in self.slopes
            )
        expr = self.expression
        for f, p in declared.items():
            expr = expr.replace(f, p)
        return f"the expression {expr}"


@dataclass
class TraceReport:
    numbers: dict[str, Explained]
    fields: list[str]
    topology_fields: list[str]
    unnudged: list[str]
    #: config field -> the .sdm param that carries it (same name without its d_/n_/s_ prefix)
    declared: dict[str, str] = field(default_factory=dict)
    #: Why each of ``unnudged`` was not nudged.
    unnudged_why: dict[str, str] = field(default_factory=dict)

    def explain(self, path: str) -> Explained | None:
        return self.numbers.get(path)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.numbers.values():
            out[e.kind] = out.get(e.kind, 0) + 1
        return out

    def remedies(self) -> dict[str, int]:
        """How many numbers need each kind of fix."""
        out = {
            "write as an expression of declared params": 0,
            "declare its inputs first": 0,
            "compute it in the graph": 0,
            "name it as a constant with a source": 0,
        }
        for e in self.numbers.values():
            if e.kind == "constant":
                key = "name it as a constant with a source"
            elif any(f not in self.declared for f in e.slopes):
                key = "declare its inputs first"
            elif e.kind == "nonlinear":
                key = "compute it in the graph"
            else:
                key = "write as an expression of declared params"
            out[key] += 1
        return out

    def undeclared_inputs(self) -> list[tuple[str, int]]:
        """Config fields numbers depend on that the .sdm does not declare, most used first."""
        uses: dict[str, int] = {}
        for e in self.numbers.values():
            for f in e.slopes:
                if f not in self.declared:
                    uses[f] = uses.get(f, 0) + 1
        return sorted(uses.items(), key=lambda u: -u[1])


def _nice(x: float) -> str:
    """A slope as a short fraction when it is one (0.5, 2, 1/3), else six digits."""
    fr = Fraction(x).limit_denominator(64)
    if abs(float(fr) - x) <= 1e-6 * max(1.0, abs(x)):
        return str(fr) if fr.denominator != 1 else str(fr.numerator)
    return f"{x:.6g}"


def _numbers(part: Any) -> dict[str, float]:
    return {n.path: float(n.value) for n in number_coverage(part).numbers if n.value is not None}


def _part(built: Any) -> Any:
    return built[0] if isinstance(built, tuple) else built


@dataclass(frozen=True)
class _Knob:
    """One number of the config that can be nudged: a float field, or one element of a sequence
    of floats (``d_size[1]``)."""

    label: str
    field: str
    index: int | None
    value: float

    def nudged(self, config: Any, x: float) -> Any:
        if self.index is None:
            return dataclasses.replace(config, **{self.field: x})
        seq = getattr(config, self.field)
        items = list(seq)
        items[self.index] = x
        return dataclasses.replace(config, **{self.field: type(seq)(items)})


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _knobs(config: Any) -> tuple[list[_Knob], list[str], dict[str, str]]:
    """The config's nudgeable numbers, its counts, and the fields left out with why."""
    knobs: list[_Knob] = []
    counts: list[str] = []
    why: dict[str, str] = {}
    for f in dataclasses.fields(config):
        v = getattr(config, f.name)
        if isinstance(v, float) or (_is_num(v) and f.name.startswith("d_")):
            knobs.append(_Knob(f.name, f.name, None, float(v)))
        elif _is_num(v):
            counts.append(f.name)
        elif isinstance(v, (tuple, list)) and v and all(_is_num(x) for x in v):
            if all(isinstance(x, int) for x in v) and not f.name.startswith("d_"):
                counts.append(f.name)
                continue
            knobs += [_Knob(f"{f.name}[{i}]", f.name, i, float(x)) for i, x in enumerate(v)]
        elif hasattr(v, "dtype") and hasattr(v, "shape"):
            why[f.name] = "an array field is not nudged"
    return knobs, counts, why


def _numbers_or_why(build: Callable[[Any], Any], make: Callable[[], Any]) -> dict | str:
    """The built part's numbers, or why the config or the build refused the nudge."""
    try:
        return _numbers(_part(build(make())))
    except Exception as exc:  # noqa: BLE001 - a refused nudge is reported, not raised
        return f"{type(exc).__name__}: {exc}"


def _slopes(
    build: Callable[[Any], Any], config: Any, knob: _Knob, base: dict[str, float], rel_step: float
) -> tuple[dict[str, tuple[float, float]], str]:
    """Per path: (slope up, slope down) for one knob, and ``"ok"``, ``"topology"`` (the tree
    changed shape) or why neither side could be nudged. A side refused alone uses the other's
    slope for both."""
    x0 = knob.value
    h = rel_step * max(abs(x0), 1.0)
    up = _numbers_or_why(build, lambda: knob.nudged(config, x0 + h))
    dn = _numbers_or_why(build, lambda: knob.nudged(config, x0 - h))
    if isinstance(up, str) and isinstance(dn, str):
        return {}, f"refused both ways: {up}"
    if any(isinstance(side, dict) and side.keys() != base.keys() for side in (up, dn)):
        return {}, "topology"
    out = {}
    for path, v0 in base.items():
        tol = D_MOVE_TOL * max(1.0, abs(v0))
        s_up = None if isinstance(up, str) else (up[path] - v0) / h
        s_dn = None if isinstance(dn, str) else (v0 - dn[path]) / h
        a, b = (s_up if s_up is not None else s_dn), (s_dn if s_dn is not None else s_up)
        assert a is not None and b is not None  # at least one side answered
        if abs(a) * h > tol or abs(b) * h > tol:
            out[path] = (a, b)
    return out, "ok"


def _source_matches(
    build: Callable[..., Any],
) -> tuple[dict[float, list[str]], dict[float, list[str]]]:
    """Named float constants and float literals in the builder's module, by value."""
    module = sys.modules.get(getattr(build, "__module__", ""), None)
    names: dict[float, list[str]] = {}
    lines: dict[float, list[str]] = {}
    if module is None:
        return names, lines
    for k, v in vars(module).items():
        if isinstance(v, float) and not k.startswith("_"):
            names.setdefault(round(v, 12), []).append(k)
    try:
        src = inspect.getsource(module)
    except (OSError, TypeError):
        return names, lines
    text = src.splitlines()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.NUMBER and ("." in tok.string or "e" in tok.string.lower()):
            try:
                v = float(tok.string)
            except ValueError:
                continue
            where = f"{module.__name__}:{tok.start[0]}: {text[tok.start[0] - 1].strip()}"
            lines.setdefault(round(v, 12), []).append(where)
    return names, lines


def _classify(
    path: str,
    v0: float,
    per_field: dict[str, tuple[float, float]],
    values: dict[str, float],
    names: dict[float, list[str]],
    lines: dict[float, list[str]],
    cross: bool = False,
) -> Explained:
    if not per_field:
        key = round(v0, 12)
        return Explained(
            path, v0, "constant", names=names.get(key, []), lines=lines.get(key, [])[:3]
        )
    linear = all(
        abs(u - d) <= D_LINEAR_TOL * max(1.0, abs(u), abs(d)) for u, d in per_field.values()
    )
    slopes = {f: (u + d) / 2 for f, (u, d) in per_field.items()}
    if not linear or cross:
        return Explained(path, v0, "nonlinear", slopes=slopes)
    offset = v0 - sum(s * values[f] for f, s in slopes.items())
    return Explained(path, v0, "expression", slopes=slopes, offset=offset)


def trace_numbers(
    build: Callable[[Any], Any],
    config: Any,
    *,
    rel_step: float = D_REL_STEP,
    paths: set[str] | None = None,
) -> TraceReport:
    """Explain every number of ``build(config)`` (or just ``paths``) through its config.

    ``build`` returns a ``Part`` or a tuple whose first item is one; ``config`` is a dataclass.
    Costs two builds per float field, and one or two more when a number moves with several.
    """
    if not dataclasses.is_dataclass(config) or isinstance(config, type):
        raise TypeError(
            f"trace_numbers: config must be a dataclass instance, got {type(config).__name__}"
        )
    base_part = _part(build(config))
    base = _numbers(base_part)
    wanted = set(base) if paths is None else set(paths) & set(base)
    knobs, counts, why = _knobs(config)
    moved: dict[str, dict[str, tuple[float, float]]] = {p: {} for p in wanted}
    nudged, topology = _nudge_all(build, config, knobs, base, rel_step, moved, why)
    values = {k.label: k.value for k in knobs}
    names, lines = _source_matches(build)
    cross = _cross_terms(build, config, knobs, nudged, base, rel_step, moved)
    numbers = {
        p: _classify(p, base[p], moved[p], values, names, lines, cross=p in cross)
        for p in sorted(wanted)
    }
    declared = _declared(knobs, counts, base_part.params)
    return TraceReport(numbers, nudged, topology, counts + list(why), declared, why)


def _nudge_all(
    build: Callable[[Any], Any],
    config: Any,
    knobs: list[_Knob],
    base: dict[str, float],
    rel_step: float,
    moved: dict[str, dict[str, tuple[float, float]]],
    why: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Nudge every knob, filling ``moved`` (path -> knob -> slopes) and ``why``; the knobs
    nudged, and those that changed the tree's shape."""
    nudged, topology = [], []
    for knob in knobs:
        per_path, how = _slopes(build, config, knob, base, rel_step)
        if how == "topology":
            topology.append(knob.label)
        elif how != "ok":
            why[knob.label] = how
        else:
            nudged.append(knob.label)
            for p, s in per_path.items():
                if p in moved:
                    moved[p][knob.label] = s
    return nudged, topology


def _cross_terms(
    build: Callable[[Any], Any],
    config: Any,
    knobs: list[_Knob],
    nudged: list[str],
    base: dict[str, float],
    rel_step: float,
    moved: dict[str, dict[str, tuple[float, float]]],
) -> set[str]:
    """The numbers moving with several fields whose per-field linear fit misses a build with
    every nudged knob moved at once (a cross-term such as ``d_w * d_h``). When that build is
    refused both ways or changes the tree's shape, every such number counts: none is confirmed."""
    multi = {p for p, s in moved.items() if len(s) > 1}
    if not multi:
        return set()
    ks = [k for k in knobs if k.label in nudged]
    for sign in (1.0, -1.0):
        steps = {k.label: sign * rel_step * max(abs(k.value), 1.0) for k in ks}

        def make(steps: dict[str, float] = steps) -> Any:
            cfg = config
            for k in ks:
                cfg = k.nudged(cfg, k.value + steps[k.label])
            return cfg

        got = _numbers_or_why(build, make)
        if isinstance(got, str):
            continue
        if got.keys() != base.keys():
            return multi
        out = set()
        for p in multi:
            terms = [(u + d) / 2 * steps[f] for f, (u, d) in moved[p].items()]
            scale = max(max(abs(steps[f]) for f in moved[p]), sum(abs(t) for t in terms))
            if abs(got[p] - base[p] - sum(terms)) > D_LINEAR_TOL * scale:
                out.add(p)
        return out
    return multi


def _declared(knobs: list[_Knob], counts: list[str], params: Any) -> dict[str, str]:
    """Each knob or count -> the .sdm param that carries it, where the part declares one."""
    out = {}
    for k in knobs:
        bare = _bare(k.field)
        if bare in params:
            out[k.label] = bare if k.index is None else f"{bare}[{k.index}]"
    for f in counts:
        if _bare(f) in params:
            out[f] = _bare(f)
    return out


def _bare(name: str) -> str:
    """A config field's name as the .sdm param carries it, without its type prefix."""
    return name.split("_", 1)[1] if name[:2] in ("d_", "n_", "s_") else name
