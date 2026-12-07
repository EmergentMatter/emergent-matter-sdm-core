"""Interval values with interval gradients, evaluated over ``.sdm`` expression trees.

A :class:`Dual` holds an enclosure of an expression's value over a box and, when it can,
an enclosure of each partial derivative over the same box. The gradient gives the
mean-value form::

    f(X)  is inside  f(c) + sum_i  g_i(X) * (X_i - c_i)        c = the box's centre

Plain interval arithmetic loses track of a variable that appears twice: ``R - (R - t)``
over ``R in [2, 20]`` comes out as ``[-17.5, 21]`` although the value is ``t``. The
mean-value form sees the two ``R`` terms cancel in the gradient and returns ``t``'s own
range. :func:`enclose` takes the intersection of both enclosures, which is still sound.

For ``abs``, ``min`` and ``max`` the gradient is the hull of the one-sided derivatives
(Clarke's generalized gradient), for which the mean-value inclusion still holds (Lebourg's
mean-value theorem). Where a derivative is unbounded on the box (``sqrt`` near zero) the
gradient is dropped and only the plain enclosure is used.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from software_defined_matter.validity import interval as iv
from software_defined_matter.validity.interval import (
    DomainError,
    Iv,
    iv_abs,
    iv_add,
    iv_cos,
    iv_div,
    iv_exp,
    iv_log,
    iv_min,
    iv_mul,
    iv_neg,
    iv_pow_const,
    iv_sin,
    iv_sqrt,
    iv_square,
    iv_sub,
)

Grad = tuple[Iv, ...] | None


class UnsupportedExpr(ValueError):
    """An expression node this evaluator cannot enclose (a metric, an unknown op)."""


@dataclass(frozen=True)
class Dual:
    v: Iv
    g: Grad


def _zeros(n: int) -> tuple[Iv, ...]:
    return tuple(iv.ZERO for _ in range(n))


def const(x: float, n: int) -> Dual:
    return Dual(Iv.point(x), _zeros(n))


def var(box: Iv, i: int, n: int) -> Dual:
    return Dual(box, tuple(iv.ONE if j == i else iv.ZERO for j in range(n)))


def _gmap(f: Callable[[Iv], Iv], g: Grad) -> Grad:
    return None if g is None else tuple(f(x) for x in g)


def _gzip(f: Callable[[Iv, Iv], Iv], a: Grad, b: Grad) -> Grad:
    if a is None or b is None:
        return None
    return tuple(f(x, y) for x, y in zip(a, b, strict=True))


def _scaled(s: Iv, g: Grad) -> Grad:
    return _gmap(lambda x: iv_mul(s, x), g)


def _hull(a: Grad, b: Grad) -> Grad:
    return _gzip(Iv.hull, a, b)


# ── unary ops: value, then the derivative factor given the input and the output ──────


def _sqrt_factor(a: Iv, out: Iv) -> Iv | None:
    return None if a.lo <= 0.0 else iv_div(Iv.point(0.5), out)


def _abs_factor(a: Iv, _out: Iv) -> Iv:
    if a.lo > 0.0:
        return iv.ONE
    if a.hi < 0.0:
        return Iv.point(-1.0)
    return Iv(-1.0, 1.0)


# fmt: off
_UNARY: dict[str, tuple[Callable[[Iv], Iv], Callable[[Iv, Iv], Iv | None]]] = {
    "neg":    (iv_neg,    lambda a, o: Iv.point(-1.0)),
    "abs":    (iv_abs,   _abs_factor),
    "square": (iv_square, lambda a, o: iv_mul(Iv.point(2.0), a)),
    "sqrt":   (iv_sqrt,   _sqrt_factor),
    "log":    (iv_log,    lambda a, o: iv_div(iv.ONE, a)),
    "exp":    (iv_exp,    lambda a, o: o),
    "sin":    (iv_sin,    lambda a, o: iv_cos(a)),
    "cos":    (iv_cos,    lambda a, o: iv_neg(iv_sin(a))),
}
# fmt: on


def unop(op: str, a: Dual) -> Dual:
    if op not in _UNARY:
        raise UnsupportedExpr(f"unary op {op!r} is not supported")
    f, factor = _UNARY[op]
    out = f(a.v)
    s = factor(a.v, out) if a.g is not None else None
    return Dual(out, None if s is None else _scaled(s, a.g))


# ── binary ops ──────────────────────────────────────────────────────────────────────


def _add(a: Dual, b: Dual) -> Dual:
    return Dual(iv_add(a.v, b.v), _gzip(iv_add, a.g, b.g))


def _sub(a: Dual, b: Dual) -> Dual:
    return Dual(iv_sub(a.v, b.v), _gzip(iv_sub, a.g, b.g))


def _mul(a: Dual, b: Dual) -> Dual:
    return Dual(iv_mul(a.v, b.v), _gzip(iv_add, _scaled(b.v, a.g), _scaled(a.v, b.g)))


def _div(a: Dual, b: Dual) -> Dual:
    out = iv_div(a.v, b.v)
    num = _gzip(iv_sub, a.g, _scaled(out, b.g))
    return Dual(out, _gmap(lambda x: iv_div(x, b.v), num))


def _is_const(d: Dual) -> bool:
    return d.v.lo == d.v.hi and d.g is not None and all(x == iv.ZERO for x in d.g)


def _pow(a: Dual, b: Dual) -> Dual:
    if not _is_const(b):
        raise UnsupportedExpr("pow with an exponent that depends on params is not supported")
    p = b.v.lo
    out = iv_pow_const(a.v, p)
    if a.g is None or p == 0.0:
        return Dual(out, _zeros(len(a.g)) if a.g is not None else None)
    try:
        s = iv_mul(Iv.point(p), iv_pow_const(a.v, p - 1.0))
    except DomainError:
        return Dual(out, None)
    return Dual(out, _scaled(s, a.g))


def _min(a: Dual, b: Dual) -> Dual:
    out = iv_min(a.v, b.v)
    if a.v.hi < b.v.lo:
        return Dual(out, a.g)
    if b.v.hi < a.v.lo:
        return Dual(out, b.g)
    return Dual(out, _hull(a.g, b.g))


def _max(a: Dual, b: Dual) -> Dual:
    return unop("neg", _min(unop("neg", a), unop("neg", b)))


_BINARY: dict[str, Callable[[Dual, Dual], Dual]] = {
    "+": _add,
    "-": _sub,
    "*": _mul,
    "/": _div,
    "pow": _pow,
    "min": _min,
    "max": _max,
}


def binop(op: str, a: Dual, b: Dual) -> Dual:
    if op not in _BINARY:
        raise UnsupportedExpr(f"binary op {op!r} is not supported")
    return _BINARY[op](a, b)


def reduce(op: str, items: list[Dual]) -> Dual:
    if not items:
        raise UnsupportedExpr(f"reduce {op!r} over no children")
    if op == "mean":
        total = reduce("sum", items)
        return _div(total, const(float(len(items)), _n_of(total)))
    pair = {"sum": _add, "min": _min, "max": _max}.get(op)
    if pair is None:
        raise UnsupportedExpr(f"reduce op {op!r} is not supported")
    out = items[0]
    for d in items[1:]:
        out = pair(out, d)
    return out


def _n_of(d: Dual) -> int:
    return 0 if d.g is None else len(d.g)


# ── tree walk ───────────────────────────────────────────────────────────────────────

#: Resolves a param name to its Dual on the current box.
Lookup = Callable[[str], Dual]


def evaluate(node: Any, lookup: Lookup, n: int) -> Dual:
    """Enclose an expression tree; the leaf forms are the ones ``dsl.expr`` evaluates."""
    if isinstance(node, bool):
        raise UnsupportedExpr(f"a boolean is not a number: {node!r}")
    if isinstance(node, (int, float)):
        return const(float(node), n)
    if not isinstance(node, Mapping):
        raise UnsupportedExpr(f"not an expression node: {node!r}")
    if "$ref" in node:
        return lookup(node["$ref"])
    handler = _NODES.get(node.get("type", ""))
    if handler is None:
        raise UnsupportedExpr(f"expression node type {node.get('type')!r} is not supported")
    return handler(node, lookup, n)


_NODES: dict[str, Callable[[Mapping[str, Any], Lookup, int], Dual]] = {
    "num": lambda nd, lk, n: const(float(nd["value"]), n),
    "param": lambda nd, lk, n: lk(nd["name"]),
    "unop": lambda nd, lk, n: unop(nd["op"], evaluate(nd["child"], lk, n)),
    "binop": lambda nd, lk, n: binop(
        nd["op"], evaluate(nd["lhs"], lk, n), evaluate(nd["rhs"], lk, n)
    ),
    "reduce": lambda nd, lk, n: reduce(nd["op"], [evaluate(c, lk, n) for c in nd["children"]]),
}


def enclose(at_box: Dual, at_centre: Dual, box: tuple[Iv, ...], centre: tuple[float, ...]) -> Iv:
    """The tighter of the plain and the mean-value enclosure over ``box``."""
    if at_box.g is None:
        return at_box.v
    total = at_centre.v
    for g, x, c in zip(at_box.g, box, centre, strict=True):
        total = iv_add(total, iv_mul(g, iv_sub(x, Iv.point(c))))
    both = at_box.v.intersect(total)
    return at_box.v if both is None else both


def is_finite(x: Iv) -> bool:
    return math.isfinite(x.lo) and math.isfinite(x.hi)
