"""Every interval enclosure holds every value its expression takes on the box.

This is the property a "proven" validity result rests on, so it is tested by brute force:
random expression trees, random boxes, random points inside them, each point's exact-ish
float value checked against both the plain and the mean-value enclosure.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest

from software_defined_matter.validity import dual
from software_defined_matter.validity import interval as iv
from software_defined_matter.validity.interval import (
    DomainError,
    Iv,
    iv_add,
    iv_cos,
    iv_div,
    iv_log,
    iv_mul,
    iv_sin,
    iv_sqrt,
    iv_sub,
)

N_TREES = 300
N_POINTS = 40
#: Point values are float evaluations, so they may sit an ulp or two outside the exact
#: value; the enclosure is widened by this relative slack only for the comparison.
D_REL_SLACK = 1e-12

UNOPS = ["neg", "abs", "square", "sqrt", "log", "exp", "sin", "cos"]
BINOPS = ["+", "-", "*", "/", "min", "max", "pow"]
F_UNARY = {
    "neg": lambda x: -x,
    "abs": abs,
    "square": lambda x: x * x,
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
}
F_BINARY = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "min": min,
    "max": max,
    "pow": lambda a, b: a**b,
}


def _tree(rng: random.Random, depth: int) -> object:
    if depth == 0 or rng.random() < 0.25:
        return {"$ref": rng.choice("xyz")} if rng.random() < 0.7 else rng.uniform(-3, 3)
    if rng.random() < 0.4:
        return {"type": "unop", "op": rng.choice(UNOPS), "child": _tree(rng, depth - 1)}
    op = rng.choice(BINOPS)
    rhs = float(rng.choice([2, 3, -1])) if op == "pow" else _tree(rng, depth - 1)
    return {"type": "binop", "op": op, "lhs": _tree(rng, depth - 1), "rhs": rhs}


def _float(node: object, at: dict[str, float]) -> float:
    if isinstance(node, float):
        return node
    assert isinstance(node, dict)
    if "$ref" in node:
        return at[node["$ref"]]
    if node["type"] == "unop":
        return F_UNARY[node["op"]](_float(node["child"], at))
    return F_BINARY[node["op"]](_float(node["lhs"], at), _float(node["rhs"], at))


def _inside(x: float, enc: Iv) -> bool:
    slack = D_REL_SLACK * max(1.0, abs(x))
    return enc.lo - slack <= x <= enc.hi + slack


def test_enclosures_hold_every_sampled_value_of_random_expressions():
    rng = random.Random(7)
    names = ("x", "y", "z")
    n_checked = 0
    for _ in range(N_TREES):
        tree = _tree(rng, 4)
        box = tuple(Iv(*sorted((rng.uniform(-4, 4), rng.uniform(-4, 4)))) for _ in names)
        centre = tuple(b.mid for b in box)

        def lookup_on(b: tuple[Iv, ...]) -> dual.Lookup:
            return lambda name: dual.var(b[names.index(name)], names.index(name), 3)

        try:
            at_box = dual.evaluate(tree, lookup_on(box), 3)
            at_c = dual.evaluate(tree, lookup_on(tuple(Iv.point(c) for c in centre)), 3)
        except DomainError:
            continue
        enc = dual.enclose(at_box, at_c, box, centre)
        for _ in range(N_POINTS):
            at = {n: rng.uniform(b.lo, b.hi) for n, b in zip(names, box, strict=True)}
            try:
                x = _float(tree, at)
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            if isinstance(x, complex) or not math.isfinite(x):
                continue
            assert _inside(x, at_box.v), (tree, box, at, x, at_box.v)
            assert _inside(x, enc), (tree, box, at, x, enc)
            n_checked += 1
    assert n_checked > 2000  # the generator actually exercised the evaluator


def test_outward_rounding_encloses_the_exact_sum():
    s = iv_add(Iv.point(0.1), Iv.point(0.2))
    exact = Fraction(0.1) + Fraction(0.2)
    assert Fraction(s.lo) <= exact <= Fraction(s.hi)
    assert s.lo < s.hi  # 0.1 + 0.2 is not a float, so the result must widen


def test_an_exact_point_difference_stays_a_point():
    assert iv_sub(Iv.point(5.0), Iv.point(5.0)) == Iv.point(0.0)
    assert iv_mul(Iv.point(3.0), Iv.point(0.5)) == Iv.point(1.5)


def test_the_mean_value_form_removes_the_dependency_of_a_repeated_variable():
    box = (Iv(2.0, 20.0), Iv(0.5, 3.0))
    centre = tuple(b.mid for b in box)
    tree = {
        "type": "binop",
        "op": "-",
        "lhs": {"$ref": "R"},
        "rhs": {"type": "binop", "op": "-", "lhs": {"$ref": "R"}, "rhs": {"$ref": "t"}},
    }

    def on(b: tuple[Iv, ...]) -> dual.Lookup:
        return lambda name: dual.var(b["Rt".index(name)], "Rt".index(name), 2)

    at_box = dual.evaluate(tree, on(box), 2)
    at_c = dual.evaluate(tree, on(tuple(Iv.point(c) for c in centre)), 2)
    assert at_box.v.lo < -17.0  # plain interval arithmetic: [-17.5, 21]
    enc = dual.enclose(at_box, at_c, box, centre)
    assert enc.lo == pytest.approx(0.5, abs=1e-12)  # exactly t's range, up to rounding
    assert enc.hi == pytest.approx(3.0, abs=1e-12)


@pytest.mark.parametrize(
    ("op", "arg", "match"),
    [
        (iv_sqrt, Iv(-1.0, 4.0), "sqrt of an interval reaching below zero"),
        (iv_log, Iv(0.0, 1.0), "log of an interval reaching zero or below"),
        (lambda a: iv_div(iv.ONE, a), Iv(-1.0, 1.0), "division by an interval holding zero"),
    ],
    ids=["sqrt", "log", "div"],
)
def test_an_operation_outside_its_domain_raises_instead_of_guessing(op, arg, match):
    with pytest.raises(DomainError, match=match):
        op(arg)


def test_sin_reaches_its_extremes_when_the_interval_holds_them():
    assert iv_sin(Iv(0.0, math.pi)).hi == 1.0
    assert iv_cos(Iv(3.0, 3.3)).lo == -1.0
    narrow = iv_sin(Iv(0.1, 0.2))
    assert narrow.lo <= math.sin(0.1) and math.sin(0.2) <= narrow.hi and narrow.hi < 0.21


def test_a_product_that_underflows_to_zero_is_not_exact():
    """1e-200 * 1e-200 is 1e-400, which rounds to 0. It is not 0."""
    p = iv_mul(Iv.point(1e-200), Iv.point(1e-200))
    assert p.lo < 0.0 < p.hi  # widened round the 0 it rounded to, so it holds 1e-400
    sub = iv_mul(Iv.point(1e-160), Iv.point(1e-160))  # 1e-320, a subnormal: inexact too
    assert sub.lo < sub.hi
    assert iv_mul(Iv.point(0.0), Iv.point(5.0)) == Iv.point(0.0)  # a zero factor is exact


def test_a_power_that_overflows_encloses_instead_of_raising():
    """float ``**`` raises OverflowError on a finite overflow."""
    cube = iv.iv_pow_const(Iv(0.0, 1e104), 3)
    assert cube.lo <= 0.0 and cube.hi == math.inf
    big = iv.iv_pow_const(Iv.point(1e104), 3)  # 1e312, past the largest float
    assert math.isfinite(big.lo) and big.hi == math.inf
    odd = iv.iv_pow_const(Iv.point(-1e104), 3)
    assert odd.lo == -math.inf and math.isfinite(odd.hi)
    assert math.isfinite(iv.iv_exp(Iv.point(800.0)).lo)  # e^800 is a real number, not inf


def test_a_negative_power_of_an_unbounded_interval_reaches_zero():
    """x ** -0.5 over [4, inf] is (0, 0.5]: the enclosure must reach down toward 0."""
    r = iv.iv_pow_const(Iv(4.0, math.inf), -0.5)
    assert r.lo <= 0.0 + 1e-300 and r.hi >= 0.5
