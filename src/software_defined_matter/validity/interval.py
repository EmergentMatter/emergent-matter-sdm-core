"""Closed intervals of floats with outward rounding.

Every operation widens its result by one ulp on each side (``math.nextafter``). IEEE
``+ - * /`` and ``sqrt`` are correctly rounded, so one ulp covers them exactly. ``exp``,
``log``, ``sin``, ``cos`` and ``**`` come from the platform's libm, which is accurate to
within one ulp on the platforms we run (glibc, Apple libm), so one ulp covers them too.
That accuracy is the one assumption under a "proven" result; nothing else is assumed.

An operation whose input leaves its domain (``sqrt`` of an interval reaching below zero,
``log`` at or below zero, division by an interval holding zero) raises
:class:`DomainError` rather than returning a guess. The caller decides what that means:
over a box it means "split and look closer", at a single point it means the expression
is undefined there.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

INF = math.inf
#: The largest finite float. A lower end that overflowed stands for a value at least this.
_MAX = sys.float_info.max
#: Below this a product's rounding error can itself underflow, so ``fma`` cannot show the
#: product is exact (the error-free product needs ``|a * b| >= 2 ** (emin + 53)``).
_TWO_PRODUCT_FLOOR = 2.0**-969


class DomainError(ArithmeticError):
    """An interval operation's input may leave the operation's domain."""


def _down(x: float) -> float:
    return math.nextafter(x, -INF) if math.isfinite(x) else x


def _up(x: float) -> float:
    return math.nextafter(x, INF) if math.isfinite(x) else x


@dataclass(frozen=True)
class Iv:
    """The closed interval ``[lo, hi]``; ``lo`` may be ``-inf`` and ``hi`` ``+inf``."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if math.isnan(self.lo) or math.isnan(self.hi) or self.lo > self.hi:
            raise ValueError(f"Iv: need lo <= hi and no NaN, got lo={self.lo!r}, hi={self.hi!r}")

    @staticmethod
    def point(x: float) -> Iv:
        """A float is exact, so its interval needs no widening."""
        return Iv(float(x), float(x))

    @staticmethod
    def rounded(lo: float, hi: float) -> Iv:
        """``[lo, hi]`` widened by one ulp each way; NaN becomes the whole line."""
        if math.isnan(lo) or math.isnan(hi):
            return Iv(-INF, INF)
        return Iv(_down(lo), _up(hi))

    @property
    def mid(self) -> float:
        if math.isinf(self.lo) or math.isinf(self.hi):
            raise DomainError(f"Iv: no midpoint for an unbounded interval {self}")
        return self.lo + (self.hi - self.lo) / 2.0

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def holds_zero(self) -> bool:
        return self.lo <= 0.0 <= self.hi

    def intersect(self, other: Iv) -> Iv | None:
        lo, hi = max(self.lo, other.lo), min(self.hi, other.hi)
        return Iv(lo, hi) if lo <= hi else None

    def hull(self, other: Iv) -> Iv:
        return Iv(min(self.lo, other.lo), max(self.hi, other.hi))

    def __str__(self) -> str:
        return f"[{self.lo:.6g}, {self.hi:.6g}]"


ZERO = Iv.point(0.0)
ONE = Iv.point(1.0)


def _sum_is_exact(a: float, b: float, s: float) -> bool:
    """TwoSum (Knuth): whether the float ``s = a + b`` is the exact sum."""
    if not math.isfinite(s):
        return False
    bb = s - a
    return (a - (s - bb)) + (b - bb) == 0.0


def _point_or_rounded(x: float, exact: bool) -> Iv:
    return Iv.point(x) if exact else Iv.rounded(x, x)


def iv_add(a: Iv, b: Iv) -> Iv:
    if a.lo == a.hi and b.lo == b.hi:
        s = a.lo + b.lo
        return _point_or_rounded(s, _sum_is_exact(a.lo, b.lo, s))
    return Iv.rounded(a.lo + b.lo, a.hi + b.hi)


def iv_sub(a: Iv, b: Iv) -> Iv:
    return iv_add(a, iv_neg(b))


def _product(x: float, y: float) -> float:
    # 0 * inf is NaN in IEEE; in an interval product the zero end wins.
    return 0.0 if x == 0.0 or y == 0.0 else x * y


def iv_mul(a: Iv, b: Iv) -> Iv:
    if a.lo == a.hi and b.lo == b.hi:
        p = _product(a.lo, b.lo)
        # A zero product is exact only when a factor is zero: 1e-200 * 1e-200 underflows to 0.
        exact = math.isfinite(p) and (
            a.lo == 0.0
            or b.lo == 0.0
            or (abs(p) >= _TWO_PRODUCT_FLOOR and math.fma(a.lo, b.lo, -p) == 0.0)
        )
        return _point_or_rounded(p, exact)
    ps = (_product(a.lo, b.lo), _product(a.lo, b.hi), _product(a.hi, b.lo), _product(a.hi, b.hi))
    return Iv.rounded(min(ps), max(ps))


def iv_div(a: Iv, b: Iv) -> Iv:
    if b.holds_zero():
        raise DomainError(f"division by an interval holding zero: {b}")
    return iv_mul(a, Iv.rounded(1.0 / b.hi, 1.0 / b.lo))


def iv_neg(a: Iv) -> Iv:
    return Iv(-a.hi, -a.lo)


def iv_abs(a: Iv) -> Iv:
    if a.holds_zero():
        return Iv(0.0, max(-a.lo, a.hi))
    return Iv(min(abs(a.lo), abs(a.hi)), max(abs(a.lo), abs(a.hi)))


def iv_square(a: Iv) -> Iv:
    m = iv_abs(a)
    return Iv.rounded(m.lo * m.lo, m.hi * m.hi)


def iv_sqrt(a: Iv) -> Iv:
    if a.lo < 0.0:
        raise DomainError(f"sqrt of an interval reaching below zero: {a}")
    return Iv.rounded(math.sqrt(a.lo), math.sqrt(a.hi))


def iv_log(a: Iv) -> Iv:
    if a.lo <= 0.0:
        raise DomainError(f"log of an interval reaching zero or below: {a}")
    return Iv.rounded(math.log(a.lo), math.log(a.hi) if math.isfinite(a.hi) else INF)


def float_exp(x: float) -> float:
    """``exp(x)``, an overflow as +inf (``math.exp`` raises instead). The point evaluator uses it
    too, so a sample past the largest float is a huge value, not an undefined one."""
    try:
        return math.exp(x)
    except OverflowError:
        return INF


def _overflowed(lo: float, hi: float) -> Iv:
    """``[lo, hi]`` rounded outward, where an end that overflowed past the largest float on its
    own side (a lower end at +inf, an upper end at -inf) stands for a finite value beyond it."""
    return Iv.rounded(_MAX if lo == INF else lo, -_MAX if hi == -INF else hi)


def iv_exp(a: Iv) -> Iv:
    return _overflowed(max(float_exp(a.lo), 0.0), float_exp(a.hi))


def _holds_phase(a: Iv, phase: float) -> bool:
    """Whether ``a`` (widened a little for rounding) holds ``phase + 2 pi k`` for some k."""
    tau = 2.0 * math.pi
    lo, hi = a.lo - 1e-12 * (1.0 + abs(a.lo)), a.hi + 1e-12 * (1.0 + abs(a.hi))
    return math.floor((hi - phase) / tau) >= math.ceil((lo - phase) / tau)


def iv_sin(a: Iv) -> Iv:
    if not (math.isfinite(a.lo) and math.isfinite(a.hi)) or a.width >= 2.0 * math.pi:
        return Iv(-1.0, 1.0)
    ends = (math.sin(a.lo), math.sin(a.hi))
    lo = -1.0 if _holds_phase(a, -math.pi / 2.0) else min(ends)
    hi = 1.0 if _holds_phase(a, math.pi / 2.0) else max(ends)
    r = Iv.rounded(lo, hi)
    return Iv(max(r.lo, -1.0), min(r.hi, 1.0))


def iv_cos(a: Iv) -> Iv:
    return iv_sin(iv_add(a, Iv.rounded(math.pi / 2.0, math.pi / 2.0)))


def float_pow(x: float, p: float) -> float:
    """``x ** p``, an overflow as the infinity it stands for (float ``**`` raises instead). The
    point evaluator uses it too."""
    try:
        return x**p
    except OverflowError:
        odd = float(p).is_integer() and int(p) % 2 != 0
        return -INF if x < 0.0 and odd else INF


def iv_pow_const(a: Iv, p: float) -> Iv:
    """``a ** p`` for a constant exponent ``p``."""
    if float(p).is_integer():
        n = int(p)
        if n == 0:
            return ONE
        if n < 0:
            return iv_div(ONE, iv_pow_const(a, -n))
        if n % 2 == 0:
            m = iv_abs(a)
            return _overflowed(float_pow(m.lo, n), float_pow(m.hi, n))
        return _overflowed(float_pow(a.lo, n), float_pow(a.hi, n))
    if a.lo < 0.0 or (p < 0.0 and a.lo == 0.0):
        raise DomainError(f"non-integer power {p} of an interval reaching {a.lo}")
    # inf ** p is inf for p > 0 and 0 for p < 0, so an unbounded end needs no special case.
    lo, hi = float_pow(a.lo, p), float_pow(a.hi, p)
    return _overflowed(min(lo, hi), max(lo, hi))


def iv_min(a: Iv, b: Iv) -> Iv:
    return Iv(min(a.lo, b.lo), min(a.hi, b.hi))


def iv_max(a: Iv, b: Iv) -> Iv:
    return Iv(max(a.lo, b.lo), max(a.hi, b.hi))
