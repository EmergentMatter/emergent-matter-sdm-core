"""Which consecutive edges of a 2-D outline sample one smooth curve.

A ``polygon_2d`` outline is a flat-edged polygon, so a consumer that wants
one face per smooth curve (a gear flank, a cycloid lobe) cannot tell a curve
sampled finely from a run of short straight edges. The optional ``curves``
param says so: a list of ``[first, count]`` pairs, each naming ``count``
consecutive edges that sample one curve.

Edge ``i`` joins vertex ``i`` to vertex ``(i + 1) % n``, so edge ``n - 1``
closes the loop. A group covers edges ``first .. first + count - 1`` taken
modulo ``n``, so it may run past the last edge and wrap to edge 0. Every
vertex strictly inside a group is a smooth join; the vertices at a group's
two ends are breaks. A group of ``n`` edges is the whole outline as one face; the
loop closes at vertex ``first``, which may be a corner (or smooth, as for a
``bspline_2d``).
An edge in no group is its own flat strip.

The marks never change the signed distance field, and the GLSL emitter
ignores them.

``bspline_2d`` and ``bezier_2d`` nodes sample a curve themselves, so
:func:`curve_groups` derives their groups from the node and nothing is stored.
"""

from __future__ import annotations

import math
from typing import Any

from software_defined_matter.sdf import sdf_shapes

#: Edges sampled per spline span or Bezier segment.
SAMPLES_PER_SEGMENT: int = sdf_shapes._CURVE_SAMPLES_PER_SEGMENT


def normalize_curves(curves: Any, n: int) -> list[tuple[int, int]]:
    """Validate ``curves`` against an outline of ``n`` edges.

    Returns the groups as ``(first, count)`` tuples, in the order given.

    Raises:
        ValueError: If a pair is not two integers, ``first`` is outside
            ``0 .. n - 1``, ``count`` is outside ``2 .. n``, or two groups
            share an edge (counted modulo ``n``).
    """
    if not isinstance(curves, (list, tuple)):
        raise ValueError(f"curves must be a list of [first, count] pairs, got {curves!r}")
    groups: list[tuple[int, int]] = []
    seen: dict[int, int] = {}
    for g, pair in enumerate(curves):
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)
        ):
            raise ValueError(
                f"curves[{g}]: expected a [first, count] pair of integers, got {pair!r}"
            )
        first, count = pair
        if not 0 <= first < n:
            raise ValueError(f"curves[{g}]: first edge {first} is outside 0..{n - 1}")
        if not 2 <= count <= n:
            raise ValueError(f"curves[{g}]: count {count} is outside 2..{n} (the edge count)")
        for k in range(count):
            edge = (first + k) % n
            if edge in seen:
                raise ValueError(f"curves[{g}]: edge {edge} is already in curves[{seen[edge]}]")
            seen[edge] = g
        groups.append((first, count))
    return groups


#: Relative tolerance on the cross product of the two handle directions, i.e. the sine of the
#: angle between them. Loose enough for handles rounded to 6 digits (which can skew a unit-length
#: handle by a few 1e-6 rad) or computed in float32, far below any deliberate corner (0.01 deg).
TANGENT_RTOL = 1e-5


def _literal_point(pt: Any) -> tuple[float, float] | None:
    if (
        isinstance(pt, (list, tuple))
        and len(pt) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt)
    ):
        return float(pt[0]), float(pt[1])
    return None


def _anchor_is_smooth(before: Any, anchor: Any, after: Any, rtol: float = TANGENT_RTOL) -> bool:
    """True if the curve is tangent-continuous at ``anchor``.

    ``before`` is the incoming handle and ``after`` the outgoing one. The two
    directions must be parallel (``|cross| <= rtol * |d_in| * |d_out|``, scale-free, ``rtol``
    defaulting to :data:`TANGENT_RTOL`) and point the same way (positive dot). A zero-length handle has no
    direction and counts as a corner, as does any point that is not a literal pair of numbers.
    """
    b, a, f = _literal_point(before), _literal_point(anchor), _literal_point(after)
    if b is None or a is None or f is None:
        return False
    ix, iy = a[0] - b[0], a[1] - b[1]
    ox, oy = f[0] - a[0], f[1] - a[1]
    n_in, n_out = math.hypot(ix, iy), math.hypot(ox, oy)
    if n_in == 0.0 or n_out == 0.0:
        return False
    cross = ix * oy - iy * ox
    return abs(cross) <= rtol * n_in * n_out and ix * ox + iy * oy > 0.0


def _bezier_groups(cps: Any) -> list[tuple[int, int]]:
    """Group a closed composite cubic Bezier's sampled edges by smooth runs."""
    m = len(cps)
    k = m // 3
    s = SAMPLES_PER_SEGMENT
    # smooth[i]: the anchor at the end of segment i (start of segment i + 1).
    smooth = [
        _anchor_is_smooth(cps[(3 * i + 2) % m], cps[(3 * i + 3) % m], cps[(3 * i + 4) % m])
        for i in range(k)
    ]
    if all(smooth):
        return [(0, k * s)]
    # Start just after a break so no run straddles the starting segment.
    first_break = smooth.index(False)
    start = (first_break + 1) % k
    groups: list[tuple[int, int]] = []
    run_start, run = start, 0
    for step in range(k):
        seg = (start + step) % k
        run += 1
        if not smooth[seg]:
            groups.append(((run_start * s) % (k * s), run * s))
            run_start, run = (seg + 1) % k, 0
    return sorted(groups)


def curve_groups(node: dict[str, Any]) -> list[tuple[int, int]]:
    """The ``(first, count)`` curve groups of a 2-D outline node.

    * ``polygon_2d``: the node's ``curves`` param, validated against its
      vertex count; ``[]`` when absent.
    * ``bspline_2d``: one closed group over every sampled edge. The periodic
      uniform cubic B-spline is C2, so it has no corner.
    * ``bezier_2d``: consecutive segments share a group where the anchor between
      them is tangent-continuous, decided exactly from the control points (see
      :func:`_anchor_is_smooth`); any other anchor breaks the curve. When every
      anchor is smooth the result is one closed group. Control points that are
      not literal numbers (a ``$ref``) cannot be decided, so their anchors break.

    The edge numbering is the sampled polygon's: ``bspline_2d`` has
    ``M * SAMPLES_PER_SEGMENT`` edges and ``bezier_2d`` has
    ``K * SAMPLES_PER_SEGMENT``.

    Raises:
        ValueError: For any other node, a ``polygon_2d`` whose vertices are
            not a literal list, or invalid ``curves``.
    """
    kind = node.get("kind") if node.get("type") == "primitive" else None
    params = node.get("params") or {}
    if kind == "polygon_2d":
        verts = params.get("vertices")
        if not isinstance(verts, (list, tuple)):
            raise ValueError("polygon_2d needs a literal vertices list")
        return normalize_curves(params["curves"], len(verts)) if "curves" in params else []
    s = SAMPLES_PER_SEGMENT
    if kind == "bspline_2d":
        return [(0, len(params["control_points"]) * s)]
    if kind == "bezier_2d":
        return _bezier_groups(params["control_points"])
    raise ValueError(f"not a 2-D outline node: {node.get('type')!r} {kind!r}")


__all__ = ["SAMPLES_PER_SEGMENT", "curve_groups", "normalize_curves"]
