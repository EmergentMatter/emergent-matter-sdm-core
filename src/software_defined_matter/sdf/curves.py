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
two ends are breaks. A group of ``n`` edges is a closed curve with no break.
An edge in no group is its own flat strip.

The marks never change the signed distance field, and the GLSL and WGSL
emitters ignore them.

``bspline_2d`` and ``bezier_2d`` nodes sample a curve themselves, so
:func:`curve_groups` derives their groups from the node and nothing is stored.
"""

from __future__ import annotations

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


def curve_groups(node: dict[str, Any]) -> list[tuple[int, int]]:
    """The ``(first, count)`` curve groups of a 2-D outline node.

    * ``polygon_2d``: the node's ``curves`` param, validated against its
      vertex count; ``[]`` when absent.
    * ``bspline_2d``: one closed group over every sampled edge. The periodic
      uniform cubic B-spline is C2, so it has no corner.
    * ``bezier_2d``: one group per Bezier segment. Anchors between segments
      need not be tangent-continuous, so a join is not assumed smooth.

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
        return [(k * s, s) for k in range(len(params["control_points"]) // 3)]
    raise ValueError(f"not a 2-D outline node: {node.get('type')!r} {kind!r}")


__all__ = ["SAMPLES_PER_SEGMENT", "curve_groups", "normalize_curves"]
