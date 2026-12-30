"""Conservative axis-aligned bounding-box inference for SDF trees.

It also judges a box stored in ``Part.metadata["bbox"]``: a box inferred for
the part is a cache, valid only while what it was inferred over still holds.
:func:`stored_bbox` is how every reader of the stored box decides whether to
use it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from software_defined_matter.model import MaterialRegion, Part, SDFTree


BBox = tuple[tuple[float, float, float], tuple[float, float, float]]
BBox2 = tuple[tuple[float, float], tuple[float, float]]
Interval = tuple[float, float]
IntervalVec = tuple[Interval, ...]


def _vec3(values: Iterable[float]) -> tuple[float, float, float]:
    """Narrow a length-3 float iterable to a fixed-size tuple.

    ``tuple(x for x in ...)`` only ever type-checks as ``tuple[float, ...]``,
    even when the generator is known (by construction) to yield exactly
    three items. Every BBox corner built from a comprehension routes through
    this helper so its result satisfies the ``BBox`` alias above.
    """
    a, b, c = values
    return (a, b, c)


class BBoxInferenceError(ValueError):
    """Base class for bbox inference failures."""


class UnboundedParamError(BBoxInferenceError):
    """Raised when a referenced parameter has no finite bounds."""

    def __init__(self, param_name: str):
        super().__init__(
            f"Cannot infer bbox: parameter {param_name!r} has bounds=None. Add finite Param.bounds."
        )


class UnsupportedExprError(BBoxInferenceError):
    """Raised when interval evaluation sees an unsupported expression node."""


class UnsupportedSDFNodeError(BBoxInferenceError):
    """Raised when a node kind/op/primitive is unsupported for bbox inference."""


def infer_material_bbox(region: MaterialRegion, part: Part) -> BBox:
    return infer_sdf_bbox(region.sdf_tree, part)


def infer_sdf_bbox(tree: SDFTree, part: Part, *, mode: str = "bounds") -> BBox:
    """Conservative AABB for ``tree``.

    ``mode='bounds'`` (default): worst-case box over ``Param.bounds``, the
    smallest box that contains the part for *every* point a bounded optimiser
    may visit. Trajectory-stable; loose when bounds are wide.

    ``mode='values'``: tight box at each param's *current* ``value``. Use for
    per-iteration metric sampling (must be padded by the caller and recomputed
    each outer optimiser step; see ``software_defined_matter.dsl.expr``).

    ``smooth_csg`` is not counted: a hard union that it blends can reach past the box.
    """
    return _infer_node_bbox(tree, build_param_intervals(part, mode=mode))


def build_param_intervals(part: Part, *, mode: str = "bounds") -> dict[str, Interval]:
    """Per-param intervals for interval arithmetic over an SDF tree.

    ``mode='bounds'`` gives each free param its full ``Param.bounds``;
    ``mode='values'`` pins every param to its current value. A derived param
    without bounds of its own is at what its expression gives now, in both. One
    whose expression names a param the part lacks is left out, and reading it
    raises :class:`UnboundedParamError`. Shared with
    :mod:`software_defined_matter.sdf.lipschitz`, which walks the same trees
    with the same interval semantics.
    """
    if mode not in ("bounds", "values"):
        raise ValueError(f"mode must be 'bounds' or 'values', got {mode!r}")
    now = _current_intervals(part)
    return now if mode == "values" else _ranges(part, now)


def _ranges(part: Part, now: dict[str, Interval]) -> dict[str, Interval]:
    """Each parameter's whole range, and its value ``now`` where it has none and is not free."""
    intervals: dict[str, Interval] = {}
    for name, param in part.params.items():
        # POSE params (kinematic DOFs) are typically fixed with bounds=None,
        # but a viewer scrubs them across ui.explore_bounds: a bounds-mode
        # box must cover the whole pose envelope or AABB pruning amputates
        # deflected geometry (livewing panels swinging out of their rest
        # box).
        ui = getattr(param, "ui", None) or {}
        if ui.get("role") == "pose" and ui.get("explore_bounds"):
            lo, hi = (float(x) for x in ui["explore_bounds"])
            intervals[name] = (min(lo, hi), max(lo, hi))
            continue
        if param.bounds is not None:
            lo, hi = float(param.bounds[0]), float(param.bounds[1])
            intervals[name] = (min(lo, hi), max(lo, hi))
            continue
        # Fixed params without optimisation bounds still have a finite value.
        if not param.free and name in now:
            intervals[name] = now[name]
    return intervals


def pad_bbox(bbox: BBox, margin: float) -> BBox:
    """Inflate ``bbox`` outward by an isotropic ``margin`` on every face.

    Used by metric sampling to keep the soft-Heaviside transition band and any
    CSG smoothing radius from being clipped at the box face (which would bias
    ``volume`` / ``surface_area`` / ``mass`` and add a discontinuity to the
    gradient at the boundary).
    """
    m = abs(float(margin))
    return _inflate_bbox(bbox, (m, m, m))


#: ``Part.metadata`` key of the record that says what a stored
#: ``metadata["bbox"]`` was inferred over.
BBOX_BASIS_KEY = "bbox_basis"

#: Who chose a stored box. ``"authored"`` is the author's own domain, which may
#: deliberately crop the part. ``"inferred"`` (``Part.infer_bbox_from_sdf``) and
#: ``"tightened"`` (``software_defined_matter.bbox.tighten_part_bbox``) are
#: caches, valid only while their basis holds.
BBoxSource = Literal["authored", "inferred", "tightened"]

#: What :func:`stored_bbox_status` reports about a part's stored box.
BBoxStatus = Literal["absent", "authored", "unlabelled", "valid", "stale"]

_BASIS_MODES = ("bounds", "values")

#: Raised when the box rules below change what they give, so that a box stored
#: under the old rules counts as stale. 2: blends, shells and other offsets, and
#: matrices that are no rotation.
_BOX_RULES = 2


def bbox_basis(part: Part, box: Any, *, source: BBoxSource, mode: str) -> dict[str, Any]:
    """Return the basis record for a box a writer persists into ``metadata["bbox"]``.

    Store it under ``metadata[BBOX_BASIS_KEY]`` beside the box. It names the
    source and the inference mode, keeps the box it describes, and fingerprints
    the part's envelope with the parameter intervals that ``mode`` takes from
    the part. :func:`stored_bbox_status` recomputes them to judge the box later.

    Use it only for a box just derived from ``part`` as it is now. The record
    does not check the box, so attached to any other box it would report that
    box valid without showing that the part fits inside it.

    Args:
        part: The part the box was inferred for, as it is now.
        box: The stored corners, ``[[xlo, ylo, zlo], [xhi, yhi, zhi]]``.
        source: ``"inferred"`` or ``"tightened"``. An authored box needs no
            fingerprint; record it as ``{"source": "authored"}``.
        mode: ``"bounds"`` or ``"values"``, as for :func:`build_param_intervals`.

    Raises:
        BBoxInferenceError: If the part has no materials.
        ValueError: If ``source`` is not a cache source or ``mode`` is unknown.
    """
    if source not in ("inferred", "tightened"):
        raise ValueError(f"source must be 'inferred' or 'tightened', got {source!r}")
    fingerprint = _basis_fingerprint(part, mode, build_param_intervals(part, mode=mode))
    return {"source": source, "mode": mode, "bbox": _corners(box), "fingerprint": fingerprint}


def stored_bbox_status(part: Part) -> BBoxStatus:
    """Say whether the part may still use its stored ``metadata["bbox"]``.

    Returns:
        ``"absent"`` when no box is stored. ``"authored"`` when the basis marks
        the box as the author's. ``"unlabelled"`` when no basis describes this
        box: it cannot be told apart from an authored domain or from a cache
        written without a basis, so it is used as stored and its validity is not
        established. ``"valid"`` when a cache's basis still holds: the same
        envelope, the same intervals for its mode, and every current value,
        relation values included, inside those intervals. ``"stale"`` when a
        cache's basis no longer holds.

    Raises:
        ValueError: If ``metadata[BBOX_BASIS_KEY]`` is malformed.
    """
    box = part.metadata.get("bbox")
    if box is None:
        return "absent"
    basis = part.metadata.get(BBOX_BASIS_KEY)
    if basis is None:
        return "unlabelled"
    if not isinstance(basis, dict) or basis.get("source") not in get_args(BBoxSource):
        raise ValueError(
            f"Part {part.name!r}: metadata[{BBOX_BASIS_KEY!r}] must be a mapping whose "
            f"'source' is one of {get_args(BBoxSource)}, got {basis!r}"
        )
    if basis["source"] == "authored":
        return "authored"
    if basis.get("mode") not in _BASIS_MODES:
        raise ValueError(
            f"Part {part.name!r}: metadata[{BBOX_BASIS_KEY!r}] needs a 'mode' of "
            f"{_BASIS_MODES}, got {basis.get('mode')!r}"
        )
    if basis.get("bbox") != _corners(box):
        # The record describes a box that has since been replaced by hand.
        return "unlabelled"
    return "valid" if _basis_holds(part, basis) else "stale"


def stored_bbox(part: Part) -> Any:
    """Return ``metadata["bbox"]`` when the part may still use it, else None.

    Readers call this in place of ``part.metadata.get("bbox")``. A cache whose
    basis no longer holds gives None, so the reader infers a box, or refuses,
    as if none were stored. An authored or unlabelled box is returned as stored.
    An authored box may deliberately crop the part, so using it is never
    evidence that the part fits inside it.
    """
    if stored_bbox_status(part) in ("absent", "stale"):
        return None
    return part.metadata["bbox"]


def _corners(box: Any) -> list[list[float]]:
    lo, hi = box
    return [[float(v) for v in lo], [float(v) for v in hi]]


def _basis_fingerprint(part: Part, mode: str, intervals: dict[str, Interval]) -> str:
    """Hash the part's envelope with the parameter ``intervals`` that ``mode`` takes from it."""
    envelope = part.computed_envelope()
    if envelope is None:
        raise BBoxInferenceError(f"Part {part.name!r} has no materials, so no box basis.")
    payload = {
        "rules": _BOX_RULES,
        "mode": mode,
        "envelope": envelope,
        "intervals": {name: list(interval) for name, interval in sorted(intervals.items())},
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_leaf)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_leaf(value: Any) -> Any:
    """Turn array and byte leaves into JSON so a tree holding them can be hashed."""
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot fingerprint a {type(value).__name__} in an SDF tree")


def _basis_holds(part: Part, basis: dict[str, Any]) -> bool:
    """Whether a cache's envelope, intervals and current values still match its basis."""
    mode = basis["mode"]
    try:
        now = _current_intervals(part)
        intervals = now if mode == "values" else _ranges(part, now)
        fingerprint = _basis_fingerprint(part, mode, intervals)
    except (BBoxInferenceError, TypeError, ValueError):
        return False
    if fingerprint != basis.get("fingerprint"):
        return False
    # Bounds mode keeps a bounded parameter's whole range, so its value may
    # move inside it.
    return all(name in now and lo <= now[name][0] <= hi for name, (lo, hi) in intervals.items())


def _current_intervals(part: Part) -> dict[str, Interval]:
    """Each parameter at its value now, as an interval of no width.

    A relation is worked out from its inputs, because the value stored for it can
    be older than they are. The evaluator takes over a hundred times as long as plain
    arithmetic, so it is asked only where that has no value, as in ``min(1 / 0, 5)``.
    """
    now: dict[str, Interval] = {}
    for name, param in part.params.items():
        if param.expr is None:
            v = float(param.numeric_value())
            now[name] = (v, v)
    for name in part.derived_order():  # inputs before outputs
        expr = part.params[name].expr
        try:
            now[name] = _scalar_interval(expr, now)
        except UnboundedParamError:
            continue
        except (UnsupportedExprError, ArithmeticError):
            v = _evaluated(expr, part, now)
            now[name] = (v, v)
    return now


def _evaluated(expr: Any, part: Part, now: dict[str, Interval]) -> float:
    """``expr`` by the evaluator that the compiled field uses, at the values ``now``."""
    import jax.numpy as jnp

    from software_defined_matter.dsl.expr import eval_expr_pure
    from software_defined_matter.dsl.resolve import make_binding

    known = make_binding(part).layered(now, lambda name, _free: jnp.asarray(now[name][0]))
    return float(eval_expr_pure(expr, known, jnp.zeros(0)))


def _infer_node_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float = 0.0, dim: int = 3
) -> BBox:
    """Box of the points where ``node`` reads at most ``level``: at 0, of its solid.

    ``round``, ``onion``, ``displace`` and the blends take a length off a child's
    value, so their solid is where the child reads at most that length. Growing
    the child's box by the length does not hold that: a field that reads less than
    the distance reads it further out. So the length goes down the tree, and each
    node says how far out it reads it.

    ``dim`` is 2 inside an outline, whose box is flat.
    """
    if not isinstance(node, dict) or "type" not in node:
        raise UnsupportedSDFNodeError(f"Not an SDF node: {node!r}")

    node_type = node["type"]
    if node_type == "primitive":
        if dim == 2:
            lo, hi = _infer_2d_primitive_bbox(node, intervals)
            return _inflate_bbox(((*lo, 0.0), (*hi, 0.0)), (level, level, 0.0))
        return _infer_primitive_bbox(node, intervals, level)
    if node_type == "op":
        return _infer_op_bbox(node, intervals, level, dim)
    if node_type == "transform":
        return _infer_transform_bbox(node, intervals, level, dim)
    if node_type == "modifier":
        return _infer_modifier_bbox(node, intervals, level, dim)
    if node_type == "deform":
        return _infer_deform_bbox(node, intervals, level, dim)
    if node_type == "extension":
        return _infer_extension_bbox(node, intervals, level, dim)
    if dim == 2:
        raise UnsupportedSDFNodeError(f"An outline cannot hold a {node_type!r} node")
    if node_type == "2d_to_3d":
        return _infer_2d_to_3d_bbox(node, intervals, level)
    if node_type == "loft":
        return _infer_loft_bbox(node, intervals, level)
    if node_type == "sweep":
        return _infer_sweep_bbox(node, intervals, level)
    raise UnsupportedSDFNodeError(f"Unknown node type {node_type!r}")


def _infer_outline_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float = 0.0
) -> BBox2:
    """2D box of the points where an outline, in one shape or several, reads at most ``level``."""
    (xlo, ylo, _), (xhi, yhi, _) = _infer_node_bbox(node, intervals, level, dim=2)
    return ((xlo, ylo), (xhi, yhi))


def _infer_extension_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float, dim: int
) -> BBox:
    """A registered extension bounds itself; otherwise its fallback is bounded."""
    from software_defined_matter import extensions

    spec = extensions.lookup(node)
    if spec is None:
        return _infer_node_bbox(node["fallback"], intervals, level, dim)

    def box_at(asked: float) -> BBox:
        """The extension's box, with its subtrees' boxes where they read at most ``asked``."""
        lo, hi = box = spec.bbox(
            node,
            extensions.BBoxContext(
                intervals=intervals,
                bbox=lambda tree, level=asked: _infer_node_bbox(tree, intervals, level),
                bbox_2d=lambda tree, level=asked: _infer_outline_bbox(tree, intervals, level),
                value_range=lambda value: _scalar_interval(value, intervals),
                level=asked,
            ),
        )
        if not all(a <= b for a, b in zip(lo, hi, strict=True)):  # false for NaN too
            raise extensions.ExtensionError(
                f"extension {node.get('id')!r}: bbox returned {box!r}, "
                "which is inverted or not a number"
            )
        flat = [0.0] * (3 - dim)  # An outline's box has no third axis of its own.
        return (_vec3(float(v) for v in (*lo, *flat)), _vec3(float(v) for v in (*hi, *flat)))

    grown = _inflate_bbox(box_at(0.0), (level, level, level if dim == 3 else 0.0))
    # A subtree's value can rise slower than the distance, and then it reads ``level`` further
    # out than ``level``. So the extension is asked again with its subtrees' boxes there.
    return _bbox_enclose([grown, box_at(level)]) if level else grown


def _primitive_kwargs(node: dict[str, Any]) -> dict[str, Any]:
    return node.get("params") or {}


def _infer_primitive_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float
) -> BBox:
    box = _infer_solid_primitive_bbox(node, intervals)
    if not level:
        return box
    return _inflate_bbox(box, [level * f for f in _reach_per_level(node, intervals)])


def _reach_per_level(
    node: dict[str, Any], intervals: dict[str, Interval]
) -> tuple[float, float, float]:
    """How far past its solid's box a 3D primitive can still read 1, per axis.

    That is 1 for a value that rises at least as fast as the distance to the box's
    faces. The kinds named here rise slower. All but the prism divide by their
    steepest slope, so that they never read more than the distance.
    """
    kind = node["kind"]
    kw = _primitive_kwargs(node)
    if kind == "tri_prism":  # A corner moves out twice as fast as the sides do.
        return (2.0, 2.0, 1.0)
    if kind == "ellipsoid":
        radii = _vec_intervals(kw["r"], 3, intervals)
        least = min(_abs_min(r) for r in radii)
        return _vec3(_over(_abs_max(r), least, "an ellipsoid's radius") for r in radii)
    if kind == "helix":
        rise = _scalar_abs_max(kw["pitch"], intervals) / (2.0 * math.pi)
        major = _abs_min(_scalar_interval(kw["major_r"], intervals))
        inner = major - _scalar_abs_max(kw["r"], intervals)
        slope = _over(rise, inner, "the gap between a helix's tube and its axis")
        wall = math.hypot(1.0, slope) / math.hypot(1.0, rise / major)
        return (wall, wall, 1.0)
    if kind == "bellows":
        ends = (_scalar_interval(kw[key], intervals) for key in ("outer_r", "inner_r"))
        depth = _abs_max(_interval_binop("-", *ends))
        period = _abs_min(_scalar_interval(kw["period"], intervals))
        steepest = _over(math.pi * depth, period, "a bellows' period")
        return (math.hypot(1.0, steepest), math.hypot(1.0, steepest), 1.0)
    if kind == "serpentine":
        swing = 2.0 * math.pi * _scalar_abs_max(kw["amplitude"], intervals)
        wavelength = _abs_min(_scalar_interval(kw["wavelength"], intervals))
        steepest = _over(swing, wavelength, "a serpentine's wavelength")
        return (1.0, math.hypot(1.0, steepest), 1.0)
    return (1.0, 1.0, 1.0)


def _infer_solid_primitive_bbox(node: dict[str, Any], intervals: dict[str, Interval]) -> BBox:
    kind = node["kind"]
    kw = _primitive_kwargs(node)

    if kind == "raster_field":
        # Negative boundary samples continue beyond the sample domain.
        from software_defined_matter.sdf.raster import (
            decode_raster_values,
            raster_bbox,
            require_literal_raster_params,
        )

        require_literal_raster_params(kw)
        lo, hi = raster_bbox(kw)
        values = decode_raster_values(kw)
        boundary_min = min(
            float(face.min())
            for face in (
                values[0],
                values[-1],
                values[:, 0],
                values[:, -1],
                values[:, :, 0],
                values[:, :, -1],
            )
        )
        margin = max(0.0, -boundary_min)
        return pad_bbox((lo, hi), margin)

    if kind == "sphere":
        r = _scalar_abs_max(kw["r"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (r, r, r))
    if kind == "box":
        hx, hy, hz = _vec_abs_max(kw["b"], 3, intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (hx, hy, hz))
    if kind == "round_box":
        hx, hy, hz = _vec_abs_max(kw["b"], 3, intervals)
        r = _scalar_abs_max(kw["r"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (hx + r, hy + r, hz + r))
    if kind == "box_frame":
        hx, hy, hz = _vec_abs_max(kw["b"], 3, intervals)
        e = _scalar_abs_max(kw["e"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (hx + e, hy + e, hz + e))
    if kind == "torus":
        major, minor = _vec_abs_max(kw["t"], 2, intervals)
        radial = major + minor
        return _bbox_center_half((0.0, 0.0, 0.0), (radial, radial, minor))
    if kind == "capped_torus":
        ra = _scalar_abs_max(kw["ra"], intervals)
        rb = _scalar_abs_max(kw["rb"], intervals)
        radial = ra + rb
        return _bbox_center_half((0.0, 0.0, 0.0), (radial, radial, rb))
    if kind == "helix":
        major = _scalar_abs_max(kw["major_r"], intervals)
        pitch = _scalar_abs_max(kw["pitch"], intervals)
        r = _scalar_abs_max(kw["r"], intervals)
        n_turns = _scalar_abs_max(kw["n_turns"], intervals)
        radial = major + r
        # Tight and analytic: the flat-cut band is |z| <= n_turns*|pitch|/2 and
        # the tube adds r on top. This tightness is the whole point of a helix
        # primitive: the same shape as a `sweep` only gets the (much looser)
        # control-point hull.
        return _bbox_center_half((0.0, 0.0, 0.0), (radial, radial, 0.5 * n_turns * pitch + r))
    if kind == "screw_thread":
        r_root = _scalar_abs_max(kw["r_root"], intervals)
        depth = _scalar_abs_max(kw["depth"], intervals)
        pitch = _scalar_abs_max(kw["pitch"], intervals)
        n_turns = _scalar_abs_max(kw["n_turns"], intervals)
        radial = r_root + depth
        return _bbox_center_half((0.0, 0.0, 0.0), (radial, radial, 0.5 * n_turns * pitch))
    if kind == "link":
        le = _scalar_abs_max(kw["le"], intervals)
        r1 = _scalar_abs_max(kw["r1"], intervals)
        r2 = _scalar_abs_max(kw["r2"], intervals)
        ext = le + r1 + r2
        return _bbox_center_half((0.0, 0.0, 0.0), (r1 + r2, ext, r2))
    if kind == "cone":
        h = _scalar_abs_max(kw["h"], intervals)
        sin, cos = _vec_intervals(kw["c"], 2, intervals)
        r = h * _over(_abs_max(sin), _abs_min(cos), "the cosine of a cone's angle")
        return _bbox_center_half((0.0, 0.0, 0.0), (r, r, h))
    if kind == "hex_prism":
        # ``radius`` is to the flats, which face Y. The corners lie on X.
        radius, half_h = _vec_abs_max(kw["h"], 2, intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (radius * 2.0 / math.sqrt(3.0), radius, half_h))
    if kind == "tri_prism":
        radius, half_h = _vec_abs_max(kw["h"], 2, intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (radius, radius, half_h))
    if kind == "capsule":
        a = _vec_intervals(kw["a"], 3, intervals)
        b = _vec_intervals(kw["b"], 3, intervals)
        r = _scalar_abs_max(kw["r"], intervals)
        lo = _vec3(min(a[i][0], b[i][0]) - r for i in range(3))
        hi = _vec3(max(a[i][1], b[i][1]) + r for i in range(3))
        return lo, hi
    if kind == "capped_cylinder":
        h = _scalar_abs_max(kw["h"], intervals)
        r = _scalar_abs_max(kw["r"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (r, r, h))
    if kind == "rounded_cylinder":
        ra = _scalar_abs_max(kw["ra"], intervals)
        rb = _scalar_abs_max(kw["rb"], intervals)
        h = _scalar_abs_max(kw["h"], intervals)
        radial = max(2.0 * ra, rb)
        return _bbox_center_half((0.0, 0.0, 0.0), (radial, radial, h + rb))
    if kind == "capped_cone":
        h = _scalar_abs_max(kw["h"], intervals)
        r1 = _scalar_abs_max(kw["r1"], intervals)
        r2 = _scalar_abs_max(kw["r2"], intervals)
        r = max(r1, r2)
        return _bbox_center_half((0.0, 0.0, 0.0), (r, r, h))
    if kind == "solid_angle":
        ra = _scalar_abs_max(kw["ra"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (ra, ra, ra))
    if kind == "cut_sphere":
        r = _scalar_abs_max(kw["r"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (r, r, r))
    if kind == "ellipsoid":
        rx, ry, rz = _vec_abs_max(kw["r"], 3, intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (rx, ry, rz))
    if kind == "octahedron":
        s = _scalar_abs_max(kw["s"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (s, s, s))
    if kind == "pyramid":
        h = _scalar_abs_max(kw["h"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (0.5, h, 0.5))
    if kind == "notch_hinge":
        width = _scalar_abs_max(kw["width"], intervals)
        depth = _scalar_abs_max(kw["depth"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (width / 2.0, depth / 2.0, width / 2.0))
    if kind == "leaf_spring":
        length = _scalar_abs_max(kw["length"], intervals)
        width = _scalar_abs_max(kw["width"], intervals)
        thickness = _scalar_abs_max(kw["thickness"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (length / 2.0, thickness / 2.0, width / 2.0))
    if kind == "bellows":
        outer_r = max(_scalar_abs_max(kw[key], intervals) for key in ("outer_r", "inner_r"))
        period = _scalar_abs_max(kw["period"], intervals)
        n_periods = _scalar_abs_max(kw["n_periods"], intervals)
        half_h = 0.5 * period * n_periods
        return _bbox_center_half((0.0, 0.0, 0.0), (outer_r, outer_r, half_h))
    if kind == "serpentine":
        amplitude = _scalar_abs_max(kw["amplitude"], intervals)
        wave = _scalar_abs_max(kw["wavelength"], intervals)
        beam_w = _scalar_abs_max(kw["beam_width"], intervals)
        beam_h = _scalar_abs_max(kw["beam_height"], intervals)
        n_periods = _scalar_abs_max(kw["n_periods"], intervals)
        half_x = 0.5 * n_periods * wave
        half_y = amplitude + 0.5 * beam_w
        return _bbox_center_half((0.0, 0.0, 0.0), (half_x, half_y, beam_h / 2.0))
    if kind == "annular_sector":
        outer_r = _scalar_abs_max(kw["outer_r"], intervals)
        height = _scalar_abs_max(kw["height"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (outer_r, outer_r, height / 2.0))
    if kind in ("gyroid", "schwarz_p", "schwarz_d", "neovius", "lidinoid"):
        # TPMS shapes are clipped to a box of half-extents
        # `0.5 * n_periods * period` (see sdf_shapes._tpms_clip).
        nx, ny, nz = _vec_abs_max(kw["n_periods"], 3, intervals)
        s = _scalar_abs_max(kw["period"], intervals)
        return _bbox_center_half((0.0, 0.0, 0.0), (0.5 * nx * s, 0.5 * ny * s, 0.5 * nz * s))

    # Explicitly unbounded (`plane`) or only valid wrapped in a 2d_to_3d
    # node (2D primitives). Neither has a meaningful 3D bbox on its own.
    if kind in (
        "plane",
        "circle_2d",
        "box_2d",
        "rounded_box_2d",
        "segment_2d",
        "trapezoid_2d",
        "uneven_capsule_2d",
        "bezier_2d",
        "bspline_2d",
    ):
        raise UnsupportedSDFNodeError(
            f"Primitive {kind!r} is unsupported/unbounded for bbox inference"
        )
    raise UnsupportedSDFNodeError(f"Unknown primitive {kind!r}")


def _infer_op_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float, dim: int
) -> BBox:
    op = node["op"]
    children = node["children"]
    if not children:
        raise UnsupportedSDFNodeError("CSG op has no children")

    if op in ("subtract", "smooth_subtract"):
        # Subtract is bounded by the minuend; the subtrahend may be
        # unbounded (e.g. a half-space `plane` used as a cutting tool), so
        # only the first child is inferred.
        return _infer_node_bbox(children[0], intervals, level, dim)

    if op in ("union", "smooth_union", "softmin_many", "softmin_chunked"):
        return _infer_union_bbox(node, intervals, level, dim)

    if op in ("intersect", "smooth_intersect"):
        # Intersect is bounded iff at least one child is bounded: that
        # child's box already contains the result. Collect successes, take
        # their AABB intersection; raise only if every child is unbounded.
        bounded: list[BBox] = []
        last_err: BBoxInferenceError | None = None
        for c in children:
            try:
                bounded.append(_infer_node_bbox(c, intervals, level, dim))
            except BBoxInferenceError as exc:
                last_err = exc
        if not bounded:
            raise UnsupportedSDFNodeError(
                "CSG intersect has no analytically-bounded children"
            ) from last_err
        return _bbox_intersect(bounded)

    raise UnsupportedSDFNodeError(f"Unsupported op {op!r} for bbox inference")


def _infer_union_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float, dim: int
) -> BBox:
    """Box of a union. One that blends can read less than the lowest of its children.

    Every blend rises with each child, so it is furthest below them where all are
    equal. That is as far as the box looks for each of them.
    """
    op, children, depth = node["op"], list(node["children"]), 0.0
    if op == "smooth_union":
        # It folds from the left, and one that starts with another goes on with its
        # fold, as in the chain that ``Part.computed_envelope`` builds. Taken one by
        # one, the steps of a long chain would add up to far more than its ``k``.
        children = [node]
        steps: list[float] = []
        while isinstance(children[0], dict) and children[0].get("op") == op:
            first = children[0]
            k = max(_scalar_interval(first["params"]["k"], intervals)[1], 0.0)
            children[:1] = first["children"]
            steps[:0] = [k] * (len(first["children"]) - 1)
        for k in steps:
            if depth < k:
                depth += (k - depth) ** 2 / (4.0 * k)
    elif op != "union":  # a softmin
        k = max(_scalar_interval(node["params"]["k"], intervals)[1], 0.0)
        depth = k * math.log(len(children))
    # A list: a generator would add two calls a level, and unions can nest deep.
    return _bbox_enclose([_infer_node_bbox(c, intervals, level + depth, dim) for c in children])


def _infer_transform_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float, dim: int
) -> BBox:
    tf = node["transform"]
    params = node.get("params", {}) or {}

    if tf in ("scale", "scale_axis"):
        # Each axis takes its factor's whole range, so a live factor cannot let
        # the box clip the part. The value is the child's times the least factor.
        s = _axis_intervals(params["s"], dim, intervals, 1.0)
        least = min(lo for lo, _hi in s[:dim])
        if least <= 0.0:
            raise UnsupportedSDFNodeError(f"{tf} factors must stay positive")
        child_bbox = _infer_node_bbox(node["child"], intervals, level / least, dim)
        ends = [sorted(child_bbox[j][i] * f for j in (0, 1) for f in s[i]) for i in range(3)]
        return (_vec3(e[0] for e in ends), _vec3(e[-1] for e in ends))

    child_bbox = _infer_node_bbox(node["child"], intervals, level, dim)
    if tf == "translate":
        t = _axis_intervals(params["t"], dim, intervals, 0.0)
        return (
            _vec3(child_bbox[0][i] + t[i][0] for i in range(3)),
            _vec3(child_bbox[1][i] + t[i][1] for i in range(3)),
        )
    if tf in ("rotate_x", "rotate_y", "rotate_z"):
        if isinstance(params["angle"], (int, float)):
            return _rotate_bbox(child_bbox, tf, float(params["angle"]))
        # Param-dependent angle (e.g. a live wing-panel twist DOF): sweep
        # the corners over the angle's interval: endpoint positions plus
        # any interior cos/sin extremum, so a small twist range stays a
        # TIGHT box instead of a full disc. Falls back to the angle-free
        # swept-disc envelope when the param has no usable bounds.
        try:
            a_lo, a_hi = _scalar_interval(params["angle"], intervals)
        except BBoxInferenceError:
            return _swept_rotation_bbox(child_bbox, tf)
        return _interval_rotation_bbox(child_bbox, tf, a_lo, a_hi)
    if tf == "rotate_matrix":
        # The child is evaluated at R @ p, so the solid is the child's under the
        # inverse of R, which is its transpose only where R is a rotation.
        matrix = _constant_matrix(params["R"], intervals)
        if matrix is None:
            raise UnsupportedExprError("rotate_matrix bbox inference requires a constant 3x3 R")
        return _map_bbox(child_bbox, _inverse_matrix(matrix))
    if tf == "canonical_sector_fold":
        # The fold makes the resulting SDF N-fold rotationally symmetric
        # about the Z axis, so the solid it represents occupies the
        # polar-array of the child geometry. The conservative axis-aligned
        # envelope is a square in XY of half-extent R = max distance from
        # the Z axis to any XY corner of the child's bbox. Z extent is
        # unchanged (the fold doesn't touch Z). This bound is valid for any
        # ``n_sectors`` because the swept envelope grows monotonically with
        # the number of sectors and saturates at the full disc as
        # n_sectors → ∞; the disc bound therefore covers every finite N.
        (cx0, cy0, cz0), (cx1, cy1, cz1) = child_bbox
        R = max(
            math.hypot(cx0, cy0),
            math.hypot(cx0, cy1),
            math.hypot(cx1, cy0),
            math.hypot(cx1, cy1),
        )
        return ((-R, -R, cz0), (R, R, cz1))
    if tf == "mirror":
        flat = [0.0] * (3 - dim)  # An outline's mirror has two components.
        n = _require_constant(params["n"])
        o = _require_constant(params["o"])
        return _mirror_bbox(child_bbox, [*n, *flat], [*o, *flat])
    if tf == "repeat_inf":
        raise UnsupportedSDFNodeError(f"Transform {tf!r} is unsupported for bbox inference")
    if tf == "repeat_finite":
        # op_repeat_finite tiles the child SDF on integer-index cells
        # `clamp(round(p/c), -l, l)` along each axis. The solid region thus
        # spans `child_bbox` inflated by `c * l[i]` in each axis direction.
        c = _scalar_abs_max(params["c"], intervals)
        limits = _axis_intervals(params["l"], dim, intervals, 0.0)
        return _inflate_bbox(child_bbox, tuple(c * _abs_max(li) for li in limits))
    raise UnsupportedSDFNodeError(f"Unknown transform {tf!r}")


def _infer_modifier_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float, dim: int
) -> BBox:
    mod = node["modifier"]
    params = node.get("params", {}) or {}
    if mod in ("round", "onion"):
        # A round takes ``r`` off the child's value, and a shell its thickness off
        # the value's size. One that takes less than nothing leaves less than the child.
        taken = _scalar_interval(params["r" if mod == "round" else "thickness"], intervals)[1]
        return _infer_node_bbox(node["child"], intervals, max(level + taken, 0.0), dim)
    if mod == "elongate":
        h = _axis_intervals(params["h"], dim, intervals, 0.0)
        child_bbox = _infer_node_bbox(node["child"], intervals, level, dim)
        return _inflate_bbox(child_bbox, [_abs_max(hi) for hi in h])
    raise UnsupportedSDFNodeError(f"Unknown modifier {mod!r}")


def _infer_2d_to_3d_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float
) -> BBox:
    """3D bbox for an ``extrusion`` or ``revolution`` of an outline."""
    method = node["method"]
    params = node.get("params", {}) or {}
    (xlo, ylo), (xhi, yhi) = _infer_outline_bbox(node["child"], intervals, level)

    if method == "extrusion":
        h = _scalar_abs_max(params["h"], intervals) + level
        return ((xlo, ylo, -h), (xhi, yhi, h))

    if method == "revolution":
        offset = _scalar_abs_max(params.get("offset", 0.0), intervals)
        # revolution evaluates the 2D SDF at q = (|p_xy| - offset, p_z), so
        # the 2D x-coord is the radial distance shifted by offset. The 3D
        # XY bbox is a square centred on the Z axis with half-side equal to
        # the largest |R| in the profile: max(|x_lo|, |x_hi|) + offset
        # (conservative for profiles spanning the axis).
        r_max = max(abs(xlo), abs(xhi)) + offset
        return ((-r_max, -r_max, ylo), (r_max, r_max, yhi))

    raise UnsupportedSDFNodeError(f"Unknown 2d_to_3d method {method!r}")


def _infer_loft_bbox(node: dict[str, Any], intervals: dict[str, Interval], level: float) -> BBox:
    """3D bbox for a ``loft``: union of the children's 2D AABBs (XY) crossed with
    the Z span of the section stations in ``params['z']``."""
    params = node.get("params", {}) or {}
    across = level
    if level and params.get("interp") == "shape":
        # ``sdf_ops.loft_shape`` divides twice by how fast the outline moves along Z.
        speed = _loft_speed(node, intervals)
        slant = math.hypot(1.0, speed)
        level *= math.sqrt(1.0 + speed / slant)
        across = level * slant
    boxes = [_infer_outline_bbox(c, intervals, across) for c in node["children"]]
    xlo = min(b[0][0] for b in boxes)
    ylo = min(b[0][1] for b in boxes)
    xhi = max(b[1][0] for b in boxes)
    yhi = max(b[1][1] for b in boxes)
    zis = [_scalar_interval(z, intervals) for z in params["z"]]
    zlo = min(a for a, _ in zis) - level
    zhi = max(b for _, b in zis) + level
    return ((xlo, ylo, zlo), (xhi, yhi, zhi))


def _loft_speed(node: dict[str, Any], intervals: dict[str, Interval]) -> float:
    """Upper bound on ``sdf_ops.loft_shape_speed``, for a loft by shape.

    A curve's sampled outline averages its control points, so it moves no faster.
    """
    children, params = node["children"], node["params"]
    key = "vertices" if children[0]["kind"] == "polygon_2d" else "control_points"
    outlines = [[_vec_intervals(v, 2, intervals) for v in c["params"][key]] for c in children]
    stations = [_scalar_interval(z, intervals) for z in params["z"]]
    speed = 0.0
    for i in range(len(children) - 1):
        steps = (
            math.hypot(*(_abs_max(_interval_binop("-", b, a)) for a, b in zip(v, w, strict=True)))
            for v, w in zip(outlines[i], outlines[i + 1], strict=True)
        )
        rise = _interval_binop("-", stations[i + 1], stations[i])
        speed = max(speed, _over(max(steps), rise[0], "the height between two loft stations"))
    return 3.0 * speed if params.get("smooth") else speed


def _infer_2d_primitive_bbox(node: dict[str, Any], intervals: dict[str, Interval]) -> BBox2:
    """2D AABB for a 2D-primitive node, returned as ``((xlo, ylo), (xhi, yhi))``."""
    kind = node["kind"]
    kw = node.get("params") or {}

    if kind == "polygon_2d":
        verts = kw["vertices"]
        xi = [_scalar_interval(v[0], intervals) for v in verts]
        yi = [_scalar_interval(v[1], intervals) for v in verts]
        return (
            (min(a for a, _ in xi), min(a for a, _ in yi)),
            (max(b for _, b in xi), max(b for _, b in yi)),
        )
    if kind == "circle_2d":
        r = _scalar_abs_max(kw["r"], intervals)
        return ((-r, -r), (r, r))
    if kind == "box_2d":
        bx, by = _vec_abs_max(kw["b"], 2, intervals)
        return ((-bx, -by), (bx, by))
    if kind == "rounded_box_2d":
        bx, by = _vec_abs_max(kw["b"], 2, intervals)
        r = _scalar_abs_max(kw["r"], intervals)
        return ((-bx - r, -by - r), (bx + r, by + r))
    if kind == "segment_2d":
        a_iv = _vec_intervals(kw["a"], 2, intervals)
        b_iv = _vec_intervals(kw["b"], 2, intervals)
        lo = (min(a_iv[0][0], b_iv[0][0]), min(a_iv[1][0], b_iv[1][0]))
        hi = (max(a_iv[0][1], b_iv[0][1]), max(a_iv[1][1], b_iv[1][1]))
        return (lo, hi)
    if kind == "trapezoid_2d":
        r1 = _scalar_abs_max(kw["r1"], intervals)
        r2 = _scalar_abs_max(kw["r2"], intervals)
        he = _scalar_abs_max(kw["he"], intervals)
        r = max(r1, r2)
        return ((-r, -he), (r, he))
    if kind == "uneven_capsule_2d":
        # SDF uses q = [|p_x|, p_y]; caps at (0, 0) radius r1 and (0, h) radius r2.
        r1 = _scalar_abs_max(kw["r1"], intervals)
        r2 = _scalar_abs_max(kw["r2"], intervals)
        h = _scalar_abs_max(kw["h"], intervals)
        x_max = max(r1, r2)
        return ((-x_max, -r1), (x_max, h + r2))
    if kind == "polygon_2d":
        # AABB is just the min/max over the vertices. Each coord may be a
        # scalar/$ref/expr, so take its interval and enclose both endpoints.
        verts = kw["vertices"]
        if not isinstance(verts, (list, tuple)) or len(verts) < 3:
            raise UnsupportedSDFNodeError(f"polygon_2d needs >=3 [x, y] vertices, got {verts!r}")
        xs = [_scalar_interval(v[0], intervals) for v in verts]
        ys = [_scalar_interval(v[1], intervals) for v in verts]
        return (
            (min(lo for lo, _ in xs), min(lo for lo, _ in ys)),
            (max(hi for _, hi in xs), max(hi for _, hi in ys)),
        )
    if kind in ("bezier_2d", "bspline_2d"):
        # Both curves lie inside the convex hull of their control points, so the
        # control-point AABB is a valid (slightly loose) 2D bound.
        cps = kw.get("control_points")
        if not isinstance(cps, (list, tuple)) or len(cps) == 0:
            raise UnsupportedSDFNodeError(
                f"{kind} needs a non-empty 'control_points' list for bbox inference"
            )
        ivs = [_vec_intervals(pt, 2, intervals) for pt in cps]
        xlo = min(iv[0][0] for iv in ivs)
        xhi = max(iv[0][1] for iv in ivs)
        ylo = min(iv[1][0] for iv in ivs)
        yhi = max(iv[1][1] for iv in ivs)
        return ((xlo, ylo), (xhi, yhi))
    raise UnsupportedSDFNodeError(f"Unsupported 2D primitive {kind!r}")


def _infer_sweep_bbox(node: dict[str, Any], intervals: dict[str, Interval], level: float) -> BBox:
    """3D bbox for a ``sweep`` node: the path's control-point hull inflated by
    the profile's in-plane extent. Conservative: the moving frame can orient
    the cross-section any way, so the farthest profile corner is added on every
    axis (the swept curve also lies inside its control-point hull)."""
    params = node.get("params") or {}
    cps = params.get("path")
    if not isinstance(cps, (list, tuple)) or not cps:
        raise UnsupportedSDFNodeError(
            "sweep needs a non-empty 'path' control-point list for bbox inference"
        )
    ivs = [_vec_intervals(pt, 3, intervals) for pt in cps]
    lo = [min(iv[a][0] for iv in ivs) for a in range(3)]
    hi = [max(iv[a][1] for iv in ivs) for a in range(3)]
    (pxlo, pylo), (pxhi, pyhi) = _infer_outline_bbox(node["child"], intervals, level)
    rad = math.hypot(max(abs(pxlo), abs(pxhi)), max(abs(pylo), abs(pyhi)))
    if not params.get("closed") and params.get("path_kind", "bspline") != "bspline":
        # Past the flat end of an open path a point can lie ``level`` along it as well.
        rad = math.hypot(rad, level)
    return (_vec3(lo[a] - rad for a in range(3)), _vec3(hi[a] + rad for a in range(3)))


def _infer_deform_bbox(
    node: dict[str, Any], intervals: dict[str, Interval], level: float, dim: int
) -> BBox:
    """Conservative bbox for ``twist`` / ``bend`` / ``displace`` deforms.

    - ``twist`` rotates the xz plane around the Y axis; rotation preserves
      ``|p_xz|``, so the bent solid lies inside the disk of radius
      ``sqrt(max_x² + max_z²)``. Y is unchanged.
    - ``bend`` rotates the xy plane around the Z axis; symmetric. Z is
      unchanged.
    - ``twist_radial`` / ``twist_linear`` rotate about Z by an interpolated
      angle. Whatever the profile does, every point stays on its own circle
      about Z, so the child's max XY radius is invariant and Z is untouched.
      The bound therefore does not depend on the end angles at all -- which is
      what makes it safe under live pose params, whose values are not known
      when the box is inferred.
    - ``displace`` adds a scalar field, so its solid lies where the child reads
      at most ``sup|field|``.

    The twist/bend bounds are independent of the rate ``k``: they assume
    the worst case where the bend sweeps a full revolution. Use the
    numeric shrinkwrap (``software_defined_matter.bbox``) for a tighter
    box when ``k`` is small.
    """
    deform = node["deform"]
    level = _child_level(node, intervals, level)
    (xlo, ylo, zlo), (xhi, yhi, zhi) = _infer_node_bbox(node["child"], intervals, level, dim)

    if deform == "twist":
        x_max = max(abs(xlo), abs(xhi))
        z_max = max(abs(zlo), abs(zhi))
        r = math.sqrt(x_max * x_max + z_max * z_max)
        return ((-r, ylo, -r), (r, yhi, r))

    if deform == "bend":
        x_max = max(abs(xlo), abs(xhi))
        y_max = max(abs(ylo), abs(yhi))
        r = math.sqrt(x_max * x_max + y_max * y_max)
        return ((-r, -r, zlo), (r, r, zhi))

    if deform in ("twist_radial", "twist_linear"):
        # Rotation about Z: radial extent invariant, z untouched. Conservative
        # square over the child's max XY radius -- the same argument `bend`
        # makes, and equally independent of the angles.
        x_max = max(abs(xlo), abs(xhi))
        y_max = max(abs(ylo), abs(yhi))
        r = math.sqrt(x_max * x_max + y_max * y_max)
        return ((-r, -r, zlo), (r, r, zhi))

    if deform == "taper_linear":
        # XY grows by at most the largest factor anywhere on the ramp; Z is
        # untouched. Bounds, not values, for the same live-drag reason.
        kw = node.get("params") or {}
        f = max(v for key in ("s_0", "s_1") for v in _scalar_interval(kw[key], intervals))
        x_max = max(abs(xlo), abs(xhi)) * f
        y_max = max(abs(ylo), abs(yhi)) * f
        return ((-x_max, -y_max, zlo), (x_max, y_max, zhi))

    if deform == "shear_linear":
        # Material only rises or falls along Z, by an amount between the two
        # end rises; XY is untouched. Bounds, not values: a live dz param
        # must not let the box clip the part mid-drag.
        kw = node.get("params") or {}
        rises = [v for key in ("dz_0", "dz_1") for v in _scalar_interval(kw[key], intervals)]
        return ((xlo, ylo, zlo + min(rises)), (xhi, yhi, zhi + max(rises)))

    if deform == "displace":
        return ((xlo, ylo, zlo), (xhi, yhi, zhi))

    raise UnsupportedSDFNodeError(f"Unknown deform {deform!r}")


def _child_level(node: dict[str, Any], intervals: dict[str, Interval], level: float) -> float:
    """What a deformation's child reads at most where the deformation reads ``level``.

    The deformations named here multiply the child's value by a factor below 1, or
    divide it, so that a stretch of space cannot make it read too much.
    """
    kw = node.get("params") or {}
    if node["deform"] == "taper_linear":
        least = min(_scalar_interval(kw[key], intervals)[0] for key in ("s_0", "s_1"))
        if least <= 0.0:
            raise UnsupportedSDFNodeError("taper_linear factors must stay positive")
        return level / min(least, 1.0)
    if node["deform"] == "shear_linear" and level:
        rise, run = (
            _interval_binop("-", *(_scalar_interval(kw[key], intervals) for key in keys))
            for keys in (("dz_1", "dz_0"), ("u1", "u0"))
        )
        slope = _over(_abs_max(rise), _abs_min(run), "the length of a shear_linear's ramp")
        return level * (slope + math.hypot(slope, 2.0)) / 2.0
    if node["deform"] == "displace":
        field = node.get("field")
        if field is None:
            raise UnsupportedSDFNodeError(
                "deform 'displace' requires a 'field' subtree on the node"
            )
        amplitude = _infer_field_amplitude(field, intervals)
        return level * (1.0 + _dividing_field_rate(field, intervals)) + amplitude
    return level


def _dividing_field_rate(field: Any, intervals: dict[str, Interval]) -> float:
    """The slope bound that ``displace`` divides by, or 0 for a field without one."""
    from software_defined_matter.sdf.lipschitz import UNKNOWN, _field_rate

    rate = _field_rate(field, intervals)
    return 0.0 if rate == UNKNOWN else rate


def _infer_field_amplitude(node: Any, intervals: dict[str, Interval]) -> float:
    """Upper bound on ``|field(p)|`` for the displacement-field DSL.

    Field primitives are sinusoidal and clamped by ``amplitude``; combinators
    are bounded by the triangle inequality.
    """
    if not isinstance(node, dict) or "type" not in node:
        raise UnsupportedSDFNodeError(f"Not a field node: {node!r}")

    node_type = node["type"]
    if node_type == "field":
        kind = node["kind"]
        kw = node.get("params") or {}
        if kind in ("sin_xyz", "radial", "angular"):
            return _scalar_abs_max(kw.get("amplitude", 1.0), intervals)
        raise UnsupportedSDFNodeError(f"Unknown field primitive {kind!r}")

    if node_type == "field_op":
        op = node["op"]
        children = node.get("children", []) or []
        if op == "add":
            return sum(_infer_field_amplitude(c, intervals) for c in children)
        raise UnsupportedSDFNodeError(f"Unknown field_op {op!r}")

    raise UnsupportedSDFNodeError(f"Unknown field node type {node_type!r}")


def _scalar_interval(value: Any, intervals: dict[str, Interval]) -> Interval:
    if isinstance(value, bool):
        return (float(value), float(value))
    if isinstance(value, (int, float)):
        f = float(value)
        return (f, f)
    if isinstance(value, dict):
        if "$ref" in value:
            name = value["$ref"]
            if name not in intervals:
                raise UnboundedParamError(name)
            return intervals[name]
        node_type = value.get("type")
        if node_type == "num":
            f = float(value["value"])
            return (f, f)
        if node_type == "param":
            name = value["name"]
            if name not in intervals:
                raise UnboundedParamError(name)
            return intervals[name]
        if node_type == "unop":
            child = _scalar_interval(value["child"], intervals)
            return _interval_unop(value["op"], child)
        if node_type == "binop":
            lhs = _scalar_interval(value["lhs"], intervals)
            rhs = _scalar_interval(value["rhs"], intervals)
            return _interval_binop(value["op"], lhs, rhs)
        if node_type == "reduce":
            children = [_scalar_interval(c, intervals) for c in value["children"]]
            op = value["op"]
            if op == "sum":
                return (sum(c[0] for c in children), sum(c[1] for c in children))
            if op == "mean":
                n = max(len(children), 1)
                return (sum(c[0] for c in children) / n, sum(c[1] for c in children) / n)
            if op == "min":
                return (min(c[0] for c in children), min(c[1] for c in children))
            if op == "max":
                return (max(c[0] for c in children), max(c[1] for c in children))
            raise UnsupportedExprError(f"Unsupported reduce op {op!r} in interval inference")
    raise UnsupportedExprError(f"Unsupported scalar expression in interval inference: {value!r}")


def _vec_intervals(value: Any, n: int, intervals: dict[str, Interval]) -> IntervalVec:
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise UnsupportedExprError(f"Expected vector length {n}, got {len(value)}")
        return tuple(_scalar_interval(v, intervals) for v in value)
    scalar = _scalar_interval(value, intervals)
    return tuple(scalar for _ in range(n))


def _axis_intervals(
    value: Any, dim: int, intervals: dict[str, Interval], missing: float
) -> IntervalVec:
    """A range per axis. An outline has two axes, and ``missing`` stands for its third."""
    return (*_vec_intervals(value, dim, intervals), (missing, missing))[:3]


def _abs_max(interval: Interval) -> float:
    return max(abs(interval[0]), abs(interval[1]))


def _abs_min(interval: Interval) -> float:
    return max(interval[0], -interval[1], 0.0)


def _over(x: float, least: float, what: str) -> float:
    """``x`` over the least that ``what`` can be, which has to be more than 0."""
    if least <= 0.0:
        raise UnsupportedSDFNodeError(f"{what} can be 0, which leaves the box without a bound")
    return x / least


def _constant_matrix(rows: Any, intervals: dict[str, Interval]) -> list[list[float]] | None:
    """A 3x3 matrix whose entries are each one finite value over ``intervals``, else None."""
    try:
        entries = [[_scalar_interval(v, intervals) for v in row] for row in rows]
    except (BBoxInferenceError, TypeError):  # an entry with no interval, or no rows of entries
        return None
    fixed = all(lo == hi and math.isfinite(lo) for row in entries for lo, hi in row)
    if not fixed or [len(row) for row in entries] != [3, 3, 3]:
        return None
    return [[lo for lo, _hi in row] for row in entries]


def _scalar_abs_max(value: Any, intervals: dict[str, Interval]) -> float:
    return _abs_max(_scalar_interval(value, intervals))


def _vec_abs_max(value: Any, n: int, intervals: dict[str, Interval]) -> tuple[float, ...]:
    return tuple(_abs_max(v) for v in _vec_intervals(value, n, intervals))


def _interval_unop(op: str, child: Interval) -> Interval:
    lo, hi = child
    if op == "neg":
        return (-hi, -lo)
    if op == "abs":
        if lo <= 0.0 <= hi:
            return (0.0, max(abs(lo), abs(hi)))
        return (min(abs(lo), abs(hi)), max(abs(lo), abs(hi)))
    if op == "square":
        if lo <= 0.0 <= hi:
            return (0.0, max(lo * lo, hi * hi))
        return (min(lo * lo, hi * hi), max(lo * lo, hi * hi))
    if op == "sqrt":
        if lo < 0.0:
            raise UnsupportedExprError("sqrt over interval crossing negatives is unsupported")
        return (math.sqrt(lo), math.sqrt(hi))
    if op in ("exp", "log"):  # Each grows wherever it is defined.
        f = math.exp if op == "exp" else math.log
        try:
            return (f(lo), f(hi))
        except (OverflowError, ValueError) as exc:
            raise UnsupportedExprError(f"{op} over [{lo}, {hi}] is unsupported") from exc
    if op in ("sin", "cos"):
        if not hi - lo < 2.0 * math.pi:
            return (-1.0, 1.0)
        f, peak = (math.sin, 0.5 * math.pi) if op == "sin" else (math.cos, 0.0)
        ends = [f(lo), f(hi)]
        if _phase_in_interval(peak, lo, hi):
            ends.append(1.0)
        if _phase_in_interval(peak + math.pi, lo, hi):
            ends.append(-1.0)
        return (min(ends), max(ends))
    raise UnsupportedExprError(f"Unsupported unary op {op!r} in interval inference")


def _interval_binop(op: str, lhs: Interval, rhs: Interval) -> Interval:
    a0, a1 = lhs
    b0, b1 = rhs
    if op == "+":
        return (a0 + b0, a1 + b1)
    if op == "-":
        return (a0 - b1, a1 - b0)
    if op == "*":
        products = (a0 * b0, a0 * b1, a1 * b0, a1 * b1)
        return (min(products), max(products))
    if op == "/":
        if b0 <= 0.0 <= b1:
            raise UnsupportedExprError("Division by interval spanning zero is unsupported")
        quotients = (a0 / b0, a0 / b1, a1 / b0, a1 / b1)
        return (min(quotients), max(quotients))
    if op == "min":
        return (min(a0, b0), min(a1, b1))
    if op == "max":
        return (max(a0, b0), max(a1, b1))
    if op == "pow":
        try:
            return _interval_power(lhs, rhs)
        except OverflowError as exc:
            raise UnsupportedExprError(f"pow over {lhs} and {rhs} is unsupported") from exc
    raise UnsupportedExprError(f"Unsupported binary op {op!r} in interval inference")


def _interval_power(base: Interval, exponent: Interval) -> Interval:
    lo, hi = base
    a, b = exponent
    if a == b and float(a).is_integer():
        if a < 0 and lo <= 0 <= hi:
            raise UnsupportedExprError("Negative power over an interval spanning zero")
        if a == 0:
            return (1.0, 1.0)
        values = [lo**a, hi**a]
        if a > 0 and int(a) % 2 == 0 and lo <= 0 <= hi:
            values.append(0.0)
    elif lo < 0 or (lo == 0 and a <= 0):
        raise UnsupportedExprError("Power requires a nonnegative base and a defined exponent range")
    else:
        values = [x**y for x in base for y in exponent]
    return (min(values), max(values))


def _require_constant(value: Any) -> Any:
    if isinstance(value, (int, float, list, tuple)):
        return value
    raise UnsupportedExprError("Param-dependent rotation is unsupported in MVP bbox inference")


def _bbox_center_half(center: Sequence[float], half: Sequence[float]) -> BBox:
    lo = _vec3(float(center[i] - abs(half[i])) for i in range(3))
    hi = _vec3(float(center[i] + abs(half[i])) for i in range(3))
    return lo, hi


def _inflate_bbox(bbox: BBox, delta: Sequence[float]) -> BBox:
    lo, hi = bbox
    return (
        _vec3(float(lo[i] - abs(delta[i])) for i in range(3)),
        _vec3(float(hi[i] + abs(delta[i])) for i in range(3)),
    )


def _bbox_enclose(boxes: Iterable[BBox]) -> BBox:
    boxes_list = list(boxes)
    lo = _vec3(min(b[0][i] for b in boxes_list) for i in range(3))
    hi = _vec3(max(b[1][i] for b in boxes_list) for i in range(3))
    return (lo, hi)


def _bbox_intersect(boxes: Iterable[BBox]) -> BBox:
    """Tightest AABB containing the geometric intersection of the inputs.

    Per-axis max-of-mins and min-of-maxes. Raises if any axis has min > max
    (the inputs' AABBs do not overlap, so the intersection SDF is empty).
    """
    boxes_list = list(boxes)
    lo = _vec3(max(b[0][i] for b in boxes_list) for i in range(3))
    hi = _vec3(min(b[1][i] for b in boxes_list) for i in range(3))
    if any(lo[i] > hi[i] for i in range(3)):
        raise UnsupportedSDFNodeError(
            "CSG intersect has empty AABB overlap: children do not intersect"
        )
    return (lo, hi)


def _bbox_corners(bbox: BBox) -> list[tuple[float, float, float]]:
    (x0, y0, z0), (x1, y1, z1) = bbox
    return [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]


def _points_to_bbox(points: Iterable[tuple[float, float, float]]) -> BBox:
    pts = list(points)
    lo = _vec3(min(p[i] for p in pts) for i in range(3))
    hi = _vec3(max(p[i] for p in pts) for i in range(3))
    return (lo, hi)


def _phase_in_interval(t: float, lo: float, hi: float) -> bool:
    """True if t + 2πk lies in [lo, hi] for some integer k."""
    two_pi = 2.0 * math.pi
    k = math.ceil((lo - t) / two_pi)
    return t + k * two_pi <= hi


def _cos_range(r: float, alpha: float, lo: float, hi: float) -> Interval:
    """Range of r*cos(φ + alpha) over φ ∈ [lo, hi]."""
    vals = [r * math.cos(lo + alpha), r * math.cos(hi + alpha)]
    if _phase_in_interval(-alpha, lo, hi):
        vals.append(r)
    if _phase_in_interval(math.pi - alpha, lo, hi):
        vals.append(-r)
    return (min(vals), max(vals))


def _interval_rotation_bbox(bbox: BBox, kind: str, a_lo: float, a_hi: float) -> BBox:
    """Envelope of ``bbox`` under a rotation whose QUERY angle spans
    [a_lo, a_hi] (geometry rotates by the negated interval).

    Per corner, the in-plane coordinates trace an arc r*cos(φ+α) /
    r*sin(φ+α); the range over the interval is the endpoint values plus any
    interior extremum. Degenerates to _rotate_bbox for a point interval and
    to the swept disc for a full turn.
    """
    if not a_hi - a_lo < 2.0 * math.pi:  # a full turn or more, unbounded ones included
        return _swept_rotation_bbox(bbox, kind)
    g_lo, g_hi = -float(a_hi), -float(a_lo)
    axis = {"rotate_x": 0, "rotate_y": 1, "rotate_z": 2}[kind]
    ui, vi = {"rotate_x": (1, 2), "rotate_y": (2, 0), "rotate_z": (0, 1)}[kind]
    lo_out = [math.inf] * 3
    hi_out = [-math.inf] * 3
    for corner in _bbox_corners(bbox):
        u0, v0 = corner[ui], corner[vi]
        r = math.hypot(u0, v0)
        alpha = math.atan2(v0, u0)
        u_min, u_max = _cos_range(r, alpha, g_lo, g_hi)
        # sin(φ + α) = cos(φ + α − π/2)
        v_min, v_max = _cos_range(r, alpha - 0.5 * math.pi, g_lo, g_hi)
        lo_out[ui] = min(lo_out[ui], u_min)
        hi_out[ui] = max(hi_out[ui], u_max)
        lo_out[vi] = min(lo_out[vi], v_min)
        hi_out[vi] = max(hi_out[vi], v_max)
        lo_out[axis] = min(lo_out[axis], corner[axis])
        hi_out[axis] = max(hi_out[axis], corner[axis])
    return (_vec3(lo_out), _vec3(hi_out))


def _swept_rotation_bbox(bbox: BBox, kind: str) -> BBox:
    """Envelope of ``bbox`` under an UNKNOWN rotation about a principal axis.

    The rotated solid stays inside the cylinder of radius R about the axis
    (R = farthest corner distance from the axis), with the axis extent
    unchanged. Exact in the limit of a full revolution; conservative for
    any actual angle interval.
    """
    axis = {"rotate_x": 0, "rotate_y": 1, "rotate_z": 2}[kind]
    lo, hi = bbox
    plane = [i for i in range(3) if i != axis]
    radius = 0.0
    for corner in _bbox_corners(bbox):
        radius = max(radius, math.hypot(corner[plane[0]], corner[plane[1]]))
    out_lo = [0.0, 0.0, 0.0]
    out_hi = [0.0, 0.0, 0.0]
    out_lo[axis], out_hi[axis] = lo[axis], hi[axis]
    for i in plane:
        out_lo[i], out_hi[i] = -radius, radius
    return (_vec3(out_lo), _vec3(out_hi))


def _rotate_bbox(bbox: BBox, kind: str, angle: float) -> BBox:
    # ``angle`` turns the query point, so the solid turns by ``-angle``.
    c = math.cos(float(angle))
    s = -math.sin(float(angle))
    if kind == "rotate_x":
        mat = ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    elif kind == "rotate_y":
        mat = ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    else:
        mat = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    return _map_bbox(bbox, mat)


def _map_bbox(bbox: BBox, m: Sequence[Sequence[float]]) -> BBox:
    """Box of the points ``m @ x`` for ``x`` in ``bbox``.

    The coordinates of ``x`` vary independently over a box, so each output
    coordinate ranges over the sum of its terms' ranges. A corner attains it.
    """
    lo, hi = bbox
    terms = [
        # A zero entry adds nothing, even over an infinite side, where 0 * inf is NaN.
        [sorted((a * lo[j], a * hi[j])) if a else [0.0, 0.0] for j, a in enumerate(row)]
        for row in m
    ]
    return (
        _vec3(x[0] + y[0] + z[0] for x, y, z in terms),
        _vec3(x[1] + y[1] + z[1] for x, y, z in terms),
    )


def _inverse_matrix(m: Sequence[Sequence[float]]) -> list[list[float]]:
    """Inverse of a 3x3 matrix, by cofactors in exact rational arithmetic.

    In floating point the determinant of a singular matrix can round to a small
    nonzero number, which would give its unbounded solid a finite box.
    """
    (a, b, c), (d, e, f), (g, h, i) = ([Fraction(v) for v in row] for row in m)
    adjugate = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ]
    det = a * adjugate[0][0] + b * adjugate[1][0] + c * adjugate[2][0]
    if det == 0:
        raise UnsupportedSDFNodeError("Singular rotate_matrix; unsupported for bbox inference")
    return [[float(v / det) for v in row] for row in adjugate]


def _mirror_bbox(bbox: BBox, n: Sequence[float], o: Sequence[float]) -> BBox:
    """AABB of a child unioned with its reflection across the plane ``(o, n)``.

    ``mirror`` returns ``min(child(p), child(reflect(p)))``, so the solid is the
    child together with its mirror image. Reflect the child AABB's eight corners
    across the plane and hull them with the original eight (16 points):
    conservative for any child, since the solid is contained in
    ``child_bbox ∪ reflect(child_bbox)``. ``n`` is normalised here to match the
    runtime (:func:`transforms.reflect_plane`), so a non-unit normal is handled.
    """
    if len(n) != 3 or len(o) != 3:
        raise UnsupportedExprError("mirror expects constant 3-vectors n and o")
    try:
        # A per-element $ref (e.g. o=[ref("ox"), 0, 0]) survives _require_constant
        # as a list, so re-check here: non-numeric elements fall back to the
        # numeric bbox tightener rather than crashing.
        nx, ny, nz = (float(c) for c in n)
        ox, oy, oz = (float(c) for c in o)
    except (TypeError, ValueError):
        raise UnsupportedExprError(
            "mirror bbox inference requires numeric-constant n and o"
        ) from None
    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
    if mag == 0.0:
        raise UnsupportedExprError("mirror normal must be non-zero")
    nx, ny, nz = nx / mag, ny / mag, nz / mag  # unit normal (match runtime)
    pts = list(_bbox_corners(bbox))
    for x, y, z in list(pts):
        d = (x - ox) * nx + (y - oy) * ny + (z - oz) * nz
        pts.append((x - 2.0 * d * nx, y - 2.0 * d * ny, z - 2.0 * d * nz))
    return _points_to_bbox(pts)


__all__ = [
    "BBOX_BASIS_KEY",
    "BBox",
    "BBoxInferenceError",
    "BBoxSource",
    "BBoxStatus",
    "UnboundedParamError",
    "UnsupportedExprError",
    "UnsupportedSDFNodeError",
    "bbox_basis",
    "infer_material_bbox",
    "infer_sdf_bbox",
    "pad_bbox",
    "stored_bbox",
    "stored_bbox_status",
]
