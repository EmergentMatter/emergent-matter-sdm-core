"""No shape reaches past its box: every kind of the vocabulary, at many sizes, bare and rounded.

A box says where a field reads at most 0. Under a ``round`` it has to say where the
child reads at most ``r``, and so it does under a shell, a blend and a displacement.
A field that rises slower than the distance reads ``r`` further out than ``r``, so
each kind is asked both ways.

Every number of a case ranges over 0.7 to 1.4 of its value. A box over the ranges
has to hold the solid at each size, and a box at one size the solid at that one.
"""

from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from software_defined_matter import (
    MaterialRegion,
    Param,
    Part,
    field_op,
    field_primitive,
    make_param_ref,
    sdf_2d_to_3d,
    sdf_deform,
    sdf_loft,
    sdf_modifier,
    sdf_op,
    sdf_primitive,
    sdf_sweep,
    sdf_transform,
    wire,
)
from software_defined_matter.sdf.bbox import infer_sdf_bbox
from software_defined_matter.sdf.compile import make_sdf_closure
from tests.conftest import PRIMITIVES, PRIMITIVES_2D

#: A solid may lie past its box by this share of the box's longest side. It is far
#: below what a missing rule leaves out, and far above float32 rounding.
CLEAR = 0.01
#: Points per call of a field, always as many, so that it compiles once.
BATCH = 4096
#: Slots that take no live value: signs, counts, and maps whose box needs constants.
FIXED = {"handedness", "chunk_size", "R", "n", "o"}
#: Kinds without an end, which have no box.
ENDLESS = {("primitive", "plane"), ("transform", "repeat_inf")}

# ===========================================================================
# One case per kind
# ===========================================================================


def _at(child, *t):
    return sdf_transform("translate", child, t=list(t))


BALL = sdf_primitive("sphere", r=3.0)
BLOCK = sdf_primitive("box", b=[4.0, 2.0, 1.0])
DISC = sdf_primitive("circle_2d", r=2.0)
SLAB = sdf_primitive("box_2d", b=[3.0, 1.0])
#: Its corners read far less than the distance, so what a blend takes off reaches far.
PRISM = sdf_primitive("tri_prism", h=[5.0, 2.0])
WAVES = field_op(
    "add",
    [
        field_primitive("sin_xyz", freq=[0.1, 0.1, 0.2], amplitude=0.4, phase=[1.0, 1.2, 1.4]),
        field_primitive("radial", freq=0.05, amplitude=0.6, phase=3.0),
    ],
)
PATH = [[0.0, 0.0, 0.0], [3.0, 5.0, 2.0], [6.0, -5.0, 4.0], [9.0, 0.0, 8.0]]
TURN = [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]]


def _kite(size, x):
    corners = [[-2.0, 0.0], [0.0, -0.6], [3.0, 0.0], [0.0, 0.8]]
    return sdf_primitive("polygon_2d", vertices=[[size * a + x, size * b] for a, b in corners])


OUTLINE_MAPS = sdf_transform("repeat_finite", DISC, c=5.0, l=[1.0, 0.0])
OUTLINE_MAPS = sdf_transform("scale_axis", OUTLINE_MAPS, s=[0.5, 2.0])
OUTLINE_MAPS = sdf_transform("mirror", OUTLINE_MAPS, n=[1.0, 1.0], o=[0.0, 0.5])

# fmt: off
CASES = {
    **{name: sdf_primitive(name, **kwargs) for name, (kwargs, _) in PRIMITIVES.items()},
    **{f"extrusion-{name}": sdf_2d_to_3d("extrusion", sdf_primitive(name, **kwargs), h=2.0)
       for name, (kwargs, _) in PRIMITIVES_2D.items()},
    "revolution":          sdf_2d_to_3d("revolution", _kite(1.0, 0.0), offset=5.0),
    "helix-steep":         sdf_primitive("helix", major_r=5.0, pitch=30.0, r=2.0, n_turns=0.3),
    "union":               sdf_op("union", [BALL, _at(BLOCK, 4.0, 0.0, 0.0)]),
    "subtract":            sdf_op("subtract", [BLOCK, BALL]),
    "intersect":           sdf_op("intersect", [BLOCK, _at(BALL, 2.0, 0.0, 0.0)]),
    "smooth_union":        sdf_op("smooth_union", [PRISM, PRISM], k=4.0),
    "smooth_union-five":   sdf_op("smooth_union", [BALL] * 5, k=4.0),
    "smooth_union-chain":  sdf_op("smooth_union", [sdf_op("smooth_union", [BALL] * 3, k=2.0), BALL],
                                  k=4.0),
    "smooth_subtract":     sdf_op("smooth_subtract", [BLOCK, _at(BALL, 4.0, 0.0, 0.0)], k=1.0),
    "smooth_intersect":    sdf_op("smooth_intersect", [BLOCK, BALL], k=1.0),
    "softmin_many":        sdf_op("softmin_many", [PRISM] * 5, k=0.5),
    "softmin_chunked":     sdf_op("softmin_chunked", [BALL] * 5, k=0.5, chunk_size=2),
    "translate":           _at(BLOCK, 10.0, -6.0, 3.0),
    "scale":               sdf_transform("scale", _at(BALL, 10.0, 0.0, 0.0), s=0.5),
    "scale_axis":          sdf_transform("scale_axis", _at(BALL, 5.0, 0.0, 0.0), s=[2.0, 1.0, 0.4]),
    "rotate_x":            sdf_transform("rotate_x", _at(BLOCK, 0.0, 5.0, 0.0), angle=0.6),
    "rotate_y":            sdf_transform("rotate_y", _at(BLOCK, 5.0, 0.0, 0.0), angle=2.0),
    "rotate_z":            sdf_transform("rotate_z", _at(BLOCK, 5.0, 0.0, 0.0), angle=-0.6),
    "rotate_matrix":       sdf_transform("rotate_matrix", _at(BLOCK, 2.0, 0.0, 0.0), R=TURN),
    "canonical_sector_fold": sdf_transform("canonical_sector_fold", _at(BALL, 9.0, 0.0, 0.0),
                                           n_sectors=5.0),
    "mirror":              sdf_transform("mirror", _at(BLOCK, 7.0, 1.0, 0.0),
                                         n=[1.0, 2.0, 0.5], o=[1.0, 0.0, 0.0]),
    "repeat_finite":       sdf_transform("repeat_finite", sdf_primitive("sphere", r=1.0),
                                         c=4.0, l=[2.0, 1.0, 0.0]),
    "round":               sdf_modifier("round", PRISM, r=1.0),
    "round-inwards":       sdf_modifier("round", BLOCK, r=-0.4),
    "onion":               sdf_modifier("onion", BALL, thickness=0.8),
    "elongate":            sdf_modifier("elongate", BALL, h=[2.0, 1.0, 0.0]),
    "twist":               sdf_deform("twist", _at(BLOCK, 3.0, 0.0, 0.0), k=0.4),
    "bend":                sdf_deform("bend", BLOCK, k=0.2),
    "twist_radial":        sdf_deform("twist_radial", _at(BLOCK, 8.0, 0.0, 0.0), r0=4.0, r1=12.0,
                                      angle_inner=0.0, angle_outer=0.7),
    "twist_linear":        sdf_deform("twist_linear", BLOCK, u0=-4.0, u1=4.0,
                                      angle_0=0.0, angle_1=0.7),
    "taper_linear":        sdf_deform("taper_linear", BLOCK, z0=-1.0, z1=1.0, s_0=0.4, s_1=1.5),
    "taper_linear-wider":  sdf_deform("taper_linear", BLOCK, z0=-1.0, z1=1.0, s_0=2.0, s_1=3.0),
    "shear_linear":        sdf_deform("shear_linear", BALL, u0=-1.0, u1=1.0, dz_0=-3.0, dz_1=4.0),
    "shear_linear-back":   sdf_deform("shear_linear", BALL, u0=1.0, u1=-1.0, dz_0=4.0, dz_1=-3.0),
    "displace":            sdf_deform("displace", PRISM, field=WAVES),
    "displace-angular":    sdf_deform("displace", BALL,
                                      field=field_primitive("angular", freq=3.0, amplitude=0.5)),
    "sweep":               sdf_sweep(SLAB, PATH, path_kind="polyline"),
    "sweep-bspline":       sdf_sweep(DISC, PATH),
    "loft":                sdf_loft([DISC, SLAB, DISC], [-3.0, 0.0, 4.0]),
    "loft-shape":          sdf_loft([_kite(1.0, 0.0), _kite(2.0, 3.0)], [0.0, 4.0], interp="shape"),
    "loft-shape-smooth":   sdf_loft([_kite(1.0, 0.0), _kite(1.5, 0.0), _kite(1.0, 0.0)],
                                    [-4.0, 0.0, 4.0], interp="shape", smooth=True),
    # An outline takes the operations of a solid, on two axes.
    "outline-union":       sdf_2d_to_3d("extrusion", sdf_op("union", [
                               DISC, sdf_transform("translate", SLAB, t=[4.0, 1.0])]), h=2.0),
    "outline-blend":       sdf_2d_to_3d("extrusion", sdf_op("smooth_union", [
                               sdf_modifier("onion", DISC, thickness=0.5), SLAB], k=2.0), h=2.0),
    "outline-maps":        sdf_2d_to_3d("revolution", OUTLINE_MAPS, offset=20.0),
    "outline-elongated":   sdf_sweep(sdf_modifier("elongate", DISC, h=[1.0, 0.0]), PATH),
}
# fmt: on


def _kinds(tree):
    """Every (node type, name) in ``tree``."""
    if isinstance(tree, list):
        return {k for item in tree for k in _kinds(item)}
    if not isinstance(tree, dict):
        return set()
    key = {"primitive": "kind", "field": "kind", "2d_to_3d": "method", "field_op": "op"}
    node_type = tree.get("type")
    found = (
        {(node_type, tree.get(key.get(node_type, node_type), node_type))} if node_type else set()
    )
    return found.union(*(_kinds(v) for v in tree.values()))


def test_every_kind_has_a_case():
    vocabulary = {
        (node_type, name) for node_type, names in wire.NODE_REGISTRIES.items() for name in names
    }
    vocabulary |= {("sweep", "sweep"), ("loft", "loft")}
    vocabulary |= {("field", name) for name in wire.FIELD_PRIMITIVES}
    vocabulary |= {("field_op", name) for name in wire.FIELD_OPS}
    assert not vocabulary - ENDLESS - _kinds(list(CASES.values()))


# ===========================================================================
# The check
# ===========================================================================


def _ranged(tree):
    """``tree`` with each of its numbers a free parameter over 0.7 to 1.4 of its value."""
    params = {}

    def walk(node, key=None):
        if isinstance(node, dict):
            if node.get("kind") == "raster_field":  # samples take no live value
                return node
            return {k: walk(v, k) for k, v in node.items()}
        if isinstance(node, list):
            return node if key in FIXED else [walk(v, key) for v in node]
        if key in FIXED or isinstance(node, bool) or not isinstance(node, (int, float)):
            return node
        name = f"p{len(params)}"
        bounds = tuple(sorted((0.7 * node, 1.4 * node))) if node else (-0.3, 0.3)
        params[name] = Param(name, float(node), free=True, bounds=bounds)
        return make_param_ref(name)

    return walk(tree), params


def _sizes(params):
    """Every parameter at its lower end, every one at its upper end, and both by turns."""
    lower, upper = np.array([p.bounds for p in params.values()]).reshape(-1, 2).T
    odd = np.arange(len(params)) % 2 == 1
    return [lower, upper, np.where(odd, upper, lower), np.where(odd, lower, upper)]


def _in_batches(field):
    compiled = jax.jit(field)

    def ask(points, values):
        filled = np.zeros((math.ceil(len(points) / BATCH) * BATCH, 3))
        filled[: len(points)] = points
        answers = [np.asarray(compiled(b, values)) for b in filled.reshape(-1, BATCH, 3)]
        return np.concatenate(answers)[: len(points)]

    return ask


def _material_past(ask, values, box):
    """A point of the solid past ``box``, or None. The room around it is halved where the
    field says that the surface may be."""
    lo, hi = np.array(box, float)
    size = float((hi - lo).max())
    lo, hi = lo - CLEAR * size, hi + CLEAR * size
    cell = size / 8.0
    count = np.ceil((hi - lo + size) / cell).astype(int)
    middles = lo - size / 2.0 + (np.indices(count).reshape(3, -1).T + 0.5) * cell
    steps = np.array(list(itertools.product((-0.25, 0.25), repeat=3)))
    while len(middles):
        read = ask(middles, values)
        past = ((middles < lo) | (middles > hi)).any(axis=1) & (read <= 0.0)
        if past.any():
            return middles[past][0]
        reach = 0.5 * math.sqrt(3.0) * cell
        if reach < CLEAR * size / 2.0:
            break
        leaves = ((middles - cell / 2.0 < lo) | (middles + cell / 2.0 > hi)).any(axis=1)
        middles = (middles[leaves & (read <= reach)][:, None] + steps * cell).reshape(-1, 3)
        cell /= 2.0
    return None


@pytest.mark.parametrize("rounded", [False, True], ids=["bare", "rounded"])
@pytest.mark.parametrize("name", CASES)
def test_no_material_lies_past_the_box(name, rounded):
    tree, params = _ranged(sdf_modifier("round", CASES[name], r=1.0) if rounded else CASES[name])
    part = Part(name="p", params=params, materials=[MaterialRegion(1, "m", tree)])
    ask = _in_batches(make_sdf_closure(tree, part))
    over_ranges = infer_sdf_bbox(tree, part)
    for values in _sizes(params):
        part.update_from_vector(values.tolist())
        for box in (over_ranges, infer_sdf_bbox(tree, part, mode="values")):
            assert _material_past(ask, jnp.asarray(values), box) is None
