"""On a face, a field has the slope it has just off that face.

A distance climbs at 1 per unit of travel straight through its surface, so
nothing special happens at zero. Autodiff can still get the slope wrong exactly
there: ``min(d, 0)`` is a tie and gives half, ``sign * sqrt(squared distance)``
gives 0, and rounding turns the direction of a nearly zero offset into noise.
Part dimensions and grids are round numbers, so points do land on faces.

The slope is checked in space and in every parameter of the shape. Edges and
corners have no single slope and are left out: a point counts only when the
slopes at several points around it agree.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from software_defined_matter.sdf import sdf_ops, sdf_shapes
from tests.conftest import PRIMITIVES, PRIMITIVES_2D

# Points this far from the face stand for "just off it". Far above float32 rounding
# at these sizes (1e-6), far below any feature of the shapes.
STEP = 2e-3

# Slopes around a point that differ by more than this put it on an edge. Curvature
# alone changes them by STEP / radius, at most 0.01 here.
SMOOTH_TOL = 0.03

# Allowed difference between the slope on the face and the mean slope around it.
SLOPE_TOL = 0.04

N_SAMPLES = 20_000
N_POINTS = 1_500
N_AROUND = 8

# ``segment_2d`` is a curve with no inside. ``raster_field`` is sampled data whose
# slope is that of its cells.
NOT_JUDGED = {"segment_2d", "raster_field"}

ALL = {
    **{name: (kwargs, half, 3) for name, (kwargs, half) in PRIMITIVES.items()},
    **{name: (kwargs, half, 2) for name, (kwargs, half) in PRIMITIVES_2D.items()},
}


def _slopes_on_and_around(field, params, half, dim):
    """Slopes of ``field(p, params)`` on its faces, and the mean slope around each point.

    Half the points are the samples nearest the surface on a round-number grid, so flat
    faces are hit exactly. The rest are projected onto the surface.
    """
    rng = np.random.default_rng(0)

    @jax.jit
    def value_and_slopes(p):
        d, (in_space, in_params) = jax.vmap(
            jax.value_and_grad(field, argnums=(0, 1)), in_axes=(0, None)
        )(p, params)
        flat = [jnp.reshape(g, (p.shape[0], -1)) for g in jax.tree.leaves(in_params)]
        return d, in_space, jnp.concatenate([in_space, *flat], axis=-1)

    value = jax.jit(jax.vmap(field, in_axes=(0, None)))

    def nearest(p):
        return p[jnp.argsort(jnp.abs(value(p, params)))[: N_POINTS // 2]]

    cloud = jnp.asarray(rng.uniform(-half, half, size=(N_SAMPLES, dim)), dtype=jnp.float32)
    projected = nearest(cloud)
    for _ in range(12):
        d, g, _ = value_and_slopes(projected)
        sq_norm = jnp.sum(g * g, axis=-1)
        step = jnp.where(sq_norm > 1e-6, d / jnp.where(sq_norm > 1e-6, sq_norm, 1.0), 0.0)
        projected = projected - step[:, None] * g
    p = jnp.concatenate([nearest(jnp.round(cloud * 4.0) / 4.0), projected])

    d, _, on = value_and_slopes(p)
    offsets = rng.normal(size=(N_AROUND, dim))
    offsets *= STEP / np.linalg.norm(offsets, axis=1, keepdims=True)
    offsets = jnp.asarray(np.concatenate([offsets, -offsets]), dtype=jnp.float32)
    around = np.stack([np.asarray(value_and_slopes(p + o)[2]) for o in offsets])
    on, mean = np.asarray(on), around.mean(axis=0)
    scale = 1.0 + np.abs(mean)
    smooth = (np.abs(around - mean) < SMOOTH_TOL * scale).all(axis=(0, 2))
    at_surface = np.abs(np.asarray(d)) < 1e-4
    keep = smooth & at_surface
    return np.asarray(p)[keep], on[keep], mean[keep]


def _assert_slopes_match(field, params, half, dim):
    p, on, around = _slopes_on_and_around(field, params, half, dim)
    assert len(p) > 100, "too few points on faces to judge"
    # A not-finite slope compares as wrong, never as right.
    wrong = ~(np.abs(on - around) < SLOPE_TOL * (1.0 + np.abs(around))).all(axis=1)
    if wrong.any():
        i = int(np.argmax(wrong))
        pytest.fail(
            f"{wrong.sum()} of {len(p)} points on faces have the wrong slope. At {p[i]}: "
            f"{on[i]} on the face, {around[i]} around it"
        )


@pytest.mark.parametrize("name", sorted(set(ALL) - NOT_JUDGED))
def test_a_primitive_has_its_full_slope_on_its_faces(name):
    kwargs, half, dim = ALL[name]
    counts = {k: v for k, v in kwargs.items() if k == "n_periods"}
    params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in kwargs.items() if k not in counts}
    shape = getattr(sdf_shapes, name)
    _assert_slopes_match(lambda p, q: shape(p[None], **q, **counts)[0], params, half, dim)


def _square(p, params):
    return sdf_shapes.box_2d(p, params["b"])


def _triangle(p, params):
    return sdf_shapes.polygon_2d(p, params["v"])


SQUARE = {"b": [2.0, 1.5]}
TRIANGLE = {"v": [[-2.0, -1.0], [2.0, -1.5], [0.5, 2.0]]}
STATIONS = jnp.asarray([-3.0, 0.5, 3.0])
BENT_PATH = [[0.0, 0.0, -4.0], [0.0, 0.0, 0.0], [3.0, 0.0, 3.0]]

OPS = {
    "extrusion_of_square": (
        lambda p, q: sdf_ops.extrusion(lambda u: _square(u, q), p, q["h"]),
        {**SQUARE, "h": 2.5},
    ),
    "extrusion_of_triangle": (
        lambda p, q: sdf_ops.extrusion(lambda u: _triangle(u, q), p, q["h"]),
        {**TRIANGLE, "h": 2.5},
    ),
    "revolution_of_square": (
        lambda p, q: sdf_ops.revolution(lambda u: _square(u, q), p, q["offset"]),
        {**SQUARE, "offset": 2.5},
    ),
    "elongated_box": (
        lambda p, q: sdf_ops.op_elongate(lambda u: sdf_shapes.box(u, q["b"]), p, q["h"]),
        {"b": [1.0, 1.5, 2.0], "h": [1.0, 0.5, 2.0]},
    ),
    "loft_of_fields": (
        lambda p, q: sdf_ops.loft(
            [lambda u, k=k: sdf_shapes.box_2d(u, q["b"][k]) for k in range(3)], STATIONS, p
        ),
        {"b": [[2.0, 1.5], [1.5, 1.5], [2.0, 2.0]]},
    ),
    "loft_of_outlines": (
        lambda p, q: sdf_ops.loft_shape([q["v"], 1.2 * q["v"], 0.9 * q["v"]], STATIONS, p),
        TRIANGLE,
    ),
    "straight_sweep": (
        lambda p, q: sdf_ops.sweep(lambda u: _square(u, q), q["path"], p),
        {**SQUARE, "path": [[0.0, 0.0, -3.0], [0.0, 0.0, 3.0]]},
    ),
    "bent_sweep": (
        lambda p, q: sdf_ops.sweep(lambda u: _triangle(u, q), q["path"], p),
        {"v": [[-0.8, -0.5], [0.8, -0.5], [0.0, 1.0]], "path": BENT_PATH},
    ),
}


@pytest.mark.parametrize("name", OPS)
def test_a_solid_built_from_a_profile_has_its_full_slope_on_its_faces(name):
    op, params = OPS[name]
    params = jax.tree.map(
        lambda v: jnp.asarray(v, dtype=jnp.float32), params, is_leaf=lambda v: isinstance(v, list)
    )
    _assert_slopes_match(lambda p, q: op(p[None], q)[0], params, 5.0, 3)


# --- Known answers at round-number points ------------------------------------

# (shape, parameters, point on a face, parameter, slope in space, slope in the parameter)
KNOWN = {
    "box": ("box", {"b": [5.0, 5.0, 2.0]}, [1.0, 0.5, 2.0], "b", [0, 0, 1], [0, 0, -1]),
    "cylinder_cap": (
        "capped_cylinder", {"h": 2.0, "r": 5.0}, [1.0, 0.5, 2.0], "h", [0, 0, 1], -1,
    ),
    "cylinder_side": (
        "capped_cylinder", {"h": 5.0, "r": 2.0}, [0.0, 2.0, 0.5], "r", [0, 1, 0], -1,
    ),
    "square": ("box_2d", {"b": [2.0, 1.0]}, [0.5, -1.0], "b", [0, -1], [0, -1]),
    "hexagon_side": ("hex_prism", {"h": [3.0, 4.0]}, [0.5, 3.0, 1.0], "h", [0, 1, 0], [-1, 0]),
    "cone_base": ("cone", {"c": [0.6, 0.8], "h": 4.0}, [1.0, 0.5, -4.0], "h", [0, 0, -1], -1),
    "tapered_cap": (
        "capped_cone", {"h": 3.0, "r1": 4.0, "r2": 2.0}, [1.0, 0.0, 3.0], "h", [0, 0, 1], -1,
    ),
    "sharp_round_box": (
        "round_box", {"b": [2.0, 2.0, 2.0], "r": 0.0}, [2.0, 0.5, 0.0], "b", [1, 0, 0], [-1, 0, 0],
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", KNOWN)
def test_the_slope_on_a_flat_face_is_exactly_one(case):
    name, kwargs, point, param, in_space, in_param = KNOWN[case]
    shape = getattr(sdf_shapes, name)
    kwargs = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in kwargs.items()}
    p = jnp.asarray(point, dtype=jnp.float32)
    value, (g_p, g_k) = jax.value_and_grad(lambda p, k: shape(p[None], **k)[0], argnums=(0, 1))(
        p, kwargs
    )
    assert float(value) == 0.0
    np.testing.assert_allclose(g_p, in_space, atol=1e-6)
    np.testing.assert_allclose(g_k[param], in_param, atol=1e-6)


# --- Outlines ----------------------------------------------------------------

L_SHAPE = [[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [1.0, 1.0], [1.0, 3.0], [0.0, 3.0]]
CROSSED = [[-2.0, -1.0], [2.0, 1.0], [2.0, -1.0], [-2.0, 1.0]]


def _slope_of_polygon(p, vertices):
    v = jnp.asarray(vertices, dtype=jnp.float32)
    return jax.grad(lambda p: sdf_shapes.polygon_2d(p[None], v)[0])(jnp.asarray(p))


@pytest.mark.parametrize("closed", [False, True], ids=["open", "first_vertex_repeated"])
@pytest.mark.parametrize("step", [1, -1], ids=["counterclockwise", "clockwise"])
def test_the_slope_on_an_outline_points_out_whichever_way_it_is_listed(step, closed):
    vertices = L_SHAPE[::step]
    vertices = vertices + vertices[:1] if closed else vertices
    outward = {
        (1.5, 0.0): [0, -1],
        (3.0, 0.5): [1, 0],
        (2.0, 1.0): [0, 1],
        (1.0, 2.0): [1, 0],
        (0.5, 3.0): [0, 1],
        (0.0, 1.0): [-1, 0],
    }
    for point, normal in outward.items():
        np.testing.assert_allclose(_slope_of_polygon(point, vertices), normal, atol=1e-6)


@pytest.mark.parametrize("step", [1, -1], ids=["counterclockwise", "clockwise"])
def test_the_slope_beside_an_upright_side_is_right_level_with_its_ends(step):
    beside = {
        (-1e-4, 0.0): [-1, 0],
        (-1e-4, 3.0): [-1, 0],
        (3.0001, 0.0): [1, 0],
        (3.0001, 1.0): [1, 0],
        (1.0001, 3.0): [1, 0],
        (0.9999, 1.0): [1, 0],
    }
    for point, normal in beside.items():
        slope = _slope_of_polygon(point, L_SHAPE[::step])
        np.testing.assert_allclose(slope, normal, atol=1e-3)


def test_both_halves_of_an_outline_that_crosses_itself_have_slopes_that_point_out():
    # Each half is inside by the even-odd rule, though one is listed clockwise.
    np.testing.assert_allclose(_slope_of_polygon([2.0, 0.25], CROSSED), [1, 0], atol=1e-6)
    np.testing.assert_allclose(_slope_of_polygon([-2.0, 0.25], CROSSED), [-1, 0], atol=1e-6)


def test_a_curved_outline_has_a_slope_at_its_own_control_points():
    kwargs, _ = PRIMITIVES_2D["bezier_2d"]
    points = jnp.asarray(kwargs["control_points"], dtype=jnp.float32)
    anchors = points[::3]
    slopes = jax.vmap(jax.grad(lambda p: sdf_shapes.bezier_2d(p[None], points)[0]))(anchors)
    # The outline is close to a circle about the origin, so out is along the anchor.
    np.testing.assert_allclose(slopes, anchors / 2.0, atol=0.06)


def test_a_loft_keeps_its_slopes_under_jit():
    sections = [jnp.asarray(b) for b in ([20.0, 12.0], [15.0, 12.0], [18.0, 12.0])]
    profiles = [lambda u, b=b: sdf_shapes.box_2d(u, b) for b in sections]
    stations = jnp.asarray([-30.0, 5.0, 30.0])
    slope = jax.vmap(jax.grad(lambda p: sdf_ops.loft(profiles, stations, p[None])[0]))
    corner = np.array([14.0, 11.0, 29.0])
    p = jnp.asarray(np.random.default_rng(0).uniform(-corner, corner, (1000, 3)), jnp.float32)
    with jax.disable_jit():
        expected = slope(p)
    np.testing.assert_allclose(jax.jit(slope)(p), expected, atol=1e-4)


def test_a_sweep_cap_has_its_outward_slope_where_rounding_puts_a_point_past_it():
    end = np.array([1.0, 2.0, 3.0])
    outward = end / np.linalg.norm(end)
    across = np.random.default_rng(0).uniform(-0.3, 0.3, (200, 3))
    p = jnp.asarray(end + across - (across @ outward)[:, None] * outward, jnp.float32)
    path = jnp.asarray(np.stack([0.0 * end, end]), jnp.float32)

    def field(p):
        return sdf_ops.sweep(lambda u: sdf_shapes.circle_2d(u, 1.0), path, p[None])[0]

    slopes = jax.vmap(jax.grad(field))(p)
    np.testing.assert_allclose(slopes, np.tile(outward, (200, 1)), atol=1e-3)


def test_a_loft_keeps_its_slopes_under_jit_right_on_its_faces():
    """Rounding decides there whether a point is outside, and may do so twice."""

    def field(p, s):
        profiles = [
            lambda u, b=b: sdf_shapes.box_2d(u, jnp.stack([b[0] * s[0], b[1] * s[1]]))
            for b in ((0.6, 0.9), (1.5, 1.4))
        ]
        return sdf_ops.loft(profiles, jnp.asarray([-1.0, 1.0]), p[None])[0]

    slope = jax.vmap(jax.grad(field, (0, 1)), (0, None))
    s, corner = jnp.ones(2, jnp.float32), np.array([2.0, 1.8, 1.3])
    p = jnp.asarray(np.random.default_rng(0).uniform(-corner, corner, (2000, 3)), jnp.float32)
    d, g = jax.vmap(field, (0, None))(p, s), slope(p, s)[0]
    p = p - (d / jnp.maximum(jnp.sum(g**2, axis=1), 1e-6))[:, None] * g
    with jax.disable_jit():
        expected = slope(p, s)
    for got, want in zip(jax.jit(slope)(p, s), expected, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-3)


def test_the_flat_side_of_a_lofted_outline_has_its_outward_slope_under_jit():
    # Compiled code may round a corner in two ways, and both ends of the side have to agree.
    outline = jnp.asarray([[0.0, 0.0], [3.0, 0.0], [3.0, 2.5], [0.0, 2.5]])
    stations = jnp.asarray([-2.0, 2.0])
    slope = jax.grad(lambda p: sdf_ops.loft_shape([outline, outline], stations, p[None])[0])
    x, z = np.random.default_rng(0).uniform([[0.1], [-1.9]], [[2.9], [1.9]], (2, 4000))
    p = jnp.asarray(np.stack([x, np.full(4000, 2.5), z], axis=1), dtype=jnp.float32)
    slopes = jax.jit(jax.vmap(slope))(p)
    np.testing.assert_allclose(slopes, np.tile([0.0, 1.0, 0.0], (4000, 1)), atol=1e-6)
