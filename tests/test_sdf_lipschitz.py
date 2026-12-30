"""``infer_sdf_max_rate`` must return a genuine UPPER bound.

The point of the number is that a caller may trust it. Voxel skipping in the
metrics path discards a cell when ``abs(d) > half_diagonal * rate``; if the
inferred rate is too small, cells that do contain surface get skipped and the
material silently disappears. So every test here measures the real gradient by
autodiff and asserts the inferred bound is at least that large.

Over-estimating is fine: it only costs efficiency. Under-estimating is the
bug this file exists to catch.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from software_defined_matter import (
    MaterialRegion,
    Param,
    Part,
    make_param_ref,
    sdf_2d_to_3d,
    sdf_deform,
    sdf_op,
    sdf_primitive,
    sdf_raster_field,
    sdf_sweep,
    sdf_transform,
)
from software_defined_matter.sdf.compile import make_sdf_closure
from software_defined_matter.sdf.lipschitz import UNKNOWN, infer_sdf_max_rate
from software_defined_matter.sdf.sdf_ops import op_twist, shear_linear_scale

SEED = 0
N_SAMPLES = 30_000


def _part(tree, params=None):
    return Part(
        name="t",
        params={p.name: p for p in (params or [])},
        materials=[MaterialRegion(material_id=1, name="m", sdf_tree=tree)],
    )


def _measured_rate(tree, half, params=None):
    """Largest |grad sdf| actually attained on a random cloud."""
    part = _part(tree, params)
    closure = make_sdf_closure(tree, part)
    free = jnp.asarray(part.param_vector())
    rng = np.random.default_rng(SEED)
    p = jnp.asarray(rng.uniform(-half, half, size=(N_SAMPLES, 3)))

    def scalar(x):
        return jnp.reshape(closure(x[None, :], free), ())

    g = np.asarray(jnp.linalg.norm(jax.vmap(jax.grad(scalar))(p), axis=-1))
    return float(np.nanmax(g[np.isfinite(g)]))


def _assert_bounds(tree, half, *, params=None, expect=None):
    """The domain handed to the inferrer is the same cube the rate is measured
    over: twist/bend stretch more the further out you evaluate, so a bound
    quoted for a smaller region would not cover these samples."""
    part = _part(tree, params)
    domain = ((-half, -half, -half), (half, half, half))
    inferred = infer_sdf_max_rate(tree, part, mode="values", domain=domain)
    measured = _measured_rate(tree, half, params)
    assert inferred >= measured - 1e-6, (
        f"inferred rate {inferred:.4f} is BELOW the measured {measured:.4f}: "
        f"a caller trusting it would skip cells that contain surface"
    )
    if expect is not None:
        assert inferred == pytest.approx(expect, rel=1e-9)
    return inferred, measured


# ---------------------------------------------------------------------------
# Primitives and rigid combinations: rate 1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tree,half",
    [
        (sdf_primitive("sphere", r=3.0), 8.0),
        (sdf_primitive("box", b=[3.0, 2.0, 1.5]), 8.0),
        (sdf_primitive("ellipsoid", r=[8.0, 1.0, 1.0]), 10.0),
        (
            sdf_primitive("annular_sector", inner_r=0.2, outer_r=3.0, half_angle=0.5, height=1.0),
            5.0,
        ),
        (sdf_primitive("gyroid", period=4.0, min_thickness=0.5, n_periods=[3, 3, 3]), 5.0),
        (sdf_primitive("bellows", outer_r=5.0, inner_r=1.0, period=2.0, n_periods=3), 8.0),
        (
            sdf_primitive(
                "serpentine",
                amplitude=2.0,
                wavelength=2.0,
                beam_width=0.4,
                beam_height=1.0,
                n_periods=3,
            ),
            6.0,
        ),
    ],
)
def test_primitives_are_rate_one(tree, half):
    _assert_bounds(tree, half, expect=1.0)


@pytest.mark.parametrize(
    "lift",
    [
        lambda flat: sdf_2d_to_3d("extrusion", flat, h=2.0),
        lambda flat: sdf_sweep(flat, [[0.0, 0.0, -4.0], [0.0, 0.0, 4.0]], path_kind="polyline"),
    ],
    ids=["extrusion", "sweep"],
)
def test_an_outline_that_moves_a_shape_has_a_rate_over_a_domain(lift):
    """The domain has three axes and the outline's own shift two."""
    disc = sdf_primitive("circle_2d", r=2.0)
    flat = sdf_op("union", [disc, sdf_transform("translate", disc, t=[3.0, 1.0])])
    _assert_bounds(lift(flat), 6.0, expect=1.0)


def test_union_takes_the_worst_child():
    tree = sdf_op(
        "union", [sdf_primitive("sphere", r=3.0), sdf_primitive("box", b=[2.0, 2.0, 2.0])]
    )
    _assert_bounds(tree, 8.0, expect=1.0)


@pytest.mark.parametrize(
    "tf,kwargs",
    [
        ("translate", {"t": [2.0, -1.0, 0.5]}),
        ("rotate_z", {"angle": 0.7}),
        ("scale", {"s": 2.5}),
    ],
)
def test_rigid_and_uniform_scale_preserve_the_rate(tf, kwargs):
    """A uniform scale compiles to ``child(p/s) * s``; the two factors cancel
    in the derivative, so the rate is unchanged."""
    tree = sdf_transform(tf, sdf_primitive("sphere", r=3.0), **kwargs)
    _assert_bounds(tree, 12.0, expect=1.0)


# ---------------------------------------------------------------------------
# Deforms: rate above 1, and the bound must cover it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [0.0, 0.05, 0.1, 0.2])
def test_twist_bound_covers_the_measured_rate(k):
    tree = {
        "type": "deform",
        "deform": "twist",
        "child": sdf_primitive("box", b=[3.0, 8.0, 3.0]),
        "params": {"k": k},
    }
    _inferred, measured = _assert_bounds(tree, 10.0)
    assert measured > 1.02 or k == 0.0, "twist should stretch space for k > 0"


@pytest.mark.parametrize("k", [0.05, 0.2])
def test_bend_bound_covers_the_measured_rate(k):
    tree = {
        "type": "deform",
        "deform": "bend",
        "child": sdf_primitive("box", b=[6.0, 3.0, 3.0]),
        "params": {"k": k},
    }
    _assert_bounds(tree, 10.0)


@pytest.mark.parametrize("amplitude,freq", [(0.2, 0.1), (0.5, 0.3), (1.0, 0.5)])
def test_displace_bound_covers_the_measured_rate(amplitude, freq):
    """``(sdf(p) + field(p)) / (1 + L)``: the op divides out the field's slope
    bound, so the sum is unit rate whatever the field's amplitude."""
    tree = {
        "type": "deform",
        "deform": "displace",
        "child": sdf_primitive("sphere", r=6.0),
        "field": {
            "type": "field",
            "kind": "sin_xyz",
            "params": {"freq": [freq, freq, freq], "amplitude": amplitude},
        },
    }
    inferred, _measured = _assert_bounds(tree, 9.0)
    assert inferred == pytest.approx(1.0, rel=1e-9)


def test_twist_bound_grows_with_the_domain():
    """The shear is proportional to the query's distance from the axis, so a
    wider evaluation domain must produce a larger bound."""
    tree = {
        "type": "deform",
        "deform": "twist",
        "child": sdf_primitive("box", b=[2.0, 4.0, 2.0]),
        "params": {"k": 0.15},
    }

    def rate(half):
        return infer_sdf_max_rate(
            tree, _part(tree), mode="values", domain=((-half, -half, -half), (half, half, half))
        )

    assert rate(2.0) < rate(6.0) < rate(12.0)


def test_a_rate_at_current_values_works_out_a_relation_that_its_input_has_left_behind():
    """The twist is 2 a. Setting ``a`` by hand leaves the stored twist at its old value."""
    double = {"type": "binop", "op": "*", "lhs": make_param_ref("a"), "rhs": 2.0}
    ball = sdf_primitive("sphere", r=3.0)

    def rate(k, params=()):
        tree = sdf_deform("twist", ball, k=k)
        part = _part(tree, params)
        return infer_sdf_max_rate(tree, part, mode="values", domain=((-3.0,) * 3, (3.0,) * 3))

    left_behind = [Param("a", 0.3), Param("k", 0.2, expr=double)]
    assert rate(make_param_ref("k"), left_behind) == pytest.approx(rate(0.6), rel=1e-12)


# ---------------------------------------------------------------------------
# Unknown must be infinite, never an optimistic guess
# ---------------------------------------------------------------------------


def test_angular_displacement_field_is_unknown():
    """The azimuth's gradient is 1/r, unbounded at the Z axis."""
    tree = {
        "type": "deform",
        "deform": "displace",
        "child": sdf_primitive("sphere", r=6.0),
        "field": {"type": "field", "kind": "angular", "params": {"freq": 2.0, "amplitude": 1.0}},
    }
    assert infer_sdf_max_rate(tree, _part(tree)) == UNKNOWN


def test_unrecognised_node_is_unknown():
    tree = {"type": "loft", "children": [], "params": {"z": [0.0, 1.0]}}
    assert infer_sdf_max_rate(tree, _part(tree)) == UNKNOWN


def test_unknown_propagates_through_a_union():
    """One un-analysable branch must poison the whole tree: taking the max
    with infinity does that automatically."""
    tree = sdf_op(
        "union",
        [
            sdf_primitive("sphere", r=3.0),
            {"type": "loft", "children": [], "params": {"z": [0.0, 1.0]}},
        ],
    )
    assert infer_sdf_max_rate(tree, _part(tree)) == UNKNOWN


def test_bounds_mode_is_at_least_as_loose_as_values_mode():
    """``mode='bounds'`` covers every point a bounded optimiser may visit, so
    it can never report a smaller rate than the current values do."""
    tree = {
        "type": "deform",
        "deform": "twist",
        "child": sdf_primitive("box", b=[make_param_ref("w"), 4.0, 2.0]),
        "params": {"k": 0.2},
    }
    part = _part(tree, [Param("w", 2.0, free=True, bounds=(1.0, 9.0), unit="mm")])
    assert infer_sdf_max_rate(tree, part, mode="bounds") >= infer_sdf_max_rate(
        tree, part, mode="values"
    )


@pytest.mark.parametrize("deform", ["twist", "bend"])
def test_twist_and_bend_are_unknown_without_a_domain(deform):
    """Their stretch grows without limit away from the axis, so quoting a
    number that only holds near the origin would be worse than admitting
    ignorance."""
    tree = {
        "type": "deform",
        "deform": deform,
        "child": sdf_primitive("box", b=[3.0, 3.0, 3.0]),
        "params": {"k": 0.2},
    }
    assert infer_sdf_max_rate(tree, _part(tree)) == UNKNOWN


HELIX = {"major_r": 7.0, "pitch": 4.0, "r": 1.2, "n_turns": 3.0, "phase": 0.0, "handedness": 1.0}


def test_a_helix_reports_unknown():
    """The helix field jumps across its own axis, so no finite rate holds on a
    domain that contains the axis, and a unit rate would be a guess."""
    helix = sdf_primitive("helix", **HELIX)
    closure = make_sdf_closure(helix, _part(helix))
    free = jnp.asarray(_part(helix).param_vector())
    pts = jnp.asarray([[-5e-4, 0.0, 0.0], [5e-4, 0.0, 0.0]], dtype=jnp.float32)
    values = np.asarray(closure(pts, free))
    assert abs(values[1] - values[0]) / 1e-3 > 10.0, "the axis jump this test documents is gone"
    assert infer_sdf_max_rate(helix, _part(helix)) == UNKNOWN


def test_a_pyramid_reports_a_unit_rate():
    """The pyramid measures to its base square as well as its slanted faces, so
    its value no longer jumps across the base plane (#30) and a unit rate holds."""
    pyramid = sdf_primitive("pyramid", h=1.5)
    closure = make_sdf_closure(pyramid, _part(pyramid))
    free = jnp.asarray(_part(pyramid).param_vector())
    pts = jnp.asarray([[0.0, -1e-4, 0.0], [0.0, 1e-4, 0.0]], dtype=jnp.float32)
    values = np.asarray(closure(pts, free))
    assert abs(values[1] - values[0]) / 2e-4 <= 1.02
    _assert_bounds(pyramid, 2.5, expect=1.0)


def test_a_raster_reports_unknown_whatever_its_samples():
    """A sampled field's rate follows its samples. These are three times a
    distance, so the field changes more than twice as fast as a distance,
    which the probe below checks."""
    z, y, x = np.mgrid[-2:3, -2:3, -2:3]
    raster = sdf_raster_field([-2.0] * 3, 1.0, 3.0 * (np.sqrt(x * x + y * y + z * z) - 1.2))
    assert _measured_rate(raster, 1.5) > 2.0
    assert infer_sdf_max_rate(raster, _part(raster)) == UNKNOWN


def test_a_tree_holding_a_primitive_without_a_unit_rate_reports_unknown():
    tree = sdf_op("union", [sdf_primitive("sphere", r=2.0), sdf_primitive("helix", **HELIX)])
    assert infer_sdf_max_rate(tree, _part(tree)) == UNKNOWN


# ---------------------------------------------------------------------------
# Hermite twists: bounds hold inside and outside the ramp, over live params,
# and through the query domains that translation and nesting hand down
# ---------------------------------------------------------------------------


def _deform_tree(name, params, child=None):
    return {
        "type": "deform",
        "deform": name,
        "params": params,
        "child": sdf_primitive("box", b=[0.7, 1.2, 0.4]) if child is None else child,
    }


def _gradient_norms(tree, part, points):
    """|grad sdf| at each of ``points``, by autodiff."""
    closure = make_sdf_closure(tree, part)
    grad = jax.vmap(jax.grad(lambda p: jnp.reshape(closure(p[None, :]), ())))
    return np.linalg.norm(np.asarray(grad(jnp.asarray(points))), axis=1)


def test_axial_shear_exceeds_the_old_square_root_bound():
    point = jnp.array([1.0, 0, 0])
    jac = np.asarray(jax.jacfwd(lambda p: op_twist(lambda q: q, p, 1.0))(point))
    normal = np.linalg.svd(jac)[0][:, 0]
    tree = _deform_tree("twist", {"k": 1.0}, sdf_primitive("plane", n=normal.tolist(), h=0.0))
    part = _part(tree)
    measured = _gradient_norms(tree, part, point[None, :])[0]
    assert measured > math.sqrt(2) + 0.1
    bound = infer_sdf_max_rate(tree, part, domain=((1.0, 0, 0), (1.0, 0, 0)))
    assert measured <= bound


@pytest.mark.parametrize("name", ["twist_radial", "twist_linear"])
@pytest.mark.parametrize("angle", [-2 * math.pi, 0.0, 2 * math.pi])
def test_hermite_twists_bound_gradients_inside_and_outside_the_ramp(name, angle):
    radial = name == "twist_radial"
    params = (
        {"r0": 0.5, "r1": 2.0, "angle_inner": -0.3, "angle_outer": angle}
        if radial
        else {"u0": -0.5, "u1": 2.0, "angle_0": -0.3, "angle_1": angle, "axis": [2.0, 1.0]}
    )
    tree = _deform_tree(name, params)
    part = _part(tree)
    points = np.random.default_rng(208).uniform(-3, 3, (500, 3))
    points = np.concatenate([points, [[r, 0, 0.2] for r in [0.4999, 0.5001, 1.25, 1.9999, 2.0001]]])
    bound = infer_sdf_max_rate(tree, part, domain=((-3.0, -3.0, -3.0), (3.0, 3.0, 3.0)))
    assert math.isfinite(bound)
    measured = _gradient_norms(tree, part, points)
    assert np.isfinite(measured).all()
    assert np.max(measured) <= bound + 2e-5  # Float32 gradient roundoff.


def test_bounds_cover_live_endpoint_angles_and_ramp_widths():
    tree = _deform_tree(
        "twist_radial",
        {
            "r0": 0.0,
            "r1": make_param_ref("width"),
            "angle_inner": 0.0,
            "angle_outer": make_param_ref("angle"),
        },
    )
    part = _part(
        tree,
        [
            Param("width", 2.0, bounds=(1.0, 3.0), free=True),
            Param("angle", 0.1, bounds=(-6.0, 6.0), free=True),
        ],
    )
    domain = ((-3.0, -3.0, -1.0), (3.0, 3.0, 1.0))
    bounds = infer_sdf_max_rate(tree, part, domain=domain)
    assert bounds > infer_sdf_max_rate(tree, part, domain=domain, mode="values")
    for width in [1.0, 2.0, 3.0]:
        for angle in [-6.0, 0.0, 6.0]:
            concrete = _deform_tree(
                "twist_radial", {"r0": 0.0, "r1": width, "angle_inner": 0.0, "angle_outer": angle}
            )
            assert infer_sdf_max_rate(concrete, _part(concrete), domain=domain) <= bounds


@pytest.mark.parametrize("width", [0.0, -1.0])
def test_unproved_ramp_width_disables_skipping(width):
    tree = _deform_tree(
        "twist_radial", {"r0": 0.0, "r1": width, "angle_inner": 0.0, "angle_outer": 1.0}
    )
    assert infer_sdf_max_rate(tree, _part(tree), domain=((-2.0,) * 3, (2.0,) * 3)) == UNKNOWN


def test_missing_domain_and_zero_linear_axis_disable_skipping():
    tree = _deform_tree(
        "twist_linear", {"u0": 0.0, "u1": 1.0, "angle_0": 0.0, "angle_1": 1.0, "axis": [0.0, 0.0]}
    )
    assert infer_sdf_max_rate(tree, _part(tree)) == UNKNOWN
    assert infer_sdf_max_rate(tree, _part(tree), domain=((-2.0,) * 3, (2.0,) * 3)) == UNKNOWN


def test_translated_and_nested_twists_use_child_query_domains():
    inner = _deform_tree("twist", {"k": 2.0})
    nested = _deform_tree(
        "twist_radial", {"r0": 0.5, "r1": 2.0, "angle_inner": 0.0, "angle_outer": 2.0}, inner
    )
    tree = sdf_transform("translate", nested, t=[-10.0, 0, 0])
    part = _part(tree)
    points = np.random.default_rng(208).uniform(-1, 1, (500, 3))
    bound = infer_sdf_max_rate(tree, part, domain=((-1.0,) * 3, (1.0,) * 3))
    assert math.isfinite(bound)
    assert max(_gradient_norms(tree, part, points)) <= bound


def test_translation_does_not_hide_large_local_shear():
    local = jnp.array([10.0, 0, 0])
    jac = np.asarray(jax.jacfwd(lambda p: op_twist(lambda q: q, p, 1.0))(local))
    normal = np.linalg.svd(jac)[0][:, 0]
    tree = sdf_transform(
        "translate",
        _deform_tree("twist", {"k": 1.0}, sdf_primitive("plane", n=normal.tolist(), h=0.0)),
        t=[-10.0, 0, 0],
    )
    part = _part(tree)
    measured = _gradient_norms(tree, part, [[0.0, 0, 0]])[0]
    assert measured > 10
    assert infer_sdf_max_rate(tree, part, domain=((0.0,) * 3, (0.0,) * 3)) >= measured


def test_unhandled_transform_cannot_reuse_the_parent_sampling_box():
    tree = sdf_transform("scale", _deform_tree("twist", {"k": 1.0}), s=2.0)
    assert infer_sdf_max_rate(tree, _part(tree), domain=((-1.0,) * 3, (1.0,) * 3)) == UNKNOWN


# ---------------------------------------------------------------------------
# Rotations and matrices bound their child over the box it is queried on
# ---------------------------------------------------------------------------

# Asymmetric on every axis, so a map applied the wrong way round, or not at
# all, hands the twist a different box from the one it is queried on.
_ASYMMETRIC = ((0.0, 0.0, 0.0), (10.0, 50.0, 50.0))
_PLANE_X = sdf_primitive("plane", n=[1.0, 0.0, 0.0], h=0.0)
_TWIST = _deform_tree("twist", {"k": 0.6}, _PLANE_X)


def _axis_angle(axis, angle):
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return (np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)).tolist()


_TILT = _axis_angle([1.0, 0.2, 0.1], 0.9)
_REFLECTION = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
_DOUBLING = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
_HALVING = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]
_SHEAR = [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _rotated(kind, value, child):
    if kind == "rotate_matrix":
        return sdf_transform("rotate_matrix", child, R=value)
    return sdf_transform(kind, child, angle=value)


def _box_points(domain, n=2_000):
    """The corners, where a twist stretches most, and a cloud inside."""
    lo, hi = np.asarray(domain[0]), np.asarray(domain[1])
    corners = np.array(np.meshgrid(*zip(lo, hi, strict=True), indexing="ij")).reshape(3, -1).T
    return np.concatenate([corners, np.random.default_rng(209).uniform(lo, hi, (n, 3))])


def _measured_over(tree, domain):
    return np.max(_gradient_norms(tree, _part(tree), _box_points(domain)))


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("rotate_x", math.pi / 4),
        ("rotate_x", -1.1),
        ("rotate_y", -0.8),
        ("rotate_z", 1.1),
        ("rotate_z", -0.55),
        ("rotate_matrix", _TILT),
        ("rotate_matrix", np.float32(_TILT).tolist()),
        ("rotate_matrix", _REFLECTION),
        ("rotate_matrix", _DOUBLING),
        ("rotate_matrix", _HALVING),
        ("rotate_matrix", _SHEAR),
    ],
    ids=[
        "x",
        "x-negative",
        "y-negative",
        "z",
        "z-negative",
        "general",
        "float32-rounded",
        "reflection",
        "doubling",
        "halving",
        "shear",
    ],
)
def test_a_twist_is_bounded_over_the_box_its_query_map_reaches(kind, value):
    """The child is evaluated at ``M @ p`` for ``p`` in the sampling box, so it is
    bounded over the box of that image. The bound is finite for every constant
    map and must still cover the measured slope."""
    tree = _rotated(kind, value, _TWIST)
    bound = infer_sdf_max_rate(tree, _part(tree), domain=_ASYMMETRIC)
    assert _measured_over(tree, _ASYMMETRIC) <= bound < UNKNOWN


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("bend", {"k": 0.6}),
        ("twist_radial", {"r0": 0.5, "r1": 2.0, "angle_inner": 0.0, "angle_outer": 1.5}),
        ("twist_linear", {"u0": -0.5, "u1": 2.0, "angle_0": 0.0, "angle_1": 1.5}),
        ("taper_linear", {"z0": -2.0, "z1": 2.0, "s_0": 1.0, "s_1": 0.6}),
    ],
    ids=["bend", "twist_radial", "twist_linear", "taper_linear"],
)
def test_every_domain_sensitive_deform_is_bounded_under_a_rotation(name, params):
    domain = ((0.0, 0.0, 0.0), (1.0, 3.0, 3.0))
    tree = sdf_transform("rotate_x", _deform_tree(name, params, _PLANE_X), angle=math.pi / 4)
    bound = infer_sdf_max_rate(tree, _part(tree), domain=domain)
    assert _measured_over(tree, domain) <= bound < UNKNOWN


def test_nested_rotations_hand_down_the_box_of_a_box():
    tree = sdf_transform("rotate_x", sdf_transform("rotate_z", _TWIST, angle=-0.7), angle=0.6)
    bound = infer_sdf_max_rate(tree, _part(tree), domain=_ASYMMETRIC)
    assert _measured_over(tree, _ASYMMETRIC) <= bound < UNKNOWN


def test_the_twist_is_bounded_over_the_rotated_box_not_the_parent_or_inverse_box():
    """Tilting a twist's axis moves query points further from that axis than
    the parent box reaches. The slope measured there exceeds what the twist
    alone would be allowed over the parent box, and what the inverse rotation
    would hand it, so only the rotated box covers it."""
    tree = sdf_transform("rotate_x", _TWIST, angle=math.pi / 4)
    bound = infer_sdf_max_rate(tree, _part(tree), domain=_ASYMMETRIC)
    parent_box = infer_sdf_max_rate(_TWIST, _part(_TWIST), domain=_ASYMMETRIC)
    inverse = sdf_transform("rotate_x", _TWIST, angle=-math.pi / 4)
    inverse_box = infer_sdf_max_rate(inverse, _part(inverse), domain=_ASYMMETRIC)
    assert max(parent_box, inverse_box) < _measured_over(tree, _ASYMMETRIC) <= bound


def test_a_quarter_turn_hands_the_exact_rotated_box():
    """``R`` sends ``(x, y, z)`` to ``(x, -z, y)``: the twist (about Y) sees x in
    [-2, 4] and z in [-3, 5], so its plane radius is hypot(4, 5)."""
    tree = sdf_transform(
        "rotate_matrix",
        _deform_tree("twist", {"k": 0.5}),
        R=[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    )
    bound = infer_sdf_max_rate(tree, _part(tree), domain=((-2.0, -3.0, -1.0), (4.0, 5.0, 6.0)))
    assert bound == pytest.approx(1.0 + 0.5 * math.hypot(4.0, 5.0), rel=1e-12)


@pytest.mark.parametrize(
    ("kind", "deform", "worst"),
    [
        ("rotate_x", "twist", math.pi / 4),
        ("rotate_y", "bend", math.pi / 4),
        ("rotate_z", "twist", -math.pi / 4),
    ],
    ids=["x", "y", "z"],
)
def test_a_live_angle_is_bounded_over_its_whole_range(kind, deform, worst):
    """An optimizer moves the angle, so one bound has to cover every value it can
    take. At ``worst`` a corner of the box swings to its full radius, so the
    range's bound is that angle's own. The range holds it away from its ends and
    its middle, and a bound taken there or over the mirrored range is lower."""
    domain = ((0.0, 0.0, 0.0), (50.0, 50.0, 50.0))
    child = _deform_tree(deform, {"k": 0.6}, _PLANE_X)
    bounds = (worst - 0.35, worst + 1.05) if worst > 0 else (worst - 1.05, worst + 0.35)
    tree = _rotated(kind, make_param_ref("a"), child)
    part = _part(tree, [Param("a", bounds[0], bounds=bounds, free=True)])
    bound = infer_sdf_max_rate(tree, part, domain=domain)
    at_worst = _rotated(kind, worst, child)
    assert _measured_over(at_worst, domain) <= bound < UNKNOWN
    fixed = infer_sdf_max_rate(at_worst, _part(at_worst), domain=domain)
    assert bound == pytest.approx(fixed, rel=1e-12)


@pytest.mark.parametrize("bounds", [None, (-math.inf, math.inf)], ids=["none", "infinite"])
def test_an_angle_without_finite_bounds_is_bounded_over_a_full_turn(bounds):
    """Somewhere in the turn the corner at y = z = 50 reaches z = hypot(50, 50)."""
    tree = sdf_transform("rotate_x", _TWIST, angle=make_param_ref("a"))
    part = _part(tree, [Param("a", 0.0, bounds=bounds, free=True)])
    bound = infer_sdf_max_rate(tree, part, domain=_ASYMMETRIC)
    assert bound == pytest.approx(1.0 + 0.6 * math.hypot(10.0, 50.0, 50.0), rel=1e-12)


def _turned_by_derived(name):
    """``_TWIST`` turned by ``name``, where c = -b, b = a / 2 and a is live, and
    where f = -e and e is fixed."""
    half_a = {"type": "binop", "op": "*", "lhs": make_param_ref("a"), "rhs": 0.5}
    params = [
        Param("c", 0.0, expr={"type": "unop", "op": "neg", "child": make_param_ref("b")}),
        Param("b", 0.0, expr=half_a),
        Param("a", 0.0, bounds=(-2.0, 2.0), free=True),
        Param("f", 0.0, expr={"type": "unop", "op": "neg", "child": make_param_ref("e")}),
        Param("e", 0.0),
    ]
    tree = sdf_transform("rotate_x", _TWIST, angle=make_param_ref(name))
    return tree, _part(tree, params)


def test_an_angle_derived_from_a_live_one_is_not_read_at_its_cached_value():
    """The cached angle is 0, and the twist stretches most at pi/4, which c = -a / 2
    reaches. The bound has to hold there, so the angle sweeps a full turn."""
    tree, part = _turned_by_derived("c")
    bound = infer_sdf_max_rate(tree, part, domain=_ASYMMETRIC)
    assert _measured_over(_rotated("rotate_x", math.pi / 4, _TWIST), _ASYMMETRIC) <= bound
    assert bound == pytest.approx(1.0 + 0.6 * math.hypot(10.0, 50.0, 50.0), rel=1e-12)


def test_an_angle_derived_from_fixed_params_keeps_its_value():
    tree, part = _turned_by_derived("f")
    bound = infer_sdf_max_rate(tree, part, domain=_ASYMMETRIC)
    assert bound == infer_sdf_max_rate(tree, part, domain=_ASYMMETRIC, mode="values")
    assert bound == pytest.approx(1.0 + 0.6 * math.hypot(10.0, 50.0), rel=1e-12)


def test_a_twist_rate_derived_from_a_live_param_is_bounded_only_at_its_value():
    tree = _deform_tree("twist", {"k": make_param_ref("k")}, _PLANE_X)
    live = Param("a", 0.1, bounds=(0.0, 1.0), free=True)
    part = _part(tree, [live, Param("k", 0.1, expr=make_param_ref("a"))])
    assert infer_sdf_max_rate(tree, part, domain=_ASYMMETRIC) == UNKNOWN
    at_value = infer_sdf_max_rate(tree, part, domain=_ASYMMETRIC, mode="values")
    assert at_value == pytest.approx(1.0 + 0.1 * math.hypot(10.0, 50.0), rel=1e-12)


def test_a_zero_entry_ignores_an_infinite_side_of_the_domain():
    """The offset can carry the query to any z, which the quarter turn makes the
    twist's axis. Its plane sees x in [-2, 4] and y in [-3, 5] whatever z is."""
    twist = _deform_tree("twist", {"k": 0.5})
    quarter = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    turned = sdf_transform("rotate_matrix", twist, R=quarter)
    tree = sdf_transform("translate", turned, t=[0.0, 0.0, make_param_ref("dz")])
    part = _part(tree, [Param("dz", -1.0, bounds=(-math.inf, 0.0), free=True)])
    bound = infer_sdf_max_rate(tree, part, domain=((-2.0, -3.0, -1.0), (4.0, 5.0, 6.0)))
    assert bound == pytest.approx(1.0 + 0.5 * math.hypot(4.0, 5.0), rel=1e-12)


@pytest.mark.parametrize(
    ("matrix", "rate"),
    [
        (_TILT, 1.0),
        (_REFLECTION, 1.0),
        (_DOUBLING, 2.0),
        (_HALVING, 0.5),
        (_SHEAR, math.sqrt(1.75)),
    ],
    ids=["rotation", "reflection", "doubling", "halving", "shear"],
)
def test_a_constant_matrix_multiplies_the_rate_by_its_norm_bound(matrix, rate):
    """``rotate_matrix`` accepts any matrix, and one that is not a rotation
    stretches the field by up to its norm (#59)."""
    tree = sdf_transform("rotate_matrix", sdf_primitive("sphere", r=1.0), R=matrix)
    _assert_bounds(tree, 3.0, expect=rate)


def test_a_matrix_with_a_live_entry_is_bounded_only_at_its_current_value():
    r = [[make_param_ref("a"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    tree = sdf_transform("rotate_matrix", sdf_primitive("sphere", r=1.0), R=r)
    part = _part(tree, [Param("a", 2.0, bounds=(0.5, 3.0), free=True)])
    assert infer_sdf_max_rate(tree, part, mode="bounds") == UNKNOWN
    assert infer_sdf_max_rate(tree, part, mode="values") == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("child", [_PLANE_X, _TWIST], ids=["finite-child", "unknown-child"])
def test_a_zero_matrix_reports_unknown_rather_than_a_zero_rate(child):
    tree = sdf_transform("rotate_matrix", child, R=[[0.0] * 3] * 3)
    assert infer_sdf_max_rate(tree, _part(tree)) == UNKNOWN


@pytest.mark.parametrize("domain", [((1.0,) * 3, (-1.0,) * 3), ((0.0,) * 3, (math.inf, 1.0, 1.0))])
def test_invalid_sampling_domains_are_rejected(domain):
    tree = _deform_tree("twist", {"k": 1.0})
    with pytest.raises(ValueError, match="finite ordered 3-D box"):
        infer_sdf_max_rate(tree, _part(tree), domain=domain)


# ---------------------------------------------------------------------------
# Axis warps: shear_linear, scale_axis, taper_linear
# ---------------------------------------------------------------------------


def test_shear_linear_bound_covers_the_measured_gradient():
    part = Part(name="live", params={"h": Param("h", 3.0, free=True, bounds=(1.0, 6.0))})
    node = sdf_deform(
        "shear_linear", sdf_primitive("sphere", r=1.0),
        u0=-1.0, u1=1.0, dz_0=0.0, dz_1={"$ref": "h"},
    )  # fmt: skip
    # The op divides by the stretch at its actual slope, so the child's rate
    # carries through for every h in its bounds.
    assert infer_sdf_max_rate(node, part) == pytest.approx(1.0)
    bound = 1.0

    steep = Part(name="steep", params={"h": Param("h", 6.0, free=True, bounds=(1.0, 6.0))})
    f = make_sdf_closure(node, steep)
    rng = np.random.default_rng(0)
    p = jnp.asarray(rng.uniform([-1.0, -1.5, -2.0], [1.0, 1.5, 8.0], size=(4000, 3)))
    step = 1e-3
    grads = [
        (np.asarray(f(p + step * e)) - np.asarray(f(p - step * e))) / (2 * step) for e in jnp.eye(3)
    ]
    measured = float(np.max(np.linalg.norm(np.stack(grads, -1), axis=-1)))
    assert measured <= bound * 1.01
    # Without the divisor this shear climbs at (k + sqrt(k^2 + 4)) / 2 = 3.30.
    k = 6.0 / 2.0
    assert float(shear_linear_scale(-1.0, 1.0, 0.0, 6.0)) == pytest.approx(
        2.0 / (k + math.sqrt(k * k + 4.0)), rel=1e-6
    )


def test_shear_linear_ramp_with_no_width_has_no_bound():
    node = sdf_deform(
        "shear_linear", sdf_primitive("sphere", r=1.0), u0=1.0, u1=1.0, dz_0=0, dz_1=1
    )
    assert infer_sdf_max_rate(node, Part(name="t")) == UNKNOWN


def test_scale_axis_keeps_the_child_rate_across_a_live_factor():
    part = Part(name="live", params={"sx": Param("sx", 2.0, free=True, bounds=(1.0, 3.0))})
    node = sdf_transform("scale_axis", sdf_primitive("sphere", r=1.0), s=[{"$ref": "sx"}, 1.0, 1.0])
    assert infer_sdf_max_rate(node, part) == pytest.approx(1.0)  # min(s)/s_i <= 1


def test_scale_axis_factor_that_can_reach_zero_has_no_bound():
    part = Part(name="t", params={"sx": Param("sx", 1.0, free=True, bounds=(0.0, 2.0))})
    node = sdf_transform("scale_axis", sdf_primitive("sphere", r=1.0), s=[{"$ref": "sx"}, 1.0, 1.0])
    assert infer_sdf_max_rate(node, part) == UNKNOWN


def test_taper_rate_needs_a_domain_and_then_covers_the_measured_gradient():
    part = Part(name="t")
    node = sdf_deform(
        "taper_linear", sdf_primitive("capped_cylinder", h=1.0, r=1.0),
        z0=-1.0, z1=1.0, s_0=1.0, s_1=0.5,
    )  # fmt: skip
    assert infer_sdf_max_rate(node, part) == UNKNOWN
    domain = ((-1.5, -1.5, -1.5), (1.5, 1.5, 1.5))
    bound = infer_sdf_max_rate(node, part, domain=domain)
    assert math.isfinite(bound)
    f = make_sdf_closure(node, part)
    rng = np.random.default_rng(2)
    p = jnp.asarray(rng.uniform(-1.4, 1.4, size=(4000, 3)))
    step = 1e-3
    grads = [
        (np.asarray(f(p + step * e)) - np.asarray(f(p - step * e))) / (2 * step) for e in jnp.eye(3)
    ]
    assert float(np.max(np.linalg.norm(np.stack(grads, -1), axis=-1))) <= bound * 1.01
