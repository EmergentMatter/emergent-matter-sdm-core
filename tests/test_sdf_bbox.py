from __future__ import annotations

import math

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
    sdf_modifier,
    sdf_op,
    sdf_primitive,
    sdf_sweep,
    sdf_transform,
)
from software_defined_matter.dsl import expr as dsl_expr
from software_defined_matter.dsl.expr import (
    expr_binop,
    expr_num,
    expr_param,
    expr_reduce,
    expr_unop,
)
from software_defined_matter.sdf import bbox as bbox_rules
from software_defined_matter.sdf.bbox import (
    UnboundedParamError,
    UnsupportedExprError,
    UnsupportedSDFNodeError,
    infer_sdf_bbox,
    pad_bbox,
)
from software_defined_matter.sdf.compile import make_sdf_closure


def _part_with_tree(tree, params=None):
    return Part(
        name="bbox-part",
        params=params or {},
        materials=[MaterialRegion(material_id=1, name="mat", sdf_tree=tree)],
    )


def test_sphere_bbox_from_param_bounds():
    tree = sdf_primitive("sphere", r=make_param_ref("r"))
    part = _part_with_tree(
        tree, params={"r": Param("r", 10.0, free=True, bounds=(5.0, 20.0), unit="mm")}
    )
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-20.0, -20.0, -20.0), (20.0, 20.0, 20.0))


BALL = sdf_primitive("sphere", r=make_param_ref("r"))
DOUBLE = {"type": "binop", "op": "*", "lhs": make_param_ref("a"), "rhs": 2.0}


def _ball_of(relation):
    """A ball whose radius ``r`` follows ``a``. ``a`` is 3, and ``r`` is stored as 2."""
    return _part_with_tree(BALL, {"a": Param("a", 3.0), "r": Param("r", 2.0, expr=relation)})


@pytest.mark.parametrize("mode", ["values", "bounds"])
def test_a_box_works_out_a_relation_that_its_input_has_left_behind(mode):
    """Setting an input by hand leaves the value stored for a relation as it was."""
    assert infer_sdf_bbox(BALL, _ball_of(DOUBLE), mode=mode) == ((-6.0,) * 3, (6.0,) * 3)


def test_a_relation_that_reads_another_one_gets_its_value_first():
    part = _ball_of({"type": "binop", "op": "+", "lhs": make_param_ref("b"), "rhs": 1.0})
    part.params["b"] = Param("b", 0.0, expr=DOUBLE)  # stands behind the one that reads it
    assert infer_sdf_bbox(BALL, part, mode="values")[1] == (7.0, 7.0, 7.0)


def _ball_at(x):
    """A unit ball whose centre lies at ``x`` along the first axis."""
    return sdf_transform("translate", sdf_primitive("sphere", r=1.0), t=[x, 0.0, 0.0])


A = expr_param("a")
RELATIONS = {
    **{op: expr_unop(op, A) for op in dsl_expr._UNARY},
    **{op: expr_binop(op, A, expr_num(1.5)) for op in dsl_expr._BINARY},
    **{f"{op} of several": expr_reduce(op, [A, expr_num(1.5)]) for op in dsl_expr._REDUCE},
}


@pytest.mark.parametrize("relation", RELATIONS.values(), ids=RELATIONS)
def test_no_operator_of_a_relation_takes_the_slow_evaluator(relation, monkeypatch):
    """Every box works out all relations of its part. With the evaluator the
    shader of 200 balls on a ring took two and a half minutes."""
    tree = _ball_at(make_param_ref("r"))
    part = _part_with_tree(tree, {"a": Param("a", 3.0), "r": Param("r", 0.0, expr=relation)})
    part.refresh_derived()
    monkeypatch.setattr(bbox_rules, "_evaluated", None)
    _, hi = infer_sdf_bbox(tree, part, mode="values")
    assert hi[0] - 1.0 == pytest.approx(part.params["r"].numeric_value(), rel=1e-5)  # float32


def test_a_relation_without_a_value_on_the_way_takes_the_evaluator():
    """At a = 3 the quotient is infinite, and the smaller of it and 5 is 5."""
    quotient = expr_binop("/", expr_num(1.0), expr_binop("-", A, expr_num(3.0)))
    part = _ball_of(expr_binop("min", quotient, expr_num(5.0)))
    assert infer_sdf_bbox(BALL, part, mode="values")[1] == (5.0, 5.0, 5.0)


@pytest.mark.parametrize(
    ("bounds", "place", "values"),
    [
        ((-1.0, 2.0), expr_unop("exp", A), np.exp),
        ((0.5, 3.0), expr_unop("log", A), np.log),
        ((1.0, 2.5), expr_unop("sin", A), np.sin),
        ((2.0, 4.0), expr_unop("cos", A), np.cos),
        ((-5.0, 5.0), expr_unop("cos", A), np.cos),
        ((-2.0, 1.0), expr_binop("pow", A, expr_num(2.0)), lambda a: a**2),
        ((0.5, 4.0), expr_binop("pow", A, expr_num(-1.5)), lambda a: a**-1.5),
        ((1.0, 2.0), expr_binop("pow", expr_num(3.0), A), lambda a: 3.0**a),
    ],
    ids=["exp", "log", "sin", "cos", "cos-past-a-turn"]
    + ["even-power-across-zero", "fractional-power", "variable-power"],
)
def test_a_box_holds_every_value_that_an_operator_takes_and_no_more(bounds, place, values):
    tree = _ball_at(place)
    part = _part_with_tree(tree, {"a": Param("a", bounds[0], free=True, bounds=bounds)})
    lo, hi = infer_sdf_bbox(tree, part)
    taken = values(np.linspace(*bounds, 2001))
    assert (lo[0], hi[0]) == pytest.approx((taken.min() - 1.0, taken.max() + 1.0), abs=1e-5)


@pytest.mark.parametrize("op", ["sin", "cos"])
def test_an_angle_without_end_goes_through_a_whole_turn(op):
    tree = _ball_at(expr_unop(op, A))
    without_end = Param("a", 0.0, free=True, bounds=(-math.inf, math.inf))
    lo, hi = infer_sdf_bbox(tree, _part_with_tree(tree, {"a": without_end}))
    assert (lo[0], hi[0]) == (-2.0, 2.0)


@pytest.mark.parametrize(
    ("bounds", "place", "message"),
    [
        ((-1.0, 1.0), expr_binop("pow", A, expr_num(-1.0)), "Negative power over an interval"),
        ((0.0, 1.0), expr_binop("pow", A, expr_num(-1.0)), "Negative power over an interval"),
        ((-1.0, 1.0), expr_binop("pow", A, expr_num(0.5)), "Power requires a nonnegative base"),
        ((0.0, 1.0), expr_unop("log", A), "log over .* is unsupported"),
        ((0.0, 1000.0), expr_unop("exp", A), "exp over .* is unsupported"),
        ((0.5, 1000.0), expr_binop("pow", A, expr_num(200.0)), "pow over .* is unsupported"),
    ],
    ids=["negative-power-across-zero", "negative-power-down-to-zero", "root-below-zero"]
    + ["log-down-to-zero", "exp-overflows", "power-overflows"],
)
def test_a_size_without_a_finite_range_has_no_box(bounds, place, message):
    tree = _ball_at(place)
    part = _part_with_tree(tree, {"a": Param("a", 0.5, free=True, bounds=bounds)})
    with pytest.raises(UnsupportedExprError, match=message):
        infer_sdf_bbox(tree, part)


def test_a_relation_to_a_param_that_is_not_there_stops_only_the_shape_that_reads_it():
    part = _ball_of(make_param_ref("gone"))
    with pytest.raises(UnboundedParamError, match="'r'"):
        infer_sdf_bbox(BALL, part, mode="values")
    unit = sdf_primitive("sphere", r=1.0)
    assert infer_sdf_bbox(unit, part, mode="values") == ((-1.0,) * 3, (1.0,) * 3)


def test_csg_subtract_uses_minuend_bbox():
    outer = sdf_primitive("sphere", r=5.0)
    inner = sdf_transform("translate", sdf_primitive("sphere", r=4.0), t=[100.0, 0.0, 0.0])
    tree = sdf_op("subtract", [outer, inner])
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))


def test_translate_rotate_and_round_modifier():
    tree = sdf_modifier(
        "round",
        sdf_transform(
            "rotate_z",
            sdf_transform("translate", sdf_primitive("box", b=[1.0, 2.0, 3.0]), t=[3.0, 0.0, 0.0]),
            angle=math.pi / 2.0,
        ),
        r=0.5,
    )
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    lo, hi = bbox
    # tf_rotate_z rotates the QUERY by +angle, so the geometry itself moves
    # by the inverse: the box centred at x=+3 lands at y=-3 (verified against
    # the JAX closure). The original assertion encoded the mirrored box.
    assert lo[0] <= -2.5 and hi[0] >= 2.5
    assert lo[1] <= -4.5 and hi[1] >= -1.5
    assert lo[2] <= -3.5 and hi[2] >= 3.5


def test_rotate_bbox_matches_query_rotation_convention():
    """Regression: an asymmetric child under rotate_x must land on the side
    the JAX closure puts it (geometry moves by R^T of the query rotation).
    The mirrored box was latent until AABB-pruned union folds used
    per-component boxes: a rotate_x(-pi/2) plate got a z-negated box
    and was pruned out of the viewport."""
    tree = sdf_transform(
        "rotate_x",
        sdf_transform("translate", sdf_primitive("sphere", r=1.0), t=[0.0, 0.0, 10.0]),
        angle=-math.pi / 2.0,
    )
    lo, hi = infer_sdf_bbox(tree, _part_with_tree(tree))
    # Geometry is at y = -10 (query rotated by -90deg => geometry at +90deg
    # from +z, i.e. -y under the p @ R.T convention).
    assert lo[1] <= -11.0 + 1e-6 and hi[1] >= -9.0 - 1e-6
    assert hi[1] < 0.0

    Rz90 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    tree_m = sdf_transform(
        "rotate_matrix",
        sdf_transform("translate", sdf_primitive("sphere", r=1.0), t=[3.0, 0.0, 0.0]),
        R=Rz90,
    )
    lo, hi = infer_sdf_bbox(tree_m, _part_with_tree(tree_m))
    assert lo[1] <= -4.0 + 1e-6 and hi[1] >= -2.0 - 1e-6


@pytest.mark.parametrize(
    "matrix",
    [
        [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.3, -1.2, 0.4], [0.9, 0.1, -0.7], [0.2, 0.5, 1.6]],
    ],
    ids=["halving", "shear", "reflection", "general"],
)
def test_a_matrix_bbox_fits_the_solid_the_field_describes(matrix):
    """The child is evaluated at ``R @ p``, so the solid is the child's under the
    inverse of ``R``. Its transpose is another map unless ``R`` is a rotation,
    and the box it gives cuts the solid off."""
    child = sdf_transform("translate", sdf_primitive("box", b=[1.0, 2.0, 0.5]), t=[3.0, -1.0, 0.5])
    tree = sdf_transform("rotate_matrix", child, R=matrix)
    part = _part_with_tree(tree)
    faces = [(2.0, 4.0), (-3.0, 1.0), (0.0, 1.0)]
    corners = np.array(np.meshgrid(*faces, indexing="ij")).reshape(3, -1)
    solid = np.linalg.solve(matrix, corners).T
    # The field itself says that these are the solid's corners.
    field = make_sdf_closure(tree, part)(jnp.asarray(solid), jnp.zeros((0,)))
    assert np.asarray(field) == pytest.approx(0.0, abs=1e-5)  # float32 roundoff
    lo, hi = infer_sdf_bbox(tree, part)
    assert lo == pytest.approx(solid.min(axis=0), rel=1e-12, abs=1e-12)
    assert hi == pytest.approx(solid.max(axis=0), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        # The second row is twice the first. In floating point the determinant
        # rounds to a nonzero number.
        [[0.2, 0.6, 0.1], [0.4, 1.2, 0.2], [0.5, 0.6, 1.0]],
    ],
    ids=["flat", "repeated-row"],
)
def test_a_singular_matrix_has_no_finite_bbox(matrix):
    tree = sdf_transform("rotate_matrix", sdf_primitive("sphere", r=1.0), R=matrix)
    with pytest.raises(UnsupportedSDFNodeError, match="Singular"):
        infer_sdf_bbox(tree, _part_with_tree(tree))


def test_a_matrix_with_a_live_entry_has_a_bbox_only_at_its_current_value():
    r = [[make_param_ref("a"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    tree = sdf_transform("rotate_matrix", sdf_primitive("sphere", r=1.0), R=r)
    part = _part_with_tree(tree, {"a": Param("a", 2.0, free=True, bounds=(0.5, 3.0))})
    with pytest.raises(UnsupportedExprError, match="constant 3x3"):
        infer_sdf_bbox(tree, part)
    assert infer_sdf_bbox(tree, part, mode="values") == ((-0.5, -1.0, -1.0), (0.5, 1.0, 1.0))


def test_an_infinite_side_reaches_only_the_axes_its_matrix_maps_it_to():
    offset = [0.0, 0.0, make_param_ref("dz")]
    child = sdf_transform("translate", sdf_primitive("sphere", r=1.0), t=offset)
    quarter = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    tree = sdf_transform("rotate_matrix", child, R=quarter)
    part = _part_with_tree(tree, {"dz": Param("dz", -1.0, free=True, bounds=(-math.inf, 0.0))})
    assert infer_sdf_bbox(tree, part) == ((-1.0, -math.inf, -1.0), (1.0, 1.0, 1.0))


def test_an_angle_with_infinite_bounds_sweeps_the_full_turn():
    child = sdf_transform("translate", sdf_primitive("sphere", r=1.0), t=[3.0, 0.0, 0.0])
    tree = sdf_transform("rotate_z", child, angle=make_param_ref("a"))
    part = _part_with_tree(tree, {"a": Param("a", 0.0, free=True, bounds=(-math.inf, math.inf))})
    radius = math.hypot(4.0, 1.0)
    assert infer_sdf_bbox(tree, part) == ((-radius, -radius, -1.0), (radius, radius, 1.0))


def test_infer_bbox_from_sdf_writes_metadata_field():
    tree = sdf_primitive("capped_cylinder", h=2.0, r=1.0)
    part = _part_with_tree(tree)
    bbox = part.infer_bbox_from_sdf()
    assert bbox == ((-1.0, -1.0, -2.0), (1.0, 1.0, 2.0))
    assert part.metadata["bbox"] == [[-1.0, -1.0, -2.0], [1.0, 1.0, 2.0]]


def test_values_mode_is_tight_vs_bounds_mode():
    tree = sdf_primitive("sphere", r=make_param_ref("r"))
    part = _part_with_tree(
        tree, params={"r": Param("r", 10.0, free=True, bounds=(5.0, 20.0), unit="mm")}
    )
    assert infer_sdf_bbox(tree, part, mode="bounds") == ((-20.0,) * 3, (20.0,) * 3)
    assert infer_sdf_bbox(tree, part, mode="values") == ((-10.0,) * 3, (10.0,) * 3)


def test_invalid_mode_raises():
    tree = sdf_primitive("sphere", r=1.0)
    with pytest.raises(ValueError, match="mode"):
        infer_sdf_bbox(tree, _part_with_tree(tree), mode="nope")


def test_pad_bbox_inflates_every_face():
    assert pad_bbox(((-1.0, -2.0, -3.0), (1.0, 2.0, 3.0)), 0.5) == (
        (-1.5, -2.5, -3.5),
        (1.5, 2.5, 3.5),
    )


def test_unbounded_param_raises():
    tree = sdf_primitive("sphere", r=make_param_ref("r"))
    part = _part_with_tree(tree, params={"r": Param("r", 10.0, free=True, bounds=None, unit="mm")})
    with pytest.raises(UnboundedParamError):
        infer_sdf_bbox(tree, part)


def test_unbounded_primitive_raises():
    tree = sdf_primitive("plane", n=[0.0, 0.0, 1.0], h=0.0)
    part = _part_with_tree(tree)
    with pytest.raises(UnsupportedSDFNodeError):
        infer_sdf_bbox(tree, part)


# ---------------------------------------------------------------------------
# A round, a shell and a blend take a length off their child's value. The box
# holds what is left, however far out the child reads that length.
# ``test_bbox_holds_every_shape.py`` asks every kind; these are exact values.
# ---------------------------------------------------------------------------

BLOCK = sdf_primitive("box", b=[4.0, 2.0, 1.0])
ROUNDOFF = 1e-5  # of a float32 value a few millimetres across


def _reads(tree, *point):
    """The compiled field at one point."""
    field = make_sdf_closure(tree, _part_with_tree(tree))
    return float(field(jnp.asarray([point]), jnp.zeros((0,)))[0])


def test_a_hex_prism_reaches_further_over_its_corners_than_over_its_flats():
    tree = sdf_primitive("hex_prism", h=[3.0, 2.0])
    corner = 2.0 * math.sqrt(3.0)
    assert _reads(tree, corner, 0.0, 0.0) == pytest.approx(0.0, abs=ROUNDOFF)
    lo, hi = infer_sdf_bbox(tree, _part_with_tree(tree))
    assert hi == pytest.approx((corner, 3.0, 2.0), rel=1e-12)
    assert lo == pytest.approx((-corner, -3.0, -2.0), rel=1e-12)


def test_flush_faces_bulge_by_a_quarter_of_a_blends_radius():
    tree = sdf_op("smooth_union", [BLOCK, BLOCK], k=4.0)
    assert _reads(tree, 5.0, 0.0, 0.0) == pytest.approx(0.0, abs=ROUNDOFF)
    assert infer_sdf_bbox(tree, _part_with_tree(tree)) == ((-5.0, -3.0, -2.0), (5.0, 3.0, 2.0))


def test_a_blend_without_a_radius_adds_nothing():
    tree = sdf_op("smooth_union", [BLOCK, BLOCK], k=0.0)
    assert infer_sdf_bbox(tree, _part_with_tree(tree)) == ((-4.0, -2.0, -1.0), (4.0, 2.0, 1.0))


def test_a_long_chain_of_blends_stays_under_one_blend_radius():
    """Its steps fold as those of one blend do, also where each has a radius of its own."""
    chain, drift = BLOCK, BLOCK
    for i in range(1, 30):
        chain = sdf_op("smooth_union", [chain, BLOCK], k=2.0)
        drift = sdf_op("smooth_union", [drift, BLOCK], k=2.0 - 1e-6 * i)
    one = sdf_op("smooth_union", [BLOCK] * 30, k=2.0)
    part = _part_with_tree(one)
    assert infer_sdf_bbox(chain, part) == infer_sdf_bbox(one, part)
    assert infer_sdf_bbox(drift, part)[1] == pytest.approx(infer_sdf_bbox(one, part)[1], abs=1e-4)
    top = infer_sdf_bbox(one, part)[1][0]
    assert 5.5 < top < 6.0
    assert _reads(one, top, 0.0, 0.0) == pytest.approx(0.0, abs=ROUNDOFF)


def test_a_blend_adds_nothing_to_a_deeper_one_that_it_starts_with():
    """The first four steps read 2.2 below the block, out of reach of a radius of 0.5."""
    deep = sdf_op("smooth_union", [BLOCK] * 5, k=4.0)
    tree = sdf_op("smooth_union", [deep, BLOCK], k=0.5)
    part = _part_with_tree(tree)
    assert infer_sdf_bbox(tree, part) == infer_sdf_bbox(deep, part)


def test_a_part_that_is_joined_in_a_loop_has_a_box():
    """Each round nests one union deeper, so a level may take only a few calls."""
    tree = BLOCK
    for x in range(1, 280):
        tree = sdf_op("union", [tree, sdf_transform("translate", BLOCK, t=[float(x), 0.0, 0.0])])
    assert infer_sdf_bbox(tree, _part_with_tree(tree)) == ((-4.0, -2.0, -1.0), (283.0, 2.0, 1.0))


@pytest.mark.parametrize("op", ["softmin_many", "softmin_chunked"])
def test_a_softmin_of_equal_children_reaches_its_radius_times_the_log_of_their_count(op):
    tree = sdf_op(op, [BLOCK] * 5, k=0.5)
    out = 0.5 * math.log(5.0)
    assert _reads(tree, 4.0 + out, 0.0, 0.0) == pytest.approx(0.0, abs=ROUNDOFF)
    _lo, hi = infer_sdf_bbox(tree, _part_with_tree(tree))
    assert hi == pytest.approx((4.0 + out, 2.0 + out, 1.0 + out), rel=1e-12)


def test_a_shell_reaches_its_thickness_past_the_solid():
    tree = sdf_modifier("onion", BLOCK, thickness=0.5)
    assert _reads(tree, 4.5, 0.0, 0.0) == pytest.approx(0.0, abs=ROUNDOFF)
    assert infer_sdf_bbox(tree, _part_with_tree(tree)) == ((-4.5, -2.5, -1.5), (4.5, 2.5, 1.5))


def test_a_round_moves_a_prisms_corner_out_by_twice_its_radius():
    """The prism measures to its sides, and two of them meet at 60 degrees at y = 5."""
    tree = sdf_modifier("round", sdf_primitive("tri_prism", h=[5.0, 2.0]), r=0.5)
    assert _reads(tree, 0.0, 6.0, 0.0) == pytest.approx(0.0, abs=ROUNDOFF)
    assert infer_sdf_bbox(tree, _part_with_tree(tree))[1][1:] == (6.0, 2.5)


def test_a_round_that_takes_material_away_leaves_the_childs_box():
    tree = sdf_modifier("round", BLOCK, r=-0.5)
    assert infer_sdf_bbox(tree, _part_with_tree(tree)) == ((-4.0, -2.0, -1.0), (4.0, 2.0, 1.0))


def test_a_round_reaches_along_a_sweep_past_its_flat_end():
    """The outline is rounded inwards by as much, so its own box says nothing of the end's reach."""
    disc = sdf_modifier("round", sdf_primitive("circle_2d", r=1.0), r=-10.0)
    sweep = sdf_sweep(disc, [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], path_kind="polyline")
    tree = sdf_modifier("round", sweep, r=10.0)
    end = 5.0 + math.sqrt(10.0**2 - 9.0**2)  # on the path the outline reads 9
    assert _reads(tree, end, 0.0, 0.0) == pytest.approx(0.0, abs=1e-5)
    assert infer_sdf_bbox(tree, _part_with_tree(tree))[1][0] >= end


@pytest.mark.parametrize(
    "path",
    [{"path_kind": "polyline", "closed": True}, {"path_kind": "bspline"}],
    ids=["closed", "smooth"],
)
def test_a_loop_has_no_end_for_a_round_to_reach_past(path):
    """Its box is that of the loop whose outline is rounded by as much."""
    corners = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0], [0.0, 5.0, 0.0]]
    thin, thick = (sdf_sweep(sdf_primitive("circle_2d", r=r), corners, **path) for r in (1.0, 1.5))
    rounded = sdf_modifier("round", thin, r=0.5)
    box = infer_sdf_bbox(rounded, _part_with_tree(rounded))
    assert box == infer_sdf_bbox(thick, _part_with_tree(thick))


def test_a_round_has_no_bound_where_a_radius_of_its_child_can_reach_zero():
    """Such an ellipsoid reads almost nothing far out along its longer axes."""
    flat = sdf_primitive("ellipsoid", r=[5.0, 5.0, make_param_ref("r")])
    tree = sdf_modifier("round", flat, r=0.5)
    part = _part_with_tree(tree, {"r": Param("r", 1.0, free=True, bounds=(0.0, 2.0))})
    with pytest.raises(UnsupportedSDFNodeError, match="ellipsoid's radius can be 0"):
        infer_sdf_bbox(tree, part)
    assert infer_sdf_bbox(flat, part) == ((-5.0, -5.0, -2.0), (5.0, 5.0, 2.0))
    assert infer_sdf_bbox(tree, part, mode="values") == ((-7.5, -7.5, -1.5), (7.5, 7.5, 1.5))


# ---------------------------------------------------------------------------
# Over a range of values
# ---------------------------------------------------------------------------


def test_a_scaled_part_keeps_the_place_it_has_at_the_least_factor():
    ball = sdf_transform("translate", sdf_primitive("sphere", r=1.0), t=[10.0, 0.0, 0.0])
    tree = sdf_transform("scale", ball, s=make_param_ref("s"))
    part = _part_with_tree(tree, {"s": Param("s", 1.0, free=True, bounds=(1.0, 2.0))})
    assert infer_sdf_bbox(tree, part) == ((9.0, -2.0, -2.0), (22.0, 2.0, 2.0))


def test_a_scale_that_can_turn_the_solid_inside_out_has_no_box():
    tree = sdf_transform("scale", BLOCK, s=-1.0)
    assert _reads(tree, 100.0, 0.0, 0.0) < 0.0
    with pytest.raises(UnsupportedSDFNodeError, match="scale factors must stay positive"):
        infer_sdf_bbox(tree, _part_with_tree(tree))


def test_a_cone_is_boxed_at_its_widest_angle():
    """The angle's sine is fixed and its cosine ranges, so the smallest cosine is the widest."""
    tree = sdf_primitive("cone", c=[0.6, make_param_ref("c")], h=4.0)
    part = _part_with_tree(tree, {"c": Param("c", 0.8, free=True, bounds=(0.4, 0.8))})
    assert infer_sdf_bbox(tree, part)[1] == pytest.approx((6.0, 6.0, 4.0), rel=1e-12)


def test_a_cone_that_is_almost_flat_is_boxed_at_its_own_angle():
    tree = sdf_primitive("cone", c=[1.0, 1e-9], h=1.0)
    assert _reads(tree, 2e8, 0.0, -0.5) < 0.0
    assert infer_sdf_bbox(tree, _part_with_tree(tree))[1] == pytest.approx((1e9, 1e9, 1.0))


def test_a_cone_that_can_be_flat_has_no_box():
    tree = sdf_primitive("cone", c=[1.0, make_param_ref("c")], h=1.0)
    part = _part_with_tree(tree, {"c": Param("c", 0.5, free=True, bounds=(0.0, 0.5))})
    with pytest.raises(UnsupportedSDFNodeError, match="cosine of a cone's angle can be 0"):
        infer_sdf_bbox(tree, part)


# ---------------------------------------------------------------------------
# TPMS lattices: bbox derived from n_periods * period.
# ---------------------------------------------------------------------------


def test_gyroid_bbox_from_n_periods():
    """Half-extent per axis = 0.5 * n_periods * period."""
    tree = sdf_primitive("gyroid", period=2.0, min_thickness=0.036755, n_periods=[3, 3, 3])
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-3.0, -3.0, -3.0), (3.0, 3.0, 3.0))


def test_tpms_anisotropic_n_periods():
    """Per-axis n_periods produce an anisotropic bbox."""
    tree = sdf_primitive("schwarz_p", period=4.0, min_thickness=0.147021, n_periods=[2, 1, 5])
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-4.0, -2.0, -10.0), (4.0, 2.0, 10.0))


def test_tpms_clipped_by_intersect_uses_aabb_overlap():
    """`intersect(small_shell, large_gyroid)` -> the smaller box wins."""
    shell = sdf_primitive("sphere", r=3.0)
    infill = sdf_primitive("gyroid", period=4.0, min_thickness=0.294042, n_periods=[10, 10, 10])
    tree = sdf_op("intersect", [shell, infill])
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-3.0, -3.0, -3.0), (3.0, 3.0, 3.0))


# ---------------------------------------------------------------------------
# CSG bbox semantics: subtract / union / intersect handle unbounded children
# differently. Subtract ignores the subtrahend; intersect is bounded as long
# as at least one child is bounded; union still requires every child.
# ---------------------------------------------------------------------------


def test_intersect_uses_aabb_intersection_when_both_bounded():
    """Two overlapping boxes intersect to their AABB overlap, not their union."""
    a = sdf_primitive("box", b=[3.0, 3.0, 3.0])
    b = sdf_transform("translate", sdf_primitive("box", b=[3.0, 3.0, 3.0]), t=[2.0, 0.0, 0.0])
    tree = sdf_op("intersect", [a, b])
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-1.0, -3.0, -3.0), (3.0, 3.0, 3.0))


def test_intersect_resolves_via_bounded_sibling():
    """`intersect(bounded, unbounded)` should return the bounded child's bbox.

    The classic example is `intersect(shell, plane)`: the half-space defined
    by the plane is analytically unbounded, but the shell clamps the result.
    """
    shell = sdf_primitive("sphere", r=6.0)
    plane = sdf_primitive("plane", n=[0.0, 0.0, 1.0], h=0.0)
    tree = sdf_op("intersect", [shell, plane])
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-6.0, -6.0, -6.0), (6.0, 6.0, 6.0))


def test_intersect_all_children_unbounded_raises():
    """If every child is unbounded, intersect cannot be bounded analytically."""
    tree = sdf_op(
        "intersect",
        [
            sdf_primitive("plane", n=[1.0, 0.0, 0.0], h=0.0),
            sdf_primitive("plane", n=[0.0, 0.0, 1.0], h=0.0),
        ],
    )
    part = _part_with_tree(tree)
    with pytest.raises(UnsupportedSDFNodeError, match="no analytically-bounded"):
        infer_sdf_bbox(tree, part)


def test_intersect_disjoint_aabbs_raises():
    """Children whose AABBs do not overlap → intersection SDF is empty."""
    a = sdf_primitive("sphere", r=1.0)
    b = sdf_transform("translate", sdf_primitive("sphere", r=1.0), t=[10.0, 0.0, 0.0])
    tree = sdf_op("intersect", [a, b])
    part = _part_with_tree(tree)
    with pytest.raises(UnsupportedSDFNodeError, match="empty AABB overlap"):
        infer_sdf_bbox(tree, part)


def test_smooth_intersect_uses_aabb_intersection():
    """`smooth_intersect` follows the same AABB rule as `intersect`."""
    a = sdf_primitive("box", b=[2.0, 2.0, 2.0])
    b = sdf_transform("translate", sdf_primitive("box", b=[2.0, 2.0, 2.0]), t=[1.0, 0.0, 0.0])
    tree = sdf_op("smooth_intersect", [a, b], k=0.1)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-1.0, -2.0, -2.0), (2.0, 2.0, 2.0))


def test_subtract_allows_unbounded_subtrahend():
    """`plane` is unbounded but `subtract(bounded, plane)` is bounded by the minuend.

    The bbox inferrer must not evaluate the subtrahend, so a `plane` used as a
    CSG cutting tool resolves to the minuend's box.
    """
    tree = sdf_op(
        "subtract",
        [
            sdf_primitive("sphere", r=5.0),
            sdf_primitive("plane", n=[0.0, 0.0, 1.0], h=0.0),
        ],
    )
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))


def test_smooth_subtract_allows_unbounded_subtrahend():
    tree = sdf_op(
        "smooth_subtract",
        [
            sdf_primitive("sphere", r=5.0),
            sdf_primitive("plane", n=[0.0, 0.0, 1.0], h=0.0),
        ],
        k=0.1,
    )
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))


def test_union_still_requires_all_children_bounded():
    """`union(bounded, unbounded)` is unbounded: both children must resolve."""
    tree = sdf_op(
        "union",
        [
            sdf_primitive("sphere", r=5.0),
            sdf_primitive("plane", n=[0.0, 0.0, 1.0], h=0.0),
        ],
    )
    part = _part_with_tree(tree)
    with pytest.raises(UnsupportedSDFNodeError):
        infer_sdf_bbox(tree, part)


# ---------------------------------------------------------------------------
# repeat_finite: finite tile of the child SDF.
# ---------------------------------------------------------------------------


def test_repeat_finite_bbox():
    """Child sphere of radius 1; period 2; l=[2,1,0] -> ±2*2, ±1*2, ±0 axis inflation."""
    tree = sdf_transform(
        "repeat_finite",
        sdf_primitive("sphere", r=1.0),
        c=2.0,
        l=[2, 1, 0],
    )
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-5.0, -3.0, -1.0), (5.0, 3.0, 1.0))


def test_repeat_finite_zero_repetitions_is_child_bbox():
    tree = sdf_transform(
        "repeat_finite",
        sdf_primitive("box", b=[1.0, 2.0, 3.0]),
        c=5.0,
        l=[0, 0, 0],
    )
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-1.0, -2.0, -3.0), (1.0, 2.0, 3.0))


# ---------------------------------------------------------------------------
# 2d_to_3d: extrusion and revolution lifts.
# ---------------------------------------------------------------------------


def test_extrusion_with_circle_2d():
    tree = sdf_2d_to_3d("extrusion", sdf_primitive("circle_2d", r=2.0), h=5.0)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-2.0, -2.0, -5.0), (2.0, 2.0, 5.0))


def test_extrusion_with_box_2d():
    tree = sdf_2d_to_3d("extrusion", sdf_primitive("box_2d", b=[3.0, 1.5]), h=4.0)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-3.0, -1.5, -4.0), (3.0, 1.5, 4.0))


def test_extrusion_with_rounded_box_2d():
    tree = sdf_2d_to_3d(
        "extrusion",
        sdf_primitive("rounded_box_2d", b=[2.0, 1.0], r=0.5),
        h=3.0,
    )
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-2.5, -1.5, -3.0), (2.5, 1.5, 3.0))


def test_revolution_no_offset_is_sphere_like():
    """Revolving a circle around Z with no offset gives a sphere bbox."""
    tree = sdf_2d_to_3d("revolution", sdf_primitive("circle_2d", r=2.0))
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))


def test_revolution_with_offset_is_torus():
    """Circle of radius 2 at offset 3 -> torus major 3 minor 2."""
    tree = sdf_2d_to_3d(
        "revolution",
        sdf_primitive("circle_2d", r=2.0),
        offset=3.0,
    )
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-5.0, -5.0, -2.0), (5.0, 5.0, 2.0))


def test_revolution_with_trapezoid_2d():
    """Trapezoid profile revolved -> conical frustum-shaped bbox."""
    tree = sdf_2d_to_3d(
        "revolution",
        sdf_primitive("trapezoid_2d", r1=3.0, r2=1.0, he=2.0),
    )
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    # max half-width is max(r1, r2) = 3 (sets XY radius after revolution);
    # he sets the Z half-extent.
    assert bbox == ((-3.0, -3.0, -2.0), (3.0, 3.0, 2.0))


def test_an_outline_in_several_shapes_has_a_box():
    """A disc, and a slab blended onto it 3 to its right and 1 up."""
    disc = sdf_primitive("circle_2d", r=2.0)
    slab = sdf_transform("translate", sdf_primitive("box_2d", b=[3.0, 1.0]), t=[3.0, 1.0])
    flat = sdf_op("smooth_union", [disc, slab], k=2.0)
    tree = sdf_2d_to_3d("extrusion", flat, h=2.0)
    assert infer_sdf_bbox(tree, _part_with_tree(tree)) == ((-2.5, -2.5, -2.0), (6.5, 2.5, 2.0))


def test_a_round_around_a_scaled_outline_adds_its_radius_once():
    disc = sdf_transform("scale", sdf_primitive("circle_2d", r=2.0), s=2.0)
    tree = sdf_2d_to_3d("extrusion", sdf_modifier("round", disc, r=1.0), h=3.0)
    assert infer_sdf_bbox(tree, _part_with_tree(tree)) == ((-5.0, -5.0, -3.0), (5.0, 5.0, 3.0))


@pytest.mark.parametrize(
    ("solid", "message"),
    [
        (sdf_primitive("sphere", r=1.0), "Unsupported 2D primitive 'sphere'"),
        (
            sdf_2d_to_3d("extrusion", sdf_primitive("circle_2d", r=1.0), h=1.0),
            "An outline cannot hold a '2d_to_3d' node",
        ),
    ],
    ids=["primitive", "lift"],
)
def test_an_outline_holds_no_solid(solid, message):
    tree = sdf_2d_to_3d("extrusion", sdf_op("union", [solid]), h=2.0)
    with pytest.raises(UnsupportedSDFNodeError, match=message):
        infer_sdf_bbox(tree, _part_with_tree(tree))


# ---------------------------------------------------------------------------
# Deformations: twist / bend / displace. Conservative bbox: twist and bend
# return the inscribing square of the swept disk (rate-independent), and
# displace inflates by the field amplitude.
# ---------------------------------------------------------------------------


def test_twist_bbox_is_xz_disk():
    """Twist around Y: xz extent grows to sqrt(max_x² + max_z²); y unchanged."""
    # Child: box with half-extents (3, 5, 1) -> bbox ((-3,-5,-1),(3,5,1))
    child = sdf_primitive("box", b=[3.0, 5.0, 1.0])
    tree = sdf_deform("twist", child, k=0.5)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    r = math.sqrt(9.0 + 1.0)
    assert bbox == ((-r, -5.0, -r), (r, 5.0, r))


def test_bend_bbox_is_xy_disk():
    """Bend around Z: xy extent grows to sqrt(max_x² + max_y²); z unchanged."""
    # Box with half-extents (3, 4, 2) -> R = 5
    child = sdf_primitive("box", b=[3.0, 4.0, 2.0])
    tree = sdf_deform("bend", child, k=0.5)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-5.0, -5.0, -2.0), (5.0, 5.0, 2.0))


def test_twist_offcenter_uses_outer_radius():
    """A child translated away from Y picks up a larger swept radius."""
    # Box at x ∈ [7, 13] (half-extents 3 translated by 10), y free, z ∈ [-1, 1].
    child = sdf_transform(
        "translate",
        sdf_primitive("box", b=[3.0, 1.0, 1.0]),
        t=[10.0, 0.0, 0.0],
    )
    tree = sdf_deform("twist", child, k=0.3)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    # Child bbox is ((7,-1,-1),(13,1,1)); max_x = 13, max_z = 1.
    r = math.sqrt(13.0 * 13.0 + 1.0)
    assert bbox == ((-r, -1.0, -r), (r, 1.0, r))


def test_bend_rate_independent_bounds():
    """The bound is the same for k=0.001 and k=10: it's a worst-case envelope."""
    child = sdf_primitive("box", b=[2.0, 3.0, 1.0])
    tiny = sdf_deform("bend", child, k=0.001)
    huge = sdf_deform("bend", child, k=10.0)
    part = _part_with_tree(tiny)
    assert infer_sdf_bbox(tiny, part) == infer_sdf_bbox(huge, part)


def test_displace_inflates_by_field_amplitude():
    """sin_xyz amplitude clamps |field|, so the bbox inflates by exactly that much."""
    child = sdf_primitive("sphere", r=5.0)
    field = field_primitive("sin_xyz", freq=[1.0, 1.0, 1.0], amplitude=0.3)
    tree = sdf_deform("displace", child, field=field)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-5.3, -5.3, -5.3), (5.3, 5.3, 5.3))


def test_displace_radial_field():
    child = sdf_primitive("sphere", r=4.0)
    field = field_primitive("radial", freq=0.5, amplitude=0.2, phase=0.0)
    tree = sdf_deform("displace", child, field=field)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-4.2, -4.2, -4.2), (4.2, 4.2, 4.2))


def test_displace_field_add_uses_triangle_inequality():
    """|f1 + f2| ≤ |f1| + |f2|: bbox inflates by the sum."""
    child = sdf_primitive("sphere", r=5.0)
    field = field_op(
        "add",
        [
            field_primitive("sin_xyz", freq=[1.0, 1.0, 1.0], amplitude=0.3),
            field_primitive("radial", freq=2.0, amplitude=0.2),
        ],
    )
    tree = sdf_deform("displace", child, field=field)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-5.5, -5.5, -5.5), (5.5, 5.5, 5.5))


def test_displace_default_amplitude_is_one():
    """field primitives default `amplitude` to 1.0 when omitted."""
    child = sdf_primitive("sphere", r=5.0)
    field = field_primitive("sin_xyz", freq=[1.0, 1.0, 1.0])  # no amplitude
    tree = sdf_deform("displace", child, field=field)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    assert bbox == ((-6.0, -6.0, -6.0), (6.0, 6.0, 6.0))


def test_displace_param_ref_amplitude_uses_worst_case():
    """If `amplitude` is a $ref, the inflation uses the param's bounds (worst case)."""
    child = sdf_primitive("sphere", r=5.0)
    field = field_primitive("sin_xyz", freq=[1.0, 1.0, 1.0], amplitude=make_param_ref("a"))
    tree = sdf_deform("displace", child, field=field)
    part = _part_with_tree(
        tree, params={"a": Param("a", 0.5, free=True, bounds=(-1.0, 2.0), unit="mm")}
    )
    bbox = infer_sdf_bbox(tree, part)  # bounds mode
    # max(|-1|, |2|) = 2 -> inflate by 2.
    assert bbox == ((-7.0, -7.0, -7.0), (7.0, 7.0, 7.0))


def test_nested_deforms_compose():
    """twist(displace(sphere, field)): both inferrers apply."""
    inner = sdf_deform(
        "displace",
        sdf_primitive("sphere", r=5.0),
        field=field_primitive("sin_xyz", freq=[1.0, 1.0, 1.0], amplitude=0.5),
    )
    tree = sdf_deform("twist", inner, k=0.5)
    part = _part_with_tree(tree)
    bbox = infer_sdf_bbox(tree, part)
    # inner bbox: ((-5.5,-5.5,-5.5),(5.5,5.5,5.5))
    # twist: x_max = 5.5, z_max = 5.5 -> R = sqrt(5.5² + 5.5²).
    r = math.sqrt(5.5 * 5.5 + 5.5 * 5.5)
    assert bbox == ((-r, -5.5, -r), (r, 5.5, r))
