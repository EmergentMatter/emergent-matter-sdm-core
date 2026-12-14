"""``polygon_2d.curves``: which consecutive outline edges sample one curve."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from software_defined_matter import (
    MaterialRegion,
    Part,
    sdf_2d_to_3d,
    sdf_loft,
    sdf_primitive,
)
from software_defined_matter.glsl.emit import emit_glsl
from software_defined_matter.model import min_schema_version_for
from software_defined_matter.sdf import sdf_shapes
from software_defined_matter.sdf.compile import make_sdf_closure
from software_defined_matter.sdf.curves import SAMPLES_PER_SEGMENT, curve_groups, normalize_curves
from software_defined_matter.sdf.validate import (
    SemanticValidationError,
    validate_document_semantics,
)

#: 8 vertices, so 8 edges: edge i joins vertex i to vertex (i + 1) % 8.
OCTAGON = [[2, 0], [3, 0], [4, 1], [4, 2], [3, 3], [2, 3], [1, 2], [1, 1]]


def _poly(**extra):
    return sdf_primitive("polygon_2d", vertices=OCTAGON, **extra)


# ---------------------------------------------------------------------------
# normalize_curves: ranges, wrap-around, overlaps
# ---------------------------------------------------------------------------


def test_groups_are_returned_as_given():
    assert normalize_curves([[1, 3], [5, 2]], 8) == [(1, 3), (5, 2)]


def test_a_group_may_wrap_past_the_last_edge():
    # edges 6, 7, 0 -- and the next group starts right after it.
    assert normalize_curves([[6, 3], [1, 4]], 8) == [(6, 3), (1, 4)]


def test_the_whole_outline_is_one_closed_curve():
    assert normalize_curves([[3, 8]], 8) == [(3, 8)]


@pytest.mark.parametrize(
    "bad, why",
    [
        ([[8, 2]], "outside 0..7"),
        ([[-1, 2]], "outside 0..7"),
        ([[0, 1]], "outside 2..8"),
        ([[0, 9]], "outside 2..8"),
        ([[0, 3], [2, 2]], r"edge 2 is already in curves\[0\]"),
        ([[6, 3], [0, 2]], r"edge 0 is already in curves\[0\]"),  # overlap only via the wrap
        ([[0, 8], [3, 2]], "already in"),
        ([[0, 2.0]], "pair of integers"),
        ([[True, 2]], "pair of integers"),
        ([[0, 2, 3]], "pair of integers"),
        ({"first": 0}, "list of"),
    ],
)
def test_bad_groups_are_refused(bad, why):
    with pytest.raises(ValueError, match=why):
        normalize_curves(bad, 8)


def test_touching_groups_do_not_overlap():
    # [0,3] covers edges 0..2 and [3,5] covers 3..7: adjacent, disjoint, covering everything.
    assert normalize_curves([[0, 3], [3, 5]], 8) == [(0, 3), (3, 5)]


# ---------------------------------------------------------------------------
# The field is unchanged
# ---------------------------------------------------------------------------


def _field(node, pts):
    fn = make_sdf_closure(node, Part(name="t"))
    return np.asarray(fn(jnp.asarray(pts, dtype=float), jnp.zeros(0)))


def test_signed_distance_is_bit_for_bit_unchanged():
    rng = np.random.default_rng(7)
    pts = rng.uniform(-1.0, 5.0, size=(500, 2))
    plain = _field(_poly(), pts)
    marked = _field(_poly(curves=[[1, 3], [6, 3]]), pts)
    assert plain.tobytes() == marked.tobytes()


def test_the_primitive_accepts_and_ignores_the_marks():
    pts = jnp.asarray([[2.5, 1.5], [0.0, 0.0]])
    a = sdf_shapes.polygon_2d(pts, jnp.asarray(OCTAGON, dtype=float))
    b = sdf_shapes.polygon_2d(pts, jnp.asarray(OCTAGON, dtype=float), curves=[[0, 2]])
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def _extruded(**extra):
    return sdf_2d_to_3d("extrusion", _poly(**extra), h=1.0)


def test_glsl_ignores_the_marks():
    def emit(tree):
        part = Part(name="t", materials=[MaterialRegion(1, "m", tree)])
        return emit_glsl(part).scene_source

    assert emit(_extruded()) == emit(_extruded(curves=[[1, 3], [6, 3]]))


# ---------------------------------------------------------------------------
# Validation through the tree validator
# ---------------------------------------------------------------------------


def _doc(tree, params=None):
    return {"params": params or {}, "materials": [{"sdf_tree": tree}], "couplings": []}


def test_a_valid_mark_passes_the_tree_validator():
    validate_document_semantics(_doc(_extruded(curves=[[6, 3]])))


@pytest.mark.parametrize("curves", [[[8, 2]], [[0, 1]], [[0, 3], [2, 2]], [[0, 2.5]], "x"])
def test_tree_validator_refuses_bad_marks(curves):
    with pytest.raises(SemanticValidationError, match="curves"):
        validate_document_semantics(_doc(_extruded(curves=curves)))


def test_a_param_ref_is_not_a_mark():
    with pytest.raises(SemanticValidationError, match="curves"):
        validate_document_semantics(_doc(_extruded(curves=[[{"$ref": "a"}, 2]]), {"a": {}}))


# ---------------------------------------------------------------------------
# curve_groups
# ---------------------------------------------------------------------------


def test_polygon_without_marks_has_no_groups():
    assert curve_groups(_poly()) == []


def test_polygon_groups_come_from_the_param():
    assert curve_groups(_poly(curves=[[6, 3]])) == [(6, 3)]


def test_polygon_with_param_driven_vertices_still_reads_marks():
    node = sdf_primitive(
        "polygon_2d", vertices=[[0, 0], [1, 0], [{"$ref": "a"}, 1]], curves=[[0, 3]]
    )
    assert curve_groups(node) == [(0, 3)]


def test_bspline_is_one_closed_curve_over_all_samples():
    cps = [[3, 0], [0, 3], [-3, 0], [0, -3], [2, 2]]
    node = sdf_primitive("bspline_2d", control_points=cps)
    assert curve_groups(node) == [(0, len(cps) * SAMPLES_PER_SEGMENT)]


def test_bezier_with_corners_is_one_group_per_segment():
    # A square: coincident handles at every anchor, so every anchor is a corner.
    sq = [
        [0, 0],
        [2, 0],
        [2, 0],
        [2, 0],
        [2, 2],
        [2, 2],
        [2, 2],
        [0, 2],
        [0, 2],
        [0, 2],
        [0, 0],
        [0, 0],
    ]
    s = SAMPLES_PER_SEGMENT
    assert curve_groups(sdf_primitive("bezier_2d", control_points=sq)) == [
        (k * s, s) for k in range(4)
    ]


def _circle_bezier(k_corner=None):
    # Two half-circle-ish segments: anchors (1,0) and (-1,0), handles vertical at both.
    h = 0.5522847498307936
    return [
        [1, 0],
        [1, h],
        [h, 1],
        [0, 1],
        [-h, 1],
        [-1, h],
        [-1, 0],
        [-1, -h],
        [-h, -1],
        [0, -1],
        [h, -1],
        [1, -h],
    ]


def test_tangent_continuous_bezier_is_one_closed_group():
    s = SAMPLES_PER_SEGMENT
    node = sdf_primitive("bezier_2d", control_points=_circle_bezier())
    assert curve_groups(node) == [(0, 4 * s)]


def test_one_corner_gives_one_group_starting_at_it_that_wraps():
    s = SAMPLES_PER_SEGMENT
    cps = _circle_bezier()
    cps[4] = [-0.2, 1.3]  # tilt the handle after anchor (0, 1): the corner between segments 0 and 1
    assert curve_groups(sdf_primitive("bezier_2d", control_points=cps)) == [(s, 4 * s)]


def test_a_full_loop_group_may_have_a_corner_where_it_closes():
    # count == n means one face for the whole outline. The vertex at `first` is where
    # the loop closes, and here it is a real corner; the group is valid all the same.
    s = SAMPLES_PER_SEGMENT
    cps = _circle_bezier()
    cps[4] = [-0.2, 1.3]
    node = sdf_primitive("bezier_2d", control_points=cps)
    ((first, count),) = curve_groups(node)
    assert count == 4 * s and first == s
    assert normalize_curves([[first, count]], 4 * s) == [(first, count)]


def test_two_corners_split_the_curve_in_two():
    s = SAMPLES_PER_SEGMENT
    cps = _circle_bezier()
    cps[4] = [-0.2, 1.3]  # corner at anchor 3
    cps[10] = [0.2, -1.3]  # corner at anchor 9
    assert curve_groups(sdf_primitive("bezier_2d", control_points=cps)) == [
        (s, 2 * s),
        (3 * s, 2 * s),
    ]


def test_opposite_handles_and_coincident_handles_are_corners():
    s = SAMPLES_PER_SEGMENT
    cps = _circle_bezier()
    cps[4] = [1.0, 1.0]  # outgoing handle reversed at anchor (0,1)
    assert (0, 4 * s) not in curve_groups(sdf_primitive("bezier_2d", control_points=cps))
    cps = _circle_bezier()
    cps[4] = list(cps[3])  # coincident handle: zero-length tangent
    assert (0, 4 * s) not in curve_groups(sdf_primitive("bezier_2d", control_points=cps))


def test_a_ref_control_point_is_a_corner():
    s = SAMPLES_PER_SEGMENT
    cps = _circle_bezier()
    cps[4] = [{"$ref": "a"}, 1]
    assert curve_groups(sdf_primitive("bezier_2d", control_points=cps)) != [(0, 4 * s)]


def test_sampled_edge_counts_match_the_outline_helpers():
    from software_defined_matter.sdf._helpers import bezier_outline, bspline_outline

    bs = jnp.asarray([[3.0, 0], [0, 3], [-3, 0], [0, -3]])
    assert (
        bspline_outline(bs, SAMPLES_PER_SEGMENT).shape[0]
        == curve_groups(sdf_primitive("bspline_2d", control_points=bs.tolist()))[0][1]
    )
    bz = jnp.asarray([[0.0, 0], [1, -1], [2, -1], [3, 0], [4, 1], [4, 2]])
    groups = curve_groups(sdf_primitive("bezier_2d", control_points=bz.tolist()))
    assert bezier_outline(bz, SAMPLES_PER_SEGMENT).shape[0] == sum(c for _, c in groups)


def test_other_nodes_are_refused():
    with pytest.raises(ValueError, match="not a 2-D outline"):
        curve_groups(sdf_primitive("circle_2d", r=1.0))


# ---------------------------------------------------------------------------
# Schema version gate
# ---------------------------------------------------------------------------


def _part(tree):
    return Part(name="p", materials=[MaterialRegion(1, "m", tree)])


def test_a_part_with_marks_needs_schema_0_8_and_one_without_does_not():
    assert min_schema_version_for(_part(_extruded(curves=[[0, 2]]))) == "0.8"
    assert min_schema_version_for(_part(_extruded())) != "0.8"


# ---------------------------------------------------------------------------
# Tangent tolerance: rounded / float32 handles still join, real corners still split
# ---------------------------------------------------------------------------


def _anchor_cps(scale=1.0, tilt_deg=0.0, digits=None, rotate_deg=30.0):
    """A closed Bezier circle rotated off the axes (so rounding and float32 perturb the handle
    directions). The handle after anchor (0, 1) is tilted by ``tilt_deg`` before rotating."""
    cps = np.array(_circle_bezier(), dtype=float)
    if tilt_deg:
        a = np.radians(tilt_deg)
        d = cps[4] - cps[3]
        c, s = np.cos(a), np.sin(a)
        cps[4] = cps[3] + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
    r = np.radians(rotate_deg)
    rot = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    cps = cps @ rot.T * scale
    if digits is not None:
        cps = np.round(cps, digits)
    return cps.tolist()


def test_handles_rounded_to_six_digits_join_into_one_group():
    s = SAMPLES_PER_SEGMENT
    node = sdf_primitive("bezier_2d", control_points=_anchor_cps(digits=6))
    assert curve_groups(node) == [(0, 4 * s)]


def test_handles_computed_in_float32_join_into_one_group():
    s = SAMPLES_PER_SEGMENT
    cps = np.asarray(_anchor_cps(), dtype=np.float32).astype(float).tolist()
    assert curve_groups(sdf_primitive("bezier_2d", control_points=cps)) == [(0, 4 * s)]


def test_a_half_degree_corner_still_splits():
    s = SAMPLES_PER_SEGMENT
    node = sdf_primitive("bezier_2d", control_points=_anchor_cps(tilt_deg=0.5))
    assert curve_groups(node) == [(s, 4 * s)]


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_the_tangent_check_is_scale_free(scale):
    s = SAMPLES_PER_SEGMENT
    smooth = _anchor_cps(scale=scale)
    assert curve_groups(sdf_primitive("bezier_2d", control_points=smooth)) == [(0, 4 * s)]
    corner = _anchor_cps(scale=scale, tilt_deg=0.5)
    assert curve_groups(sdf_primitive("bezier_2d", control_points=corner)) == [(s, 4 * s)]


# ---------------------------------------------------------------------------
# Edge cases: duplicate closing vertex, loft sections, revolve
# ---------------------------------------------------------------------------


def test_a_duplicate_closing_vertex_leaves_a_zero_length_last_edge():
    verts = [*OCTAGON, OCTAGON[0]]  # edge 8 joins vertex 8 back to vertex 0: zero length
    plain = sdf_primitive("polygon_2d", vertices=verts)
    marked = sdf_primitive("polygon_2d", vertices=verts, curves=[[5, 3], [8, 2]])
    assert curve_groups(marked) == [(5, 3), (8, 2)]  # the zero-length edge may sit in a group
    rng = np.random.default_rng(3)
    pts = rng.uniform(-1.0, 5.0, size=(300, 2))
    assert _field(plain, pts).tobytes() == _field(marked, pts).tobytes()
    validate_document_semantics(_doc(sdf_2d_to_3d("extrusion", marked, h=1.0)))


def _sq(h):
    return [[-h, -h], [h, -h], [h, h], [-h, h]]


def test_loft_shape_with_marked_sections_is_bit_for_bit_unchanged():
    def loft(**extra):
        return sdf_loft(
            [
                sdf_primitive("polygon_2d", vertices=_sq(2.0), **extra),
                sdf_primitive("polygon_2d", vertices=_sq(1.0), **extra),
            ],
            z=[-1.0, 1.0],
            interp="shape",
        )

    rng = np.random.default_rng(11)
    pts = rng.uniform(-3.0, 3.0, size=(400, 3))

    def field3(node):
        fn = make_sdf_closure(node, Part(name="t"))
        return np.asarray(fn(jnp.asarray(pts, dtype=float), jnp.zeros(0)))

    assert field3(loft()).tobytes() == field3(loft(curves=[[0, 2], [2, 2]])).tobytes()


def test_glsl_ignores_the_marks_on_a_revolved_polygon():
    def emit(**extra):
        poly = sdf_primitive(
            "polygon_2d", vertices=[[1, 0], [2, 0], [3, 1], [3, 2], [2, 3], [1, 3]], **extra
        )
        tree = sdf_2d_to_3d("revolution", poly)
        part = Part(name="t", materials=[MaterialRegion(1, "m", tree)])
        return emit_glsl(part).scene_source

    assert emit() == emit(curves=[[1, 3]])
