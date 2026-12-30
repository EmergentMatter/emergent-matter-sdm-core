"""A material partition names one owner per point: the last region that includes it.

A region includes its zero surface, and document order alone decides between regions that include
a point. Free and relation-defined parameters stay live through the free vector, a compiled query
keeps its own snapshot of the Part, and its regional fields carry the compiled closures' values and
derivatives unchanged.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import math
from collections.abc import Callable, Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from software_defined_matter import (
    MaterialRegion,
    Param,
    Part,
    extensions,
    sdf_op,
    sdf_primitive,
    sdf_transform,
)
from software_defined_matter.dsl.expr import expr_binop, expr_num, expr_param
from software_defined_matter.material_partition import (
    INDETERMINATE,
    OUTSIDE,
    MaterialPartitionEval,
    compile_material_partition,
    owner_from_fields,
)
from software_defined_matter.model import sdf_extension
from software_defined_matter.sdf.bbox import stored_bbox_status

# The partition is declared for 64-bit JAX on the CPU.
jax.config.update("jax_enable_x64", True)

#: The derivative comparisons' tolerance, componentwise and relative to max(1, |expected|): the
#: fixtures are closed forms, so a correct derivative differs from them only by float64 roundoff.
D_DERIVATIVE_RTOL = 1e-12


def _sphere(radius: Any, center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    tree = sdf_primitive("sphere", r=radius)
    return sdf_transform("translate", tree, t=list(center)) if any(center) else tree


def _box_along_x(center: float, half_width: float) -> dict:
    tree = sdf_primitive("box", b=[half_width, 1.0, 1.0])
    return sdf_transform("translate", tree, t=[center, 0.0, 0.0])


def _part(regions: list[tuple[int, str, dict]], params: tuple[Param, ...] = ()) -> Part:
    return Part(
        name="partition",
        params={param.name: param for param in params},
        materials=[MaterialRegion(material_id, name, tree) for material_id, name, tree in regions],
    )


def _points(rows: Any) -> Any:
    return jnp.asarray(rows, dtype=jnp.float64)


def _owners(query: MaterialPartitionEval, rows: Any, free_vec: Any = None) -> list[int]:
    """The owners at a batch of points, required to agree eager, jitted and point by point."""
    points = _points(rows)
    eager = query.owner(points, free_vec=free_vec)
    jitted = jax.jit(lambda p, v: query.owner(p, free_vec=v))(points, free_vec)
    pointwise = jax.vmap(lambda p: query.owner(p, free_vec=free_vec))(points)
    assert _same_bits(jitted, eager)
    assert _same_bits(pointwise, eager)
    return np.asarray(eager).tolist()


def _same_bits(a: Any, b: Any) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _within_tolerance(actual: Any, expected: Any) -> bool:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    bound = D_DERIVATIVE_RTOL * np.maximum(1.0, np.abs(expected))
    return actual.shape == expected.shape and bool(np.all(np.abs(actual - expected) <= bound))


@contextlib.contextmanager
def _without_x64() -> Iterator[None]:
    jax.config.update("jax_enable_x64", False)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", True)


def _nested(order: tuple[str, ...] = ("A", "B")) -> Part:
    """A large sphere A with the larger material ID, and a small sphere B inside it."""
    regions = {"A": (2, "A", _sphere(3.0)), "B": (1, "B", _sphere(1.0))}
    return _part([regions[key] for key in order])


def _overlapping_boxes(order: tuple[str, ...]) -> Part:
    """Box A spans x in [-2, 1] and box B spans x in [-1, 2]; they overlap around the origin."""
    regions = {
        "A": (1, "A", _box_along_x(-0.5, 1.5)),
        "B": (2, "B", _box_along_x(0.5, 1.5)),
    }
    return _part([regions[key] for key in order])


def _twins() -> Part:
    """Two identical spheres, so their interiors and zero surfaces coincide."""
    return _part([(1, "first", _sphere(2.0)), (2, "second", _sphere(2.0))])


def _live() -> Part:
    """Three free parameters and a relation, each moving one region across a fixed point."""
    params = (
        Param("w", 3.0, free=True, bounds=(0.5, 4.0), unit="mm"),
        Param("a", 0.75, free=True, bounds=(0.25, 2.0), unit="mm"),
        Param("t", 6.0, free=True, bounds=(-8.0, 8.0), unit="mm"),
        Param("r", unit="mm", expr=expr_binop("*", expr_num(2.0), expr_param("a"))),
    )
    ball = sdf_transform("translate", _sphere({"$ref": "r"}), t=[0.0, 10.0, 0.0])
    bead = sdf_transform("translate", _sphere(0.5), t=[{"$ref": "t"}, -10.0, 0.0])
    box = sdf_primitive("box", b=[{"$ref": "w"}, 0.5, 0.5])
    return _part([(1, "box", box), (2, "ball", ball), (3, "bead", bead)], params)


#: A fixed point for each of the live fixture's regions: the box's face, the ball's and the bead's.
LIVE_POINTS = [[1.5, 0.0, 0.0], [0.0, 11.5, 0.0], [2.0, -10.0, 0.0]]
#: Free values (w, a, t), each unequal to the others and to its compile-time value, and the owners.
LIVE_CASES = [
    ([2.0, 1.0, 2.25], [0, 1, 2]),
    ([1.25, 0.5, 3.0], [OUTSIDE, OUTSIDE, OUTSIDE]),
]


def _translated_ball() -> Part:
    """A sphere of radius 2a translated by t along x; at (3, 0, 0), a = 1 and t = 0.5 it is 0.5."""
    params = (
        Param("a", 1.0, free=True, bounds=(0.25, 4.0), unit="mm"),
        Param("t", 0.5, free=True, bounds=(-5.0, 5.0), unit="mm"),
        Param("r", unit="mm", expr=expr_binop("*", expr_num(2.0), expr_param("a"))),
    )
    tree = sdf_transform("translate", _sphere({"$ref": "r"}), t=[{"$ref": "t"}, 0.0, 0.0])
    return _part([(1, "ball", tree)], params)


BALL_POINT = jnp.asarray([3.0, 0.0, 0.0])
BALL_VECTOR = jnp.asarray([1.0, 0.5])
BALL_VECTOR_TANGENT = jnp.asarray([0.3, -0.7])
BALL_POINT_TANGENT = jnp.asarray([0.2, -0.4, 0.5])
BALL_COTANGENT = jnp.asarray([1.7])
#: The field's closed-form derivatives at the sample: d/da = -2, d/dt = -1, d/dpoint = (1, 0, 0).
BALL_GRADIENT_VECTOR = np.array([-2.0, -1.0])
BALL_GRADIENT_POINT = np.array([1.0, 0.0, 0.0])


def _closures(query: MaterialPartitionEval) -> Callable[[Any, Any], Any]:
    """The query's own region closures, stacked, called directly."""
    return lambda points, free_vec: jnp.stack([fn(points, free_vec) for fn in query._regions])


# ---------------------------------------------------------------------------
# Ownership
# ---------------------------------------------------------------------------


def test_a_region_owns_its_interior_and_its_zero_surface() -> None:
    query = compile_material_partition(_part([(1, "solid", _sphere(2.0))]))
    assert _owners(query, [[0, 0, 0], [2, 0, 0], [3, 0, 0]]) == [0, 0, OUTSIDE]


def test_disjoint_regions_each_own_their_interior() -> None:
    left, right = _sphere(1.0, (-3.0, 0.0, 0.0)), _sphere(1.0, (3.0, 0.0, 0.0))
    query = compile_material_partition(_part([(1, "left", left), (2, "right", right)]))
    assert _owners(query, [[-3, 0, 0], [3, 0, 0], [0, 0, 0]]) == [0, 1, OUTSIDE]


def test_the_later_of_two_nested_regions_owns_their_shared_interior() -> None:
    query = compile_material_partition(_nested(("A", "B")))
    assert query.material_ids == (2, 1)
    assert _owners(query, [[0, 0, 0], [2, 0, 0]]) == [1, 0]


def test_reversing_the_document_order_hands_the_shared_interior_to_the_other_region() -> None:
    query = compile_material_partition(_nested(("B", "A")))
    assert query.material_ids == (1, 2)
    assert _owners(query, [[0, 0, 0], [2, 0, 0]]) == [1, 1]


@pytest.mark.parametrize("order", [("A", "B"), ("B", "A")], ids=["A first", "B first"])
def test_overlapping_regions_resolve_by_document_order(order: tuple[str, ...]) -> None:
    query = compile_material_partition(_overlapping_boxes(order))
    assert query.region_names == order
    assert _owners(query, [[0, 0, 0]]) == [1]


def test_a_later_zero_surface_and_coincident_regions_go_to_the_later_region() -> None:
    nested = compile_material_partition(_nested(("A", "B")))
    assert _owners(nested, [[1, 0, 0]]) == [1]
    twins = compile_material_partition(_twins())
    assert _owners(twins, [[0, 0, 0], [2, 0, 0], [10, 0, 0]]) == [1, 1, OUTSIDE]


def test_regions_that_share_a_material_id_and_name_stay_distinct() -> None:
    left, right = _sphere(1.0, (-3.0, 0.0, 0.0)), _sphere(1.0, (3.0, 0.0, 0.0))
    query = compile_material_partition(_part([(5, "Cu", left), (5, "Cu", right)]))
    assert query.material_ids == (5, 5)
    assert query.region_names == ("Cu", "Cu")
    assert _owners(query, [[-3, 0, 0], [3, 0, 0]]) == [0, 1]


def test_shared_zeros_overlaps_small_positive_fields_and_minus_infinity_follow_the_rule() -> None:
    twins = compile_material_partition(_twins())
    assert _owners(twins, [[2, 0, 0], [0, 0, 0]]) == [1, 1]
    lone = compile_material_partition(_part([(1, "lone", _sphere(2.0))]))
    assert _owners(lone, [[2.001, 0, 0]]) == [OUTSIDE]
    huge = (Param("huge", math.inf, unit="mm"),)
    regions = [
        (1, "all", _sphere({"$ref": "huge"})),
        (2, "one", _sphere(1.0, (2.0, 0.0, 0.0))),
    ]
    mixed = compile_material_partition(_part(regions, huge))
    fields = np.asarray(mixed.fields(_points([[0, 0, 0]])))
    assert np.isneginf(fields[0, 0])
    assert fields[1, 0] == pytest.approx(1.0, abs=0.0)  # |(-2, 0, 0)| - 1 is exactly one
    assert _owners(mixed, [[0, 0, 0]]) == [0]


# ---------------------------------------------------------------------------
# Live parameters and the snapshot
# ---------------------------------------------------------------------------


def test_free_and_relation_defined_parameters_move_ownership_without_recompiling() -> None:
    query = compile_material_partition(_live())
    assert query.free_names == ("w", "a", "t")
    owner = jax.jit(lambda points, free_vec: query.owner(points, free_vec=free_vec))
    for free_values, expected in LIVE_CASES:
        vector = jnp.asarray(free_values)
        assert _owners(query, LIVE_POINTS, free_vec=vector) == expected
        assert np.asarray(owner(_points(LIVE_POINTS), vector)).tolist() == expected


def test_the_live_fixture_would_catch_the_defaults_or_a_reordered_vector() -> None:
    query = compile_material_partition(_live())
    for free_values, expected in LIVE_CASES:
        assert _owners(query, LIVE_POINTS) != expected
        swapped = [free_values[1], free_values[0], free_values[2]]
        assert _owners(query, LIVE_POINTS, free_vec=jnp.asarray(swapped)) != expected


def _snapshot_part() -> Part:
    params = (
        Param("f", 1.0, unit="mm"),
        Param("b", 2.0, free=True, bounds=(0.5, 3.0), unit="mm"),
        Param("g", unit="mm", expr=expr_binop("*", expr_num(2.0), expr_param("b"))),
    )
    shell = sdf_transform("translate", _sphere({"$ref": "g"}), t=[5.0, 0.0, 0.0])
    return _part([(1, "core", _sphere({"$ref": "f"})), (2, "shell", shell)], params)


def test_a_compiled_partition_keeps_its_snapshot_when_the_part_changes() -> None:
    part = _snapshot_part()
    query = compile_material_partition(part)
    points = _points([[0.5, 0, 0], [8.5, 0, 0], [20, 0, 0]])

    def evaluate() -> list[Any]:
        return [
            query.owner(points),
            query.fields(points),
            jax.jit(query.owner)(points),
            jax.jit(query.fields)(points),
        ]

    before = evaluate()
    assert np.asarray(before[0]).tolist() == [0, 1, OUTSIDE]
    part.params["f"].value = 0.25
    part.params["g"].expr = expr_binop("*", expr_num(0.5), expr_param("b"))
    part.params["b"].bounds = (2.5, 3.0)
    part.materials[0].sdf_tree["params"]["r"] = 30.0
    part.materials[0].material_id = 9
    part.materials[0].name = "edited"
    part.materials.reverse()
    for old, new in zip(before, evaluate(), strict=True):
        assert _same_bits(old, new)
    assert (query.region_names, query.material_ids) == (("core", "shell"), (1, 2))

    fresh = compile_material_partition(part)
    assert (fresh.region_names, fresh.material_ids) == (("shell", "edited"), (2, 9))
    with pytest.raises(ValueError, match="'b' = 2.0 is outside its bounds"):
        fresh.owner(points)
    assert np.asarray(fresh.owner(points, free_vec=jnp.asarray([2.75]))).tolist() == [
        1,
        1,
        1,
    ]


def test_the_public_metadata_cannot_be_written() -> None:
    query = compile_material_partition(_live())
    with pytest.raises(dataclasses.FrozenInstanceError):
        query.region_names = ("x", "y", "z")  # type: ignore[misc]
    vector = query.initial_free_vector()
    with pytest.raises(TypeError, match="immutable"):
        vector[0] = 9.0
    names = list(query.region_names)
    names[0] = "x"
    assert query.region_names == ("box", "ball", "bead")
    assert _same_bits(query.initial_free_vector(), jnp.asarray([3.0, 0.75, 6.0]))


# ---------------------------------------------------------------------------
# Shapes and transformations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape",
    [(3,), (6, 3), (2, 3, 3), (0, 3)],
    ids=["one point", "batch", "grid", "empty"],
)
def test_owner_and_fields_follow_the_leading_shape_of_the_points(
    shape: tuple[int, ...],
) -> None:
    query = compile_material_partition(_nested(("A", "B")))
    points = _points(np.random.default_rng(7).uniform(-4.0, 4.0, size=shape))
    owner, fields = query.owner(points), query.fields(points)
    assert owner.dtype == jnp.int64 and owner.shape == shape[:-1]
    assert fields.dtype == jnp.float64 and fields.shape == (2,) + shape[:-1]


def test_single_permuted_jitted_and_vmapped_evaluations_agree_with_the_batch() -> None:
    query = compile_material_partition(_nested(("A", "B")))
    points = _points(np.random.default_rng(11).uniform(-4.0, 4.0, size=(8, 3)))
    owner, fields = query.owner(points), query.fields(points)
    for i in range(points.shape[0]):
        assert _same_bits(query.owner(points[i]), owner[i])
        assert _same_bits(query.fields(points[i]), fields[:, i])
    order = jnp.asarray([3, 0, 7, 1, 6, 2, 5, 4])
    assert _same_bits(query.owner(points[order]), owner[order])
    assert _same_bits(query.fields(points[order]), fields[:, order])
    assert _same_bits(jax.jit(query.owner)(points), owner)
    assert _same_bits(jax.jit(query.fields)(points), fields)
    assert _same_bits(jax.vmap(query.owner)(points), owner)
    assert _same_bits(jax.vmap(query.fields)(points).T, fields)


# ---------------------------------------------------------------------------
# Admission and refusal
# ---------------------------------------------------------------------------


def test_a_part_without_regions_is_refused_at_compile() -> None:
    with pytest.raises(ValueError, match="has no material regions"):
        compile_material_partition(_part([]))


def test_32_bit_jax_is_refused_at_compile_and_at_every_entry() -> None:
    query = compile_material_partition(_nested())
    points = np.zeros((1, 3))
    with _without_x64():
        with pytest.raises(ValueError, match="requires 64-bit JAX"):
            compile_material_partition(_nested())
        for entry in (query.owner, query.fields):
            with pytest.raises(ValueError, match="requires 64-bit JAX"):
                entry(points)
            with pytest.raises(ValueError, match="requires 64-bit JAX"):
                jax.jit(entry)(points)


def test_a_backend_other_than_the_cpu_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    with pytest.raises(ValueError, match="declared for the CPU, not 'gpu'"):
        compile_material_partition(_nested())


@pytest.mark.parametrize("transformed", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    ("points", "free_values", "error", "message"),
    [
        (
            np.zeros((1, 2)),
            [3.0, 0.75, 6.0],
            ValueError,
            r"points must have shape \(\.\.\., 3\)",
        ),
        (
            np.zeros((1, 3), np.float32),
            [3.0, 0.75, 6.0],
            TypeError,
            "points must be float64",
        ),
        (
            np.zeros((1, 3), np.int64),
            [3.0, 0.75, 6.0],
            TypeError,
            "points must be float64",
        ),
        (np.zeros((1, 3)), [3.0, 0.75], ValueError, r"free_vec must have shape \(3,\)"),
        (
            np.zeros((1, 3)),
            np.float32([3, 0.75, 6]),
            TypeError,
            "free_vec must be float64",
        ),
    ],
    ids=[
        "2-D points",
        "float32 points",
        "integer points",
        "short vector",
        "float32 vector",
    ],
)
def test_points_and_vectors_of_the_wrong_shape_or_dtype_are_refused_at_each_entry(
    points: Any,
    free_values: Any,
    error: type[Exception],
    message: str,
    transformed: bool,
) -> None:
    query = compile_material_partition(_live())
    for entry in (query.owner, query.fields):

        def call(p: Any, v: Any, entry: Callable[..., Any] = entry) -> Any:
            return entry(p, free_vec=v)

        with pytest.raises(error, match=message):
            (jax.jit(call) if transformed else call)(points, np.asarray(free_values))


def test_a_point_that_is_not_finite_is_indeterminate_and_leaves_the_others_alone() -> None:
    query = compile_material_partition(_nested())
    good = _points([[0, 0, 0], [2, 0, 0]])
    for value in (math.nan, math.inf, -math.inf):
        points = _points([[0, 0, 0], [value, 0, 0], [2, 0, 0]])
        fields = query.fields(points)
        assert np.asarray(query.owner(points)).tolist() == [1, INDETERMINATE, 0]
        assert bool(jnp.all(jnp.isnan(fields[:, 1])))
        assert _same_bits(fields[:, jnp.asarray([0, 2])], query.fields(good))


def _with_a_nan_region(nan_first: bool) -> Part:
    params = (Param("q", math.nan, unit="mm"),)
    nan_region, solid = (1, "nan", _sphere({"$ref": "q"})), (2, "solid", _sphere(2.0))
    return _part([nan_region, solid] if nan_first else [solid, nan_region], params)


@pytest.mark.parametrize("nan_first", [True, False], ids=["earlier region", "later region"])
def test_a_nan_regional_field_makes_the_owner_indeterminate_with_no_fallback(
    nan_first: bool,
) -> None:
    query = compile_material_partition(_with_a_nan_region(nan_first))
    points = _points([[0, 0, 0], [5, 0, 0]])
    assert _owners(query, points) == [INDETERMINATE, INDETERMINATE]
    direct = _closures(query)(points, query.initial_free_vector())
    assert _same_bits(query.fields(points), direct)


def _with_infinite_fields(order: tuple[str, ...]) -> Part:
    params = (
        Param("huge", math.inf, unit="mm"),
        Param("negative", -math.inf, unit="mm"),
    )
    regions = {
        "minus": (1, "minus infinity", _sphere({"$ref": "huge"})),
        "plus": (2, "plus infinity", _sphere({"$ref": "negative"})),
    }
    return _part([regions[key] for key in order], params)


def test_minus_infinity_is_eligible_and_plus_infinity_is_not() -> None:
    point = _points([[0, 0, 0]])
    query = compile_material_partition(_with_infinite_fields(("minus", "plus")))
    fields = np.asarray(query.fields(point))
    assert np.isneginf(fields[0, 0]) and np.isposinf(fields[1, 0])
    assert _owners(query, point) == [0]
    assert _owners(compile_material_partition(_with_infinite_fields(("plus", "minus"))), point) == [
        1
    ]
    assert _owners(compile_material_partition(_with_infinite_fields(("plus",))), point) == [OUTSIDE]


@pytest.mark.parametrize(
    ("free_values", "expected"),
    [
        ([4.0, 2.0, 8.0], [0, 1, OUTSIDE]),
        ([0.5, 0.25, -8.0], [OUTSIDE, OUTSIDE, OUTSIDE]),
    ],
    ids=["upper bounds", "lower bounds"],
)
def test_a_free_value_at_its_bound_is_admitted(
    free_values: list[float], expected: list[int]
) -> None:
    query = compile_material_partition(_live())
    assert _owners(query, LIVE_POINTS, free_vec=jnp.asarray(free_values)) == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (4.5, "'w' = 4.5 is outside its bounds"),
        (math.nan, "'w' is not finite"),
        (math.inf, "'w' is not finite"),
    ],
    ids=["outside", "nan", "inf"],
)
def test_an_invalid_free_value_raises_eagerly_and_is_indeterminate_when_transformed(
    value: float, message: str
) -> None:
    query = compile_material_partition(_live())
    points, vector = _points(LIVE_POINTS), jnp.asarray([value, 1.0, 2.25])
    for entry in (query.owner, query.fields):
        with pytest.raises(ValueError, match=message):
            entry(points, free_vec=vector)
    owner = jax.jit(lambda p, v: query.owner(p, free_vec=v))(points, vector)
    fields = jax.jit(lambda p, v: query.fields(p, free_vec=v))(points, vector)
    assert np.asarray(owner).tolist() == [INDETERMINATE] * 3
    assert bool(jnp.all(jnp.isnan(fields)))
    vectors = jnp.stack([vector, jnp.asarray(LIVE_CASES[0][0])])
    batched = jax.vmap(lambda v: query.owner(points, free_vec=v))(vectors)
    assert np.asarray(batched).tolist() == [[INDETERMINATE] * 3, LIVE_CASES[0][1]]


# ---------------------------------------------------------------------------
# The relation to export's overlap-resolved fields
# ---------------------------------------------------------------------------


def _effective(fields: Any) -> Any:
    """Export's resolved field of region r, max(d_r, -d_s for every later s), from the fields."""
    fields = np.asarray(fields)
    effective = fields.copy()
    for r in range(fields.shape[0] - 1):
        effective[r] = np.maximum(fields[r], np.max(-fields[r + 1 :], axis=0))
    return effective


def _export_cases() -> Iterator[tuple[MaterialPartitionEval, Any, Any]]:
    left, right = _sphere(1.0, (-3.0, 0.0, 0.0)), _sphere(1.0, (3.0, 0.0, 0.0))
    yield (
        compile_material_partition(_part([(1, "solid", _sphere(2.0))])),
        [[0, 0, 0], [2, 0, 0], [3, 0, 0]],
        None,
    )
    yield (
        compile_material_partition(_part([(1, "l", left), (2, "r", right)])),
        [[-3, 0, 0], [3, 0, 0], [0, 0, 0]],
        None,
    )
    for order in (("A", "B"), ("B", "A")):
        yield (
            compile_material_partition(_nested(order)),
            [[0, 0, 0], [2, 0, 0], [1, 0, 0]],
            None,
        )
        yield compile_material_partition(_overlapping_boxes(order)), [[0, 0, 0]], None
    yield compile_material_partition(_twins()), [[0, 0, 0], [2, 0, 0], [10, 0, 0]], None
    yield (
        compile_material_partition(_part([(5, "Cu", left), (5, "Cu", right)])),
        [[-3, 0, 0], [3, 0, 0]],
        None,
    )
    live = compile_material_partition(_live())
    for free_values, _ in LIVE_CASES:
        yield live, LIVE_POINTS, jnp.asarray(free_values)


def test_the_owner_agrees_with_exports_overlap_resolved_fields() -> None:
    n_checked = 0
    for query, rows, free_vec in _export_cases():
        fields = np.asarray(query.fields(_points(rows), free_vec=free_vec))
        owners = np.asarray(query.owner(_points(rows), free_vec=free_vec))
        effective = _effective(fields)
        for point in range(fields.shape[1]):
            d, e, owner = fields[:, point], effective[:, point], int(owners[point])
            assert not np.any(np.isnan(d))
            if owner >= 0:
                assert e[owner] <= 0
            for r in range(len(d)):
                if e[r] <= 0 and np.all(d[r + 1 :] != 0):
                    assert owner == r
            if np.all(d != 0):
                assert set(np.flatnonzero(e <= 0).tolist()) == ({owner} if owner >= 0 else set())
            n_checked += 1
    assert n_checked == 25


def test_a_later_negative_field_removes_an_apparent_tie_at_a_zero_surface() -> None:
    regions = [
        (1, "unit", _sphere(1.0)),
        (2, "touching", _sphere(2.0, (2.0, 0.0, 0.0))),
        (3, "unit again", _sphere(1.0)),
    ]
    query = compile_material_partition(_part(regions))
    fields = np.asarray(query.fields(_points([[0, 0, 0]])))[:, 0]
    assert fields.tolist() == [-1.0, 0.0, -1.0]
    assert _effective(fields[:, None])[:, 0].tolist() == [1.0, 1.0, -1.0]
    assert _owners(query, [[0, 0, 0]]) == [2]


# ---------------------------------------------------------------------------
# The fields are the closures' own values and derivatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transformed", [False, True], ids=["eager", "jit"])
def test_the_fields_are_the_closures_values_bit_for_bit(transformed: bool) -> None:
    query = compile_material_partition(_translated_ball())
    points = _points([[3, 0, 0], [0.5, 1.0, -0.25], [-1.0, 2.0, 0.5]])

    def wrapped(p: Any, v: Any) -> Any:
        return query.fields(p, free_vec=v)

    direct = _closures(query)
    if transformed:
        wrapped, direct = jax.jit(wrapped), jax.jit(direct)
    assert _same_bits(wrapped(points, BALL_VECTOR), direct(points, BALL_VECTOR))
    assert _within_tolerance(wrapped(BALL_POINT, BALL_VECTOR), [0.5])


@pytest.mark.parametrize("transformed", [False, True], ids=["eager", "jit"])
def test_free_vector_derivatives_of_the_fields_are_the_closures(
    transformed: bool,
) -> None:
    query = compile_material_partition(_translated_ball())
    direct = _closures(query)

    def jvp(f: Callable[[Any], Any]) -> Any:
        return jax.jvp(f, (BALL_VECTOR,), (BALL_VECTOR_TANGENT,))[1]

    def vjp(f: Callable[[Any], Any]) -> Any:
        return jax.vjp(f, BALL_VECTOR)[1](BALL_COTANGENT)[0]

    def wrapped(v: Any) -> Any:
        return query.fields(BALL_POINT, free_vec=v)

    def closure(v: Any) -> Any:
        return direct(BALL_POINT, v)

    for derivative, expected in (
        (jvp, [BALL_GRADIENT_VECTOR @ np.asarray(BALL_VECTOR_TANGENT)]),
        (vjp, float(BALL_COTANGENT[0]) * BALL_GRADIENT_VECTOR),
    ):
        apply = jax.jit(derivative, static_argnums=0) if transformed else derivative
        actual = apply(wrapped)
        assert _within_tolerance(actual, apply(closure))
        assert _within_tolerance(actual, expected)


@pytest.mark.parametrize("transformed", [False, True], ids=["eager", "jit"])
def test_point_derivatives_of_the_fields_are_the_closures(transformed: bool) -> None:
    query = compile_material_partition(_translated_ball())
    direct = _closures(query)

    def jvp(f: Callable[[Any], Any]) -> Any:
        return jax.jvp(f, (BALL_POINT,), (BALL_POINT_TANGENT,))[1]

    def vjp(f: Callable[[Any], Any]) -> Any:
        return jax.vjp(f, BALL_POINT)[1](BALL_COTANGENT)[0]

    def wrapped(p: Any) -> Any:
        return query.fields(p, free_vec=BALL_VECTOR)

    def closure(p: Any) -> Any:
        return direct(p, BALL_VECTOR)

    for derivative, expected in (
        (jvp, [BALL_GRADIENT_POINT @ np.asarray(BALL_POINT_TANGENT)]),
        (vjp, float(BALL_COTANGENT[0]) * BALL_GRADIENT_POINT),
    ):
        apply = jax.jit(derivative, static_argnums=0) if transformed else derivative
        actual = apply(wrapped)
        assert _within_tolerance(actual, apply(closure))
        assert _within_tolerance(actual, expected)


# ---------------------------------------------------------------------------
# Invalid samples cannot alter the admitted samples' derivatives
# ---------------------------------------------------------------------------


def _translated_cone() -> Part:
    """A supported cone whose apex is at the origin.

    The value path evaluates a rejected sample there before masking it.
    """
    tree = sdf_transform(
        "translate",
        sdf_primitive("cone", c=[0.6, 0.8], h=2.0),
        t=[{"$ref": "t"}, 0.0, 0.0],
    )
    return _part([(1, "cone", tree)], (Param("t", 0.0, free=True, bounds=(-1.0, 1.0)),))


@pytest.mark.parametrize("transformed", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("pointwise", [False, True], ids=["batch", "pointwise-vmap"])
def test_nonfinite_samples_preserve_admitted_field_values_and_derivatives(
    transformed: bool, pointwise: bool
) -> None:
    query = compile_material_partition(_translated_cone())
    good = _points([[3.0, 1.0, 1.0], [4.0, 2.0, 1.0]])
    vector = jnp.asarray([0.0], dtype=jnp.float64)
    indices = jnp.asarray([0, 2])
    point_dot = _points([[0.3, -0.2, 0.1], [0.7, -0.8, 0.9], [-0.1, 0.5, -0.3]])
    vector_dot = jnp.asarray([0.4], dtype=jnp.float64)
    cotangent = jnp.asarray([[1.7, -0.3]], dtype=jnp.float64)
    # Both finite points are on the smooth side-distance branch: 0.8*rho + 0.6*z.
    rho = np.sqrt(np.sum(np.asarray(good)[:, :2] ** 2, axis=1))
    point_gradient = np.column_stack(
        (
            0.8 * np.asarray(good)[:, 0] / rho,
            0.8 * np.asarray(good)[:, 1] / rho,
            [0.6, 0.6],
        )
    )
    free_gradient = -point_gradient[:, 0]
    expected_jvp = (
        np.sum(point_gradient * np.asarray(point_dot)[[0, 2]], axis=1)
        + free_gradient * float(vector_dot[0])
    )[None, :]
    expected_point_vjp = np.zeros((3, 3), dtype=np.float64)
    expected_point_vjp[[0, 2]] = point_gradient * np.asarray(cotangent)[0, :, None]
    expected_vector_vjp = np.array([np.sum(free_gradient * np.asarray(cotangent)[0])])

    def selected(p: Any, v: Any) -> Any:
        if pointwise:
            fields = jax.vmap(lambda point: query.fields(point, free_vec=v))(p).T
        else:
            fields = query.fields(p, free_vec=v)
        return fields[:, indices]

    def compact(p: Any, v: Any) -> Any:
        return _closures(query)(p, v)

    def derivatives(p: Any, v: Any) -> tuple[Any, Any, Any]:
        tangent = jax.jvp(selected, (p, v), (point_dot, vector_dot))[1]
        point_vjp, vector_vjp = jax.vjp(selected, p, v)[1](cotangent)
        return tangent, point_vjp, vector_vjp

    evaluate = jax.jit(selected) if transformed else selected
    reference = jax.jit(compact) if transformed else compact
    differentiate = jax.jit(derivatives) if transformed else derivatives
    for invalid in (math.nan, math.inf, -math.inf):
        points = _points([[3.0, 1.0, 1.0], [invalid, 0.0, 0.0], [4.0, 2.0, 1.0]])
        assert _same_bits(evaluate(points, vector), reference(good, vector))
        tangent, point_vjp, vector_vjp = differentiate(points, vector)
        assert _within_tolerance(tangent, expected_jvp)
        assert _within_tolerance(point_vjp, expected_point_vjp)
        assert _within_tolerance(vector_vjp, expected_vector_vjp)


@pytest.mark.parametrize("transformed", [False, True], ids=["eager", "jit"])
def test_nonfinite_sample_isolation_survives_parameter_vmap(transformed: bool) -> None:
    query = compile_material_partition(_translated_cone())
    points = _points([[3.0, 1.0, 1.0], [math.nan, 0.0, 0.0], [4.0, 2.0, 1.0]])
    good = points[jnp.asarray([0, 2])]
    vectors = jnp.asarray([[0.0], [0.25]], dtype=jnp.float64)
    tangent = jnp.asarray([[0.3], [-0.7]], dtype=jnp.float64)
    cotangent = jnp.asarray([[1.7, -0.3], [-0.2, 0.9]], dtype=jnp.float64)

    def mixed(vs: Any) -> Any:
        return jax.vmap(lambda v: query.fields(points, free_vec=v)[0, jnp.asarray([0, 2])])(vs)

    def compact(vs: Any) -> Any:
        return jax.vmap(lambda v: _closures(query)(good, v)[0])(vs)

    def derivatives(vs: Any) -> tuple[Any, Any, Any, Any]:
        return (
            jax.jvp(mixed, (vs,), (tangent,))[1],
            jax.jvp(compact, (vs,), (tangent,))[1],
            jax.vjp(mixed, vs)[1](cotangent)[0],
            jax.vjp(compact, vs)[1](cotangent)[0],
        )

    apply = jax.jit(derivatives) if transformed else derivatives
    actual_jvp, expected_jvp, actual_vjp, expected_vjp = apply(vectors)
    assert _within_tolerance(actual_jvp, expected_jvp)
    assert _within_tolerance(actual_vjp, expected_vjp)


def _runs_point_by_point(jaxpr: Any) -> bool:
    """Whether a program always walks the points one at a time, and not in a branch alone."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            return True
        if eqn.primitive.name != "cond":
            inner = (getattr(p, "jaxpr", p) for p in eqn.params.values())
            if any(hasattr(p, "eqns") and _runs_point_by_point(p) for p in inner):
                return True
    return False


def test_a_batch_of_free_vectors_does_not_walk_the_points_one_by_one() -> None:
    """A condition that differs from vector to vector would run both of its branches."""
    query = compile_material_partition(_live())
    points = _points(LIVE_POINTS)

    def slopes(vectors: Any) -> Any:
        return jax.vmap(jax.grad(lambda v: jnp.sum(query.fields(points, free_vec=v))))(vectors)

    vectors = _points([vector for vector, _ in LIVE_CASES])
    assert not _runs_point_by_point(jax.make_jaxpr(slopes)(vectors).jaxpr)
    assert _runs_point_by_point(jax.make_jaxpr(lambda p: jax.lax.map(jnp.sum, p))(points).jaxpr)


def test_an_invalid_vector_in_a_batch_leaves_the_slopes_of_the_others_alone() -> None:
    """Its own are 0, by the vector and by the points."""
    query = compile_material_partition(_live())
    points = _points(LIVE_POINTS)

    def slopes(fields: Any, vectors: Any) -> Any:
        total = jax.grad(lambda p, v: jnp.sum(fields(p, v)), argnums=(0, 1))
        return jax.vmap(total, in_axes=(None, 0))(points, vectors)

    invalid = [[99.0, 1.0, 2.0], [math.nan, 1.0, 2.0]]
    vectors = _points([*(vector for vector, _ in LIVE_CASES), *invalid])
    fields = jax.vmap(lambda v: query.fields(points, free_vec=v))(vectors)
    assert jnp.isnan(fields).all(axis=(1, 2)).tolist() == [False, False, True, True]
    alone = slopes(_closures(query), vectors[:2])
    batched = slopes(lambda p, v: query.fields(p, free_vec=v), vectors)
    for slope, expected in zip(batched, alone, strict=True):
        assert _within_tolerance(slope[:2], expected)
        assert np.array_equal(slope[2:], np.zeros_like(slope[2:]))


def test_guarded_fields_keep_empty_and_all_invalid_point_shapes() -> None:
    query = compile_material_partition(_translated_cone())
    for leading in ((), (2,), (2, 2), (0,), (2, 0)):
        points = jnp.full(leading + (3,), jnp.nan, dtype=jnp.float64)
        for fields_call, owner_call in (
            (query.fields, query.owner),
            (jax.jit(query.fields), jax.jit(query.owner)),
        ):
            fields, owner = fields_call(points), owner_call(points)
            assert fields.shape == (1,) + leading and fields.dtype == jnp.float64
            assert owner.shape == leading and owner.dtype == jnp.int64
            assert bool(jnp.all(jnp.isnan(fields)))
            assert bool(jnp.all(owner == INDETERMINATE))


def test_free_vector_admission_distinguishes_concrete_and_traced_captures() -> None:
    query = compile_material_partition(_live())
    points = _points(LIVE_POINTS)
    invalid_jax = jnp.asarray([4.5, 1.0, 2.25], dtype=jnp.float64)
    for entry in (query.owner, query.fields):
        with pytest.raises(ValueError, match="'w' = 4.5 is outside its bounds"):
            jax.jit(lambda p, entry=entry: entry(p, free_vec=invalid_jax))(points)
        # asarray stages this NumPy capture, so it follows the traced validity path.
        invalid_numpy = np.asarray([4.5, 1.0, 2.25], dtype=np.float64)
        result = jax.jit(lambda p, entry=entry, vector=invalid_numpy: entry(p, free_vec=vector))(
            points
        )
        if entry == query.owner:
            assert bool(jnp.all(result == INDETERMINATE))
        else:
            assert bool(jnp.all(jnp.isnan(result)))
    part = _live()
    part.params["w"].value = 4.5
    invalid_default = compile_material_partition(part)
    for entry in (invalid_default.owner, invalid_default.fields):
        with pytest.raises(ValueError, match="'w' = 4.5 is outside its bounds"):
            jax.jit(entry)(points)


# ---------------------------------------------------------------------------
# A consumer's reads: the owner over the fields it reads, every point, any batch
# ---------------------------------------------------------------------------


def _rule(fields: Any) -> Any:
    """The ownership rule in NumPy: the last region whose field is at or below zero."""
    fields = np.asarray(fields)
    index = np.arange(fields.shape[0]).reshape((-1,) + (1,) * (fields.ndim - 1))
    last = np.max(np.where(fields <= 0, index, OUTSIDE), axis=0)
    return np.where(np.any(np.isnan(fields), axis=0), INDETERMINATE, last)


def _box_between(lo: float, hi: float) -> dict:
    """A box over [lo, hi] in x, its center and half width computed from the two ends."""
    tree = sdf_primitive("box", b=[(hi - lo) / 2.0, 1.0, 1.0])
    return sdf_transform("translate", tree, t=[(lo + hi) / 2.0, 0.0, 0.0])


def _shared_face_points() -> Any:
    """Points on the face x = 0.7 two abutting boxes share, at three places on it.

    The face itself first, then its four float64 neighbours on each side, then points 1e-15 to
    2e-9 to each side of it.
    """
    xs = [0.7]
    up = down = 0.7
    for _ in range(4):
        up, down = math.nextafter(up, math.inf), math.nextafter(down, -math.inf)
        xs += [up, down]
    xs += [0.7 + sign * offset for offset in (1e-15, 1e-12, 1e-9, 2e-9) for sign in (1.0, -1.0)]
    return _points([[x, y, z] for x in xs for y, z in ((0.0, 0.0), (0.3, -0.6), (-0.85, 0.4))])


def test_the_owner_is_the_rule_applied_to_the_fields_bit_for_bit_at_a_shared_face() -> None:
    query = compile_material_partition(
        _part([(1, "left", _box_between(0.2, 0.7)), (2, "right", _box_between(0.7, 3.7))])
    )
    points = _shared_face_points()
    for owner, fields in (
        (query.owner, query.fields),
        (jax.jit(query.owner), jax.jit(query.fields)),
        (jax.vmap(query.owner), lambda p: jax.vmap(query.fields)(p).T),
    ):
        values = fields(points)
        # The rule as a function, against the rule written apart, on the fields read this way.
        assert _same_bits(owner_from_fields(values), _rule(values))
        assert _same_bits(jax.jit(owner_from_fields)(values), _rule(values))
        assert _same_bits(owner(points), owner_from_fields(values))
    fields, owners = np.asarray(query.fields(points)), np.asarray(query.owner(points))
    # On the face itself roundoff leaves both fields above zero, so it reads OUTSIDE.
    assert bool(np.all(fields[:, :3] > 0)) and owners[:3].tolist() == [OUTSIDE] * 3
    # A zero band of 1e-9 would hand some of these points to another region.
    banded = np.max(np.where(fields <= 1e-9, np.arange(2)[:, None], OUTSIDE), axis=0)
    assert bool(np.any(banded != owners))


def test_the_film_over_a_hole_whose_cutter_starts_flush_with_a_face_has_an_owner() -> None:
    plate = sdf_primitive("box", b=[4.0, 4.0, 1.0])
    drill = sdf_transform(
        "translate", sdf_primitive("capped_cylinder", r=1.0, h=5.0), t=[0, 0, -4.0]
    )
    query = compile_material_partition(_part([(1, "plate", sdf_op("subtract", [plate, drill]))]))
    beside = 1e-3
    mouth = [[0.0, 0.0, z] for z in (1.0 - beside, 1.0, 1.0 + beside)]
    assert _owners(query, mouth) == [OUTSIDE, 0, OUTSIDE]


def test_a_stored_box_is_not_read_and_no_point_is_skipped() -> None:
    part = _part([(1, "solid", _sphere(2.0))])
    part.metadata["bbox"] = [[10.0, 10.0, 10.0], [11.0, 11.0, 11.0]]
    assert stored_bbox_status(part) == "unlabelled"
    query = compile_material_partition(part)
    rows = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 0.0, 2.0], [3.0, 0.0, 0.0]]
    assert not bool(np.any(np.all(np.asarray(rows) >= 10.0, axis=1)))  # none in the stored box
    assert _owners(query, rows) == [0, 0, 0, OUTSIDE]
    direct = _closures(query)(_points(rows), query.initial_free_vector())
    assert _same_bits(query.fields(_points(rows)), direct)


def test_a_batch_of_262144_points_is_one_call_and_equals_its_halves() -> None:
    query = compile_material_partition(_nested(("A", "B")))
    points = _points(np.random.default_rng(13).uniform(-4.0, 4.0, size=(262_144, 3)))
    owner, fields = query.owner(points), query.fields(points)
    assert owner.shape == (262_144,) and fields.shape == (2, 262_144)
    for part in (slice(0, 131_072), slice(131_072, 262_144)):
        assert _same_bits(query.owner(points[part]), owner[part])
        assert _same_bits(query.fields(points[part]), fields[:, part])


def test_owner_from_fields_follows_the_rule_on_handmade_fields_and_refuses_others() -> None:
    nan, inf = math.nan, math.inf
    fields = jnp.asarray(
        [
            [-1.0, 0.0, 1.0, -inf, 2.0, nan, 0.5, -0.0],
            [1.0, 0.0, -1.0, inf, 3.0, -1.0, 0.25, 1.0],
            [2.0, 5.0, 0.0, 1.0, 4.0, -1.0, 1e-300, 0.0],
        ]
    )
    owners = owner_from_fields(fields)
    assert np.asarray(owners).tolist() == [0, 1, 2, 0, OUTSIDE, INDETERMINATE, OUTSIDE, 2]
    assert _same_bits(owners, _rule(fields))
    assert _same_bits(owner_from_fields(fields.reshape(3, 2, 4)), owners.reshape(2, 4))
    assert owner_from_fields(fields[:, 0]).shape == ()
    with pytest.raises(TypeError, match="fields must be float64"):
        owner_from_fields(fields.astype(jnp.float32))
    for bad in (jnp.asarray(0.0), jnp.zeros((0, 4))):
        with pytest.raises(ValueError, match=r"fields must have shape \(R, \.\.\.\)"):
            owner_from_fields(bad)


def _compile_log(caplog: pytest.LogCaptureFixture, call: Callable[[], Any]) -> list[str]:
    """The compilations JAX logs while ``call`` runs."""
    caplog.clear()
    with jax.log_compiles(True):
        jax.block_until_ready(call())
    return [r.getMessage() for r in caplog.records if "ompil" in r.getMessage()]


def test_a_later_eager_call_taking_no_derivative_compiles_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    query = compile_material_partition(_translated_cone())
    points = _points(np.random.default_rng(17).uniform(-2.0, 2.0, size=(7, 3)))
    # The log sees a compilation: a function jitted here for the first time.
    assert _compile_log(caplog, lambda: jax.jit(lambda x: x * 3.0 + 1.25)(points))
    for entry in (query.owner, query.fields, lambda p: owner_from_fields(query.fields(p))):
        entry(points)  # the first call at this shape compiles what it needs
        assert _compile_log(caplog, lambda entry=entry: entry(points)) == []


def test_a_value_a_region_tree_holds_under_a_derivative_follows_the_guarded_closures() -> None:
    """A tree built inside a derivative holds its traced value, and the call follows the guard.

    The kind registered here holds ``h`` and evaluates sqrt(h |p|^2) - 1, whose derivative in ``h``
    is 0/0 at the origin, where the value path evaluates a rejected sample before masking it.
    """
    kind = "test.root_scaled_ball"

    def compile_kind(node: dict, ctx: Any) -> Callable[[Any, Any], Any]:
        held = node["payload"]["h"]
        return lambda p, free_vec: jnp.sqrt(held * jnp.sum(p * p, axis=-1)) - 1.0

    assert extensions.register_extension(
        extensions.ExtensionSpec(
            id=kind,
            versions=frozenset({1}),
            dim=3,
            compile=compile_kind,
            bbox=lambda node, ctx: ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
            max_rate=lambda node, ctx: math.inf,
        )
    )
    try:

        def total(h: Any, points: Any) -> Any:
            tree = sdf_extension(kind, 1, {"h": h}, sdf_primitive("sphere", r=1.0))
            fields = compile_material_partition(_part([(1, "held", tree)])).fields(points)
            return jnp.sum(jnp.where(jnp.isfinite(fields), fields, 0.0))

        # d/dh of sqrt(h |p|^2) at h = 1 is |p|/2: 1.0 and 0.75 at the two admitted points.
        expected = 1.75
        assert _within_tolerance(
            jax.grad(total)(1.0, _points([[2.0, 0, 0], [0, 1.5, 0]])), expected
        )
        for invalid in (math.nan, math.inf, -math.inf):
            points = _points([[2.0, 0.0, 0.0], [invalid, 0.0, 0.0], [0.0, 1.5, 0.0]])
            assert _within_tolerance(jax.grad(total)(1.0, points), expected)
    finally:
        extensions.unregister_extension(kind)
