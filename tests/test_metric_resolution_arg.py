"""A metric's own ``grid_resolution`` means what the same number means in the
part's metadata: cells along the longest axis of the sampling box.

The two spellings give the same number for every metric that samples a grid, and
the check that refuses a grid too coarse for the part judges the grid in use.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from software_defined_matter import (
    MaterialRegion,
    Param,
    Part,
    make_param_ref,
    sdf_op,
    sdf_primitive,
)
from software_defined_matter.dsl.expr import compile_expr, expr_binop, expr_metric

# Every built-in metric that samples a grid, with the arguments it needs.
SAMPLED_METRICS = {
    "volume": {},
    "surface_area": {},
    "mass": {"density": 7.8},
    "relative_density": {},
    "bbox_extent": {"axis": "z"},
    "centroid": {"axis": "x"},
    "max_value": {},
    "min_value": {},
}

R = make_param_ref("r")

# A cube, a long bar, and a bored plate: the longest axis is a different one each time.
SHAPES = {
    "cube": sdf_primitive("box", b=[R, R, R]),
    "long_bar": sdf_primitive("box", b=[2.5, 2.0, make_param_ref("long")]),
    "bored_plate": sdf_op(
        "subtract",
        [
            sdf_primitive("box", b=[make_param_ref("long"), 6.0, 1.5]),
            sdf_primitive("capped_cylinder", r=R, h=5.0),
        ],
    ),
}


def _part(tree, **metadata):
    return Part(
        name="p",
        params={
            "r": Param("r", 2.0, free=True, unit="mm"),
            "long": Param("long", 9.0, free=True, unit="mm"),
        },
        materials=[MaterialRegion(material_id=1, name="m", sdf_tree=tree)],
        metadata=metadata,
    )


def _value_and_slope(expr, part):
    vec = jnp.asarray(part.param_vector(), dtype=jnp.float32)
    value, slope = jax.value_and_grad(compile_expr(expr, part))(vec)
    return float(value), [float(s) for s in slope]


@pytest.mark.parametrize("count", [24, 65, 100])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("metric", SAMPLED_METRICS)
def test_the_argument_gives_the_same_number_as_the_metadata(metric, shape, count):
    args = SAMPLED_METRICS[metric]
    by_argument = _value_and_slope(
        expr_metric(metric, grid_resolution=count, **args), _part(SHAPES[shape])
    )
    by_metadata = _value_and_slope(
        expr_metric(metric, **args), _part(SHAPES[shape], grid_resolution=count)
    )
    assert by_argument == by_metadata


def test_two_metrics_in_one_expression_each_keep_their_own_grid():
    part = _part(SHAPES["bored_plate"])
    coarse = expr_metric("volume", grid_resolution=24)
    default = expr_metric("volume")
    both, _ = _value_and_slope(expr_binop("-", coarse, default), part)
    apart = _value_and_slope(coarse, part)[0] - _value_and_slope(default, part)[0]
    assert both == pytest.approx(apart, abs=1e-3)
    assert both != 0.0


def test_the_argument_wins_over_a_cell_size_in_the_metadata():
    """The metric asked for its own grid, so the part-wide setting gives way."""
    expr = expr_metric("volume", grid_resolution=24)
    with_cell_size = _value_and_slope(expr, _part(SHAPES["long_bar"], metric_voxel_size=0.2))
    assert with_cell_size == _value_and_slope(expr, _part(SHAPES["long_bar"]))


def test_the_argument_is_held_to_the_grid_cap():
    expr = expr_metric("volume", grid_resolution=100)
    capped = _value_and_slope(expr, _part(SHAPES["long_bar"], metric_grid_cap=48))
    assert capped == _value_and_slope(
        expr_metric("volume"), _part(SHAPES["long_bar"], grid_resolution=100, metric_grid_cap=48)
    )


def _lattice(**metadata):
    tree = sdf_primitive("gyroid", period=5.0, min_thickness=1.0, n_periods=[4, 4, 4])
    return _part(tree, **metadata)


def test_a_metric_that_asks_for_too_coarse_a_grid_is_refused():
    # The part-wide grid resolves the lattice wall. The one the metric uses does not.
    fn = compile_expr(expr_metric("volume", grid_resolution=16), _lattice(grid_resolution=128))
    with pytest.raises(ValueError, match="Grid too coarse"):
        fn(jnp.asarray([2.0, 9.0], dtype=jnp.float32))


def test_a_metric_that_asks_for_a_fine_enough_grid_is_accepted():
    # The part-wide grid is too coarse for the lattice wall, but nothing uses it.
    fn = compile_expr(expr_metric("volume", grid_resolution=128), _lattice(grid_resolution=16))
    assert float(fn(jnp.asarray([2.0, 9.0], dtype=jnp.float32))) > 0.0


def test_a_resolution_per_axis_is_refused():
    fn = compile_expr(expr_metric("volume", grid_resolution=[32, 32, 32]), _part(SHAPES["cube"]))
    with pytest.raises(ValueError, match="one integer"):
        fn(jnp.asarray([2.0, 9.0], dtype=jnp.float32))
