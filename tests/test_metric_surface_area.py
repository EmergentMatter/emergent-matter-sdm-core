"""``surface_area`` returns the area of the part, and its slope, at default settings.

The metric sums a smooth band around the surface, and the band is wider than the
margin the sampling box leaves around the part. These tests pin that the whole
band is sampled, on shapes whose area is known in closed form, and that sampling
it never counts surface an authored box leaves out.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from software_defined_matter import (
    MaterialRegion,
    Param,
    Part,
    make_param_ref,
    sdf_modifier,
    sdf_op,
    sdf_primitive,
    sdf_transform,
)
from software_defined_matter.dsl.expr import compile_expr, expr_binop, expr_metric, expr_param

# Smoothing a sharp edge over the band costs up to 1% at 64 cells.
AREA_TOL = 0.02

S = make_param_ref("s")


def _times_s(factor):
    return expr_binop("*", factor, expr_param("s"))


def _part(tree, size, **metadata):
    return Part(
        name="a",
        params={"s": Param("s", size, free=True, unit="mm")},
        materials=[MaterialRegion(material_id=1, name="m", sdf_tree=tree)],
        metadata=metadata,
    )


def _area_and_slope(tree, size, **metadata):
    fn = compile_expr(expr_metric("surface_area"), _part(tree, size, **metadata))
    area, slope = jax.value_and_grad(fn)(jnp.asarray([size], dtype=jnp.float32))
    return float(area), float(slope[0])


CUBE = sdf_primitive("box", b=[S, S, S])

# Each area is ``factor * s**2``, so its slope in ``s`` is ``2 * factor * s``.
SHAPES = {
    "cube": (CUBE, 24.0),
    "turned_cube": (sdf_transform("rotate_z", CUBE, angle=0.3), 24.0),
    "cube_turned_twice": (
        sdf_transform("rotate_x", sdf_transform("rotate_z", CUBE, angle=0.3), angle=0.5),
        24.0,
    ),
    "capped_cylinder": (sdf_primitive("capped_cylinder", r=S, h=S), 6.0 * math.pi),
    "sphere": (sdf_primitive("sphere", r=S), 4.0 * math.pi),
    "tube": (
        sdf_op(
            "subtract",
            [
                sdf_primitive("capped_cylinder", r=S, h=S),
                sdf_primitive("capped_cylinder", r=_times_s(0.75), h=_times_s(3.0)),
            ],
        ),
        2.0 * math.pi * (2.0 + 2.0 * 0.75 + 1.0 - 0.75**2),
    ),
    "shifted_cube": (sdf_transform("translate", CUBE, t=[30.0, -7.0, 1.3]), 24.0),
}


@pytest.mark.parametrize("size", [2.0, 2.03, 5.0])
@pytest.mark.parametrize("shape", SHAPES)
def test_area_and_slope_are_right_at_default_settings(shape, size):
    tree, factor = SHAPES[shape]
    area, slope = _area_and_slope(tree, size)
    assert area == pytest.approx(factor * size**2, rel=AREA_TOL)
    assert slope == pytest.approx(2.0 * factor * size, rel=AREA_TOL)


def test_a_stretched_box_has_the_slope_of_a_plain_one():
    """The field is level in the stretched core, where the length of its gradient has none."""
    stretched = sdf_modifier("elongate", sdf_primitive("box", b=[1.1, 0.8, 0.6]), h=[S, 0.3, 0.4])
    plain = sdf_primitive("box", b=[expr_binop("+", 1.1, expr_param("s")), 1.1, 1.0])
    assert _area_and_slope(stretched, 0.6) == pytest.approx(_area_and_slope(plain, 0.6), rel=1e-3)


def test_a_box_drawn_tight_around_the_part_does_not_cut_the_area():
    tight = [[-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]]
    area, slope = _area_and_slope(CUBE, 2.0, bbox=tight)
    assert area == pytest.approx(96.0, rel=AREA_TOL)
    assert slope == pytest.approx(96.0, rel=AREA_TOL)


def test_the_box_that_core_infers_and_stores_takes_no_area_away():
    tree = sdf_primitive(
        "serpentine", amplitude=5.0, wavelength=8.0, beam_width=1.5, beam_height=3.0, n_periods=3
    )
    part = _part(tree, 1.0)
    x = jnp.asarray([1.0], dtype=jnp.float32)
    area = float(compile_expr(expr_metric("surface_area"), part)(x))
    part.infer_bbox_from_sdf()
    stored = float(compile_expr(expr_metric("surface_area"), part)(x))
    assert stored == pytest.approx(area, rel=1e-3)


def test_the_area_holds_when_the_grid_cap_sets_the_cell_size():
    area, slope = _area_and_slope(CUBE, 2.0, metric_voxel_size=0.001, metric_grid_cap=64)
    assert area == pytest.approx(96.0, rel=AREA_TOL)
    assert slope == pytest.approx(96.0, rel=AREA_TOL)


@pytest.mark.parametrize("count", [200, 640])
def test_a_tight_box_does_not_cut_the_area_when_the_grid_cap_sets_the_cell_size(count):
    tight = [[-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]]
    area, slope = _area_and_slope(CUBE, 2.0, bbox=tight, grid_resolution=count, metric_grid_cap=64)
    assert area == pytest.approx(96.0, rel=AREA_TOL)
    assert slope == pytest.approx(96.0, rel=AREA_TOL)


def _box_side(half, count):
    """Side of the box the metrics integrate over: the authored one plus a cell."""
    return 2.0 * half * (count + 1) / count


@pytest.mark.parametrize("gap_cells", [0.0, 1.0, 3.0])
def test_surface_outside_an_authored_box_is_not_counted(gap_cells):
    """Two plates cross the box. A third lies just past its top face."""
    count = 48
    cell = 10.0 / count
    side = _box_side(5.0, count)
    top = side / 2.0 + (1.0 + gap_cells) * cell

    def plate(z_low, z_high):
        slab = sdf_primitive("box", b=[50.0, 50.0, (z_high - z_low) / 2.0])
        return sdf_transform("translate", slab, t=[0.0, 0.0, (z_low + z_high) / 2.0])

    tree = sdf_op("union", [plate(-3.0, -1.0), plate(1.0, 3.0), plate(top, top + 5.0)])
    area, _ = _area_and_slope(tree, 1.0, bbox=[[-5.0] * 3, [5.0] * 3], grid_resolution=count)
    assert area == pytest.approx(4.0 * side**2, rel=AREA_TOL)


def test_a_box_around_one_lattice_period_counts_one_period():
    """The lattice goes on past the box. Eight periods hold eight times the area of one."""
    sheet = sdf_primitive("gyroid", period=10.0, min_thickness=1.5, n_periods=[6, 6, 6])
    # Cells are the same size in both, so the smoothing is too. Each box grows by one
    # cell, so the areas compare per unit of volume.
    one, _ = _area_and_slope(sheet, 1.0, bbox=[[0.0] * 3, [10.0] * 3], grid_resolution=40)
    eight, _ = _area_and_slope(sheet, 1.0, bbox=[[-10.0] * 3, [10.0] * 3], grid_resolution=80)
    per_volume = [one / _box_side(5.0, 40) ** 3, eight / _box_side(10.0, 80) ** 3]
    assert per_volume[0] == pytest.approx(per_volume[1], rel=AREA_TOL)
