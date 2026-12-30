"""A sample of zero is on the side where there is solid a hair beside it.

Its own value cannot say. The field is zero on the outer faces of a solid, on
the faces that touching pieces of it share, and on the film over a hole whose
cutter starts flush with a face. The first two are inside, the last is not.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from software_defined_matter import MaterialRegion, Part, sdf_op, sdf_primitive, sdf_transform
from software_defined_matter.grid_sampling import (
    bind_sdf,
    eval_chunked,
    settle_zeros,
    zero_band,
)

SPACING = 0.5


def _box(low, high):
    half = [0.5 * (b - a) for a, b in zip(low, high, strict=True)]
    middle = [0.5 * (b + a) for a, b in zip(low, high, strict=True)]
    return sdf_transform("translate", sdf_primitive("box", b=half), t=middle)


def _field(tree):
    part = Part(name="p", materials=[MaterialRegion(material_id=1, name="m", sdf_tree=tree)])
    return partial(eval_chunked, bind_sdf(tree, part))


def _is_inside(field, points, spacing=SPACING, **options):
    points = np.atleast_2d(np.asarray(points, dtype=float))
    return settle_zeros(field(points), points, field, spacing, **options) < 0.0


def _random_planes(n):
    normals = np.random.default_rng(5).normal(size=(n, 3))
    return normals / np.linalg.norm(normals, axis=1)[:, None]


_EIGHT = sdf_op(
    "union",
    [
        _box([-4.0 * (1 - i), -3.0 * (1 - j), -2.0 * (1 - k)], [4.0 * i, 3.0 * j, 2.0 * k])
        for i in (0, 1)
        for j in (0, 1)
        for k in (0, 1)
    ],
)
_WINDOW = sdf_op(
    "subtract",
    [
        _box((-6.0, -5.0, -2.0), (6.0, 5.0, 2.0)),
        _box((-3.0, -2.0, -2.0), (0.0, 2.0, 5.0)),
        _box((0.0, -2.0, -2.0), (3.0, 2.0, 5.0)),
    ],
)
_ZEROS = {
    "on a face two pieces share": (_EIGHT, (0.0, 1.0, 1.0), True),
    "on an edge four pieces share": (_EIGHT, (0.0, 0.0, 1.0), True),
    "at a corner eight pieces share": (_EIGHT, (0.0, 0.0, 0.0), True),
    "on an outer face": (_EIGHT, (4.0, 1.0, 1.0), True),
    "on an outer edge": (_EIGHT, (4.0, 3.0, 1.0), True),
    "at an outer corner": (_EIGHT, (4.0, -3.0, 2.0), True),
    "where a shared face meets an outer one": (_EIGHT, (0.0, 3.0, 1.0), True),
    "on the film over a flush cutter": (_WINDOW, (-1.0, 1.0, -2.0), False),
    "between two cutters that touch": (_WINDOW, (0.0, 1.0, 1.0), False),
    "where that face meets the film": (_WINDOW, (0.0, 1.0, -2.0), False),
    "on the wall of the hole": (_WINDOW, (-3.0, 1.0, 1.0), True),
    "on the rim of the film": (_WINDOW, (-3.0, 1.0, -2.0), True),
    "where a rod touches a rod": (
        sdf_op(
            "union",
            [_box((-2.0, 0.0, -9.0), (2.0, 3.0, 9.0)), _box((-9.0, -3.0, -1.0), (9.0, 0.0, 1.0))],
        ),
        (1.0, 0.0, 0.5),
        True,
    ),
}


@pytest.mark.parametrize("name", _ZEROS, ids=lambda name: name.replace(" ", "-"))
@pytest.mark.parametrize("away", [0.0, 100.3, 1000.7])
def test_a_zero_is_inside_where_there_is_solid_beside_it(name, away):
    """Far from the origin it reads several rounding steps off zero, on either side."""
    tree, point, inside = _ZEROS[name]
    field = _field(sdf_transform("translate", tree, t=[away, -away, away]))
    at = np.array(point) + [away, -away, away]
    assert abs(float(field(at[None])[0])) <= zero_band(away + 9.0)
    assert _is_inside(field, at)[0] == inside


def test_other_values_are_left_as_they_are():
    field = _field(sdf_primitive("sphere", r=2.0))
    points = np.random.default_rng(3).uniform(-3.0, 3.0, size=(500, 3))
    values = field(points)
    assert np.abs(values).min() > zero_band(3.0)
    assert np.array_equal(settle_zeros(values, points, field, SPACING), values)


def test_a_settled_value_is_off_the_level_and_the_one_given_is_not_touched():
    field = _field(_WINDOW)
    points = np.array([[-1.0, 1.0, -2.0], [-3.0, 1.0, 1.0]])
    values = field(points)
    settled = settle_zeros(values, points, field, SPACING, band=1e-4)
    assert values == pytest.approx(0.0, abs=1e-6)
    assert settled == pytest.approx([1e-4, -1e-4], rel=1e-6)


def test_a_level_other_than_zero_has_its_own_sides():
    ball = _field(sdf_primitive("sphere", r=2.0))
    points = np.array([[2.5, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    settled = settle_zeros(ball(points), points, ball, SPACING, level=0.5)
    assert (settled < 0.5).tolist() == [True, True, False]


def test_no_points_settle_to_no_values():
    empty = np.empty((0, 3))
    assert len(settle_zeros(np.empty(0), empty, _field(_EIGHT), SPACING)) == 0


def test_a_field_with_a_weak_slope_keeps_its_shared_faces_inside():
    """A tenth of the distance is still a field whose sides are right."""
    eight = _field(_EIGHT)
    assert _is_inside(lambda p: 0.1 * eight(p), [(0.0, 1.0, 1.0), (4.0, 1.0, 1.0)]).all()


@pytest.mark.parametrize("name", _ZEROS, ids=lambda name: name.replace(" ", "-"))
@pytest.mark.parametrize("away", [0.0, 100.3, 1000.7])
def test_a_stretched_solid_has_the_sides_of_the_plain_one(name, away):
    """Along the stretch the field rises by a tenth, so a hair may not clear the band."""
    tree, point, inside = _ZEROS[name]
    stretch = [10.0, 10.0, 1.0]
    moved = [away, -away, away]
    field = _field(
        sdf_transform("translate", sdf_transform("scale_axis", tree, s=stretch), t=moved)
    )
    assert _is_inside(field, np.array(point) * stretch + moved)[0] == inside


def test_a_field_that_is_almost_flat_keeps_its_sides():
    """Rounding is as much smaller as the field is flatter, so its sides can still be read."""
    eight, window = _field(_EIGHT), _field(_WINDOW)
    shared, outer, film = (0.0, 1.0, 1.0), (4.0, 1.0, 1.0), (-1.0, 1.0, -2.0)
    assert _is_inside(lambda p: 1e-7 * eight(p), [shared, outer]).all()
    assert not _is_inside(lambda p: 1e-7 * window(p), [film]).any()


def test_a_face_that_is_steep_on_one_side_alone_is_looked_at_from_farther_off():
    """Outside it rises as the distance does, and inside by a thousandth of that."""

    def one_sided(p):
        x = np.asarray(p)[:, 0]
        return np.where(x > 0.0, x, 1e-3 * x)

    assert _is_inside(one_sided, [(0.0, 0.0, 0.0)], band=1e-5)[0]


def test_a_point_that_reads_outside_by_itself_is_outside():
    """It lies a little off the face of a stretched solid, near enough for a look to reach in."""
    assert not _is_inside(lambda p: 0.05 * np.asarray(p)[:, 2], [(0.0, 0.0, 2.6e-4)], band=1e-4)[0]


def test_a_field_without_any_slope_counts_as_inside():
    assert _is_inside(lambda p: np.zeros(len(p)), [(0.0, 0.0, 0.0)]).all()


# ---------------------------------------------------------------------------
# However a face is turned, and however its two sides are rounded
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "apart",
    [-4.0, -0.5, 0.0, 0.5, 4.0],
    ids=["overlapping-by-four", "overlapping", "meeting", "apart", "apart-by-four"],
)
def test_a_film_stays_open_and_a_seam_shut_for_any_turn(apart):
    """The two faces come from different sums, so they lie up to a rounding step apart. The
    band leaves room for more."""
    step = apart * float(np.spacing(np.float32(9.0)))
    band = zero_band(9.0)
    at = np.zeros((1, 3))
    for normal in _random_planes(2000):
        film = settle_zeros(
            np.zeros(1), at, lambda p, n=normal: np.abs(p @ n) + step, SPACING, band=band
        )
        seam = settle_zeros(
            np.zeros(1), at, lambda p, n=normal: step - np.abs(p @ n), SPACING, band=band
        )
        assert film[0] > 0.0
        assert seam[0] < 0.0
