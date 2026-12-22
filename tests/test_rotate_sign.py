"""Which way ``rotate_x`` / ``rotate_y`` / ``rotate_z`` / ``rotate_matrix`` turn a shape.

:func:`software_defined_matter.model.sdf_transform`'s docstring states the
convention: the child is evaluated at the query point turned by ``angle``, so
the shape turns by ``-angle``. These tests ask the compiled field where the
material lands, which is what a builder placing a body relies on, so the
docstring cannot drift from the code without one of them failing.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import pytest

from software_defined_matter import Part, sdf_primitive, sdf_transform
from software_defined_matter.sdf.compile import make_sdf_closure

QUARTER = math.pi / 2.0
# Right-handed +90 degrees about z, as a matrix.
R_Z_QUARTER = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


def _ball_at(centre: tuple[float, float, float]) -> dict:
    return sdf_transform("translate", sdf_primitive("sphere", r=0.5), t=list(centre))


def _value_at(tree: dict, point: tuple[float, float, float]) -> float:
    sdf = make_sdf_closure(tree, Part(name="rotate-sign"))
    return float(sdf(jnp.asarray([point]), jnp.zeros((0,)))[0])


@pytest.mark.parametrize(
    ("transform", "params", "centre", "lands_at", "mirrored"),
    [
        ("rotate_x", {"angle": QUARTER}, (0.0, 2.0, 0.0), (0.0, 0.0, -2.0), (0.0, 0.0, 2.0)),
        ("rotate_y", {"angle": QUARTER}, (0.0, 0.0, 2.0), (-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
        ("rotate_z", {"angle": QUARTER}, (2.0, 0.0, 0.0), (0.0, -2.0, 0.0), (0.0, 2.0, 0.0)),
        ("rotate_matrix", {"R": R_Z_QUARTER}, (2.0, 0.0, 0.0), (0.0, -2.0, 0.0), (0.0, 2.0, 0.0)),
    ],
    ids=["rotate_x", "rotate_y", "rotate_z", "rotate_matrix"],
)
def test_a_positive_quarter_turn_turns_the_shape_by_minus_a_quarter(
    transform: str,
    params: dict,
    centre: tuple[float, float, float],
    lands_at: tuple[float, float, float],
    mirrored: tuple[float, float, float],
) -> None:
    tree = sdf_transform(transform, _ball_at(centre), **params)
    assert _value_at(tree, lands_at) < 0.0, f"{transform}: the body is not where -angle puts it"
    assert _value_at(tree, mirrored) > 0.0, f"{transform}: the body is where +angle would put it"
