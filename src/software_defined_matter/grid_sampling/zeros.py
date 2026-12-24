"""Which side of the surface a sample of zero is on.

The sign of a field tells inside from outside, and zero has none. That matters
because zeros are not rare and do not only lie on the surface. A solid drawn as
pieces that touch has a field of zero over the faces the pieces share, deep
inside it. A hole whose cutter starts flush with a face has a field of zero over
its mouth, where there is nothing. Designs use round numbers, so such faces land
on planes of a grid, and a whole sheet of samples reads zero at once.

Taking every zero for inside closes those holes with a film. Taking every zero
for outside cuts those solids in two. :func:`settle_zeros` looks beside each one
instead. Whoever reads sides off a grid settles its zeros first.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

#: The way from a zero to where it is looked beside, of length 1. It runs along no
#: axis or diagonal, so that no face of a usual design holds it.
_BESIDE = np.array([0.377, 0.511, 0.772]) / np.linalg.norm([0.377, 0.511, 0.772])
#: Mirrored into each octant. Whatever plane a zero lies on, one of these leads off
#: it by a third of the way or more.
_OCTANTS = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]])


def zero_band(extent: float) -> float:
    """How far from its level a value may be and still count as on it, in mm.

    ``extent`` is the largest coordinate, or the level where that is larger. Fields
    are evaluated in float32, which is only so exact that far out: 100 mm from the
    origin a point on a face reads up to 6e-6 mm off it, on either side.
    """
    return max(1e-6, 8.0 * float(np.spacing(np.float32(extent))))


def settle_zeros(
    values: np.ndarray,
    points: np.ndarray,
    field: Callable[[np.ndarray], np.ndarray],
    spacing: float,
    *,
    level: float = 0.0,
    band: float | None = None,
) -> np.ndarray:
    """``values`` with each one that lies on ``level`` moved to its side of it.

    A point on the level belongs to the solid where there is solid right beside it.
    So a face that two pieces share is inside, and so is an outer face. A film
    across a hole, with nothing to either side, is not. Solid modellers call this
    regularization.

    The field is asked again a hair to both sides of each zero, along one line after
    another, until a look lies inside. The first line settles nearly all that do. The
    hair is a thousandth of ``spacing``, or more where float32 needs it. A gap or a
    wall thinner than that disappears where it holds a sample.

    Two bodies that only touch hang together at the points where they do.

    Args:
        values: The field at ``points``.
        points: Where ``values`` were taken, ``(N, 3)``.
        field: Gives the same field at any ``(N, 3)`` points.
        spacing: Distance between neighboring samples, in mm.
        level: The value that the surface has.
        band: How near ``level`` a value counts as on it. The default follows the
            largest coordinate in ``points``, see :func:`zero_band`.

    Returns:
        A copy of ``values``. Those on the level are now ``band`` below it if they are
        inside and ``band`` above it if not.
    """
    settled = np.array(values)
    if band is None:
        band = zero_band(max(abs(level), float(np.abs(points).max(initial=0.0))))
    left = np.flatnonzero(np.abs(settled - level) < band)  # none a second time
    settled[left] = level + band
    # Clear of the band even for a plane that the line runs close to.
    hair = max(1e-3 * spacing, 8.0 * band)
    for octant in _OCTANTS:
        if not len(left):
            break
        way = hair * _BESIDE * octant
        looks = np.asarray(field(np.concatenate([points[left] + way, points[left] - way])))
        # Below the band and not only below the level. The two faces of a film can come
        # from different sums, and then a look may read a rounding step below it.
        inside = (looks.reshape(2, -1) < level - band).any(axis=0)
        settled[left[inside]] = level - band
        left = left[~inside]
    return settled


__all__ = ["settle_zeros", "zero_band"]
