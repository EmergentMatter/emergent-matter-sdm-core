"""The one material region that owns each point of a part, with its free parameters live.

``Part.materials`` is evaluated in order, and a later region overrides an earlier one where they
overlap. Export applies that rule to meshes, and ``material_motion`` keeps every overlapping
membership of posed material. This module names a single owner per point for a part at rest. It
reduces the existing per-region closures, which share one parameter binding, and adds no compiler.

A region includes its zero surface, and of the regions that include a point the last one owns it.
A point inside an earlier region and on a later region's surface therefore belongs to the later
one, and coincident regions resolve by order. Material IDs and names never decide precedence.
``OUTSIDE`` marks a point no region includes. ``INDETERMINATE`` marks a point whose owner cannot be
decided. Neither is a region index, so a consumer handles both before using an owner as an index.
``owner_from_fields`` applies the same rule to regional fields a caller already holds.

The owner is categorical and carries no derivative. The regional fields keep the values and the
derivatives of the compiled closures. The query is declared for 64-bit JAX on the CPU.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from software_defined_matter.model import Part

__all__ = [
    "INDETERMINATE",
    "OUTSIDE",
    "MaterialPartitionEval",
    "compile_material_partition",
    "owner_from_fields",
]

#: The owner of a point that no region includes.
OUTSIDE = -1
#: The owner of a point whose owner cannot be decided: a coordinate that is not finite, a regional
#: field that is NaN, or any point of a call whose traced free vector is invalid.
INDETERMINATE = -2


def _require_cpu_x64(entry: str) -> None:
    """Refuse outside the declared execution scope: 64-bit JAX on the CPU backend."""
    import jax

    if not jax.config.jax_enable_x64:
        raise ValueError(f"{entry}: the material partition requires 64-bit JAX (jax_enable_x64)")
    backend = jax.default_backend()
    if backend != "cpu":
        raise ValueError(
            f"{entry}: the material partition is declared for the CPU, not {backend!r}"
        )


def owner_from_fields(fields: Any) -> Any:
    """Return the owning region's index at each point from the regional fields, int64.

    ``fields`` is shaped ``(R, ...)``, region order first, as :meth:`MaterialPartitionEval.fields`
    returns it, and the owners take its shape after the first axis. A region is eligible at a point
    where its field is at or below zero, of either sign, with no tolerance. The last eligible
    region in document order owns the point, and with none eligible the owner is ``OUTSIDE``. A NaN
    in any regional field at the point makes its owner ``INDETERMINATE``, with no fallback to
    another region. A field of -inf is eligible and a field of +inf is not. No derivative is
    defined for the owner.

    :meth:`MaterialPartitionEval.owner` is this rule applied to the query's fields. A caller that
    reads the fields too calls :meth:`MaterialPartitionEval.fields` once and applies this function,
    so its owners are the rule applied to the very values it holds, from one evaluation.

    Raises:
        TypeError: ``fields`` is not float64.
        ValueError: outside 64-bit JAX on the CPU, or ``fields`` has no region axis or no region.
    """
    import jax.numpy as jnp

    _require_cpu_x64("owner_from_fields")
    fields = jnp.asarray(fields)
    if fields.dtype != jnp.float64:
        raise TypeError(f"owner_from_fields: fields must be float64, got {fields.dtype}")
    if fields.ndim < 1 or fields.shape[0] < 1:
        raise ValueError(
            f"owner_from_fields: fields must have shape (R, ...) with R >= 1, got {fields.shape}"
        )
    index = jnp.arange(fields.shape[0], dtype=jnp.int64)
    index = index.reshape(index.shape + (1,) * (fields.ndim - 1))
    last = jnp.max(jnp.where(fields <= 0, index, OUTSIDE), axis=0)
    owner = jnp.where(jnp.any(jnp.isnan(fields), axis=0), INDETERMINATE, last)
    return owner.astype(jnp.int64)


@dataclass(frozen=True, eq=False)
class MaterialPartitionEval:
    """A compiled snapshot that names the material region owning each point.

    Build it with :func:`compile_material_partition`. Regions keep the Part's document order and
    their stored names and material IDs; two regions may share both and remain distinct. A region
    index is local to this snapshot and is not an identity that survives recompilation.

    ``free_vec`` follows ``free_names``, the Part's free-parameter order, and omitting it uses
    :meth:`initial_free_vector`. Free and relation-defined parameters stay live through it.
    Structure is captured at compile: fixed values, relations, bounds, regions, trees, names,
    material IDs and the document's smooth_csg setting. Recompile to query an edited Part.

    Points are float64 with shape ``(..., 3)``, in the frame and length units the region trees
    are authored in; nothing is converted. A free vector must be float64, finite and inside each
    parameter's declared bounds, inclusively. A call with an invalid concrete free vector raises.
    A free vector traced under ``jax.jit``, ``jax.vmap`` or a derivative has no values to check
    when the call is built, so an invalid one gives ``INDETERMINATE`` for every owner and NaN
    for every field instead.

    Every region is evaluated at every point: no stored bounding box is read and no point is
    skipped. A call's time and memory therefore grow with the number of points and with each region
    tree's own cost; an outline primitive such as ``polygon_2d`` or ``bspline_2d`` is evaluated at
    each of its vertices for every point. A call whose fields come out concrete arrays, as they do
    outside any JAX transformation, can take no derivative: it evaluates the regions once,
    operation by operation, as their closures would be, and compiles nothing after its first call
    at a shape. A call whose fields are traced also builds the guarded path the fields' derivatives
    follow, whether the trace reaches them through the points, the free vector or a value a region
    tree holds: a tree built inside a derivative can hold a traced value, and its compiled closure
    then holds it too. Under ``jax.jit`` that path is dropped from a program that takes no
    derivative, and the query compiles once per batch shape and then costs about what the region
    closures cost under ``jax.jit``, whose memory can be several times an eager call's. Under
    ``jax.vmap`` it is evaluated with the values. An eager and a jitted evaluation of one region
    tree can differ in the last bits.
    """

    region_names: tuple[str, ...]
    material_ids: tuple[int, ...]
    free_names: tuple[str, ...]
    _regions: tuple[Callable[..., Any], ...] = field(repr=False)
    _initial: Any = field(repr=False)
    _lower: Any = field(repr=False)
    _upper: Any = field(repr=False)

    def initial_free_vector(self) -> Any:
        """Return the free-parameter values captured at compile, float64 with shape (n_free,).

        A JAX array cannot be written in place, so the returned vector exposes nothing the query
        uses.
        """
        return self._initial

    def fields(self, points: Any, *, free_vec: Any = None) -> Any:
        """Return every region's field at ``points``, with shape ``(R, ...)``.

        Region order comes first, then the leading shape of ``points``. At an admitted point the
        values, NaN included, and their derivatives are the region closures' own. A point with a
        coordinate that is not finite has NaN in every region.

        Raises:
            TypeError: ``points`` or ``free_vec`` is not float64.
            ValueError: outside 64-bit JAX on the CPU, ``points`` is not shaped ``(..., 3)``,
                ``free_vec`` has the wrong shape, or a concrete free vector is not finite or is
                outside a parameter's bounds.
        """
        points, free_vec, valid = self._admit(points, free_vec, "MaterialPartitionEval.fields")
        return self._fields(points, free_vec, valid)

    def owner(self, points: Any, *, free_vec: Any = None) -> Any:
        """Return the owning region's index at each point, int64, with the points' leading shape.

        The owner is :func:`owner_from_fields` applied to the regional fields at the points: the
        last region whose field is at or below zero, ``OUTSIDE`` where none is, and
        ``INDETERMINATE`` where any field is NaN. For the same points and free vector, called the
        same way (eagerly, under ``jax.jit`` or under ``jax.vmap``), ``owner(points)`` is
        ``owner_from_fields(fields(points))`` bit for bit. An eager and a jitted evaluation can
        differ in the last bits, so a caller that reads both calls :meth:`fields` once and applies
        :func:`owner_from_fields`. No derivative is defined for the owner.

        Eligibility reads the float64 field values as computed. Where two regions share a face,
        roundoff can leave both fields just above zero at a point on it, and that point reads
        ``OUTSIDE`` although it is not outside the part. The opposite happens over the mouth of a
        hole whose cutter starts flush with a face: the field is exactly zero there, so that film
        has an owner, although a point to either side of it reads ``OUTSIDE``. A consumer that
        assigns materials to cells should read owners at points inside the cells, not at the nodes
        or face points of a mesh fitted to the regions' boundaries, or state its own policy for
        such points.

        Raises:
            TypeError: as :meth:`fields`.
            ValueError: as :meth:`fields`.
        """
        points, free_vec, valid = self._admit(points, free_vec, "MaterialPartitionEval.owner")
        return owner_from_fields(self._fields(points, free_vec, valid))

    def _admit(self, points: Any, free_vec: Any, entry: str) -> tuple[Any, Any, Any]:
        """Check an entry's inputs; return them with the free vector's validity predicate."""
        import jax
        import jax.numpy as jnp

        _require_cpu_x64(entry)
        points = jnp.asarray(points)
        if points.dtype != jnp.float64:
            raise TypeError(f"{entry}: points must be float64, got {points.dtype}")
        if points.ndim < 1 or points.shape[-1] != 3:
            raise ValueError(f"{entry}: points must have shape (..., 3), got {points.shape}")
        free_vec = self._initial if free_vec is None else jnp.asarray(free_vec)
        if free_vec.dtype != jnp.float64:
            raise TypeError(f"{entry}: free_vec must be float64, got {free_vec.dtype}")
        if free_vec.shape != self._initial.shape:
            raise ValueError(
                f"{entry}: free_vec must have shape {self._initial.shape}, got {free_vec.shape}"
            )
        valid = jnp.all(
            jnp.isfinite(free_vec) & (free_vec >= self._lower) & (free_vec <= self._upper)
        )
        if not isinstance(free_vec, jax.core.Tracer):
            self._refuse_invalid(free_vec, entry)
        return points, free_vec, valid

    def _refuse_invalid(self, free_vec: Any, entry: str) -> None:
        """Raise for the first free value that is not finite or is outside its bounds.

        The vector is concrete here, but this may run while a function is being traced, where a
        JAX operation on it would be staged; reading it through NumPy stages nothing.
        """
        import numpy as np

        for name, d_value, d_lower, d_upper in zip(
            self.free_names,
            np.asarray(free_vec).tolist(),
            np.asarray(self._lower).tolist(),
            np.asarray(self._upper).tolist(),
            strict=True,
        ):
            if not math.isfinite(d_value):
                raise ValueError(f"{entry}: free value {name!r} is not finite ({d_value})")
            if not d_lower <= d_value <= d_upper:
                raise ValueError(
                    f"{entry}: free value {name!r} = {d_value} is outside its bounds "
                    f"[{d_lower}, {d_upper}]"
                )

    def _fields(self, points: Any, free_vec: Any, valid: Any) -> Any:
        import jax
        import jax.numpy as jnp

        # Preserve the field value path exactly. Its masked replacement may be singular, so
        # derivatives follow the guarded closures below rather than that replacement.
        finite = jnp.all(jnp.isfinite(points), axis=-1)
        safe = jnp.where(finite[..., None], points, 0.0)
        raw = jnp.stack([region(safe, free_vec) for region in self._regions])
        values = jnp.where(finite & valid, raw, jnp.nan)
        if not isinstance(values, jax.core.Tracer):
            # Concrete fields: no traced value reached them, through the points, the free vector
            # or a value a region closure holds, so no derivative of this call can be taken and
            # the guarded path below is not built.
            return values

        def evaluate(inputs: tuple[Any, Any]) -> Any:
            point, vector = inputs
            return jnp.stack([region(point, vector) for region in self._regions])

        def guarded(inputs: tuple[Any, Any]) -> Any:
            batch, vector = inputs

            def one(point: Any) -> Any:
                return jax.lax.cond(
                    jnp.all(jnp.isfinite(point)),
                    evaluate,
                    lambda _: jnp.zeros((len(self._regions),), dtype=jnp.float64),
                    (point, vector),
                )

            result = jax.lax.map(one, batch.reshape((-1, 3)))
            return jnp.moveaxis(result, -1, 0).reshape((len(self._regions),) + batch.shape[:-1])

        # An invalid vector is replaced by the initial one, so that a batch of vectors leaves
        # the condition a single one: under vmap a batched condition runs both its branches.
        vector = jnp.where(valid, free_vec, self._initial)
        derivative_values = jax.lax.cond(
            jnp.all(jnp.isfinite(points)), evaluate, guarded, (points, vector)
        )
        derivative_values = jnp.where(valid, derivative_values, 0.0)

        @jax.custom_jvp
        def select_value(value: Any, derivative_value: Any) -> Any:
            return value

        @select_value.defjvp
        def select_value_jvp(primals: Any, tangents: Any) -> Any:
            return primals[0], tangents[1]

        return select_value(values, derivative_values)


def compile_material_partition(part: Part) -> MaterialPartitionEval:
    """Compile the material partition of ``part`` in the frame its region trees are authored in.

    The Part is deep-copied, so later edits to it never reach the query. One parameter binding
    is built from the copy and shared by every region closure, as ``compile_material_motion``
    shares one. No assembly occurrence mapping or kinematic pose is applied.

    The query works in 64-bit JAX on the CPU alone. Read owners at points inside cells and not on
    a face that regions share, where rounding decides (:meth:`MaterialPartitionEval.owner`).

    Raises:
        ValueError: outside 64-bit JAX on the CPU, or when the Part has no material regions.
            A tree the SDF compiler cannot compile raises the compiler's own error.
    """
    import jax.numpy as jnp

    from software_defined_matter.dsl.resolve import make_binding
    from software_defined_matter.sdf.compile import make_sdf_closure_with_binding

    _require_cpu_x64("compile_material_partition")
    snapshot = copy.deepcopy(part)
    if not snapshot.materials:
        raise ValueError(
            f"compile_material_partition: Part {snapshot.name!r} has no material regions"
        )
    binding = make_binding(snapshot)
    b_smooth_csg = bool(snapshot.metadata.get("smooth_csg", False))
    regions = tuple(
        make_sdf_closure_with_binding(region.sdf_tree, binding, b_smooth_csg=b_smooth_csg)
        for region in snapshot.materials
    )
    free = list(snapshot.free_params().values())
    return MaterialPartitionEval(
        region_names=tuple(region.name for region in snapshot.materials),
        material_ids=tuple(region.material_id for region in snapshot.materials),
        free_names=tuple(binding.free_names),
        _regions=regions,
        _initial=jnp.asarray(binding.initial_free_vector(), dtype=jnp.float64),
        _lower=jnp.asarray(
            [-math.inf if p.bounds is None else float(p.bounds[0]) for p in free],
            dtype=jnp.float64,
        ),
        _upper=jnp.asarray(
            [math.inf if p.bounds is None else float(p.bounds[1]) for p in free],
            dtype=jnp.float64,
        ),
    )
