"""Load / save / validate ``.sdm`` files.

A ``.sdm`` file is a JSON document with the top-level shape described by the
versioned schemas in ``src/software_defined_matter/schema/`` (one JSON Schema
per ``schema_version``; see ``KNOWN_SCHEMA_VERSIONS``). The file extension is
a convention; the wire format is UTF-8 JSON.
"""

from __future__ import annotations

import functools
import json
import math
import os
import warnings
from pathlib import Path
from typing import Any

from software_defined_matter.assembly.model import Assembly
from software_defined_matter.model import (
    FALLBACK_SCHEMA_VERSION,
    KNOWN_SCHEMA_VERSIONS,
    LATEST_SCHEMA_VERSION,
    Part,
)


def _warn_if_version_mismatch(doc: dict[str, Any]) -> None:
    """Emit a UserWarning if ``doc["schema_version"]`` is not a version this
    package knows. Lenient policy: load anyway, downstream consumers handle
    drift on a best-effort basis.
    """
    sv = doc.get("schema_version")
    if sv is not None and sv not in KNOWN_SCHEMA_VERSIONS:
        warnings.warn(
            f".sdm schema_version={sv!r} is not one this package knows "
            f"({KNOWN_SCHEMA_VERSIONS}); loading on a best-effort basis.",
            stacklevel=3,
        )


_SCHEMA_DIR = Path(__file__).parent / "schema"

PathLike = str | os.PathLike


def _schema_path(version: str) -> Path:
    return _SCHEMA_DIR / f"sdm-{version}.schema.json"


def load_schema(version: str | None = None) -> dict[str, Any]:
    """Return the parsed JSON Schema for ``version``.

    ``None`` (default) means ``LATEST_SCHEMA_VERSION``, the newest schema
    this package ships. Any member of ``KNOWN_SCHEMA_VERSIONS`` is accepted;
    anything else raises ``ValueError``.
    """
    if version is None:
        version = LATEST_SCHEMA_VERSION
    if version not in KNOWN_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unknown .sdm schema version {version!r}; known: {KNOWN_SCHEMA_VERSIONS}."
        )
    with _schema_path(version).open() as fh:
        return json.load(fh)


@functools.cache
def _dispatch_schema_for(version: str) -> dict[str, Any]:
    """The schema for ``version`` with SDF, field and expression nodes dispatched on ``type``.

    Same contract as :func:`load_schema`, in a form whose validation time is linear in nesting
    depth when a document is rejected; see ``schema/_dispatch.py``. Callers must not mutate it.
    """
    from software_defined_matter.schema._dispatch import dispatch_schema

    return dispatch_schema(load_schema(version))


@functools.cache
def _compiled_schema(version: str) -> Any:
    """``jsonschema-rs``'s compiled validator for ``version``, or ``None`` without the package.

    It implements draft 2020-12 in full, ``unevaluatedProperties`` included, and checks a CEM
    document of about 24,000 numbers in about a millisecond where ``jsonschema`` takes seconds
    (every number may also be an expression, so each is tried against both).
    """
    try:
        import jsonschema_rs
    except ImportError:
        return None
    return jsonschema_rs.validator_for(_dispatch_schema_for(version))


@functools.cache
def _reference_validator(version: str) -> Any:
    """``jsonschema``'s validator for ``version``, with the schema checked once rather than on
    every call as ``jsonschema.validate`` does."""
    import jsonschema

    schema = _dispatch_schema_for(version)
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def _first_error(doc: dict[str, Any], version: str) -> Any:
    """The error to report for a rejected ``doc``, or None when ``jsonschema`` accepts it.

    The deepest error, which names the node that is wrong: the errors above it are only the
    containers that failed because of it, and the library's own pick (``best_match``) favours
    those shallower ones. The top-level ``oneOf`` (part or assembly) reports its branches' errors
    as ``context``, so those are searched too. Ties keep the first reported.
    """

    def leaves(error: Any) -> list[Any]:
        return [error, *(leaf for sub in error.context or () for leaf in leaves(sub))]

    errors = [
        leaf for error in _reference_validator(version).iter_errors(doc) for leaf in leaves(error)
    ]
    return max(errors, key=lambda e: len(e.absolute_path), default=None)


def _is_plain_json(node: Any) -> bool:
    """Whether ``node`` holds only what JSON can carry, by exact type: dicts with string keys,
    lists, strings, booleans, None, ints and finite floats. A numpy scalar or array, a tuple, or
    a NaN or infinity makes it False."""
    t = type(node)
    if t is dict:
        return all(type(k) is str and _is_plain_json(v) for k, v in node.items())
    if t is list:
        return all(_is_plain_json(v) for v in node)
    if t is float:
        return math.isfinite(node)
    return t in (str, int, bool) or node is None


#: Deepest container nesting a document may have. A real design nests a few dozen levels; the cap
#: keeps a hostile or runaway document from exhausting the validators' stack.
MAX_NESTING_DEPTH = 256


def _check_nesting_depth(doc: Any) -> None:
    """Raise ``jsonschema.ValidationError`` when ``doc`` nests containers deeper than
    :data:`MAX_NESTING_DEPTH`. Iterative, so it cannot hit the recursion limit itself."""
    import jsonschema

    stack: list[tuple[Any, int]] = [(doc, 1)]
    while stack:
        node, depth = stack.pop()
        if not isinstance(node, (dict, list)):
            continue
        if depth > MAX_NESTING_DEPTH:
            raise jsonschema.ValidationError(
                f"document nests containers deeper than {MAX_NESTING_DEPTH} levels"
            )
        children = node.values() if isinstance(node, dict) else node
        stack.extend((child, depth + 1) for child in children)


def _as_plain_json(node: Any) -> Any:
    """``node`` as plain JSON (see :func:`_is_plain_json`), or ``_NOT_JSON`` when it cannot be.

    The only conversion is a ``float`` subclass, which in practice is ``numpy.float64`` from a
    Python build, to a ``float``: ``jsonschema`` treats the two identically, so the verdict
    cannot change. Anything else JSON cannot carry (a tuple, an array, a numpy integer, NaN,
    infinity) stays unconvertible and the reference validator decides alone, as before.
    """
    t = type(node)
    if t is dict:
        out = {}
        for k, v in node.items():
            if type(k) is not str or (c := _as_plain_json(v)) is _NOT_JSON:
                return _NOT_JSON
            out[k] = c
        return out
    if t is list:
        items = [_as_plain_json(v) for v in node]
        return _NOT_JSON if any(c is _NOT_JSON for c in items) else items
    if isinstance(node, float) and t is not bool:
        return float(node) if math.isfinite(node) else _NOT_JSON
    return node if t in (str, int, bool) or node is None else _NOT_JSON


_NOT_JSON = object()


def validate_schema(doc: dict[str, Any]) -> None:
    """Check ``doc`` against the JSON Schema of its declared version.

    Checked against the schema in its per-type dispatch form (:func:`_dispatch_schema_for`),
    whose validation time grows linearly with nesting depth, and not deeper than
    :data:`MAX_NESTING_DEPTH` containers. The compiled validator decides for a plain-JSON
    document (``numpy.float64`` values are first read as ``float``); when it rejects,
    ``jsonschema`` runs on the same document so the error raised is the reference
    implementation's ``ValidationError``, naming the deepest node at fault with its path and
    message. A document holding anything else JSON cannot carry (NaN, infinity, tuples, numpy
    integers or arrays, which Python's jsonschema may take as numbers and sdm-core's semantic
    checks reject later) goes to ``jsonschema`` alone, as does every document when
    ``jsonschema-rs`` is not installed. That path is exponential in nesting depth even for a
    valid document, since ``jsonschema`` re-checks every nested node for
    ``unevaluatedProperties``.
    ``tests/test_schema_validators_agree.py`` holds the two to the same verdict.
    """
    _check_nesting_depth(doc)
    version = _schema_version_for(doc)
    plain = doc if _is_plain_json(doc) else _as_plain_json(doc)
    compiled = _compiled_schema(version) if plain is not _NOT_JSON else None
    if compiled is not None and compiled.is_valid(plain):
        return
    error = _first_error(doc, version)
    if error is not None:
        raise error
    if compiled is not None:  # the reference accepts a plain-JSON document jsonschema-rs rejected
        warnings.warn(
            "jsonschema-rs rejected a document that jsonschema accepts; the document is accepted. "
            "Please report it with the document.",
            stacklevel=2,
        )


def _schema_version_for(doc: dict[str, Any]) -> str:
    """The schema version to validate ``doc`` against.

    Dispatches on the document's own declared ``schema_version``: each
    version pins itself with a ``const``, so a 0.2 file can never validate
    against the 0.3 schema by accident. Unknown or absent declarations fall
    back to ``FALLBACK_SCHEMA_VERSION``, whose permissive pattern lets a
    well-formed future version validate structurally and warn instead of
    fail (see :func:`_warn_if_version_mismatch`).
    """
    sv = doc.get("schema_version")
    if sv in KNOWN_SCHEMA_VERSIONS:
        return sv
    return FALLBACK_SCHEMA_VERSION


def validate(source: PathLike | dict[str, Any] | Part | Assembly) -> None:
    """Validate a ``.sdm`` file, dict, or :class:`Part`.

    Runs the JSON Schema check and the semantic checks in
    :mod:`software_defined_matter.sdf.validate` (which catch e.g. a ``plane``
    used as a material root, or a primitive kind/kwarg that no JSON Schema
    version constrains). After structural and semantic checks pass, warns
    when modifiers or blends lack the required input distance contracts.

    Raises:
        jsonschema.ValidationError: If the document does not conform to the
            JSON Schema for its declared version.
        software_defined_matter.sdf.validate.UnboundedRootError: If any
            material region's SDF tree would be unbounded.
        software_defined_matter.sdf.validate.SemanticValidationError: If any
            SDF node names a kind / op / modifier / deform / method the wire
            contract does not declare, carries a wrong, missing or
            wrong-shaped kwarg, sits at a dimension it cannot occupy, or
            holds a ``$ref`` naming a param the document does not define.
            Raised on a document of any declared version.
        software_defined_matter.sdf.param_refs.UndeclaredParamRefError: If any
            expression or animation track names an undeclared parameter.
        software_defined_matter.sdf.param_refs.ParamRelationError: If a
            parameter relation contains a metric or participates in a cycle.
    """
    from software_defined_matter.assembly.model import Assembly
    from software_defined_matter.sdf.param_refs import (
        validate_param_refs,
        validate_param_relations,
    )
    from software_defined_matter.sdf.validate import (
        validate_document_semantics,
        validate_material_tree,
    )

    if isinstance(source, (Part, Assembly)):
        doc = source.to_dict()
    elif isinstance(source, dict):
        doc = source
    else:
        with Path(source).open() as fh:
            doc = json.load(fh)

    validate_schema(doc)
    if doc.get("kind") == "assembly":
        Assembly.from_dict(doc)
        return
    if "ports" in doc:
        Part.from_dict(doc).validate_ports()
    for region in doc.get("materials", []) or []:
        if region.get("sdf_tree") is not None:
            validate_material_tree(region["sdf_tree"], region_name=region.get("name", ""))
    validate_document_semantics(doc)
    from software_defined_matter.kinematics_validation import validate_kinematics

    validate_kinematics(doc)
    validate_param_refs(doc)
    validate_param_relations(doc)
    from software_defined_matter.sdf.validate import warn_distance_consumers

    part = source if isinstance(source, Part) else Part.from_dict(doc)
    for i, region in enumerate(part.materials):
        warn_distance_consumers(region.sdf_tree, part, path=f"materials[{i}].sdf_tree")
    _warn_if_version_mismatch(doc)


def load(path: PathLike, *, b_validate_schema: bool = True) -> Part | Assembly:
    """Load a Part or Assembly declaration from the shared document format.

    Structural and local semantic validation run by default;
    ``b_validate_schema=False`` skips both, not only the JSON Schema. Use ``load_bundle``
    to resolve and validate external references, promotions, and bindings.
    """
    with Path(path).open() as fh:
        doc = json.load(fh)
    if b_validate_schema:
        validate(doc)
    return Assembly.from_dict(doc) if doc.get("kind") == "assembly" else Part.from_dict(doc)


def load_part(path: PathLike, *, b_validate_schema: bool = True) -> Part:
    """Load a part for consumers that cannot yet evaluate assemblies."""
    document = load(path, b_validate_schema=b_validate_schema)
    if not isinstance(document, Part):
        raise TypeError("load_part expected a Part; use load or load_bundle for an Assembly")
    return document


def save(
    part: Part | Assembly,
    path: PathLike,
    *,
    b_validate_schema: bool = True,
    n_indent: int | None = 2,
) -> None:
    """Save a :class:`Part` to an ``.sdm`` file.

    Args:
        part: The part to serialise.
        path: Path to write the ``.sdm`` file to.
        b_validate_schema: If True (default), the serialised dict is
            validated against the schema before it is written. False
            skips the semantic checks as well as the JSON Schema.
        n_indent: JSON indent; set to ``None`` for a compact single-line file.
    """
    doc = part.to_dict()
    if b_validate_schema:
        validate(doc)
    with Path(path).open("w") as fh:
        json.dump(doc, fh, indent=n_indent)


__all__ = ["load_part", "load", "load_schema", "save", "validate"]
