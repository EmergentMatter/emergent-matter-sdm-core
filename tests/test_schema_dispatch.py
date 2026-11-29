"""The per-type dispatch schema accepts exactly what the published ``oneOf`` schema accepts.

``io.validate_schema`` checks against ``schema/_dispatch.py``'s rewrite of the published schema.
The published schema stays here, unchanged, as the oracle: over the conformance corpus, every
example, and seeded mutations of them, the two must give the same verdict (so the rewrite never
accepts what the oracle rejects, nor rejects what it accepts), for every schema version.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import jsonschema
import jsonschema_rs
import pytest

from software_defined_matter import io as sdm_io
from software_defined_matter.model import KNOWN_SCHEMA_VERSIONS
from software_defined_matter.schema._dispatch import DISPATCHED_DEFS, dispatch_schema

ROOT = Path(__file__).resolve().parent.parent
CONFORMANCE = ROOT / "src" / "software_defined_matter" / "schema" / "conformance"
DOCS = (
    sorted(CONFORMANCE.glob("valid/*.sdm"))
    + sorted(CONFORMANCE.glob("invalid/*.sdm"))
    + sorted((ROOT / "examples").glob("*.sdm"))
)


def _branch_types(version: str) -> set[str]:
    """Every node ``type`` const in the published schema's dispatched ``oneOf`` definitions."""
    defs = sdm_io.load_schema(version)["$defs"]
    return {
        branch["properties"]["type"]["const"]
        for name in DISPATCHED_DEFS
        for branch in defs[name]["oneOf"]
    }


#: Read from the schemas, so a node type added later is mutated too.
NODE_TYPES = set().union(*(_branch_types(v) for v in KNOWN_SCHEMA_VERSIONS))


def _oracle(version: str) -> Any:
    """The published schema, compiled; ``is_valid`` is fast in both directions."""
    return jsonschema_rs.validator_for(sdm_io.load_schema(version))


def _new(version: str) -> Any:
    return jsonschema_rs.validator_for(dispatch_schema(sdm_io.load_schema(version)))


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


@pytest.mark.parametrize("path", DOCS, ids=[p.name for p in DOCS])
def test_the_dispatch_schema_gives_the_published_verdict_on_the_corpus(path: Path) -> None:
    doc = _load(path)
    version = sdm_io._schema_version_for(doc)
    assert _new(version).is_valid(doc) == _oracle(version).is_valid(doc)


@pytest.mark.parametrize("path", DOCS, ids=[p.name for p in DOCS])
def test_the_dispatch_schema_gives_jsonschemas_published_verdict_on_the_corpus(path: Path) -> None:
    doc = _load(path)
    version = sdm_io._schema_version_for(doc)
    try:
        jsonschema.validate(doc, sdm_io.load_schema(version))
        old = True
    except jsonschema.ValidationError:
        old = False
    assert _new(version).is_valid(doc) == old


def _nodes(doc: Any, path: tuple = ()) -> list[tuple[tuple, dict[str, Any]]]:
    """Every dict that carries a known node ``type``, with its path."""
    found: list[tuple[tuple, dict[str, Any]]] = []
    if isinstance(doc, dict):
        if doc.get("type") in NODE_TYPES:
            found.append((path, doc))
        for k, v in doc.items():
            found += _nodes(v, (*path, k))
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            found += _nodes(v, (*path, i))
    return found


def _mutate(doc: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    nodes = [n for _, n in _nodes(out)]
    if not nodes:
        out["surprise"] = 1
        return out
    node = rng.choice(nodes)
    action = rng.choice(
        ["drop_key", "add_key", "swap_type", "bad_type", "no_type", "bad_kwarg", "drop_type_field"]
    )
    if action == "drop_key":
        keys = [k for k in node if k != "type"]
        if keys:
            del node[rng.choice(keys)]
    elif action == "add_key":
        node["surprise"] = rng.choice([1, "x", None, [1]])
    elif action == "swap_type":
        node["type"] = rng.choice(sorted(NODE_TYPES))
    elif action == "bad_type":
        node["type"] = rng.choice(["nope", 7, None, ["op"], {"a": 1}, ""])
    elif action == "no_type":
        del node["type"]
    elif action == "bad_kwarg":
        for key in ("params", "kind", "op", "transform", "modifier", "deform", "method", "child"):
            if key in node:
                node[key] = rng.choice(["wrong", 3, [1, 2], {"k": "v"}, None])
                break
    else:
        node["type"] = rng.choice(["primitive", "op", "field"])
        node.pop("kind", None)
    return out


def _mutations() -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(20260328)
    sources = [(p.name, _load(p)) for p in DOCS]
    return [
        (f"{name}#{i}", _mutate(doc, rng))
        for i in range(200)
        for name, doc in [sources[i % len(sources)]]
    ]


MUTATIONS = _mutations()


@pytest.mark.parametrize(("label", "doc"), MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_the_dispatch_schema_gives_the_published_verdict_on_mutations(
    label: str, doc: dict[str, Any]
) -> None:
    version = sdm_io._schema_version_for(doc)
    old, new = _oracle(version).is_valid(doc), _new(version).is_valid(doc)
    assert new <= old, "the dispatch schema accepted a document the published schema rejects"
    assert new == old


def test_the_mutations_exercise_both_verdicts() -> None:
    verdicts = {_oracle(sdm_io._schema_version_for(d)).is_valid(d) for _, d in MUTATIONS}
    assert verdicts == {True, False}


@pytest.mark.parametrize("version", KNOWN_SCHEMA_VERSIONS)
def test_every_known_version_is_rewritten_and_agrees_on_its_conformance_documents(
    version: str,
) -> None:
    published = sdm_io.load_schema(version)
    rewritten = dispatch_schema(published)
    assert rewritten != published, "the rewrite should apply to every shipped version"
    for name in DISPATCHED_DEFS:
        # _dispatch_def falls back to the slow oneOf rather than fail; that keeps the verdict
        # but loses the speedup, so a fallback on any definition fails here.
        assert "oneOf" not in rewritten["$defs"][name], f"{name} fell back to oneOf in {version}"
    for path in CONFORMANCE.glob(f"*/*_{version}.sdm"):
        doc = _load(path)
        assert _new(version).is_valid(doc) == _oracle(version).is_valid(doc), path.name


def _nested(depth: int) -> dict[str, Any]:
    node: dict[str, Any] = {"type": "primitive", "kind": "sphere", "params": {"r": 1.0}}
    for _ in range(depth):
        leaf = {"type": "primitive", "kind": "sphere", "params": {"r": 1.0}}
        node = {"type": "op", "op": "union", "children": [node, leaf]}
    return node


def _part_with(tree: dict[str, Any]) -> dict[str, Any]:
    doc = _load(CONFORMANCE / "valid" / "minimal_0.7.sdm")
    doc["materials"][0]["sdf_tree"] = tree
    return doc


def test_deep_nesting_gives_the_published_verdict() -> None:
    for depth in (1, 10, 40):
        good = _part_with(_nested(depth))
        bad = _part_with(_nested(depth))
        node = bad["materials"][0]["sdf_tree"]
        while "children" in node:
            node = node["children"][0]
        node["surprise"] = 1
        for doc, expected in ((good, True), (bad, False)):
            assert _oracle("0.7").is_valid(doc) is expected
            assert _new("0.7").is_valid(doc) is expected


def test_a_deeply_nested_rejection_is_reported_quickly_and_at_the_node_at_fault() -> None:
    doc = _part_with(_nested(12))
    node = doc["materials"][0]["sdf_tree"]
    depth_path = ["materials", 0, "sdf_tree"]
    while "children" in node:
        node = node["children"][0]
        depth_path += ["children", 0]
    node["surprise"] = 1
    start = time.perf_counter()
    with pytest.raises(jsonschema.ValidationError) as caught:
        sdm_io.validate_schema(doc)
    assert time.perf_counter() - start < 5.0
    assert list(caught.value.absolute_path) == depth_path
    assert "surprise" in caught.value.message


@pytest.mark.parametrize(
    "type_value", ["nope", 7, None, ["op"], ""], ids=["unknown", "int", "null", "list", "empty"]
)
def test_an_unknown_or_non_string_type_is_rejected(type_value: Any) -> None:
    doc = _part_with({"type": "primitive", "kind": "sphere", "params": {"r": 1.0}})
    doc["materials"][0]["sdf_tree"]["type"] = type_value
    with pytest.raises(jsonschema.ValidationError):
        sdm_io.validate_schema(doc)


def test_a_missing_type_is_rejected() -> None:
    doc = _part_with({"kind": "sphere", "params": {"r": 1.0}})
    with pytest.raises(jsonschema.ValidationError):
        sdm_io.validate_schema(doc)


def test_a_document_nested_past_the_depth_cap_is_rejected_not_crashed() -> None:
    doc = _part_with(_nested(1))
    deep: Any = {}
    for _ in range(sdm_io.MAX_NESTING_DEPTH + 10):
        deep = {"a": deep}
    doc["metadata"] = deep
    with pytest.raises(jsonschema.ValidationError, match="deeper than"):
        sdm_io.validate_schema(doc)


def test_the_published_schema_is_not_modified_by_the_rewrite() -> None:
    published = sdm_io.load_schema("0.7")
    before = copy.deepcopy(published)
    dispatch_schema(published)
    assert published == before


def _with_numpy_floats(node: Any) -> Any:
    import numpy as np

    if isinstance(node, dict):
        return {k: _with_numpy_floats(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_with_numpy_floats(v) for v in node]
    return np.float64(node) if type(node) is float else node


def test_a_deep_valid_document_holding_numpy_floats_validates_quickly() -> None:
    doc = _with_numpy_floats(_part_with(_nested(12)))
    start = time.perf_counter()
    sdm_io.validate_schema(doc)
    assert time.perf_counter() - start < 2.0


def test_numpy_floats_get_the_same_verdict_as_plain_floats() -> None:
    good = _part_with(_nested(3))
    bad = copy.deepcopy(good)
    bad["materials"][0]["sdf_tree"]["surprise"] = 1
    for doc, ok in ((good, True), (bad, False)):
        converted = _with_numpy_floats(doc)
        if ok:
            sdm_io.validate_schema(converted)
        else:
            with pytest.raises(jsonschema.ValidationError):
                sdm_io.validate_schema(converted)


def test_non_finite_and_tuple_documents_still_reach_the_reference_validator() -> None:
    assert sdm_io._as_plain_json({"a": float("nan")}) is sdm_io._NOT_JSON
    assert sdm_io._as_plain_json({"a": (1, 2)}) is sdm_io._NOT_JSON
    assert sdm_io._as_plain_json({"a": [1.5, True, None, "x"]}) == {"a": [1.5, True, None, "x"]}
