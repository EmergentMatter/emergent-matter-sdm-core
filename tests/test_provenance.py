"""A param's or a constraint's source round-trips through a saved part and never changes its
geometry.

Sources live in ``Part.metadata``, so a part that carries them validates against the schema
version it already had, and its SDF evaluation and param binding are the same as without
them. A source is a pointer to a document, a reason, or both. A malformed one, or one that
would carry content instead of pointing at it, is refused with a message naming the field.
"""

from __future__ import annotations

import json

import jax.numpy as jnp
import jsonschema
import numpy as np
import pytest

from software_defined_matter import (
    MaterialRegion,
    Param,
    Part,
    load_part,
    make_param_ref,
    min_schema_version_for,
    save,
    sdf_primitive,
    validate,
)
from software_defined_matter.dsl.expr import expr_param
from software_defined_matter.dsl.resolve import make_binding
from software_defined_matter.model import Constraint
from software_defined_matter.provenance import (
    CONSTRAINTS_SECTION,
    MAX_NOTE_CHARS,
    MAX_URI_CHARS,
    METADATA_KEY,
    PARAMS_SECTION,
    SOFT_KINDS,
    SOURCE_KINDS,
    Source,
    SourceError,
    constraint_source,
    param_source,
    set_constraint_source,
    set_param_source,
    validate_sources,
)
from software_defined_matter.sdf.compile import make_sdf_closure

DATASHEET = Source(
    uri="https://example.com/servo-datasheet.pdf",
    sha256="a" * 64,
    read="2026-11-24",
    kind="manufacturer",
    note="Table 2, mass without horn",
)


def _make_part() -> Part:
    """A servo stand-in: a sphere whose radius is a free param, plus a fixed mass param."""
    return Part(
        name="servo",
        params={
            "radius": Param("radius", 4.0, free=True, bounds=(1.0, 8.0), unit="mm"),
            "mass": Param("mass", 5.5, unit="g"),
        },
        materials=[MaterialRegion(0, "PA12", sdf_primitive("sphere", r=make_param_ref("radius")))],
    )


def test_a_source_round_trips_through_save_and_load(tmp_path):
    part = _make_part()
    set_param_source(part, "mass", DATASHEET)
    path = tmp_path / "servo.sdm"
    save(part, path)

    loaded = load_part(path)
    assert param_source(loaded, "mass") == DATASHEET
    assert param_source(loaded, "radius") is None
    assert validate_sources(loaded) == {PARAMS_SECTION: {"mass": DATASHEET}}
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["metadata"][METADATA_KEY][PARAMS_SECTION]["mass"] == DATASHEET.to_dict()


def test_a_uri_or_a_note_is_enough_and_unset_keys_stay_off_the_wire():
    pointer = Source(uri="datasheets/servo.pdf")
    assert pointer.to_dict() == {"uri": "datasheets/servo.pdf"}
    assert Source.from_dict(pointer.to_dict()) == pointer
    reason = Source(kind="design", note="Wide enough for the M3 insert.")
    assert reason.to_dict() == {"kind": "design", "note": "Wide enough for the M3 insert."}
    assert Source.from_dict(reason.to_dict()) == reason


def test_a_reference_into_one_of_our_packages_is_a_uri():
    uri = "emergent-matter-sdm-processes:formlabs_fuse1_pa12#min_clearance"
    assert Source(uri=uri, kind="process").uri == uri


@pytest.mark.parametrize(
    "uri",
    [
        "emergent-matter-sdm-processes:",
        "emergent-matter-sdm-processes:presets/fuse#min_clearance",
        "emergent-matter-sdm-processes://host/fuse",
    ],
    ids=["no-id", "path-in-id", "host"],
)
def test_a_malformed_package_reference_is_refused(uri):
    with pytest.raises(SourceError, match="package reference"):
        Source(uri=uri)


def test_another_package_namespace_is_a_refused_scheme():
    with pytest.raises(SourceError, match="scheme 'pypi'"):
        Source(uri="pypi:numpy#version")


def test_the_soft_kinds_are_kinds():
    assert set(SOFT_KINDS) <= set(SOURCE_KINDS)


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_every_listed_kind_is_accepted(kind):
    assert Source(uri="notes/mass.md", kind=kind).kind == kind


def test_clearing_a_source_removes_the_empty_metadata_section():
    part = _make_part()
    set_param_source(part, "mass", DATASHEET)
    set_param_source(part, "mass", None)
    assert METADATA_KEY not in part.metadata
    assert param_source(part, "mass") is None


def test_a_part_with_sources_validates_against_the_schema_version_it_already_had(tmp_path):
    plain = _make_part()
    sourced = _make_part()
    set_param_source(sourced, "mass", DATASHEET)
    assert min_schema_version_for(sourced) == min_schema_version_for(plain)
    validate(sourced.to_dict())
    save(sourced, tmp_path / "servo.sdm")


def test_a_source_key_on_the_param_record_itself_fails_the_schema():
    # The reason sources live in metadata: the param record is closed in every schema
    # version, so this would need a new public schema version.
    doc = _make_part().to_dict()
    doc["params"]["mass"]["source"] = DATASHEET.to_dict()
    with pytest.raises(jsonschema.ValidationError, match="source"):
        validate(doc)


def test_sources_change_neither_sdf_evaluation_nor_binding():
    plain = _make_part()
    sourced = _make_part()
    set_param_source(sourced, "mass", DATASHEET)
    set_param_source(sourced, "radius", Source(uri="cem/sizing.py", kind="computed"))

    points = jnp.array([[0.0, 0.0, 0.0], [3.0, 1.0, -2.0], [9.0, 0.0, 0.0]])
    tree = plain.materials[0].sdf_tree
    plain_fn = make_sdf_closure(tree, plain)
    sourced_fn = make_sdf_closure(sourced.materials[0].sdf_tree, sourced)
    # The same closure on the same inputs, so the results must be bit-identical.
    assert np.array_equal(np.asarray(plain_fn(points)), np.asarray(sourced_fn(points)))
    free_vec = jnp.array([6.0])
    assert np.array_equal(
        np.asarray(plain_fn(points, free_vec)), np.asarray(sourced_fn(points, free_vec))
    )

    plain_binding, sourced_binding = make_binding(plain), make_binding(sourced)
    assert sourced_binding.free_names == plain_binding.free_names
    assert sourced_binding.nominal() == plain_binding.nominal()
    assert np.array_equal(
        np.asarray(sourced_binding.initial_free_vector()),
        np.asarray(plain_binding.initial_free_vector()),
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"uri": ""}, r"Source\.uri: expected a non-empty string"),
        ({"uri": " datasheets/a.pdf"}, r"Source\.uri: expected no surrounding"),
        ({"uri": "/Users/someone/servo.pdf"}, r"Source\.uri: .*absolute path"),
        ({"uri": "C:\\datasheets\\servo.pdf"}, r"Source\.uri: .*absolute path"),
        ({"uri": "../other-repo/servo.pdf"}, r"Source\.uri: .*climbs out of it"),
        ({"uri": "data:application/pdf;base64,JVBERi0="}, r"scheme 'data'"),
        ({"uri": "file:///tmp/servo.pdf"}, r"scheme 'file'"),
        ({"uri": "https:///servo.pdf"}, r"Source\.uri: expected an http\(s\) URL with a host"),
        ({"uri": "x" * (MAX_URI_CHARS + 1)}, r"Source\.uri: expected at most"),
        ({"uri": "a.pdf", "sha256": "ABC"}, r"Source\.sha256: expected 64 lower-case hex"),
        ({"uri": "a.pdf", "read": "24/11/2026"}, r"Source\.read: expected an ISO date"),
        ({"uri": "a.pdf", "read": "2026-02-30"}, r"Source\.read: expected an ISO date"),
        ({"uri": "a.pdf", "kind": "vendor"}, r"Source\.kind: expected one of"),
        ({"uri": "a.pdf", "note": "n" * (MAX_NOTE_CHARS + 1)}, r"Source\.note: expected at most"),
        ({"uri": "a.pdf", "note": 3}, r"Source\.note: expected a string or None"),
    ],
    ids=[
        "empty-uri",
        "padded-uri",
        "posix-absolute",
        "windows-absolute",
        "parent-dir",
        "data-uri",
        "file-uri",
        "url-without-host",
        "uri-too-long",
        "bad-sha256",
        "non-iso-date",
        "impossible-date",
        "unknown-kind",
        "note-too-long",
        "note-not-str",
    ],
)
def test_a_malformed_pointer_is_refused_naming_the_field(kwargs, message):
    with pytest.raises(SourceError, match=message):
        Source(**kwargs)


def test_a_pointer_with_an_extra_key_is_refused_so_content_cannot_ride_along():
    with pytest.raises(SourceError, match=r"got unexpected \['content'\]"):
        Source.from_dict({"uri": "a.pdf", "content": "the whole data sheet"})


def test_a_source_with_neither_a_uri_nor_a_note_is_refused():
    with pytest.raises(SourceError, match="expected a uri, a note or both"):
        Source.from_dict({"kind": "assumed"})


def test_setting_a_source_on_an_unknown_param_is_refused():
    with pytest.raises(KeyError, match="no param 'torque'"):
        set_param_source(_make_part(), "torque", DATASHEET)


def test_validation_flags_a_source_whose_param_is_gone():
    part = _make_part()
    set_param_source(part, "mass", DATASHEET)
    del part.params["mass"]
    with pytest.raises(SourceError, match=r"params the part does not define: \['mass'\]"):
        validate_sources(part)


def test_validation_flags_a_malformed_pointer_written_by_hand():
    part = _make_part()
    part.metadata[METADATA_KEY] = {PARAMS_SECTION: {"mass": {"uri": "/abs/servo.pdf"}}}
    with pytest.raises(SourceError, match=r"Part 'servo', param 'mass': Source\.uri"):
        validate_sources(part)


def test_validation_flags_an_unknown_section():
    part = _make_part()
    part.metadata[METADATA_KEY] = {"materials": {}}
    with pytest.raises(SourceError, match=r"got unexpected \['materials'\]"):
        validate_sources(part)


def test_a_part_without_sources_validates_to_nothing():
    assert validate_sources(_make_part()) == {}


def _with_rule(part: Part) -> Part:
    part.constraints.append(Constraint("light", expr_param("mass"), "<=", 6.0))
    return part


def test_a_constraint_source_round_trips_and_validates_beside_the_params(tmp_path):
    part = _with_rule(_make_part())
    why = Source(uri="requirements/approved.json#R1", kind="requirement", note="approved")
    set_constraint_source(part, "light", why)
    set_param_source(part, "mass", DATASHEET)
    path = tmp_path / "servo.sdm"
    save(part, path)
    loaded = load_part(path)
    assert constraint_source(loaded, "light") == why
    assert validate_sources(loaded) == {
        PARAMS_SECTION: {"mass": DATASHEET},
        CONSTRAINTS_SECTION: {"light": why},
    }


def test_setting_a_source_on_an_unknown_constraint_is_refused():
    with pytest.raises(KeyError, match="no constraint 'heavy'"):
        set_constraint_source(_make_part(), "heavy", DATASHEET)


def test_validation_flags_a_source_whose_constraint_is_gone():
    part = _with_rule(_make_part())
    set_constraint_source(part, "light", Source(kind="design", note="keep it light"))
    part.constraints.clear()
    with pytest.raises(SourceError, match=r"constraints the part does not define: \['light'\]"):
        validate_sources(part)


def test_the_sources_a_cem_builder_writes_validate():
    """The shapes a CEM builder writes: a design
    choice and a solved value as notes alone, a process rule and its check citing the preset,
    and an approved requirement citing its line."""
    part = _with_rule(_make_part())
    part.metadata[METADATA_KEY] = {
        PARAMS_SECTION: {
            "radius": {"kind": "design", "note": "Face width of every gear; " + "x" * 300},
            "mass": {
                "kind": "process",
                "uri": "emergent-matter-sdm-processes:formlabs_fuse1_pa12#min_clearance",
                "note": "min clearance of Formlabs Fuse 1+ 30W (datasheet): Formlabs design guide",
            },
        },
        CONSTRAINTS_SECTION: {
            "light": {"kind": "requirement", "uri": "r.json#R1", "note": "approved"},
        },
    }
    got = validate_sources(part)
    assert got[PARAMS_SECTION]["mass"].kind == "process"
    assert got[CONSTRAINTS_SECTION]["light"].uri == "r.json#R1"
