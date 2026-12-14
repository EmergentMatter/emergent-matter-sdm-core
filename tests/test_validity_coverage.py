"""Number coverage finds every number in a part's graph that is not a param, an expression of
params, or a named constant, and says where it is.
"""

from __future__ import annotations

import math

from software_defined_matter.dsl.expr import expr_param, sub
from software_defined_matter.model import MaterialRegion, Param, Part
from software_defined_matter.validity.coverage import number_coverage


def _sphere(r: object) -> dict:
    return {"type": "primitive", "kind": "sphere", "params": {"r": r}}


def _part(tree: dict, **params: Param) -> Part:
    return Part("p", dict(params), [MaterialRegion(1, "body", tree)])


def _hollow(*, b_baked: bool) -> Part:
    params = {
        "R": Param("R", 10.0, True, (5.0, 20.0), "mm"),
        "t": Param("t", 1.5, True, (0.5, 3.0), "mm"),
    }
    if b_baked:
        kids = [_sphere(10.0), _sphere(8.5)]
    else:
        params["r_cavity"] = Param(
            "r_cavity", 8.5, unit="mm", expr=sub(expr_param("R"), expr_param("t"))
        )
        kids = [_sphere({"$ref": "R"}), _sphere({"$ref": "r_cavity"})]
    tree = {"type": "op", "op": "subtract", "children": kids}
    return Part("hollow", params, [MaterialRegion(1, "shell", tree)])


def test_a_part_built_from_refs_is_fully_covered():
    report = number_coverage(_hollow(b_baked=False))
    assert report.coverage == 1.0
    assert report.magic() == []
    assert report.count("ref") == 4  # two sphere radii, and R and t in r_cavity's expr


def test_the_same_part_with_its_numbers_baked_in_reports_each_number_and_where():
    report = number_coverage(_hollow(b_baked=True))
    assert report.coverage == 0.0
    assert [(n.value, n.path) for n in report.magic()] == [
        (10.0, "materials[shell]{subtract}.children[0]{sphere}.params.r"),
        (8.5, "materials[shell]{subtract}.children[1]{sphere}.params.r"),
    ]
    assert report.by_place() == [("sphere.r", 2)]


def test_math_constants_in_expressions_are_allowed_and_other_constants_are_magic():
    half = {"type": "binop", "op": "*", "lhs": 0.5, "rhs": {"$ref": "w"}}
    odd = {"type": "binop", "op": "-", "lhs": {"type": "num", "value": 80.0}, "rhs": {"$ref": "w"}}
    part = _part(
        {"type": "op", "op": "union", "children": [_sphere(half), _sphere(odd)]},
        w=Param("w", 4.0, True, (1.0, 8.0), "mm"),
    )
    report = number_coverage(part)
    assert report.count("math") == 1
    assert [n.value for n in report.magic()] == [80.0]


def test_zero_unit_and_float_noise_in_a_slot_are_neutral_not_magic():
    tree = {
        "type": "transform",
        "transform": "translate",
        "params": {"t": [0.0, math.cos(math.pi / 2), -1.0]},
        "child": _sphere({"$ref": "r"}),
    }
    report = number_coverage(_part(tree, r=Param("r", 2.0, True, (1.0, 3.0), "mm")))
    assert report.count("neutral") == 3
    assert report.magic() == []


def test_a_fixed_param_is_a_named_constant_and_needs_a_source():
    part = _part(_sphere({"$ref": "r"}), r=Param("r", 2.0, unit="mm"))
    report = number_coverage(part)
    assert report.count("constant") == 1 and report.coverage == 1.0
    assert report.unsourced_constants() == ["r"]
    part.metadata["sources"] = {"params": {"r": {"uri": "docs/spec.md"}}}
    assert number_coverage(part).unsourced_constants() == []


def test_numbers_in_an_extension_payload_count_and_say_so():
    tree = {
        "type": "extension",
        "id": "em.test.blob",
        "version": "1",
        "payload": {"size": 3.25, "scale": {"$ref": "s"}},
        "fallback": _sphere(1.0),
        "children": [],
    }
    report = number_coverage(_part(tree, s=Param("s", 1.0, True, (0.5, 2.0), "ratio")))
    assert [(n.value, n.path) for n in report.magic()] == [
        (3.25, "materials[body]{em.test.blob}.payload.size")
    ]
    assert report.count("ref") == 1


def test_a_raster_fields_grid_is_its_data_not_magic():
    """sdm-core requires a raster's origin, spacing and dims to be literal: they say where its
    samples are, so they are the field's data (like the payload), and the author has no param
    to put them in. The numbers around the raster still count."""
    raster = {
        "type": "primitive",
        "kind": "raster_field",
        "params": {
            "origin": [-1.5, -2.0, -1000.0],
            "spacing": [0.04, 0.04, 1000.0],
            "dims": [75, 100, 3],
            "encoding": "f16le",
            "data": "AAAA",
            "step_scale": 0.7,
        },
    }
    tree = {"type": "transform", "transform": "translate", "params": {"t": [3.5, 0, 0]},
            "child": raster}  # fmt: skip
    report = number_coverage(_part(tree))
    assert [(n.value, n.path) for n in report.magic()] == [
        (3.5, "materials[body]{translate}.params.t[0]"),
    ]


def test_a_node_of_a_type_with_no_rules_is_still_counted_and_descended():
    """The coverage walk once stopped at an unknown type, so a param read only
    under it looked unused."""
    from software_defined_matter.model import MaterialRegion, Param, Part
    from software_defined_matter.validity.coverage import number_coverage

    inner = {"type": "primitive", "kind": "sphere", "params": {"r": {"$ref": "r"}}}
    tree = {"type": "future_node", "params": {"k": 0.37}, "child": inner}
    part = Part("p", {"r": Param("r", 1.0, True, (0.5, 2.0), "mm")}, [MaterialRegion(1, "b", tree)])
    cov = number_coverage(part)
    assert cov.count("ref") == 1
    assert cov.count("magic") == 1


def test_polygon_curve_marks_are_structure_not_magic_numbers():
    """``curves`` lists edge indices into the outline, not dimensions."""
    verts = [[{"$ref": "a"}, 0], [{"$ref": "a"}, {"$ref": "a"}], [0, {"$ref": "a"}], [0, 0]]
    poly = {"type": "primitive", "kind": "polygon_2d",
            "params": {"vertices": verts, "curves": [[1, 3], [0, 2]]}}  # fmt: skip
    a = Param("a", 2.0, True, (1.0, 3.0), "mm")
    report = number_coverage(Part("p", {"a": a}, [MaterialRegion(1, "body", poly)]))
    assert not [n for n in report.numbers if ".curves" in n.path]
    assert [n.path for n in report.magic()] == []
