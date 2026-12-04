"""`validity.tree.audit_tree`: every check on the node it belongs to."""

from __future__ import annotations

from typing import Any

from software_defined_matter.model import MaterialRegion, Param, Part
from software_defined_matter.validity.tree import audit_tree

CAVITY = "materials[shell].children[1].child"


def hollow_sphere() -> Part:
    """A shell whose cavity radius `R - t` goes negative at R = 2, t = 3: one violation. The cavity
    sits at a typed-in offset, 0.25 along x: one magic number."""
    params = {
        "R": Param("R", 10.0, True, (2.0, 20.0), "mm"),
        "t": Param("t", 1.5, True, (0.5, 3.0), "mm"),
        "r_cavity": Param(
            "r_cavity",
            None,
            unit="mm",
            expr={
                "type": "binop",
                "op": "-",
                "lhs": {"type": "param", "name": "R"},
                "rhs": {"type": "param", "name": "t"},
            },
        ),
    }
    cavity = {"type": "primitive", "kind": "sphere", "params": {"r": {"$ref": "r_cavity"}}}
    tree = {
        "type": "op",
        "op": "subtract",
        "children": [
            {"type": "primitive", "kind": "sphere", "params": {"r": {"$ref": "R"}}},
            {
                "type": "transform",
                "transform": "translate",
                "params": {"t": [0.25, 0.0, 0.0]},
                "child": cavity,
            },
        ],
    }
    return Part("hollow", params, [MaterialRegion(1, "shell", tree)])


def node(report: dict[str, Any], node_id: str) -> dict[str, Any]:
    return next(n for n in report["nodes"] if n["id"] == node_id)


def test_a_violation_lands_on_its_node_with_the_failing_point() -> None:
    cavity = node(audit_tree(hollow_sphere()), CAVITY)
    assert (cavity["name"], cavity["status"]) == ("sphere", "violated")
    bad = [r for r in cavity["rules"] if r["status"] == "violated"]
    assert bad and bad[0]["witness"]["t"] >= bad[0]["witness"]["R"] - 1e-9


def test_a_violation_rolls_up_to_every_ancestor_and_no_sibling() -> None:
    report = audit_tree(hollow_sphere())
    assert node(report, "materials[shell]")["sub_status"] == "violated"
    assert node(report, "materials[shell].children[1]")["sub_status"] == "violated"
    assert node(report, "materials[shell].children[0]")["sub_status"] != "violated"


def test_a_typed_in_number_is_magic_on_the_node_that_holds_it() -> None:
    report = audit_tree(hollow_sphere())
    assert node(report, "materials[shell].children[1]")["magic"] == [
        {"slot": "t[0]", "value": 0.25}
    ]
    assert node(report, "materials[shell]")["sub_magic"] == 1


def test_a_node_lists_the_params_it_reads() -> None:
    report = audit_tree(hollow_sphere())
    assert node(report, CAVITY)["refs"] == ["r_cavity"]
    assert node(report, "materials[shell].children[0]")["refs"] == ["R"]
    assert node(report, "materials[shell].children[1]")["refs"] == []


def test_the_summary_counts_size_redundancy_and_params() -> None:
    s = audit_tree(hollow_sphere())["summary"]
    assert s["size"]["nodes"] == 4 and s["redundant"] == 0
    assert s["params"] == {"total": 3, "unused": 0, "no_reason": 2}


def _part(tree: dict, **params: Param) -> Part:
    return Part("p", dict(params), [MaterialRegion(1, "body", tree)])


def _sphere(r: Any) -> dict:
    return {"type": "primitive", "kind": "sphere", "params": {"r": r}}


def test_the_report_is_strict_json_when_a_rule_is_undefined_somewhere():
    """log(x) at x = 0 is undefined: the margin there is not a number JSON can carry."""
    import json

    part = _part(_sphere(1.0), x=Param("x", 0.5, True, (0.0, 1.0), "mm"))
    log_x = {"type": "unop", "op": "log", "child": {"type": "param", "name": "x"}}
    part.metadata["validity"] = [{"name": "log", "expr": log_x, "op": ">=", "rhs": -100.0}]
    report = audit_tree(part)
    json.dumps(report, allow_nan=False)  # raises on inf or nan
    (row,) = [r for r in report["part_rules"] if r["name"] == "log"]
    assert row.get("undefined") is True


def test_a_rule_reading_a_fixed_param_is_named_not_baked():
    named = _part(_sphere({"$ref": "r"}), r=Param("r", 2.0, unit="mm"))
    typed = _part(_sphere(2.0))
    (n,) = [r for node in audit_tree(named)["nodes"] for r in node["rules"]]
    (t,) = [r for node in audit_tree(typed)["nodes"] for r in node["rules"]]
    assert (n["baked"], t["baked"]) == (False, True)


def test_two_regions_with_one_name_get_their_own_ids():
    part = Part(
        "p", {}, [MaterialRegion(1, "body", _sphere(1.0)), MaterialRegion(2, "body", _sphere(2.0))]
    )
    report = audit_tree(part)
    assert report["roots"] == ["materials[body@0]", "materials[body@1]"]
    ids = [n["id"] for n in report["nodes"]]
    assert len(ids) == len(set(ids)) == 2
    assert all(len(n["rules"]) == 1 for n in report["nodes"])


def test_a_total_budget_reaches_the_audit():
    part = _part(_sphere({"$ref": "r"}), r=Param("r", 2.0, True, (1.0, 3.0), "mm"))
    report = audit_tree(part, seconds=0.0)
    assert report["summary"]["rules"]["undecided"] == 1


def test_a_pattern_of_copies_is_information_not_redundancy():
    lug = {"type": "op", "op": "subtract", "children": [_sphere(2.0), _sphere(1.0)]}

    def at(x: float) -> dict:
        return {
            "type": "transform",
            "transform": "translate",
            "params": {"t": [x, 0.0, 0.0]},
            "child": lug,
        }

    report = audit_tree(_part({"type": "op", "op": "union", "children": [at(1.0), at(5.0)]}))
    flags = [f for n in report["nodes"] for f in n["redundant"]]
    assert {f["code"] for f in flags} == {"pattern"}
    assert report["summary"]["redundant"] == 0
