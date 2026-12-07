"""`validity.minimal`: does everything on a part's graph have a reason, and is the graph minimal?"""

from __future__ import annotations

from typing import Any

from software_defined_matter.model import MaterialRegion, Param, Part
from software_defined_matter.validity.coverage import number_coverage
from software_defined_matter.validity.minimal import param_reasons, redundancy

ROOT = "materials[body]"


def ref(name: str) -> dict[str, str]:
    return {"$ref": name}


def sphere(r: Any) -> dict[str, Any]:
    return {"type": "primitive", "kind": "sphere", "params": {"r": r}}


def move(t: list[Any], child: dict[str, Any]) -> dict[str, Any]:
    return {"type": "transform", "transform": "translate", "params": {"t": t}, "child": child}


def op(name: str, *children: dict[str, Any]) -> dict[str, Any]:
    return {"type": "op", "op": name, "children": list(children)}


def part(tree: dict[str, Any], **metadata: Any) -> Part:
    params = {
        "R": Param("R", 10.0, True, (2.0, 20.0), "mm"),
        "t": Param("t", 1.5, True, (0.5, 3.0), "mm"),
        "spare": Param("spare", 4.0, True, (1.0, 9.0), "mm"),
        "r_in": Param(
            "r_in",
            None,
            unit="mm",
            expr={
                "type": "binop",
                "op": "-",
                "lhs": {"type": "param", "name": "R"},
                "rhs": {"type": "param", "name": "t"},
            },
        ),  # fmt: skip
    }
    return Part("p", params, [MaterialRegion(1, "body", tree)], metadata=metadata)


def reasons(p: Part) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in param_reasons(p, number_coverage(p))}


SHELL = op("subtract", sphere(ref("R")), sphere(ref("r_in")))


def test_a_param_reaching_nothing_has_no_reason_to_be_there() -> None:
    assert reasons(part(SHELL))["spare"]["status"] == "unused"


def test_a_param_only_a_constraint_reads_is_on_the_graph() -> None:
    from software_defined_matter.model import Constraint

    p = part(SHELL)
    wall = {
        "type": "binop",
        "op": "-",
        "lhs": {"type": "param", "name": "t"},
        "rhs": {"type": "param", "name": "spare"},
    }
    p.constraints.append(Constraint("wall_at_least_spare", wall, ">=", 0.0))
    row = reasons(p)["spare"]
    assert (row["in_tree"], row["in_constraints"], row["status"]) == (0, 1, "no_reason")


def test_a_param_a_recorded_solve_reads_is_on_the_graph_and_says_which() -> None:
    """A builder's solve (a gear solve fitting tooth counts to a diameter) reads params the tree
    never does; the part records it in `metadata.solves`. Its inputs are on the graph, and each
    row names the solves it feeds."""
    p = part(SHELL)
    p.metadata["solves"] = [{"name": "fit", "inputs": ["spare"], "outputs": ["R"]}]
    row = reasons(p)["spare"]
    assert (row["in_tree"], row["status"], row["solves"]) == (0, "no_reason", ["fit"])
    assert reasons(p)["R"]["solved_by"] == "fit"


def test_a_param_reaches_the_tree_through_a_derived_param_that_does() -> None:
    row = reasons(part(SHELL))["t"]
    assert (row["in_tree"], row["via"], row["status"]) == (0, ["r_in"], "no_reason")


def test_a_derived_params_reason_is_its_expression() -> None:
    assert reasons(part(SHELL))["r_in"]["reason"] == {"kind": "derived"}


def test_a_written_down_source_is_a_reason() -> None:
    note = "design choice: thick enough to print"
    sources = {"params": {"R": {"uri": "spec/answers.md", "kind": "assumed", "note": note}}}
    row = reasons(part(SHELL, sources=sources))["R"]
    assert row["status"] == "ok"
    assert row["reason"] == {"kind": "assumed", "uri": "spec/answers.md", "note": note}


def test_a_transform_that_does_nothing_is_flagged() -> None:
    flags = redundancy(move([0.0, 0.0, 0.0], sphere(ref("R"))), ROOT)
    assert [f["code"] for f in flags[ROOT]] == ["identity"]
    assert redundancy(move([1.0, 0.0, 0.0], sphere(ref("R"))), ROOT) == {}


def test_a_boolean_of_one_shape_is_flagged() -> None:
    assert [f["code"] for f in redundancy(op("union", sphere(1.0)), ROOT)[ROOT]] == ["single"]


def test_a_union_inside_a_union_is_flagged_and_a_subtract_inside_a_union_is_not() -> None:
    inner = f"{ROOT}.children[1]"
    tree = op("union", sphere(1.0), op("union", sphere(2.0), sphere(3.0)))
    assert [f["code"] for f in redundancy(tree, ROOT)[inner]] == ["nested"]
    other = op("union", sphere(1.0), op("subtract", sphere(2.0), sphere(3.0)))
    assert inner not in redundancy(other, ROOT)


def test_two_translates_in_a_row_are_flagged_on_the_outer_one() -> None:
    flags = redundancy(move([1.0, 0, 0], move([0, 2.0, 0], sphere(1.0))), ROOT)
    assert [f["code"] for f in flags[ROOT]] == ["stacked"]


def test_a_shape_written_out_twice_is_flagged_once_per_copy_at_its_top() -> None:
    lug = move([5.0, 0, 0], op("subtract", sphere(2.0), sphere(1.0)))
    flags = redundancy(op("union", lug, lug, sphere(9.0)), ROOT)
    assert sorted(flags) == [f"{ROOT}.children[0]", f"{ROOT}.children[1]"]
    assert all(f[0]["code"] == "repeated" for f in flags.values())
