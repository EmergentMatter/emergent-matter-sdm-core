"""A validity audit proves a rule over the whole declared domain or returns a point where it fails.

Starts from the hollow sphere (outer radius ``R``, wall ``t``, cavity ``R - t``) and grows to
the node-rule table, derived params, constraints, declared rules and the statuses that are
not proofs.
"""

from __future__ import annotations

import math

import pytest

from software_defined_matter.dsl.expr import expr_metric, expr_param, sub
from software_defined_matter.model import Constraint, MaterialRegion, Param, Part
from software_defined_matter.validity import ValidityError, assert_valid, audit_part

CAVITY = "sphere.r > 0"
WALL = "subtract.wall to children[1] > 0: outer r minus cavity r"
SECTOR_TURN = "annular_sector.half_angle < pi: short of a full turn"
SECTOR_WIDTH = "annular_sector.inner_r < outer_r: the ring has width"


def _ref(name: str) -> dict:
    return {"$ref": name}


def _sphere(r: object) -> dict:
    return {"type": "primitive", "kind": "sphere", "params": {"r": r}}


def _sector(**slots: object) -> dict:
    """A reflex annular sector, with ``slots`` replacing its params."""
    params: dict[str, object] = {"inner_r": 1.0, "outer_r": 3.0, "half_angle": 2.5, "height": 2.0}
    return {"type": "primitive", "kind": "annular_sector", "params": params | slots}


def _hollow(R=(5.0, 50.0), t=(0.5, 4.0), *, b_derived=False, constraints=()) -> Part:  # noqa: N803
    params = {"R": Param("R", 10.0, True, R, "mm"), "t": Param("t", 1.0, True, t, "mm")}
    inner: object = sub(expr_param("R"), expr_param("t"))
    if b_derived:
        params["r_in"] = Param("r_in", 9.0, unit="mm", expr=inner)
        inner = _ref("r_in")
    tree = {"type": "op", "op": "subtract", "children": [_sphere(_ref("R")), _sphere(inner)]}
    return Part(
        "hollow_sphere", params, [MaterialRegion(1, "shell", tree)], constraints=list(constraints)
    )


def _part(tree: dict, **params: Param) -> Part:
    return Part("p", dict(params), [MaterialRegion(1, "body", tree)])


def _result(report, name: str, where_suffix: str = ""):
    hits = [
        r for r in report.results if r.rule.name == name and r.rule.where.endswith(where_suffix)
    ]
    assert len(hits) == 1, [str(r.rule) for r in report.results]
    return hits[0]


def test_the_hollow_sphere_is_proven_valid_over_its_whole_box():
    report = audit_part(_hollow())
    assert report.b_proven
    assert {r.basis for r in report.results} == {"proof"}
    assert len(report.results) == 3  # both radii and the wall


def test_the_wall_is_proven_although_plain_intervals_cannot_see_r_minus_r_cancel():
    wall = _result(audit_part(_hollow()), WALL)
    assert wall.status == "proven"
    assert wall.outcome.n_boxes == 1
    assert wall.outcome.enclosure.lo == pytest.approx(0.5, abs=1e-12)


def test_a_box_that_lets_the_cavity_vanish_returns_the_failing_corner():
    cavity = _result(audit_part(_hollow(R=(2.0, 20.0), t=(0.5, 3.0))), CAVITY, "children[1]")
    assert cavity.status == "violated"
    assert cavity.basis == "counterexample"
    assert cavity.outcome.witness == {"R": 2.0, "t": 3.0}
    assert cavity.outcome.d_witness_margin == pytest.approx(-1.0, abs=1e-12)
    assert cavity.outcome.b_witness_certain


def test_a_zero_wall_fails_a_strict_rule_exactly():
    wall = _result(audit_part(_hollow(t=(0.0, 4.0))), WALL)
    assert wall.status == "violated"
    assert wall.outcome.witness["t"] == 0.0
    assert wall.outcome.d_witness_margin == 0.0
    assert wall.outcome.b_witness_certain


def test_a_derived_param_is_seen_through_and_not_pinned_to_its_cached_value():
    # r_in's cached value is 9.0, which is positive; the box still lets it reach -1.
    report = audit_part(_hollow(R=(2.0, 20.0), t=(0.5, 3.0), b_derived=True))
    cavity = _result(report, CAVITY, "children[1]")
    assert cavity.status == "violated"
    assert cavity.outcome.witness == {"R": 2.0, "t": 3.0}


def test_a_constraint_narrows_the_domain_until_the_rule_is_proven():
    keep_core = Constraint("core", sub(expr_param("R"), expr_param("t")), ">=", 1.0)
    report = audit_part(_hollow(R=(2.0, 20.0), t=(0.5, 3.0), constraints=[keep_core]))
    assert report.b_proven
    assert _result(report, CAVITY, "children[1]").outcome.n_boxes > 1  # it had to split


def _capped(kind: str | None) -> Part:
    """``x`` in [0, 2], a constraint ``cap: x <= 1`` from a source of ``kind``, and a declared
    rule ``1.5 - x > 0``, which holds only under the cap."""
    from software_defined_matter.provenance import Source, set_constraint_source

    part = _part(_sphere(1.0), x=Param("x", 0.5, True, (0.0, 2.0), "mm"))
    part.constraints = [Constraint("cap", expr_param("x"), "<=", 1.0)]
    if kind is not None:
        set_constraint_source(part, "cap", Source(note="the cap", kind=kind))
    part.metadata["validity"] = [
        {"name": "room", "expr": sub(1.5, expr_param("x")), "op": ">", "rhs": 0.0}
    ]
    return part


@pytest.mark.parametrize("kind", ["process", "requirement"])
def test_a_soft_constraint_does_not_narrow_the_proof(kind):
    # A design may cross a soft constraint, so a proof that assumed it would not hold for
    # every design the part allows: at x = 1.8 the margin is -0.3.
    report = audit_part(_capped(kind))
    room = _result(report, "room")
    assert room.status == "violated"
    assert 1.5 <= room.outcome.witness["x"] <= 2.0
    assert report.unused_constraints == {
        "cap": f"soft ({kind}): a design may cross it, so no proof assumes it"
    }
    assert f"constraint not used: cap: soft ({kind})" in report.format()


@pytest.mark.parametrize("kind", [None, "design"])
def test_a_hard_constraint_still_narrows_the_proof(kind):
    report = audit_part(_capped(kind))
    assert _result(report, "room").status == "proven"
    assert report.unused_constraints == {}


def test_a_constraint_that_reads_a_metric_is_listed_as_unused():
    mass = Constraint("light", expr_metric("mass"), "<=", 10.0)
    report = audit_part(_hollow(constraints=[mass]))
    assert set(report.unused_constraints) == {"light"}
    assert "metric" in report.unused_constraints["light"]


@pytest.mark.parametrize(
    ("tree", "params", "rule", "witness"),
    [
        (
            {
                "type": "primitive",
                "kind": "round_box",
                "params": {"b": [_ref("w"), 5.0, 5.0], "r": _ref("r")},
            },
            {"w": (1.0, 10.0), "r": (0.5, 2.0)},
            "round_box.r <= min(b): rounding fits inside the half-extents",
            {"w": 1.0, "r": 2.0},
        ),
        (
            {
                "type": "modifier",
                "modifier": "onion",
                "params": {"thickness": _ref("w")},
                "child": _sphere(10.0),
            },
            {"w": (-1.0, 1.0)},
            "onion.thickness > 0",
            {"w": -1.0},
        ),
    ],
    ids=["round_box", "onion"],
)
def test_node_rules_find_the_corner_where_a_primitive_breaks(tree, params, rule, witness):
    ps = {n: Param(n, (lo + hi) / 2, True, (lo, hi), "mm") for n, (lo, hi) in params.items()}
    result = _result(audit_part(_part(tree, **ps)), rule)
    assert result.status == "violated"
    assert result.outcome.witness == witness


_SECTOR_UNITS = {"a": "rad", "ri": "mm"}


@pytest.mark.parametrize(
    ("slots", "bounds", "rule", "witness", "margin"),
    [
        (
            {"half_angle": _ref("a")},
            {"a": (-0.5, 1.0)},
            "annular_sector.half_angle > 0",
            {"a": -0.5},
            -0.5,
        ),
        ({"half_angle": _ref("a")}, {"a": (0.5, 3.5)}, SECTOR_TURN, {"a": 3.5}, math.pi - 3.5),
        # At pi the two bounding planes coincide and leave a seam through the ring.
        ({"half_angle": _ref("a")}, {"a": (0.5, math.pi)}, SECTOR_TURN, {"a": math.pi}, 0.0),
        ({"inner_r": _ref("ri")}, {"ri": (0.0, 4.0)}, SECTOR_WIDTH, {"ri": 4.0}, -1.0),
    ],
    ids=["half_angle below zero", "half_angle past pi", "half_angle at pi", "bore meets rim"],
)
def test_an_annular_sector_breaks_outside_zero_to_pi_or_when_its_ring_closes(
    slots, bounds, rule, witness, margin
):
    ps = {
        n: Param(n, (lo + hi) / 2, True, (lo, hi), _SECTOR_UNITS[n])
        for n, (lo, hi) in bounds.items()
    }
    result = _result(audit_part(_part(_sector(**slots), **ps)), rule)
    assert result.status == "violated"
    assert result.outcome.witness == witness
    assert result.outcome.d_witness_margin == pytest.approx(margin, abs=1e-12)
    assert result.outcome.b_witness_certain


def test_a_reflex_annular_sector_short_of_pi_with_no_bore_is_proven_valid():
    # Past pi/2 the sector is reflex and still the solid its formula describes. inner_r = 0
    # is no bore: a solid sector out from the axis.
    a = Param("a", 2.5, True, (0.1, 3.1), "rad")
    report = audit_part(_part(_sector(inner_r=0.0, half_angle=_ref("a")), a=a))
    assert report.b_proven
    assert report.covered == {"primitive:annular_sector": 1}


@pytest.mark.parametrize(
    ("tree", "params"),
    [
        (
            {
                "type": "primitive",
                "kind": "capsule",
                "params": {"a": [0.0, 0.0, 0.0], "b": [_ref("x"), 0.0, 0.0], "r": 1.0},
            },
            {"x": (0.0, 2.0)},
        ),
        (
            {"type": "primitive", "kind": "torus", "params": {"t": [1.0, _ref("t1")]}},
            {"t1": (0.25, 2.0)},
        ),
        *(
            (
                {
                    "type": "op",
                    "op": op,
                    "params": {"k": _ref("k")},
                    "children": [_sphere(2.0), _sphere(1.0)],
                },
                {"k": (0.0, 1.0)},
            )
            for op in ("smooth_union", "smooth_subtract", "smooth_intersect")
        ),
    ],
    ids=[
        "capsule ends meet",
        "torus hole closes",
        "smooth_union k=0",
        "smooth_subtract k=0",
        "smooth_intersect k=0",
    ],
)
def test_what_sdm_core_evaluates_is_not_flagged(tree, params):
    """sdm-core 1.4 evaluates each of these (coincident capsule ends as a
    sphere, k <= 0 as the hard boolean, a torus whose ring is narrower than its tube as a valid
    tube), so none is violated anywhere in its box."""
    ps = {n: Param(n, (lo + hi) / 2, True, (lo, hi), "mm") for n, (lo, hi) in params.items()}
    report = audit_part(_part(tree, **ps))
    assert [str(r.rule) for r in report.results if r.status == "violated"] == []


def test_a_declared_rule_in_metadata_is_checked_like_any_other():
    # The flying wing's case in miniature: does the servo fit inside the wing?
    tree = _sphere(_ref("wing_t"))
    part = _part(
        tree,
        wing_t=Param("wing_t", 20.0, True, (12.0, 30.0), "mm"),
        skin=Param("skin", 1.2, unit="mm"),
    )
    room = sub(
        expr_param("wing_t"), {"type": "binop", "op": "*", "lhs": 2.0, "rhs": expr_param("skin")}
    )
    part.metadata["validity"] = [
        {
            "name": "servo fits",
            "expr": room,
            "op": ">=",
            "rhs": 11.0,
            "note": "servo body 11 mm (data sheet)",
        }
    ]
    result = _result(audit_part(part), "servo fits")
    assert result.rule.origin == "declared"
    assert result.status == "violated"
    assert result.outcome.witness == {"wing_t": 12.0}
    assert result.outcome.d_witness_margin == pytest.approx(-1.4, abs=1e-12)


def test_a_malformed_declared_rule_is_reported_with_what_is_missing():
    """The audit runs on a request path: a malformed entry is that entry's unsupported result,
    and the part's other rules are still checked."""
    part = _hollow()
    part.metadata["validity"] = [{"name": "x", "expr": 1.0, "op": ">"}]
    report = audit_part(part)
    bad = _result(report, "metadata.validity[0]")
    assert bad.status == "unsupported"
    assert "metadata['validity'][0] is missing ['rhs']" in bad.detail
    assert _result(report, CAVITY, "children[1]").status == "proven"


def test_a_derived_param_with_bounds_must_stay_inside_them():
    part = _hollow(b_derived=True)
    part.params["r_in"] = Param(
        "r_in", 9.0, bounds=(1.0, 40.0), unit="mm", expr=sub(expr_param("R"), expr_param("t"))
    )
    report = audit_part(part)
    assert _result(report, "r_in >= 1 (its lower bound)").status == "proven"
    upper = _result(report, "r_in <= 40 (its upper bound)")
    assert upper.status == "violated"
    assert upper.outcome.witness == {"R": 50.0, "t": 0.5}


def test_a_free_param_without_bounds_makes_its_rules_unbounded_not_proven():
    part = _hollow()
    part.params["R"] = Param("R", 10.0, True, None, "mm")
    report = audit_part(part)
    assert _result(report, CAVITY, "children[0]").status == "unbounded"
    assert not report.b_proven


def test_a_value_outside_its_bounds_is_a_finding():
    part = _hollow()
    part.params["t"] = Param("t", 9.0, True, (0.5, 4.0), "mm")
    report = audit_part(part)
    assert report.findings == ["param 't': value 9 is outside its range [0.5, 4]"]
    assert not report.b_proven


def test_a_budget_too_small_to_prove_gives_evidence_and_says_so():
    # (R - 5)(R - 5) + 0.5 - t has its minimum inside the box, so it is not monotone and
    # one box is not enough: the plain product of (R - 5) with itself straddles zero.
    shifted = {"type": "binop", "op": "-", "lhs": _ref("R"), "rhs": 5.0}
    bowl = {"type": "binop", "op": "*", "lhs": shifted, "rhs": shifted}
    r = {
        "type": "binop",
        "op": "-",
        "lhs": {"type": "binop", "op": "+", "lhs": bowl, "rhs": 0.5},
        "rhs": _ref("t"),
    }
    part = _part(
        _sphere(r),
        R=Param("R", 2.0, True, (0.0, 10.0), "mm"),
        t=Param("t", 0.2, True, (0.1, 0.4), "mm"),
    )
    small = _result(audit_part(part, n_max_boxes=1), CAVITY)
    assert (small.status, small.basis) == ("undecided", "evidence")
    assert small.outcome.n_samples > 0 and small.outcome.d_min_sampled > 0
    full = _result(audit_part(part), CAVITY)
    assert full.status == "proven" and full.outcome.n_boxes > 1


def test_kinds_without_rules_are_reported_as_unchecked():
    tree = {
        "type": "op",
        "op": "union",
        "children": [
            _sphere(1.0),
            {"type": "primitive", "kind": "gyroid", "params": {"scale": 1.0}},
        ],
    }
    report = audit_part(_part(tree))
    assert report.unchecked == {"op:union": 1, "primitive:gyroid": 1}
    assert report.covered == {"primitive:sphere": 1}


def test_a_negative_round_is_an_inward_offset_and_not_a_violation():
    # Regression: the first table said round.r >= 0, and a wing's skin inset
    # (round with r = -skin) came out as a false violation.
    tree = {"type": "modifier", "modifier": "round", "params": {"r": -1.45}, "child": _sphere(10.0)}
    report = audit_part(_part(tree))
    assert report.b_proven
    assert report.unchecked == {"modifier:round": 1}


def test_assert_valid_raises_with_the_report_and_returns_it_when_proven():
    assert assert_valid(_hollow()).b_proven
    with pytest.raises(ValidityError, match=r"fails at R=2, t=3: margin -1"):
        assert_valid(_hollow(R=(2.0, 20.0), t=(0.5, 3.0)))


def test_a_rule_whose_power_overflows_is_audited_not_raised():
    """``y ** 3`` with y up to 1e104 escaped ``audit_part`` as an
    OverflowError."""
    part = _part(_sphere(1.0), y=Param("y", 1.0, True, (0.0, 1e104), "mm"))
    cube = {"type": "binop", "op": "pow", "lhs": expr_param("y"), "rhs": 3.0}
    part.metadata["validity"] = [{"name": "cube", "expr": cube, "op": ">=", "rhs": 0.0}]
    result = _result(audit_part(part), "cube")
    assert result.status in ("proven", "undecided")


def _many_rules(n: int) -> Part:
    """``n`` spheres whose radius ``r - k`` dips to zero only at the edge of ``r``'s range, so
    each rule needs a box search."""
    kids = [
        _sphere({"type": "binop", "op": "-", "lhs": expr_param("r"), "rhs": float(k)})
        for k in range(n)
    ]
    tree = {"type": "op", "op": "union", "children": kids}
    return _part(tree, r=Param("r", 50.0, True, (float(n), 100.0), "mm"))


def test_a_total_box_budget_stops_the_audit_and_says_why():
    report = audit_part(_many_rules(6), n_total_boxes=0)
    assert {r.status for r in report.results} == {"undecided"}
    assert all("total budget ran out" in r.detail for r in report.results)


def test_a_deadline_stops_the_audit_and_says_why():
    report = audit_part(_many_rules(6), seconds=0.0)
    assert {r.status for r in report.results} == {"undecided"}


def test_without_a_budget_every_rule_is_checked():
    assert {r.status for r in audit_part(_many_rules(6)).results} == {"proven"}


def test_a_node_missing_a_field_its_rule_reads_is_unsupported_and_the_rest_still_run():
    """rules._concentric_wall reads params["r"], here missing."""
    tree = {
        "type": "op",
        "op": "subtract",
        "children": [_sphere(5.0), {"type": "primitive", "kind": "sphere", "params": {}}],
    }
    part = _part(_sphere(_ref("R")), R=Param("R", 2.0, True, (1.0, 3.0), "mm"))
    part.materials.append(MaterialRegion(2, "bad", tree))
    report = audit_part(part)
    bad = [r for r in report.results if r.rule.where == "materials[bad]"]
    assert [r.status for r in bad] == ["unsupported"]
    assert "KeyError" in bad[0].detail
    assert _result(report, CAVITY, "materials[body]").status == "proven"


def test_a_rule_that_raises_while_checked_is_unsupported():
    part = _part(_sphere(1.0), y=Param("y", 1.0, True, (0.0, 2.0), "mm"))
    no_op = {"type": "binop", "lhs": expr_param("y"), "rhs": 1.0}  # dual.py reads nd["op"]
    part.metadata["validity"] = [{"name": "odd", "expr": no_op, "op": ">=", "rhs": 0.0}]
    result = _result(audit_part(part), "odd")
    assert result.status == "unsupported"
    assert "raised" in result.detail


def test_an_undecided_rule_with_no_feasible_sample_formats():
    from software_defined_matter.validity.audit import RuleResult
    from software_defined_matter.validity.rules import Rule
    from software_defined_matter.validity.search import Outcome

    rule = Rule("r", "here", "declared", 1.0, ">=", 0.0)
    nothing = Outcome("undecided", None, None, False, None, 3, 0, None, "3 boxes left open")
    assert "no feasible sample" in str(RuleResult(rule, "undecided", nothing))
