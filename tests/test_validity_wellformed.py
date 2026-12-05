"""A part is well formed when no typed-in number depends on a free param (rule 1) and every
named constant has a source (rule 2); numbers that may stay baked are counted (rule 3).
"""

from __future__ import annotations

from software_defined_matter.model import MaterialRegion, Param, Part
from software_defined_matter.validity.coverage import number_coverage
from software_defined_matter.validity.trace import trace_numbers
from software_defined_matter.validity.wellformed import check_well_formed
from tests.test_validity_trace import Config, build


def _traced(part: Part):
    magic = {n.path for n in number_coverage(part).magic()}
    return trace_numbers(build, Config(), paths=magic)


def test_a_number_baked_from_a_free_param_breaks_rule_one():
    part = build(Config())
    report = check_well_formed(part, _traced(part))
    stale = sorted(round(e.value, 6) for e in report.stale)
    assert stale == [1.75, 13.0]  # 0.5 * plate, and x0 + 2 * plate
    assert report.baked == 2  # D_TIP and 10 sin(angle): no free param in them
    assert not report.b_ok
    assert "2 typed-in numbers depend on a free param" in report.format()


def test_without_a_trace_rule_one_is_reported_as_not_checked():
    report = check_well_formed(build(Config()))
    assert report.stale is None and report.baked is None
    assert not report.b_ok
    assert "not checked: needs the builder" in report.format()


def test_a_named_constant_without_a_source_breaks_rule_two_and_lowers_sourced_coverage():
    tree = {"type": "primitive", "kind": "sphere", "params": {"r": {"$ref": "tip"}}}
    part = Part("p", {"tip": Param("tip", 0.2, unit="mm")}, [MaterialRegion(1, "body", tree)])
    report = check_well_formed(part)
    assert report.unsourced == ["tip"]
    assert report.coverage.coverage == 1.0 and report.coverage.sourced == 0.0
    part.metadata["sources"] = {"params": {"tip": {"uri": "https://example.com/datasheet.pdf"}}}
    report = check_well_formed(part)
    assert report.unsourced == [] and report.coverage.sourced == 1.0
