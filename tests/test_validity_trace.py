"""Tracing explains each number in a part's graph through its builder's config: an expression
of config fields, a nonlinear function of them, or a constant of the builder's code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pytest

from software_defined_matter.model import MaterialRegion, Param, Part
from software_defined_matter.validity.trace import trace_numbers

#: tip radius, a constant the builder uses (the tracer should find this line)
D_TIP = 0.2


@dataclass(frozen=True)
class Config:
    d_plate: float = 3.5
    d_x0: float = 6.0
    d_angle: float = 0.3
    n_teeth: int = 4


def build(cfg: Config) -> Part:
    params = {"plate": Param("plate", cfg.d_plate, True, (2.0, 5.0), "mm")}
    kids = [
        {"type": "primitive", "kind": "sphere", "params": {"r": 0.5 * cfg.d_plate}},
        {"type": "primitive", "kind": "sphere", "params": {"r": D_TIP}},
        {"type": "transform", "transform": "translate",
         "params": {"t": [cfg.d_x0 + 2.0 * cfg.d_plate, 10.0 * math.sin(cfg.d_angle), 0.0]},
         "child": {"type": "primitive", "kind": "sphere", "params": {"r": {"$ref": "plate"}}}},
    ]  # fmt: skip
    tree = {"type": "op", "op": "union", "children": kids}
    return Part("toy", params, [MaterialRegion(1, "body", tree)])


def _by_value(report, value: float):
    hits = [e for e in report.numbers.values() if e.value == pytest.approx(value, abs=1e-12)]
    assert len(hits) == 1, [(e.path, e.value) for e in report.numbers.values()]
    return hits[0]


def test_a_number_that_moves_with_a_declared_param_is_written_as_its_expression():
    report = trace_numbers(build, Config())
    half = _by_value(report, 1.75)
    assert half.kind == "expression"
    assert half.expression == "1/2*d_plate"
    assert half.fix(report.declared) == "the expression 1/2*plate"


def test_a_number_that_needs_an_undeclared_input_says_to_declare_it_first():
    report = trace_numbers(build, Config())
    x = _by_value(report, 13.0)  # x0 + 2 plate
    assert x.expression == "2*d_plate + d_x0"  # terms in config field order
    assert x.fix(report.declared) == "declare d_x0 in the .sdm first"
    assert report.undeclared_inputs() == [("d_x0", 1), ("d_angle", 1)]


def test_a_nonlinear_number_lists_the_fields_it_depends_on():
    e = _by_value(trace_numbers(build, Config()), 10.0 * math.sin(0.3))
    assert e.kind == "nonlinear"
    assert e.expression == "f(d_angle)"


@dataclass(frozen=True)
class Box:
    d_w: float = 3.0
    d_h: float = 4.0


def build_area(cfg: Box) -> Part:
    params = {
        "w": Param("w", cfg.d_w, True, (2.0, 5.0), "mm"),
        "h": Param("h", cfg.d_h, True, (2.0, 5.0), "mm"),
    }
    kids = [
        {"type": "primitive", "kind": "sphere", "params": {"r": cfg.d_w * cfg.d_h}},
        {"type": "primitive", "kind": "sphere", "params": {"r": cfg.d_w + 2.0 * cfg.d_h}},
    ]
    tree = {"type": "op", "op": "union", "children": kids}
    return Part("box", params, [MaterialRegion(1, "body", tree)])  # fmt: skip


def test_a_product_of_fields_is_nonlinear_not_a_sum():
    # w*h is linear in each field on its own; only the joint nudge shows the cross-term
    report = trace_numbers(build_area, Box())
    area = _by_value(report, 12.0)
    assert area.kind == "nonlinear"
    assert area.fix(report.declared) == "an expression or node computing it from w, h"
    assert _by_value(report, 11.0).expression == "d_w + 2*d_h"


def test_a_constant_of_the_builders_code_is_found_by_name_and_line():
    e = _by_value(trace_numbers(build, Config()), 0.2)
    assert e.kind == "constant"
    assert e.names == ["D_TIP"]
    assert any("D_TIP = 0.2" in line for line in e.lines)


def test_counts_are_not_nudged_and_the_config_must_be_a_dataclass():
    report = trace_numbers(build, Config())
    assert report.unnudged == ["n_teeth"]
    assert report.declared == {"d_plate": "plate"}
    with pytest.raises(TypeError, match="config must be a dataclass instance, got dict"):
        trace_numbers(build, {"d_plate": 3.5})


@dataclass(frozen=True)
class Bounded:
    """A config that validates its own fields, one at its bound, one a sequence, one a whole
    length, one an array."""

    d_frac: float = 1.0
    d_size: tuple[float, ...] = (2.5, 3.5)
    d_len: int = 4
    a_grid: Any = None

    def __post_init__(self) -> None:
        if not 0.0 < self.d_frac <= 1.0:
            raise ValueError(f"d_frac must be in (0, 1], got {self.d_frac}")


def build_bounded(cfg: Bounded) -> Part:
    kids = [
        {"type": "primitive", "kind": "sphere", "params": {"r": 3.0 * cfg.d_frac}},
        {"type": "primitive", "kind": "box", "params": {"b": [cfg.d_size[0], cfg.d_size[1], 1.5]}},
        {"type": "primitive", "kind": "sphere", "params": {"r": 0.5 * cfg.d_len}},
    ]
    return Part(
        "b", {}, [MaterialRegion(1, "body", {"type": "op", "op": "union", "children": kids})]
    )


def test_a_field_at_its_bound_uses_the_side_its_check_allows():
    import numpy as np

    report = trace_numbers(build_bounded, Bounded(a_grid=np.zeros(3)))
    assert _by_value(report, 3.0).slopes == pytest.approx({"d_frac": 3.0})


def test_sequence_elements_and_whole_lengths_are_nudged_and_arrays_listed():
    import numpy as np

    report = trace_numbers(build_bounded, Bounded(a_grid=np.zeros(3)))
    assert {"d_size[0]", "d_size[1]", "d_len"} <= set(report.fields)
    assert _by_value(report, 2.5).slopes == pytest.approx({"d_size[0]": 1.0})
    assert _by_value(report, 2.0).slopes == pytest.approx({"d_len": 0.5})
    assert report.unnudged_why == {"a_grid": "an array field is not nudged"}
    assert "a_grid" in report.unnudged
