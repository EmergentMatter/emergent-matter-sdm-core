"""A ladder of small parts, each one exercising one more thing the validity audit does.

Each rung returns one or two parts: the design as first written (usually broken somewhere in its
domain) and the design fixed. ``test_validity_examples.py`` holds the audit to both, and the parts
double as fixtures for anything that shows an audit (a viewer's SDF pane).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from software_defined_matter.model import Constraint, MaterialRegion, Param, Part


def ref(name: str) -> dict:
    return {"$ref": name}


def b(op: str, lhs: Any, rhs: Any) -> dict:
    return {"type": "binop", "op": op, "lhs": lhs, "rhs": rhs}


def prim(kind: str, **params: Any) -> dict:
    return {"type": "primitive", "kind": kind, "params": params}


def op(name: str, *children: dict, **params: Any) -> dict:
    node: dict = {"type": "op", "op": name, "children": list(children)}
    if params:
        node["params"] = params
    return node


def tf(name: str, child: dict, **params: Any) -> dict:
    return {"type": "transform", "transform": name, "child": child, "params": params}


def free(name: str, value: float, lo: float, hi: float, unit: str = "mm") -> Param:
    return Param(name, value, True, (lo, hi), unit)


def derived(name: str, expr: dict, unit: str = "mm", bounds=None) -> Param:
    return Param(name, None, unit=unit, expr=expr, bounds=bounds)


def part(name: str, tree: dict, params: list[Param], **kw: Any) -> Part:
    p = Part(name, {x.name: x for x in params}, [MaterialRegion(1, "body", tree)], **kw)
    _cache_derived(p)
    return p


def _cache_derived(p: Part) -> None:
    """Derived params need a cached value to serialise and to show; compute it in floats."""
    from software_defined_matter.validity.domain import build_domain, eval_float

    dom = build_domain(p)
    for prm in p.params.values():
        if prm.expr is not None:
            prm.value = eval_float(prm.expr, {}, dom)


@dataclass
class Rung:
    title: str
    exercises: str
    story: str
    versions: list[tuple[str, Part]] = field(default_factory=list)
    budgets: tuple[int, ...] = ()


# ── 1-3: the hollow sphere ──────────────────────────────────────────────────────────────────


def _hollow(R: tuple, t: tuple, constraints=()) -> Part:  # noqa: N803
    tree = op("subtract", prim("sphere", r=ref("R")), prim("sphere", r=ref("r_cavity")))
    params = [
        free("R", 10.0, *R),
        free("t", 1.5, *t),
        derived("r_cavity", b("-", ref("R"), ref("t"))),
    ]
    return part("hollow sphere", tree, params, constraints=list(constraints))


def rung_sphere() -> Rung:
    return Rung(
        "Hollow sphere",
        "interval proof, the mean-value form, a failing corner",
        "Outer radius R, wall t, cavity R - t (a derived param). The wall rule reads R - (R - t): "
        "plain interval arithmetic can't see the two R's cancel, the mean-value form can. With "
        "R allowed down to 2 mm and t up to 3 mm, the cavity radius reaches -1 at that corner: "
        "a sphere of negative radius is empty, so the hollow ball silently prints solid.",
        [
            ("as first written: R in [2, 20], t in [0.5, 3]", _hollow((2.0, 20.0), (0.5, 3.0))),
            ("fixed: R in [5, 20]", _hollow((5.0, 20.0), (0.5, 3.0))),
        ],
    )


def rung_sphere_constraint() -> Rung:
    keep = Constraint("core stays at least 1 mm", b("-", ref("R"), ref("t")), ">=", 1.0)
    return Rung(
        "Hollow sphere, fixed by a constraint instead",
        "constraint pruning, branch and bound",
        "Same wide bounds as rung 1, plus the constraint R - t >= 1. The box still holds bad "
        "points, but the constraint excludes them. The audit drops boxes the constraint certainly "
        "excludes and splits the ones along the edge until every remaining box is proven.",
        [
            (
                "R in [2, 20], t in [0.5, 3], with R - t >= 1",
                _hollow((2.0, 20.0), (0.5, 3.0), [keep]),
            )
        ],
    )


# ── 4: rounded enclosure ────────────────────────────────────────────────────────────────────


def _enclosure(r_hi: float) -> Part:
    box = prim("round_box", b=[ref("w"), ref("d"), ref("h")], r=ref("r"))
    tree = {
        "type": "modifier",
        "modifier": "onion",
        "params": {"thickness": ref("half_wall")},
        "child": box,
    }
    params = [
        free("w", 20.0, 4.0, 30.0),
        free("d", 15.0, 10.0, 30.0),
        free("h", 10.0, 5.0, 20.0),
        free("r", 2.0, 0.5, r_hi),
        free("wall", 1.6, 0.8, 3.0),
        derived("half_wall", b("*", 0.5, ref("wall"))),
    ]
    return part("rounded enclosure", tree, params)


def rung_enclosure() -> Rung:
    return Rung(
        "Rounded enclosure shell",
        "a rule between two params (r <= min of the half-extents), a vector slot, onion",
        "A round_box shelled by onion. The corner radius must fit inside the smallest "
        "half-extent. With w down to 4 mm and r up to 6 mm it doesn't: the rounding eats the "
        "whole box, which collapses into a small lens instead of a 8 x 20 x 10 mm enclosure.",
        [("as first written: r up to 6", _enclosure(6.0)), ("fixed: r up to 4", _enclosure(4.0))],
    )


# ── 5: scaled ball ──────────────────────────────────────────────────────────────────────────


def _scaled(s_lo: float) -> Part:
    tree = tf("scale", prim("sphere", r=5.0), s=ref("s"))
    return part("scaled ball", tree, [free("s", 1.0, s_lo, 2.0, "ratio")])


def rung_scale() -> Rung:
    return Rung(
        "Scaled ball",
        "a rule the SDF needs to be defined at all (a division by s)",
        "A ball scaled by s. The scale divides the query point by s, so at s = 0 every sample "
        "is 0 / 0 or infinite. Nothing about the shape looks wrong at the nominal design.",
        [("as first written: s in [0, 2]", _scaled(0.0)), ("fixed: s in [0.5, 2]", _scaled(0.5))],
    )


# ── 6: threaded rod ─────────────────────────────────────────────────────────────────────────


def _rod(b_ratio: bool) -> Part:
    width: Any = ref("width")
    params = [
        free("pitch", 3.0, 1.5, 4.0),
        free("r_core", 5.0, 3.0, 8.0),
        free("depth", 1.5, 0.8, 2.5),
    ]
    if b_ratio:
        params += [
            free("fill", 0.5, 0.3, 0.8, "ratio"),
            derived("width", b("*", ref("fill"), ref("pitch"))),
        ]
    else:
        params.append(free("width", 1.5, 0.5, 3.0))
    thread = prim(
        "screw_thread",
        r_root=ref("r_core"),
        depth=ref("depth"),
        pitch=ref("pitch"),
        width=width,
        n_turns=6.0,
        flank_deg=40.0,
    )
    core = prim("capped_cylinder", h=9.0, r=ref("r_core"))
    return part("threaded rod", op("union", core, thread), params)


def rung_thread() -> Rung:
    return Rung(
        "Threaded rod",
        "screw_thread's own rule (width < |pitch|), the monotone corner refinement",
        "A thread whose tooth width and pitch are both free. At width 3 and pitch 1.5 the teeth "
        "overlap and merge into a plain sleeve. The fix writes width as fill * pitch with fill "
        "in [0.3, 0.8]. Then pitch - width = pitch * (1 - fill) is positive, and since it is "
        "monotone in both params the audit proves it exactly at one corner.",
        [
            ("as first written: width and pitch independent", _rod(False)),
            ("fixed: width = fill * pitch", _rod(True)),
        ],
    )


# ── 7: bracket with a hole, declared rules ──────────────────────────────────────────────────


def _bracket(b_tied: bool) -> Part:
    plate = prim("box", b=[ref("half_w"), 20.0, 3.0])
    boss = tf("translate", prim("capped_cylinder", h=6.0, r=8.0), t=[0.0, 0.0, 6.0])
    hole = tf(
        "translate", prim("capped_cylinder", h=12.0, r=ref("hole_r")), t=[ref("hole_x"), 0.0, 0.0]
    )
    tree = op("subtract", op("smooth_union", plate, boss, k=ref("blend")), hole)
    params = [free("half_w", 25.0, 15.0, 40.0), free("hole_r", 3.0, 1.5, 5.0)]
    if b_tied:
        # The hole is placed from the edge, so the edge distance is a param, not an outcome.
        params += [
            free("edge", 4.0, 3.0, 6.0),
            free("blend", 2.0, 0.5, 4.0),
            derived("hole_x", b("-", b("-", ref("half_w"), ref("hole_r")), ref("edge"))),
        ]
    else:
        params += [free("hole_x", 15.0, 8.0, 35.0), free("blend", 2.0, 0.0, 4.0)]
    edge = b("-", b("-", ref("half_w"), ref("hole_x")), ref("hole_r"))
    p = part("bracket", tree, params)
    p.metadata["validity"] = [
        {
            "name": "edge distance >= 2 mm",
            "expr": edge,
            "op": ">=",
            "rhs": 2.0,
            "note": "metal left between the hole and the plate's edge (a design rule, declared)",
        },
    ]
    return p


def rung_bracket() -> Rung:
    return Rung(
        "Bracket with a hole",
        "a rule the part declares in metadata['validity'], smooth_union's k > 0",
        "A plate with a boss, blended by smooth_union, and a bolt hole that can move. The part "
        "declares its own rule: at least 2 mm of metal between the hole and the edge. The node "
        "table adds blend k > 0, since smooth_union divides by k. The hole can slide off the "
        "plate's edge, and the blend can reach 0. At blend = 0 the picture looks like an "
        "ordinary sharp union, and the print would be fine. The failure is numerical: the "
        "formula is NaN wherever the two children's distances are equal, and the derivative "
        "with respect to blend is NaN, which stops an optimizer. "
        "A first attempt at a fix, narrowing hole_x to "
        "[8, 10], still failed (at half_w=15, hole_r=5) and left the nominal hole outside its "
        "range. The fix that works places the hole from the edge: "
        "hole_x = half_w - hole_r - edge. "
        "The rule then reads edge itself, and the audit proves it through the derived param.",
        [
            ("as first written: hole_x free in [8, 35], blend from 0", _bracket(False)),
            ("fixed: hole placed from the edge, blend from 0.5", _bracket(True)),
        ],
    )


# ── 8: a margin with its minimum inside the box ─────────────────────────────────────────────


def rung_bowl() -> Rung:
    # A ring whose tube is thinnest at R = 15: tube = (R - 15)^2 / 20 + 0.6 - t / 2.
    shifted = b("-", ref("R"), 15.0)
    tube = b("-", b("+", b("/", b("*", shifted, shifted), 20.0), 0.6), b("*", 0.5, ref("t")))
    tree = prim("torus", t=[ref("R"), ref("tube")])
    params = [free("R", 18.0, 10.0, 20.0), free("t", 0.6, 0.2, 1.0), derived("tube", tube)]
    return Rung(
        "Ring with an interior minimum",
        "branch and bound on a non-monotone margin, proof vs evidence under a budget",
        "Contrived on purpose. The tube radius (R - 15)^2 / 20 + 0.6 - t/2 is smallest at R = 15, "
        "inside the box, so neither the corners nor one enclosure settle it. With a budget of one "
        "box the audit says undecided and reports its samples as evidence. With the full budget it "
        "splits until every box is proven.",
        [("tube rule, one-box budget, then the full budget", part("ring", tree, params))],
        budgets=(1, 20_000),
    )


# ── 9: two interleaved helical channels (the exchanger in miniature) ────────────────────────


def _channels(r_in_lo: float) -> Part:
    def void(phase: float, grow: Any) -> dict:
        r_root = b("-", ref("root"), grow) if grow else ref("root")
        width = b("+", ref("plate"), b("*", 2.0, grow)) if grow else ref("plate")
        depth = b("-", 14.0, r_root)
        return prim(
            "screw_thread",
            r_root=r_root,
            depth=depth,
            pitch=10.0,
            width=width,
            n_turns=4.0,
            phase=phase,
            flank_deg=0.0,
        )

    body = prim("capped_cylinder", h=20.0, r=16.0)
    a, a_grown = void(0.0, None), void(0.0, ref("wall"))
    bb = void(3.141592653589793, None)
    channel_b = op("subtract", bb, a_grown)
    tree = tf("rotate_x", op("subtract", body, a, channel_b), angle=1.5707963267948966)
    params = [
        free("plate", 3.5, 2.0, 4.5),
        free("wall", 0.8, 0.5, 1.2),
        free("r_in", 5.0, r_in_lo, 7.5),
        derived("root", b("-", ref("r_in"), b("*", 0.5, ref("plate")))),
    ]
    return part("helical channels", tree, params)


def rung_channels() -> Rung:
    return Rung(
        "Two interleaved helical channels",
        "derived params several levels deep, many rules over shared params",
        "The LEAP 71 exchanger's finding in miniature. Two helical voids, A and B, half a pitch "
        "apart. B is cut by A grown by the wall. The grown void's root radius is "
        "r_in - plate/2 - wall, which passes the axis when r_in is small and the plate wide. "
        "The fix raises r_in's lower bound so the grown root stays positive.",
        [
            ("as first written: r_in from 2.5", _channels(2.5)),
            ("fixed: r_in from 3.6", _channels(3.6)),
        ],
    )


# ── 10: what the audit can't see ────────────────────────────────────────────────────────────


def rung_baked() -> Rung:
    p = _hollow((2.0, 20.0), (0.5, 3.0))
    R, t = p.params["R"].value, p.params["t"].value  # noqa: N806
    p.materials[0].sdf_tree = op("subtract", prim("sphere", r=R), prim("sphere", r=R - t))
    return Rung(
        "The same sphere with its numbers baked in",
        "what a graph-only audit cannot see",
        "Rung 1's broken sphere again, but built the way a wing builder does: it writes the "
        "numbers into the tree instead of $refs. The bounds are still declared, but nothing in the "
        "tree reads them. Every rule is a constant, proven at the nominal design only, and the "
        "failing corner is invisible. The report's 'rules that read a variable' count is how you "
        "spot this.",
        [("R in [2, 20], t in [0.5, 3], tree holds numbers", p)],
    )


def ladder() -> list[Rung]:
    return [
        rung_sphere(),
        rung_sphere_constraint(),
        rung_enclosure(),
        rung_scale(),
        rung_thread(),
        rung_bracket(),
        rung_bowl(),
        rung_channels(),
        rung_baked(),
    ]


#: Every rung, in order of what they exercise.
RUNGS = (
    rung_sphere,
    rung_sphere_constraint,
    rung_enclosure,
    rung_scale,
    rung_thread,
    rung_bracket,
    rung_bowl,
    rung_channels,
    rung_baked,
)
