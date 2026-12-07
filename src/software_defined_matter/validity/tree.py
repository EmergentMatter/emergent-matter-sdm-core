"""A part's SDF tree with every check on the node it belongs to: one report for anything that
shows an audit (a viewer's SDF pane, a service that answers with it).

``audit_part`` names a rule's node by path, ``number_coverage`` names a number by a path through
the nodes' labels, and ``minimal`` flags nodes and params; this walks the tree once with the shared
walker (:mod:`.nodes`) and hangs each result on its node. A node's ``status`` is the worst of its
own rules; ``sub_status``, ``sub_magic`` and ``sub_redundant`` roll its subtree up, so a folded
node can say what is under it. A node's id is the audit's own path, so no second numbering has to
be kept in step. The well-formedness rule that needs a builder trace is not run: this reads the
part alone.

A service may run this on a request, so it is bounded (``n_total_boxes`` and ``seconds`` pass
through to :func:`.audit.audit_part`), a rule that cannot be checked is reported rather than
raised, and the result is plain JSON: a margin that is not a finite number is ``None`` with
``"undefined": true``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from software_defined_matter.validity.audit import N_MAX_BOXES, audit_part
from software_defined_matter.validity.coverage import number_coverage
from software_defined_matter.validity.minimal import param_reasons, redundancy
from software_defined_matter.validity.nodes import children, label, region_roots

if TYPE_CHECKING:
    from software_defined_matter.model import Part

__all__ = ["NO_RULES", "STATUS_RANK", "audit_tree"]

#: Worst first. A node shows the worst status of its own rules.
STATUS_RANK = {"violated": 0, "undecided": 1, "unbounded": 2, "unsupported": 3, "proven": 4}
NO_RULES = "none"
NUMBER_KINDS = ("ref", "constant", "magic", "neutral", "math")


def _worst(a: str, b: str) -> str:
    return a if STATUS_RANK.get(a, 9) <= STATUS_RANK.get(b, 9) else b


def _expr(e: Any) -> str:
    """A rule side as text. Unknown shapes print as `…` rather than failing."""
    if isinstance(e, bool) or e is None:
        return "…"
    if isinstance(e, (int, float)):
        return f"{float(e):.6g}"
    if not isinstance(e, Mapping):
        return "…"
    if isinstance(e.get("$ref"), str):
        return str(e["$ref"])
    t = e.get("type")
    if t == "param":
        return str(e.get("name"))
    if t == "num":
        return _expr(e.get("value"))
    if t == "binop":
        return f"({_expr(e.get('lhs'))} {e.get('op')} {_expr(e.get('rhs'))})"
    if t in ("unop", "call", "func"):
        args = e.get("args") or [e.get("child")]
        return f"{e.get('op') or e.get('name') or t}({', '.join(_expr(a) for a in args)})"
    return "…"


def _shown(v: Any) -> str:
    """One param value as the tree row shows it."""
    if isinstance(v, Mapping):
        if isinstance(v.get("$ref"), str):
            return f"${v['$ref']}"
        return "expr" if v.get("type") else "{…}"
    if isinstance(v, (list, tuple)):
        inner = ", ".join(_shown(x) for x in v[:4])
        return f"[{inner}{', …' if len(v) > 4 else ''}]"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _names_something(e: Any) -> bool:
    """Whether a rule side reads a param: a ``$ref`` or an expression ``param`` leaf."""
    if isinstance(e, Mapping):
        if isinstance(e.get("$ref"), str) or e.get("type") == "param":
            return True
        return any(_names_something(v) for v in e.values())
    if isinstance(e, (list, tuple)):
        return any(_names_something(v) for v in e)
    return False


def _number(row: dict[str, Any], key: str, x: float | None) -> None:
    """``row[key] = x`` as JSON can carry it: a non-finite margin (the rule undefined there)
    is ``None`` with ``undefined``."""
    if x is not None and not math.isfinite(x):
        row[key], row["undefined"] = None, True
    else:
        row[key] = None if x is None else float(x)


def _rule(result: Any) -> dict[str, Any]:
    r, o = result.rule, result.outcome
    row: dict[str, Any] = {
        "name": r.name,
        "origin": r.origin,
        "status": result.status,
        "basis": result.basis,
        "text": f"{_expr(r.lhs)} {r.op} {_expr(r.rhs)}",
        "note": r.note,
        # Every slot a literal: a baked number, true at the one point it was written for and
        # silent about the rest. A $ref to a fixed param is a named constant, not baked.
        "baked": r.lhs is not None and not (_names_something(r.lhs) or _names_something(r.rhs)),
    }
    if o is not None and o.witness is not None and result.status == "violated":
        row["witness"] = {k: float(v) for k, v in o.witness.items()}
        _number(row, "margin", o.d_witness_margin)
        row["certain"] = bool(o.b_witness_certain)
    if result.status == "undecided":
        row["detail"] = o.detail if o is not None else result.detail
        if o is not None:
            _number(row, "lowest_sampled", o.d_min_sampled)
    if result.status == "unsupported" and result.detail:
        row["detail"] = result.detail
    return row


def _walk(node: Any, path: str, cov_path: str, depth: int, parent: str | None) -> Iterator[dict]:
    """Every node, pre-order. Any node is descended, not only the types the audit has rules for
    (`rules.SDF_NODE_TYPES`): a node of another type simply has no rules or numbers."""
    if not isinstance(node, Mapping):
        return
    here = f"{cov_path}{{{label(node)}}}"
    kids = [
        (k, p, cp)
        for (k, p), (_, cp) in zip(children(node, path), children(node, here), strict=True)
    ]
    yield {
        "id": path,
        "cov": here,
        "parent": parent,
        "depth": depth,
        "type": node.get("type"),
        "name": label(node),
        "params": {k: _shown(v) for k, v in (node.get("params") or {}).items()},
        "children": [p for _, p, _ in kids],
    }
    for kid, p, cp in kids:
        yield from _walk(kid, p, cp, depth + 1, path)


def _attach_rules(by_id: dict[str, dict[str, Any]], report: Any) -> list[dict[str, Any]]:
    """Each rule onto the node it names; the rest (params, declared rules) come back."""
    part_rules: list[dict[str, Any]] = []
    for result in report.results:
        row = _rule(result)
        owner = by_id.get(result.rule.where)
        if owner is None:
            part_rules.append({**row, "where": result.rule.where})
            continue
        owner["rules"].append(row)
        mine = owner["status"]
        owner["status"] = row["status"] if mine == NO_RULES else _worst(mine, row["status"])
    return part_rules


def _owner(by_cov: dict[str, dict[str, Any]], path: str) -> tuple[str, dict[str, Any]] | None:
    """The deepest node whose coverage path prefixes a number's path."""
    cut = path.rfind("}")
    while cut != -1:
        owner = by_cov.get(path[: cut + 1])
        if owner is not None:
            return path[: cut + 1], owner
        cut = path.rfind("}", 0, cut)
    return None


def _attach_numbers(by_cov: dict[str, dict[str, Any]], coverage: Any) -> list[dict[str, Any]]:
    """Each number onto its node; magic numbers outside the tree come back."""
    other_magic: list[dict[str, Any]] = []
    for num in coverage.numbers:
        found = _owner(by_cov, num.path)
        if found is None:
            if num.kind == "magic":
                other_magic.append({"where": num.path, "value": num.value})
            continue
        prefix, owner = found
        owner["numbers"][num.kind] = owner["numbers"].get(num.kind, 0) + 1
        if num.kind == "magic":
            slot = num.path[len(prefix) :].lstrip(".").removeprefix("params.")
            owner["magic"].append({"slot": slot, "value": num.value})
        if num.param is not None and num.param not in owner["refs"]:
            owner["refs"].append(num.param)  # the params this node reads, for its sliders
    return other_magic


def _needs_fixing(n: dict[str, Any]) -> bool:
    """Whether a node carries a redundancy flag that asks for a change (a pattern of copies at
    different placements is information, not a mistake)."""
    return any(not f.get("info") for f in n["redundant"])


def _roll_up(nodes: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]) -> None:
    """Subtree status, magic count and redundant-node count, children first: the panel folds on
    these."""
    for n in reversed(nodes):
        sub, magic, extra = n["status"], len(n["magic"]), int(_needs_fixing(n))
        for kid in (by_id[c] for c in n["children"] if c in by_id):
            sub = kid["sub_status"] if sub == NO_RULES else _worst(sub, kid["sub_status"])
            magic += kid["sub_magic"]
            extra += kid["sub_redundant"]
        n["sub_status"], n["sub_magic"], n["sub_redundant"] = sub, magic, extra


def _summary(
    nodes: list[dict[str, Any]], report: Any, coverage: Any, params: list[dict[str, Any]]
) -> dict[str, Any]:
    named = coverage.count("ref") + coverage.count("constant")
    counted = named + coverage.count("magic")
    return {
        "rules": {s: len(report.by_status(s)) for s in STATUS_RANK},
        "rules_baked": sum(1 for n in nodes for r in n["rules"] if r["baked"]),
        "numbers": {k: coverage.count(k) for k in NUMBER_KINDS},
        "coverage": named / counted if counted else 1.0,
        "findings": list(report.findings),
        "unchecked_kinds": dict(report.unchecked),
        "nodes": len(nodes),
        # How big the graph is, and how much of it has no reason to be there.
        "size": {"nodes": len(nodes), "numbers": sum(coverage.count(k) for k in NUMBER_KINDS)},
        "redundant": sum(1 for n in nodes if _needs_fixing(n)),
        "params": {
            "total": len(params),
            "unused": sum(1 for p in params if p["status"] == "unused"),
            "no_reason": sum(1 for p in params if p["status"] == "no_reason"),
        },
    }


def audit_tree(
    part: Part,
    *,
    n_max_boxes: int = N_MAX_BOXES,
    n_total_boxes: int | None = None,
    seconds: float | None = None,
) -> dict[str, Any]:
    """`part`'s SDF tree with the validity audit, the number coverage, each param's reason and the
    minimality flags on the nodes they belong to. Plain JSON-safe data, for anything that shows an
    audit. ``n_max_boxes`` bounds each rule, ``n_total_boxes`` and ``seconds`` the whole audit."""

    nodes: list[dict[str, Any]] = []
    flags: dict[str, list[dict[str, Any]]] = {}
    roots = region_roots([r.name for r in part.materials])
    for region, root in zip(part.materials, roots, strict=True):
        nodes.extend(_walk(region.sdf_tree, root, root, 0, None))
        flags.update(redundancy(region.sdf_tree, root))
    for n in nodes:
        n.update(
            rules=[], status=NO_RULES, magic=[], refs=[], numbers=dict.fromkeys(NUMBER_KINDS, 0)
        )
        n["redundant"] = flags.get(n["id"], [])
    by_id = {n["id"]: n for n in nodes}
    by_cov = {n.pop("cov"): n for n in nodes}

    report = audit_part(part, n_max_boxes=n_max_boxes, n_total_boxes=n_total_boxes, seconds=seconds)
    coverage = number_coverage(part)
    part_rules = _attach_rules(by_id, report)
    other_magic = _attach_numbers(by_cov, coverage)
    params = param_reasons(part, coverage)
    _roll_up(nodes, by_id)
    return _json_safe(
        {
            "ok": True,
            "name": part.name,
            "summary": _summary(nodes, report, coverage, params),
            "params": params,
            "part_rules": part_rules,
            "other_magic": other_magic,
            "roots": roots,
            "nodes": nodes,
        }
    )


def _json_safe(v: Any) -> Any:
    """Every float that JSON cannot carry (inf, nan) as ``None``: the last line of defence for a
    report that goes straight into an HTTP answer."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return v
