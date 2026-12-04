"""Does everything on a part's graph have a reason to be there, and is the graph as small as it can
be? The two checks shown beside the validity audit (:func:`.tree.audit_tree`).

Params: a param earns its place by reaching the SDF tree, directly or through a derived param that
does, and carries its reason in `Part.metadata["sources"]["params"][name]` (a
:class:`~software_defined_matter.provenance.Source`: `kind`, `note` and `uri`, as
:mod:`.coverage` and :mod:`.wellformed` read it). A written-down design choice counts as a reason. A
derived param's reason is its own expression.

Nodes: a node is flagged when the same shape can be written with fewer nodes: a transform that
does nothing, a boolean with one operand, a union or intersection nested in one of the same kind,
two transforms of the same kind in a row, or a subtree written out more than once.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Mapping
from typing import Any

from software_defined_matter.provenance import METADATA_KEY, PARAMS_SECTION
from software_defined_matter.validity.nodes import children

__all__ = ["param_reasons", "redundancy"]

#: The parameter that makes each transform the identity, and the identity value.
IDENTITY: dict[str, tuple[str, Any]] = {
    "translate": ("t", [0.0, 0.0, 0.0]),
    "scale": ("s", 1.0),
    "scale_axis": ("s", [1.0, 1.0, 1.0]),
    "rotate_x": ("angle", 0.0),
    "rotate_y": ("angle", 0.0),
    "rotate_z": ("angle", 0.0),
}
#: Booleans whose operands can be listed in one node however they are grouped.
FLAT_OPS = frozenset({"union", "intersect"})
#: Transforms where two in a row are always one of the same kind.
MERGEABLE = frozenset({"translate", "scale", "rotate_x", "rotate_y", "rotate_z"})
#: A repeated subtree smaller than this is not worth naming.
MIN_REPEAT_NODES = 3


# ── params ─────────────────────────────────────────────────────────────────────────────────


def _uses(coverage: Any) -> tuple[Counter[str], dict[str, set[str]], Counter[str]]:
    """Per param: references in the tree, the derived params whose expression names it, and
    references in constraints."""
    tree: Counter[str] = Counter()
    used_by: dict[str, set[str]] = {}
    constraints: Counter[str] = Counter()
    for num in coverage.numbers:
        if num.param is None:
            continue
        if num.path.startswith("materials["):
            tree[num.param] += 1
        elif num.path.startswith("params."):
            owner = num.path[len("params.") :].split("{", 1)[0]
            used_by.setdefault(num.param, set()).add(owner)
        elif num.path.startswith("constraints."):
            constraints[num.param] += 1
    return tree, used_by, constraints


def _reaching(
    params: Mapping[str, Any], read: Counter[str], used_by: dict[str, set[str]]
) -> set[str]:
    """The params that something reads (``read``: the tree, or the constraints), directly or
    through derived params that it does."""
    reach = {p for p in params if read[p] > 0}
    grew = True
    while grew:
        grew = False
        for p in params:
            if p not in reach and used_by.get(p, set()) & reach:
                reach.add(p)
                grew = True
    return reach


def _reason(part: Any, name: str, derived: bool) -> dict[str, Any] | None:
    src = ((part.metadata or {}).get(METADATA_KEY) or {}).get(PARAMS_SECTION, {}).get(name)
    if isinstance(src, Mapping):
        keep = ("kind", "uri", "note")
        return {"kind": src.get("kind") or "source", **{k: src[k] for k in keep[1:] if k in src}}
    return {"kind": "derived"} if derived else None


def _solves(part: Any) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Per param, the recorded solves it feeds (`metadata.solves[].inputs`), and the solve that
    set it (`.outputs`). A solve is builder code, a gear fit say, that turns some params into
    others the tree reads; the part records it so its inputs are not mistaken for dead ones."""
    feeds: dict[str, list[str]] = {}
    set_by: dict[str, str] = {}
    for s in (part.metadata or {}).get("solves") or []:
        if not isinstance(s, Mapping) or not isinstance(s.get("name"), str):
            continue
        for n in s.get("inputs") or []:
            feeds.setdefault(str(n), []).append(s["name"])
        for n in s.get("outputs") or []:
            set_by.setdefault(str(n), s["name"])
    return feeds, set_by


def param_reasons(part: Any, coverage: Any) -> list[dict[str, Any]]:
    """Every param: where it is used, whether it reaches the tree, and its reason."""
    tree, used_by, constraints = _uses(coverage)
    reach = _reaching(part.params, tree, used_by)
    # A param a constraint reads is on the graph too: it bounds the design without drawing any
    # of it (a minimum wall, a minimum tine width). So is a recorded solve's input: it decides
    # values the tree reads. Unused is read by none of them.
    bounds = _reaching(part.params, constraints, used_by)
    feeds, set_by = _solves(part)
    bounds |= set(feeds) & set(part.params)
    rows = []
    for name, p in part.params.items():
        derived = p.expr is not None
        reason = _reason(part, name, derived)
        status = "unused" if name not in reach | bounds else ("ok" if reason else "no_reason")
        rows.append(
            {
                "name": name,
                "value": p.value,
                "unit": p.unit,
                "free": bool(p.free),
                "bounds": list(p.bounds) if p.bounds is not None else None,
                "derived": derived,
                "in_tree": tree[name],
                "via": sorted(used_by.get(name, set()) & reach),
                "in_constraints": constraints[name],
                "reason": reason,
                "status": status,
                "solves": feeds.get(name, []),
                "solved_by": set_by.get(name),
            }
        )
    return rows


# ── nodes ──────────────────────────────────────────────────────────────────────────────────


def _is_identity(node: Mapping[str, Any]) -> bool:
    spec = IDENTITY.get(str(node.get("transform"))) if node.get("type") == "transform" else None
    if spec is None:
        return False
    value = (node.get("params") or {}).get(spec[0])
    if isinstance(spec[1], list):
        return isinstance(value, list) and value == spec[1]
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == spec[1]


def _same_kind(a: Any, typ: str, key: str, kind: Any) -> bool:
    return isinstance(a, Mapping) and a.get("type") == typ and a.get(key) == kind


def _local_flags(node: Mapping[str, Any], parent: Mapping[str, Any] | None) -> list[dict]:
    flags = []
    kind = node.get("transform") or node.get("op")
    kids = [c for c, _ in children(node, "")]
    is_op = node.get("type") == "op"
    if _is_identity(node):
        flags.append({"code": "identity", "text": f"this {kind} does nothing"})
    if is_op and len(kids) == 1:
        flags.append({"code": "single", "text": f"a {kind} of one shape is that shape"})
    if is_op and kind in FLAT_OPS and _same_kind(parent, "op", "op", kind):
        flags.append({"code": "nested", "text": f"can be merged into the {kind} around it"})
    stacked = len(kids) == 1 and _same_kind(kids[0], "transform", "transform", kind)
    if node.get("type") == "transform" and kind in MERGEABLE and stacked:
        flags.append({"code": "stacked", "text": f"two {kind}s in a row can be one"})
    return flags


def _shapes(node: Any, path: str) -> Iterator[tuple[str, str, int]]:
    """(path, content key, node count) for every subtree, children before parents: the key
    hashes the node's own fields and its children's keys, so it is computed once per node."""
    if not isinstance(node, Mapping):
        return
    kids: list[tuple[str, int]] = []
    for kid, kid_path in children(node, path):
        last: tuple[str, str, int] | None = None
        for row in _shapes(kid, kid_path):
            last = row
            yield row
        if last is not None:
            kids.append((last[1], last[2]))
    own = {k: v for k, v in node.items() if k not in ("child", "children")}
    h = hashlib.blake2b(json.dumps(own, sort_keys=True, default=str).encode(), digest_size=16)
    for key, _ in kids:
        h.update(key.encode())
    yield path, h.hexdigest(), 1 + sum(n for _, n in kids)


def _parent(path: str) -> str | None:
    return path.rsplit(".", 1)[0] if "." in path else None


def _repeats(tree: Any, root: str) -> dict[str, dict]:
    """Maximal subtrees (at least MIN_REPEAT_NODES nodes) written out more than once.

    Two copies under the same parent are the same shape in the same place: one is enough, so
    each is flagged. Copies under different parents sit at different placements (holes or bolts
    under their own translates): that is a pattern, which sdm-core has no node to write once,
    so it is reported for information (``info``) and does not count as redundant."""
    rows = list(_shapes(tree, root))
    count = Counter(key for _, key, size in rows if size >= MIN_REPEAT_NODES)
    key_of = {path: key for path, key, _ in rows}
    tops = [
        (path, key, size)
        for path, key, size in rows
        if size >= MIN_REPEAT_NODES
        and count[key] >= 2
        and count[key_of.get(_parent(path) or "", "")] < 2  # not inside a repeated subtree
    ]
    siblings = Counter((key, _parent(path)) for path, key, _ in tops)
    out: dict[str, dict[str, Any]] = {}
    for path, key, size in tops:
        if siblings[(key, _parent(path))] >= 2:
            text = f"this {size}-node shape is written out again beside it; one is enough"
            out[path] = {"code": "repeated", "text": text}
        else:
            text = f"this {size}-node shape appears {count[key]} times at different placements"
            out[path] = {"code": "pattern", "text": text, "info": True}
    return out


def _walk_flags(node: Any, path: str, parent: Mapping[str, Any] | None, out: dict) -> None:
    if not isinstance(node, Mapping):
        return
    flags = _local_flags(node, parent)
    if flags:
        out.setdefault(path, []).extend(flags)
    for kid, kid_path in children(node, path):
        _walk_flags(kid, kid_path, node, out)


def redundancy(tree: Any, root: str) -> dict[str, list[dict]]:
    """Node path -> the ways it could be written with fewer nodes."""
    out: dict[str, list[dict]] = {}
    _walk_flags(tree, root, None, out)
    for path, flag in _repeats(tree, root).items():
        out.setdefault(path, []).append(flag)
    return out
