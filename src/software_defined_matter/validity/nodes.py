"""Walking a part's SDF tree: how a node's children are reached and what their paths are.

Every check that reports a node (the rule walk, the number coverage, the tree report and the
minimality flags) names it by this path, so one node is one name across all of them: the region
(`materials[body]`), then `.child` for a single child or `.children[i]` for a list. Two regions
with the same name would share every path under them, so a repeated name carries the region's
index (`materials[body@1]`); see :func:`region_roots`, which anything that names nodes by these
paths should use too.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

__all__ = ["children", "label", "region_roots"]


def region_roots(names: Sequence[str]) -> list[str]:
    """Each material region's root path, in order: ``materials[<name>]``, or
    ``materials[<name>@<index>]`` for every region whose name another region also has. A unique
    name keeps the plain form, which is what a builder records in ``metadata.elements``."""
    seen = Counter(names)
    return [
        f"materials[{n}]" if seen[n] == 1 else f"materials[{n}@{i}]" for i, n in enumerate(names)
    ]


def children(node: Mapping[str, Any], path: str) -> Iterator[tuple[Any, str]]:
    """A node's children with their paths, `child` before `children`."""
    if isinstance(node.get("child"), Mapping):
        yield node["child"], f"{path}.child"
    for i, c in enumerate(node.get("children") or []):
        yield c, f"{path}.children[{i}]"


def label(node: Mapping[str, Any]) -> str:
    """What the node is, in one word: its kind, op, transform, modifier, deform or extension id."""
    for key in ("kind", "op", "transform", "modifier", "deform", "id"):
        if isinstance(node.get(key), str):
            return str(node[key])
    return str(node.get("type"))
