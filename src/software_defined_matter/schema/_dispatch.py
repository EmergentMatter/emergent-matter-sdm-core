"""Rewrite the recursive node schemas to dispatch on ``type`` instead of ``oneOf``.

The published schemas describe an SDF, field or expression node as a ``oneOf`` over one branch
per node ``type``. A validator that has to report why a document failed tries every branch at
every level, and each branch's child slot recurses into the same ``oneOf``, so the work grows
exponentially with nesting depth: a rejected document nested ten levels deep takes tens of
seconds. The branches are mutually exclusive on the required ``type`` constant, so the same
contract can be written as one ``if`` / ``then`` per type, which a validator evaluates in linear
time and which reports the error at the node that is actually wrong.

:func:`dispatch_schema` generates that form from the published schema. Nothing is written by hand,
so the two cannot drift: every constraint of a branch moves into the ``then`` of its type's
clause, the ``allOf`` clauses keyed on kind, op, transform, deform, modifier and method stay as
they are, and ``unevaluatedProperties: false`` still sees the properties the matching branch
declares. The published schema stays the contract; this form is only used to check against it.
``tests/test_schema_dispatch.py`` holds the two to the same verdict.
"""

from __future__ import annotations

import copy
from typing import Any

#: The recursive node definitions that get a per-type dispatch. Other definitions
#: (``paramPrior``, ``scalarValue``, ``region``, ``sdfOrNull``, ``flexure``) are left as published.
DISPATCHED_DEFS = ("sdf", "field", "expr")


def _branch_type(branch: Any) -> str | None:
    """The node ``type`` a ``oneOf`` branch is for, or None when it is not a plain typed branch."""
    if not isinstance(branch, dict):
        return None
    const = branch.get("properties", {}).get("type", {}).get("const")
    return const if isinstance(const, str) else None


def _dispatch_def(node_def: dict[str, Any]) -> dict[str, Any] | None:
    """The dispatching form of one node definition, or None when it does not have the expected
    shape (then the caller keeps it as published rather than guess)."""
    branches = node_def.get("oneOf")
    if not isinstance(branches, list) or not branches:
        return None
    types = [_branch_type(b) for b in branches]
    if None in types or len(set(types)) != len(types):
        return None
    if any(set(b) - {"properties", "required"} for b in branches):
        return None

    out = {k: v for k, v in node_def.items() if k != "oneOf"}
    # A missing, unknown or non-string `type` fails here, before any branch is consulted.
    out["properties"] = {
        **out.get("properties", {}),
        "type": {"enum": types},
    }
    clauses = [
        {
            "if": {"properties": {"type": {"const": t}}, "required": ["type"]},
            "then": {k: v for k, v in branch.items() if k in ("properties", "required")},
        }
        for t, branch in zip(types, branches, strict=True)
    ]
    out["allOf"] = [*clauses, *out.get("allOf", [])]
    return out


def dispatch_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``schema`` whose SDF, field and expression definitions dispatch on ``type``.

    A definition that is absent or not shaped as a ``oneOf`` of typed branches is left as
    published, so the result is always at least as strict as the input and never reads a
    schema it does not understand.
    """
    out = copy.deepcopy(schema)
    defs = out.get("$defs", {})
    for name in DISPATCHED_DEFS:
        rewritten = _dispatch_def(defs[name]) if name in defs else None
        if rewritten is not None:
            defs[name] = rewritten
    return out
