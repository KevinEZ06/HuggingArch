"""The compute graph's view absorption, on hand-built nodes.

`_absorb_view_ops` folds a single-consumer view into the kernel that
reads it, so the drawn graph shows one node where the framework launches
one. Doing that moves operands between nodes, and an operand carries two
answers that belong to the node reading it: the part it plays and the
slot it holds in that reader's declared signature
(`rendering._operands`). This file pins who those answers belong to after
the move — the failures it guards are silent, since a wrong part or slot
still draws a graph.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.rendering import _operands as operands
from backend.rendering._compute_graph import _absorb_view_ops
from tests.stamped_nodes import declared_operands


def _node(nid: str, op: str, reads: dict, **kw) -> dict:
    return {"id": nid, "op": op, **reads, **kw}


def _read(host: dict, producer: str) -> dict:
    return next(op for op in operands.of(host)
                if op["producer"] == producer)


def test_the_tensor_a_view_re_indexes_takes_over_the_slot_it_fed():
    """`unpad` strips the padding rows from the tensor it reads and says
    which rows are real with a second, `mask` operand. Absorbed into the
    kernel that reads it, the tensor takes over the slot the view fed —
    the kernel reads it as its query whether or not the strip sits in
    between — and the mask plays no part in the kernel's signature."""
    siblings = [
        _node("rows", "input", {operands.KEY: []}),
        _node("valid", "input", {operands.KEY: []}),
        _node("keys", "input", {operands.KEY: []}),
        _node("strip", "unpad", declared_operands("unpad", ["rows", "valid"])),
        _node("kernel", "attention_score",
              declared_operands("attention_score", ["strip", "keys"]),
              hosts_views=True),
    ]
    kept = _absorb_view_ops(siblings)

    assert [n["id"] for n in kept] == ["rows", "valid", "keys", "kernel"]
    host = next(n for n in kept if n["id"] == "kernel")
    assert [n["id"] for n in host["children"]] == ["strip"]
    assert sorted(operands.producers(host)) == ["keys", "rows", "valid"]

    # The query the kernel declared at slot 0, now read directly.
    assert _read(host, "rows")["role"] == "q"
    assert _read(host, "rows")["position"] == 0
    # The mask is the view's own operand: metadata about that tensor, and
    # the kernel's signature has no slot for it.
    assert "role" not in _read(host, "valid")
    assert "position" not in _read(host, "valid")
    # And the operand the kernel kept stays at the slot it was DECLARED
    # at — not at its index in what survived the fold.
    assert _read(host, "keys")["role"] == "k"
    assert _read(host, "keys")["position"] == 1


def test_a_view_that_says_which_is_which_is_what_passes_the_slot_on():
    """The rule reads the declaration, not the operand count: with the
    mask operand's kind unsaid, nothing says which of the two is the
    tensor, so the slot passes to neither rather than to a guess."""
    undeclared = {operands.KEY: [operands.make("rows", position=0),
                                 operands.make("valid", position=1)]}
    siblings = [
        _node("rows", "input", {operands.KEY: []}),
        _node("valid", "input", {operands.KEY: []}),
        _node("strip", "unpad", undeclared),
        _node("kernel", "attention_score",
              declared_operands("attention_score", ["strip"]),
              hosts_views=True),
    ]
    host = next(n for n in _absorb_view_ops(siblings) if n["id"] == "kernel")
    for producer in ("rows", "valid"):
        assert "role" not in _read(host, producer), producer
        assert "position" not in _read(host, producer), producer


def test_a_view_only_component_hands_on_the_slot_when_it_reads_one_tensor():
    """A component is a view when every node inside it is
    (`view_only_components`); it declares no operand kinds, so a
    single-operand one passes the slot on and a multi-operand one does
    not — the same rule, read off whatever the view declares."""
    siblings = [
        _node("x", "input", {operands.KEY: []}),
        _node("split", "head_split",
              {operands.KEY: [operands.make("x", position=0)]}),
        _node("kernel", "attention_score",
              declared_operands("attention_score", ["split"]),
              hosts_views=True),
    ]
    host = next(n for n in _absorb_view_ops(siblings) if n["id"] == "kernel")
    assert _read(host, "x")["role"] == "q"
    assert _read(host, "x")["position"] == 0
