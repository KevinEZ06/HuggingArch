"""Hand-built node dicts that carry what the renderer stamps.

A view test and a rendering test both need nodes shaped the way
`NodeBuilder` shapes them — one operand per input, carrying what the op's
declaration says about that position. One definition of that, so a test
cannot pin a stamp the renderer does not make.
"""
from backend.arch.ops_base import OP_REGISTRY
from backend.rendering import _operands as operands
from backend.rendering._node_build import declaration_card


def declared_operands(op: str, inputs, roles=None) -> dict:
    """What the node reads, the way `NodeBuilder` stamps it: one operand
    per input, carrying the part the op's declaration gives that position
    and the kind it declares for it (a mask / state / cache operand is
    metadata about the tensor, not the tensor). An input may name a port
    as `(producer, port)`. `roles` states the parts for an op with no
    registry entry — a fused kernel lifts the parts of the members it
    absorbed (`_lift_operand_roles`)."""
    spec = OP_REGISTRY.get(op)
    if roles is None:
        roles = spec.input_roles if spec else ()
    kinds = spec.input_kinds if spec else ()
    read = []
    for position, inp in enumerate(inputs):
        producer, port = inp if isinstance(inp, tuple) else (inp, "")
        operand = operands.make(
            producer, port,
            role=roles[position] if position < len(roles) else None,
            position=position)
        if position < len(kinds) and kinds[position] != "activation":
            operand["kind"] = kinds[position]
        read.append(operand)
    return {operands.KEY: read}


def declared_roles(op: str) -> dict:
    """The declaration card `NodeBuilder` stamps from the op's declaration."""
    spec = OP_REGISTRY.get(op)
    return {"declaration": declaration_card(spec, op)} if spec else {}
