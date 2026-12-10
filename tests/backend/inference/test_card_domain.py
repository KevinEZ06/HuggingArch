"""A serving build states every card decision it took (`WalkDomain`), and
a card that answers them alike reads that build (`step_eval.Cell.serving`).

The oracle is a second road: each sheet card's own fresh build. Where one
card's build domain admits another card's environment, the two builds have
the same leaves in the same order, each at the same dtype and conversion —
the reuse rule is exact (docs/dispatch_dependencies.md, oracles 3 and 4)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import sympy as sp

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.arch.eval.domain import (
    NOWHERE, Answers, CardVocabulary, Dependency, WalkDomain)
from backend.inference.framework_bindings import (
    UNKNOWN_CARD, CardEnvironment, ServingDeployment, get_binding)
from backend.inference.gpu_specs import get_gpu, load_gpu_specs
from backend.inference.parallel_config import ParallelConfig
from backend.inference.serving import build_serving_layers
from backend.inference.step_eval import StepCells, evaluate_step


def _signature(layers):
    """A build's rows as structure: each leaf in order — its op, the ops
    it absorbed, the dtype its matmul runs at and whether it converts there,
    its edge widths and the launch-selector gaps it carries."""
    access = layers.access.values
    pre = {node.uid: node.op for node in layers.pre_program.nodes()}
    return tuple(
        (node.op,
         tuple(sorted(pre.get(uid, "") for uid in layers.rewrite.sources(
             node.uid))),
         access[node.uid].act_dtype, access[node.uid].converts,
         access[node.uid].act_in_dtype_bytes,
         access[node.uid].act_out_dtype_bytes,
         access[node.uid].launch_gaps)
        for node in layers.program.walked_nodes()
        if node.uid in access and not node.children)


def _deployed(framework):
    """The framework deployed at BF16 — on no card of its own: every build
    and read below names its card beside the binding."""
    return get_binding(framework).deployed(ServingDeployment.at(
        activation_dtype="BF16"))


# First: Kimi-K3 on vLLM, whose `fused_kda_decode` is gated at compute
# capability 9.0 and its MXFP4 launch below 10.0 — the cards split into
# three builds, and the reuse inside each split is what the oracle checks.
# Then the roads R3 names: Kimi-K3's launch candidates on sglang, an FP8
# checkpoint with no launch (the peak column: Ampere runs it weight-only),
# a decision with a batch residual, and an MXFP4 launch table.
_CASES = [
    ("moonshotai__Kimi-K3", "vllm",
     dict(tp_attention=8, tp_dense_ffn=8, ep_moe=64, dp_attention=8)),
    ("moonshotai__Kimi-K3", "sglang",
     dict(tp_attention=8, tp_dense_ffn=8, ep_moe=64, dp_attention=8)),
    ("deepseek-ai__DeepSeek-V3", "vllm",
     dict(tp_attention=8, tp_dense_ffn=8, ep_moe=8)),
    ("Qwen__Qwen3.8-Flash-Next", "sglang",
     dict(tp_attention=8, tp_dense_ffn=8, ep_moe=8)),
    ("openai__gpt-oss-20b", "sglang", {}),
]


def _step(stem, layout, cells=None):
    from tests.snapshots import resolve_snapshot

    step = evaluate_step(resolve_snapshot(stem), ParallelConfig(**layout),
                         phase="decode", batch=2, input_tokens=1024,
                         output_tokens=64,
                         cells=StepCells() if cells is None else cells)
    step.walk  # noqa: B018 — the cell's walk, built before it is read
    return step


def _card_environments():
    cards = {}
    for gpu in load_gpu_specs():
        cards.setdefault(CardEnvironment.of(gpu), gpu.sku)
    return cards


@pytest.mark.regression  # a build per sheet card environment
@pytest.mark.parametrize("stem, framework, layout", _CASES)
def test_a_card_its_build_admits_has_that_builds_rows(stem, framework,
                                                       layout):
    """The reuse rule against each card environment's own fresh build; and the
    rule as it is used — each card read through one shared cell
    (`Cell.serving`), in sheet order — against the same fresh builds."""
    step = _step(stem, layout)
    timed = step.walk.program.included_stack_names()
    built = {}
    for env, sku in _card_environments().items():
        layers = build_serving_layers(
            step.cell, framework_binding=_deployed(framework),
            stage=None, timed=timed, card=env)
        built[sku] = (env, layers.rewrite.domain, _signature(layers))
    admitted = 0
    for left, (_env, domain, rows) in built.items():
        for right, (env, _domain, other) in built.items():
            if left != right and not domain.contradicts(env):
                admitted += 1
                assert rows == other, (stem, framework, left, right)
    if (stem, framework) == ("moonshotai__Kimi-K3", "vllm"):
        # Ada and Ampere answer every decision alike, as do the Blackwell
        # environments; Hopper alone takes `fused_kda_decode` and the MXFP4
        # launch below 10.0.
        assert admitted == 4, built.keys()
    shared = _step(stem, layout)
    for sku, (env, _domain, rows) in built.items():
        layers = shared.cell.serving(_deployed(framework), None, timed, env)
        assert _signature(layers) == rows, (stem, framework, sku)


def test_a_build_on_no_card_answers_no_cards_read():
    """A build on no card asks the card nothing and records nothing of it
    — an FP8 checkpoint's matmuls run as declared there — so a card's read
    of the same cell is that card's own build: on Ampere, which lists no FP8
    column, weight-only (`Cell.serving` keys whether a card was described).
    The binding is the same object on both reads — it carries no card — so
    the card named beside it is all that keeps the two apart."""
    # MiniMax-M2.7 on vLLM: no card-gated fusion matches its graph, so a
    # build on no card records no card decision at all — nothing in its
    # domain could tell Ampere's read away.
    layout = dict(tp_attention=8, tp_dense_ffn=8, ep_moe=8)
    step = _step("MiniMaxAI__MiniMax-M2.7", layout)
    timed = step.walk.program.included_stack_names()
    binding = _deployed("vllm")
    ampere = CardEnvironment.of(get_gpu("A100-80G-SXM"))
    cardless = step.cell.serving(binding, None, timed, UNKNOWN_CARD)
    a100 = step.cell.serving(binding, None, timed, ampere)
    fresh = build_serving_layers(
        _step("MiniMaxAI__MiniMax-M2.7", layout).cell,
        framework_binding=binding, stage=None, timed=timed, card=ampere)
    assert _signature(a100) == _signature(fresh)
    assert _signature(cardless) != _signature(a100)
    # Each read keeps answering from its own build, whichever came first.
    assert step.cell.serving(binding, None, timed, UNKNOWN_CARD) is cardless
    assert step.cell.serving(binding, None, timed, ampere) is a100
    # And the other way round: a card's build, kept first, does not answer
    # a read on no card.
    other = _step("MiniMaxAI__MiniMax-M2.7", layout)
    other.cell.serving(binding, None, timed, ampere)
    assert _signature(other.cell.serving(binding, None, timed,
                                         UNKNOWN_CARD)) == _signature(cardless)


def test_a_card_decides_what_it_binds_and_leaves_the_rest_to_the_point():
    """`WalkDomain.restrict`: a card decides the card half of a decision;
    one it decides as taken drops, one it decides otherwise empties the
    domain, and a residual over the counts stays for the point."""
    cc = CardVocabulary.capability()
    batch = sp.Symbol("B", integer=True, positive=True)
    h100 = CardEnvironment.of(get_gpu("H100-SXM"))
    b200 = CardEnvironment.of(get_gpu("B200"))
    answers = Answers(h100)
    assert answers.decide(cc >= 90)
    assert not answers.decide(sp.And(cc >= 100, sp.Eq(batch, 1)))
    domain = answers.close()
    assert domain == WalkDomain.of([
        Dependency.of(cc >= 90, True),
        Dependency.of(sp.And(cc >= 100, sp.Eq(batch, 1)), False)])
    assert domain.restrict(h100) == WalkDomain()
    assert domain.restrict(b200) == WalkDomain.of(
        [Dependency.of(sp.Eq(batch, 1), False)])
    assert domain.restrict(CardEnvironment.of(get_gpu("RTX-4090"))) == NOWHERE
    with pytest.raises(ValueError, match="after the build"):
        answers.decide(cc >= 80)
