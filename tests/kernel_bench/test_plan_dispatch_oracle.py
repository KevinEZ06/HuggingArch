"""The plan's rows name the providers the estimate's rows name on that card.

A Kernel Bench plan keys its rows with no card (`gpu_sku=""`: the run's
card is stamped later) but dispatches them on the plan's card — the card a
row's KEY names and the card its kernels run on are two facts
(`calibration_overlay.DeploymentContext.card`). When the second was derived
from the first, every plan row was dispatched on no card: 13 of Llama's 22
prefill rows on H100 read `no_active` where the estimate reads
`vllm_flash_attention_v3`, `torch_cublas_linear`, … — and no gate turned red,
because a job carries the key, not the provider.

This is the second road: the estimate dispatches the same rows through its
own deployment on the card, and the two must name the same provider row for
row. Red if the plan's deployment dispatches on any other card than its own.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.precision import AS_SHIPPED, ResolvedPrecision
from backend.arch.eval.program import Program
from backend.inference import calibration_overlay, pipeline
from backend.inference.calibration_overlay import (
    WorkloadShape,
    build_deployment_context,
    point_keys,
)
from backend.inference.card import Card
from backend.inference.framework_bindings import ServingDeployment, get_binding
from backend.inference.gpu_specs import get_gpu
from backend.inference.parallel_config import ParallelConfig
from backend.inference.phases import phase_binding
from kernel_bench.plan import build_jobs
from tests.snapshots import resolve_snapshot

MODEL = "meta-llama/Llama-3.2-3B"
GPU = "H100-SXM"
BATCH = 2
SEQ = 1024


def _providers(points) -> dict:
    return {p.aggregation_id: (None if p.dispatch is None
                               else (p.dispatch.state, p.dispatch.impl_id))
            for p in points if p.key is not None}


def test_a_plan_row_names_the_provider_the_estimate_names(monkeypatch):
    resolved = resolve_snapshot(MODEL)
    planned = []
    keyed = calibration_overlay.point_keys

    def capture(*args, **kwargs):
        out = keyed(*args, **kwargs)
        planned.append(out)
        return out

    monkeypatch.setattr(calibration_overlay, "point_keys", capture)
    jobs, _dropped = build_jobs(
        avg_output_tokens=0, model_id=MODEL, batch_size=BATCH, seq_len=SEQ,
        phase="prefill", resolved=resolved, parallel=ParallelConfig(),
        framework="vllm", gpu=GPU)
    monkeypatch.undo()
    assert jobs and planned
    plan = _providers(planned[0])

    # Deployed as the plan deploys the binding it fetches (`plan.plan`).
    binding = get_binding("vllm").deployed(ServingDeployment.at(
        activation_dtype=ResolvedPrecision(
            AS_SHIPPED, Program.of(resolved)).model_dtype))
    bind = phase_binding(phase="prefill", avg_input_tokens=SEQ,
                         avg_output_tokens=0)
    walk = pipeline.analyze(
        resolved, parallel=ParallelConfig(), framework_binding=binding,
        batch_size=BATCH, avg_input_tokens=SEQ, avg_output_tokens=0,
        phase="prefill", include_aux_timing=True, breakdown=False,
        gpu=get_gpu(GPU))
    estimate = _providers(point_keys(
        walk, walk.per_op_timing,
        WorkloadShape.of_walk(walk, seq_len=max(1, int(bind["s_query"]))),
        build_deployment_context(
            framework="vllm", framework_binding=binding,
            parallel=ParallelConfig(), gpu_sku=GPU,
            card=Card.of(GPU).environment, phase="prefill"),
        model_id=MODEL, spec_hash="x"))

    shared = sorted(set(plan) & set(estimate))
    assert shared
    assert {node: plan[node] for node in shared} == {
        node: estimate[node] for node in shared}
    # The comparison discriminates: a provider gated on the card is chosen.
    assert any(provider and provider[1] and "flash_attention_v3" in provider[1]
               for provider in plan.values()), plan
