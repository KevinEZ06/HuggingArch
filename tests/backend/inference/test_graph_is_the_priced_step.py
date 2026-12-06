"""The compute graph the inference page draws is the step its table prices.

The page shows one step twice: `/inference/compute-graph` draws it, and
`/inference/estimate`'s `per_op_timing*` rows price it, launch by launch. They
are two answers from two routes, each resolving its own deployment from the
request, so nothing but a test makes them the same step — and when they drift
the page does not break, it just shows a picture of one deployment beside the
numbers of another.

The law: the FUSED launches the graph draws are exactly the fused launches the
table prices. A fused node is unambiguously one launch on both sides — the
graph draws it in place of the subgraph it replaced, and the table bills it in
place of those rows — so the two sets are comparable with nothing to map.
Counts are not compared (the graph collapses a layer stack into one `×N`
compound while the rows are per template), only WHICH fused launches each side
says the step runs.

That set is where a dropped deployment fact shows up: a fused launch the
framework claims only on some card is one node in the graph and one row in the
table, so a side that did not hear which card this is reports the naive chain
instead. This is the check the compute graph lacked while the page drew
DeepSeek-V3's decode without `mla_q_concat_kv_insert` — the rows had it, the
picture did not.

The free layout ops are presented differently by the two sides rather than
disagreeing: the table lists a view (`transpose`, `view_split`, `permute`) as
its own row at `t_sol_s == 0`, while the graph folds it into the neighbour that
executes it (`ops.hosts_views`). That difference is asserted here rather than
excluded — an op only one side names has to be free on the side that names it,
so nothing that carries cost can hide in the gap. Excluding it would have left
"no launch-bearing op is in there" as a sentence somebody measured once.

The two sides share no arithmetic: the rows come from the serving pipeline's
per-op timing, the picture from the post-pass tree serialized for the renderer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient

from backend.api import app
from backend.inference.framework_bindings import get_binding


#: (model, mesh) per case. DeepSeek-V3 comes first because it is the case that
#: goes red when a deployment fact goes missing: its decode graph is card-gated
#: (`mla_q_concat_kv_insert`), while Qwen3-8B draws the same launches on every
#: card and so can only catch a coarser drift. Each mesh is one the model
#: actually opens at: DeepSeek-V3 over 64 ranks (attention DP=8 × TP=8, experts
#: spanning the whole stage), Qwen3-8B on a 2-rank TP pair.
CASES = [
    ("deepseek-ai/DeepSeek-V3",
     {"pp": 1, "tp_attention": 8, "tp_dense_ffn": 8, "tp_moe_expert": 1,
      "ep_moe": 64, "cp": 1, "dp_attention": 8, "dp_replicas": 1}),
    ("Qwen/Qwen3-8B",
     {"pp": 1, "tp_attention": 2, "tp_dense_ffn": 2, "tp_moe_expert": 1,
      "ep_moe": 1, "cp": 1, "dp_attention": 1, "dp_replicas": 1}),
]


def _fused_drawn(nodes) -> Set[str]:
    """The ops of every fused launch the graph draws, through the compounds. A
    fused node IS the launch — its children are the subgraph it replaced,
    which the framework does not run, so the walk does not descend into it."""
    out: Set[str] = set()
    for node in nodes:
        if node.get("style") == "fused":
            out.add(node["op"])
            continue
        out |= _fused_drawn(node.get("children") or ())
    return out


def _leaf_ops_drawn(nodes) -> Dict[str, Set[str]]:
    """Every leaf op the graph draws, to the styles it was drawn with. A
    fused node is a leaf here too (its children are the subgraph it
    replaced). The styles are the renderer's own statement of what a node
    is: `view` is a free reinterpret folded into its host, `io` the step's
    own input."""
    out: Dict[str, Set[str]] = {}
    for node in nodes:
        children = node.get("children") or []
        if node.get("style") == "fused" or not children:
            out.setdefault(node["op"], set()).add(node.get("style") or "")
            continue
        for op, styles in _leaf_ops_drawn(children).items():
            out.setdefault(op, set()).update(styles)
    return out


def _step(client: TestClient, model_id: str, parallel: Dict[str, int],
          ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One decode step as the page reads it: the estimate, then the graph for
    the deployment and the batch that estimate ran."""
    # Nothing here is the endpoint's default: a fact both sides would
    # default the same way is a fact this law cannot see being dropped.
    deployment = {"model_id": model_id, "gpu_sku": "H100-SXM",
                  "framework": "vllm"}
    precision = {"preset": "kv_fp8"}
    rho = 1.3
    workload = {"avg_input_tokens": 1024, "avg_output_tokens": 128}
    estimate = client.post("/inference/estimate",
                           json={**deployment, **workload,
                                 "parallel": {**parallel,
                                              "ep_load_factor": rho},
                                 "precision": precision})
    assert estimate.status_code == 200, estimate.text[:400]
    priced = estimate.json()
    decode = priced["phases"]["decode"]
    assert not decode.get("time_unpublished_reason"), decode
    graph = client.get("/inference/compute-graph",
                       params={**deployment, **workload, **parallel,
                               "phase": "decode",
                               "ep_load_factor": rho,
                               "precision": json.dumps(precision),
                               "batch_size": decode["batch"]})
    assert graph.status_code == 200, graph.text[:400]
    return priced, graph.json()


@pytest.mark.regression  # one estimate and one graph per case
@pytest.mark.parametrize("model_id,parallel", CASES,
                         ids=[model for model, _ in CASES])
def test_the_graph_draws_the_fused_launches_the_table_prices(model_id, parallel):
    priced, drawn = _step(TestClient(app), model_id, parallel)
    row_ops = [row for row in priced["per_op_timing_decode"]]
    # Which ops are fusions at all is the registry's answer, not a list here.
    fusions = set(get_binding("vllm").fused_ops())
    rows = {row["op"] for row in row_ops} & fusions
    launches = _fused_drawn(drawn["graph"]["nodes"])
    assert rows, f"{model_id}: the table prices no fused launch at all"
    assert rows - launches == set(), (
        f"{model_id}: the table prices fused launches the graph does not "
        f"draw: {sorted(rows - launches)}")
    assert launches - rows == set(), (
        f"{model_id}: the graph draws fused launches the table does not "
        f"price: {sorted(launches - rows)}")

    # And nothing that carries cost is named by one side only.
    drawn_ops = _leaf_ops_drawn(drawn["graph"]["nodes"])
    priced_ops = {row["op"] for row in row_ops}
    for op in sorted(priced_ops - set(drawn_ops)):
        costs = [row["op"] for row in row_ops
                 if row["op"] == op and float(row.get("t_sol_s") or 0.0) > 0.0]
        assert not costs, (
            f"{model_id}: the table prices {op} at a cost the graph draws no "
            f"launch for")
    for op, styles in sorted(drawn_ops.items()):
        if op in priced_ops:
            continue
        assert styles <= {"view", "io"}, (
            f"{model_id}: the graph draws {op} as {sorted(styles)}, which is "
            f"a launch, and the table prices no row for it")
