"""Helpers for tools/analyze_health.py — no live /analyze sweep."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from tools import analyze_health
from tools.analyze_health import (
    INSPECTOR_DEFAULTS,
    cluster_size,
    collect_models,
    estimate_body,
    jobs_for_model,
    scan_bad_values,
    _par,
)


@pytest.fixture
def stores_off_the_repo(tmp_path, monkeypatch):
    """The two stores `collect_models` reads from outside the repo, pointed
    somewhere this test owns: the HF metadata cache
    (`~/.cache/huggingarch/model_info`) and the stored user specs
    (`HA_USER_SPECS_ROOT`, under `~/.huggingarch` by default).

    Named because a test that leaves them alone is a test about whoever's
    machine it runs on: this box's cache holds an `attacker__evil.json`
    another suite left behind, and the sweep is supposed to be asked about
    models that exist. The repo's own models, snapshots and supported list
    are the subject here and stay real."""
    monkeypatch.setattr(analyze_health, "MODEL_INFO_CACHE",
                        tmp_path / "model_info")
    monkeypatch.setenv("HA_USER_SPECS_ROOT", str(tmp_path / "user_specs"))
    return tmp_path


def test_a_spec_contributes_the_ids_it_declares_and_not_what_a_comment_says(
        stores_off_the_repo):
    """Which model a spec serves is read where its writer declares it
    (`match.model_id`, `self_register.stamped_model_ids` — the same field
    the loader resolves a request by), so this sweep asks about models that
    exist.

    This tool had a regex of its own over that field, and on
    `glm_moe_dsa_fp8.yaml` it matched a line of PROSE in a comment ("... told
    apart by model_id: an FP8 repo's identity file inherits this spec, a
    BF16 repo's ..."), turning two sentence fragments into two models of the
    sweep. The whole library and not that one file: a second route to the
    same fact has to agree about every spec, not about the one somebody
    noticed."""
    from backend.spec_worker.self_register import stamped_model_ids

    models = collect_models()
    from_tool = {m["model_id"] for m in models if "shared_yaml" in m["sources"]}
    declared = set()
    for path in (PROJECT_ROOT / "backend" / "arch" / "models").glob("*.yaml"):
        declared |= set(stamped_model_ids(path.read_text(encoding="utf-8")))
    assert from_tool == declared
    # The shape of what the regex invented, said plainly: a model id is not
    # a sentence, and this is what the sweep would be asking /analyze about.
    assert not [m["model_id"] for m in models if " " in m["model_id"]]


def test_a_stored_overlay_is_collected_under_the_model_its_spec_stamps(
        stores_off_the_repo):
    """A user's stored spec is one of the models this sweep covers, and
    which model it is comes from the writer of that store
    (`overlay.iter_published_overlays`), not from the leaf's name.

    The name is escaped (`/` → `__`) and that has no inverse, so a sweep
    that reversed it asked /analyze about a model id nobody can look up —
    this tool reversed it, which is also why it globbed a hardcoded
    `~/.huggingarch` instead of the configured root.

    Two generations published back to back, which TIE on the mtime
    `iter_published_overlays` ranks them by (`overlay._mtime_of` says why).
    What is asserted is the id, which both of them stamp; an assertion
    about which generation answered — its path, or the flags read out of it
    — is a coin flip until that ordering has a declared owner."""
    from backend.spec_worker import overlay
    from backend.spec_worker.bundle import FormalSource, normalize_bundle

    model = "org/A__B"                      # escapes like `org/A/B` does
    spec = f"match: {{model_id: [{model}]}}\nn_layers: 4\n"
    for text in (spec, spec.replace("4", "6")):
        overlay.materialize_user_spec("user-a", model, normalize_bundle(
            model, text, [], FormalSource(models={}, components={})), None)

    rows = [m for m in collect_models() if "user_overlay" in m["sources"]]
    assert [m["model_id"] for m in rows] == [model]


def test_scan_bad_values_nan_inf_negative_empty():
    hits = scan_bad_values({
        "dashboard": {"total_flops": float("nan"), "total_params": -1},
        "layer_groups": [],
        "t_sol_s": float("inf"),
    })
    joined = " ".join(hits)
    assert "NaN" in joined
    assert "Inf" in joined
    assert "negative" in joined
    assert "empty list" in joined
    assert not scan_bad_values({"total_params": 1, "layer_groups": [{"n": 1}]})
    assert math.isnan(float("nan"))


def test_cluster_size_matches_frontend():
    assert cluster_size(_par()) == 1
    assert cluster_size(_par(tp_attention=8, tp_dense_ffn=8, tp_moe_expert=8)) == 8
    assert cluster_size(_par(ep_moe=8, dp_attention=8)) == 8
    assert cluster_size(_par(cp=8)) == 8


def test_inspector_defaults_match_frontend():
    assert INSPECTOR_DEFAULTS == {
        "batch_size": 1, "seq_len": 2048,
    }
    body = estimate_body("m", _par())
    assert body["gpu_sku"] == "B200"
    assert body["avg_input_tokens"] == 1024
    assert body["num_gpus"] == 1


def test_jobs_for_dense_vs_moe():
    dense = jobs_for_model({
        "model_id": "Qwen/Qwen3-8B", "moe": False, "fp8": False,
        "int4": False, "has_attention": True,
    })
    moe = jobs_for_model({
        "model_id": "deepseek-ai/DeepSeek-V3", "moe": True, "fp8": True,
        "int4": False, "has_attention": True,
    })
    dense_cfgs = {j["config"] for j in dense if j["kind"] == "estimate"}
    moe_cfgs = {j["config"] for j in moe if j["kind"] == "estimate"}
    assert "single_as_shipped" in dense_cfgs
    assert "tp8_kv_fp8" in dense_cfgs
    assert "cp8_as_shipped" in dense_cfgs
    assert "ep8_as_shipped" not in dense_cfgs
    assert "ep8_as_shipped" in moe_cfgs
    # Every estimate body is one the API takes: precision, never the
    # retired dtype fields.
    from backend.api._models import InferenceEstimateRequest
    for job in (*dense, *moe):
        if job["kind"] == "estimate":
            InferenceEstimateRequest(**job["json"])
    assert any(j["kind"] == "analyze" and j["json"]["seq_len"] == 2048 for j in dense)


def test_every_get_job_names_what_its_endpoint_requires():
    """A GET job's params must carry every query parameter its route has no
    default for.

    These jobs are a third copy of a request the page builds (the probe is a
    Python transcription of `computeGraphQuery`), and a GET has no pydantic
    model, so the estimate jobs' `InferenceEstimateRequest(**json)` check
    above has no counterpart here: the card went missing from this probe for
    exactly as long as it was missing from the page. The required set is read
    off the route signature rather than listed here, so the next parameter
    that becomes required turns this red instead of turning every probe into
    a 422.
    """
    import inspect

    from fastapi import params
    from pydantic_core import PydanticUndefined

    from backend.api import app

    def is_required(parameter) -> bool:
        """Whether the route gives this query parameter no default. A
        FastAPI `Query(...)` IS the default object, so the question is what
        IT defaults to — reading `parameter.default` alone would call every
        declared parameter optional, which is how this check first went
        blind to the card it was written for."""
        if parameter.default is inspect.Parameter.empty:
            return True
        return (isinstance(parameter.default, params.Param)
                and parameter.default.default is PydanticUndefined)

    routes = {route.path: route.endpoint        # type: ignore[attr-defined]
              for route in app.routes
              if getattr(route, "endpoint", None) is not None}
    jobs = [job for rec in ({"model_id": "Qwen/Qwen3-8B", "moe": False,
                             "fp8": False, "int4": False,
                             "has_attention": True},
                            {"model_id": "deepseek-ai/DeepSeek-V3",
                             "moe": True, "fp8": True, "int4": False,
                             "has_attention": True})
            for job in jobs_for_model(rec)
            if job.get("method") == "GET"]
    assert jobs, "no GET job to check"
    for job in jobs:
        endpoint = routes.get(job["path"])
        assert endpoint is not None, job["path"]
        required = {
            name for name, parameter
            in inspect.signature(endpoint).parameters.items()
            if is_required(parameter)}
        missing = required - set(job.get("params") or {})
        assert not missing, (
            f"{job['path']} ({job['config']}) names no "
            f"{sorted(missing)}; the endpoint has no default for it")


def test_collect_models_sees_shared_tree():
    models = collect_models()
    ids = {m["model_id"] for m in models}
    assert "deepseek-ai/DeepSeek-V3" in ids
    assert any(m.get("moe") for m in models)
