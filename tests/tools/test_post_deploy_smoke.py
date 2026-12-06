"""tools/post_deploy_smoke.py's assertions over canned responses: a deploy
whose lookups return zero rows must go red, a healthy one green. The canned
shapes are production's (2026-11-08): browse rows, estimate per-op rows with
`zero_cost` / `measured_state` / `measured_key` / `dtype_env_json`,
frontier models, /health."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.post_deploy_smoke import (
    Report,
    candidate_groups,
    check_estimate,
    check_frontier,
    check_health,
    check_lake,
    check_revisit,
    estimate_keys,
    estimate_request,
    page_frontier_path,
)

_ENV = {"activation": "bf16", "kv": "bf16", "metadata": "fp32",
        "output": "bf16", "weight": "bf16"}
_LM_HEAD = '{"B":325,"d_out":151936,"d_reduce":2048,"s_query":1}'
_NORM = '{"B":325,"d_model":2048,"s_query":1}'


def _browse_rows() -> list:
    return [
        {"model": "m/a", "gpu": "H100-SXM", "phase": "decode", "outcome": "measured",
         "signature": "gemm", "physical_shape": _LM_HEAD, "dtype_env_json": _ENV},
        {"model": "m/a", "gpu": "H100-SXM", "phase": "decode", "outcome": "measured",
         "signature": "rmsnorm", "physical_shape": _NORM, "dtype_env_json": _ENV},
        # Not a decode measurement: never a candidate.
        {"model": "m/a", "gpu": "H100-SXM", "phase": "prefill", "outcome": "measured",
         "signature": "gemm", "physical_shape": '{"B":1,"d_out":8,"d_reduce":8,"s_query":64}',
         "dtype_env_json": _ENV},
    ]


_ENV_TEXT = json.dumps(_ENV)


def _estimate(lookups_answer: bool) -> dict:
    state = "measured" if lookups_answer else "missing"
    t = 1e-5 if lookups_answer else None
    per_op = [
        # Zero-cost rows are "measured" whatever the lake holds.
        {"op": "view_split", "zero_cost": True, "measured_state": "measured",
         "measured_key": "view_split", "t_measured_s": 0.0},
        {"op": "linear", "zero_cost": False, "measured_state": state, "t_measured_s": t,
         "measured_key": f"gemm {_LM_HEAD}", "dtype_env_json": _ENV_TEXT},
        {"op": "rmsnorm", "zero_cost": False, "measured_state": state, "t_measured_s": t,
         "measured_key": f"rmsnorm {_NORM}", "dtype_env_json": _ENV_TEXT},
        {"op": "add", "zero_cost": False, "measured_state": "missing", "t_measured_s": None,
         "measured_key": 'add {"B":325,"d_model":2048,"s_query":1}',
         "dtype_env_json": _ENV_TEXT},
    ]
    measured = sum(r["measured_state"] == "measured" for r in per_op)
    return {"per_op_timing_decode": per_op,
            "phases": {"decode": {"coverage": {"measured": measured, "total": len(per_op)}}}}


def _frontier(lookups_answer: bool) -> dict:
    points = [{"tps_user": 50.0, "tps_gpu": 900.0}] if lookups_answer else []
    return {"config": {"gpu_sku": "H100-SXM"}, "models": [
        {"model_id": "m/a", "measured_track": {"state": "reads"},
         "frontier": {"1024": [{"tps_user": 60.0, "tps_gpu": 1000.0}]},
         "frontier_measured": {"1024": points, "4096": []}},
        {"model_id": "m/b", "measured_track": {"state": "reads"},
         "frontier_measured": {"1024": []}},
    ]}


def _health(lookups_answer: bool) -> dict:
    return {"status": "ok", "detail": {"kernel_bench": {
        "state": "up", "lake": {"state": "serving"}, "lookups": {
            "lookups": 61, "keys": 125700, "rows": 4100 if lookups_answer else 0}}}}


def _held(keys: dict) -> dict:
    """What browse answers: the lake holds the browse rows' keys."""
    lake = {(r["signature"], r["physical_shape"]) for r in _browse_rows()
            if r["phase"] == "decode"}
    return {t: (key["signature"], key["physical_shape"]) in lake
            for t, (key, _states) in keys.items()}


def _run(lookups_answer: bool) -> Report:
    rep = Report(out=lambda _s: None)
    groups = candidate_groups(_browse_rows())
    assert groups == [(("m/a", "H100-SXM", "", 325, 0), 2)]
    est = _estimate(lookups_answer)
    keys = estimate_keys(est, "H100-SXM")
    # Every priced key, the zero-cost row's excluded.
    assert sorted(k["signature"] for k, _s in keys.values()) == ["add", "gemm", "rmsnorm"]
    check_estimate(rep, "estimate", keys, _held(keys), est)
    serving = check_lake(rep, _health(lookups_answer))
    check_frontier(rep, "H100-SXM", 200, _frontier(lookups_answer),
                   lake_serving=serving, lake_gpus=["H100-SXM"])
    check_revisit(rep, "H100-SXM", 200, 0.4)
    check_health(rep, _health(lookups_answer))
    return rep


def test_lookups_returning_zero_rows_fail_every_content_check():
    """Production's state for weeks: everything answers 200, the tracks say
    "reads", 63 models — and no lookup returns a row. Each content check is
    red on its own, and the zero-cost rows' "measured" does not mask it."""
    rep = _run(lookups_answer=False)
    joined = "\n".join(rep.fails)
    assert len(rep.fails) == 3, joined
    assert "0/2 keys the shared lake holds come back measured" in joined
    assert "draws measured points" in joined
    assert "rows=0" in joined


def test_healthy_deploy_passes():
    rep = _run(lookups_answer=True)
    assert rep.fails == []


def test_engine_error_and_slow_revisit_fail():
    rep = Report(out=lambda _s: None)
    body = _frontier(True)
    body["models"][1]["measured_track"] = {"state": "engine_error"}
    check_frontier(rep, "H100-SXM", 200, body, lake_serving=True, lake_gpus=["H100-SXM"])
    check_revisit(rep, "H100-SXM", 200, 7.0)
    check_frontier(rep, "H100-SXM", 503, {"retry_after_s": 5}, lake_serving=True,
                   lake_gpus=["H100-SXM"])
    assert any("engine_error" in f for f in rep.fails)
    assert any("revisit" in f for f in rep.fails)
    assert any("answered 200 (got 503)" in f for f in rep.fails)


def _unavailable_frontier() -> dict:
    """Production, 2026-11-09: every model drawn with the lake unavailable."""
    return {"config": {"gpu_sku": "H100-SXM"}, "models": [
        {"model_id": f"m/{i}", "measured_track": {"state": "unavailable"},
         "frontier": {"1024": [{"tps_user": 60.0, "tps_gpu": 1000.0}]},
         "frontier_measured": {}} for i in range(63)]}


def test_an_unavailable_frontier_under_a_serving_lake_fails():
    """The smoke passed this as "0/0 reading models have measured points":
    with nothing reading, the measured-points check was never asked. With
    the lake serving every track must read, and the lake's GPU must draw
    measured points."""
    rep = Report(out=lambda _s: None)
    assert check_lake(rep, _health(True))
    check_frontier(rep, "H100-SXM", 200, _unavailable_frontier(),
                   lake_serving=True, lake_gpus=["H100-SXM", "B200"])
    joined = "\n".join(rep.fails)
    assert len(rep.fails) == 2, joined
    assert "every measured track reads (0/63" in joined
    assert "draws measured points (0/0)" in joined


def test_a_gpu_the_lake_holds_no_rows_for_needs_no_measured_points():
    """Reading tracks on a GPU without shared decode rows draw nothing
    measured, and that is not a failure; their tracks must still read."""
    rep = Report(out=lambda _s: None)
    body = _frontier(False)
    check_frontier(rep, "H100-SXM", 200, body, lake_serving=True, lake_gpus=["B200"])
    assert rep.fails == []
    check_frontier(rep, "H100-SXM", 200, _unavailable_frontier(), lake_serving=True,
                   lake_gpus=["B200"])
    assert len(rep.fails) == 1 and "every measured track reads" in rep.fails[0]


def test_a_lake_that_does_not_serve_fails():
    rep = Report(out=lambda _s: None)
    health = _health(True)
    health["detail"]["kernel_bench"]["lake"] = {"state": "unavailable"}
    assert not check_lake(rep, health)
    assert "lake is serving (state unavailable)" in rep.fails[0]


def test_the_frontier_request_is_the_pages():
    """The page sends its landing GPU and the server's default floors
    explicitly (`web/src/pages/Gallery.tsx`)."""
    path = page_frontier_path("H100-SXM", {"comm_latency_us": 2.0, "launch_floor_us": 1.0,
                                           "gpu_memory_fraction": 0.9})
    assert path == "/gallery/frontier?gpu_sku=H100-SXM&comm_latency_us=2.0&launch_floor_us=1.0"


def test_an_estimate_measured_where_the_lake_holds_nothing_fails():
    """A "measured" row the lake holds no row for is a lookup answering
    from somewhere else (another dtype, another GPU): red, not a pass."""
    rep = Report(out=lambda _s: None)
    est = _estimate(True)
    est["per_op_timing_decode"][3]["measured_state"] = "measured"   # the add the lake lacks
    keys = estimate_keys(est, "H100-SXM")
    check_estimate(rep, "estimate", keys, _held(keys), est)
    assert len(rep.fails) == 1 and "1 are not, e.g." in rep.fails[0]


def test_the_lake_key_carries_the_estimates_dtype_environment():
    """A lake row measured in bf16 says nothing about an fp8 GEMM's key: the
    browse key is the lookup key, dtype environment included, as the
    estimate spells it — not the smoke's re-reading of its dtype columns."""
    fp8 = json.dumps({"activation": "fp8_e4m3", "output": "bf16", "weight": "fp8_e4m3"})
    keys = estimate_keys({"per_op_timing_decode": [
        {"zero_cost": False, "measured_state": "missing", "measured_key": f"gemm {_LM_HEAD}",
         "dtype_env_json": fp8}]}, "H100-SXM")
    [(key, states)] = keys.values()
    assert key == {"signature": "gemm", "physical_shape": _LM_HEAD,
                   "dtype_env_json": json.loads(fp8), "gpu": "H100-SXM", "phase": "decode"}
    assert states == {"missing"}


def test_a_verify_window_is_asked_for_as_draft_tokens():
    """A speculative decode step's rows are shaped s_query = K + 1; an
    estimate without K prices s_query = 1 and never asks their keys (the
    2026-12-01 red smoke)."""
    groups = candidate_groups([{
        "model": "m/a", "gpu": "H100-SXM", "phase": "decode", "outcome": "measured",
        "signature": "mul", "physical_shape": '{"B":185,"d_model":1,"s_query":6}'}])
    assert groups == [(("m/a", "H100-SXM", "", 185, 5), 1)]
    assert estimate_request(groups[0][0]) == {
        "model_id": "m/a", "gpu_sku": "H100-SXM", "decode_batch_size": 185,
        "speculative_draft_tokens": 5}


def test_a_health_body_that_is_not_the_document_fails_instead_of_crashing():
    rep = Report(out=lambda _s: None)
    assert not check_lake(rep, "upstream connect error")
    check_health(rep, "upstream connect error")
    assert len(rep.fails) == 2


def test_a_measurement_is_reproduced_under_its_own_deployment():
    """A shared row was measured at the per-rank shape its plan's deployment
    cut; the estimate must name that deployment, or a TP>1 row is never
    reproduced and the gate goes red on a healthy lake."""
    from tools.post_deploy_smoke import parallel_of
    assert parallel_of("tp_attention=4,tp_dense_ffn=4,ep_moe=8") == {
        "tp_attention": 4, "tp_dense_ffn": 4, "ep_moe": 8}
    assert parallel_of("") == {}
    groups = candidate_groups([{
        "model": "m/a", "gpu": "H100-SXM", "phase": "decode", "outcome": "measured",
        "parallel": "tp_attention=4", "signature": "gemm",
        "physical_shape": '{"B":8,"d_out":1,"d_reduce":1,"s_query":1}',
        "dtype_env_json": {"activation": "bf16"}}])
    assert groups[0][0] == ("m/a", "H100-SXM", "tp_attention=4", 8, 0)
    assert estimate_request(groups[0][0])["parallel"] == {"tp_attention": 4}


def test_the_client_is_not_refused_by_an_edge_that_blocks_default_user_agents():
    """Cloudflare's Browser Integrity Check answers urllib's default
    `Python-urllib/3.x` with 403 (error 1010); a real request to a server
    that does the same must get through."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from tools.post_deploy_smoke import Client

    class Edge(BaseHTTPRequestHandler):
        def do_GET(self):
            refused = self.headers.get("User-Agent", "").startswith("Python-urllib")
            body = b"error code: 1010" if refused else b'{"ok": true}'
            self.send_response(403 if refused else 200)
            self.send_header("Content-Type", "text/plain" if refused else "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Edge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, body = Client(f"http://127.0.0.1:{server.server_port}").call("/health", timeout=5)
    finally:
        server.shutdown()
    assert (status, body) == (200, {"ok": True})


def test_a_transport_failure_is_asked_once_more_and_an_http_status_is_not(monkeypatch):
    """A TLS reset on the way is no answer from the site; an HTTP error is."""
    from tools.post_deploy_smoke import Client
    c = Client("https://example.test")
    answers = [(None, None), (200, {"ok": True})]
    monkeypatch.setattr(c, "_request", lambda *_a: answers.pop(0))
    assert c.call_once("/x") == (200, {"ok": True})
    answers[:] = [(502, None), (200, {"ok": True})]
    assert c.call_once("/x") == (502, None)


class _Scripted:
    """A client whose answers per path are scripted; the last repeats."""

    def __init__(self, answers: dict):
        self.answers, self.asked = answers, []

    def call(self, path, body=None, timeout=300):
        self.asked.append(path)
        queue = self.answers[path if path in self.answers else next(
            k for k in self.answers if path.startswith(k))]
        return queue.pop(0) if len(queue) > 1 else queue[0]


def _client(monkeypatch, answers: dict, *, ready: bool = True):
    """A real Client whose single requests are scripted, so the waiting under
    test is the one every check goes through."""
    from tools.post_deploy_smoke import Client
    monkeypatch.setattr("time.sleep", lambda _s: None)
    c = Client("https://example.test", out=lambda _s: None)
    c.ready_by = time.time() + (600 if ready else -1)
    scripted = _Scripted(answers)
    monkeypatch.setattr(c, "_request", lambda path, body, timeout: scripted.call(path))
    return c, scripted


def test_a_starting_deployment_is_not_a_verdict(monkeypatch):
    """The 2026-12-06 deploy: seconds after the roll the frontier had not
    answered yet (no answer, then still_computing, then a gateway 502). Each
    was read as a verdict — `answered 200 (got None)` — on a deployment that
    served normally minutes later."""
    c, scripted = _client(monkeypatch, {"/gallery/frontier": [
        (None, None),
        (503, {"reason": "still_computing", "retry_after_s": 2}),
        (503, None),                       # an edge's own 503, unexplained
        (502, None),
        (200, _frontier(True)),
    ]})
    status, body = c.call("/gallery/frontier")
    assert status == 200 and len(body["models"]) == 2
    # Every scripted answer was used: the transport failure is asked again at
    # once (`call_once`), the pending ones after a wait.
    assert len(scripted.asked) == 5


def test_a_503_the_server_explains_otherwise_is_a_verdict(monkeypatch):
    """`compute_unavailable` is no pool to run on — a defect of this
    release, not a release still starting. Waiting it out would hide it for
    the whole budget and then report it as the lake's."""
    c, _scripted = _client(monkeypatch, {"/x": [
        (503, {"reason": "compute_unavailable"}), (200, {"ok": True})]})
    assert c.call("/x")[0] == 503


def test_past_the_deadline_the_last_answer_is_the_verdict(monkeypatch):
    """A release that never gets ready is red: waiting must not become a
    deployment that cannot fail."""
    c, _scripted = _client(monkeypatch, {"/gallery/frontier": [
        (503, {"reason": "still_computing"})]}, ready=False)
    rep = Report(out=lambda _s: None)
    status, _body = c.call("/gallery/frontier")
    assert status == 503
    check_frontier(rep, "H100-SXM", status, None, lake_serving=True, lake_gpus=[])
    assert any("answered 200 (got 503)" in f for f in rep.fails)


def test_a_timed_revisit_is_not_waited_out(monkeypatch):
    """The revisit check times one request; waiting out a pending answer
    would time the wait and call a slow deployment fast."""
    c, scripted = _client(monkeypatch, {"/gallery/frontier": [
        (503, {"reason": "still_computing"}), (200, _frontier(True))]})
    assert c.call_once("/gallery/frontier")[0] == 503
    assert len(scripted.asked) == 1


def test_browse_answering_nothing_is_not_a_try_the_smoke_spends(monkeypatch):
    """A browse read that does not answer says nothing about the lookups —
    it is the same starting deployment. Spending the six tries on it turned
    a warm-up into `no estimate priced a key the shared lake holds`."""
    from tools.post_deploy_smoke import run_estimate
    monkeypatch.setattr("time.sleep", lambda _s: None)
    rep = Report(out=lambda _s: None)
    notes: list = []
    rep.note = notes.append
    est = _estimate(True)
    c = _Scripted({
        "/api/bench/browse?view=rows&source=shared&phase=decode&gpu=":
            [(200, {"items": _browse_rows()})],
        "/api/bench/browse?view=rows&source=shared&page_size=1&key=": [(None, None)],
        "/inference/estimate": [(200, est)],
    })
    run_estimate(rep, c, ["H100-SXM"])
    assert [f for f in rep.fails if "0 answered tries" in f], rep.fails
    assert any("not a try" in n for n in notes), notes
