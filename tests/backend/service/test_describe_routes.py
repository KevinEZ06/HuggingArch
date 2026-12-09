"""A model described in words, agent-free: the turn routes hand the agent
the right prompt and workspace, a hand edit is judged before it is kept,
and the Playground serves the caller's own model.

The model is Llama-3.2-1B's spec and config stored as `custom:tiny` with no
checkpoint, the shape a described model is kept in.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.arch.loader import get_default_loader
from backend.spec_worker import run_claim

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = "meta-llama__Llama-3.2-1B"
MODEL = "custom:tiny"


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _spec(model_id: str = MODEL) -> str:
    return (PROJECT_ROOT / "backend/arch/models" / f"{_SOURCE}.yaml").read_text(
    ).replace("model_id: [meta-llama/Llama-3.2-1B]", f"model_id: [{model_id}]")


def _config() -> dict:
    return json.loads((PROJECT_ROOT / "backend/arch/snapshots"
                       / f"{_SOURCE}.json").read_text())["config"]


def _broken_spec() -> str:
    """llama.yaml whose lm_head takes d_ffn while d_model reaches it."""
    return ((PROJECT_ROOT / "backend/arch/models/llama.yaml").read_text()
            .replace("  model_type: [llama]", f"  model_id: [{MODEL}]")
            .replace("dims: { in: d_model, out: n_vocab }",
                     "dims: { in: d_ffn, out: n_vocab }")
            .replace(", tied_weight: { to: embed_tokens, when: "
                     "config.tie_word_embeddings } ", ""))


def _row() -> dict:
    # Every column the record store declares, `offers_component` included:
    # a row that cannot say what it offers is a row the keep-gate would
    # have to guess about (`records._read_leaf`, `_SUMMARY_COLUMNS`).
    return {"id": "rec-1", "model_id": MODEL, "status": "generated",
            "revision": 3, "offers_component": None,
            "created_at": "2026-12-01T00:00:00Z",
            "spec_yaml": _spec(), "new_component_yamls": [],
            "snapshot_json": {"model_id": MODEL, "config": _config(),
                              "description": "Llama-3.2-1B, kept"}}


@pytest.fixture
def described(monkeypatch, tmp_path):
    """Per-user mode over private roots, the caller holding `custom:tiny`."""
    monkeypatch.setenv("HA_PERUSER_SPECGEN", "1")
    monkeypatch.setenv("HA_SPEC_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("HA_USER_SPECS_ROOT", str(tmp_path / "user_specs"))
    monkeypatch.setattr("backend.service.auth.is_admin", lambda uid: False)
    from backend.spec_worker import runtime
    monkeypatch.setattr(runtime, "_supabase_lock_enabled", lambda: False)
    runtime._model_locks.clear()
    rows = {MODEL: _row()}
    monkeypatch.setattr("backend.spec_worker.records.serving_generation",
                        lambda uid, mid: rows.get(mid))
    monkeypatch.setattr(
        "backend.service.spec_generations.serving_generation",
        lambda uid, mid: rows.get(mid))
    recorded = []
    monkeypatch.setattr("backend.spec_worker.records.record",
                        lambda **kw: recorded.append(kw) or {"outcome": "updated"})
    # two versions: the current one, and an earlier one with 8 layers
    kept = {1: {"id": 1, "created_at": "2026-12-01T00:00:00Z",
                "spec_yaml": _spec(), "new_component_yamls": [],
                "snapshot_json": {"config": {**_config(), "num_hidden_layers": 8}}},
            2: {"id": 2, "created_at": "2026-12-02T00:00:00Z", **{
                k: _row()[k] for k in ("spec_yaml", "new_component_yamls",
                                        "snapshot_json")}}}
    monkeypatch.setattr("backend.spec_worker.records.versions", lambda uid, mid: [
        {"id": v["id"], "created_at": v["created_at"], "change": None}
        for v in sorted(kept.values(), key=lambda v: -v["id"])])
    monkeypatch.setattr("backend.spec_worker.records.version",
                        lambda uid, mid, vid: kept.get(vid))
    return rows, recorded


def test_a_broken_hand_edit_is_refused_and_the_model_stands(
        client, user_token, described):
    _rows, recorded = described
    r = client.post("/api/spec/describe/save", headers=_auth(user_token),
                    json={"name": "tiny", "spec_yaml": _broken_spec(),
                          "config": _config()})
    body = r.json()
    assert body["success"] is False, body
    assert any("its weight takes" in e for e in body["errors"])
    assert recorded == []


def test_a_sound_hand_edit_is_kept(client, user_token, described):
    _rows, recorded = described
    config = {**_config(), "num_hidden_layers": 8}
    r = client.post("/api/spec/describe/save", headers=_auth(user_token),
                    json={"name": "tiny", "spec_yaml": _spec(), "config": config})
    body = r.json()
    assert body["success"] is True, body
    assert "checkpoint bytes" in body["checks"]["skipped"]
    (kept,) = recorded
    assert kept["model_id"] == MODEL
    assert kept["snapshot_json"]["config"]["num_hidden_layers"] == 8


def test_the_playground_serves_the_callers_own_model(
        client, user_token, described):
    r = client.get("/api/account/playground/model-skeleton",
                   params={"model_id": MODEL}, headers=_auth(user_token))
    body = r.json()
    assert body["success"] is True, body
    assert body["n_layers"] == 16
    assert body["served_from"] == "user_generation"
    assert body["stored_without_checkpoint"] is True


def test_an_edit_made_on_an_older_revision_is_refused(
        client, user_token, described):
    _rows, recorded = described
    r = client.post("/api/spec/describe/save", headers=_auth(user_token),
                    json={"name": "tiny", "spec_yaml": _spec(),
                          "config": _config(), "revision": 2})
    assert r.status_code == 409 and r.json()["status"] == "stale"
    assert recorded == []


def test_an_edit_waits_for_a_running_turn(client, user_token, described,
                                          monkeypatch):
    monkeypatch.setattr("backend.spec_worker.acquire", lambda key: "duplicate")
    r = client.post("/api/spec/describe/save", headers=_auth(user_token),
                    json={"name": "tiny", "spec_yaml": _spec(), "config": _config()})
    assert r.status_code == 409 and r.json()["status"] == "busy"


def _started(monkeypatch):
    """Capture the job a turn starts instead of running an agent."""
    started = {}
    monkeypatch.setattr("backend.service.routes.spec._preflight",
                        lambda uid, admin, verb: (None, None))
    monkeypatch.setattr("backend.service.routes.describe._preflight",
                        lambda uid, admin, verb: (None, None))
    # The claim this turn would hold: the key, the run's name and nothing to
    # pay for (`run_claim.Claim`). `launch` is what the route calls with it,
    # and `start_job` below is what that reaches.
    monkeypatch.setattr(
        "backend.api._spec_preflight.claim",
        lambda run_key, model_id, *, kind, allowance: (
            run_claim.Claim(run_key, kind, None), None))
    monkeypatch.setattr("backend.spec_worker.get_agent_cli", lambda: "claude")
    monkeypatch.setattr(
        "backend.spec_worker.generation_job",
        lambda model_id, prep_fn, **kw: started.update(
            model_id=model_id, prep_fn=prep_fn, **kw) or (lambda: None))
    monkeypatch.setattr("backend.spec_worker.start_job",
                        lambda run_key, job, **kw: started.update(run_key=run_key))
    monkeypatch.setattr(
        "backend.service.agent_credentials.fallback_envs",
        lambda *a, **k: {})
    return started


def test_a_first_turn_writes_the_model_from_its_description(
        client, user_token, described, monkeypatch):
    started = _started(monkeypatch)
    r = client.post("/api/spec/describe", headers=_auth(user_token), json={
        "name": "fresh", "description": "a 12-layer GQA model, hidden 1024"})
    assert r.json()["status"] == "started", r.json()
    prep = started["prep_fn"]()
    assert "a 12-layer GQA model, hidden 1024" in prep["prompt"]
    assert "snapshots/custom:fresh.json" in prep["prompt"]
    assert "models/custom:fresh.yaml" in prep["prompt"]


def test_a_name_already_kept_is_not_overwritten_by_a_first_turn(
        client, user_token, described, monkeypatch):
    _started(monkeypatch)
    r = client.post("/api/spec/describe", headers=_auth(user_token), json={
        "name": "tiny", "description": "anything"})
    assert r.status_code == 409
    assert r.json()["status"] == "name_taken"


def test_a_follow_up_starts_from_the_model_as_stored(
        client, user_token, described, monkeypatch):
    started = _started(monkeypatch)
    r = client.post("/api/spec/describe", headers=_auth(user_token), json={
        "name": "tiny", "message": "use 8 layers"})
    assert r.json()["status"] == "started", r.json()
    leaf = Path(started["target_root"])
    assert (leaf / "models" / f"{MODEL}.yaml").is_file()
    snapshot = json.loads((leaf / "snapshots" / f"{MODEL}.json").read_text())
    assert snapshot["config"]["num_hidden_layers"] == 16
    prep = started["prep_fn"]()
    assert "> use 8 layers" in prep["prompt"]
    assert "passes validation" in prep["prompt"]
    # the description is the stored model's, not the browser's
    assert "Llama-3.2-1B, kept" in prep["prompt"]
    assert prep["snapshot_fields"]["description"] == "Llama-3.2-1B, kept"


def test_a_version_shows_what_it_changed_and_restoring_it_is_validated(
        client, user_token, described):
    _rows, recorded = described
    r = client.get("/api/spec/describe/versions", headers=_auth(user_token),
                   params={"name": "tiny", "id": 2})
    diff = r.json()["diff"]
    assert '-  "num_hidden_layers": 8,' in diff
    assert '+  "num_hidden_layers": 16,' in diff
    r = client.post("/api/spec/describe/restore", headers=_auth(user_token),
                    json={"name": "tiny", "version_id": 1})
    assert r.json()["success"] is True, r.json()
    (kept,) = recorded
    assert kept["snapshot_json"]["config"]["num_hidden_layers"] == 8
    assert kept["snapshot_json"]["change"] == {"kind": "restore", "version": 1}


def test_an_attachment_is_staged_for_the_agent_and_named_in_its_turn(
        client, user_token, described, monkeypatch):
    import base64
    started = _started(monkeypatch)
    png = b"\x89PNG\r\n\x1a\n" + b"x" * 64
    r = client.post("/api/spec/describe", headers=_auth(user_token), json={
        "name": "tiny", "message": "follow the figure",
        "files": [{"name": "Figure 2.png", "data": base64.b64encode(png).decode()}]})
    assert r.json()["status"] == "started", r.json()
    staged = Path(started["target_root"]) / "source/attachments/1/Figure-2.png"
    assert staged.read_bytes() == png
    prep = started["prep_fn"]()
    assert f"`{staged}` — Figure 2.png" in prep["prompt"]
    assert prep["snapshot_fields"]["change"]["attached"] == ["Figure 2.png"]


@pytest.mark.parametrize("attachment", [
    {"urls": ["http://127.0.0.1/admin"]},
    {"files": [{"name": "a.exe", "data": "TVqQAAMAAAAEAAAA//8AALgAAAAA"}]},
])
def test_an_attachment_that_is_not_public_or_readable_starts_nothing(
        client, user_token, described, monkeypatch, attachment):
    started = _started(monkeypatch)
    r = client.post("/api/spec/describe", headers=_auth(user_token), json={
        "name": "tiny", "message": "x", **attachment})
    assert r.status_code == 400
    assert started == {}


def test_inference_prices_the_callers_own_model_and_refuses_it_to_others(
        client, user_token, described):
    """A model only this caller keeps is estimated on the Inference page:
    the request reaches the estimate with their record as its overlay. Nobody
    else's request may name that overlay, and an anonymous one is answered as
    the library answers it."""
    body = {"model_id": MODEL, "gpu_sku": "H100-SXM", "num_gpus": 1,
            "avg_input_tokens": 128, "avg_output_tokens": 128}
    r = client.post("/inference/estimate", headers=_auth(user_token), json=body)
    mine = r.json()
    assert r.status_code == 200, mine
    # Llama-3.2-1B's weights, which is the spec this model is stored with
    assert mine["weight_bytes_total"] == pytest.approx(2.47e9, rel=0.01)
    assert mine["memory"]["fits"] is True

    # the library has no such model: without the caller's session it is a miss
    assert client.post("/inference/estimate", json=body).status_code == 404
    # and the overlay is the server's answer, never a request field
    assert client.post("/inference/estimate", headers=_auth(user_token),
                       json={**body, "serving_overlay": "/etc"}).status_code == 422


def test_a_module_of_your_own_is_not_one_of_your_models(
        client, user_token, described, monkeypatch):
    """A record that offers a component holds a module, not a model: "my
    models" leaves it out and "my modules" lists it, each reading the record
    where that is declared. Nothing reads it off the spec — a host model
    looks like any other model."""
    module = {**_row(), "id": "rec-2", "model_id": "custom:gate-probe",
              "offers_component": "sliding_window_gate"}
    monkeypatch.setattr(
        "backend.spec_worker.records.list_for_owner",
        lambda uid: [module, {**_row(), "model_id": "custom:tiny"}])
    monkeypatch.setattr("backend.service.module_variants.list_for_user",
                        lambda uid, component=None: [])

    mine = client.get("/api/spec/describe/mine", headers=_auth(user_token)).json()
    assert [m["model_id"] for m in mine["models"]] == ["custom:tiny"]

    modules = client.get("/api/account/modules", headers=_auth(user_token)).json()
    assert [m["component"] for m in modules["own"]] == ["sliding_window_gate"]
    assert modules["own"][0]["host_model_id"] == "custom:gate-probe"
    assert modules["own"][0]["kind"] == "own_graph"


def _module_record() -> dict:
    return {"id": "rec-2", "user_id": "u", "model_id": "custom:gate-probe",
            "status": "generated", "offers_component": "sliding_window_gate"}


def test_a_module_record_takes_a_repair_like_any_other(client):
    """A module record takes Agent Fix and a repair campaign: what it offers
    is an input to building the fix prompt now
    (`spec_worker.prepare_fix(target=…)`), the agent is told the component
    is the subject and its host a probe, and a harvest that stops serving
    the component is refused before any write. So the one rule that owns
    "does this record take a repair at all" answers it by status, exactly as
    for a model's record — it used to refuse a module outright, which left
    a module of one's own with no repair at all."""
    from backend.service.routes import spec as _spec_routes
    module = _module_record()
    offer = _spec_routes.repair_offer_for(module)
    assert offer["kind"] != ""
    assert offer == _spec_routes.repair_offer_for(
        {**module, "offers_component": None})


def test_refine_runs_on_a_module_record_and_is_told_what_it_offers(
        client, user_token, described, monkeypatch):
    """Refine of a module record starts, and what the record offers is an
    argument to building its prompt — not something the prompt never hears
    of. The route used to refuse here instead, because a refine prompt was
    built from a bare model id and the run could come back with a host that
    had dropped the component."""
    rows, _recorded = described
    rows[MODEL] = {**_row(), "offers_component": "sliding_window_gate"}
    started = _started(monkeypatch)
    seen = {}
    monkeypatch.setattr(
        "backend.spec_worker.prepare_refine_prompt",
        lambda *a, **kw: seen.update(kw) or {"prompt": "", "target_root": None})

    r = client.post("/api/spec/refine", headers=_auth(user_token),
                    json={"model_id": MODEL, "spec_storage_bytes": 10,
                          "hf_storage_bytes": 12, "storage_diff": 2})
    assert r.json().get("status") == "started", r.json()
    started["prep_fn"]()
    assert seen["target"].offers_component == "sliding_window_gate"


def test_a_refine_of_a_module_record_it_cannot_seed_from_is_still_told_the_module(
        client, user_token, described, monkeypatch):
    """What the record offers is read from the record, not from whether this
    run can START from it.

    `serving_generation` also answers with a record that needs repair (or
    was rejected): still the user's spec of that model, just not one to
    analyse or seed from — and it offers its module all the same. Asked only
    on the seeding branch, a refine of such a record heard nothing about the
    component: the prompt carried no module rule, `invoke_verdict` had no
    component to bench in the host and skipped that gate whole, and 0029's
    sticky column kept claiming the record offers a module its new bundle
    need not serve.

    What kept that off a deployment was elsewhere — the hosted seed read
    answers None for a `custom:` id, so the run was refused for want of a
    seed, one `load_seed_spec_yaml` change away from being wrong."""
    rows, _recorded = described
    rows[MODEL] = {**_row(), "status": "needs_repair",
                   "offers_component": "sliding_window_gate"}
    # A deployment where the host's spec does resolve, so the run reaches
    # its prompt: the fork branch, which is the one that dropped the module.
    monkeypatch.setattr("backend.service.routes.spec._resolved_spec_yaml",
                        lambda mid: _spec())
    started = _started(monkeypatch)
    seen = {}
    monkeypatch.setattr(
        "backend.spec_worker.prepare_refine_prompt",
        lambda *a, **kw: seen.update(kw) or {"prompt": "", "target_root": None})

    r = client.post("/api/spec/refine", headers=_auth(user_token),
                    json={"model_id": MODEL, "spec_storage_bytes": 10,
                          "hf_storage_bytes": 12, "storage_diff": 2})
    assert r.json().get("status") == "started", r.json()
    started["prep_fn"]()
    assert seen["target"].offers_component == "sliding_window_gate"


# One test per launcher, not one parametrized over both: only the first case
# of a parametrize is in the default set (`tests/conftest.py`), so a second
# case would be a door the push and deploy gates never check.
def test_a_module_record_is_not_admitted_to_the_corpus(client):
    """The corpus admission would measure a synthetic probe host against
    main's tree and leave a maintainer-facing report on a review row. It
    starts here whichever review asked for it — including a PASS, which
    starts it itself — so it refuses here."""
    from backend.service.routes import spec as _spec_routes
    refused = _spec_routes.launch_admission(_module_record(), review_id="rev-1")
    assert "not a model" in refused["message"]


def test_a_module_record_is_not_offered_as_a_pull_request(client):
    """Open PR and update-pr both start here, so the host of a module of
    one's own is never put up for the library."""
    from backend.service.routes import spec as _spec_routes
    refused = _spec_routes.launch_spec_pr(_module_record(), {"id": "rev-1"},
                                          update=False)
    assert "not a model" in refused["message"]


def test_a_first_turn_can_ask_for_a_module_of_its_own(
        client, user_token, described, monkeypatch):
    """Asked for a module, the turn writes three files — the component, the
    config, and the host that calls it at the named slot — and the record it
    will write is the one that offers that component. The target is one
    object: the prompt is written from it and the record is written with
    it."""
    started = _started(monkeypatch)
    r = client.post("/api/spec/describe", headers=_auth(user_token), json={
        "name": "gate-probe", "component": "sliding_window_gate",
        "slot": "attention", "base_model_id": "meta-llama/Llama-3.2-1B",
        "description": "attention that only looks 128 tokens back"})
    assert r.json()["status"] == "started", r.json()
    prep = started["prep_fn"]()
    assert "Write these files, and no others" in prep["prompt"]
    assert "drafts/sliding_window_gate.yaml" in prep["prompt"]
    assert "the `attention` slot" in prep["prompt"]
    # The host swaps one slot of a base, and a `components:` map replaces the
    # base's wholesale, so the prompt has to ask for the whole map: a map
    # holding only the swapped entry drops the base's other components and
    # the spec stops evaluating (`loader.merge_base_documents`).
    assert "WHOLE `components:` map" in prep["prompt"]
    assert prep["target"].offers_component == "sliding_window_gate"


def test_a_follow_up_on_a_module_writes_a_module_again(
        client, user_token, described, monkeypatch):
    """What a record offers is the record's to say: a follow-up is not told
    again, and cannot turn a module into a plain model by leaving a field
    out of the request."""
    rows, _recorded = described
    rows[MODEL] = {**_row(), "offers_component": "sliding_window_gate"}
    started = _started(monkeypatch)
    r = client.post("/api/spec/describe", headers=_auth(user_token), json={
        "name": "tiny", "message": "look 256 tokens back"})
    assert r.json()["status"] == "started", r.json()
    assert started["prep_fn"]()["target"].offers_component == "sliding_window_gate"


def _module_ask(**over) -> dict:
    return {"name": "probe", "description": "x",
            "component": "my_gate", "slot": "attention", **over}


# One test per door: only a parametrize's first case is in the default set
# (`tests/conftest.py`), so a second case would be a door the push and
# deploy gates never check.
def test_a_module_named_after_a_component_the_server_has_is_refused(
        client, user_token, described, monkeypatch):
    """A name that already resolves would not be theirs: a library component
    of that name wins over a draft ("library wins"), and a shared draft of
    that name collides with it. The input is a shared DRAFT on purpose — a
    library name is refused by the narrower `component_names()` question
    too, so only this half tells us the door asks `reusable_components` —
    and it is taken from the loader rather than written down, so promoting
    that draft into `library/` cannot leave the test green and blind."""
    loader = get_default_loader()
    (draft, *_) = sorted(set(loader.draft_components())
                         - set(loader.component_names()))
    _started(monkeypatch)
    r = client.post("/api/spec/describe", headers=_auth(user_token),
                    json=_module_ask(component=draft))
    assert r.status_code == 409, r.json()


def test_a_slot_that_is_not_a_role_is_refused(
        client, user_token, described, monkeypatch):
    """A slot is a role, and `roles.yaml` is the only place that says which
    names are roles — the registry the loader's own slot check reads."""
    _started(monkeypatch)
    r = client.post("/api/spec/describe", headers=_auth(user_token),
                    json=_module_ask(slot="not_a_slot"))
    assert r.status_code == 400, r.json()
    assert "roles.yaml" in r.json()["detail"]


def test_a_module_asked_for_without_a_slot_is_refused(
        client, user_token, described, monkeypatch):
    """A component with nowhere to be called is not a module anyone could
    compare; and a slot with no component names nothing."""
    _started(monkeypatch)
    assert client.post("/api/spec/describe", headers=_auth(user_token),
                       json=_module_ask(slot=None)).status_code == 400
    assert client.post("/api/spec/describe", headers=_auth(user_token),
                       json=_module_ask(component=None)).status_code == 400


_MODULE = "sliding_window_gate"


def _draft_file() -> dict:
    """The module's own component yaml, as a record carries it: a graph
    under its own name in `components/drafts/`."""
    return {"path": f"backend/arch/components/drafts/{_MODULE}.yaml",
            "body": (PROJECT_ROOT / "backend/arch/components/library"
                     / "gqa_attention.yaml").read_text()}


def _module_spec() -> str:
    """The host: a library model with the module in its attention slot.
    The whole `components:` map, because `base:` replaces a mapping
    wholesale — a map holding only the swapped entry drops the base's other
    components (`loader.merge_base_documents`)."""
    return (f"base: llama\nmatch:\n  model_id: [{MODEL}]\n"
            f"drafts: [{_MODULE}]\ncomponents:\n"
            f"  attention: {_MODULE}\n  ffn_dense: swiglu_ffn\n"
            f"  norm: rmsnorm\n  block: pre_norm\n")


def _module_version(vid: int, *, holds: bool) -> dict:
    return {"id": vid, "created_at": f"2026-12-0{vid}T00:00:00Z",
            "spec_yaml": _module_spec() if holds else _spec(),
            "new_component_yamls": [_draft_file()] if holds else [],
            "snapshot_json": _row()["snapshot_json"]}


def _as_module(rows, monkeypatch, *versions) -> None:
    """The record as a module of its own — its spec lists the draft and
    points a slot at it, its bundle carries the file — with `versions` the
    earlier versions a restore can name."""
    rows[MODEL] = {**_row(), "offers_component": _MODULE,
                   "spec_yaml": _module_spec(),
                   "new_component_yamls": [_draft_file()]}
    kept = {v["id"]: v for v in versions}
    monkeypatch.setattr("backend.spec_worker.records.version",
                        lambda uid, mid, vid: kept.get(vid))


def test_restoring_a_version_from_before_the_module_is_refused(
        client, user_token, described, monkeypatch):
    """The live way a record could lose the module it offers: a restore
    replaces the record's files with the version's, and a version from
    before the module neither carries the draft nor lists it. The field
    stands through every write that does not name a component, so without
    this the record would go on claiming to offer it."""
    rows, recorded = described
    _as_module(rows, monkeypatch, _module_version(1, holds=False))
    r = client.post("/api/spec/describe/restore", headers=_auth(user_token),
                    json={"name": "tiny", "version_id": 1})
    assert r.status_code == 409, r.json()
    assert r.json()["status"] == "drops_module"
    assert recorded == []


def test_a_hand_edit_that_stops_listing_the_module_is_refused(
        client, user_token, described, monkeypatch):
    """The save door reaches the same refusal: a hand edit keeps the record's
    own component files, so the way it drops the module is the spec — a draft
    is served only while the spec lists it under `drafts:`, and normalization
    drops one that is not listed. Carrying the file is not holding the
    module."""
    rows, recorded = described
    _as_module(rows, monkeypatch)
    unlisted = _module_spec().replace(f"drafts: [{_MODULE}]\n", "")
    r = client.post("/api/spec/describe/save", headers=_auth(user_token),
                    json={"name": "tiny", "spec_yaml": unlisted,
                          "config": _config()})
    assert r.status_code == 409, r.json()
    assert r.json()["status"] == "drops_module"
    assert recorded == []


def test_a_hand_edit_that_takes_the_module_out_of_its_slot_is_refused(
        client, user_token, described, monkeypatch):
    """The keep-gate, at the door a hand edit comes through: only `spec_yaml`
    is editable, so a save can point the slot back at a library component
    while the record goes on offering the draft — and the draft, still
    carried and still listed, would have no call site. A module is kept only
    if it benches in its host (`module_bench.bench_in_host`, asked through
    `worker.invoke_verdict`), which is taken at a call."""
    rows, recorded = described
    _as_module(rows, monkeypatch)
    unbound = _module_spec().replace(f"  attention: {_MODULE}\n",
                                     "  attention: gqa_attention\n")
    r = client.post("/api/spec/describe/save", headers=_auth(user_token),
                    json={"name": "tiny", "spec_yaml": unbound,
                          "config": _config()})
    body = r.json()
    assert body["success"] is False, body
    assert any(_MODULE in e for e in body["errors"]), body
    assert recorded == []


def test_restoring_a_version_that_still_holds_the_module_is_kept(
        client, user_token, described, monkeypatch):
    """The other side of the same door: the refusal is about the module
    falling out of the bundle, not about the record offering one. A version
    that still serves the draft restores like any other."""
    rows, recorded = described
    _as_module(rows, monkeypatch, _module_version(2, holds=True))
    r = client.post("/api/spec/describe/restore", headers=_auth(user_token),
                    json={"name": "tiny", "version_id": 2})
    body = r.json()
    assert body["success"] is True, body
    (kept,) = recorded
    assert [f["path"] for f in kept["new_component_yamls"]] == [
        f"backend/arch/components/drafts/{_MODULE}.yaml"]
