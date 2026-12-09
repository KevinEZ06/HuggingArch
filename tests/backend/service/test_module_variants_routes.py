"""/api/account/modules — my module variants CRUD (ownership + validation)."""
from __future__ import annotations
from backend.arch.eval.precision import AS_SHIPPED

import json
import re
import uuid

from .conftest import TEST_SUPABASE_URL

_MV_RE = re.compile(re.escape(f"{TEST_SUPABASE_URL}/rest/v1/user_module_variants") + r"(\?.*)?")
#: The other half of "my modules": records that offer a module of their own.
_REC_RE = re.compile(re.escape(f"{TEST_SUPABASE_URL}/rest/v1/spec_generations") + r"(\?.*)?")
_OWNER = "user-uuid-1"  # the sub minted into user_token (service conftest)
_V1 = str(uuid.uuid4())


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


_ROW = {"id": _V1, "component": "mla_dsa_attention", "name": "big-kv",
        "dims": {"d_kv_lora": 640}, "base_model_id": "deepseek-ai/DeepSeek-V3.2",
        "updated_at": "2026-09-23T00:00:00Z"}


def test_requires_login_on_all_verbs(client):
    assert client.get("/api/account/modules").status_code == 401
    assert client.post("/api/account/modules", json={}).status_code == 401
    assert client.patch(f"/api/account/modules/{_V1}", json={}).status_code == 401
    assert client.delete(f"/api/account/modules/{_V1}").status_code == 401


def test_list_returns_own_rows_and_pins_owner(client, user_token, httpx_mock):
    """Both kinds of "my module", each read from its own owner and saying
    which kind it is: saved dims over a library component, and a record
    whose bundle declares the component it offers."""
    httpx_mock.add_response(url=_MV_RE, method="GET", json=[_ROW])
    httpx_mock.add_response(url=_REC_RE, method="GET", json=[
        {"id": "rec-2", "model_id": "custom:gate-probe", "status": "generated",
         "created_at": "2026-12-08T00:00:00Z",
         "offers_component": "sliding_window_gate"},
        {"id": "rec-1", "model_id": "custom:tiny", "status": "generated",
         "created_at": "2026-12-07T00:00:00Z", "offers_component": None}])
    r = client.get("/api/account/modules", headers=_auth(user_token))
    assert r.status_code == 200
    assert [v["name"] for v in r.json()["variants"]] == ["big-kv"]
    assert [v["kind"] for v in r.json()["variants"]] == ["library_dims"]
    # the record offering nothing is a model of mine, not a module
    assert [(m["component"], m["host_model_id"], m["kind"])
            for m in r.json()["own"]] == [
        ("sliding_window_gate", "custom:gate-probe", "own_graph")]
    req = httpx_mock.get_request(method="GET", url=_MV_RE)
    assert f"user_id=eq.{_OWNER}" in str(req.url)


def test_one_module_per_host_taken_from_the_row_that_serves(
        client, user_token, httpx_mock):
    """A host holds several records at once — here a newest one that needs
    repair beside the merged one before it. The module is listed ONCE, and
    from the row `spec_generations.served_row` ranks first (the merged one:
    a valid record wins over a newer unservable one), because that is the
    only record whose overlay is ever built. Listing both would offer two
    chips of one name that nothing tells apart, and taking the newest row
    would offer a chip that no door can bench while a benchable record of
    that module exists.

    `servable` is the same question asked once, by the owner of "which
    statuses are served": the second host here has only a record that needs
    repair, so its module is offered as unusable instead of failing when it
    is clicked."""
    httpx_mock.add_response(url=_MV_RE, method="GET", json=[])
    httpx_mock.add_response(url=_REC_RE, method="GET", json=[
        {"id": "rec-3", "model_id": "custom:gate-probe",
         "status": "needs_repair", "created_at": "2026-12-08T00:00:00Z",
         "offers_component": "sliding_window_gate"},
        {"id": "rec-2", "model_id": "custom:gate-probe", "status": "merged",
         "created_at": "2026-12-01T00:00:00Z",
         "offers_component": "sliding_window_gate"},
        {"id": "rec-1", "model_id": "custom:broken", "status": "needs_repair",
         "created_at": "2026-11-30T00:00:00Z",
         "offers_component": "other_gate"}])
    r = client.get("/api/account/modules", headers=_auth(user_token))
    assert r.status_code == 200
    assert [(m["component"], m["host_model_id"], m["servable"])
            for m in r.json()["own"]] == [
        ("sliding_window_gate", "custom:gate-probe", True),
        ("other_gate", "custom:broken", False)]


def test_a_name_the_library_now_has_is_not_offered_as_mine(
        client, user_token, httpx_mock):
    """The describe door refuses a module name the library already resolves,
    but a record outlives that moment: the happy path of this feature is
    describe -> contribute -> PR merged -> deployed, and then the component
    IS in the library. From then on the walk resolves the shared one
    (library wins), so the record is no longer a module of mine to compare
    — and listing it would show one name as two chips, with the account
    door turning the library's column into a column of my own host.

    Asked of the owner of that rule (`component_reuse.reusable_components`,
    the same set the describe door refuses by), not assumed from when the
    record was written."""
    httpx_mock.add_response(url=_MV_RE, method="GET", json=[])
    httpx_mock.add_response(url=_REC_RE, method="GET", json=[
        {"id": "rec-9", "model_id": "custom:contributed", "status": "merged",
         "created_at": "2026-12-08T00:00:00Z",
         # the name this record was built around is a library component now
         "offers_component": "mla_dsa_attention"}])
    r = client.get("/api/account/modules", headers=_auth(user_token))
    assert r.status_code == 200
    assert r.json()["own"] == []


def test_a_filtered_list_does_not_answer_about_own_graph_modules(
        client, user_token, httpx_mock):
    """`?component=` names a LIBRARY component, which is the one thing an
    own-graph module's name can never be (the describe door refuses a name
    the library already resolves), so the filter has no question to ask
    about those rows. The key is then ABSENT rather than empty: an empty
    `own` has to keep meaning "you have none", because that is what a
    consumer draws as "no modules of yours to compare". The records are not
    read at all — one fewer way for a filtered variant lookup to 502."""
    httpx_mock.add_response(url=_MV_RE, method="GET", json=[_ROW])
    r = client.get("/api/account/modules?component=mla_dsa_attention",
                   headers=_auth(user_token))
    assert r.status_code == 200
    assert [v["name"] for v in r.json()["variants"]] == ["big-kv"]
    assert "own" not in r.json()


def test_list_failure_is_502_not_a_fake_empty(client, user_token, httpx_mock):
    """Today's behaviour of the variants half, not the rule both halves are
    meant to share: this 502 is the asymmetry the plan's follow-up list
    records (`docs/proposals/own_modules.md`, "My modules still answers two
    statuses for one outage"), and the step that unifies it has to change
    this expectation to the 503 the test below asserts."""
    httpx_mock.add_response(url=_MV_RE, method="GET", status_code=500, json={})
    r = client.get("/api/account/modules", headers=_auth(user_token))
    assert r.status_code == 502


def test_a_records_outage_is_said_not_drawn_as_having_no_modules(
        client, user_token, httpx_mock):
    """The same rule for the other half of the list: an answer whose
    variants half refuses to fake an empty cannot have its own-graph half
    quietly report "you have none" when the records could not be read.

    The records half is answered by the app's one 503 and its one sentence,
    which is what the route says it leaves unhandled for
    (`list_module_variants`: "the same outage behind two doors is one status
    and one sentence"). This test asked for the 502 the route used to raise
    itself, so it was red on main for the real reason — the read answered
    200 with no modules of yours at all — and would have stayed red for a
    stale one. The variants half still answers 502, because
    `module_variants.list_for_user` reports a failed read as `None`; that is
    the same shape this entry removed from the records read, one module
    over, and it is listed as a follow-up rather than changed here."""
    httpx_mock.add_response(url=_MV_RE, method="GET", json=[_ROW])
    httpx_mock.add_response(url=_REC_RE, method="GET", status_code=500, json={})
    r = client.get("/api/account/modules", headers=_auth(user_token))
    assert r.status_code == 503
    assert r.json()["status"] == "records_unavailable"
    assert "own" not in r.json()


def test_create_rejects_unknown_component(client, user_token):
    r = client.post("/api/account/modules", headers=_auth(user_token),
                    json={"component": "not_a_component", "name": "x",
                          "dims": {"d_head": 128}})
    assert r.status_code == 422


def test_create_rejects_bad_dims(client, user_token):
    for dims in ({}, {"d_head": -1}, {"d_head": "big"},
                 {"d_model": 8192},  # shared-contract dim — never a variant dim
                 ):
        r = client.post("/api/account/modules", headers=_auth(user_token),
                        json={"component": "mla_dsa_attention", "name": "x", "dims": dims})
        assert r.status_code == 422, dims


def test_create_upserts_and_stamps_owner_from_token(client, user_token, httpx_mock):
    httpx_mock.add_response(url=_MV_RE, method="POST", json=[_ROW])
    r = client.post("/api/account/modules", headers=_auth(user_token),
                    json={"component": "mla_dsa_attention", "name": "big-kv",
                          "dims": {"d_kv_lora": 640},
                          "base_model_id": "deepseek-ai/DeepSeek-V3.2",
                          # a client-supplied owner must be ignored (pydantic
                          # drops unknown fields; the owner comes from the JWT)
                          "user_id": "someone-else"})
    assert r.status_code == 200, r.text
    assert r.json()["variant"]["dims"] == {"d_kv_lora": 640}
    req = httpx_mock.get_request(method="POST", url=_MV_RE)
    assert "on_conflict=user_id%2Ccomponent%2Cname" in str(req.url)
    assert json.loads(req.content)[0]["user_id"] == _OWNER


def test_update_and_delete_pin_owner(client, user_token, httpx_mock):
    httpx_mock.add_response(url=_MV_RE, method="PATCH", json=[_ROW])
    httpx_mock.add_response(url=_MV_RE, method="DELETE", json=[_ROW])
    assert client.patch(f"/api/account/modules/{_V1}", headers=_auth(user_token),
                        json={"name": "renamed"}).status_code == 200
    assert client.delete(f"/api/account/modules/{_V1}", headers=_auth(user_token)).status_code == 200
    for req in httpx_mock.get_requests():
        assert f"user_id=eq.{_OWNER}" in str(req.url)


def test_update_delete_404_on_missing_or_foreign(client, user_token, httpx_mock):
    httpx_mock.add_response(url=_MV_RE, method="PATCH", json=[])
    httpx_mock.add_response(url=_MV_RE, method="DELETE", json=[])
    assert client.patch(f"/api/account/modules/{_V1}", headers=_auth(user_token),
                        json={"name": "renamed"}).status_code == 404
    assert client.delete(f"/api/account/modules/{_V1}", headers=_auth(user_token)).status_code == 404


def test_update_rename_conflict_is_409(client, user_token, httpx_mock):
    httpx_mock.add_response(url=_MV_RE, method="PATCH", status_code=409, json={})
    r = client.patch(f"/api/account/modules/{_V1}", headers=_auth(user_token),
                     json={"name": "big-kv"})
    assert r.status_code == 409


def test_bad_uuid_is_422_not_502(client, user_token):
    assert client.patch("/api/account/modules/not-a-uuid", headers=_auth(user_token),
                        json={"name": "x"}).status_code == 422
    assert client.delete("/api/account/modules/not-a-uuid", headers=_auth(user_token)).status_code == 422


def test_entry_label_passthrough_in_module_bench(monkeypatch):
    """A non-model entry (a saved variant) keeps its `label` as the result and
    echo identity — two same-component entries no longer collide on the bare
    component name, and the variant's echo is EXACTLY its own dims (no extra
    dims from anywhere else)."""
    from tests.snapshots import snapshot_config
    from backend.arch.loader import SpecLoader
    from backend.playground import module_bench as mb
    loader = SpecLoader()
    monkeypatch.setattr(mb, "fetch_config", snapshot_config)
    monkeypatch.setattr(mb, "fetch_metadata", lambda mid, overlay_dir=None: {})
    monkeypatch.setattr(mb, "get_default_loader", lambda: loader)
    out = mb.module_bench(base_model_id="deepseek-ai/DeepSeek-V3.2", batch=1,
                          input_tokens=2048, precision=AS_SHIPPED, entries=[
        {"name": "mla_dsa_attention"},
        {"name": "mla_dsa_attention", "label": "mla_dsa_attention~my:big-kv",
         "dims": {"d_indexer_head": 128}, "seeded": True},
    ])
    assert out["errors"] == []
    keys = [r["entry"] for r in out["results"]]
    assert keys == ["mla_dsa_attention", "mla_dsa_attention~my:big-kv"]
    assert out["contract"]["per_component_dims"]["mla_dsa_attention~my:big-kv"] \
        == {"d_indexer_head": 128}


def test_entry_label_validation(monkeypatch):
    """Labels dedupe on the EFFECTIVE key (label or name@model_id), and a
    label containing '@' is rejected."""
    import pytest
    from pydantic import ValidationError
    from backend.api._models import ModuleBenchRequest
    with pytest.raises(ValidationError):
        ModuleBenchRequest(base_model_id="b", entries=[
            {"name": "a", "label": "a@m"},        # effective key a@m
            {"name": "a", "model_id": "m"},       # same effective key
        ])
    with pytest.raises(ValidationError):
        ModuleBenchRequest(base_model_id="b", entries=[
            {"name": "a", "label": "bad@label"},
        ])
