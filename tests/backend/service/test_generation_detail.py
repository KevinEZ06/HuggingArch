"""User-facing spec-generation detail endpoint + retirement of the admin
content-mutation endpoints.

`GET /api/account/generations/{id}` lets a user read the full payload (spec_yaml
/ components) of their OWN generation — the list route omits it. The admin
create-pr / update-pr / fix endpoints were removed: fixing a spec and opening or
updating its PR are the contributor's own owner-scoped actions, never the
admin's (an admin must not rewrite another user's submission).
"""
from __future__ import annotations

import httpx
import pytest

from backend.service import spec_generations as _gens


def _auth(tok):
    return {"Authorization": f"Bearer {tok}"}


def test_get_my_generation_anonymous_401(client):
    r = client.get("/api/account/generations/rec-1")
    assert r.status_code == 401


def test_get_my_generation_owner_200(client, user_token, monkeypatch):
    rec = {
        "id": "rec-1", "user_id": "user-uuid-1", "model_id": "acme/Model",
        "spec_yaml": "model: acme/Model\n", "snapshot_json": {},
        "new_component_yamls": [{"path": "components/x.yaml", "body": "kind: x\n"}],
        "agent_cli": "claude", "status": "generated", "pr_url": None,
    }
    seen = {}
    monkeypatch.setattr(_gens, "get_for_user",
                        lambda rid, uid: (seen.update(rid=rid, uid=uid) or rec))
    r = client.get("/api/account/generations/rec-1", headers=_auth(user_token))
    body = r.json()
    assert r.status_code == 200
    assert body["spec_yaml"] == "model: acme/Model\n"
    assert body["new_component_yamls"][0]["path"] == "components/x.yaml"
    # Scoped by the caller's own id — never a caller-supplied one.
    assert seen == {"rid": "rec-1", "uid": "user-uuid-1"}


def test_get_my_generation_not_owner_or_missing_404(client, user_token, monkeypatch):
    # get_for_user returns None for both "no such record" and "not yours" — the
    # route must not distinguish (no existence leak to a non-owner).
    monkeypatch.setattr(_gens, "get_for_user", lambda rid, uid: None)
    r = client.get("/api/account/generations/rec-1", headers=_auth(user_token))
    assert r.status_code == 404


def test_get_my_generation_store_timeout_503(client, user_token, monkeypatch):
    """A Supabase blip is not a missing row — the drawer was showing
    'No such generation' for archived records that were still in the table."""
    def boom(rid, uid):
        raise _gens.SpecGenerationsUnavailable("The read operation timed out")
    monkeypatch.setattr(_gens, "get_for_user", boom)
    r = client.get("/api/account/generations/rec-1", headers=_auth(user_token))
    assert r.status_code == 503
    assert "No such generation" not in r.json()["detail"]
    # A table that did not answer IS worth asking again: the other half of
    # the rule below, which must not swallow this one.
    assert "Try again in a moment" in r.json()["detail"]


def test_get_for_user_timeout_is_unavailable(httpx_mock):
    # A real uuid, because a value that is not one names no row and is not
    # asked about (`spec_generations._by_id`) — there would be no read here
    # to time out.
    httpx_mock.add_exception(httpx.ReadTimeout("The read operation timed out"))
    with pytest.raises(_gens.SpecGenerationsUnavailable):
        _gens.get_for_user("11111111-1111-4111-8111-111111111111", "user-uuid-1")


#: What PostgREST answers when this build selects a column the database has
#: not got — the deployment that put a migration behind a release. A 400, and
#: the one failure that was reaching people as "you have written no specs":
#: a read of a perfectly healthy database that this build cannot make.
_MISSING_COLUMN = {
    "status_code": 400,
    "json": {"code": "42703", "message": "column spec_generations."
             "offers_component does not exist", "hint": None, "details": None},
}


def test_a_column_the_database_has_not_got_does_not_empty_my_models(
        client, user_token, httpx_mock):
    """Through the door and over the wire, because the regression this guards
    was invisible to every test that stubbed the reader: the readers went back
    to answering a failed read with the shape of a true emptiness, while their
    callers' comments (and this file's) still said they raise.

    This list is a page of its own — the Playground's "Mine" — and an empty
    one invites the caller to describe a model they already have, which is
    also what takes the editor's panel away from a model they own. 42703 and
    not a timeout: a transport error raised before the regression and after
    it, which is why the whole suite stayed green through it.

    One read behind this door, so the 503 can only be this one's."""
    httpx_mock.add_response(method="GET", **_MISSING_COLUMN)
    r = client.get("/api/spec/describe/mine", headers=_auth(user_token))
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "records_unavailable"
    # WHOSE move it is, and not only that something went wrong: 42703 is a
    # migration this deployment has not applied, so "try again in a moment"
    # is advice that can never come true, said to the one person who cannot
    # act on it.
    assert "whoever runs it" in body["message"], body["message"]
    assert "Try again" not in body["message"], body["message"]
    # the read was really made: the outage is the answer to THIS 400, and not
    # to a deployment that has no store configured
    assert httpx_mock.get_requests()


def test_a_column_the_database_has_not_got_is_not_no_such_generation(
        client, user_token, httpx_mock):
    """The by-id half of the same rule, the read behind the account drawer,
    `/repair`, the admin routes and a PR run's "is this record still here".
    Answered as a miss, an admin's reject writes `rejected` over a record
    that may be pending and a PR run reports a record as gone."""
    httpx_mock.add_response(method="GET", **_MISSING_COLUMN)
    r = client.get("/api/account/generations/11111111-1111-4111-8111-111111111111",
                   headers=_auth(user_token))
    assert r.status_code == 503
    assert "No such generation" not in r.json()["detail"]
    assert httpx_mock.get_requests()


def test_a_successful_read_is_not_a_schema_behind_this_build(httpx_mock):
    """The twin of the rule above, in the other direction: a read that WAS
    made must not be judged one of the reads that could not be.

    A 200 answered the request as asked, so nothing in its body says anything
    about the schema — but a body test cannot tell. PostgREST echoes the
    selected columns as every row's JSON keys, so `agent_model` is always in
    there, and a snapshot is full of digits: one byte count shaped
    `5342703104` carries `42703`. `_get` was then throwing a healthy answer
    away and asking again WITHOUT `agent_model` — a second round trip and a
    column missing from a read nothing was wrong with. The same move on
    `offers_component` answers a question about somebody's module with a
    plain model, which is the silence that entry exists to stop.

    One request, and the column still in the answer."""
    rid = "11111111-1111-4111-8111-111111111111"
    # Reusable, so a second read is ANSWERED rather than refused by the mock:
    # what fails below is this test's own count, not the absence of a stub.
    httpx_mock.add_response(method="GET", is_reusable=True, json=[{
        "id": rid, "user_id": "user-uuid-1", "model_id": "acme/Model",
        "status": "generated", "agent_model": "claude-opus-5",
        "snapshot_json": {"files": [{"name": "model.safetensors",
                                     "size": 5342703104}]},
    }])
    rec = _gens.get_for_user(rid, "user-uuid-1")
    assert rec["agent_model"] == "claude-opus-5"
    sent = httpx_mock.get_requests()
    assert len(sent) == 1, [str(q.url) for q in sent]
    assert "agent_model" in sent[0].url.params["select"]


def test_the_versions_of_a_spec_that_could_not_be_read_are_not_a_bare_500(
        client, user_token, httpx_mock):
    """The history door reads these records through the same entry as every
    other door, so a read of it that could not be made is the same sentence.

    It used to have a read of its own that translated only a 4xx: a Supabase
    nobody could reach let `httpx`'s own error out, and a deployment with no
    store at all let a `RuntimeError` out, so `/api/spec/describe/versions`
    answered a bare 500 — the one answer this exception exists to stop a
    door from giving. Over the wire and not against a stub, because the
    second strategy was invisible to anything that stubbed the reader."""
    httpx_mock.add_exception(httpx.ConnectError("[Errno 111] Connection refused"))
    r = client.get("/api/spec/describe/versions", headers=_auth(user_token),
                   params={"name": "tiny"})
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "records_unavailable"
    # named by the read that failed: somebody asking for one spec's history
    # is not told about all of their saved specs
    assert "the versions of this spec of yours" in body["message"], body


def test_a_table_the_database_has_not_got_is_the_operators_move_too(
        client, user_token, httpx_mock):
    """The TABLE half of the same rule, which is the half a deployment meets
    first: the read above is of `spec_generation_versions`, a table migration
    0028 adds, so every deployment that has not applied it answers this —
    production was in exactly that state until an operator applied 0028,
    0029 and 0030, and a self-hosted one still can be. PostgREST says
    PGRST205 with a 404 rather than 42703 with a 400, and nothing but this
    predicate's second branch tells the two apart.

    Same sentence as a missing column, for the same reason: no retry makes a
    table appear, so the move is whoever runs the deployment's."""
    httpx_mock.add_response(method="GET", status_code=404, json={
        "code": "PGRST205", "message": "Could not find the table "
        "'public.spec_generation_versions' in the schema cache",
        "hint": None, "details": None})
    r = client.get("/api/spec/describe/versions", headers=_auth(user_token),
                   params={"name": "tiny"})
    assert r.status_code == 503
    body = r.json()
    assert "whoever runs it" in body["message"], body["message"]
    assert "Try again" not in body["message"], body["message"]


def test_admin_content_mutation_endpoints_removed(client, admin_token):
    """Admin create-pr / update-pr / fix are gone (404). Admin keeps only
    read / review / reject over a contributor's submission."""
    for suffix in ("create-pr", "update-pr", "fix"):
        r = client.post(f"/api/admin/spec-generations/rec-1/{suffix}",
                        headers=_auth(admin_token))
        assert r.status_code == 404, f"{suffix} should be removed, got {r.status_code}"


def test_nominate_contribute_endpoint_removed(client, user_token):
    """The Inspector-only nominate/contribute route is gone. Opening a PR is
    POST .../create-pr after a PASS review."""
    r = client.post("/api/account/generations/rec-1/contribute",
                    headers=_auth(user_token))
    assert r.status_code == 404
