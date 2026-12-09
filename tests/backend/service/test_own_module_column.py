"""/api/account/playground/module-bench — a module of your own as a column.

The public compare serves the library and needs no sign-in. A module of
your own is a draft component plus the host its record declares, and both
exist only in that caller's serving overlay, so the column is drawn here:
the caller's module is resolved first and the same bench is handed its
overlay.

What these pin is the plumbing, not the bench (`test_module_bench.py` runs
the bench itself): the host is the record's and never the request's, one
own module at a time, and an edited record is a new call rather than a
served stale one.
"""
from __future__ import annotations

import pytest

MODEL = "custom:tiny"
HOST = "custom:gate-probe"
MODULE = "sliding_window_gate"
_OWNER = "user-uuid-1"  # the sub minted into user_token (service conftest)


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _own_row(component=MODULE, host=HOST, revision=4, status="generated",
             record_id="rec-2") -> dict:
    """One row of `_own_graph_modules`' answer, as the records read it."""
    return {"id": record_id, "model_id": host, "status": status,
            "created_at": "2026-12-08T00:00:00Z", "revision": revision,
            "offers_component": component, "spec_yaml": "model_id: x"}


def _served(user_id, host=HOST, record_id="rec-2"):
    """A record already judged servable — the only value an overlay may be
    built from (`routes.spec.ServedRecord`). Built here directly, which the
    type allows and production does not do: the mints are the only places
    that judge, and a stub that names this type is saying so out loud."""
    from backend.service.routes.spec import ServedRecord
    return ServedRecord(user_id=user_id, model_id=host,
                        row=_own_row(host=host, record_id=record_id))


@pytest.fixture
def mine(monkeypatch, tmp_path):
    """The caller holding `MODULE` in `HOST`, with the bench stubbed so what
    the route resolved is readable: `calls` is the kwargs it was given."""
    monkeypatch.setenv("HA_PERUSER_SPECGEN", "1")
    monkeypatch.setenv("HA_USER_SPECS_ROOT", str(tmp_path / "user_specs"))
    rows = [_own_row()]
    monkeypatch.setattr("backend.spec_worker.records.list_for_owner",
                        lambda uid: list(rows))
    # The door only READS which record serves (patched where `routes.modules`
    # reads it); the overlay is built inside the job, from the record the
    # door named — so the two halves are stubbed separately, and the bench's
    # `overlay_dir` below shows which record it was built from.
    monkeypatch.setattr(
        "backend.service.routes.modules.user_model_record",
        lambda uid, mid: (_served(uid, mid),
                          {"record_id": "rec-2", "record_revision": 4}, None))
    monkeypatch.setattr(
        "backend.service.routes.describe.served_record_by_id",
        lambda uid, rid: (_served(uid, HOST, record_id=rid), None))
    monkeypatch.setattr(
        "backend.service.routes.describe.overlay_of",
        lambda rec: (f"/ov/{rec.user_id}/{rec.model_id}#{rec.row['id']}", None))
    calls = []
    from backend.playground import module_bench as mb
    monkeypatch.setattr(mb, "module_bench",
                        lambda **kw: calls.append(kw) or {"results": []})
    return rows, calls


def test_the_host_is_the_records_and_the_overlay_is_the_callers(
        client, user_token, mine):
    """The entry names the module; the host and the overlay come from the
    record (`routes/modules.resolve_own_module`), which is the one producer
    of "which modules are mine, and at which host". A compare that read the
    request's `model_id` would let a caller point their module at a host
    their record does not name."""
    _rows, calls = mine
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": MODULE}], "seq_len": 128})
    assert r.status_code == 200 and r.json()["success"] is True, r.json()
    (kw,) = calls
    assert kw["entries"][0]["model_id"] == HOST
    # built for this caller, for the record's host, from the record the door
    # named — not from a second ranked read inside the job
    assert kw["overlay_dir"] == f"/ov/{_OWNER}/{HOST}#rec-2"


def test_the_door_only_reads_the_record_and_never_builds_the_overlay(
        monkeypatch):
    """The job re-reads the record by id and judges it again, because
    `status` is not monotone, so the row the bench is served from is the
    one the job read — not the door's. A door that also built the overlay
    would be a second producer of that directory, from a row its own job
    may not use. So the door reads WHICH record serves and the job builds
    from it.

    Pinned by making the build fail loudly rather than by reading the code:
    resolving still answers, because nothing here touches the disk."""
    from backend.service.routes import modules as mod

    monkeypatch.setattr(mod, "user_model_record", lambda uid, mid: (
        _served(uid, mid), {"record_id": "rec-2", "record_revision": 4}, None))
    monkeypatch.setattr(
        "backend.spec_worker.overlay.materialize_user_spec",
        lambda *a, **k: pytest.fail("the door must not build the overlay"))

    own, refusal = mod.resolve_own_module(
        _OWNER, [{"component": MODULE, "host_model_id": HOST}])
    assert refusal is None
    assert (own.component, own.host_model_id, own.user_id) == (
        MODULE, HOST, _OWNER)
    assert (own.record_id, own.revision) == ("rec-2", 4)


def test_the_job_judges_the_record_again_because_status_is_not_monotone(
        monkeypatch, tmp_path):
    """The door judged the record and the job reads it again by id, so the
    job must ask the same rule rather than trust the door: `revision` only
    moves forward, but `status` does not (`spec_generations.set_status`
    rewrites a standing row), so a record REJECTED between the two reads
    would otherwise be materialised and benched after analyze started
    refusing it.

    The mint is the one asker (`routes.spec.ServedRecord` can be made
    nowhere else), which is why this pins the mint and not a door."""
    monkeypatch.setenv("HA_USER_SPECS_ROOT", str(tmp_path / "user_specs"))
    from backend.service.routes import spec as spec_routes

    monkeypatch.setattr(
        "backend.spec_worker.records.get_for_owner",
        lambda rid, uid: _own_row(status="rejected", record_id=rid))
    monkeypatch.setattr(
        "backend.spec_worker.overlay.materialize_user_spec",
        lambda *a, **k: pytest.fail("a rejected record must not be built"))

    record, refusal = spec_routes.served_record_by_id(_OWNER, "rec-2")
    assert record is None
    # and the refusal says WHICH record it is about, like every other answer
    # served from a caller's record (`_served_record`)
    assert (refusal["record_id"], refusal["record_status"]) == (
        "rec-2", "rejected")
    assert "rejected" in refusal["message"]


def test_a_library_only_compare_asks_for_no_overlay(client, user_token, mine):
    """The authenticated route is the public one plus the caller's module;
    with no module of theirs in the set there is nothing of theirs to serve,
    so the shared tree answers and no overlay is built."""
    _rows, calls = mine
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": "gqa_attention",
                                       "model_id": "meta-llama/Llama-3.2-1B"}]})
    assert r.status_code == 200, r.json()
    (kw,) = calls
    assert kw["overlay_dir"] is None


def test_a_name_that_is_not_mine_is_the_benchs_question_not_this_doors(
        client, user_token, mine):
    """This door speaks only about the modules that ARE mine: it reads one
    producer (`_own_graph_modules`) and resolves a host and an overlay for
    what it names. Whether some other name is a library component is the
    bench's own answer, per entry, in `errors[]` — a second name validator
    here would be that question answered twice, and the two would disagree
    the first time the library gained a component."""
    _rows, calls = mine
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": "someone_elses_gate"}]})
    assert r.status_code == 200, r.json()
    (kw,) = calls
    assert kw["overlay_dir"] is None
    assert [e["name"] for e in kw["entries"]] == ["someone_elses_gate"]


def test_a_host_that_is_not_the_records_is_refused(client, user_token, mine):
    """Naming another host is B5's question (swapping an own component into
    another model), so it is refused rather than silently overridden."""
    _rows, calls = mine
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": MODULE,
                                       "model_id": "meta-llama/Llama-3.2-1B"}]})
    body = r.json()
    assert body["success"] is False and calls == []
    assert body["status"] == "wrong_host" and HOST in body["message"]


def test_two_modules_of_my_own_in_one_compare_are_refused(
        client, user_token, mine):
    """An overlay holds ONE of a caller's models
    (`overlay.materialize_user_spec` writes per (user, model)), so two own
    modules would be two overlays in one walk — which needs the rule B5
    owns: a draft name in both is refused, never resolved in favour of
    either. Refused loudly instead of dropping the second column."""
    rows, calls = mine
    rows.append(_own_row(component="other_gate", host="custom:other"))
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": MODULE},
                                      {"name": "other_gate"}]})
    body = r.json()
    assert body["success"] is False and calls == []
    assert body["status"] == "one_own_module"
    assert "other_gate" in body["message"] and MODULE in body["message"]


def test_the_flat_component_list_cannot_bench_a_module_of_mine(
        client, user_token, mine):
    """The legacy form (`components: [...]`) carries no host per name, and a
    module of mine IS a component plus the host its record declares — so
    naming it there is refused rather than benched as a library component.
    What makes this answerable at all is that the door asks the request
    which components it names (`ModuleBenchRequest.named_components`), both
    forms at once: a door that looked only at `entries` would let the older
    form past the resolution instead of refusing it."""
    _rows, calls = mine
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"components": [MODULE], "base_model_id": HOST})
    body = r.json()
    assert body["success"] is False and calls == []
    assert body["status"] == "entries_required"


def test_two_records_of_one_host_are_one_module_not_an_ambiguity(
        client, user_token, mine):
    """A host holds several records at once (a merged one and a newly
    generated one); only the row `spec_generations.served_row` ranks first
    is served from, and the overlay is built from exactly that row. So this
    is not the "which record is my `x`" question — it is answered — and the
    compare runs. Two DIFFERENT hosts offering the name is the ambiguous
    one, and `_own_graph_modules` lists one row per host so these two can
    never reach the picker as two same-named chips either."""
    rows, calls = mine
    rows.append(_own_row(revision=1))           # older row, same host + name
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": MODULE}], "seq_len": 128})
    assert r.status_code == 200 and r.json()["success"] is True, r.json()
    (kw,) = calls
    assert kw["entries"][0]["model_id"] == HOST


def test_two_hosts_offering_one_name_are_refused(client, user_token, mine):
    """Nothing decides which record is "my `sliding_window_gate`" when two
    of my models offer that name: the describe door refuses a name the
    shared library resolves, not a name another record of mine offers. A
    pick by iteration order would be a silent resolution."""
    rows, calls = mine
    rows.append(_own_row(host="custom:other-host"))
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": MODULE}]})
    body = r.json()
    assert body["success"] is False and calls == []
    assert body["status"] == "ambiguous_module"
    assert "custom:other-host" in body["message"] and HOST in body["message"]


def test_a_records_outage_is_said_not_drawn_as_a_library_compare(
        client, user_token, mine, monkeypatch):
    """Not knowing which modules are mine is not "none of them are": it
    would quietly bench the entry as a library component. Same rule the
    list half already keeps. WHICH status says it is pinned too: an outage
    answers 503 like every other one in the app, not the 200 this door used
    to answer with the refusal in its body."""
    from backend.service import spec_generations as gens
    monkeypatch.setattr(
        "backend.spec_worker.records.list_for_owner",
        lambda uid: (_ for _ in ()).throw(
            gens.SpecGenerationsUnavailable("records down")))
    _rows, calls = mine
    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": MODULE}]})
    body = r.json()
    assert body["success"] is False and calls == []
    assert body["status"] == "records_unavailable"
    assert r.status_code == 503


def test_an_edited_record_is_a_new_call_not_a_served_stale_one():
    """The column is memoised by the arguments of the call that draws it
    (`api.offload.call_key` pickles them). A key made of the overlay path
    would serve the owner their own stale column: the path is built from
    the record, not read by the caller, so nothing in the request says
    which revision it stands at. The record's
    id and `revision` travel on the resolved module for exactly this, and
    both are published by the step that chose and built that overlay
    (`routes/spec._served_record`) rather than read off a second query,
    which could rank a different row of the same (user, model).

    Checked on the key itself rather than by benching twice: the key is what
    decides, and a second bench would share this one's assumption.
    """
    from backend.api._models import ModuleBenchRequest
    from backend.api.offload import call_key
    from backend.service.routes.describe import _owned_module_bench
    from backend.service.routes.modules import OwnModule

    def key(revision, record_id="rec-2"):
        own = OwnModule(component=MODULE, host_model_id=HOST,
                        user_id=_OWNER, record_id=record_id,
                        revision=revision)
        req = ModuleBenchRequest(entries=[{"name": MODULE}])
        return call_key(_owned_module_bench, (own, req), {})

    assert key(4) == key(4)
    assert key(4) != key(5)
    # Two rows of one host can stand at the same revision (a merged one and
    # a newly generated one), and their overlay is the same path — so the
    # number alone does not identify the content either.
    assert key(4) != key(4, record_id="rec-9")


def test_one_request_spelled_two_ways_is_one_key():
    """A request stands in its call's key for its FIELD VALUES, not for the
    object (`offload._call_part`): pickling the object would carry
    pydantic's own state too, so a field given `null` explicitly and one
    left out would be two keys for one question — two callers asking the
    same thing would each pay for it, which is what a key exists to
    prevent."""
    from backend.api._models import ModuleBenchRequest
    from backend.api.offload import call_key
    from backend.service.routes.describe import _owned_module_bench

    def key(**extra):
        req = ModuleBenchRequest(entries=[{"name": MODULE}], **extra)
        return call_key(_owned_module_bench, (None, req), {})

    assert key() == key(base_model_id=None, d_model=None)


def test_a_records_outage_inside_the_job_is_raised_and_never_memoised(
        client, user_token, mine, monkeypatch):
    """An outage that happens INSIDE the offloaded job must leave as an
    exception, not as the job's result.

    A result is this key's answer, and `api.offload` treats it as one: work
    whose caller gave up (a bench past the 20 s deadline — or one that
    waited that long for a free pool worker) is HELD for `_HOLD_S`, ten
    minutes, so the client's retry finds it. An outage refusal returned
    from there would answer the next ten minutes of retries for a database
    that came back in one second. A task that raised is dropped
    (`offload._settle`), so the retry asks the records again.

    The caller still gets the authored sentence: the app answers the
    records' own exception with the payload a door returns
    (`routes/spec.records_unavailable`), so what the page renders is
    unchanged — which is why both halves are pinned here.
    """
    from backend.api._models import ModuleBenchRequest
    from backend.service import spec_generations as gens
    from backend.service.routes import describe as dr
    from backend.service.routes.modules import OwnModule
    from backend.service.routes.spec import served_record_by_id

    # the real mint, against records that do not answer
    monkeypatch.setattr(dr, "served_record_by_id", served_record_by_id)
    monkeypatch.setattr(
        "backend.spec_worker.records.get_for_owner",
        lambda rid, uid: (_ for _ in ()).throw(
            gens.SpecGenerationsUnavailable("records down")))
    _rows, calls = mine

    with pytest.raises(gens.SpecGenerationsUnavailable):
        dr._owned_module_bench(
            OwnModule(component=MODULE, host_model_id=HOST, user_id=_OWNER,
                      record_id="rec-2", revision=4),
            ModuleBenchRequest(entries=[{"name": MODULE}]))

    r = client.post("/api/account/playground/module-bench",
                    headers=_auth(user_token),
                    json={"entries": [{"name": MODULE}]})
    body = r.json()
    assert body["success"] is False and calls == []
    assert body["status"] == "records_unavailable"
    # WHICH status says it: the app's one 503, not the 200 this door
    # answered with the refusal in its body.
    assert r.status_code == 503
