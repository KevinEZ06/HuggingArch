"""Repair: the loop a person used to be, behind one request.

`POST /…/repair` starts a campaign (fix → review → …) on the caller's own
record. These pin what the route owes it: the same work order the page
shows, a record re-read between rounds, and the hourly allowance asked round
by round rather than once — a campaign spends two agent runs per round on
the caller's own key.
"""
from __future__ import annotations

import pytest

import backend.service.routes.account as _account
import backend.service.routes.spec as _spec
import backend.spec_worker as _sw
from backend.service import agent_credentials as _creds
from backend.service import github as _github
from backend.service import spec_generation_reviews as _reviews
from backend.service import spec_generations as _gens
from backend.spec_worker import record_jobs
from backend.spec_worker.outcome import GenerationStatus
from backend.spec_worker.work_order import Read, pr_item

RECORD = {"id": "rec-1", "model_id": "acme/Foo", "user_id": "user-uuid-1",
          "status": "contributed", "spec_yaml": "match: {model_id: [acme/Foo]}\n",
          "new_component_yamls": [], "pr_url": "https://github.com/o/r/pull/7"}
PASSED = [{"id": "rev-1", "verdict": "pass", "report": "all good"}]
ASKED = Read((pr_item("maintainer", "d_head should be 128",
                      "models/acme__Foo.yaml:4"),))


def _auth(tok):
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture(autouse=True)
def _fresh_quota():
    _spec._quota_hits.clear()
    yield
    _spec._quota_hits.clear()


@pytest.fixture
def world(monkeypatch):
    """The record, its reviews and its PR, plus a captured job. No agent."""
    stored = {"record": dict(RECORD), "reviews": PASSED, "pr": ASKED,
              "jobs": [], "rounds": 0}
    monkeypatch.setattr(_gens, "get_for_user", lambda rid, uid: stored["record"])
    monkeypatch.setattr(_gens, "get", lambda rid: stored["record"])
    def reviews(rid, uid):
        rows = stored["reviews"]
        if isinstance(rows, Exception):
            raise rows
        return rows
    monkeypatch.setattr(_reviews, "list_for_record_owner", reviews)
    monkeypatch.setattr(_github, "pr_change_requests", lambda url: stored["pr"])
    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "ok")
    monkeypatch.setattr(_sw, "release", lambda k: None)
    monkeypatch.setattr(_sw, "start_job",
                        lambda k, fn, **kw: stored["jobs"].append((k, fn, kw)))
    monkeypatch.setattr(_creds, "resolve_env",
                        lambda uid, **kw: {"agent_cli": "claude", "env": {}})
    monkeypatch.setattr(_account, "fix_seed_bundle", lambda rec: _Loaded())
    return stored


class _Loaded:
    """A record whose saved spec loads: no refusals of its own."""

    errors = ()


def _repair(client, token, note=""):
    return client.post("/api/account/generations/rec-1/repair",
                       headers=_auth(token), json={"note": note})


def test_a_passed_spec_whose_reviewers_asked_for_changes_is_repaired(
        client, user_token, world, monkeypatch):
    """The case the whole feature exists for: the review PASSed, the PR is
    open, and a maintainer asked for something. One request repairs it and
    re-verifies, instead of a person alternating two buttons."""
    def no_agent(*a, **k):
        raise AssertionError("the campaign's own runs are not the route's")
    monkeypatch.setattr(_sw, "prepare_fix", no_agent)
    r = _repair(client, user_token)
    assert r.status_code == 200 and r.json()["status"] == "started"
    key, _fn, kw = world["jobs"][0]
    assert key == "repair|user-uuid-1|rec-1" and kw["kind"] == "repair"


def test_a_round_reads_the_same_work_order_the_page_shows(
        client, user_token, world):
    """One derivation: the campaign's rounds resolve the record's own
    producers (`_record_work_order`), the same answer `/work-order` renders,
    so the page and the agent cannot disagree about what is being repaired."""
    standing = _account._record_standing("rec-1", "user-uuid-1",
                                         owner_note="and the rope base")
    shown = client.get("/api/account/generations/rec-1/work-order",
                       headers=_auth(user_token)).json()["items"]
    order = standing(frozenset()).order
    assert [row["origin"] for row in shown] == ["pr_feedback"]
    assert [it.origin.key for it in order.items] == ["pr_feedback",
                                                     "owner_note"]
    # and what a round settled is gone from the next round's order
    tag = order.items[0].tag
    assert [it.origin.key for it in standing(frozenset({tag})).order.items] \
        == ["owner_note"]


def test_a_round_sees_the_spec_the_round_before_stored(client, user_token,
                                                       world):
    standing = _account._record_standing("rec-1", "user-uuid-1")
    first = standing(frozenset()).fingerprint
    world["record"] = {**world["record"], "spec_yaml": "match: {}\nn_layers: 1\n"}
    assert standing(frozenset()).fingerprint != first


def test_a_record_nothing_names_a_defect_in_is_refused(client, user_token,
                                                       world):
    world["reviews"] = PASSED
    world["pr"] = Read()
    r = _repair(client, user_token)
    assert r.json()["status"] == "no_work_order"
    assert not world["jobs"]
    # And the page is handed that same answer rather than deciding for
    # itself that an order with no rows means nothing is wrong: the button
    # asks the owner for a note, in the words the route would have used.
    body = client.get("/api/account/generations/rec-1/work-order",
                      headers=_auth(user_token)).json()
    assert body["nothing_to_repair"] == r.json()


def test_a_reviews_table_that_could_not_be_read_is_not_a_clean_spec(
        client, user_token, world):
    """The record's own review is a producer that reads somewhere else, so
    its failure arrives as a gap, not as a record nothing complains about:
    the one wrong answer here is the green one."""
    world["reviews"] = _reviews.ReviewsUnavailable("the table answered 500")
    world["pr"] = Read()
    body = client.get("/api/account/generations/rec-1/work-order",
                      headers=_auth(user_token)).json()
    assert body["items"] == []
    assert body["unread"] and "could not be read" in body["unread"][0]
    r = _repair(client, user_token)
    # a status of its own: not "nothing names a defect in this spec"
    assert r.json()["status"] == "work_order_unread"
    assert "could not be read" in r.json()["message"]
    assert not world["jobs"]
    # the page reads that same sentence, so an order that is empty because
    # something was unreadable never reaches it as a clean spec
    assert body["nothing_to_repair"] == r.json()


def test_a_record_with_work_is_not_handed_a_refusal(client, user_token,
                                                    world):
    """The other half of the same contract: the field is there only when the
    order is empty, so a page reading it cannot disable the button on a
    record that has something to repair."""
    body = client.get("/api/account/generations/rec-1/work-order",
                      headers=_auth(user_token)).json()
    assert body["items"] and body["nothing_to_repair"] is None


def test_a_pending_record_gets_the_one_fix_run_it_takes(client, user_token,
                                                        world, monkeypatch):
    """A `needs_repair` record takes one fix run rather than a campaign (its
    fix is promoted onto the working candidate, which may be another record,
    so "repair THIS record until nothing names a defect in it" is not a
    question about it). The person clicks the same button, and the record
    decides which repair runs — not the page, which may have read the
    record's offer before the re-check landed, or not have read it at all.

    What started is in the answer, so nothing has to be inferred from the
    URL that was posted to."""
    monkeypatch.setattr(_sw, "prepare_fix", lambda *a, **k: {})
    monkeypatch.setattr(_sw, "stream_fix", lambda *a, **k: iter(()))
    world["record"] = {**world["record"],
                       "status": GenerationStatus.NEEDS_REPAIR.value,
                       "repairable_errors": ["node `x`: fix the dims"]}
    r = _repair(client, user_token)
    assert r.json()["status"] == "started"
    assert r.json()["kind"] == "fix"
    [(key, _fn, kw)] = world["jobs"]
    assert key.startswith("fix|") and kw["kind"] == "fix"


def test_an_actor_with_no_room_this_hour_starts_nothing(client, user_token,
                                                        world, monkeypatch):
    monkeypatch.setattr(_spec, "_quota_room", lambda uid, runs=1: False)
    r = _repair(client, user_token)
    assert r.json()["status"] == "quota_exceeded"
    assert not world["jobs"]


def test_the_allowance_is_spent_round_by_round(client, user_token, world,
                                               monkeypatch):
    """Not estimated once before the campaign: each agent run the campaign
    would start asks, so a campaign stops when the caller runs out instead
    of running a budget nobody checked — and a round whose fix failed is not
    charged for the review it never reached."""
    monkeypatch.setattr(_spec, "_QUOTA_MAX", 3)
    asked: list = []
    monkeypatch.setattr(_spec, "_quota_ok",
                        lambda uid, runs=1: (asked.append((uid, runs)),
                                             len(asked) <= 1)[1])
    _repair(client, user_token)
    _key, run_fn, _kw = world["jobs"][0]

    def one_fix(standing):
        yield {"type": "log", "text": "fixing"}
        raise AssertionError("no round should run without an allowance")
    # the first round is allowed, the second is not: with the fix stubbed to
    # fail the campaign ends on the first, having asked exactly once
    monkeypatch.setattr(_sw, "prepare_fix",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(_sw, "stream_fix", lambda *a, **k: iter(()))
    events = list(run_fn())
    # one ask per agent run the campaign would start — the fix's, here,
    # which failed, so the review it never reached is not charged for
    assert asked == [("user-uuid-1", 1)]
    assert events[-1]["type"] == "done" and events[-1]["success"] is False


def test_one_answer_decides_which_repair_a_record_takes(client, user_token,
                                                        world):
    """`repair_offer_for` is the whole rule: a live record takes a campaign,
    a pending one takes a single fix, a superseded one takes neither — and
    the three readers (the page's button, `/repair`, `/fix`) read that one
    answer instead of restating the status rules each."""
    rec = world["record"]
    assert _spec.repair_offer_for(rec)["kind"] == "campaign"

    world["record"] = {**rec, "status": GenerationStatus.NEEDS_REPAIR.value}
    assert _spec.repair_offer_for(world["record"])["kind"] == "fix"
    # …and that is what the button's own endpoint starts on it, rather than
    # refusing a request the page was never in a position to route
    assert _repair(client, user_token).json()["kind"] == "fix"
    world["jobs"].clear()

    world["record"] = {**rec, "status": GenerationStatus.BLOCKED_BY_ENGINE.value}
    offer = _spec.repair_offer_for(world["record"])
    assert offer["kind"] == ""
    # neither endpoint runs, and both say the same thing
    assert not world["jobs"]
    fix = client.post("/api/account/generations/rec-1/fix",
                      headers=_auth(user_token), json={}).json()
    assert offer["why"] in fix["message"]
    assert not world["jobs"]


def test_a_record_a_library_spec_replaced_is_refused_by_the_same_answer(
        client, user_token, world, monkeypatch):
    monkeypatch.setattr(_spec, "superseded_by", lambda rec: "qwen3-30b-a3b")
    offer = _spec.repair_offer_for(world["record"])
    assert offer["kind"] == "" and "qwen3-30b-a3b" in offer["why"]
    assert offer["why"] in _repair(client, user_token).json()["message"]
    assert not world["jobs"]


def test_a_record_that_cannot_be_opened_at_all_is_not_a_clean_spec(
        client, user_token, world, monkeypatch):
    """The bundle layer already carries this refusal as a value
    (`bundle.RefusedRecord`); it had no reader in the repair rules, so a
    record that cannot even be loaded answered "nothing names a defect in
    this spec" — and the Agent Fix button offered to repair it."""
    from backend.spec_worker.bundle import RefusedRecord, SpecBundleError
    refused = RefusedRecord(
        SpecBundleError("bundle file entry 'x.yaml' is missing a string body",
                        repairable=False))
    monkeypatch.setattr(_account, "fix_seed_bundle", lambda rec: refused)
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: refused)
    offer = _spec.repair_offer_for(world["record"])
    assert offer["kind"] == "" and "cannot be opened at all" in offer["why"]
    assert offer["why"] in _repair(client, user_token).json()["message"]
    fix = client.post("/api/account/generations/rec-1/fix",
                      headers=_auth(user_token), json={}).json()
    assert offer["why"] in fix["message"]
    assert not world["jobs"]


def test_a_record_that_could_not_be_re_read_between_rounds_is_not_a_record_that_is_gone(
        client, user_token, world, monkeypatch):
    """A campaign re-reads the record every round. "It was deleted" and "the
    database did not answer" used to be the same answer (`None`), so a
    5xx between rounds told the person their record no longer exists."""
    standing = _account._record_standing("rec-1", "user-uuid-1")

    def unavailable(rid, uid):
        raise _gens.SpecGenerationsUnavailable("spec_generations get 503")
    monkeypatch.setattr(_gens, "get_for_user", unavailable)
    stood = standing(frozenset())
    assert stood.refusal and "could not be read" in stood.refusal
    assert "no longer exists" not in stood.refusal
