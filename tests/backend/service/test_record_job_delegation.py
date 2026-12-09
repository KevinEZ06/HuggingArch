"""The service route layer still owns only what a service run adds.

Review and fix share their orchestration with a local, database-less run
(`backend.spec_worker.record_jobs`). What stays here is the per-user hourly
quota, the 503 an overloaded server answers, and the dry-run admission a
PASS starts — these pin that none of it moved out, and that the route really
delegates rather than keeping a second copy.
"""
from __future__ import annotations

import pytest

import backend.spec_worker as _sw
from backend.service.routes import spec as _spec
from backend.spec_worker import record_jobs
from tests.work_orders import review_order

RECORD = {"id": "rec-1", "model_id": "org/m", "user_id": "user-uuid-1",
          "spec_yaml": "x", "new_component_yamls": [],
          # what the record offers, as every row answers for it: a run on a
          # record is prepared with it (`DescribeTarget.of_record`)
          "offers_component": None}


def test_the_route_delegates_the_orchestration(monkeypatch):
    seen = {}

    def spy(verb):
        def launch(record, **kw):
            seen[verb] = kw
            return {"status": "started", "run_key": "k"}
        return launch

    monkeypatch.setattr(record_jobs, "launch_review", spy("review"))
    monkeypatch.setattr(record_jobs, "launch_fix", spy("fix"))

    assert _spec.launch_review(RECORD, reviewer_id="u", reviewer_role="admin"
                               )["status"] == "started"
    order = review_order("r")
    assert _spec.launch_fix(RECORD, fixer_id="u", fixer_role="admin",
                            order=order)["status"] == "started"
    # The admission a PASS starts is the route's own hook, passed in.
    assert callable(seen["review"].pop("on_pass"))
    # So is the actor's allowance: the route does not spend it itself, it
    # hands down the two halves a launcher needs of it (spend one run, and
    # give one back if the run never started) to be used where a run really
    # starts (`run_claim.take_claim`). An admin's runs are counted by nothing,
    # which the route has to SAY rather than leave to a default.
    assert seen["review"].pop("allowance") is None
    assert seen["fix"].pop("allowance") is None
    assert seen["review"] == {"reviewer_id": "u", "reviewer_role": "admin",
                              "agent_cli": None, "agent_env": None}
    # `seed` is the record's bundle when the caller already opened it (a
    # route that resolved the work order has); None here says nobody has.
    assert seen["fix"] == {"fixer_id": "u", "fixer_role": "admin",
                           "order": order, "agent_cli": None,
                           "agent_env": None, "seed": None}


def test_a_pass_starts_the_admission(monkeypatch):
    """The hook the route hands in is the dry-run admission, on the review row
    the runner stored."""
    admissions = []
    monkeypatch.setattr(_spec, "launch_admission",
                        lambda record, review_id: admissions.append(review_id))
    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "ok")
    jobs = []
    monkeypatch.setattr(_sw, "start_job", lambda k, fn, **kw: jobs.append(fn))
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(_sw, "prepare_review", lambda m, **kw: {})

    def stream(model_id, prep_result, **kw):
        prep_result["review_row"] = {"id": "review-9", "verdict": "pass"}
        return iter(())
    monkeypatch.setattr(_sw, "stream_review", stream)

    _spec.launch_review(RECORD, reviewer_id="u", reviewer_role="admin")
    list(jobs[0]())
    assert admissions == ["review-9"]


@pytest.mark.parametrize("verb", ["review", "fix"])
def test_a_click_the_allowance_refuses_starts_nothing_and_holds_no_key(
        monkeypatch, verb):
    """A run out of allowance is refused where a run starts — after its key
    is held and before anything runs (`run_claim.take_claim`) — so the key goes
    straight back and no job begins.

    This used to be asked above the launcher instead, and the spend given
    back when the launcher then refused for one of its own reasons. Same
    answer here, but every new way of refusing had to remember the
    give-back, and an hour's allowance quietly shorter than it says is
    invisible: the next click is simply refused sooner."""
    monkeypatch.setattr(_spec, "_quota_ok", lambda uid, runs=1: False)
    taken, freed, jobs = [], [], []
    # the actor's allowance says, in this deployment's words, that there is
    # no run left to spend
    monkeypatch.setattr(_sw, "acquire",
                        lambda k, **_kw: (taken.append(k), "ok")[1])
    monkeypatch.setattr(_sw, "release", freed.append)
    monkeypatch.setattr(_sw, "start_job", lambda k, fn, **kw: jobs.append(fn))
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")
    out = (_spec.launch_review(RECORD, reviewer_id="u", reviewer_role="user")
           if verb == "review" else
           _spec.launch_fix(RECORD, fixer_id="u", fixer_role="user",
                            order=review_order("r")))
    assert out["status"] == "quota_exceeded"
    assert f"({_spec._QUOTA_MAX}/hour)" in out["message"]
    assert jobs == []
    assert freed == taken and taken


@pytest.mark.parametrize("verb", ["review", "fix"])
def test_an_overloaded_server_is_a_503(monkeypatch, verb):
    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "overloaded")
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    with pytest.raises(Exception) as exc:
        if verb == "review":
            _spec.launch_review(RECORD, reviewer_id="u", reviewer_role="admin")
        else:
            _spec.launch_fix(RECORD, fixer_id="u", fixer_role="admin",
                             order=review_order("r"))
    assert getattr(exc.value, "status_code", None) == 503


def test_the_run_key_vocabulary_has_one_definition():
    """`RecordJob` and the two key helpers are the core module's; the route
    re-exports them so there is no second table of job prefixes."""
    assert _spec.RecordJob is record_jobs.RecordJob
    assert _spec.review_run_key is record_jobs.review_run_key
    assert _spec.fix_run_key is record_jobs.fix_run_key
    assert _spec.pending_refusal is record_jobs.pending_refusal
