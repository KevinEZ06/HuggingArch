"""Launching review and fix on a record a local, database-less run left.

The orchestration (refuse on status, take the slot, prep → stream under
`start_job`) is shared with the service route; these drive it with no
Supabase configured, which is what the UI's Review / Agent Fix buttons could
not do for an offline run before. The agent subprocess is stubbed — nothing
here starts a real agent.
"""
from __future__ import annotations

import pytest

import backend.spec_worker as _sw
from backend.spec_worker import (campaign, overlay, record_jobs, records,
                                 run_claim)
from backend.spec_worker.outcome import GenerationStatus, RunErrorKind
from backend.spec_worker.work_order import WorkOrder
from tests.work_orders import review_order

def _counted(spent: list) -> run_claim.Allowance:
    """An allowance that always has a run to give, and counts what it gave:
    the real one answers "" or this deployment's "out of runs" sentence
    (`routes/spec._allowance`)."""
    return run_claim.Allowance(
        spend=lambda: (spent.append(1), "")[1],
        give_back=spent.pop,
    )


#: A deployment with nothing counting runs (a local driver).
_FREE = None

MODEL = "stepfun-ai/Step-5-Preview"
SPEC = "match: {model_id: stepfun-ai/Step-5-Preview}\nn_layers: 61\n"


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.setenv("HA_SPEC_RECORDS_ROOT", str(tmp_path / "spec_records"))
    return tmp_path


@pytest.fixture
def stub_agent(monkeypatch):
    """The slot, the prep and the stream, without an agent. Returns the prep
    calls and the started jobs."""
    seen: dict = {"prep": [], "jobs": [], "released": []}
    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "ok")
    monkeypatch.setattr(_sw, "release", seen["released"].append)
    monkeypatch.setattr(_sw, "start_job",
                        lambda k, fn, **kw: seen["jobs"].append((k, fn, kw)))

    def prep(model_id, **kw):
        seen["prep"].append((model_id, kw))
        return {"target_root": "/overlay"}

    def stream(model_id, prep_result, **kw):
        prep_result["review_row"] = {"id": None, "verdict": "no_pass"}
        yield 'data: {"type": "done", "success": true}\n\n'

    monkeypatch.setattr(_sw, "prepare_review", prep)
    monkeypatch.setattr(_sw, "prepare_fix", prep)
    monkeypatch.setattr(_sw, "stream_review", stream)
    monkeypatch.setattr(_sw, "stream_fix", stream)
    return seen


def _local_record(**kw):
    records.record(model_id=MODEL, user_id="", spec_yaml=SPEC,
                   new_component_yamls=[], agent_cli="claude", **kw)
    return records.serving_generation("", MODEL)


def test_a_review_runs_against_a_local_run_s_record(offline, stub_agent,
                                                    monkeypatch):
    monkeypatch.setattr(record_jobs, "record_bundle",
                        lambda model_id, spec_yaml, files: "BUNDLE")
    record = _local_record()
    started = record_jobs.launch_review(record, reviewer_id=record["user_id"],
                                        on_pass=None, allowance=_FREE)
    assert started["status"] == "started"
    assert started["run_key"] == f"review|{overlay.ANONYMOUS_OWNER}|{record['id']}"

    _key, run_fn, kw = stub_agent["jobs"][0]
    assert kw == {"model_id": MODEL, "user_id": overlay.ANONYMOUS_OWNER,
                  "kind": "review", "agent_cli": None, "agent_env": None}
    events = list(run_fn())
    assert events[-1] == {"type": "done", "success": True}
    model_id, prep_kw = stub_agent["prep"][0]
    assert model_id == MODEL
    assert prep_kw["record_id"] == record["id"]
    assert prep_kw["reviewer_id"] == overlay.ANONYMOUS_OWNER
    assert prep_kw["bundle"] == "BUNDLE"


def test_a_fix_runs_against_a_local_run_s_record(offline, stub_agent,
                                                 monkeypatch):
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda record: "BUNDLE")
    record = _local_record()
    order = review_order("fix the rope base")
    started = record_jobs.launch_fix(record, fixer_id=record["user_id"],
                                     order=order, allowance=_FREE)
    assert started["status"] == "started"
    assert started["run_key"] == f"fix|{overlay.ANONYMOUS_OWNER}|{record['id']}"

    _key, run_fn, kw = stub_agent["jobs"][0]
    assert kw["kind"] == "fix"
    list(run_fn())
    _model_id, prep_kw = stub_agent["prep"][0]
    assert prep_kw["record_id"] == record["id"]
    assert prep_kw["order"] == order


@pytest.mark.parametrize("launch, prep_name", [("fix", "prepare_fix"),
                                               ("review", "prepare_review")])
def test_a_run_on_a_record_is_PREPARED_with_what_it_offers(
        offline, stub_agent, monkeypatch, launch, prep_name):
    """What a record OFFERS is read off the row and handed to the prep, not
    stamped on afterwards: the prompt is built from it (the component is the
    subject, its host a probe) and the harvest is judged against it, so a
    prep that could not be told would be a prompt nobody could write.

    Fix is first because it is the writer: it is the one whose prompt used
    to be built from a bare model id, which is why the service doors refused
    a fix on a module record at all."""
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda record: "BUNDLE")
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    record = _local_record(offers_component="probe_attention")
    if launch == "fix":
        record_jobs.launch_fix(record, fixer_id=record["user_id"],
                               order=review_order("fix it"), allowance=_FREE)
    else:
        record_jobs.launch_review(record, reviewer_id=record["user_id"],
                                  allowance=_FREE, on_pass=None)
    list(stub_agent["jobs"][0][1]())
    assert [kw["target"].offers_component for _model_id, kw
            in stub_agent["prep"]] == ["probe_attention"]


@pytest.mark.parametrize("launch", ["review", "fix"])
def test_the_job_reports_the_agent_the_run_spawns(offline, stub_agent,
                                                  monkeypatch, launch):
    """The status a poller reads names the caller's agent, not the host's
    default: a Kimi review once reported `claude` while Kimi ran."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda record: "BUNDLE")
    record = _local_record()
    env = {"KIMI_API_KEY": "k"}
    if launch == "review":
        record_jobs.launch_review(record, reviewer_id=record["user_id"],
                                  agent_cli="kimi", agent_env=env,
                                  on_pass=None, allowance=_FREE)
    else:
        record_jobs.launch_fix(record, fixer_id=record["user_id"],
                               order=review_order("fix it"),
                               agent_cli="kimi", agent_env=env, allowance=_FREE)
    _key, _run_fn, kw = stub_agent["jobs"][0]
    assert (kw["agent_cli"], kw["agent_env"]) == ("kimi", env)


def test_the_review_a_local_run_drives_is_keyed_apart_from_its_generate(
        offline, stub_agent, monkeypatch):
    """A record job's key is `{job}|{owner}|{record}`, never the generate
    run's `{owner}|{model}` — so a review cannot collide with the generate
    that produced the record it reviews."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda record: "BUNDLE")
    record = _local_record()
    keys = {record_jobs.launch_review(record, reviewer_id="x", on_pass=None, allowance=_FREE)["run_key"],
            record_jobs.launch_fix(record, fixer_id="x",
                                   order=review_order("fix it"), allowance=_FREE)["run_key"]}
    assert keys == {f"review|x|{record['id']}", f"fix|x|{record['id']}"}
    assert f"x|{MODEL}" not in keys


def test_an_overloaded_server_is_reported_not_raised(offline, monkeypatch):
    """Core answers `overloaded`; raising a 503 is the HTTP caller's job, so
    a local driver can decide for itself."""
    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "overloaded")
    record = _local_record()
    out = record_jobs.launch_review(record, reviewer_id="x", on_pass=None, allowance=_FREE)
    assert out["status"] == "overloaded" and "review again" in out["message"]
    assert record_jobs.launch_fix(
        record, fixer_id="x",
        order=review_order("fix it"), allowance=_FREE)["status"] == "overloaded"


def test_a_duplicate_run_is_refused(offline, monkeypatch):
    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "duplicate")
    record = _local_record()
    assert record_jobs.launch_review(
        record, reviewer_id="x", on_pass=None, allowance=_FREE)["status"] == "already_running"


# `repair` first: it is the one whose refusal carried no `kind` at all, so
# it is the case that goes red if that half is dropped again.
@pytest.mark.parametrize("launch", ["repair", "review", "fix"])
def test_a_key_another_run_holds_is_not_reported_as_a_busy_server(
        offline, monkeypatch, launch):
    """Two different things to do something about: your own run is still
    going, or the server has no room for any. One sentence standing for both
    told a person whose own fix was running to come back when the server was
    less busy — and every refusal names its run, so the page can poll
    whatever is already going instead of tracking nothing."""
    record = _local_record()
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda record: "BUNDLE")

    def _launch():
        if launch == "review":
            return record_jobs.launch_review(record, reviewer_id="x",
                                             on_pass=None, allowance=_FREE)
        if launch == "fix":
            return record_jobs.launch_fix(record, fixer_id="x", allowance=_FREE,
                                          order=review_order("fix it"))
        return record_jobs.launch_repair(
            record, actor_id="x", allowance=_FREE, on_pass=None,
            standing=lambda settled: pytest.fail("no round may start"))

    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "duplicate")
    mine = _launch()
    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "overloaded")
    full = _launch()
    assert mine["status"] == "already_running" and full["status"] == "overloaded"
    assert mine["message"] != full["message"]
    assert "already running on this record" in mine["message"]
    assert "Server busy" in full["message"]
    # Which run this refusal is about, on the refusal too: the page polls by
    # kind, and a refusal without it left it unable to name the run it had
    # just been told about.
    assert mine["kind"] == full["kind"] == launch


@pytest.mark.parametrize("status", [GenerationStatus.BLOCKED_BY_ENGINE.value,
                                    GenerationStatus.NEEDS_REPAIR.value])
def test_a_pending_record_refuses_a_review_locally_too(offline, status,
                                                       monkeypatch):
    monkeypatch.setattr(_sw, "acquire",
                        lambda k, **_kw: pytest.fail(
                            "took a slot for a pending record"))
    record = {**_local_record(), "status": status}
    assert record_jobs.launch_review(record, reviewer_id="x", on_pass=None, allowance=_FREE)["status"] == status


def test_a_prep_failure_frees_the_slot(offline, stub_agent, monkeypatch):
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")

    def boom(*a, **k):
        raise RuntimeError("no modeling source")
    monkeypatch.setattr(_sw, "prepare_review", boom)
    record = _local_record()
    record_jobs.launch_review(record, reviewer_id="x", on_pass=None, allowance=_FREE)
    done = list(stub_agent["jobs"][0][1]())[-1]
    assert done["success"] is False and "no modeling source" in done["message"]
    assert stub_agent["released"] == [f"review|x|{record['id']}"]


# -- a repair campaign: the two runs chained under one job -----------------

def _standing_of(record, orders):
    """A reader that hands out `orders` in turn, like a record whose work
    order shrinks as the rounds repair it."""
    reads: list = []

    def standing(settled):
        order = orders[min(len(reads), len(orders) - 1)]
        reads.append(settled)
        return campaign.Standing(record, order)
    return standing, reads


def test_a_repair_campaign_chains_the_fix_and_the_review_under_one_job(
        offline, stub_agent, monkeypatch):
    """The rule that used to live in the browser: a fix is not done until a
    review says so. One job, one slot of its own, the two runs as steps."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")
    record = _local_record()
    standing, reads = _standing_of(
        record, [review_order("- **a defect**: fix it"), WorkOrder()])
    started = record_jobs.launch_repair(
        record, actor_id="u", standing=standing, allowance=_FREE,
        on_pass=None)
    assert started["run_key"] == f"repair|u|{record['id']}"

    _key, run_fn, kw = stub_agent["jobs"][0]
    assert kw["kind"] == "repair"
    events = list(run_fn())
    kinds = [e["type"] for e in events]
    # the rounds' own `done` events are steps of the campaign; only the
    # campaign's own `done` is the job's verdict
    assert [e.get("phase") for e in events if e["type"] == "step"] == [
        "fix", "review"]
    assert kinds.count("done") == 1 and kinds[-1] == "done"
    # the stubbed review says NO_PASS, so nothing is named any more but the
    # spec's own review still stands: that is how it ended, and it is not a
    # repaired spec. Each round left here as it happened, and the ending
    # left here once, on `done` — a summary event would be a second copy of
    # the same answer with nobody reading it.
    assert [e["number"] for e in events if e["type"] == "round"] == [1]
    assert "campaign" not in kinds
    # Three endings, and the row a person opens later is where they read it:
    # None is "it ran, and something is still outstanding" — neither the
    # green of a repaired spec nor the red of a campaign that broke.
    assert events[-1]["success"] is None and events[-1]["stop"] == "no_pass"
    # the campaign re-read the record for its second round
    assert len(reads) >= 2
    # and released its own slot as well as the rounds' keys
    assert f"repair|u|{record['id']}" in stub_agent["released"]


@pytest.mark.parametrize("stop,success", [
    (campaign.Stop.UNREAD, None),
    (campaign.Stop.FAILED, False),
    (campaign.Stop.VERIFIED, True)])
def test_the_job_row_calls_only_a_repaired_spec_a_success(
        offline, stub_agent, monkeypatch, stop, success):
    """Three endings, three values, and the one that must never come out
    green goes first: an order that is empty because GitHub could not be
    read says nothing about the spec (`Stop.UNREAD`).

    The row is where a person reads the ending later, and the page paints
    its flash and its log line from this one field. Folded into a bool it
    had to borrow: "repaired" painted every ending but one red, and "did not
    break" painted "nothing confirms this spec" green. Driven through the
    launcher, because the campaign's own `Stop` is not what the page reads —
    the mapping onto the row is, and that is where both wrong answers
    lived."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")

    def ended(steps, rounds=0):
        yield {"type": "log", "text": "ran"}
        return campaign.Campaign(stop=stop)
    monkeypatch.setattr(campaign, "run", ended)
    record = _local_record()
    standing, _reads = _standing_of(record, [WorkOrder()])
    record_jobs.launch_repair(record, actor_id="u", standing=standing,
                              allowance=_FREE, on_pass=None)
    _key, run_fn, _kw = stub_agent["jobs"][0]
    done = list(run_fn())[-1]
    assert done["type"] == "done" and done["stop"] == stop.key
    assert done["success"] is success


def test_the_job_row_says_why_a_campaign_could_not_do_its_work(
        offline, stub_agent, monkeypatch):
    """The last hop of the cause: a repair whose round ended on its agent —
    the model service refused it, its deadline was spent — publishes that
    round's `error_kind` on the campaign's own `done`, in the vocabulary
    every other run ends on.

    Without it the page had the whole story except the half a person acts
    on: "your repair stopped" and a tail of a CLI's standard error, where
    the answer was "wait for your quota window, do not touch the spec".
    Driven through the launcher because the field has to survive the hop
    from `Campaign` onto the row and the `done` the page reads."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")

    def refused(steps, rounds=0):
        yield {"type": "log", "text": "ran"}
        return campaign.Campaign(
            stop=campaign.Stop.FAILED,
            error_kind=RunErrorKind.AGENT_UNAVAILABLE.value)
    monkeypatch.setattr(campaign, "run", refused)
    record = _local_record()
    standing, _reads = _standing_of(record, [WorkOrder()])
    record_jobs.launch_repair(record, actor_id="u", standing=standing,
                              allowance=_FREE, on_pass=None)
    _key, run_fn, _kw = stub_agent["jobs"][0]
    done = list(run_fn())[-1]
    assert done["error_kind"] == RunErrorKind.AGENT_UNAVAILABLE.value


def test_a_repair_campaign_refuses_a_pending_record(offline, monkeypatch):
    """A pending record's fix is promoted onto the working candidate, which
    may be another record — so "repair this one until it passes" is not yet
    a question about one record."""
    monkeypatch.setattr(_sw, "acquire",
                        lambda k, **_kw: pytest.fail(
                            "took a slot for a pending record"))
    record = {**_local_record(), "status": GenerationStatus.NEEDS_REPAIR.value}
    out = record_jobs.launch_repair(
        record, actor_id="u",
        standing=lambda settled: campaign.Standing(record, WorkOrder()),
        allowance=_FREE, on_pass=None)
    assert out["status"] == GenerationStatus.NEEDS_REPAIR.value
    assert "Repair is not available" in out["message"]


def test_each_round_keeps_its_own_transcript(offline, stub_agent, monkeypatch):
    """A fix and the review that checks it are two runs. Under one campaign
    job they would both write onto the campaign's durability row and the
    review's transcript would replace the fix's — the log a person opens to
    see what the fix did."""
    from backend.service import spec_generation_logs as _logs
    from backend.spec_worker import runtime
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")
    rows: list = []
    monkeypatch.setattr(runtime, "_persist_begin",
                        lambda key, **kw: (rows.append((key, kw.get("kind"))),
                                           f"row-{len(rows)}")[1])
    bound: list = []
    monkeypatch.setattr(_logs, "bind_run_row", bound.append)
    monkeypatch.setattr(_logs, "bound_run_row", lambda: "row-campaign")
    finished: list = []
    monkeypatch.setattr(runtime, "_persist_finish",
                        lambda key, **kw: finished.append((key, kw["row_id"])))
    record = _local_record()
    standing, _reads = _standing_of(
        record, [review_order("- **a defect**: fix it"), WorkOrder()])
    record_jobs.launch_repair(record, actor_id="u", standing=standing,
                              allowance=_FREE, on_pass=None)
    _key, run_fn, _kw = stub_agent["jobs"][0]
    list(run_fn())
    # one row per run, each named by the run's own key and kind
    assert [kind for _key, kind in rows] == ["fix", "review"]
    assert [key.split("|")[0] for key, _kind in rows] == ["fix", "review"]
    # and the campaign's own binding is handed back after each round
    assert bound == ["row-1", "row-campaign", "row-2", "row-campaign"]
    assert [row for _key, row in finished] == ["row-1", "row-2"]


def test_a_pass_hands_on_the_record_the_review_actually_judged(
        offline, stub_agent, monkeypatch):
    """What follows a PASS (the dry-run admission) measures a bundle. A
    campaign's round reviews what its own fix stored, so handing on the
    record the campaign STARTED from would measure a spec that no longer
    exists — and then write that measurement onto the review row of the one
    that does."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")

    def passing(model_id, prep_result, **kw):
        prep_result["review_row"] = {"id": "rev-9", "verdict": "pass"}
        yield 'data: {"type": "done", "success": true}\n\n'
    monkeypatch.setattr(_sw, "stream_review", passing)

    before = _local_record()
    after = {**before, "spec_yaml": "match: {}\nn_layers: 62\n"}
    reads: list = []
    passed: list = []

    def standing(_settled):
        # the first read is what the campaign starts from; every later one is
        # what the round before it stored
        reads.append(1)
        order = (review_order("- **a defect**: fix it") if len(reads) == 1
                 else WorkOrder())
        return campaign.Standing(before if len(reads) == 1 else after, order)

    record_jobs.launch_repair(
        before, actor_id="u", standing=standing, allowance=_FREE,
        on_pass=lambda row, rec: passed.append((row["id"], rec["spec_yaml"])))
    _key, run_fn, _kw = stub_agent["jobs"][0]
    list(run_fn())
    assert passed == [("rev-9", after["spec_yaml"])]


def test_a_run_that_could_not_start_is_never_charged_for(
        offline, stub_agent, monkeypatch):
    """The allowance counts agent RUNS. A round's fix whose key is held by
    someone else's tab starts no agent, so it costs nothing — an hour's
    allowance that is quietly shorter than it says is invisible: the
    campaign just stops a round early. And nothing is wrong with the spec,
    so it stops as "wait for your other run" (`Stop.TAKEN`), not as a
    failed repair and not as a busy server — that other run is this
    person's own."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")
    # the campaign's own reservation is free; the fix's key is taken
    monkeypatch.setattr(
        _sw, "acquire",
        lambda k, **_kw: "duplicate" if k.startswith("fix|") else "ok")
    spent: list = []
    record = _local_record()
    standing, _reads = _standing_of(
        record, [review_order("- **a defect**: fix it"), WorkOrder()])
    record_jobs.launch_repair(
        record, actor_id="u", standing=standing, on_pass=None,
        allowance=_counted(spent))
    _key, run_fn, _kw = stub_agent["jobs"][0]
    events = list(run_fn())
    assert spent == []
    assert events[-1]["stop"] == "taken"
    # One sentence says what happened, and it is the one that knows WHICH
    # run could not start; the ending adds only what the person does next.
    # Said in both places, the person read it twice — and the generic half
    # was the vaguer of the two ("this repair's next run").
    told = events[-1]["message"]
    assert told.startswith("Another fix is already running on this record")
    assert told.count("already") == 1 and told.count("Nothing was lost") == 1
    assert "next run" not in told


def test_a_round_that_died_before_its_run_took_a_step_costs_nothing(
        offline, stub_agent, monkeypatch):
    """A round's run is handed to the campaign's own generator rather than
    to a job thread, and everything before that run's first step is the
    claim's to undo (`run_claim.Claim.run_here`): beginning the round's
    durability row is the real case — a write to the log table that fails.

    Nobody owed those two halves back before: the run's own paths release
    its key, and the run had not started, so this record's key stayed held
    for the campaign's whole lease (hours) and the hour's run stayed
    spent."""
    import contextlib

    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")

    @contextlib.contextmanager
    def no_row(*a, **kw):
        raise RuntimeError("the log table refused this round's row")
        yield  # pragma: no cover - a context manager that never opens
    monkeypatch.setattr(_sw, "nested_run_row", no_row)
    monkeypatch.setattr(_sw, "prepare_fix",
                        lambda *a, **kw: pytest.fail("the run must not start"))
    spent: list = []
    record = _local_record()
    standing, _reads = _standing_of(
        record, [review_order("- **a defect**: fix it")])
    record_jobs.launch_repair(record, actor_id="u", standing=standing,
                              allowance=_counted(spent), on_pass=None)
    _key, run_fn, _kw = stub_agent["jobs"][0]
    with pytest.raises(RuntimeError):
        list(run_fn())
    assert spent == []
    assert record_jobs.fix_run_key("u", record["id"]) in stub_agent["released"]


def test_a_started_round_dropped_by_its_campaign_is_closed_and_kept(
        monkeypatch):
    """A run that took its first step owns its key, so a campaign dropping
    it (a close at its `yield`) gives nothing back — and the run's own
    `finally` (its durability row, its release) runs when the wrapper is
    closed, not when the interpreter collects the dropped frame."""
    released: list = []
    monkeypatch.setattr(_sw, "release", released.append)
    refunds: list = []
    claim = run_claim.Claim(
        run_key="k", kind="fix",
        allowance=run_claim.Allowance(spend=lambda: "",
                                      give_back=lambda: refunds.append(1)))
    closed: list = []

    def run():
        try:
            yield {"type": "step"}
            yield {"type": "step"}
        finally:
            closed.append(True)

    # the run is still referenced from outside, so nothing but an explicit
    # close can end it
    inner = run()
    wrapper = claim.run_here(inner)
    next(wrapper)
    wrapper.close()
    assert closed == [True]
    assert released == [] and refunds == []


def test_a_knob_this_deployment_got_wrong_holds_nothing(offline, monkeypatch):
    """`HA_SPEC_CAMPAIGN_ROUNDS` raises when it is misspelled, on purpose —
    an operator who set a knob that does not work has to hear about it. Read
    with the record's key already in hand, that refusal left the key held
    for the hours a campaign's lease allows, with nobody left to give it
    back: the person's repair button stayed dead until the next restart."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(
        record_jobs, "max_campaign_rounds",
        lambda: (_ for _ in ()).throw(ValueError("HA_SPEC_CAMPAIGN_ROUNDS=x")))
    monkeypatch.setattr(_sw, "acquire",
                        lambda k, **_kw: pytest.fail("took a key"))
    record = _local_record()
    with pytest.raises(ValueError):
        record_jobs.launch_repair(
            record, actor_id="u", allowance=_FREE, on_pass=None,
            standing=lambda settled: pytest.fail("no round may start"))


def test_a_run_that_was_paid_for_and_could_not_be_launched_gives_both_back(
        offline, stub_agent, monkeypatch):
    """The last gap in "a run that never started costs nothing": the key is
    held and the allowance is spent, and then starting the run itself fails.
    Both halves go back together (`run_claim.Claim.give_back`), because they are
    the two halves of one fact — this run did not happen.

    Every refusal before this point is answered by the claim, which is why the
    give-back has exactly one caller. Without it the invariant held for
    every way of being refused and quietly failed for the one where the
    thing refusing is the launch."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")
    freed: list = []
    monkeypatch.setattr(_sw, "acquire", lambda k, **_kw: "ok")
    monkeypatch.setattr(_sw, "release", freed.append)

    def cannot_start(key, fn, **kw):
        raise RuntimeError("no thread for this run")
    monkeypatch.setattr(_sw, "start_job", cannot_start)
    spent: list = []
    record = _local_record()
    with pytest.raises(RuntimeError):
        record_jobs.launch_review(record, reviewer_id="x", on_pass=None,
                                  allowance=_counted(spent))
    assert spent == []
    assert freed == [record_jobs.review_run_key("x", record["id"])]


def test_the_allowance_is_spent_exactly_once_per_run_that_started(
        offline, stub_agent, monkeypatch):
    """Counted the other way round: not "was the question asked in the right
    place" but "how many agent runs did this campaign actually start, and how
    many did the person pay for".

    Once per way the loop can end without starting the round it is looking
    at — a fix that changed nothing, and the round budget — because a
    question asked above those exits charges for a run nobody made. Each
    case asserts WHICH exit it reached: both used to end on no-progress (the
    budget cannot be reached while the spec never moves), so the budget exit
    had no oracle at all, and it was one of the two this branch broke.
    """
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")
    same = review_order("- **a defect**: fix it")
    for moves, budget, exit_on in ((False, 3, "no_progress"),
                                   (True, 1, "rounds")):
        spent: list = []
        record = _local_record()
        reads: list = []

        def standing(_settled, record=record, moves=moves, reads=reads):
            # The same order every round, so something is always named. With
            # `moves`, every read is of a spec the round before it changed.
            reads.append(1)
            stored = (dict(record, spec_yaml=f"n_layers: {len(reads)}\n")
                      if moves else record)
            return campaign.Standing(stored, same)

        record_jobs.launch_repair(
            record, actor_id="u", on_pass=None, rounds=budget,
            standing=standing,
            allowance=_counted(spent))
        _key, run_fn, _kw = stub_agent["jobs"][-1]
        events = list(run_fn())
        started = len(stub_agent["prep"])
        stub_agent["prep"].clear()
        assert events[-1]["stop"] == exit_on, f"moves={moves}"
        assert len(spent) == started, f"moves={moves}"
        assert started == (2 * budget if moves else 2)


def test_a_stop_while_a_run_is_being_started_starts_no_run(
        offline, stub_agent, monkeypatch):
    """The person clicks Stop in the window between a round taking its run's
    key and that run registering as running. Nothing is registered under the
    key yet, so the stop cannot reach the run itself — the campaign asks the
    same question where the key is taken, and the round starts nothing.

    Before, the round went on to run a fix the person had asked to stop,
    held the record's key for its whole run, and the campaign then reported
    a stop it had not honoured."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")
    holds = {"repair": True}
    monkeypatch.setattr(_sw, "owns", lambda key: holds["repair"])
    released: list = []
    monkeypatch.setattr(_sw, "release", released.append)

    def taken(key, **_kw):
        if key.startswith("fix|"):
            # the stop lands exactly here: after the key is this round's
            holds["repair"] = False
        return "ok"

    monkeypatch.setattr(_sw, "acquire", taken)
    spent: list = []
    record = _local_record()
    standing, _reads = _standing_of(
        record, [review_order("- **a defect**: fix it")] * 2)
    record_jobs.launch_repair(
        record, actor_id="u", standing=standing, on_pass=None,
        allowance=_counted(spent))
    _key, run_fn, _kw = stub_agent["jobs"][0]
    events = list(run_fn())
    assert stub_agent["prep"] == []          # no agent was prepared
    assert spent == []                       # and nothing was charged
    assert events[-1]["stop"] == "stopped"   # said as what it was
    # the round's key goes back, so the next repair can take it
    assert any(k.startswith("fix|") for k in released)


def test_each_round_s_row_carries_that_run_s_own_verdict(
        offline, stub_agent, monkeypatch):
    """Each run of a round writes its OWN outcome onto its own row. A shared
    dict would put the fix's `success` on the review's row when the review
    ended without a `done` of its own — an answer nobody could tell was
    wrong, because both rows look filled in."""
    from backend.service import spec_generation_logs as _logs
    from backend.spec_worker import runtime
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")
    monkeypatch.setattr(_logs, "bind_run_row", lambda row: None)
    monkeypatch.setattr(_logs, "bound_run_row", lambda: "row-campaign")
    rows: list = []
    monkeypatch.setattr(runtime, "_persist_begin",
                        lambda key, **kw: (rows.append(key), key)[1])
    finished: list = []
    monkeypatch.setattr(runtime, "_persist_finish",
                        lambda key, **kw: finished.append((key.split("|")[0], kw)))

    def fixing(model_id, prep_result, **kw):
        yield ('data: {"type": "done", "success": true, '
               '"message": "edited n_layers", "engine_gaps": ["rope_x"]}\n\n')

    def reviewing(model_id, prep_result, **kw):
        prep_result["review_row"] = {"id": "rev-1", "verdict": "no_pass"}
        # ends with no `done` of its own: nothing to write
        yield 'data: {"type": "log", "text": "reviewing"}\n\n'

    monkeypatch.setattr(_sw, "stream_fix", fixing)
    monkeypatch.setattr(_sw, "stream_review", reviewing)
    record = _local_record()
    standing, _reads = _standing_of(
        record, [review_order("- **a defect**: fix it"), WorkOrder()])
    record_jobs.launch_repair(record, actor_id="u", standing=standing,
                              allowance=_FREE, on_pass=None)
    _key, run_fn, _kw = stub_agent["jobs"][0]
    list(run_fn())
    wrote = dict(finished)
    assert wrote["fix"]["success"] is True
    assert wrote["fix"]["message"] == "edited n_layers"
    assert wrote["fix"]["engine_gaps"] == ["rope_x"]
    # the review reported no ending: its row ends as a run that stopped
    # without a result (`runtime.ENDED_WITHOUT_RESULT`) — not the fix's
    # answer, and not the outstanding ending a null would read as
    assert wrote["review"]["success"] is False
    assert wrote["review"]["message"] == runtime.ENDED_WITHOUT_RESULT
    assert wrote["review"]["engine_gaps"] is None


def test_a_review_that_could_not_run_fails_the_campaign_in_its_own_words(
        offline, stub_agent, monkeypatch):
    """A review that CRASHED and a review that reached no verdict are two
    answers. Folded into the verdict alone ("error") the campaign stopped on
    `unverified` and told the person to "run a review" — which is what had
    just failed, and why it failed was only in the log."""
    monkeypatch.setattr(record_jobs, "record_bundle", lambda *a: "BUNDLE")
    monkeypatch.setattr(record_jobs, "fix_seed_bundle", lambda rec: "SEED")

    def no_forward_source(model_id, **kw):
        raise _sw.ForwardSourceUnavailable("acme/Foo", retryable=False)
    monkeypatch.setattr(_sw, "prepare_review", no_forward_source)
    record = _local_record()
    standing, _reads = _standing_of(
        record, [review_order("- **a defect**: fix it"), WorkOrder()])
    record_jobs.launch_repair(record, actor_id="u", standing=standing,
                              allowance=_FREE, on_pass=None)
    _key, run_fn, _kw = stub_agent["jobs"][0]
    done = list(run_fn())[-1]
    assert done["stop"] == "failed"
    assert "acme/Foo" in done["message"]
