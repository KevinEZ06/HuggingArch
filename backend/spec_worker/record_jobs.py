"""Starting an agent job on a stored generation record: review, and fix.

The orchestration of a record job — refuse it on the record's status, take
the run lock, build the run generator (prep → stream, with the record's
identity stamped onto `prep_result`), hand it to `start_job` — has nothing
in it that needs a signed-in user or an HTTP request. It used to live in
`backend/service/routes/spec.py`, which made these jobs reachable only from
the service route layer: an offline run, whose record the host-local backend
keeps (`records`), had no way to drive them.

So it lives here, next to the runners it drives (`reviewer`, `fixer`). One
caller uses it today: `backend/service/routes/spec.py`, which wraps it with
what only a service run has — the per-user hourly quota, a 503 for an
overloaded server, and the dry-run admission that follows a PASS (passed in
as `on_pass`). What it is shaped for is the second: a local driver would
call it with the record the local backend holds and the reserved
`__anonymous__` owner as the actor, which is why nothing here reaches for a
database, a request or an HTTP status.

Nothing here is re-exported from `backend.spec_worker`'s `__init__`: the
module reaches its collaborators through that package (`_sw.prepare_review`,
`_sw.stream_review`, …), which is the package's own public surface, so
importing it never re-enters a half-built package init.
"""
from __future__ import annotations

import enum
from typing import Callable, Optional

from backend import spec_worker as _sw
from backend.arch.loader import SpecLoadError
from backend.spec_worker.bundle import (
    BlockedBundle,
    FormalSource,
    NormalizedBundle,
    RefusedRecord,
    SpecBundleError,
    normalize_bundle,
    normalize_error_payload,
    open_for_fix,
    review_fingerprint,
)
from backend.spec_worker import campaign as _campaign
from backend.spec_worker.describe_target import DescribeTarget
from backend.spec_worker.run_claim import Allowance, take_claim
from backend.spec_worker.limits import max_campaign_rounds
from backend.spec_worker.outcome import PENDING, GenerationStatus
from backend.spec_worker.work_order import Answers, WorkOrder


class RecordJob(enum.Enum):
    """An agent job run on a stored generation record rather than on a
    model: keyed `{job}|{user}|{record_id}`, so a user's and an admin's job
    on the same record never collide, and neither collides with a generate
    run (keyed `{user}|{model}`). The job's name is also the `kind` the
    run's log row is stamped with."""

    REVIEW = ("review", "review")
    FIX = ("fix", "fix")
    #: the dry-run admission that follows a PASS (ADMIT §4.1)
    ADMISSION = ("admission", "admission")
    #: Open PR / update-pr: one at a time per record (ADMIT §4.3)
    PR = ("pr", "pull request")
    #: the deterministic re-check of a pending record (`RecordRecheck`)
    RECHECK = ("recheck", "re-check")
    #: a repair campaign: fix → review → … until nothing names a defect
    #: (`campaign.run`). Holds its own slot and takes the fix / review slots
    #: round by round.
    REPAIR = ("repair", "repair")

    def __new__(cls, value: str, noun: str):
        job = object.__new__(cls)
        job._value_ = value
        #: What this job is called in a sentence to the person who asked for
        #: it. Declared once, because every refusal about one of these runs
        #: names it ("a review is already running on this record", "try the
        #: re-check again shortly") and writing those sentences out per job
        #: is the same noun copied twice per launcher.
        job.noun = noun
        return job

    def run_key(self, user_id: str, record_id: str) -> str:
        return f"{self.value}|{user_id}|{record_id}"

    def already_running(self) -> str:
        """The refusal when another run of this same job already holds this
        record's key. Not "the server is busy" — this person's own run is
        going, and what to do about it is different."""
        return f"Another {self.noun} is already running on this record."

    def server_busy(self) -> str:
        """The refusal when the server has no room for any run at all."""
        return f"Server busy — try the {self.noun} again shortly."

    @classmethod
    def of_log(cls, log: dict) -> Optional["RecordJob"]:
        """The job that wrote a run log: its `kind` column, or its run key's
        first field when the kind was never stamped. None for a generate /
        refine log."""
        by_name = {job.value: job for job in cls}
        kind = str(log.get("kind") or "").lower()
        head = str(log.get("run_key") or "").split("|", 1)[0]
        return by_name.get(kind) or by_name.get(head)

    @classmethod
    def record_of_log(cls, log: dict) -> Optional[str]:
        """The record id a job's run key names, or None."""
        job = cls.of_log(log)
        parts = str(log.get("run_key") or "").split("|")
        if job is not None and len(parts) >= 3 and parts[0] == job.value:
            return parts[-1]
        return None


def review_run_key(reviewer_id: str, record_id: str) -> str:
    """The review job key — namespaced + per (reviewer, record) so a user's and
    an admin's reviews of the same record never collide, and neither collides
    with a generate run (keyed `{user}|{model}`)."""
    return RecordJob.REVIEW.run_key(reviewer_id, record_id)


def fix_run_key(fixer_id: str, record_id: str) -> str:
    """The fix job key — per (fixer, record), namespaced so it never collides
    with a review (`review|…`) or generate (`{user}|{model}`) run."""
    return RecordJob.FIX.run_key(fixer_id, record_id)


def record_bundle(model_id: str, spec_yaml: str, files) -> NormalizedBundle:
    """A stored record's files as one normalized bundle."""
    return normalize_bundle(
        model_id, spec_yaml, files or [], FormalSource.from_deployment())


def fix_seed_bundle(record: dict) -> NormalizedBundle | BlockedBundle | RefusedRecord:
    """What Agent Fix makes of a stored record (`open_for_fix`): its
    normalized bundle, the record as saved with its repairable refusals, or
    the unrepairable refusal that keeps Fix out."""
    return open_for_fix(
        record["model_id"], record.get("spec_yaml") or "",
        record.get("new_component_yamls") or [],
        FormalSource.from_deployment())


def why_unopenable(record: dict,
                   seed: "NormalizedBundle | BlockedBundle | RefusedRecord | None" = None) -> str:
    """Why an agent run on this record would have nothing to work on, or ""
    when the record opens.

    Every agent run on a record — a review, a fix, a repair campaign's
    rounds — begins by opening the saved bundle, so "this record will not
    open at all" decides all of them. The bundle layer already carries it as
    a value (`bundle.RefusedRecord`); what it did not have was a reader
    before a run starts. Fix read it and Review did not, so a record with
    retired syntax answered "nothing names a defect in this spec" on one
    button and, on the other, spent one of the hour's agent runs to come
    back with the same refusal from inside the run.

    `seed` is the already-opened bundle, for a caller that has one: opening
    it re-reads every model and component yaml in the deployment, and one
    request can need the answer twice (the work-order panel reads it for the
    order's load errors too)."""
    seed = fix_seed_bundle(record) if seed is None else seed
    if isinstance(seed, RefusedRecord):
        return (f"This saved spec cannot be opened at all ({seed.error}), so "
                "an agent run would have nothing to work on. Generate it "
                "again.")
    return ""


def pending_refusal(record: dict, action: str) -> dict:
    """The answer to `action` on a pending record: its status, and what to
    do instead. Decided on the record's status, never on report text."""
    status = record.get("status")
    if status == GenerationStatus.BLOCKED_BY_ENGINE:
        why = ("its spec is complete and only waits on the analysis engine. "
               "Re-check it when the engine changes.")
    else:
        why = "a re-check found errors in it. Run Agent Fix on them first."
    return {"status": status, "message": f"{action} is not available: {why}"}


def repair_offer(record: dict, *, seed=None) -> dict:
    """What repairing this record means right now:

        {"kind": "campaign" | "fix" | "", "why": "..."}

    `campaign` — fix and re-verify in rounds until nothing names a defect
    (`launch_repair`). `fix` — one fix run, no campaign: a `needs_repair`
    record's fix is promoted onto the working candidate, which may be a
    DIFFERENT record, so "repair this record until nothing names a defect in
    it" is not a question about one record. `""` — neither, and `why` says
    what to do instead.

    Two facts, one answer: the record's status, and whether the saved
    bundle opens at all (`why_unopenable`, which Review asks too).

    One answer, three readers: the launcher refuses on it, the account page
    labels its button from it, and a campaign's every round asks it again
    (a record can go pending or be deleted mid-campaign). Before this
    existed, the launcher refused pending records and the page offered the
    campaign anyway — so the only repair a `needs_repair` record could have
    was a button that answered "run Agent Fix on them first"."""
    status = record.get("status")
    if status == GenerationStatus.BLOCKED_BY_ENGINE:
        return {"kind": "", "why": (
            "This spec is complete and only waits on the analysis engine. "
            "Re-check it when the engine changes.")}
    shut = why_unopenable(record, seed)
    if shut:
        return {"kind": "", "why": shut}
    if status == GenerationStatus.NEEDS_REPAIR:
        return {"kind": "fix", "why": (
            "A re-check found errors in this spec. One fix run repairs "
            "them, and the re-check decides whether the result is kept — "
            "so there is nothing for a repeating repair to verify here.")}
    return {"kind": "campaign", "why": ""}


def offer_refusal(record: dict, why: str, action: str) -> dict:
    """The answer to `action` on a record it cannot run on — the one
    sentence, written once, around whatever `why` says.

    `repair_offer` is already the only rule; this is the only WORDING of a
    refusal under it. It was written out at each of the four places that
    refuse (two launchers and two routes), and the `status` field had
    already drifted between them: two said `not_repairable` when a record
    had no status and two said `None`, which the page reads.

    It takes the sentence rather than an offer, because not every refusal
    comes from an offer: Review refuses a record that will not open at all
    (`why_unopenable`), and passing an offer-shaped dict with an empty
    `kind` just to reach this wording would be a fake offer for the next
    reader to find."""
    return {"status": record.get("status") or "not_repairable",
            "message": f"{action} is not available: {why}"}


def no_work_order(order: WorkOrder) -> dict:
    """The answer to Agent Fix on a record nothing names a defect in: no
    re-check error, no NO_PASS review, no unresolved change request on its
    PR, and no instruction from its author. Fixing would then mean letting
    an agent rewrite a spec on its own initiative.

    An order that is empty because one of its producers could not be read
    (`work_order.WorkOrder.unread`) is a different answer, and says so: the
    person is told to try again, not told their spec is clean."""
    # Required, with no default, for the reason `work_order.Producers` has
    # none: a caller that forgot it would silently get "nothing names a
    # defect in this spec" — the exact sentence this wave exists to stop
    # being said about a producer nobody could read.
    if order.unread:
        return {"status": "work_order_unread", "message": (
            " ".join(order.unread) + " Nothing else names a defect, so "
            "there is nothing to repair yet.")}
    return {"status": "no_work_order", "message": (
        "Nothing names a defect in this spec yet. Run a review, or say what "
        "you want changed.")}


def review_run(record: dict, *, reviewer_id: str, reviewer_role: str,
               agent_cli=None, agent_env=None, run_key: str,
               on_pass: Optional[Callable[[dict, dict], None]]):
    """ONE review of a record: prepare it, stream it, return what it reached.

    Yields normalized events and returns `(the run finished, the verdict)`.
    Two facts, because a caller does two different things about them: a
    review that RAN and reached no verdict leaves a spec nobody has
    confirmed (a repair campaign stops and says so), while a review that
    did not run at all — a prep that refused the record, an unavailable
    forward source, a crash — is a failure, and what failed is in the
    events. Folding them into the verdict alone ("error") told a person to
    "run a review" when the review had just crashed.

    The run slot for `run_key` must already be held (`run_claim.take_claim`); this releases
    it on the paths that end before `stream_review`, which releases it on
    every other path. Both ways of starting a review go through here — the
    Review button (`launch_review`, one job per click) and a repair campaign
    (`launch_repair`, several rounds in one job) — so "what one review run
    does" has a single implementation and the campaign cannot drift from the
    button.

    `on_pass` is called with the stored review row AND the record this run
    judged, once a PASS is recorded — the service route starts the record's
    admission there. It never changes the verdict: the review row is already
    written. It has no default: `None` means "a PASS starts nothing in this
    deployment", which is a thing a caller must say rather than something a
    forgotten argument decides for it.

    The record is passed because the caller's copy may be older: a repair
    campaign's round reviews what its fix just stored, and an admission run
    against the text the campaign STARTED from would measure a spec that no
    longer exists — then sit on the review row of the one that does.
    """
    model_id = record["model_id"]
    record_id = record["id"]
    spec_yaml = record.get("spec_yaml") or ""
    comps = record.get("new_component_yamls") or []
    yield {"type": "log", "text": "Preparing review..."}
    try:
        bundle = record_bundle(model_id, spec_yaml, comps)
        prep_result = _sw.prepare_review(
            model_id, record_id=record_id, reviewer_id=reviewer_id,
            bundle=bundle)
    except (SpecBundleError, SpecLoadError) as exc:
        # The record cannot be reviewed as it stands. No review row is
        # written: a load refusal is a fact about the saved text under
        # this checkout, not a reviewer's verdict, and it would read as
        # the record's latest review. `fixable` tells the account page
        # to offer Agent Fix, which opens the record on the refusals.
        _sw.release(run_key)
        failure = normalize_error_payload(exc, model_id=model_id)
        yield {"type": "done", "success": False,
               "message": failure["message"],
               "error_kind": failure["error_kind"],
               "errors": failure["errors"],
               "fixable": failure["fixable"]}
        return False, "error"
    except _sw.ForwardSourceUnavailable as exc:
        _sw.release(run_key)
        yield exc.done_event()
        return False, "error"
    except Exception as e:
        # prep failed before stream_review's release path — free the slot.
        _sw.release(run_key)
        yield {"type": "done", "success": False,
               "message": f"Review prep failed: {e}"}
        return False, "error"
    prep_result["reviewer_id"] = reviewer_id
    prep_result["reviewer_role"] = reviewer_role
    prep_result["record_id"] = record_id
    # What this review judges: the record's files and the snapshot config
    # its validate reads. Open PR checks a PASS against the same hash.
    prep_result["bundle_fingerprint"] = review_fingerprint(
        spec_yaml, comps,
        (prep_result.get("snapshot_data") or {}).get("config"))
    if agent_cli:
        prep_result["agent_cli"] = agent_cli
    if agent_env:
        prep_result["agent_env"] = agent_env
    for frame in _sw.stream_review(model_id, prep_result, run_key=run_key):
        evt = _sw.frame_event(frame)
        if evt is not None:
            yield evt
    row = prep_result.get("review_row") or {}
    if on_pass is not None and row.get("verdict") == "pass" and row.get("id"):
        on_pass(row, record)
    # The stream ended on its own terms, whatever verdict it reached.
    return True, str(row.get("verdict") or "error")


def launch_review(record: dict, *, reviewer_id: str, reviewer_role: str = "user",
                  agent_cli=None, agent_env=None,
                  allowance: Optional[Allowance],
                  on_pass: Optional[Callable[[dict, dict], None]]) -> dict:
    """Start an async agent review of a generation record — one job per
    click. Returns {status, run_key}. The run itself is `review_run`, which
    a repair campaign drives too. `allowance` is the actor's own allowance
    of agent runs, spent where a run starts (`run_claim.take_claim`) — one rule for every
    way of starting one, and no default for the reason given there."""
    run_key = review_run_key(reviewer_id, record["id"])
    if record.get("status") in PENDING:
        return pending_refusal(record, "Review")
    shut = why_unopenable(record)
    if shut:
        # Before the key and before the allowance: the run would open this
        # same bundle and fail in its prep, having charged the person a run
        # for a sentence that was knowable here.
        return offer_refusal(record, shut, "Review")

    held, refused = take_claim(
        run_key, kind=RecordJob.REVIEW.value, allowance=allowance,
        running=RecordJob.REVIEW.already_running(),
        busy=RecordJob.REVIEW.server_busy())
    if refused:
        return refused

    def _run_fn():
        yield from review_run(
            record, reviewer_id=reviewer_id, reviewer_role=reviewer_role,
            agent_cli=agent_cli, agent_env=agent_env, run_key=run_key,
            on_pass=on_pass)

    return held.launch(_run_fn, model_id=record["model_id"],
                       user_id=reviewer_id, agent_cli=agent_cli,
                       agent_env=agent_env)


def fix_run(record: dict, *, fixer_id: str, fixer_role: str,
            order: WorkOrder, agent_cli=None, agent_env=None, run_key: str):
    """ONE fix of a record: seed the saved bundle, prepare the prompt from
    `order`, stream the agent, write the fixed bundle back. Yields normalized
    events; returns `(succeeded, answers)` — whether the run reached a
    successful `done`, and what it said it did with each item it was given
    (`work_order.Answers`, read from the run's own prose against the order
    the prompt showed).

    Both ways of starting a fix go through here — the Agent Fix button
    (`launch_fix`, one job per click) and a repair campaign
    (`launch_repair`) — so what one fix run does has a single
    implementation. The run slot for `run_key` must already
    be held; this releases it on the paths that end before `stream_fix`,
    which releases it on every other path.

    A record a repairable refusal stops is seeded as it was saved, and those
    refusals join the order ahead of everything else (`fix_seed_bundle` →
    `prepare_fix`)."""
    model_id = record["model_id"]
    record_id = record["id"]
    # A user may only overwrite their OWN record; scope the write-back to
    # them. An admin may fix any record, so the write-back is unscoped.
    owner_scope = fixer_id if fixer_role == "user" else None
    yield {"type": "log", "text": "Preparing fix..."}
    try:
        bundle = fix_seed_bundle(record)
        if isinstance(bundle, RefusedRecord):
            raise bundle.error
        if isinstance(bundle, BlockedBundle):
            yield {"type": "log", "text": (
                "The saved spec does not load; fixing it as saved, with "
                f"{len(bundle.errors)} refusal(s) as the work order.")}
        prep_result = _sw.prepare_fix(
            model_id, record_id=record_id, fixer_id=fixer_id,
            bundle=bundle, order=order)
        # What this record OFFERS is the record's own fact
        # (`offers_component`, migration 0029), carried as the same
        # descriptor a describe turn carries, so the keep-gate inside the
        # verdict reads one producer on every path into it
        # (`worker._offers_component`). Today the service doors refuse a fix
        # on a module record at all (`routes/spec.module_refusal_why`);
        # reading the row instead of assuming that refusal is what keeps the
        # gate right if it is lifted. Read in here, where a row too old to
        # answer its own column still releases the run key.
        prep_result["target"] = DescribeTarget(
            component=record["offers_component"])
    except (SpecBundleError, SpecLoadError) as exc:
        _sw.release(run_key)
        failure = normalize_error_payload(exc, model_id=model_id)
        yield {"type": "done", "success": False,
               "message": failure["message"],
               "error_kind": failure["error_kind"],
               "errors": failure["errors"],
               "fixable": failure["fixable"]}
        return False, Answers()
    except _sw.ForwardSourceUnavailable as exc:
        _sw.release(run_key)
        yield exc.done_event()
        return False, Answers()
    except Exception as e:
        _sw.release(run_key)
        yield {"type": "done", "success": False,
               "message": f"Fix prep failed: {e}"}
        return False, Answers()
    prep_result["record_id"] = record_id
    # A pending record's fix lands through the pending promotion,
    # conditioned on the record as it was read here.
    prep_result["record_status"] = record.get("status")
    prep_result["record_revision"] = record.get("revision")
    prep_result["fixer_id"] = fixer_id
    prep_result["owner_scope"] = owner_scope
    if agent_cli:
        prep_result["agent_cli"] = agent_cli
    if agent_env:
        prep_result["agent_env"] = agent_env
    succeeded = False
    for frame in _sw.stream_fix(model_id, prep_result, run_key=run_key):
        evt = _sw.frame_event(frame)
        if evt is None:
            continue
        if evt.get("type") == "done":
            succeeded = bool(evt.get("success"))
        yield evt
    answers = prep_result.get("answers") or Answers()
    if answers:
        # What the run did with each item, for the page and for the next
        # round of a campaign. An event rather than a line in the log: a
        # declined claim is an answer to a person, and the page shows it
        # next to what they asked for.
        # One shape for "what a run answered", the same one a campaign's
        # rounds report (`campaign.Round.event`): a reader that had to try
        # two field names would read an ORDER (`work_order` rows are
        # `items` too) as an answer the day somebody published one.
        yield {"type": "answers", "answers": answers.summary()}
    return succeeded, answers


def launch_fix(record: dict, *, fixer_id: str, fixer_role: str = "user",
               order: WorkOrder, allowance: Optional[Allowance],
               seed=None, agent_cli=None, agent_env=None) -> dict:
    """Start an async agent FIX of a generation record — one job per click:
    the agent repairs what `order` names (`work_order.WorkOrder` — a
    re-check's errors, a NO_PASS review's findings, the PR's unresolved
    change requests, the author's own note), editing only this record's own
    draft, then the fixed bundle is written back to the record.

    An empty order is refused: Agent Fix repairs named defects and never
    free-runs over a spec nobody complained about. The order has no default
    here for the same reason. Which producers there are is `work_order`'s to
    answer — a caller resolves them all through `work_order.Producers`, and
    this only insists the result is not empty. The refusals of the bundle
    this run seeds are added inside (`prepare_fix`), which re-checks the
    same invariant once they are in.

    One run, no re-verification: whether the fix took is a review's answer,
    and chaining the two is `launch_repair`'s job, not this one's.
    `allowance` is the actor's own, spent where the run starts
    (`run_claim.take_claim`)."""
    run_key = fix_run_key(fixer_id, record["id"])
    # `seed` is this record's bundle if the caller already opened it:
    # opening one re-reads the deployment's spec tree, and the route that
    # resolved the work order has it open already.
    offer = repair_offer(record, seed=seed)
    if offer["kind"] == "":
        # Which records a repair can run on at all is one answer
        # (`repair_offer`): a `needs_repair` record's offer is "fix", which
        # is this run, and an engine-blocked one's is nothing.
        return offer_refusal(record, offer["why"], "Agent Fix")
    if not order:
        return no_work_order(order)

    held, refused = take_claim(
        run_key, kind=RecordJob.FIX.value, allowance=allowance,
        running=RecordJob.FIX.already_running(),
        busy=RecordJob.FIX.server_busy())
    if refused:
        return refused

    def _run_fn():
        yield from fix_run(
            record, fixer_id=fixer_id, fixer_role=fixer_role, order=order,
            agent_cli=agent_cli, agent_env=agent_env, run_key=run_key)

    return held.launch(_run_fn, model_id=record["model_id"],
                       user_id=fixer_id, agent_cli=agent_cli,
                       agent_env=agent_env)


def launch_repair(record: dict, *, actor_id: str, actor_role: str = "user",
                  standing: Callable[[frozenset], _campaign.Standing],
                  allowance: Optional[Allowance],
                  on_pass: Optional[Callable[[dict, dict], None]],
                  rounds: Optional[int] = None, seed=None,
                  agent_cli=None, agent_env=None) -> dict:
    """Start a repair CAMPAIGN on a record: fix what its work order names,
    re-verify with a review, and go again while that is still making
    progress (`campaign.run` — the loop, and the only place it is written
    down). Returns {status, run_key}; the campaign's events stream under its
    own key — one `round` event per round as it happens, and a `done` that
    says how it ended.

    `standing` re-reads the record and resolves its work order minus what
    earlier rounds settled; the caller owns it because the producers of a
    work order are the caller's (`work_order.Producers` — the service route
    reads the record and the PR, a local driver reads its own store).
    `allowance` is the actor's own allowance of agent runs — the same
    argument the single-click launchers take, spent in the same place
    (`run_claim.take_claim`, once a run's key is held), ONE run per run a round
    starts. A
    run that cannot be started costs nothing, and a budget question asked
    above the loop would charge for the rounds the loop then decides not to
    run (a stalled campaign, a spent round budget). `on_pass` is what a PASS means in this deployment — the same
    callback the Review button's own launcher takes, so a campaign's review
    starts the record's admission exactly as a clicked one does, on the
    record that round reviewed rather than on the text the campaign began
    with.

    The campaign holds one slot of its own; each round takes the fix and
    review slots as it goes, so this actor's own single-click fix or review
    on this record is refused as already running rather than racing the
    campaign. Those keys are per actor and per record (`RecordJob.run_key`),
    which is as far as the protection goes: a generate or refine of the same
    model under its own key still writes the record, and whoever writes last
    wins (`records.update_spec`).

    Which records a campaign can run on at all is `repair_offer` — the one
    answer the launcher, the account page and every round read.
    """
    record_id = record["id"]
    model_id = record["model_id"]
    run_key = RecordJob.REPAIR.run_key(actor_id, record_id)
    offer = repair_offer(record, seed=seed)
    if offer["kind"] != "campaign":
        return offer_refusal(record, offer["why"], "Repair")

    # Read before the key is taken, because it can refuse: a misspelled
    # `HA_SPEC_CAMPAIGN_ROUNDS` raises on purpose (`limits`), and raising
    # with the record's key in hand would leave it held for the hours a
    # campaign's lease allows, with nobody to give it back.
    budget = max_campaign_rounds() if rounds is None else rounds

    # Reservation only: the campaign runs no agent itself, its rounds do —
    # so it spends nothing here, and says so.
    held, refused = take_claim(
        run_key, kind=RecordJob.REPAIR.value, agent=False, allowance=None,
        running=RecordJob.REPAIR.already_running(),
        busy=RecordJob.REPAIR.server_busy())
    if refused:
        return refused

    def _as_step(run, phase: str, outcome: dict):
        """One round's run, as a STEP of the campaign: its `done` event
        becomes a `step` event and only the campaign's own `done` is the
        job's. Otherwise the first round's done would read as the job's
        verdict (`start_job` keeps the last one, the page the first), and a
        campaign would report round 1's answer as its own."""
        try:
            while True:
                evt = next(run)
                if evt.get("type") == "done":
                    # The round's own verdict: the campaign's `done` is its
                    # own, and this is what the round's durability row keeps.
                    outcome["success"] = evt.get("success")
                    outcome["message"] = evt.get("message") or ""
                    # The fields a person (and the account page) reads to
                    # know WHAT failed, not just that something did.
                    outcome["error_kind"] = evt.get("error_kind")
                    outcome["engine_gaps"] = evt.get("engine_gaps")
                    evt = {**evt, "type": "step", "phase": phase}
                yield evt
        except StopIteration as end:
            return end.value
        finally:
            # The inner run holds this round's key and durability row, and
            # releases them in its own `finally`. This loop drives it by
            # hand (it rewrites the run's `done` into a `step`), so when the
            # campaign itself is closed — the client went away — nothing
            # else would close the run: CPython would, when this frame is
            # collected, which is a fact about the interpreter rather than
            # about this code.
            run.close()

    def alive() -> bool:
        """Whether this campaign still holds the record — the one question
        asked both above each round and at the moment a run is started
        (`run_claim.take_claim`'s `wanted`), so a stop that lands in between is not
        answered by starting a run the person asked to stop."""
        return _sw.owns(run_key)

    def _round_slot(key: str, job: "RecordJob"):
        """What one of a round's runs needs before it starts — its key and
        one run of the actor's allowance, both through the one place that
        takes them (`run_claim.take_claim`). Returns
        `(the claim, None, "")` when the run may go ahead, and
        `(None, how the campaign ends, in whose words)` when it may not.

        The claim comes back rather than being dropped: it is what the run
        is handed to (`Claim.run_here`), so a round that dies before its
        run takes a step still costs nothing. The endings:

        * `TAKEN` — another run of this record already holds the key this
          one needs (a stale tab's own fix, say, which this campaign must
          not race): nothing is wrong with the spec, and what the person
          does about it is wait for their other run,
        * `NO_ROOM` — the VM is at its cap: also nothing wrong with the
          spec, but what they do about it is come back shortly. (Reported
          as FAILED, either of these told them to go looking for a defect
          that is not there.)
        * `NO_ALLOWANCE` — this hour's runs are used up,
        * `STOPPED` — the person stopped the repair while this run was being
          started.
        """
        def wanted() -> str:
            # The campaign's own words about its own stop: the claim asks,
            # the asker says what it means.
            return "" if alive() else (
                f"The repair was stopped, so the {job.noun} did not start.")

        held, refused = take_claim(
            key, kind=job.value, wanted=wanted, allowance=allowance,
            running=f"Another {job.noun} is already running on this record, "
                    "so this repair stops here.",
            busy=f"The server has no room to run the {job.noun} for this "
                 "round.")
        if refused is None:
            return held, None, ""
        # Every refusal is already in the words of whoever wrote it — this
        # campaign's own for a stop and for a key another run holds, the
        # counter's for the allowance — so there is nothing to re-word here.
        ran = {"stopped": _campaign.Ran.STOPPED,
               "quota_exceeded": _campaign.Ran.NO_ALLOWANCE,
               "already_running": _campaign.Ran.TAKEN,
               "overloaded": _campaign.Ran.NO_ROOM}[refused["status"]]
        return None, ran, refused["message"]

    def _round(key: str, kind: str, run, phase: str):
        """One round's run, under its own durability row and reported as a
        step of the campaign (`runtime.nested_run_row`, `_as_step`).

        The outcome dict is this run's own: a run that ends without a `done`
        event (it raised, or its stream was cut) must write nothing onto its
        row rather than the previous run's verdict — the review's row
        carrying the fix's "success" is exactly the kind of answer nobody
        could tell was wrong.

        Returns `(what this run said as it ended, its result)`: the campaign
        reports the stop, so the words of the run that stopped it travel back
        WITH its outcome instead of being read off the shared stream — its
        message AND whatever cause that run published as it ended
        (`campaign.Said`)."""
        outcome: dict = {}
        with _sw.nested_run_row(key, model_id=model_id, user_id=actor_id,
                                kind=kind, outcome=outcome):
            result = yield from _as_step(run, phase, outcome)
        return _campaign.Said(str(outcome.get("message") or ""),
                              str(outcome.get("error_kind") or "")), result

    def _one_fix(standing: _campaign.Standing):
        key = fix_run_key(actor_id, record_id)
        held, ran, why = _round_slot(key, RecordJob.FIX)
        if ran is not None:
            yield {"type": "log", "text": why}
            return ran, _campaign.Said(why), Answers()
        said, (ok, answers) = yield from held.run_here(_round(
            key, RecordJob.FIX.value, fix_run(
                standing.record, fixer_id=actor_id, fixer_role=actor_role,
                order=standing.order, agent_cli=agent_cli,
                agent_env=agent_env, run_key=key), "fix"))
        ran = _campaign.Ran.DONE if ok else _campaign.Ran.FAILED
        return ran, said, answers

    def _one_review(standing: _campaign.Standing):
        key = review_run_key(actor_id, record_id)
        held, ran, why = _round_slot(key, RecordJob.REVIEW)
        if ran is not None:
            yield {"type": "log", "text": why}
            return ran, _campaign.Said(why), "error"
        said, (ok, verdict) = yield from held.run_here(_round(
            key, RecordJob.REVIEW.value, review_run(
                standing.record, reviewer_id=actor_id,
                reviewer_role=actor_role, agent_cli=agent_cli,
                agent_env=agent_env, run_key=key, on_pass=on_pass), "review"))
        ran = _campaign.Ran.DONE if ok else _campaign.Ran.FAILED
        return ran, said, verdict

    def _run_fn():
        steps = _campaign.Steps(
            standing=standing, fix=_one_fix, review=_one_review, alive=alive)
        try:
            campaign = yield from _campaign.run(steps, rounds=budget)
            # No summary event: every fact about how it ended already left
            # here once — each round as it happened (`Round.event`), and
            # the ending on the `done` below. A second copy of the same
            # answer that nothing reads is a second answer waiting to
            # disagree with the first.
            # A campaign has three endings, not two, and the row a person
            # opens later is where they read it from (events are the live
            # log — a poller that missed a page, or a reload, sees none of
            # them). True: the spec came out repaired. False: the campaign
            # broke. None: it ran and something is still outstanding —
            # nothing confirmed the spec, the rounds ran out, somebody is
            # waiting for a reply. Folded into a bool, the third ending had
            # to borrow one of the other two: "repaired" painted every
            # ending but one red, and "did not break" painted "nothing
            # confirms this spec" green.
            yield {"type": "done",
                   "success": (True if campaign.repaired else
                               False if campaign.stop.broke else None),
                   # `Campaign.message` is the stop's sentence plus the cause
                   # the campaign itself read (the refusal, the producer that
                   # could not be read, what the failing run said) — joined
                   # there and nowhere else.
                   "message": campaign.message, "stop": campaign.stop.key,
                   # Why the run that ended this campaign could not do its
                   # work: the same field, with the same vocabulary, that
                   # every single run already ends on, so a repair gets the
                   # badge its own last round got.
                   **({"error_kind": campaign.error_kind}
                      if campaign.error_kind else {})}
        finally:
            _sw.release(run_key)

    # The campaign itself spends nothing — its rounds do (`_round_slot`).
    return held.launch(_run_fn, model_id=model_id, user_id=actor_id,
                       agent_cli=agent_cli, agent_env=agent_env)


__all__ = [
    "RecordJob",
    "fix_run",
    "fix_run_key",
    "fix_seed_bundle",
    "launch_fix",
    "launch_repair",
    "launch_review",
    "no_work_order",
    "offer_refusal",
    "pending_refusal",
    "record_bundle",
    "repair_offer",
    "review_run",
    "review_run_key",
    "why_unopenable",
]
