"""Service-layer spec-generation route (Phase 1 of multi-user spec-gen).

  POST /api/spec/generate  — kick off an attributed spec run for a signed-in
                             user. Returns {status:"started"}; the browser
                             then polls GET /api/spec/status, which derives
                             the private run key from the caller's JWT.

Why a separate route from the core `POST /generate-spec`
(`backend/api/routes/spec.py`): the core route is anonymous and carries no
user identity, and the core↔service split (tests/meta/test_service_layout.py)
forbids the core importing auth. This route lives in the service layer, gates
on the caller's JWT, and threads their id (`sub`) into the run so the
post-success hook can attribute a `spec_generations` record to them.

Gate: any signed-in user, but a non-admin must bring their own key (BYOK) —
they can't spend the host's tokens. Untrusted runs are hardened: the agent
gets a scrubbed env (no server secrets), drops to an unprivileged OS user in
the container (HA_AGENT_USER), and each user is capped to a per-hour quota.
Full microVM isolation is deliberately not used (see the plan); these
process-level controls turn "trivial total breach" into "bounded abuse."

Progress polling uses the service `/api/spec/status` route. The raw core
`/spec-status` route remains available to local self-hosts and administrators,
but regular service users never supply or read opaque run keys directly.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend import spec_worker, supabase_env
from backend.arch.loader import SpecLoadError, get_default_loader
from backend.api import _spec_preflight as preflight
from backend.api._app import app
from backend.api.offload import offload_response
from backend.api._models import AnalyzeRequest, RefineSpecRequest, StopSpecRequest
from backend.service import auth as _auth
from backend.service import agent_credentials as _creds
from backend.service import admission as _adm
from backend.service import spec_generation_reviews as _reviews
from backend.service.record_recheck import RecordRecheck
from backend.service.spec_pr import DryRunAdmission, SpecPRJob
from backend.spec_worker.bundle import SpecBundleError, normalize_error_payload
from backend.spec_worker.describe_target import A_MODEL, DescribeTarget
from backend.spec_worker import overlay as _overlay
from backend.spec_worker import records as _records
from backend.spec_worker import record_jobs
from backend.spec_worker import run_claim
# The record jobs' shared orchestration, re-exported under the names the
# account / admin routes and their tests already import from here. One
# definition each; the route layer only adds its quota + HTTP translation.
from backend.spec_worker.record_jobs import (  # noqa: F401 — re-export
    RecordJob,
    fix_run_key,
    fix_seed_bundle,
    no_work_order,
    offer_refusal,
    pending_refusal,
    record_bundle as _normalize_record_bundle,
    review_run_key,
)
from backend.spec_worker.work_order import WorkOrder
from backend.spec_worker.outcome import (
    PENDING,
    GenerationStatus,
    RunErrorKind,
    vocabulary,
)
from backend.arch.validate._analysable import (
    ENGINE_KIND,
    SPEC_KIND,
    Refusal,
    refusal_finding,
)
from backend.fingerprint import engine_version


# Per-user generation quota: an in-memory sliding window of start times,
# capping how many runs a single user can kick off per hour. Bounds the
# abuse surface (a user can't enqueue 100 junk models); the per-VM semaphore
# already caps *concurrency*. Set SPEC_GEN_HOURLY_QUOTA=0 to disable.
_QUOTA_MAX = int(os.environ.get("SPEC_GEN_HOURLY_QUOTA", "10") or "10")
_QUOTA_WINDOW = 3600.0
#: What one of a repair campaign's rounds costs: a fix, and the review that
#: checks whether the fix took (`campaign.run`). The check before a campaign
#: starts asks for this many, so it does not start one it cannot finish a
#: single round of.
_ROUND_RUNS = 2
_quota_lock = threading.Lock()
_quota_hits: dict[str, deque] = {}


def _no_runs_left(need: int = 1) -> str:
    """The one sentence this deployment says when a caller's hourly agent
    runs will not cover what they asked for.

    One counter counts them all — generate, refine, describe, review, fix,
    and every run a repair's rounds start (`_quota_ok`) — so the sentence
    names the allowance and not the action that was asked for: there is no
    per-action limit to report, and "Review limit reached" was a limit that
    does not exist (the hour may have gone on generates). The number comes
    from here because this is the layer that counts, which is also why core
    does not write this sentence (`run_claim.Allowance`).

    `need` is how many runs the thing being asked for costs — a repair's
    round is a fix AND the review that checks it. "Used up" is false when
    one run is left and two are needed, and it sends the person away from a
    Review they could still start."""
    if need > 1:
        return (f"This hour's agent runs will not cover a repair: it needs "
                f"{need} and there are fewer than that left "
                f"({_QUOTA_MAX}/hour). Try again later.")
    return (f"This hour's agent runs are used up ({_QUOTA_MAX}/hour). "
            "Try again later.")


def _quota_room(user_id: str, runs: int = 1) -> bool:
    """True if the user has room for `runs` more agent runs this hour.
    Records nothing — the early check before any lock or HF work; `_quota_ok`
    is what spends. `runs` is the same unit it spends, so a caller that will
    need two does not pass a check for one and stop on the budget a moment
    later."""
    if _QUOTA_MAX <= 0:
        return True
    cutoff = time.time() - _QUOTA_WINDOW
    with _quota_lock:
        spent = sum(1 for t in _quota_hits.get(user_id, ()) if t >= cutoff)
    return spent + runs <= _QUOTA_MAX


def _quota_ok(user_id: str, runs: int = 1) -> bool:
    """True if the user has room for `runs` more agent runs this hour;
    records them if so, and nothing if not.

    The unit is ONE AGENT RUN, not one click: a repair campaign spends one
    per run a round starts (a fix and the review that checks it), so the
    same four runs cost the same whether they were four clicks or two
    rounds. A spend for a run that then could not start is given back
    (`_quota_refund`), which is the caller's job because only the caller
    knows whether its run started. Every agent run on a RECORD is paid for
    in one place — `run_claim.take_claim`, which takes the run's key and spends
    one run with it (`_allowance` below is how a route hands it those two
    halves), so a run that cannot start is never charged. A generate, a
    refine and a describe are keyed by model rather than by record and go
    through the same claim (`preflight.claim`), so there is one
    implementation of "the lock first, then the spend" rather than one per
    key shape. The one give-back is for the case where the run is already
    theirs and it still does not start — preparing the overlay, or
    `start_job` itself (`run_claim.Claim.give_back`)."""
    if _QUOTA_MAX <= 0:
        return True
    now = time.time()
    cutoff = now - _QUOTA_WINDOW
    with _quota_lock:
        dq = _quota_hits.setdefault(user_id, deque())
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) + runs > _QUOTA_MAX:
            return False
        dq.extend([now] * runs)
        return True


def _quota_refund(user_id: str) -> None:
    """Give back the start `_quota_ok` just recorded (the run did not start)."""
    with _quota_lock:
        dq = _quota_hits.get(user_id)
        if dq:
            dq.pop()


def _peruser_active() -> bool:
    """Per-user private spec-gen is active when explicitly enabled via
    `HA_PERUSER_SPECGEN`, or — BY DEFAULT — on any MULTI-USER deployment (auth
    configured). Self-host / single-user (no auth) uses the reserved
    `__anonymous__` overlay owner (kind-isolated leaves, then land to
    shared tree / cached_specs). Explicit 0/1 wins.

    Computed per-request (not a global env mutation) so it can't leak across
    processes/tests; generate/refine always get a `target_root`, and this
    policy only chooses the overlay owner (user vs `__anonymous__`)."""
    v = os.environ.get("HA_PERUSER_SPECGEN", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return supabase_env.jwt_verification_available()


class GenerateSpecRequest(BaseModel):
    model_id: str
    # Continue the draft an earlier failed generation left, instead of
    # starting over (`spec_worker.prepare_resume`).
    resume: bool = False
    # Start over even though an unfinished run kept a draft; without it such
    # a request is refused with 409 `draft_kept`.
    discard_draft: bool = False


def _bundle_failure(exc: BaseException, *, model_id: str) -> dict:
    """Shared adapter: SpecBundleError → spec_bundle_incomplete, SpecLoadError → spec_invalid."""
    return normalize_error_payload(exc, model_id=model_id)


def _run_stamp(user_id: str, agent_cli=None, agent_env=None) -> dict:
    """What a service run adds to `prep_result`: the requesting user (so the
    post-success hook writes an attributed `spec_generations` record) and, for
    a BYOK run, the chosen agent and its decrypted credential env (both absent
    → the host's configured agent and allowlisted auth)."""
    stamp = {"user_id": user_id}
    if agent_cli:
        stamp["agent_cli"] = agent_cli
    if agent_env:
        stamp["agent_env"] = agent_env
    return stamp


def _preflight(user_id: str, is_admin: bool, verb: str) -> tuple[dict | None, dict | None]:
    """The checks a signed-in generate/refine makes before any lock or HF
    work: `(resolved credentials, None)` to go on, `(None, refusal)` to stop.

    The core route's agent-CLI check, then the BYOK gate: resolve the
    caller's own agent + credential env, with the model the credential pins
    for this run (`verb` is its task key: generate / refine). A non-admin with no stored key is
    rejected — the run spends the user's key, not the host's. An admin with
    no stored key may run with the selected host agent's allowlisted
    credentials (resolved None) when the host has them; a stored key that
    cannot be decrypted is refused for everyone. Last, the per-user
    hourly quota (admins exempt), checked without recording a start."""
    refused = preflight.agent_cli_refusal()
    if refused:
        return None, refused
    try:
        resolved = _creds.resolve_env(user_id, task=verb)
    except _creds.CredentialDecryptError:
        # Stored but undecryptable: the truth (re-enter), not the misleading
        # "add a key" — and never the host's credentials instead, admin or
        # not: the caller chose their own key.
        return None, {
            "success": False, "status": "credential_undecryptable",
            "message": "Your saved agent API key could not be decrypted — please re-enter it in account settings.",
        }
    except _creds.CredentialRefusal as exc:
        # None of the caller's keys can be chosen, or they could not be
        # read: never the host's instead.
        return None, exc.refusal(verb)
    if resolved is None and not is_admin:
        return None, {
            "success": False, "status": "no_credentials",
            "message": f"Add your own agent API key in account settings to {verb} specs.",
        }
    if resolved is None:
        refused = preflight.host_credentials_refusal()
        if refused:
            return None, refused
    if not is_admin and not _quota_room(user_id):
        return None, {
            "success": False, "status": "quota_exceeded",
            "message": _no_runs_left(),
        }
    return resolved, None


@app.post("/api/spec/generate")
def service_generate_spec(
    req: GenerateSpecRequest,
    user: dict = Depends(_auth.require_user),
):
    """Trigger an attributed spec-gen run for a not-in-library model.

    Open to any signed-in user, but a non-admin MUST bring their own key
    (BYOK) — they can't spend the host's tokens. The user's key is injected
    into a SCRUBBED subprocess env (AgentBackend._merge_env), so a run against
    a malicious HF repo can't exfiltrate server secrets. Admins may fall back
    to the host's own agent credentials when they haven't configured a key.

    Same pre-flight as the core route (agent-CLI present, spec not already
    known), then acquire the per-model lock and start the background job. The
    POST returns immediately; the browser polls GET /api/spec/status?model_id=...
    """
    user_id = user.get("sub")
    is_admin = _auth.is_admin(user_id)

    resolved, refused = _preflight(user_id, is_admin, "generate")
    if refused:
        return refused

    # Already-supported model → nothing to generate. The core route's
    # HF config lookup + SpecLoader.match short-circuit.
    config, refused = preflight.probe_repo(req.model_id)
    if refused:
        return refused
    cached = preflight.known_spec(req.model_id, config=config)
    if cached:
        return cached

    byok_cli = resolved["agent_cli"] if resolved else None
    byok_env = resolved["env"] if resolved else None

    # Per-user isolation (opt-in via HA_PERUSER_SPECGEN). Re-key the run to
    # (user_id, model_id) so users don't block each other, and redirect the
    # agent's writes to a private overlay so the generation stays out of the
    # shared tree + global cached_specs. Off → the same kind-isolated overlay
    # under the reserved `__anonymous__` owner (S4 §2.5), not the shared tree.
    peruser = _peruser_active()
    run_key = preflight.job_run_key(
        req.model_id, kind="generate", user_id=user_id if peruser else "")
    held, refused = preflight.claim(
        run_key, req.model_id, kind="generate",
        allowance=_allowance(user_id, "admin" if is_admin else "user"))
    if refused:
        return refused
    # The overlay is prepared only once this run holds the lock: preparing it
    # clears the leaf's agent home and tmp, which a running agent is using.
    try:
        target_root = _overlay.allocate_run_overlay(
            req.model_id, kind="generate",
            user_id=user_id if peruser else "", resume=req.resume,
            discard_draft=req.discard_draft)
    except _overlay.RunLeafRefusal as exc:
        # Claimed and paid for, and now it is not going to run: the claim
        # goes back whole, key and spend together (`Claim.give_back`).
        held.give_back()
        return JSONResponse(status_code=409, content=exc.refusal())
    except BaseException:
        held.give_back()
        raise

    run_cli = byok_cli or spec_worker.get_agent_cli()
    # A generate from a Hugging Face repo writes that model. The door that
    # asks for a module of one's own is `/api/spec/describe`, which names
    # its own target (`routes/describe`).
    task_prep = lambda: spec_worker.prepare_generate_prompt(
        req.model_id, target=A_MODEL, target_root=target_root)
    run_prep = task_prep
    if req.resume:
        run_prep = lambda: spec_worker.prepare_resume(
            req.model_id, target_root=target_root, agent_cli=run_cli,
            base_prep=task_prep)

    def prep_fn() -> dict:
        # In the job thread, off the request path: the backends this run may
        # fail over to, with credentials resolved as its own were.
        prep = run_prep()
        prep["agent_fallbacks"] = _creds.fallback_envs(
            user_id, run_cli, task="generate", host_allowed=is_admin)
        return prep

    held.launch(
        spec_worker.generation_job(req.model_id, prep_fn, run_key=run_key,
                                   stamp=_run_stamp(user_id, byok_cli, byok_env),
                                   target_root=target_root,
                                   failover=spec_worker.Failover(
                                       req.model_id, target_root=target_root,
                                       task_prep=task_prep if req.resume else None)),
        model_id=req.model_id, user_id=user_id,
        agent_cli=byok_cli, agent_env=byok_env)
    # `run_key` is this user's job key: GET /api/spec/status rebuilds it from
    # the JWT, and the admin-only raw /spec-status accepts it directly.
    return {"status": "started", "model_id": req.model_id, "run_key": run_key}


def _resolved_spec_yaml(model_id: str):
    """Source YAML of the model's currently-resolved (repo/disk/custom) spec.
    Shared with core so generate/refine seed the same overlay identity file."""
    return _overlay.load_seed_spec_yaml(model_id)


@app.post("/api/spec/refine")
def service_refine_spec(
    req: RefineSpecRequest,
    user: dict = Depends(_auth.require_user),
):
    """Refine a signed-in user's OWN generated spec (BYOK), symmetric to
    /api/spec/generate. The user's latest spec_generations spec is seeded into a
    private run overlay so the agent reads + edits THAT (never the shared tree),
    and the refined result harvests back to a new spec_generations row. Refining
    a public/repo spec is intentionally not offered here — global specs change
    only via PR.

    Only reached when the user explicitly clicks Refine: analyze never
    auto-fires this, so a run (which spends the user's tokens) is always opt-in.
    """
    user_id = user.get("sub")
    is_admin = _auth.is_admin(user_id)

    # A private refinement of a library model would be archived the moment it
    # lands: analyze serves the library spec, never it. Refused before any
    # credential or quota check, so the answer names the real reason.
    peruser = _peruser_active()
    if peruser:
        library_spec = library_spec_for(req.model_id)
        if library_spec:
            return superseded_refusal(req.model_id, library_spec, "Refine")

    resolved, refused = _preflight(user_id, is_admin, "refine")
    if refused:
        return refused

    # Isolation mirrors generate's: every refine gets its own kind leaf.
    # Per-user run → private overlay seeded with the user's own generation
    # (else a fork of the resolved repo/disk spec). Per-user-off / self-host
    # → `__anonymous__/refine__*` seeded from the shared/custom spec, never
    # the in-flight generate leaf.
    seed_yaml = None
    seed_comps = None
    seed_bundle = None
    # What the run is working on. A refine of a record is a refine of what
    # that record offers (`DescribeTarget.of_record`): with a module, the
    # prompt says the component is the subject and its host is a probe, and
    # the write-back is judged on still serving it. A refine with no record
    # of the caller's forks the resolved repo/disk spec, which is a model.
    target = A_MODEL
    if peruser:
        from backend.service import spec_generations
        # An outage raises; the app answers it, so a
        # refine never starts on "the caller has no record".
        row = spec_generations.serving_generation(user_id, req.model_id)
        if row:
            # What the record offers is asked of the record, whether or not
            # this run can SEED from it: `serving_generation` also answers
            # with a record that needs repair or was rejected — still the
            # user's spec of that model, just not one to analyse or start
            # from — and such a record offers its module all the same. Read
            # only on the seeding branch, a refine of one dropped the module
            # rule from the prompt, and `invoke_verdict` then skipped the
            # bench that keeps a module honest, while 0029's sticky column
            # went on claiming the record offers it.
            target = DescribeTarget.of_record(row)
        if row and row.get("spec_yaml") and row.get("status") in spec_generations.SERVED:
            seed_yaml, seed_comps = row["spec_yaml"], row.get("new_component_yamls")
        else:
            # No per-user generation — fork the model's currently-resolved (repo
            # or local-disk) spec so the user refines a PRIVATE copy. Covers the
            # common case where the served spec came from disk, not the user's
            # own generation.
            seed_yaml = _resolved_spec_yaml(req.model_id)
        run_key = preflight.job_run_key(
            req.model_id, kind="refine", user_id=user_id)
    else:
        seed_yaml = _resolved_spec_yaml(req.model_id)
        run_key = preflight.job_run_key(req.model_id, kind="refine")
    if not seed_yaml:
        return preflight.no_seed_refusal()

    try:
        seed_bundle = _normalize_record_bundle(
            req.model_id, seed_yaml, seed_comps)
    except (SpecBundleError, SpecLoadError) as exc:
        return _bundle_failure(exc, model_id=req.model_id)

    held, refused = preflight.claim(
        run_key, req.model_id, kind="refine",
        allowance=_allowance(user_id, "admin" if is_admin else "user"))
    if refused:
        return refused
    # Seeding writes the leaf the running agent edits: only with the lock.
    try:
        target_root = _overlay.allocate_run_overlay(
            req.model_id, kind="refine",
            user_id=user_id if peruser else "",
            seed_bundle=seed_bundle)
    except BaseException:
        held.give_back()
        raise

    byok_cli = resolved["agent_cli"] if resolved else None
    byok_env = resolved["env"] if resolved else None
    prep_fn = lambda: spec_worker.prepare_refine_prompt(
        req.model_id, req.spec_storage_bytes, req.hf_storage_bytes,
        req.storage_diff, target=target, target_root=target_root,
        seed_bundle=seed_bundle)
    held.launch(
        spec_worker.generation_job(req.model_id, prep_fn, run_key=run_key,
                                   stamp=_run_stamp(user_id, byok_cli, byok_env),
                                   target_root=target_root),
        model_id=req.model_id, user_id=user_id,
        agent_cli=byok_cli, agent_env=byok_env)
    return {"status": "started", "model_id": req.model_id, "run_key": run_key}


@app.get("/api/spec/status")
def service_spec_status(
    model_id: str,
    cursor: int = 0,
    kind: Literal["generate", "refine"] = "generate",
    user: dict = Depends(_auth.require_user),
):
    """Reattach to a signed-in user's in-flight run after a page reload, when
    the browser no longer holds the `run_key`. Rebuilds the composite key from
    the caller's JWT (peruser mode) or falls back to `model_id`. `kind`
    selects generate vs refine (they no longer share a lock)."""
    user_id = user.get("sub")
    owner = user_id if (_peruser_active() and user_id) else ""
    run_key = preflight.job_run_key(model_id, kind=kind, user_id=owner)
    return preflight.with_resumable(
        spec_worker.job_status(run_key, cursor), model_id, kind, user_id=owner)


@app.post("/api/spec/stop")
def service_stop_spec(
    req: StopSpecRequest,
    user: dict = Depends(_auth.require_user),
):
    """Stop a signed-in user's in-flight run, rebuilding the per-user run_key
    from the JWT (mirrors the core /stop-spec for the anonymous path).
    Review/fix/repair jobs use `record_id`; generate/refine use `model_id`.

    A repair is a campaign, so stopping it means stopping the campaign AND
    whichever run it is in: its rounds run under the fix and review keys,
    and killing only the campaign would leave the live agent running with
    nothing reading it."""
    user_id = user.get("sub")
    if req.kind in ("review", "fix", "repair"):
        if not req.record_id:
            raise HTTPException(status_code=422, detail="record_id required to stop a review or fix")
        keys = {
            "review": [review_run_key(user_id, req.record_id)],
            "fix": [fix_run_key(user_id, req.record_id)],
            "repair": [RecordJob.REPAIR.run_key(user_id, req.record_id),
                       fix_run_key(user_id, req.record_id),
                       review_run_key(user_id, req.record_id)],
        }[req.kind]
        killed = [spec_worker.stop(key) for key in keys]
        return {"success": any(killed),
                "message": "Stopped" if any(killed) else "No running task found"}
    run_key = preflight.job_run_key(
        req.model_id, kind=req.kind,
        user_id=user_id if (_peruser_active() and user_id) else "")
    killed = spec_worker.stop(run_key)
    return {"success": killed,
            "message": "Stopped" if killed else "No running task found"}


def _busy_or(started: dict) -> dict:
    """A record job's answer, with the server's own `overloaded` raised as a
    503 — the one translation an HTTP caller needs."""
    if started.get("status") == "overloaded":
        raise HTTPException(status_code=503, detail=started["message"])
    return started


def _allowance(actor_id: str,
               role: str) -> Optional[run_claim.Allowance]:
    """This actor's allowance of agent runs, as the two halves a launcher
    needs of it (`run_claim.Allowance`): spend one — answering with this
    deployment's own sentence when there is none left — and give one back if
    the run it was spent on could not be launched at all.

    Handed down rather than spent here, because the place that knows a run
    is really starting is the place that holds its key
    (`run_claim.take_claim`). One rule for every way of starting a run: the
    Review button, the Agent Fix button, each run a repair campaign's rounds
    start, and a generate / refine / describe keyed by model
    (`preflight.claim`).
    The routes used to charge ABOVE the launcher and give the spend back
    when it refused, which meant every new way of refusing had to remember
    the give-back, and an hour's allowance that is quietly shorter
    than it says is invisible — the next click is simply refused sooner.

    `None` for an admin: nothing counts their runs (they may also fall back
    to host creds), and `take_claim` makes a caller say so rather than
    leaving it to a default."""
    if role != "user":
        return None
    return run_claim.Allowance(
        spend=lambda: "" if _quota_ok(actor_id) else _no_runs_left(),
        give_back=lambda: _quota_refund(actor_id),
    )


def launch_review(record: dict, *, reviewer_id: str, reviewer_role: str,
                  agent_cli=None, agent_env=None) -> dict:
    """Start an async agent review of a generation record. Shared by the user
    (account) and admin routes; each supplies its own auth + resolved creds.

    The orchestration is `record_jobs.launch_review`, shared with a local
    run whose record has no database behind it. This adds what only a
    service run has: the per-user hourly quota, a 503 for an overloaded
    server, and the dry-run admission a PASS starts."""
    if record.get("status") in PENDING:
        return pending_refusal(record, "Review")

    # A review is a full agent run — same window as generate/refine so a user
    # can't parallel-fill the agent slots across different records or spam.
    return _busy_or(record_jobs.launch_review(
        record, reviewer_id=reviewer_id, reviewer_role=reviewer_role,
        agent_cli=agent_cli, agent_env=agent_env,
        allowance=_allowance(reviewer_id, reviewer_role),
        on_pass=on_record_pass()))


def on_record_pass():
    """What a PASS means in this deployment: the dry-run admission starts
    (ADMIT §4.1). It never changes the verdict — the review row is already
    written, and the admission only writes its own column on it.

    One definition, taken by every launcher that can produce a PASS: the
    Review button's and a repair campaign's. When this was a lambda inside
    `launch_review`, the campaign's review silently skipped the admission —
    the review itself was shared, but what a PASS means was being carried by
    hand, and the second carrier forgot it.

    The record comes from the run that produced the PASS, not from here: a
    campaign's round reviews what its own fix stored, and an admission of
    the text the campaign started from would measure a spec that no longer
    exists and then write that measurement onto the review row of the one
    that does."""
    return lambda row, record: launch_admission(record, review_id=row["id"])


def mark_engine_changed(records: list) -> None:
    """`engine_changed` on every engine-blocked record: the engine this
    server runs differs from the one that blocked it, so a re-check may now
    pass."""
    blocked = [rec for rec in records
               if rec.get("status") == GenerationStatus.BLOCKED_BY_ENGINE]
    if not blocked:
        return
    current = engine_version()
    for rec in blocked:
        rec["engine_changed"] = rec.get("blocked_engine_version") != current


def recheck_run_key(actor_id: str, record_id: str) -> str:
    return RecordJob.RECHECK.run_key(actor_id, record_id)


def launch_recheck(record: dict, *, actor_id: str) -> dict:
    """Start a deterministic re-check of a pending record (`RecordRecheck`)
    as `actor_id` (owner or admin). The key only de-duplicates re-checks of
    one record; correctness against every other writer is the revision
    condition on the write. Poll `/api/spec/recheck-status`."""
    if record.get("status") not in PENDING:
        return {"status": "not_pending", "message": (
            "Only an engine-blocked record or one that needs repair can be "
            "re-checked.")}
    held, refused = _claim(RecordJob.RECHECK, recheck_run_key(actor_id, record["id"]),
                           agent=False)   # a re-check runs no agent at all
    if refused:
        return _busy_or(refused)
    job = RecordRecheck(record["id"], actor_id=actor_id)
    return _run_record_job(held, {**record, "user_id": actor_id}, job.run)


@app.get("/api/spec/recheck-status")
def service_recheck_status(
    record_id: str,
    cursor: int = 0,
    user: dict = Depends(_auth.require_user),
):
    """Poll a re-check this caller (owner or admin) started. Same shape as
    /api/spec/status; the `done` event carries `recheck` (`RecheckOutcome`)."""
    user_id = _auth.uid(user, detail="No user_id in token")
    return spec_worker.job_status(recheck_run_key(user_id, record_id), cursor)


@app.get("/api/spec/generation-vocabulary")
def service_generation_vocabulary():
    """The closed vocabularies a generation record and a run end in
    (`backend.spec_worker.outcome`): the frontend builds its filters and
    badge keys from these values."""
    return vocabulary()


def admission_run_key(record: dict) -> str:
    """One admission per record, keyed by its owner."""
    return RecordJob.ADMISSION.run_key(record.get("user_id") or "", record["id"])


def pr_run_key(record: dict) -> str:
    """One Open PR / update-pr per record at a time."""
    return RecordJob.PR.run_key(record.get("user_id") or "", record["id"])


def _claim(job: RecordJob, run_key: str, *, agent: bool = True):
    """Claim one of this layer's own record jobs — the re-check, the dry-run
    admission, the pull request — through the one place a run starts
    (`run_claim.take_claim`): the key, then the undo if it does not start.

    Nothing counts these (`allowance=None`): they are not agent runs the
    person asked for one at a time, they follow from one (a PASS starts its
    admission). Their two refusals are the job's own
    (`RecordJob.already_running` / `server_busy`), so they read like every
    other refusal about a run on this record."""
    return run_claim.take_claim(
        run_key, kind=job.value, allowance=None, agent=agent,
        running=job.already_running(), busy=job.server_busy())


def _run_record_job(held: run_claim.Claim, record: dict, body) -> dict:
    """Run `body()` (a generator of events) under a claim this layer holds,
    and release the claim when the job ends — or give it back if the job
    cannot be started at all (`Claim.launch`).

    `kind` comes off the claim, which was given it where the key was taken:
    read back out of the key string, it was a second derivation of a fact
    the caller had already declared."""
    def _run_fn():
        try:
            yield from body()
        finally:
            spec_worker.release(held.run_key)

    return held.launch(_run_fn, model_id=record["model_id"],
                       user_id=record.get("user_id"))


def launch_admission(record: dict, *, review_id: str) -> dict:
    """Start the dry-run admission of `record` for its PASS review
    `review_id` (ADMIT §4.1). The report lands on that review row."""
    module = module_refusal_why(record)
    if module:
        return offer_refusal(record, module, "The admission")
    held, refused = _claim(RecordJob.ADMISSION, admission_run_key(record))
    if refused:
        if refused["status"] == "overloaded":
            # The review row is where a person looks for the admission, so
            # a server that had no room for it says so there too.
            _reviews.set_admission(review_id, _adm.envelope(
                "failed", mode=_adm.DRY_RUN,
                error="the server was busy; run the admission again"))
        return refused
    job = DryRunAdmission(record, review_id, run_key=held.run_key)
    return _run_record_job(held, record, job.run)


def launch_spec_pr(record: dict, review: dict, *, update: bool,
                   admin_override: bool = False, contributor: Optional[str] = None,
                   note: str = "") -> dict:
    """Start Open PR (or update-pr) for `record` on its PASS review `review`
    (ADMIT §4.3). Poll `/api/account/generations/{id}/pr-status`."""
    module = module_refusal_why(record)
    if module:
        return offer_refusal(record, module, "Open PR")
    held, refused = _claim(RecordJob.PR, pr_run_key(record))
    if refused:
        return _busy_or(refused)
    job = SpecPRJob(record, review, owner_id=record.get("user_id") or "", update=update,
                    admin_override=admin_override, contributor=contributor, note=note,
                    run_key=held.run_key)
    return _run_record_job(held, record, job.run)


@app.get("/api/spec/review-status")
def service_review_status(
    record_id: str,
    cursor: int = 0,
    user: dict = Depends(_auth.require_user),
):
    """Poll a review run started by this caller (user OR admin). The run_key is
    rebuilt from the caller's JWT `sub` + record_id, so each reviewer polls
    their own review. Same response shape as /api/spec/status."""
    user_id = _auth.uid(user, detail="No user_id in token")
    return spec_worker.job_status(review_run_key(user_id, record_id), cursor)


def launch_fix(record: dict, *, fixer_id: str, fixer_role: str,
               order: WorkOrder, seed=None,
               agent_cli=None, agent_env=None) -> dict:
    """Start an async agent FIX of a generation record: the agent repairs what
    `order` names (`work_order.WorkOrder`), editing only this record's own
    draft, then the fixed bundle is written back to the record. Shared by the
    user (account) and admin routes.

    The orchestration is `record_jobs.launch_fix`, shared with a local run;
    this adds the per-user hourly quota and the 503.

    Whether this record takes a repair at all is `repair_offer_for` and
    nowhere else: this function used to carry its own copy of the status
    rule, which is how a fourth caller would have been written — reading one
    of the two rules and missing the fact only this layer knows (a library
    spec may have replaced the record)."""
    offer = repair_offer_for(record, seed=seed)
    if offer["kind"] == "":
        return offer_refusal(record, offer["why"], "Agent Fix")

    return _busy_or(record_jobs.launch_fix(
        record, fixer_id=fixer_id, fixer_role=fixer_role, order=order,
        allowance=_allowance(fixer_id, fixer_role), seed=seed,
        agent_cli=agent_cli, agent_env=agent_env))


def launch_repair(record: dict, *, actor_id: str, actor_role: str = "user",
                  standing, seed=None, agent_cli=None,
                  agent_env=None) -> dict:
    """Start a repair CAMPAIGN on a record: fix what its work order names,
    re-verify, and go again while that is still making progress
    (`record_jobs.launch_repair`, whose loop is `spec_worker.campaign`).

    What this layer adds is the per-user allowance. The unit is one agent
    run, so one is spent per run a round actually starts — and spent by the
    step that starts it, once it holds that run's key, so a round the loop
    decides not to run costs nothing. The campaign stops when the user runs
    out (`campaign.Stop.ALLOWANCE`), and a round costs exactly what the two
    clicks it replaces would have cost. The check before it starts only looks for room
    (`_quota_room`, which records nothing, and asks for the same
    `_ROUND_RUNS` a round spends — a caller with room for one would
    otherwise start a campaign, take the record's key and stop on its
    allowance in the first round), so the first round is not paid for
    twice.

    Which records take a campaign at all is `repair_offer_for`, the same
    answer the page's button and every round read."""
    offer = repair_offer_for(record, seed=seed)
    if offer["kind"] != "campaign":
        # Asked here as well as in core's own launcher, because this is the
        # only layer that knows about library specs — not a second rule: the
        # same `repair_offer_for` the page's button read.
        return offer_refusal(record, offer["why"], "Repair")
    if actor_role == "user" and not _quota_room(actor_id, runs=_ROUND_RUNS):
        return {"status": "quota_exceeded",
                "message": _no_runs_left(_ROUND_RUNS)}
    return _busy_or(record_jobs.launch_repair(
        record, actor_id=actor_id, actor_role=actor_role, standing=standing,
        allowance=_allowance(actor_id, actor_role), seed=seed,
        on_pass=on_record_pass(),
        agent_cli=agent_cli, agent_env=agent_env))


@app.get("/api/spec/repair-status")
def service_repair_status(
    record_id: str,
    cursor: int = 0,
    user: dict = Depends(_auth.require_user),
):
    """Poll a repair campaign started by this caller. The run_key is rebuilt
    from the caller's JWT `sub` + record_id. Same response shape as
    /api/spec/status; the campaign's own events are `round` (one per round),
    `campaign` (the whole thing, last) and `step` (a round's fix or review
    finishing — a round's end is not the job's)."""
    user_id = _auth.uid(user, detail="No user_id in token")
    return spec_worker.job_status(
        RecordJob.REPAIR.run_key(user_id, record_id), cursor)


@app.get("/api/spec/fix-status")
def service_fix_status(
    record_id: str,
    cursor: int = 0,
    user: dict = Depends(_auth.require_user),
):
    """Poll a fix run started by this caller (user OR admin). run_key is rebuilt
    from the caller's JWT `sub` + record_id. Same shape as /api/spec/status."""
    user_id = _auth.uid(user, detail="No user_id in token")
    return spec_worker.job_status(fix_run_key(user_id, record_id), cursor)


def library_spec_for(model_id: str) -> str | None:
    """Name of the library spec `service_analyze` serves for `model_id`, or
    None when analyze would fall through to the caller's private record.

    The lookup is analyze's own: the shared default loader's
    `spec_for_model_id` (the identity half of `SpecLoader.match`). That is
    the repo tree, the runtime custom-model cache, and whatever the loader's
    spec-miss hook attaches — the global generated-spec cache, which the hook
    only answers on a single-user deployment; on a multi-user deployment the
    library is the repo tree. A library spec that claims the id but fails to
    load still counts: analyze answers it with a spec error and never falls
    through to the private record, so it is named by its file."""
    try:
        spec = get_default_loader().spec_for_model_id(model_id)
    except SpecLoadError as err:
        return Path(err.path).stem if err.path else model_id
    return spec.name if spec is not None else None


def library_standing(record: dict) -> dict:
    """A user's generation record against the library, as the two fields the
    account and admin views carry: `library_spec`, the library spec analyze
    serves for the record's model (None when it serves the record), and
    `superseded_by`, that spec unless the record is `merged` — a merged
    record is where its library spec came from, not superseded. Either way a
    record with a `library_spec` is not what the product uses, so its own
    review verdict is history, not the model's standing."""
    return _standing(record, library_spec_for(record.get("model_id") or ""))


def add_library_standing(records: list) -> None:
    """`library_standing` on every record of a list, in place, with one
    library lookup per distinct model id."""
    library = {model_id: library_spec_for(model_id)
               for model_id in {r.get("model_id") or "" for r in records}}
    for record in records:
        record.update(_standing(record, library[record.get("model_id") or ""]))


def _standing(record: dict, library_spec: str | None) -> dict:
    return {
        "library_spec": library_spec,
        "superseded_by": None if record.get("status") == "merged" else library_spec,
    }


def superseded_by(record: dict) -> str | None:
    """The library spec that supersedes a user's generation record, or None.
    Analyze never serves a record whose model has a library spec, so the
    record is archived: listed apart, with no Review / Fix / regenerate."""
    return library_standing(record)["superseded_by"]


def repair_offer_for(record: dict, *, seed=None) -> dict:
    """What repairing this record means in THIS deployment:

        {"kind": "campaign" | "fix" | "", "why": "..."}

    The status rule is core's (`record_jobs.repair_offer` — a
    database-less deployment has no service layer), and this adds the one
    fact only this layer knows: a library spec may have replaced the record,
    in which case nothing about it is repaired at all.

    Every reader goes through here — the `/repair` and `/fix` endpoints, the
    account page's button, and a campaign's every round (`_record_standing`)
    — so none of them can decide for itself what a record's status means.
    The page used to: it offered a campaign on a `needs_repair` record whose
    launcher refused one, and the record's only repair became a button that
    answered "run Agent Fix on them first"."""
    library_spec = superseded_by(record)
    if library_spec:
        return {"kind": "", "why": (
            f"The library spec {library_spec} has replaced this record; the "
            "Inspector serves that spec for this model.")}
    # Called through the module, not imported into this one's namespace:
    # the core rule on its own is half the answer here, and a name in this
    # module's namespace is a name the next caller can reach for.
    return record_jobs.repair_offer(record, seed=seed)


def module_refusal_why(record: dict) -> str:
    """Why a record that offers a module of its own is not PUBLISHED like a
    model's record — `""` when it offers a plain model.

    What such a record holds is a component yaml plus a small host model
    that calls it at one slot (migration 0029). Opening a PR, or running the
    corpus admission, would put that synthetic probe host up for the library
    — a model nobody asked for, measured against main's tree — so those two
    doors refuse, and they are the only two.

    Agent Fix and Refine used to refuse here too, on a different ground: a
    fix or refine prompt was built from a bare model id, so nothing told
    the agent that the component is the subject and its host a probe, and
    nothing checked the result still served the component. That ground is
    gone. What a record offers is now an INPUT to building the prompt
    (`DescribeTarget`, handed to `spec_worker.prepare_fix` /
    `prepare_refine_prompt` / `prepare_review` and required by
    `assemble_task_prompt`), the agent is told the rule
    (`DescribeTarget.working_rule`), and a harvest that stops serving the
    component is refused before any write (`DescribeTarget.offered_by`,
    asked by `fixer._harvest_fixed_bundle` and by the hand-save door in
    `routes/describe`) — which is what `spec_generations.update_spec`, the
    one bundle writer that does not carry `offers_component`, needed in
    front of it.

    The condition lives here and the sentence is written here; each
    publishing path refuses at its own door with it (`launch_spec_pr`,
    `launch_admission`). What the record offers is asked of the one builder
    that answers it for an existing record (`DescribeTarget.of_record`), and
    not read off the row again: a second reader of this column is how the
    two halves of one rule come to disagree, and a `.get` reader in
    particular is the one `spec_worker.records` warns about — it skips the
    gate the column exists for whenever a row arrives without it, instead
    of saying that reading such a row is the bug."""
    component = DescribeTarget.of_record(record).component
    if not component:
        return ""
    return (f"this record offers the module {component}, not a model: its "
            "host model is a probe that exercises the component, and the "
            "library publishes models. A module of your own stays yours — "
            "change it by asking the agent for it again, or with Agent Fix.")


def superseded_refusal(model_id: str, library_spec: str, action: str) -> dict:
    """The answer to `action` on a record (or model) a library spec
    supersedes."""
    return {
        "success": False, "status": "superseded", "superseded_by": library_spec,
        "message": (f"{model_id} has a library spec ({library_spec}); the "
                    "Inspector serves it instead of your generated spec, "
                    f"which is archived. {action} is not available on it — "
                    "changes to a library spec go through a pull request."),
    }


def _spec_load_failure(err: SpecLoadError) -> dict:
    """Turn a loader refusal into a structured, actionable SPEC error. A
    broken spec is not a server outage — surfaced as success:false (which the
    Inspector renders on its error card) instead of a bare 500 that the
    frontend would misread as 'backend unreachable'."""
    msg = str(err)
    if err.path is not None and _overlay.is_user_spec_path(err.path):
        msg = ("Your saved spec for this model no longer validates against the "
               "current schema — regenerate it from the Inspector. "
               f"Details: {msg}")
    return {"success": False, "error_kind": RunErrorKind.SPEC_INVALID.value, "message": msg}


@app.post("/api/spec/analyze")
async def service_analyze(
    req: AnalyzeRequest,
    user: dict = Depends(_auth.get_current_user),
):
    """User-aware analyze. The PUBLIC spec (repo/disk + global cache) always
    wins — repo precedence preserved. On a miss, serve the signed-in user's
    OWN latest private generated spec for this model (materialized server-side
    into an overlay; the path is never client-supplied). Anonymous callers or
    peruser-off → identical to the core /analyze."""
    user_id = user.get("sub") if user else None
    return await offload_response(_service_analyze_payload, req, user_id)


def _service_analyze_payload(req: AnalyzeRequest, user_id: Optional[str]) -> dict:
    """The `/api/spec/analyze` answer; runs in a compute worker."""
    from backend.analyzer import NoSpecMatch, analyze_model
    from backend.api.routes.analyze import build_response
    t0 = time.time()
    try:
        try:
            result = analyze_model(
                model_id=req.model_id, batch_size=req.batch_size,
                seq_len=req.seq_len, dtype=req.dtype, trust_remote_code=False,
            )
        except ValueError as public_miss:
            # No public spec matches. The analyzer no longer answers with
            # a config-only guess; a signed-in user's own stored spec is
            # the one fallback, and without it the refusal (which points
            # at /generate-spec) is the answer.
            # `no_spec`: neither the library nor a record of the
            # caller's has a spec — the one case the page generates one.
            miss = {"success": False, "message": str(public_miss),
                    **({"no_spec": True}
                       if isinstance(public_miss, NoSpecMatch) else {})}
            ov, served, refusal = user_model_overlay(user_id, req.model_id)
            if refusal is not None:
                return refusal
            if ov is None:
                return miss
            try:
                priv = analyze_model(
                    model_id=req.model_id, batch_size=req.batch_size,
                    seq_len=req.seq_len, dtype=req.dtype, overlay_dir=ov,
                )
                if not priv.get("success"):
                    return {"success": False,
                            "message": priv.get("error", "Unknown error"),
                            **served}
                resp = build_response(
                    req, priv, (time.time() - t0) * 1000)
            except (ValueError, KeyError, NotImplementedError) as broken:
                return {**_analysis_refusal(broken), **served}
            resp.update(served)
            return resp
        if not result.get("success"):
            raise HTTPException(
                status_code=404,
                detail=result.get("error", "Unknown error"),
            )
        resp = build_response(req, result, (time.time() - t0) * 1000)
        if user_id and _peruser_active():
            # The library spec answered, so a private Refine of it is
            # refused (`service_refine_spec`); the Inspector reads this.
            resp["refine_offered"] = False
        return resp
    except HTTPException:
        raise
    except SpecLoadError as e:
        return _spec_load_failure(e)
    except (ValueError, KeyError, NotImplementedError) as e:
        # A spec that loads but does not walk (a dim, a broadcast, a
        # capability the engine lacks) is an outcome, same as public
        # `/analyze`.
        return _analysis_refusal(e)


@dataclass(frozen=True)
class ServedRecord:
    """One of a caller's records, JUDGED servable — the only value an
    overlay can be built from (`overlay_of` below).

    A type and not a convention, because materialising a record is where
    the judgment has to hold while the judgment itself is made elsewhere. A
    function that took `(user_id, model_id, row)` can be handed a row
    nobody judged — one that needs repair, one of another owner, one of
    another model — and then "may this record be served" is answered by
    whoever remembered to ask first, which is the shape §1.5 names: a rule
    with one door, not every carrier remembering to knock.

    `_endorse` is the only place that judges, and the two mints below are
    the only places that build one; Python cannot seal the constructor, so
    what the type buys is that going around it is an explicit lie (name
    this type, invent a `served`) rather than forgetting to ask.

    It lives INSIDE the key boundary: a cached answer is keyed by the
    record's identity (`routes/modules.OwnModule`), never by the row, so
    nothing that is pickled into a call key may carry one of these."""
    user_id: str
    model_id: str
    #: The payload the overlay is written from.
    row: dict

    @property
    def served(self) -> dict:
        """Which row answered and the revision it stands at, as published to
        a caller — derived here rather than carried beside the row, which
        would be the same fact stored twice and free to disagree."""
        return _served_record(self.row)


def _endorse(user_id: str, row: dict
             ) -> tuple[Optional[ServedRecord], dict, Optional[dict]]:
    """`(record, served, refusal)` for one row of the caller's: the rule
    both mints ask, so a record that needs repair or was rejected is
    refused in the same words however the caller found it."""
    from backend.service import spec_generations
    served = _served_record(row)
    if row.get("status") not in spec_generations.SERVED:
        # The record needs repair or was rejected: not analysed, and not a
        # missing spec.
        return None, served, {"success": False, **served, "message": (
            "Your saved spec for this model needs repair before it can be "
            "analysed." if row.get("status") == GenerationStatus.NEEDS_REPAIR
            else "Your saved spec for this model was rejected.")}
    # Built only AFTER the judgment, so an unjudged instance never exists at
    # all. The model is the ROW's, in every mint: an overlay is written per
    # (user, model), and a model from a caller could name a path this record
    # was not written for.
    return (ServedRecord(user_id=user_id, model_id=row["model_id"], row=row),
            served, None)


def user_model_record(user_id: Optional[str], model_id: str
                      ) -> tuple[Optional[ServedRecord], dict, Optional[dict]]:
    """WHICH record of the caller's serves `model_id`: `(record, served,
    refusal)`. `record` is None when the caller has no record of it or it
    cannot be served; `served` says which record answered (its id and the
    revision it stands at); `refusal` is the answer when it cannot be
    served (needs repair, rejected).

    The read half of `user_model_overlay`, published on its own because a
    caller may need to KNOW which record answers before deciding to build
    its overlay (`overlay_of` below).

    A records OUTAGE is not among the refusals: it leaves by raising
    `spec_generations.SpecGenerationsUnavailable`, because most callers of
    this are offloaded jobs and a value there is memoised and held
    (`spec_generations.SpecGenerationsUnavailable`, `offload._settle`).
    The app answers it in the one sentence a door would have returned."""
    from backend.service import spec_generations
    if not (user_id and _peruser_active()):
        return None, {}, None
    row = spec_generations.serving_generation(user_id, model_id)
    if not (row and row.get("spec_yaml")):
        return None, {}, None
    return _endorse(user_id, row)


def served_record_by_id(user_id: str, record_id: str
                        ) -> tuple[Optional[ServedRecord], Optional[dict]]:
    """The caller's record `record_id`, judged by the same rule:
    `(record, refusal)`.

    The mint for a job that was TOLD which record answers — the key it was
    memoised by was minted from that record's identity
    (`routes/modules.OwnModule`), so the content cannot travel with the
    key and has to be read where it is used. The model is the ROW's and is
    never passed in: an overlay is written per (user, model), and a model
    taken from the caller could name a path this record was not written
    for. Owner-scoped (`records.get_for_owner`), because an id alone must
    not let one caller's job read another's record into their overlay.

    No ranking happens here — the row is fetched by id. A record only moves
    forward, so the row read here can stand at a newer revision than the
    key, never an older one: the owner gets their newest module, never a
    stale one. `status` is NOT monotone, which is exactly why this mint
    asks `SERVED` again rather than trusting the door's answer.

    A records outage raises out of here, as in `user_model_record`: this
    mint exists for a memoised job, which is the one caller that may not
    turn an outage into a value."""
    row = _records.get_for_owner(record_id, user_id)
    if not (row and row.get("spec_yaml")):
        return None, {"success": False, "status": "no_model", "message": (
            "The record this was served from is no longer in your records. "
            "Open it once to rebuild it.")}
    record, _served, refusal = _endorse(user_id, row)
    return record, refusal


def overlay_of(record: ServedRecord) -> tuple[Optional[str], Optional[dict]]:
    """The serving overlay one judged record is materialized into (its
    spec, drafts and snapshot): `(overlay, refusal)`.

    The work half of `user_model_overlay`: it belongs to the job that will
    read the overlay and never to a door that only says WHICH record
    serves. The job re-reads the record by id and judges it again (`status`
    is not monotone), so a directory built at the door is either the same
    content — `materialize_user_spec` publishes one generation per content,
    so building it twice is one directory — or the wrong generation, built
    from a row the job did not use. Callers that read and build in one
    place use `user_model_overlay`."""
    try:
        bundle = _normalize_record_bundle(
            record.model_id, record.row["spec_yaml"],
            record.row.get("new_component_yamls"))
    except (SpecBundleError, SpecLoadError) as exc:
        # Which record failed to normalize travels with the refusal here,
        # so one failure reads the same at every door.
        return None, {**_bundle_failure(exc, model_id=record.model_id),
                      **record.served}
    return _overlay.materialize_user_spec(
        record.user_id, record.model_id, bundle,
        record.row.get("snapshot_json")), None


def user_model_overlay(user_id: Optional[str], model_id: str
                       ) -> tuple[Optional[str], dict, Optional[dict]]:
    """Where a signed-in caller's own stored spec of `model_id` is served
    from: `(overlay, served, refusal)` — the two halves above in one call,
    for every surface that reads the record and builds its overlay in the
    same breath (the Inspector's analyze, the Playground's model editor)."""
    record, served, refusal = user_model_record(user_id, model_id)
    if record is None:
        return None, served, refusal
    overlay, refusal = overlay_of(record)
    return overlay, served, refusal


def records_unavailable(subject: str = "your saved specs",
                        *, by_operator: bool = False) -> dict:
    """The answer when something of the caller's own could not be read — one
    sentence with one author, so the same outage does not read as two
    different problems at two doors. Every door that answers it reads this:
    the refusals on this router and on `describe`, and the app's 503 for the
    readers that raise (`service/ha_api.py`).

    `subject` is what could not be read, named by whoever could not read it
    (`SpecGenerationsUnavailable.subject` / `RunLogsUnavailable.subject`) —
    a person who asked for their RUNS is not told about their specs.

    `by_operator` is the half of the first version of this sentence that was
    missing: "try again in a moment" is good advice for a table that did not
    answer and false for a deployment that cannot serve records at all (no
    store configured, or a schema this build is ahead of). Retrying that
    forever is what a person does when the sentence does not say whose move
    it is.

    The transport failure is NOT in it: it is already logged where the read
    happened, and a `httpx.RequestError` message can carry the database
    host, which is not something a user's browser needs to be told."""
    return {"success": False, "status": "records_unavailable",
            "message": (f"Could not read {subject}. " + (
                "The server is not set up to serve them yet — this is for "
                "whoever runs it to fix."
                if by_operator else "Try again in a moment."))}


def _served_record(row: dict) -> dict:
    """What an analyze served from the caller's own record says about it:
    where it came from, the record's status, and — for an engine-blocked
    record — the deployments and stages where validate met each gap."""
    out = {"served_from": "user_generation", "record_status": row.get("status"),
           # WHICH row answered, and the revision it stands at. Published
           # HERE because this is where the record is chosen: a reader that
           # took them from a second ranked read would be describing a row
           # that may not be the one `served_row` picked (a (user, model)
           # can hold more than one), and anything keyed by them would then
           # key the wrong content (`routes/modules.OwnModule`). Subscripts
           # because every row of both stores has them, and a None here
           # would silently widen that key to the record's path alone.
           "record_id": row["id"],
           "record_revision": row["revision"]}
    if row.get("status") == GenerationStatus.BLOCKED_BY_ENGINE:
        out["engine_gaps"] = row.get("engine_gaps") or []
    return out


def _analysis_refusal(exc: BaseException) -> dict:
    """An analysis that refused, as an outcome classified by who resolves it
    (`Refusal.of`, the owner validate judges a refusal by), never by its
    text:

    - the engine (`EngineGap`, `NotImplementedError`): `blocked_by_engine`
      and the capability and node — the spec is right;
    - the spec writer (`SpecRefusal`): `spec_invalid` with the repair, for
      Refine or Agent Fix;
    - no declared owner: `analysis_refusal_unattributed`, a failure.

    None of them is a missing spec: a page never answers one with a new
    generation."""
    refusal = Refusal.of(exc, deployment="the requested analysis",
                         stage="analyze")
    out = {"success": False, "message": str(exc), "node": refusal.node}
    if refusal.kind == ENGINE_KIND:
        out["error_kind"] = RunErrorKind.BLOCKED_BY_ENGINE.value
        out["engine_gap"] = {"capability": refusal.capability,
                             "node": refusal.node}
    elif refusal.kind == SPEC_KIND:
        out["error_kind"] = RunErrorKind.SPEC_INVALID.value
        out["errors"] = [refusal_finding([refusal]).detail]
        out["fixable"] = True
    else:
        out["error_kind"] = RunErrorKind.ANALYSIS_REFUSAL_UNATTRIBUTED.value
    return out
