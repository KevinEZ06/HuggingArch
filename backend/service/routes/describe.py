"""A model described in words: written by an agent as the caller's own
custom model, then refined turn by turn or edited by hand.

  • POST /api/spec/describe        — first turn (`description`, optional
                                     `base_model_id`) or a follow-up
                                     (`message`); starts a background run and
                                     returns `{status: "started"}`. Progress
                                     is the generate run's: GET
                                     /api/spec/status?model_id=custom:<name>.
  • GET  /api/spec/describe/files  — the stored spec, config and revision.
  • POST /api/spec/describe/save   — a hand edit: validated like a run's
                                     output, stored only when it passes.
  • GET  /api/spec/describe/mine   — the caller's described models.
  • GET  /api/spec/describe/versions — the model's versions (`records.versions`);
                                     `?id=` one version, with its diff
                                     against the version before it.
  • POST /api/spec/describe (`component` + `slot`) — ask the first turn for
                             a MODULE of your own instead of a whole model
  • POST /api/spec/describe/restore — make an earlier version the model,
                                     validated like a hand edit.

A turn may carry attachments (`files`, `urls`): judged and fetched before
the run starts (`backend.service.attachments`), staged in the run's
workspace for the agent to read.

The model is `custom:<name>`, stored without a checkpoint
(`hf.metadata.stored_without_checkpoint`): validate judges it with every
check that reads the spec alone. It is kept as the caller's generation
record (`records`), its config and description in the record's snapshot, so
the Inspector and the Playground resolve it the way they resolve any record
of the caller's (`user_model_overlay`). Per-user mode only: the record, the
run and its workspace are all keyed by the caller.
"""
from __future__ import annotations

import asyncio
import difflib
import functools
import json
import re
import shutil
from typing import Optional

from fastapi import Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend import spec_worker
from backend.api import _spec_preflight as preflight
from backend.api._app import app
from backend.api._models import ComposeModelRequest, ModuleBenchRequest
from backend.arch import roles
from backend.arch.component_reuse import reusable_components
from backend.arch.loader import SpecLoadError, get_default_loader
from backend.custom_id import registered_on_host
from backend.service import auth as _auth
from backend.service import agent_credentials as _creds
from backend.service import attachments as _attachments
from backend.service import rate_limit as _rate_limit
from backend.service.spec_generations import SpecGenerationsUnavailable
from backend.spec_worker import overlay as _overlay
from backend.spec_worker import records
from backend.spec_worker.bundle import SpecBundleError
from backend.spec_worker.describe_target import A_MODEL, DescribeTarget

from .modules import OwnModule, own_modules_by_name, resolve_own_module
from .spec import (
    _allowance,
    _bundle_failure,
    _normalize_record_bundle,
    _peruser_active,
    _preflight,
    _records_unavailable,
    _run_stamp,
    overlay_of,
    served_record_by_id,
    user_model_overlay,
)


#: A custom model name: what `custom:<name>` may carry on disk and in a URL.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class DescribeModelRequest(BaseModel):
    name: str
    # The description the model is written from, on the first turn. A
    # follow-up reads it from the stored record.
    description: Optional[str] = None
    base_model_id: Optional[str] = None
    # Asking for a MODULE of one's own instead of a whole model: the
    # component to write, and the host slot that calls it. A follow-up
    # names neither — the record says what it offers, and the host spec
    # holds the slot.
    component: Optional[str] = None
    slot: Optional[str] = None
    # A follow-up turn's change request; absent on the first turn.
    message: Optional[str] = None
    # What the user attached to this turn: uploaded files and links.
    files: list[_attachments.UploadedFile] = []
    urls: list[str] = []


class SaveDescribedModelRequest(BaseModel):
    name: str
    spec_yaml: str
    config: dict
    # The record revision the edit was made on (`/files`); a save over a
    # model that changed since is refused, not merged.
    revision: Optional[int] = None


class RestoreVersionRequest(BaseModel):
    name: str
    version_id: int


class _Refused(Exception):
    """An answer a route gives from inside a helper."""

    def __init__(self, response):
        super().__init__()
        self.response = response


def _answers_refusals(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except _Refused as refused:
            return refused.response
    return run


def _model_id(name: str) -> str:
    name = (name or "").strip()
    if not _NAME.fullmatch(name):
        raise HTTPException(status_code=400, detail=(
            "A model name is 1-64 letters, digits, '.', '_' or '-', starting "
            "with a letter or digit."))
    return f"custom:{name}"


def _target(req: DescribeModelRequest) -> DescribeTarget:
    """What this first turn is asked to write. A module is refused here
    rather than written and then found wanting:

    * A component name that already resolves would not be theirs: a
      library component of that name wins over a draft ("library wins",
      `arch/components/README.md`), and a shared draft of that name either
      collides or quietly stands in for theirs. Which names those are is
      already a question with an owner — `reusable_components`, the same
      `draft_components()` ∪ `component_names()` the reuse check asks.
    * A slot is a role, and `roles.yaml` is the one place that says which
      names are roles — the same registry the loader's own slot check reads
      (`loader._check_roles_registered`).
    """
    if not req.component:
        if req.slot:
            raise HTTPException(status_code=400, detail=(
                "A slot belongs to a module; name the component it fills."))
        return A_MODEL
    component = (req.component or "").strip()
    if not _NAME.fullmatch(component):
        raise HTTPException(status_code=400, detail=(
            "A module name is 1-64 letters, digits, '.', '_' or '-', "
            "starting with a letter or digit."))
    if component in reusable_components(get_default_loader()):
        raise HTTPException(status_code=409, detail=(
            f"{component} is a component this server already has: a library "
            f"one of that name would win over yours, and a shared draft of "
            f"that name collides with it. Pick another name."))
    slot = (req.slot or "").strip()
    if not roles.is_registered(slot):
        raise HTTPException(status_code=400, detail=(
            f"{slot or 'A slot'} is not a slot a model has. The slots are "
            f"the roles in backend/arch/roles.yaml: "
            f"{', '.join(sorted(roles.all_roles()))}."))
    return DescribeTarget(component=component, slot=slot)


def _caller(user: dict) -> str:
    """The caller, who owns the record, the run and its workspace."""
    if not _peruser_active():
        raise _Refused({"success": False, "status": "per_user_off", "message": (
            "Describing a model keeps it as your own; this deployment runs "
            "spec generation without per-user records.")})
    return user.get("sub")


def _record(user_id: str, model_id: str) -> Optional[dict]:
    from backend.service import spec_generations
    try:
        return records.serving_generation(user_id, model_id)
    except spec_generations.SpecGenerationsUnavailable:
        raise _Refused(_records_unavailable()) from None


@app.post("/api/spec/describe")
@_answers_refusals
def describe_model(req: DescribeModelRequest,
                   user: dict = Depends(_auth.require_user)):
    """Start a turn on a model described in words. The first turn writes it
    from `description` (and `base_model_id`, a library model it builds on);
    a turn with `message` changes the model as stored — including any hand
    edit — re-entering the agent session when it can."""
    user_id = _caller(user)
    is_admin = _auth.is_admin(user_id)
    model_id = _model_id(req.name)
    name = model_id.removeprefix("custom:")
    if registered_on_host(model_id):
        # A custom model registered on this host is the host's: its dir
        # answers for that id (`hf.metadata.fetch_config`).
        return JSONResponse(status_code=409, content={
            "success": False, "status": "name_taken",
            "message": f"{model_id} is a model registered on this server. "
                       f"Pick another name."})
    row = _record(user_id, model_id)
    follow_up = req.message is not None
    if follow_up:
        if not (row and row.get("spec_yaml")):
            return JSONResponse(status_code=404, content={
                "success": False, "status": "no_model",
                "message": f"You have no model {model_id} to change yet."})
        kept = row.get("snapshot_json") or {}
        description = kept.get("description") or ""
        base_model_id = kept.get("base_model_id")
        # What this record offers is the record's to say, not the request's:
        # a follow-up on a module writes a module again without being told,
        # and cannot turn one into a plain model by leaving a field out.
        target = DescribeTarget(component=row["offers_component"])
        if req.component and req.component != target.component:
            raise HTTPException(status_code=400, detail=(
                f"{model_id} offers "
                f"{target.component or 'no module'}; a turn changes the "
                f"module it has rather than naming another one."))
        try:
            bundle = _normalize_record_bundle(
                model_id, row["spec_yaml"], row.get("new_component_yamls"))
        except (SpecBundleError, SpecLoadError) as exc:
            return _bundle_failure(exc, model_id=model_id)
    else:
        if row:
            return JSONResponse(status_code=409, content={
                "success": False, "status": "name_taken",
                "message": f"You already have {model_id}. Pick another name, "
                           f"or ask for a change to it."})
        description = (req.description or "").strip()
        if not description and not (req.files or req.urls):
            raise HTTPException(status_code=400, detail="Describe the model.")
        description = description or "The model in the attached files."
        target = _target(req)
        base_model_id = req.base_model_id or None
        if base_model_id and get_default_loader().spec_for_model_id(
                base_model_id) is None:
            return {"success": False, "status": "unknown_base", "message": (
                f"{base_model_id} is not a model this server serves. Describe "
                f"the model without it, or pick one from the library.")}

    if follow_up and not (req.message.strip() or req.files or req.urls):
        raise HTTPException(status_code=400, detail="Ask for a change.")
    message = (req.message or "").strip() or "Apply what the attached files describe."
    # Judged and fetched before the run is claimed: a refused attachment
    # costs no quota and starts nothing.
    attached = _attachments.collect(req.files, req.urls)
    resolved, refused = _preflight(user_id, is_admin, "generate")
    if refused:
        return refused
    run_key = preflight.job_run_key(model_id, kind="generate", user_id=user_id)
    held, refused = preflight.claim(
        run_key, model_id, kind="generate",
        allowance=_allowance(user_id, "admin" if is_admin else "user"))
    if refused:
        return refused
    try:
        if follow_up:
            target_root = _overlay.continue_from_record(
                user_id, model_id, bundle, row.get("snapshot_json"))
        else:
            target_root = _overlay.allocate_run_overlay(
                model_id, kind="generate", user_id=user_id, discard_draft=True)
        staged = _overlay.stage_attachments(target_root, attached) if attached else []
    except BaseException:
        # Claimed and paid for, and now it is not going to run: the claim
        # goes back whole, key and spend together (`Claim.give_back`).
        held.give_back()
        raise

    byok_cli = resolved["agent_cli"] if resolved else None
    byok_env = resolved["env"] if resolved else None
    run_cli = byok_cli or spec_worker.get_agent_cli()
    first_turn_prep = lambda: spec_worker.prepare_describe_prompt(
        name, description, target_root=target_root,
        base_model_id=base_model_id, attachments=staged, target=target)
    task_prep = lambda: spec_worker.prepare_describe_prompt(
        name, description, target_root=target_root,
        base_model_id=base_model_id, target=target)
    run_prep = failover_prep = first_turn_prep
    if follow_up:
        run_prep = lambda: spec_worker.prepare_resume(
            model_id, target_root=target_root, agent_cli=run_cli,
            base_prep=task_prep, request=message, attachments=staged)

        def failover_prep() -> dict:
            # A backend this turn fails over to cold-starts: it needs the
            # description and the change request, not the description alone.
            from backend.spec_worker.resume import continuation_prompt
            prep = task_prep()
            prep["prompt"] = (
                f"{prep['prompt'].rstrip()}\n\n---\n\n"
                f"{continuation_prompt(model_id, target_root, None, message, staged)}")
            return prep

    def prep_fn() -> dict:
        prep = run_prep()
        prep["agent_fallbacks"] = _creds.fallback_envs(
            user_id, run_cli, task="generate", host_allowed=is_admin)
        # The turn's target, in the one place that is set for every branch
        # (a first turn, a follow-up that re-enters its session, one that
        # cold-starts, and a failover): what the agent is asked to write is
        # also what the record is written with, and it is not smuggled
        # through the snapshot the way a per-write `change` is.
        prep["target"] = target
        prep["snapshot_fields"] = {
            "description": description, "base_model_id": base_model_id,
            "change": {"kind": "ask" if follow_up else "describe",
                       "text": message if follow_up else description,
                       "attached": [a.origin for a in attached]}}
        return prep

    held.launch(
        spec_worker.generation_job(model_id, prep_fn, run_key=run_key,
                                   stamp=_run_stamp(user_id, byok_cli, byok_env),
                                   target_root=target_root,
                                   failover=spec_worker.Failover(
                                       model_id, target_root=target_root,
                                       task_prep=failover_prep)),
        model_id=model_id, user_id=user_id,
        agent_cli=byok_cli, agent_env=byok_env)
    return {"status": "started", "model_id": model_id, "run_key": run_key}


@app.get("/api/spec/describe/files")
@_answers_refusals
def described_model_files(name: str, user: dict = Depends(_auth.require_user)):
    """The stored spec, config and revision of one of the caller's models."""
    model_id = _model_id(name)
    row = _record(_caller(user), model_id)
    if not (row and row.get("spec_yaml")):
        raise HTTPException(status_code=404, detail=f"No model {model_id}.")
    kept = row.get("snapshot_json") or {}
    return {"success": True, "model_id": model_id,
            "spec_yaml": row["spec_yaml"], "config": kept.get("config") or {},
            "description": kept.get("description"),
            "revision": row.get("revision"),
            "record_status": row.get("status")}


@app.post("/api/spec/describe/save")
async def save_described_model(req: SaveDescribedModelRequest,
                               user: dict = Depends(_auth.require_user)):
    """A hand edit of a described model. Judged by the same validate a run's
    output is, in a throwaway overlay; stored as the model only when it
    passes, otherwise the errors come back and the stored model stands.
    Holds the model's run lock, so an edit and an agent turn never write
    the record over one another."""
    _rate_limit.starts_work()       # each save runs one validate subprocess
    return await asyncio.to_thread(_save, req, user)


@_answers_refusals
def _save(req: SaveDescribedModelRequest, user: dict):
    user_id = _caller(user)
    model_id = _model_id(req.name)
    return _store_validated(
        user_id, model_id, req.revision, spec_yaml=req.spec_yaml,
        config=req.config, change={"kind": "edit"},
        components=lambda row: row.get("new_component_yamls"))


def _holds_component(bundle, component: str) -> bool:
    """Whether a normalized bundle still serves the component a record
    offers. Asked of the bundle, after normalization, because that is where
    the answer is made: `served_drafts` is the `drafts:` list normalization
    kept, so a draft the spec stopped listing has already fallen out, and
    one that resolved to a same-signature component of the shared tree
    counts as served although no file of its own travels."""
    return component in bundle.served_drafts


def _store_validated(user_id: str, model_id: str, revision: Optional[int], *,
                     spec_yaml: str, config: dict, change: dict,
                     components) -> dict:
    """Store `spec_yaml` + `config` as the caller's model when validate
    passes it — a hand edit and a restore alike. `components(row)` is the
    bundle's component yamls, given the record as it stands. Holds the
    model's run lock, so this and an agent turn never write the record over
    one another; a `revision` other than the record's is refused."""
    from backend.spec_worker.worker import invoke_verdict

    run_key = preflight.job_run_key(model_id, kind="generate", user_id=user_id)
    claimed = spec_worker.acquire(run_key)
    if claimed != "ok":
        return JSONResponse(status_code=409 if claimed == "duplicate" else 503, content={
            "success": False, "status": "busy" if claimed == "duplicate" else claimed,
            "message": ("An agent turn on this model is running; save after it ends."
                        if claimed == "duplicate" else
                        "The server is busy; try saving again in a moment.")})
    scratch = None
    try:
        row = _record(user_id, model_id)
        if not (row and row.get("spec_yaml")):
            raise HTTPException(status_code=404, detail=f"No model {model_id}.")
        if revision is not None and row.get("revision") != revision:
            return JSONResponse(status_code=409, content={
                "success": False, "status": "stale",
                "message": "The model changed since you opened it (an agent "
                           "turn or another save). Reload the files and edit again."})
        new_components = components(row)
        try:
            bundle = _normalize_record_bundle(model_id, spec_yaml, new_components)
        except (SpecBundleError, SpecLoadError) as exc:
            return _bundle_failure(exc, model_id=model_id)
        offered = row["offers_component"]
        if offered and not _holds_component(bundle, offered):
            # The record says it offers this module and the field stands
            # through every write that does not name one (migration 0029),
            # so a bundle that no longer serves the component would leave
            # the record claiming to offer something it does not have. Both
            # doors can reach it: a restore of a version from before the
            # module (a version keeps content, and content is what this
            # replaces), and a hand edit that drops the draft from the
            # spec's `drafts:` list.
            return JSONResponse(status_code=409, content={
                "success": False, "status": "drops_module",
                "message": (f"This is the module {offered}, and these files "
                            f"no longer serve it. An edit has to keep "
                            f"components/drafts/{offered}.yaml and keep it "
                            f"listed under the spec's `drafts:`; a restore "
                            f"has to name a version that still holds it.")})
        snapshot = {**(row.get("snapshot_json") or {}), "model_id": model_id,
                    "config": config, "change": change}
        scratch = _overlay.scratch_user_spec(user_id, model_id, bundle, snapshot)
        try:
            # The verdict a kept bundle has to pass, which for a module
            # includes benching it in its host (`worker.invoke_verdict`):
            # this door and the worker's own keep the same gate, so a hand
            # edit cannot leave a module the Playground then cannot draw.
            verdict = invoke_verdict(model_id, None, scratch,
                                     offers_component=offered)
        except Exception as exc:  # infrastructure: config / subprocess
            return {"success": False, "status": "validate_failed",
                    "message": f"Validation could not run: {exc}"}
        errors = list(verdict.get("errors") or [])
        if errors:
            return {"success": False, "status": "invalid", "errors": errors,
                    "checks": verdict.get("checks")}
        recorded = records.record(
            model_id=model_id, user_id=user_id, spec_yaml=spec_yaml,
            snapshot_json=snapshot, new_component_yamls=new_components)
        return {"success": True, "model_id": model_id,
                "checks": verdict.get("checks"), "record": recorded}
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
        spec_worker.release(run_key)


def _versions(user_id: str, model_id: str) -> list[dict]:
    from backend.service import spec_generations
    try:
        return records.versions(user_id, model_id)
    except spec_generations.SpecGenerationsUnavailable:
        raise _Refused(_records_unavailable()) from None


def _version(user_id: str, model_id: str, version_id: int) -> dict:
    from backend.service import spec_generations
    try:
        found = records.version(user_id, model_id, version_id)
    except spec_generations.SpecGenerationsUnavailable:
        raise _Refused(_records_unavailable()) from None
    if found is None:
        raise HTTPException(status_code=404, detail=f"No version {version_id} of {model_id}.")
    return found


def _config_text(version: dict) -> str:
    return json.dumps((version.get("snapshot_json") or {}).get("config") or {},
                      indent=2, sort_keys=True) + "\n"


def _diff(before: Optional[dict], after: dict, version_id: int) -> str:
    """`after` against `before` (the version before it), as a unified diff of
    the spec and the config."""
    label = f"version {version_id}"
    prior = "nothing" if before is None else f"version {before['id']}"
    out = []
    for what, text in (("spec.yaml", lambda v: v["spec_yaml"]),
                       ("config.json", _config_text)):
        out += difflib.unified_diff(
            [] if before is None else text(before).splitlines(keepends=True),
            text(after).splitlines(keepends=True),
            fromfile=f"{what} ({prior})", tofile=f"{what} ({label})")
    return "".join(out)


@app.get("/api/spec/describe/versions")
@_answers_refusals
def described_model_versions(name: str, id: Optional[int] = None,
                             user: dict = Depends(_auth.require_user)):
    """The model's versions, newest first; with `id`, that version's spec,
    config and its diff against the version before it."""
    user_id = _caller(user)
    model_id = _model_id(name)
    listed = _versions(user_id, model_id)
    if id is None:
        return {"success": True, "model_id": model_id, "versions": listed}
    found = _version(user_id, model_id, id)
    earlier = [v["id"] for v in listed if v["id"] < id]
    before = _version(user_id, model_id, max(earlier)) if earlier else None
    return {"success": True, "model_id": model_id, "id": id,
            "created_at": found.get("created_at"),
            "change": found.get("change"),
            "spec_yaml": found["spec_yaml"],
            "config": (found.get("snapshot_json") or {}).get("config") or {},
            "diff": _diff(before, found, id)}


@app.post("/api/spec/describe/restore")
async def restore_described_model(req: RestoreVersionRequest,
                                  user: dict = Depends(_auth.require_user)):
    """Make an earlier version the model. Validated as a hand edit is — the
    engine may have moved since that version was written — and kept as a
    new version, so a restore is itself undone by restoring."""
    _rate_limit.starts_work()       # each restore runs one validate subprocess
    return await asyncio.to_thread(_restore, req, user)


@_answers_refusals
def _restore(req: RestoreVersionRequest, user: dict):
    user_id = _caller(user)
    model_id = _model_id(req.name)
    found = _version(user_id, model_id, req.version_id)
    return _store_validated(
        user_id, model_id, None, spec_yaml=found["spec_yaml"],
        config=(found.get("snapshot_json") or {}).get("config") or {},
        change={"kind": "restore", "version": req.version_id},
        components=lambda _row: found.get("new_component_yamls"))


@app.get("/api/spec/describe/mine")
@_answers_refusals
def my_described_models(user: dict = Depends(_auth.require_user)):
    """The caller's custom models, newest first.

    A record that offers a module of its own is not one of them: what it
    holds is a component plus a host that exercises it, and it is listed
    under "my modules" (`/api/account/modules`). The record says which it is
    (`offers_component`, migration 0029) — nothing here reads it off the
    spec, where a host looks like any other model."""
    # Not "you have described none": the page draws this list as the models
    # the caller owns, and an empty one invites them to write a model they
    # already have. One sentence for the outage, the same as every other
    # read on this router (`_records_unavailable`).
    try:
        rows = records.list_for_owner(_caller(user))
    except SpecGenerationsUnavailable:
        raise _Refused(_records_unavailable()) from None
    return {"models": [
        {"model_id": r.get("model_id"), "status": r.get("status"),
         "updated_at": r.get("updated_at") or r.get("created_at")}
        for r in rows if str(r.get("model_id") or "").startswith("custom:")
        and not r.get("offers_component")]}


# ---------------------------------------------------------------------------
# The Playground for a signed-in caller. The core playground routes are
# anonymous and serve the library; these resolve the caller's own record
# first (`user_model_overlay`, as the Inspector's analyze does) and hand its
# serving overlay to the same functions. A model the caller has no record of
# is served as the core routes serve it.
# ---------------------------------------------------------------------------


def _caller_model(user_id: str, model_id: str):
    """`(overlay, served, refusal)` for the model a signed-in caller opens in
    the Playground: the library's when the library serves it — as analyze
    answers, the library first — else the caller's own record
    (`user_model_overlay`)."""
    if get_default_loader().spec_for_model_id(model_id) is not None:
        return None, {}, None
    return user_model_overlay(user_id, model_id)


def _owned_skeleton(user_id: str, model_id: str) -> dict:
    from backend.playground.compose import model_skeleton
    ov, served, refusal = _caller_model(user_id, model_id)
    if refusal is not None:
        return refusal
    try:
        return {"success": True, **model_skeleton(model_id, ov), **served}
    except (ValueError, KeyError) as exc:
        return {"success": False, "message": str(exc)}


def _owned_compose(user_id: str, req: ComposeModelRequest) -> dict:
    from backend.playground.compose import compose_groups
    ov, _served, refusal = _caller_model(user_id, req.base_model_id)
    if refusal is not None:
        return refusal
    try:
        return compose_groups(
            base_model_id=req.base_model_id,
            groups=[g.model_dump() for g in req.groups],
            dim_overrides=dict(req.dim_overrides),
            batch=req.batch_size,
            input_tokens=req.seq_len,
            precision=req.precision_profile(),
            kv_cache_lens=list(req.kv_cache_lens),
            gpu_sku=req.gpu_sku,
            overlay_dir=ov,
        )
    except (ValueError, KeyError) as exc:
        return {"success": False, "message": str(exc)}


def _own_module_of(user_id: str, req: ModuleBenchRequest
                   ) -> tuple[Optional[OwnModule], Optional[dict]]:
    """`(own, refusal)` for the one module of the caller's own this compare
    draws, `(None, None)` for a compare of library components only.

    Which entries are mine is `own_modules_by_name`'s answer and not a guess
    from the request (`routes/modules.resolve_own_module`): an entry whose
    name is one of my own-graph modules is that module, served from its own
    record's host and overlay; every other entry is a library component,
    served from the shared tree the overlay layers over.

    At most one, because an overlay holds ONE of a caller's models
    (`overlay.materialize_user_spec` writes per (user, model)), so two own
    modules in one walk would be two overlays — and that needs the rule B5
    owns: a draft name in both is refused, never silently resolved in favour
    of either. Refused here rather than quietly dropping the second.

    One of mine sent in the flat `components:` form is refused too: that
    form carries no host per name, and a module of mine is a component plus
    the host its record declares.
    """
    try:
        mine = own_modules_by_name(user_id)
    except SpecGenerationsUnavailable:
        # Not knowing which modules are mine is not "none of them are": it
        # would quietly bench the entry as a library component. The sentence
        # has one author (`_records_unavailable`), and the failure itself is
        # logged where the read happened.
        return None, _records_unavailable()
    # Every component the request names, in whichever form it arrived
    # (`named_components`): a form this door did not look at would be a way
    # around the decision it makes, not another way to spell the request.
    named = sorted({name for name in req.named_components() if name in mine})
    if not named:
        # Every entry is a library component — or a name that is neither,
        # which is the bench's refusal to make and not a second name
        # validator's here (it answers per entry, in `errors[]`).
        return None, None
    if len(named) > 1:
        return None, {"success": False, "status": "one_own_module", "message": (
            "A comparison draws one module of your own at a time ("
            + ", ".join(named)
            + " were asked for). Each is served from its own host's "
              "overlay, and mounting two records in one walk is not "
              "available yet.")}
    component = named[0]
    entries = [entry for entry in req.entries if entry.name == component]
    if not entries:
        # It came in the legacy flat `components:` form, which carries no
        # host per name — and a module of mine is a component plus the host
        # its record declares. Said rather than benched as a library name.
        return None, {"success": False, "status": "entries_required", "message": (
            f"{component} is a module of yours, which is compared in the "
            "host its record declares, so it has to be sent as an entry "
            "(`entries: [{\"name\": …}]`) rather than in the flat "
            "`components` list.")}
    own, refusal = resolve_own_module(user_id, mine[component])
    if own is None:
        return None, refusal
    for entry in entries:
        if entry.model_id and entry.model_id != own.host_model_id:
            return None, {"success": False, "status": "wrong_host", "message": (
                f"{own.component} is yours and is compared in the host its "
                f"record declares ({own.host_model_id}); "
                f"{entry.model_id} is not that host. Comparing it inside "
                "another model is not available yet.")}
    return own, None


def _owned_module_bench(own: Optional[OwnModule],
                        req: ModuleBenchRequest) -> dict:
    """The compare payload for a signed-in caller, with their own module as
    one of its columns.

    `own` is an argument rather than something resolved in here because it
    is what this call is memoised by (`api.offload.call_key` pickles the
    arguments): the overlay is rewritten in place and its path does not
    change, so WHICH record and at WHICH revision is what makes an edited
    module a new call instead of a served stale one."""
    from backend.playground.compose import model_cache_at
    from backend.playground.module_bench import module_bench
    overlay = None
    if own is not None:
        # The record is read and the overlay built HERE, inside the job that
        # walks it, because building CLEARS the directory
        # (`overlay.materialize_user_spec`): a bench past its deadline
        # answers 503 and the client re-posts the same request, which joins
        # the running job on one key — and a door that built the overlay
        # would delete, on that retry, the directory its own job is reading.
        # By id, so no ranking happens twice, and judged again by the mint,
        # because `status` is not monotone.
        record, refusal = served_record_by_id(own.user_id, own.record_id)
        if refusal is not None:
            return refusal
        overlay, refusal = overlay_of(record)
        if refusal is not None:
            return refusal
    try:
        return {"success": True, **module_bench(
            # The request says what to bench (one owner of that translation,
            # shared with the public door); this door says where my own
            # module is benched — in the host its record declares, never the
            # one a client sent — and which overlay it is served from.
            **req.bench_arguments(
                host_of={} if own is None
                else {own.component: own.host_model_id}),
            model_cache=model_cache_at,
            overlay_dir=overlay,
        )}
    except (ValueError, KeyError) as exc:
        return {"success": False, "message": str(exc)}


@app.post("/api/account/playground/module-bench")
async def account_module_bench(req: ModuleBenchRequest,
                               user: dict = Depends(_auth.require_user)):
    """The compare, with a module of the caller's own as one of its columns.
    The public route serves the library and needs no sign-in; this one
    resolves the caller's module first and hands the same bench its
    overlay.

    Resolving is off the loop, like every other reader of the records: it
    is a record read, which the event loop may not wait on. It is only a
    READ — the overlay is built inside the job (`_owned_module_bench`), so a
    retry of this door joins that job instead of clearing its directory. The
    read is the ranked one plus, on first use, the library scan
    `reusable_components` builds; neither may run on the loop."""
    from backend.api.offload import offload
    own, refusal = await asyncio.to_thread(
        _own_module_of, user.get("sub"), req)
    if refusal is not None:
        return refusal
    return await offload(_owned_module_bench, own, req)


@app.get("/api/account/playground/model-skeleton")
async def account_model_skeleton(model_id: str,
                                 user: dict = Depends(_auth.require_user)):
    from backend.api.offload import offload
    return await offload(_owned_skeleton, user.get("sub"), model_id)


@app.post("/api/account/playground/compose-model")
async def account_compose_model(req: ComposeModelRequest,
                                user: dict = Depends(_auth.require_user)):
    from backend.api.offload import offload
    return await offload(_owned_compose, user.get("sub"), req)
