"""The service layer wired into the HA API (the package docstring): imported
once, by `backend/api/__init__.py`, after the core's routes — never by the
Kernel Bench service, which must not build the HA API.

Importing it:
  • registers the service's HTTP routes against the shared `app`
    (`routes`, a side-effect import);
  • installs the rate-limit middleware (disabled cleanly when every
    configured limit is 0, so self-hosters can opt out via env), and tells
    it of every work a request starts (`offload.set_start_hook`: the core
    decides start vs join, the limiter charges starts only);
  • forwards `/api/bench/*` to the Kernel Bench service, the process that
    owns the lake (`bench_proxy`, docs/measured_calibration.md §5.1);
  • injects the admin gate for the privileged core routes (op workers,
    debug, raw job-key access) — core cannot import service auth; it is
    evaluated per request, so self-host mode stays unchanged (the anonymous
    spec-gen gate reads `supabase_env` directly);
  • injects the owner resolver: on a `calibrate_with_mine` estimate or
    sweep, the caller's user id, resolved from their session in the server
    process before the work is offloaded or keyed — the owner of its
    measurement scope (docs/measured_calibration.md §7.1); without this layer such a request is
    refused (501);
  • binds the durable shared remote tier of the two core KeyedCaches (sweep
    and gallery), write-behind: the upsert runs on a background thread, so a
    request that computed a shareable value returns without waiting on
    Supabase (a batch job, `python -m backend.warm_caches`, drains
    `_cache.WRITE_BEHIND` before exiting). Unbound when this layer is not
    installed (OSS self-host): those caches run local-only.

The shared spec-miss hook is registered by `backend.api` before this layer;
service code re-exports the core cache client for compatibility, but must
not overwrite the hook registration.
"""
from __future__ import annotations

from typing import Optional

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from backend.api._access import (set_admin_access_gate, set_owner_resolver,
                                 set_serving_overlay_resolver)
from backend.api._app import app, health_detail
from backend.api.offload import set_start_hook
from backend.api.gallery_overview import set_gallery_remote
from backend.api.sweep_runtime import set_sweep_remote
from backend.service import auth as _svc_auth
from backend.service import bench_proxy, rate_limit
from backend.service import routes  # noqa: F401  (registers the service's routes)
from backend.service.routes.spec import records_unavailable
from backend.service.spec_generation_logs import RunLogsUnavailable
from backend.service.spec_generations import SpecGenerationsUnavailable


def owner_of(authorization: Optional[str], cookie: Optional[str]) -> Optional[str]:
    """The user id of a session or personal access token, None without one."""
    user = _svc_auth.user_or_pat(authorization, cookie)
    return _svc_auth.uid(user) if user is not None else None


def serving_overlay_of(authorization: Optional[str], cookie: Optional[str],
                       model_id: str) -> Optional[str]:
    """The overlay the caller's own record serves `model_id` from, for a core
    estimate of a model the library does not serve. The same resolution the
    Inspector's analyze and the Playground use
    (`routes.spec.user_model_overlay`), so one model is one answer wherever
    it is opened; a record that stands but cannot be served (needs repair,
    rejected, a bundle that will not load) is that function's refusal."""
    from backend.service.routes.spec import user_model_overlay
    user_id = owner_of(authorization, cookie)
    if user_id is None:
        return None
    overlay, _served, refusal = user_model_overlay(user_id, model_id)
    if refusal is not None:
        # Every refusal that reaches here is a record this caller owns and
        # may not be served from: 409. "Could not ask" is NOT one of them —
        # it leaves `user_model_record` by raising and is answered once,
        # below — which is why this reads the exception's absence and not
        # the refusal's `status` text.
        raise HTTPException(status_code=409, detail=refusal["message"])
    return overlay


def _records_unavailable(
        _request, exc: SpecGenerationsUnavailable | RunLogsUnavailable):
    """A read of something of the caller's own that could not be made — the
    records table or the runs that produced them. One 503, once, for however
    many routes read one.

    Here and not in each route because the routes were each answering it
    themselves and drifting: four wordings, a 502 beside a 503, and an
    `admin._record` helper whose whole body was this translation under a
    domain-sounding name. A route that means to carry on through the outage
    still catches it (`spec_pr`, `record_recheck`, the repair campaign,
    `describe`); what the others can no longer do is forget.

    Registered from here and not from `api/_app.py` because that module is
    core: core may not import `backend.service`
    (`tests/meta/test_service_layout.py`), and the point of that boundary is
    that deleting the service directories still leaves a build that starts.
    This file is the seam where the service reaches into the shared app, the
    same way `rate_limit` and `bench_proxy` do below, and the same way
    Kernel Bench answers `LakeUnavailable` (`service/bench/server.py`)."""
    payload = records_unavailable(exc.subject, by_operator=exc.by_operator)
    # `detail` as well as `message`: a browser reads the first on a failed
    # response (`web/src/api.ts`), and the refusal shape every other door
    # answers with is the rest. One sentence, two keys, one author.
    return JSONResponse(status_code=503,
                        content={**payload, "detail": payload["message"]})


app.add_exception_handler(SpecGenerationsUnavailable, _records_unavailable)
app.add_exception_handler(RunLogsUnavailable, _records_unavailable)

rate_limit.install(app)
set_start_hook(rate_limit.starts_work)
bench_proxy.install(app, health_detail)
set_admin_access_gate(_svc_auth.require_admin_if_enabled)
set_owner_resolver(owner_of)
set_serving_overlay_resolver(serving_overlay_of)
# The gallery and sweep caches no longer share a remote tier: a cold
# rebuild is seconds (float projection + matrix fold), so each machine
# warms its own local cache instead of reading and writing through a
# remote store whose writes were the pipeline's least reliable part.
# The SOL pool's artifact (the walks, hours to recompute) remains.
set_sweep_remote(None)
set_gallery_remote(None)
