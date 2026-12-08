"""Service-injected request guards for core routes.

The core API cannot import ``backend.service.auth`` without reversing the
core/service dependency. Service mode therefore installs callbacks at app
startup, each given only the request's bearer header and its
scheme-appropriate access cookie:

  * the admin gate for privileged core routes — without it, or when it
    decides auth is not configured, self-hosted routes keep their original
    behavior;
  * the owner resolver — the caller's user id for an estimate or sweep
    asking `calibrate_with_mine` (docs/measured_calibration.md §7.1), the
    owner of its measurement scope. Without it such a request is refused
    (501): only the service knows who the caller is;
  * the serving-overlay resolver — the overlay a model the library does not
    serve is served from, the caller's own stored record. Without it such a
    request is answered as the library answers it (no spec: 404), which is
    the self-hosted core's behaviour.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional, TypeVar

import asyncio

from fastapi import Header, HTTPException, Request

from backend import supabase_env
from backend.api._models import InferenceEstimateRequest
from backend.arch.loader import get_default_loader
from backend.measure import lookup as _measure_lookup


AdminAccessGate = Callable[[Optional[str], Optional[str]], Any]

_admin_access_gate: Optional[AdminAccessGate] = None


def set_admin_access_gate(gate: Optional[AdminAccessGate]) -> None:
    """Install the service-owned conditional admin check."""
    global _admin_access_gate
    _admin_access_gate = gate


def _session_cookie(request: Request) -> Optional[str]:
    """Mirror of `backend.service.auth.session_cookie` — core cannot import
    the service layer, so the scheme-appropriate pick is duplicated here.
    https honors only `__Host-ha_at`; plain-http dev accepts either."""
    if supabase_env.secure_request(request):
        return request.cookies.get("__Host-ha_at")
    return request.cookies.get("ha_at") or request.cookies.get("__Host-ha_at")


def require_admin_if_configured(
    request: Request,
    authorization: Optional[str] = Header(None),
) -> Any:
    """Require an admin in service mode; stay open in local core mode."""
    if _admin_access_gate is None:
        return None
    return _admin_access_gate(authorization, _session_cookie(request))


#: (authorization, cookie) -> the caller's user id, or None when the
#: request carries no session; raises (401) for credentials that do not verify.
OwnerResolver = Callable[[Optional[str], Optional[str]], Optional[str]]

_owner_resolver: Optional[OwnerResolver] = None


def set_owner_resolver(resolver: Optional[OwnerResolver]) -> None:
    """Install the service-owned session → user id resolver."""
    global _owner_resolver
    _owner_resolver = resolver


#: (authorization, cookie, model_id) -> the overlay the caller's own record
#: serves `model_id` from, or None when they keep no record of it; raises
#: (503) when the records cannot be read.
ServingOverlayResolver = Callable[
    [Optional[str], Optional[str], str], Optional[str]]

_serving_overlay_resolver: Optional[ServingOverlayResolver] = None


def set_serving_overlay_resolver(
        resolver: Optional[ServingOverlayResolver]) -> None:
    """Install the service-owned (session, model) → serving overlay resolver."""
    global _serving_overlay_resolver
    _serving_overlay_resolver = resolver


_Req = TypeVar("_Req", bound=InferenceEstimateRequest)


async def with_measurement_scope(req: _Req, request: Optional[Request] = None,
                                 authorization: Optional[str] = None) -> _Req:
    """`req` with its `measurement_scope` set (docs/measured_calibration.md
    §7.1) — in this process, before the request is offloaded, joined or
    keyed: the scope is part of every identity its result goes under.

    The owner: the caller's, from their session, when the request asks
    `calibrate_with_mine` and reads measurements (401 without a valid
    session, 501 without the service layer); None otherwise. The rest:
    `measure.lookup.resolve_scope` — the constant `NONE` for a request that
    reads no measurements (`reads_measurements`: `theoretical_only`, or a
    sweep's SOL answer — no request to the service, so theory never depends
    on it) or with no service configured; else one `/internal/bench/version`
    (503 `MeasurementsUnavailable` when the service does not answer). The
    resolver verifies a token (it may fetch keys) and the version is a
    request, so both run off the event loop."""
    reads = req.reads_measurements()
    owner = None
    if reads and req.calibrate_with_mine:
        resolver = _owner_resolver
        if resolver is None:
            raise HTTPException(status_code=501,
                                detail="calibration with your rows needs the service")
        cookie = _session_cookie(request) if request is not None else None
        owner = await asyncio.to_thread(resolver, authorization, cookie)
        if owner is None:
            raise HTTPException(status_code=401,
                                detail="sign in to calibrate with your rows")
    scope = await asyncio.to_thread(_measure_lookup.resolve_scope, reads=reads,
                                    owner=owner)
    return req.model_copy(update={"measurement_scope": scope})


async def with_request_context(_req: _Req, request: Optional[Request] = None,
                               authorization: Optional[str] = None) -> _Req:
    """`_req` with every fact the SERVER owns about it set, before it is
    offloaded, joined or keyed: its measurement scope
    (`with_measurement_scope`) and the overlay its model is served from.

    The overlay is asked for only when the library has no spec for the
    model — the one case a caller's own record answers (the condition
    `service.routes.describe._caller_model` applies for the Playground and
    analyze). A model the library serves is served from the library for
    everyone, so no session is read and nothing is materialised."""
    req = await with_measurement_scope(_req, request, authorization)
    if (_serving_overlay_resolver is None or not req.model_id
            or get_default_loader().spec_for_model_id(req.model_id) is not None):
        return req
    cookie = _session_cookie(request) if request is not None else None
    overlay = await asyncio.to_thread(
        _serving_overlay_resolver, authorization, cookie, req.model_id)
    return req if overlay is None else req.model_copy(
        update={"serving_overlay": overlay})


__all__ = ["require_admin_if_configured", "set_admin_access_gate",
           "set_owner_resolver", "set_serving_overlay_resolver",
           "with_measurement_scope", "with_request_context"]
