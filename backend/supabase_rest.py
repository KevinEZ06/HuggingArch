"""Requests made to Supabase AS the service role.

Every server-side Supabase call carries the same identity: the service-role
key twice, once as `apikey` (the gateway's project key) and once as the
`Authorization` bearer (the Postgres role PostgREST runs the query under).
`service_headers` spells that once; a caller adds only what its request
differs by (a JSON body, a `Prefer`).

`rpc` is the one POST to `/rest/v1/rpc/<fn>` the cache and lock modules make.
It never raises for a network error or an HTTP error status — both come back
as None and a warning — because every caller treats a failed RPC as a miss or
a refusal, not an outage. Whether an undecodable body is also a miss is the
caller's choice (`strict_json`): the caches say yes, the spec lock says no.

Lives beside `supabase_env` (not in `backend.service`) for the same reason:
the spec worker's lock RPC is core code and may not import the service layer.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Optional, Union

import httpx

from backend import supabase_env


def is_missing_rpc(status_code: int, text: str = "") -> bool:
    """PostgREST has no such function in the schema cache (404 / PGRST202)."""
    if status_code == 404:
        return True
    return "PGRST202" in (text or "")


def is_unknown_column(status_code: int, text: str = "") -> bool:
    """PostgREST / Postgres: the request named a column that is not there.

    The status is the first word here for the same reason it is in
    `is_schema_behind`, which is the wider half of this same sentence: only
    a FAILED answer can say the schema is missing something, and a success
    cannot be told from one by its body (PostgREST hands back the selected
    column names as each row's JSON keys, and five digits of any large
    integer read as a SQLSTATE). Every caller already asks inside a
    `>= 400` branch, so this reads the argument all of them were passing
    instead of leaving the gate a convention among them — the mechanism by
    which the wider half came to answer "yes" to a 200."""
    if status_code < 400:
        return False
    t = text or ""
    if "PGRST204" in t or "42703" in t:
        return True
    low = t.lower()
    return "column" in low and ("schema cache" in low or "does not exist" in low)


def is_schema_behind(status_code: int, text: str = "") -> bool:
    """Whether this answer says the request named something the database has
    not got — a column (Postgres SQLSTATE 42703, PostgREST's own PGRST204
    for a write) or a table (42P01 / PGRST205).

    One question with one answer, because every caller does the same sum with
    it: nothing a user can retry made the column appear, so a deployment
    that answers this is one whose schema is behind the build asking, and the
    move belongs to whoever runs it
    (`SpecGenerationsUnavailable.by_operator`). Said here, beside the other
    two readings of a PostgREST failure, so a caller does not test the body
    for a column name of its own and get a different answer: that is how the
    records read came to tell a person "try again in a moment" about a
    migration only an operator can apply.

    Only a FAILED answer can say it, which is why the status is the first
    word here rather than a condition each caller adds. A 200 is the database
    having answered the request as asked, so nothing in that body is a
    statement about the schema — and a body test cannot tell: PostgREST
    echoes the selected column names as the rows' JSON keys, and five digits
    of a byte count (`"size": 5342703104`) read as a SQLSTATE. The one caller
    that asks this before testing the status (`spec_generations._get`, which
    re-asks without the single column that read declared it can live without)
    was therefore throwing away a SUCCESSFUL read whose snapshot happened to
    carry those digits and re-asking without that column — `agent_model`
    silently absent, and the same shape with `offers_component` would answer
    a question about somebody's module as a plain model.

    `is_unknown_column` is the narrow half, kept apart because its callers
    need to know the missing thing is a COLUMN: a column is the only one of
    the two whose recovery can name it, either by asking again without it
    (the reviews insert, `_select_with_admission`, `runtime`,
    `spec_generation_logs` behind its flag) or by carrying on without what it
    carried (`set_admission` leaves the admission report in the job log; the
    log-verdicts read answers no verdicts rather than an outage). A missing
    table leaves nothing to drop and nothing to ask again."""
    if status_code < 400:
        return False
    t = text or ""
    return (is_unknown_column(status_code, t)
            or "42P01" in t or "PGRST205" in t)


def service_headers(key: str, *, json_body: bool = True,
                    prefer: Optional[str] = None) -> dict[str, str]:
    """Headers for a request made as the service role. `json_body` adds the
    JSON `Content-Type` a request with a body sends; `prefer` sets
    PostgREST's `Prefer` (e.g. `return=minimal`)."""
    headers = {"apikey": key, "Authorization": f"Bearer {key}"}
    if json_body:
        headers["Content-Type"] = "application/json"
    if prefer is not None:
        headers["Prefer"] = prefer
    return headers


_clients: dict[int, httpx.Client] = {}
_clients_lock = threading.Lock()


def _client() -> httpx.Client:
    """This process's client. Its pool keeps connections open between
    calls, so an RPC pays the TCP and TLS handshake once per connection, not
    once per call: a fresh client per call spent 0.5 s (direct) to 4 s
    (through a local proxy) shaking hands before each request, past the
    2 s budget of a cache read. One per pid: a forked compute worker must not
    share its parent's sockets."""
    pid = os.getpid()
    with _clients_lock:
        client = _clients.get(pid)
        if client is None:
            client = _clients[pid] = httpx.Client()
        return client


def rpc(fn: str, body: Union[dict, bytes], *, label: str, logger: logging.Logger,
        timeout: float = 5.0, strict_json: bool = False) -> Optional[list]:
    """POST /rest/v1/rpc/<fn> with the service-role key. Parsed JSON on
    success; None when Supabase is not configured, the request fails, or it
    answers >= 400 (logged to `logger` as "<label> RPC <fn> ...").

    `body` is the arguments object, or that object already encoded as JSON
    bytes (a caller that had to measure it first does not encode it twice).

    With `strict_json` off, an empty body (a void function's 204) is `[]` and
    a body that is not JSON (a proxy's error page) is a logged None. With it
    on, the body is always decoded and a decode error raises."""
    if not supabase_env.configured():
        return None
    url, key = supabase_env.service_role()
    try:
        sent = ({"content": body, "headers": {**service_headers(key),
                                              "Content-Type": "application/json"}}
                if isinstance(body, bytes)
                else {"json": body, "headers": service_headers(key)})
        r = _client().post(f"{url}/rest/v1/rpc/{fn}", timeout=timeout, **sent)
        if r.status_code >= 400:
            logger.warning("%s RPC %s failed: %s %s", label, fn, r.status_code, r.text[:200])
            return None
        if strict_json:
            return r.json()
        if not r.content:
            return []
        return r.json()
    except httpx.RequestError as e:
        logger.warning("%s RPC %s errored: %s", label, fn, e)
        return None
    except ValueError as e:
        if strict_json:
            raise
        logger.warning("%s RPC %s errored: %s", label, fn, e)
        return None
