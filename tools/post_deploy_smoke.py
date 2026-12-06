"""Post-deploy content smoke: does the deployed site actually read Kernel Bench rows?

    python tools/post_deploy_smoke.py https://www.huggingarch.com \
        [--expect-version <engine hash>] [--version-wait 900]

Why this exists: production's measured overlay matched zero Kernel Bench rows
for weeks (the lake was keyed in an old format) while every check we had
looked at status shapes — HTTP 200, 63 models, `measured_track.state ==
"reads"`. Each of those is true of a site whose lookups return nothing, so
none of them could fail. This smoke asserts content instead:

1. Estimate: from the site's own shared decode measurements
   (`/api/bench/browse`) take a workload the lake has data for — model, GPU,
   deployment, per-rank batch and verify window — and ask
   `/inference/estimate` for it. The estimate names the keys it prices;
   browse, read independently of the estimate's lookups, says which of them
   the lake holds (its `key` filter: signature, physical shape, dtype
   environment, gpu, phase — the lookup key). Every key the lake holds must
   come back `measured`, every `measured` key must be one the lake holds,
   and at least one must be held. Which lake rows an estimate asks for is
   the estimate's answer, not the smoke's guess: a lake row the served path
   never launches (an unfused node, measured on its own) is simply not
   asked. Zero-cost rows (views, transposes) are always "measured" and are
   excluded — they say nothing about lookups.
2. Gallery: the request the Gallery page sends for its landing GPU — the
   landing GPU of the page's own axes (`web/src/gallery/axes.json`) and the
   floors of `/inference/defaults`, explicitly — polled while 503, answers
   200 with models and no model's measured track is `engine_error`. With the
   lake serving (`/health`'s `kernel_bench.lake.state`, which must be
   `serving`) every model's measured track must be `reads`: a frontier that
   says "unavailable" (or "none") under a serving lake is the failure of
   2026-11-09, which passed this smoke as "0/0 reading models have measured
   points". When the lake holds shared decode rows for the GPU (browse's
   `gpu` facet) some model must draw measured points; a GPU without rows is
   not asked to. A revisit of the same request answers 200 within 5 s.
3. Health: `kernel_bench.lookups` must not report keys asked with zero rows
   answered.

A deployment that has just rolled is not wrong, it is starting: the lake
restores, the pools compute their first answers. "Not an answer yet" is one
notion here (`pending`: no answer at all, an edge gateway status, or the
server's own `still_computing`) and `Client` waits it out — once, against
one clock, set when the new engine answers and bounded by `--gallery-wait`.
Every check goes through it, so a check cannot be written that reads a
starting deployment as a verdict; `call_once` is the explicit exception, for
timing a revisit. Past the deadline the last answer IS the verdict, so a
release that never gets there is still red.

A 503 the server explains as anything else (`compute_unavailable`: no pool
to run on) is NOT pending — it is a verdict about this release.

Nothing about the corpus is hard-coded: the model, GPU and batch come from
browse. Standard library only (runs on a bare CI runner); urllib honours
`https_proxy`. Exit status 1 on any failure, with a summary.
"""
from __future__ import annotations

import argparse
import gzip
import json
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

# How many answered estimates to try before giving up, and the revisit
# budget the Gallery promises for a cached GPU view.
MAX_ESTIMATE_TRIES = 6
REVISIT_BUDGET_S = 5.0


@dataclass
class Report:
    """PASS / FAIL lines, printed as they come."""
    fails: list = field(default_factory=list)
    out: Callable[[str], None] = print

    def check(self, ok: bool, msg: str) -> bool:
        self.out(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            self.fails.append(msg)
        return ok

    def note(self, msg: str) -> None:
        self.out("  " + msg)


# ---------------------------------------------------------------------------
# Assertions over parsed responses (pure: the unit tests feed canned JSON).

def parallel_of(text: Optional[str]) -> dict:
    """A row's `parallel` cell (`tp_attention=8,ep_moe=8`) as the estimate
    request's `parallel` mapping: the deployment that cut the measured
    per-rank shape, which the estimate must name to reproduce it."""
    out: dict = {}
    for part in (text or "").split(","):
        name, _, value = part.partition("=")
        if name and value.isdigit():
            out[name.strip()] = int(value)
    return out


def candidate_groups(rows: Iterable[dict]) -> list:
    """Shared decode measurements grouped by the workload an estimate request
    can name — (model, gpu, deployment, per-rank batch `B`, draft tokens `K`)
    of the physical shape, a decode step's `s_query` being its verify window
    K + 1 — each with its row count. Largest groups first."""
    groups: dict = defaultdict(int)
    for r in rows:
        if r.get("phase") != "decode" or r.get("outcome", "measured") != "measured":
            continue
        try:
            shape = json.loads(r["physical_shape"])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(shape, dict):
            continue
        b, s_query = shape.get("B"), shape.get("s_query", 1)
        if not isinstance(b, int) or b < 1 or not isinstance(s_query, int) or s_query < 1:
            continue
        groups[(r["model"], r["gpu"], r.get("parallel") or "", b, s_query - 1)] += 1
    return sorted(groups.items(), key=lambda kv: (-kv[1], kv[0]))


def estimate_request(group: tuple) -> dict:
    model, gpu, parallel, b, k = group
    request = {"model_id": model, "gpu_sku": gpu, "decode_batch_size": b}
    if k:
        request["speculative_draft_tokens"] = k
    if parallel_of(parallel):
        request["parallel"] = parallel_of(parallel)
    return request


def estimate_keys(estimate: dict, gpu: str) -> dict:
    """The lookup keys the estimate's decode per-op rows price (zero-cost
    rows excluded), each as browse's `key` filter spells it, with the
    measured states the estimate reported for it."""
    out: dict = {}
    for r in estimate.get("per_op_timing_decode") or []:
        if r.get("zero_cost") or not r.get("measured_key") or not r.get("dtype_env_json"):
            continue
        signature, _, shape = r["measured_key"].partition(" ")
        key = {"signature": signature, "physical_shape": shape,
               "dtype_env_json": json.loads(r["dtype_env_json"]), "gpu": gpu,
               "phase": "decode"}
        text = json.dumps(key, sort_keys=True)
        out.setdefault(text, (key, set()))[1].add(r.get("measured_state"))
    return out


def check_estimate(rep: Report, label: str, keys: dict, held: dict, estimate: dict) -> None:
    """`keys` from `estimate_keys`; `held[text]` is whether the lake holds
    the key (browse), None when browse did not answer. The estimate and the
    lake must agree on every answered key."""
    answered = {t for t in keys if held.get(t) is not None}
    lake = {t for t in answered if held[t]}
    not_read = sorted(t for t in lake if keys[t][1] != {"measured"})
    invented = sorted(t for t in answered - lake if "measured" in keys[t][1])
    rep.note(f"{label}: {len(keys)} priced keys, {len(answered)} checked in browse, "
             f"{len(lake)} held by the lake")
    rep.check(not not_read,
              f"{label}: {len(lake) - len(not_read)}/{len(lake)} keys the shared lake holds "
              f"come back measured" + (f" (missing e.g. {not_read[0]})" if not_read else ""))
    rep.check(not invented,
              f"{label}: every key the estimate calls measured is one the lake holds"
              + (f" ({len(invented)} are not, e.g. {invented[0]})" if invented else ""))
    cov = ((estimate.get("phases") or {}).get("decode") or {}).get("coverage") or {}
    rep.note(f"{label}: decode coverage {cov.get('measured')}/{cov.get('total')}")


def _kernel_bench(health: Any) -> dict:
    """`/health`'s `detail.kernel_bench`, or {} when the body is not the
    health document (an edge error page)."""
    detail = health.get("detail") if isinstance(health, dict) else None
    kb = detail.get("kernel_bench") if isinstance(detail, dict) else None
    return kb if isinstance(kb, dict) else {}


#: The only reason a 503 is a deployment still starting rather than a
#: verdict about it (`backend/api/offload.py`: the other, `compute_unavailable`,
#: is no pool to run on).
STARTING = "still_computing"


def pending(status: Optional[int], body: Any) -> bool:
    """Whether this answer says "not yet" rather than anything about the
    release: no answer at all (the port is there but nothing replies in
    time), a gateway status, or a 503 the server explains as `still_computing`
    — or does not explain, which an edge's own 503 does not."""
    if status is None or status in (502, 504):
        return True
    if status != 503:
        return False
    reason = body.get("reason") if isinstance(body, dict) else None
    return reason in (None, STARTING)


def lake_state(health: Optional[dict]) -> Optional[str]:
    """The Kernel Bench lake's state as `/health` reports it
    (`kernel_bench.lake.state`: `serving` when it serves)."""
    return (_kernel_bench(health).get("lake") or {}).get("state")


def check_lake(rep: Report, health: Optional[dict]) -> bool:
    """The lake must serve: this smoke asks whether the site reads it."""
    state = lake_state(health)
    return rep.check(state == "serving", f"health: the Kernel Bench lake is serving (state {state})")


def check_frontier(rep: Report, gpu: str, status: Optional[int], body: Optional[dict], *,
                   lake_serving: bool, lake_gpus: Optional[Iterable[str]]) -> None:
    """The frontier answered, and its measured tracks are what the lake's
    state says they must be: all `reads` under a serving lake, and measured
    points drawn when the lake holds shared decode rows for `gpu`."""
    rep.check(status == 200, f"frontier {gpu} answered 200 (got {status})")
    models = (body or {}).get("models") or []
    rep.check(len(models) > 0, f"frontier {gpu} has models ({len(models)})")
    states: dict = defaultdict(int)
    reading, drawn = 0, 0
    for m in models:
        state = (m.get("measured_track") or {}).get("state")
        states[state] += 1
        if state == "reads":
            reading += 1
            if any((m.get("frontier_measured") or {}).values()):
                drawn += 1
    rep.note(f"frontier {gpu}: measured_track states {dict(states)}; "
             f"{drawn}/{reading} reading models have measured points")
    rep.check(states.get("engine_error", 0) == 0,
              f"frontier {gpu}: no measured track is engine_error ({states.get('engine_error', 0)})")
    if lake_serving:
        rep.check(bool(models) and reading == len(models),
                  f"frontier {gpu}: with the lake serving every measured track reads "
                  f"({reading}/{len(models)}; states {dict(states)})")
    if lake_gpus is None:
        rep.check(False, f"frontier {gpu}: browse did not say which GPUs the lake holds "
                         f"rows for, so measured points could not be required")
    elif gpu in set(lake_gpus):
        rep.check(drawn > 0, f"frontier {gpu}: the lake holds shared decode rows for {gpu}, "
                             f"and some model draws measured points ({drawn}/{reading})")
    else:
        rep.note(f"frontier {gpu}: the lake holds no shared decode rows for {gpu}; "
                 "measured points are not required")


def check_revisit(rep: Report, gpu: str, status: Optional[int], seconds: float) -> None:
    rep.check(status == 200 and seconds < REVISIT_BUDGET_S,
              f"frontier {gpu} revisit answered {status} in {seconds:.1f}s "
              f"(budget {REVISIT_BUDGET_S:.0f}s)")


def check_health(rep: Report, health: Optional[dict]) -> None:
    lk = _kernel_bench(health).get("lookups")
    if not rep.check(isinstance(lk, dict), "health reports kernel_bench.lookups"):
        return
    keys, rows = int(lk.get("keys") or 0), int(lk.get("rows") or 0)
    rep.note(f"health: kernel_bench lookups={lk.get('lookups')} keys={keys} rows={rows}")
    rep.check(not (keys > 0 and rows == 0),
              f"health: lookups answered rows for the keys asked (keys={keys}, rows={rows})")


# ---------------------------------------------------------------------------
# HTTP.

class Client:
    """Every request the smoke makes. While `ready_by` is in the future a
    `pending` answer is waited out rather than returned, so no check can
    read a starting deployment as a verdict; `call_once` asks exactly once."""

    def __init__(self, base: str, insecure: bool = False,
                 out: Callable[[str], None] = print):
        self.base = base.rstrip("/")
        self.out = out
        #: Until when this deployment may answer "not yet" (`main` sets it
        #: once the new engine answers): one clock for the whole smoke.
        self.ready_by: float = 0.0
        self.ctx = ssl.create_default_context()
        if insecure:
            self.ctx.check_hostname = False
            self.ctx.verify_mode = ssl.CERT_NONE

    def call(self, path: str, body: Optional[dict] = None,
             timeout: float = 300) -> tuple:
        """The answer to judge: `call_once`, and while it is `pending` and
        `ready_by` has not passed, asked again."""
        while True:
            status, parsed = self.call_once(path, body, timeout)
            if not pending(status, parsed) or time.time() >= self.ready_by:
                return status, parsed
            reason = parsed.get("reason") if isinstance(parsed, dict) else None
            after = parsed.get("retry_after_s") if isinstance(parsed, dict) else None
            delay = min(max(float(after or 5), 1.0), 30.0)
            self.out(f"  {path.split('?')[0]}: not ready yet ({status}"
                     f"{', ' + str(reason) if reason else ''}); "
                     f"asking again in {delay:.0f}s")
            time.sleep(delay)

    def call_once(self, path: str, body: Optional[dict] = None,
                  timeout: float = 300) -> tuple:
        """(status, parsed JSON or None), asked once. Never raises on an HTTP
        status. A transport failure (no status at all: a TLS reset on the way)
        is asked once more — it is no answer from the site; a site that is
        down fails both."""
        for _ in range(2):
            status, parsed = self._request(path, body, timeout)
            if status is not None:
                break
        return status, parsed

    def _request(self, path: str, body: Optional[dict], timeout: float) -> tuple:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method="POST" if data else "GET",
            headers={"Content-Type": "application/json",
                     "Accept": "application/json",
                     "Accept-Encoding": "gzip",
                     # urllib's default (Python-urllib/3.x) is refused at a
                     # Cloudflare edge by Browser Integrity Check (403, 1010).
                     "User-Agent": "huggingarch-smoke/1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=self.ctx) as r:
                return r.status, _decode_json(r)
        except urllib.error.HTTPError as e:
            try:
                return e.code, _decode_json(e)
            except ValueError:
                return e.code, None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            print(f"  {path}: {e}", flush=True)
            return None, None


def _decode_json(response: Any) -> dict:
    payload = response.read()
    if (response.headers.get("Content-Encoding") or "").lower() == "gzip":
        payload = gzip.decompress(payload)
    return json.loads(payload)


def wait_for_version(c: Client, expect: str, wait_s: float) -> bool:
    """A rolling deploy: poll /inference/version until the new engine answers."""
    deadline = time.time() + wait_s
    while True:
        _, body = c.call_once("/inference/version", timeout=60)
        got = (body or {}).get("code_version")
        if got == expect:
            print(f"  version {got} is live", flush=True)
            return True
        if time.time() > deadline:
            return False
        print(f"  version {got}, waiting for {expect}", flush=True)
        time.sleep(15)


def shared_decode_gpus(c: Client) -> Optional[list]:
    """The GPUs the lake holds shared decode measurements for (browse's
    `gpu` facet); None when browse did not answer — an unanswered browse
    once passed as "the lake holds rows for no GPU", which also let the
    frontier's measured-points check through."""
    status, browse = c.call("/api/bench/browse?view=rows&source=shared&phase=decode&page_size=1",
                            timeout=120)
    if status != 200 or not isinstance(browse, dict):
        return None            # not an empty corpus: no answer about the corpus
    return list((browse.get("facets") or {}).get("gpu") or [])


def wait_for_lake(c: Client, wait_s: float) -> Optional[dict]:
    """`/health`, polled until the lake serves or `wait_s` passes."""
    deadline = time.time() + wait_s
    while True:
        _, health = c.call_once("/health", timeout=60)
        if lake_state(health) == "serving" or time.time() > deadline:
            return health
        print(f"  lake {lake_state(health)}, waiting for it to serve", flush=True)
        time.sleep(15)


def run_estimate(rep: Report, c: Client, gpus: Optional[list]) -> None:
    if not rep.check(bool(gpus), "browse lists GPUs with shared decode measurements "
                                 f"(answered {gpus if gpus is not None else 'nothing'})"):
        return
    rows: list = []
    for gpu in gpus:
        _, page = c.call("/api/bench/browse?view=rows&source=shared&phase=decode"
                         f"&gpu={urllib.request.quote(gpu)}&page_size=200", timeout=120)
        rows.extend((page or {}).get("items") or [])
    groups = candidate_groups(rows)
    rep.note(f"browse: {len(rows)} shared decode rows, "
             f"{len(groups)} (model, gpu, parallel, B, K) groups")
    tried = 0
    for group, _n in groups:
        if tried >= MAX_ESTIMATE_TRIES:
            break
        model, gpu, parallel, b, k = group
        label = f"estimate {model} @{gpu} {parallel or 'tp1'} B={b} K={k}"
        status, est = c.call("/inference/estimate", estimate_request(group))
        if status != 200 or not est:
            rep.note(f"{label}: {status}, trying the next group")
            continue
        keys = estimate_keys(est, gpu)
        held = lake_holds(c, keys)
        if not [t for t, held_it in held.items() if held_it is not None]:
            # Browse answering nothing says nothing about the lookups: it is
            # the same starting deployment, not a try.
            rep.note(f"{label}: browse answered for none of its {len(keys)} keys; "
                     "not a try, next group")
            continue
        tried += 1
        if any(held.values()):
            check_estimate(rep, label, keys, held, est)
            return
        rep.note(f"{label}: the lake holds none of its {len(keys)} priced keys, next group")
    rep.check(False, f"no estimate priced a key the shared lake holds in {tried} "
                     f"answered tries" + ("" if tried else
                     " (nothing the lake could be asked about answered at all)"))


def lake_holds(c: Client, keys: dict) -> dict:
    """For each of `estimate_keys`' keys, whether the shared lake holds a
    row under it (browse's `key` filter), None when browse did not answer.
    Concurrent: one browse read is seconds."""
    def ask(key: dict) -> Optional[bool]:
        path = ("/api/bench/browse?view=rows&source=shared&page_size=1&key="
                + urllib.parse.quote(json.dumps(key)))
        status, page = c.call(path, timeout=120)
        if status == 200 and isinstance(page, dict):
            return int(page.get("total") or 0) > 0
        return None
    with ThreadPoolExecutor(max_workers=6) as pool:
        answers = pool.map(ask, [key for key, _states in keys.values()])
        return dict(zip(keys, answers, strict=True))


#: The Gallery page's axes, as its bundle is built from them: the landing GPU.
GALLERY_AXES = Path(__file__).resolve().parents[1] / "web" / "src" / "gallery" / "axes.json"


def page_frontier_path(landing_gpu: str, defaults: dict) -> str:
    """The `/gallery/frontier` request the Gallery page sends on landing
    (`web/src/pages/Gallery.tsx`): its landing GPU and the floors of
    `/inference/defaults`, explicitly, no draft."""
    query = {"gpu_sku": landing_gpu}
    for name in ("comm_latency_us", "launch_floor_us"):
        if defaults.get(name) is not None:
            query[name] = str(defaults[name])
    return "/gallery/frontier?" + urllib.parse.urlencode(query)


def run_gallery(rep: Report, c: Client, *, lake_serving: bool,
                lake_gpus: Optional[list]) -> None:
    landing = json.loads(GALLERY_AXES.read_text())["landing_gpu"]
    status, defaults = c.call("/inference/defaults", timeout=60)
    # The floors below are the page's request: without them this check would
    # pass while asking for another one.
    if not rep.check(status == 200 and isinstance(defaults, dict),
                     f"/inference/defaults answered (got {status})"):
        return
    path = page_frontier_path(landing, defaults)
    rep.note(f"frontier request (as the page sends it): {path}")
    status, body = c.call(path, timeout=120)
    check_frontier(rep, landing, status, body, lake_serving=lake_serving, lake_gpus=lake_gpus)
    if status != 200:
        return
    t0 = time.time()
    status, _ = c.call_once(path, timeout=60)   # timed: waiting would time the wait
    check_revisit(rep, landing, status, time.time() - t0)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base_url")
    ap.add_argument("--expect-version", default="",
                    help="wait until /inference/version answers this engine hash")
    ap.add_argument("--version-wait", type=float, default=900)
    ap.add_argument("--gallery-wait", type=float, default=600,
                    help="how long a starting deployment may answer \"not yet\" "
                         "(`pending`) before its answer is the verdict")
    ap.add_argument("--insecure", action="store_true", help="skip TLS verification")
    a = ap.parse_args(argv)
    rep = Report(out=lambda s: print(s, flush=True))
    c = Client(a.base_url, a.insecure, out=rep.out)
    if a.expect_version and not rep.check(
            wait_for_version(c, a.expect_version, a.version_wait),
            f"deployed engine {a.expect_version} answers /inference/version"):
        return _summary(rep)
    # From here the deployment is the new engine's, and it may still be
    # starting: one clock for every "not yet" answer the smoke waits out.
    c.ready_by = time.time() + a.gallery_wait
    lake_serving = check_lake(rep, wait_for_lake(c, a.gallery_wait))
    gpus = shared_decode_gpus(c)
    # The landing frontier is the product's first request and the warmest
    # cache after a restart.  Waiting for it also lets the estimate pool leave
    # its boot-time still_computing state before the estimate probe runs.
    run_gallery(rep, c, lake_serving=lake_serving, lake_gpus=gpus)
    run_estimate(rep, c, gpus)
    _, health = c.call("/health", timeout=60)
    check_health(rep, health)
    return _summary(rep)


def _summary(rep: Report) -> int:
    if rep.fails:
        print(f"RESULT FAIL ({len(rep.fails)}):", flush=True)
        for f in rep.fails:
            print(f"  - {f}", flush=True)
        return 1
    print("RESULT OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
