# Scaling is one model-level answer

**Status: implemented.** This is the retirement of the Scaling panel's
per-selection POSTs. The code and tests below are the truth; this file states
the contract and the gates that keep it honest.

The one sentence: **the Scaling panel asks one model-level SOL POST per model,
and every GPU, parallel mode, GPU count, context, batch rung and KV-storage
curve is a view of that answer — no selection state is a request to warm.**

## 1. The one request

The model-level `POST /inference/estimate-parallel-sweep` carries the model,
every shared context, every mode and the model-level knobs. The panel does not
send a GPU series: the server's curated series is part of the answer. The warm
sends the same body (`backend.api.warm.default_scaling_sweep_request`), so one
model is one answer job. For the 63-model corpus that is 63 answer jobs, not
34,020 `model × GPU × mode × degree` POSTs. Canonical walk production is
separate: the same warm ensures the environment bundles those answers project from.
Plan's GPU choice is not a request axis either: the answer already prices every
card, so changing it slices locally rather than re-POSTing the SOL body.
The tab's SOL cache key drops the same measurement-only fields the server's
theory identity drops, so selection-mode and calibration toggles cannot
manufacture a redundant model-level POST.

Two live requests are deliberately outside the warm contract:

* a **measured answer**, sent only while Measured is ticked, narrowed to the
  held context and neither held in the tab nor published;
* a **cloud view**, `/inference/parallel-sweep/frontier`, a stateless slice of
  the model-level answer already on the server.

“One POST” names the model-level SOL answer, not the absence of these live
requests.

The endpoint's JSON response omits `throughput_cloud` to keep the payload
small; the cached/artifact answer keeps it, and the view endpoint slices it.

`/inference/estimate-sweep` remains the Compare page's endpoint and a direct
API surface. It is no longer part of the Scaling panel or its warm. A Compare
row is a user's explicit comparison, not a panel selection whose answer should
already be materialized separately.

## 2. The answer and its local slices

The model-level answer keeps the two existing views of the same cells:

* `throughput_cloud` — every served decode rung, with the deployment's
  prefill attached, exactly as before;
* `by_mode[mode].series[gpu].points[x]` — each point also carries the cell's
  max `sol` row. That row is the object the corresponding cell produced — a
  direct walk or a canonical projection, after any measured fold — not a
  re-derivation.

The panel's KV charts select `by_mode[mode].series[gpu].points[x].sol` for the
chosen GPU / mode / degree and align rows by the context each point states.
Changing a selector changes only that local slice; it sends no request and
reads no other cache entry. A measured answer replaces the Throughput view,
never this SOL answer.

## 3. Artifact shape

`sweep-cache-v2` publishes only the model-level answer entries, compressed:
one top-level entry per warmed model, selected by the entry's value shape.
`steps/` and `projection/` remain machine-local: they are, respectively,
unfinished work and a local acceleration of the canonical SOL pool. A Compare
row answer may share the runtime cache, but the publisher refuses it. The old
`sweep-cache-v1` top-level batch-answer entries are retired with the prefix
change; a new deployment never mistakes an old per-selection document for
this contract.

The canonical SOL pool remains the datum. A model-level answer is a rendered
view with its code trace; it is not a second law, a mapping table, or a new
derivation of any point.

One engine-affecting fix rides with this contract: a direct parallel cell now
carries the same base capacity fields a Context × Batch point carries. Without
that, a model with no canonical record yet would have a model-level answer
whose KV slice was structurally incomplete. The engine version moves, and the
release warm reruns; that is the cost of making the one answer self-contained.

## 4. Gates

* **Warm/serve key parity:** the warm's model-level body and the panel's first
  body derive the same `sweep_cache_key`.
* **No second datum:** the API layer attaches the `by_mode` point's `sol` as
  the very object from the corresponding cell result
  (`tests/backend/api/test_warm_sweeps.py`), and the canonical projection is
  diffed against the direct walk
  (`tests/backend/api/test_shared_sol_walks.py`). The accompanying engine fix
  is stated above.
* **One answer job per model:** `warm.scaling_jobs` contains only `parallel`
  jobs (`tests/backend/api/test_warm_sweeps.py`).
* **One model-level SOL POST in the panel:** the Scaling panel contains no
  `/inference/estimate-sweep` request and no `batch_grid`; changing GPU count
  sends nothing. Measured and view requests are live, not warm.
* **Artifact shape:** `sweep-cache-v2`'s shareable tier is compressed, contains
  only model-level parallel answers, and the machine-local projection tier is
  not published (`tests/backend/test_sweep_cache_artifact.py`).

Performance claims are made only from a measured full warm. The target for the
all-model Scaling phase is 10–30 minutes after canonical walks are present;
the release report must state the measured time, the number of model-level
answers stored, and their compressed size.
