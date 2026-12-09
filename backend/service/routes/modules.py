"""Account module routes — "my modules".

Two kinds of thing are mine, read from their own owners and neither derived
from the other:

* A **variant**: a named, user-saved parameterization of a library
  component — the Playground saves an edited column (`component` + the
  column's resolved own dims, tuned under `base_model_id`) here, and later
  uses it as a compare entry; dims come from this row, never guessed.
* An **own-graph module**: one of my spec records whose bundle declares the
  component it offers (`offers_component`, migration 0029). Its graph is a
  component yaml in that record, and its dims are its host's.

They answer under separate keys and every row says its `kind`, so no
consumer has to guess from which fields are present. `?component=` names a
library component, so it selects variants only.

Login required; every query pins the caller's user_id (service role
bypasses RLS, so ownership is enforced in code, mirroring the other account
routes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from backend.api._app import app
from backend.arch.component_reuse import reusable_components
from backend.arch.loader import get_default_loader
from backend.playground.module_bench import _is_contract_dim, list_library_components
from backend.service import auth as _auth
from backend.service import module_variants as _mv
from backend.service import spec_generations as _gens
from backend.service.routes.spec import user_model_record
from backend.spec_worker import records as _records
from backend.spec_worker.describe_target import DescribeTarget


class ModuleVariantCreate(BaseModel):
    component: str
    name: str = Field(min_length=1, max_length=80)
    dims: Dict[str, int]
    base_model_id: Optional[str] = None

    @field_validator("component")
    @classmethod
    def _known_component(cls, v: str) -> str:
        names = {c["name"] for c in list_library_components()}
        if v not in names:
            raise ValueError(f"unknown library component: {v!r}")
        return v

    @field_validator("dims")
    @classmethod
    def _sane_dims(cls, v: Dict[str, int]) -> Dict[str, int]:
        if not v or len(v) > 64:
            raise ValueError("dims must be 1..64 entries")
        for k, n in v.items():
            if _is_contract_dim(k):
                raise ValueError(f"{k!r} is a shared-contract dim, never a variant dim")
            if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
                raise ValueError(f"dims[{k!r}] must be a positive int")
        return v


class ModuleVariantPatch(BaseModel):
    name: str = Field(min_length=1, max_length=80)


#: What each row of "my modules" is. A variant's dims are its own; an
#: own-graph module's are its host's.
KIND_LIBRARY_DIMS = "library_dims"
KIND_OWN_GRAPH = "own_graph"


@app.get("/api/account/modules")
def list_module_variants(component: Optional[str] = None,
                         user: dict = Depends(_auth.require_user)):
    """My modules: saved dims over a library component, and the modules
    whose graph is mine."""
    user_id = _auth.uid(user)
    rows = _mv.list_for_user(user_id, component=component)
    if rows is None:
        raise HTTPException(status_code=502, detail="could not load the variants")
    answer = {"success": True,
              "variants": [{**r, "kind": KIND_LIBRARY_DIMS} for r in rows]}
    if component is None:
        # `?component=` names a LIBRARY component, which is the one thing a
        # row of this list can never offer — the producer below DROPS a name
        # the library resolves, so the property is enforced where it is
        # relied on rather than inherited from the moment a module was
        # written. The key is then ABSENT rather than empty:
        # an empty `own` has to keep meaning "you have none", because that
        # is what a consumer draws as "no modules of yours to compare".
        # Unhandled on purpose, where it used to be a 502 of its own with
        # the transport failure in the text: the app answers this read, and
        # the same outage behind two doors is one status and one sentence.
        answer["own"] = _own_graph_modules(user_id)
    return answer


def _own_graph_modules(user_id: str) -> list[dict]:
    """The modules of the caller's own, newest host first — one per host,
    read from the records, which is where "this record offers a component"
    is declared.

    One per host and not one per row: a host can hold several records at
    once (a merged one and a newly generated one, a blocked one and its
    repair), but only ONE of them is served from — the row
    `spec_generations.served_row` ranks first — and that is the only record
    whose overlay is ever built. Listing the others would offer the owner a
    chip that no door can bench, and two chips of one name that nothing
    tells apart.

    A name the shared library now resolves is NOT one of them, asked here
    rather than assumed: the describe door refuses such a name when the
    module is written (`component_reuse.reusable_components`), but a record
    outlives that moment — the happy path of this very feature is describe
    -> contribute -> PR merged -> deployed, and then the component IS in
    the library, where library-wins means the walk would resolve the shared
    one anyway. Without asking, the owner would see one name as two chips
    (a library one and "mine"), and the account door would quietly turn the
    library column into a column of their own host.

    A read that failed is said, not drawn as "you have none": this list is
    half of an answer whose other half already refuses to fake an empty
    (the 502 above), and the two halves cannot disagree about what a
    database outage looks like. It raises the records' own
    `SpecGenerationsUnavailable` rather than an HTTP status, because it has
    two readers: this list lets it reach the app's one 503, and the
    comparison catches it and carries a refusal in its payload."""
    library = reusable_components(get_default_loader())
    by_host: dict[str, list[dict]] = {}
    for row in _records.list_for_owner(user_id):
        by_host.setdefault(row["model_id"], []).append(row)
    served = [_gens.served_row(rows) for rows in by_host.values()]
    # `row and` is for the type — a non-empty group always ranks one row.
    offered = [(row, DescribeTarget.of_record(row)) for row in served if row]
    return [{"kind": KIND_OWN_GRAPH, "component": target.component,
             "name": target.component, "host_model_id": row["model_id"],
             # Whether this module can be compared at all, from the owner of
             # "which statuses are served" (`spec_generations.SERVED`): a
             # record that needs repair has no overlay to bench in, and a
             # chip that only says so once it is clicked is a chip that
             # should not have been offered. Not a second decider —
             # `routes/spec.user_model_overlay` still refuses such a record
             # by the same set; this only says it before it is clicked.
             # The raw `status` is NOT published beside it: it would be a
             # second route to the same answer, and a consumer that
             # recomputed "can this be compared" from it would be the one
             # that disagrees the day `SERVED` changes.
             "servable": row["status"] in _gens.SERVED,
             "updated_at": row["created_at"]}
            # Whether a row offers a module is asked of the one builder for
            # a record's target (`DescribeTarget.of_record`), not read off
            # the column here: this list and "my models"
            # (`routes/describe.my_described_models`) are complements — one
            # record belongs to exactly one of them — so a record they read
            # differently is one a person sees twice or not at all. The two
            # readings parted on `""`: a name that is empty is not a name,
            # so truthiness called it a model while the builder calls it a
            # module. Nothing can write one (the describe door's `_NAME`
            # rejects it), and if anything ever does it is now read one way
            # by both lists rather than two.
            for row, target in offered
            if target.is_module and target.component not in library]


def own_modules_by_name(user_id: str) -> dict[str, list[dict]]:
    """The caller's own modules indexed by the name they offer — the public
    face of `_own_graph_modules` for a reader that asks "is this name one of
    mine".

    Several rows under one name are several HOSTS offering it (the list
    answers one row per host), which is the case `resolve_own_module`
    refuses; indexed here rather than in each consumer so that nothing can
    index it to a single row and decide by iteration order.

    Raises the records' own `SpecGenerationsUnavailable`: not knowing which
    modules are mine is not "none of them are"."""
    mine: dict[str, list[dict]] = {}
    for row in _own_graph_modules(user_id):
        mine.setdefault(row["component"], []).append(row)
    return mine


@dataclass(frozen=True)
class OwnModule:
    """One of the caller's own-graph modules, resolved for a bench: the
    component, the host its own record declares, and WHICH record of that
    host answers — the whole of what identifies the answer.

    Resolved here because `_own_graph_modules` is the one producer of "which
    modules are mine, and at which host" — a bench that read the request's
    `model_id` instead would let a caller point their module at a host their
    record does not name, and would answer the same question a second way.

    It names the record rather than carrying the overlay directory:
    building the overlay belongs to the job that reads it, because the job
    re-reads the record by id and judges it again (`routes.spec.overlay_of`
    — `status` is not monotone), so a directory built at the door is built
    from a row that job may not use.

    It carries IDENTITY and never content, and that is load-bearing: this
    value is pickled into the memo key of the call it resolves
    (`api.offload.call_key`), so hanging the judged record itself
    (`routes.spec.ServedRecord`, which holds `spec_yaml`) on it would turn
    the key from an identity into a copy of the bundle."""
    component: str
    host_model_id: str
    #: The caller, because the overlay is theirs: the answer below is
    #: derived from it, and an answer derived from one caller's overlay may
    #: not be served to another from a shared memo.
    user_id: str
    #: WHICH record answers, and at which revision — both published by the
    #: read that CHOSE it (`routes.spec.user_model_record` →
    #: `_served_record`) and not off a second ranked query, which could
    #: rank a different row of the same (user, model). Together they are
    #: what a cached answer of that record is keyed by: the revision alone
    #: is a number two rows of one host can both stand at (it restarts at
    #: 0 on a row inserted beside a frozen one), and their overlay is the
    #: same path.
    record_id: str
    revision: Optional[int]


def resolve_own_module(user_id: str, rows: list[dict]
                       ) -> tuple[Optional[OwnModule], Optional[dict]]:
    """`(own, refusal)` for the rows of `_own_graph_modules`' answer that
    offer ONE module name: the resolved module, or the answer when it
    cannot be served.

    Takes rows rather than a name because the caller has already asked that
    producer which modules are mine — asking it again in here would be the
    same question answered twice, and the branch for "not one of mine"
    would be unreachable from the only caller that has it.

    Takes a LIST of them, and refuses more than one HOST, because nothing
    decides which record is "my `x`" when two models of mine offer that
    name: the describe door refuses a name the shared library already
    resolves (`component_reuse.reusable_components`), not a name another
    record of the same caller offers. Picking a host by iteration order
    would be exactly the silent resolution this plan refuses to make.
    Several rows under ONE host are not ambiguous — only one of them is
    served from, and `spec_generations.served_row` is the rule that says
    which, the same rule the overlay below is built by.

    The host is the record's and never the request's, and the record is the
    one the Inspector's analyze serves that host from
    (`routes.spec.user_model_record`), so one module is one answer wherever
    it is opened."""
    component = rows[0]["component"]
    hosts = sorted({row["host_model_id"] for row in rows})
    if len(hosts) > 1:
        return None, {"success": False, "status": "ambiguous_module",
                      "message": (
            f"More than one of your models offers {component} ("
            + ", ".join(hosts)
            + "), and nothing decides which one it is. Rename the module in "
              "one of them, or ask the agent for it again in the host you "
              "mean to compare.")}
    host = hosts[0]
    # The READ, not the build: this door can be asked again while the bench
    # it started is still running (a bench past its deadline answers 503 and
    # the client re-posts), and the two requests join on one key. The job
    # re-reads this record and judges it again before materializing the
    # overlay, so the door never builds what the running job is reading.
    record, served, refusal = user_model_record(user_id, host)
    if refusal is not None:
        return None, refusal
    if record is None:
        # The record answered `_own_graph_modules`, so this is the gap
        # between the two reads rather than a record that never existed.
        return None, {"success": False, "status": "no_model", "message": (
            f"The host {host} of your module {component} is no longer "
            "served from your records. Open it once to rebuild it.")}
    # Subscripts: `_served_record` publishes both of these for this reader,
    # and they are what the cached answer is keyed by — a `.get` here would
    # fall back to keying by the record's path alone, which is the stale
    # column this whole chain exists to avoid, silently.
    return OwnModule(component=component, host_model_id=host,
                     user_id=user_id, record_id=served["record_id"],
                     revision=served["record_revision"]), None


@app.post("/api/account/modules")
def create_module_variant(body: ModuleVariantCreate,
                          user: dict = Depends(_auth.require_user)):
    row = _mv.create(_auth.uid(user), component=body.component, name=body.name,
                     dims=dict(body.dims), base_model_id=body.base_model_id)
    if row is None:
        raise HTTPException(status_code=502, detail="could not save the variant")
    return {"success": True, "variant": row}


@app.patch("/api/account/modules/{variant_id}")
def update_module_variant(variant_id: str, body: ModuleVariantPatch,
                          user: dict = Depends(_auth.require_user)):
    import uuid as _uuid
    try:
        _uuid.UUID(variant_id)
    except ValueError:
        raise HTTPException(status_code=422, detail="variant_id must be a UUID") from None
    try:
        updated = _mv.update(_auth.uid(user), variant_id, name=body.name)
    except _mv._NameConflict:
        raise HTTPException(status_code=409, detail="a variant with that name already exists") from None
    if updated is None:
        raise HTTPException(status_code=502, detail="could not update the variant")
    if not updated:
        raise HTTPException(status_code=404, detail="variant not found")
    return {"success": True}


@app.delete("/api/account/modules/{variant_id}")
def delete_module_variant(variant_id: str, user: dict = Depends(_auth.require_user)):
    import uuid as _uuid
    try:
        _uuid.UUID(variant_id)
    except ValueError:
        raise HTTPException(status_code=422, detail="variant_id must be a UUID") from None
    deleted = _mv.delete(_auth.uid(user), variant_id)
    if deleted is None:
        raise HTTPException(status_code=502, detail="could not delete the variant")
    if not deleted:
        raise HTTPException(status_code=404, detail="variant not found")
    return {"success": True}
