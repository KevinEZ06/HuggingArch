"""One table of what `offers_component` must be after a sequence of writes.

The field says whether a user's record offers a module of its own or a plain
model (migration 0029). It is sticky — a write that names none leaves the
standing value — and that rule is implemented twice: once in SQL for the
hosted tier, once in `backend/spec_worker/records.py` for the host-local
store. A rule written twice owes a cross-check, so the expectations live
here, once, and both backends are driven through them: the hosted suite in
`tests/supabase/test_generation_rpcs.py`, the local store in
`tests/backend/spec_worker/test_records.py`.

The writes are named abstractly because the two tiers reach them by
different means (an RPC call against Postgres; a function call against a
directory), and both tiers answer them — including the two the local store
answers with "no record", which it is asked to prove rather than being
excused from.
"""
from __future__ import annotations

from dataclasses import dataclass

#: A write of the record's bundle (`spec_yaml` + `new_component_yamls`),
#: declaring what that bundle offers. `None` = this write names none.
RECORD = "record"
#: The same, for a run the engine blocked: it writes a pending record.
RECORD_PENDING = "record_pending"
#: A pending record becoming the working candidate. Moves a bundle, so it
#: moves what the bundle offers.
PROMOTE = "promote"
#: Agent Fix's bundle PATCH: writes the bundle and names no component.
UPDATE_SPEC = "update_spec"

#: What the local store holds when the writes left it no record at all.
NO_RECORD = "<no record>"


@dataclass(frozen=True)
class Case:
    """`writes` in order; then `offers_component` must read `hosted` on the
    hosted tier and `local` on the host-local store. The two differ only
    where the local store has no such state to begin with — it keeps one
    record per (owner, model) and nothing there is ever pending — and the
    difference is asserted, not skipped."""
    name: str
    writes: tuple[tuple[str, str | None], ...]
    hosted: str | None
    local: str | None


MODULE = "sliding_window_gate"

CASES = (
    # First is the case the default test set runs, so it is the one that goes
    # red when the rule regresses: stickiness is what a careless write breaks.
    Case("a later turn naming none leaves the module standing",
         ((RECORD, MODULE), (RECORD, None)), MODULE, MODULE),
    Case("promoting onto a standing record moves what it offers there",
         ((RECORD, None), (RECORD_PENDING, MODULE), (PROMOTE, None)),
         MODULE, None),
    Case("the turn that writes a module declares it",
         ((RECORD, MODULE),), MODULE, MODULE),
    Case("a turn that writes a model declares nothing",
         ((RECORD, None),), None, None),
    Case("a fix's bundle PATCH leaves it standing",
         ((RECORD, MODULE), (UPDATE_SPEC, None)), MODULE, MODULE),
    Case("a module blocked on its first turn is born one",
         ((RECORD_PENDING, MODULE),), MODULE, NO_RECORD),
    Case("promoting a blocked module keeps it a module",
         ((RECORD_PENDING, MODULE), (PROMOTE, None)), MODULE, NO_RECORD),
    Case("a model stays a model through every one of those writes",
         ((RECORD, None), (UPDATE_SPEC, None)), None, None),
    # The same question from the other side: a bundle that declares nothing,
    # promoted onto a record that offers a module. "Names none" has to mean
    # the same thing here as it does in `record_generation`, or the two
    # paths answer one question in opposite directions.
    Case("promoting a bundle that declares none leaves the module standing",
         ((RECORD, MODULE), (RECORD_PENDING, None), (PROMOTE, None)),
         MODULE, MODULE),
    Case("a second blocked turn naming none leaves the module standing",
         ((RECORD_PENDING, MODULE), (RECORD_PENDING, None)), MODULE, NO_RECORD),
)
