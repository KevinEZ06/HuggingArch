"""Work orders for the fix-run tests, built through the real producers.

A test that wants "a fix run opened on a NO_PASS review" says
`review_order(report)` rather than assembling `Item`s by hand, so the
producers (`backend.spec_worker.work_order`) stay the only place that
decides what a review row, a re-check or a PR comment turns into.
"""
from __future__ import annotations

from typing import Optional, Sequence

from backend.spec_worker.outcome import GenerationStatus
from backend.spec_worker.work_order import (
    Item,
    Read,
    Producers,
    WorkOrder,
    from_load_refusals,
    from_owner_note,
    from_recheck,
    from_review,
    pr_item,
    resolve,
)

#: A record a review can be about: it loads, and nothing is pending on it.
RECORD = {"id": "rec-1", "model_id": "acme/Foo", "status": "generated",
          "spec_yaml": "a: 1", "new_component_yamls": []}


def producers(*, record: dict = RECORD, load_errors: Sequence[str] = (),
              latest_review: Optional[dict] = None,
              review_items: Optional[Read] = None,
              pr_items: "Read | Sequence[Item]" = (),
              owner_note: str = "", owner_handle: str = "") -> Producers:
    """Every producer wired, so a test says only the ones it is about.

    `latest_review` is the row the reviews reader found (the common case,
    turned into items by the real rule); `review_items` is for the tests
    about the reader itself — a `Read` that says what it could not read."""
    review = (review_items if review_items is not None
              else Read(from_review(latest_review, record=record)))
    return Producers(
        load_errors=lambda: load_errors,
        review_items=lambda: review,
        pr_items=lambda: (pr_items if isinstance(pr_items, Read)
                          else Read(tuple(pr_items))),
        owner_note=owner_note,
        owner_handle=owner_handle,
    )


def no_pass(report: str, *, review_id: str = "rev-1", **extra) -> dict:
    return {"id": review_id, "verdict": "no_pass", "report": report, **extra}


def review_order(report: str, *, review_id: str = "rev-1",
                 record: dict = RECORD) -> WorkOrder:
    """The order a NO_PASS review row produces."""
    return WorkOrder.of(from_review(no_pass(report, review_id=review_id),
                                    record=record))


def refusal_order(*errors: str) -> WorkOrder:
    """The order the refusals of a record that will not load produce."""
    return WorkOrder.of(from_load_refusals(errors))


def recheck_order(*errors: str) -> WorkOrder:
    """The order a `needs_repair` record's stored re-check errors produce."""
    return WorkOrder.of(from_recheck(
        {"status": GenerationStatus.NEEDS_REPAIR,
         "repairable_errors": list(errors)}))


def pr_order(*comments: tuple) -> WorkOrder:
    """The order unresolved PR change requests produce, as (author, body)."""
    return WorkOrder.of(pr_item(author, body) for author, body in comments)


def note_order(note: str, *, who: str = "") -> WorkOrder:
    """The order the record owner's own instruction produces."""
    return WorkOrder.of(from_owner_note(note, who=who))


def resolved(record: dict = RECORD, *, settled: frozenset = frozenset(),
             **kw) -> WorkOrder:
    """`resolve` with every producer wired (`producers`); `settled` is what
    an earlier round of a repair campaign already answered."""
    return resolve(record, producers(record=record, **kw), settled=settled)
