"""The two record gates, without a walk (docs "Cleanup (batch A)").

A reader of a record's numbers asks `recordOn`: the record states the
card's facts and its laws are right there. A producer that would publish
another environment's laws with its own cards' facts asks only the second
(`servingLawOnCards`). Asking the first of a sibling's record refuses it by
construction — it states another environment's facts — which is how every
sibling read was refused, silently, until batch A: nothing crashed, each
environment walked again. These tests are in the default set because
that failure moves no number.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from backend.arch.eval.domain import CardVocabulary, Dependency
from backend.inference import sol_law
from backend.inference.capacity import OtherCard
from backend.inference.card import Card


def _record(card: str) -> dict:
    """A served law of a walk on Blackwell (it took `cc >= 100`), stating
    the facts of `card` alone."""
    blackwell = Dependency.of(CardVocabulary.capability() >= 100, True)
    phase = {"law": {}, "cardDomain": [blackwell.to_json()],
             "dispatchDomain": [], "domain": [], "draftDomain": []}
    return {"phases": {"prefill": dict(phase), "decode": dict(phase)},
            "cards": {"capacity": [{"gpu_sku": card, "context": 8192,
                                    "max_decode_batch": 8,
                                    "max_prefill_batch": 1}]}}


def test_a_reader_is_refused_a_record_of_another_cards_facts():
    """B300's record is right on B200 (both answer `cc >= 100` alike) but
    states no B200 fact: a reader of numbers is refused; on B300 it reads."""
    record = _record("B300")
    assert sol_law.recordOn(record, Card.of("B300")) is record
    with pytest.raises(OtherCard, match="states no capacity"):
        sol_law.recordOn(record, Card.of("B200"))


def test_a_producer_takes_a_sibling_record_right_on_its_card(monkeypatch):
    """`servingLawOnCards` publishes B300's laws for B200 with B200's own
    facts (the preparation stubbed: no walk), and refuses them for H100,
    whose `cc` 90 answers the walk's decision otherwise. Red if the producer
    asks `recordOn` again — the sibling record states B300's facts only."""
    mine = {"cards": {"capacity": [{"gpu_sku": "B200", "context": 8192,
                                    "max_decode_batch": 4,
                                    "max_prefill_batch": 1}]}}
    monkeypatch.setattr(sol_law, "_capacity_preparation",
                        lambda **_kwargs: None)
    monkeypatch.setattr(sol_law, "_lawCardFacts",
                        lambda *_args, **_kwargs: mine)
    monkeypatch.setattr(sol_law.CapacityKnobs, "from_kwargs",
                        classmethod(lambda cls, *_a, **_k: None))
    record = _record("B300")
    environment = {"config": {}}

    def onCards(gpu):
        return sol_law.servingLawOnCards(
            record, environment, gpu_sku=gpu, outputTokens=256,
            capacityCards=(gpu,), capacityContexts=(8192,))

    law = onCards("B200")
    assert law is not None, "the producer refused a sibling right on B200"
    assert law["cards"] == mine["cards"]
    assert law["phases"] == record["phases"]
    assert sol_law.recordOn(law, Card.of("B200"))["cards"] == mine["cards"]
    assert onCards("H100-SXM") is None
