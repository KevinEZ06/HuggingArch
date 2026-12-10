"""Two generations of a real pool, compared by the law each record states.

The pool a release ships is written through `ServingLawPool`, which holds a
layout's laws once under `domain:<digest of those laws>` and leaves every
environment that answers them alike a LINK to it. That shape is the whole
difficulty, and a test on bare `SolPool` bundles sees none of it:

* a link record states the content bundle's key, engine version included,
  so its bytes move on every release whatever the law did — compared as a
  law, every linked layout of every model reads "moved";
* a content bundle's key carries the digest of the laws in it, so a moved
  law lands under a key that never existed — compared under that key, a
  moved law reads "gone" and "new" instead;
* a law counted in both places is counted twice.

So the fixtures here write through `ServingLawPool`, in two generations
under two engine versions, and assert the classification a release note
reads.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.code_trace.provider import recording
from backend.inference.sol_data import (ServingLawPool, ServingWalkFacts,
                                        measureViewRecordName,
                                        walkRecordSchema)
from backend.inference.sol_pool import SolPool
from backend.measure.scope import of_walk
from tools.sol_formula_diff import diff, report

CARD = "cc=90-device=cuda"


def _identity(version: str, card: str = CARD):
    return of_walk(version, model="m/x", layout=None, card=card,
                   precision="shipped", pp_stage=None,
                   anchor=ServingWalkFacts.producer().to_anchor())


def _law(parallel: dict, *, served: float, domain: list) -> dict:
    """One layout's served law, as a producer writes it: the card facts live
    in the environment's record, the law itself in the content bundle."""
    phase = {"law": {"t_sol_s": served}, "cardDomain": domain,
             "dispatchDomain": [], "domain": [], "draftDomain": []}
    return {"parallel": parallel,
            "walk": {"schema": walkRecordSchema,
                     "phases": {"prefill": dict(phase),
                                "decode": dict(phase)},
                     "cards": {"capacity": [{"gpu_sku": "H100-SXM",
                                             "context": 8192}]}}}


def _generation(root: Path, version: str, laws: dict) -> ServingLawPool:
    pool = ServingLawPool(SolPool(root))
    with recording():
        assert pool.write(_identity(version), list(laws.items()))
    return pool


def _pools(tmp_path: Path, old: dict, new: dict):
    _generation(tmp_path / "old", "engine-1", old)
    _generation(tmp_path / "new", "engine-2", new)
    return tmp_path / "old", tmp_path / "new"


def test_a_law_two_generations_hold_alike_is_not_moved(tmp_path):
    kept = _law({"tp": 1}, served=1.0, domain=[])
    old, new = _pools(
        tmp_path,
        {"a": kept, "b": _law({"tp": 2}, served=2.0, domain=[])},
        {"a": kept, "b": _law({"tp": 2}, served=9.0, domain=[])})

    (found,) = diff(old, new).values()
    assert found["same"] == ["a"], "the unchanged law did not read unchanged"
    assert found["moved"] == ["b"], (
        "a link's bytes name the engine, and only the law moved here")
    assert found["new"] == [] and found["gone"] == []


def test_a_law_whose_decisions_moved_is_moved_not_new(tmp_path):
    """The content bundle's key holds the digest of its laws, so this law's
    new decisions put it under a key that never existed. It is still the
    same deployment's law: moved, not gone plus new."""
    old, new = _pools(
        tmp_path,
        {"a": _law({"tp": 1}, served=1.0, domain=[])},
        {"a": _law({"tp": 1}, served=1.0, domain=[{"holds": "cc>=100"}])})

    (found,) = diff(old, new).values()
    assert found["moved"] == ["a"]
    assert found["new"] == [] and found["gone"] == [] and found["same"] == []


def test_a_layout_the_environment_holds_is_compared_as_its_own_kind(tmp_path):
    """A pipelined layout's rows are one stage's, so its record stays in the
    environment's bundle with the card's facts beside it. Its bytes are a
    law AND those facts, so it is compared apart from the laws — and never
    counted as a link, which is what a reader of the counts needs to see."""
    old, new = _pools(
        tmp_path,
        {"a": _law({"tp": 1, "pp": 2}, served=1.0, domain=[])},
        {"a": _law({"tp": 1, "pp": 2}, served=7.0, domain=[])})

    (found,) = diff(old, new).values()
    assert found["moved"] == [] and found["same"] == []
    assert found["new"] == [] and found["gone"] == []
    assert found["held_moved"] == ["a"], "the inline record was not compared"
    assert found["links"] == [], "an inline record is no link"


def test_a_link_is_counted_and_never_read_as_a_law(tmp_path):
    """The link's bytes name the content bundle's key, engine version and
    all: in two generations they always differ. Counted as links, they must
    not appear among the laws that moved — which is how a whole corpus once
    read as "everything moved"."""
    kept = _law({"tp": 1}, served=1.0, domain=[])
    old, new = _pools(tmp_path, {"a": kept}, {"a": kept})

    (found,) = diff(old, new).values()
    assert found["same"] == ["a"], "the law itself is unchanged"
    assert found["moved"] == [] and found["gone"] == [] and found["new"] == []
    assert found["links"] == [""], "the environment's link went uncounted"
    assert found["held_moved"] == [] and found["held_same"] == []


def test_two_cards_answering_a_layout_otherwise_are_two_laws(tmp_path):
    """One deployment, two content bundles — the cards answer the layout's
    decisions differently. The deployment's laws are compared as a set, so
    the one both generations hold is unchanged and the other moved."""
    here = _law({"tp": 1}, served=1.0, domain=[{"holds": "cc>=90"}])
    there = _law({"tp": 1}, served=2.0, domain=[{"holds": "cc>=100"}])
    moved = _law({"tp": 1}, served=3.0, domain=[{"holds": "cc>=100"}])
    for root, second in ((tmp_path / "old", there), (tmp_path / "new", moved)):
        pool = ServingLawPool(SolPool(root))
        version = "engine-1" if second is there else "engine-2"
        with recording():
            assert pool.write(_identity(version), [("a", here)])
            assert pool.write(_identity(version, card="cc=100-device=cuda"),
                              [("a", second)])

    (found,) = diff(tmp_path / "old", tmp_path / "new").values()
    assert found["same"] == ["a"] and found["moved"] == ["a"]
    assert found["new"] == [] and found["gone"] == []


def _refusal(parallel: dict, *, why: str) -> dict:
    """The same layout, refused on this card: no phase states a card
    decision, so the producer keeps the record in the environment's bundle
    (`ServingLawPool._linked`) — under the record name the layout has
    everywhere."""
    return {"parallel": parallel,
            "walk": {"schema": walkRecordSchema, "refused": why,
                     "phases": {}}}


def test_one_layout_linked_on_one_card_and_inline_on_another(tmp_path):
    """A record's name is a function of its layout, so the layout served
    here and refused there wears one name in both places. Told apart by
    the name, the refusal counts as a link and goes uncompared — 107 such
    records on the release box's pool, every one of them silently."""
    served = _law({"tp": 1}, served=1.0, domain=[])
    for root, why in ((tmp_path / "old", "no card"), (tmp_path / "new", "oom")):
        pool = ServingLawPool(SolPool(root))
        version = "engine-1" if why == "no card" else "engine-2"
        with recording():
            assert pool.write(_identity(version), [("a", served)])
            assert pool.write(_identity(version, card="cc=100-device=cuda"),
                              [("a", _refusal({"tp": 1}, why=why))])

    (found,) = diff(tmp_path / "old", tmp_path / "new").values()
    assert found["same"] == ["a"], "the served law is unchanged"
    assert found["moved"] == []
    assert found["held_moved"] == ["a"], (
        "the refusal of a layout linked elsewhere was not compared")
    assert found["links"] == [""], "the one link went uncounted"


def test_a_measure_table_beside_a_held_law_is_compared_too(tmp_path):
    """A served layout is written as its law plus one record per measure
    view (`sol_law.splitMeasureViews`). When the group stays in the
    environment's bundle — a pipelined layout here — both records are its
    own to compare, and neither is a link."""
    law = _law({"tp": 1, "pp": 2}, served=1.0, domain=[])
    table = {"parallel": {"tp": 1, "pp": 2},
             "walk": {"schema": walkRecordSchema,
                      "phases": {"decode": {"measurePoints": {
                          "views": {"0/0": {"rows": 1}}}}}}}
    view = measureViewRecordName("a", "0/0")
    old, new = _pools(
        tmp_path,
        {"a": law, view: table},
        {"a": _law({"tp": 1, "pp": 2}, served=4.0, domain=[]), view: table})

    (found,) = diff(old, new).values()
    assert found["links"] == [], "nothing here is a link"
    assert sorted(found["held_same"]) == [view], "the table is unchanged"
    assert found["held_moved"] == ["a"], "the held law moved"


def test_a_record_the_shard_cannot_answer_is_named_not_compared(tmp_path):
    """A record the index names and the shard cannot answer is neither a law
    nor a link. Compared by its index digest it would read as a law that
    moved — on the link records, every release. It is named instead."""
    kept = _law({"tp": 1}, served=1.0, domain=[])
    old, new = _pools(tmp_path, {"a": kept}, {"a": kept})
    # The environment bundle's one record is a link; make its bytes
    # unreadable, the index untouched.
    for shard in sorted((new).glob("*/*/records-00000.jsonl")):
        manifest = json.loads(
            (shard.parent / "manifest.json").read_text(encoding="utf-8"))
        if not str(manifest["identity"]["content"]["card"]).startswith(
                "domain:"):
            shard.write_bytes(b"{}")

    (found,) = diff(old, new).values()
    assert len(found["unreadable"]) == 1, found["unreadable"]
    assert found["moved"] == [] and found["held_moved"] == []
    assert found["same"] == ["a"], "the law itself still compares"


def test_the_report_counts_what_moved(tmp_path, capsys):
    old, new = _pools(
        tmp_path,
        {"a": _law({"tp": 1}, served=1.0, domain=[]),
         "b": _law({"tp": 2}, served=2.0, domain=[])},
        {"a": _law({"tp": 1}, served=1.0, domain=[]),
         "b": _law({"tp": 2}, served=5.0, domain=[])})

    assert report(old, new, show=True) == 1
    printed = capsys.readouterr().out
    assert "m/x: 1 unchanged · 1 moved" in printed
    assert "moved: b" in printed
    assert "1 unchanged (50.0%)" in printed
    assert "links compared nowhere" in printed
