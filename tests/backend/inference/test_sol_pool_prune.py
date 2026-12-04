"""What a release ships and keeps of the SOL pool: the bundles this code
reads (`ServingLawPool.liveKeys`) — current environment bundles and the
content they link — and nothing else. A release pool keeps every earlier
schema's bundles under keys no reader asks for (13 GB of v1–v12 on the
release box, 2026-12-04), and the publisher used to ship them all."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from backend.code_trace.provider import recording
from backend.inference.sol_data import (ServingLawPool, ServingWalkFacts,
                                        walkRecordSchema)
from backend.sol_pool_artifact import _expand_traces
from backend.inference.sol_pool import SolPool
from backend.measure.scope import of_walk


def _identity(card: str):
    return of_walk("v", model="m/x", layout=None, card=card,
                   precision="shipped", pp_stage=None, anchor={})


def _metadata(schema: str) -> dict:
    return {"recordSchema": schema,
            "facts": ServingWalkFacts.producer().to_json(),
            "layoutsByCard": {"H100-SXM": [{}]},
            "viewLayoutsByCard": {"H100-SXM": [{}]}}


@pytest.fixture
def pool(tmp_path):
    """A current environment bundle linking one content bundle, an orphan
    content bundle, and an earlier schema's environment bundle."""
    bare = SolPool(tmp_path)
    content, orphan = _identity("domain:a"), _identity("domain:b")
    current, stale = _identity("cc=90"), _identity("old-class")
    # The shapes the pool itself writes (`ServingLawPool._linked`): a
    # content record holds the law under "walk", an environment record
    # links it and holds that environment's card facts.
    law = {"parallel": {}, "walk": {"schema": walkRecordSchema,
                                    "phases": {}}}
    link = {"parallel": {}, "link": content.key,
            "cards": {"capacity": [{"gpu_sku": "H100-SXM"}]}}
    with recording():
        assert bare.write(content, [("law", law)])
        assert bare.write(orphan, [("law", law)])
        assert bare.write(current, [("law", link)],
                          metadata=_metadata(walkRecordSchema))
        assert bare.write(stale, [("law", {"parallel": {}})],
                          metadata=_metadata("serving-law-v9"))
    return ServingLawPool(bare), {"content": content.key,
                                  "orphan": orphan.key,
                                  "current": current.key,
                                  "stale": stale.key}


def test_only_current_bundles_and_their_content_are_live(pool):
    laws, keys = pool
    with recording():
        assert laws.liveKeys() == {keys["current"], keys["content"]}


def test_prune_deletes_what_no_reader_asks_for(pool):
    laws, keys = pool
    with recording():
        assert laws.prune() == (2, 2)
    left = {path.name for path in Path(laws.root).glob("*/*")}
    assert left == {keys["current"], keys["content"]}


def test_prune_is_refused_before_this_code_has_warmed(tmp_path):
    bare = SolPool(tmp_path)
    with recording():
        assert bare.write(_identity("old-class"), [("law", {})],
                          metadata=_metadata("serving-law-v9"))
        with pytest.raises(ValueError, match="warm this code first"):
            ServingLawPool(bare).prune()
    assert list(Path(tmp_path).glob("*/*"))


def test_a_bundle_no_record_reads_out_of_is_not_live(pool, monkeypatch):
    """An earlier ENGINE version's bundle: its manifest is this schema's
    (the manifest states the record schema and the producer's facts, and
    neither moves with the engine) while its records answer only the code
    that computed them (`SolPool.record`). Live by the manifest alone it
    would ship whole, with the content it links pruned beside it — because
    no record of it could name that content. The reader is the judge."""
    laws, keys = pool
    stale = _identity("cc=100")
    with recording():
        assert laws.pool.write(
            stale, [("law", {"parallel": {}, "link": keys["content"]})],
            metadata=_metadata(walkRecordSchema))
        assert stale.key in laws.liveKeys()
        # Every record of it reads as a miss, as a changed trace makes it.
        monkeypatch.setattr(
            laws.pool, "records",
            lambda key: iter(()) if key == stale.key else [])
        live = laws.liveKeys()
    assert stale.key not in live, "a bundle nothing reads out of was live"


def test_publish_ships_only_live_bundles(pool, tmp_path):
    import tarfile

    from scripts.publish_sol_pool import build

    laws, keys = pool
    archive = tmp_path / "pool.tar.gz"
    # As the release script runs it: no recording open.
    assert build(Path(laws.root), archive) == 2
    with tarfile.open(archive, "r:gz") as tar:
        shipped = {Path(name).parts[2] for name in tar.getnames()
                   if len(Path(name).parts) > 2}
    assert shipped == {keys["current"], keys["content"]}
    # Oracle, by the reader rather than the directory: install the archive
    # and every record of every shipped bundle reads back.
    installed = tmp_path / "installed"
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(installed, filter="data")
    _expand_traces(installed / "sol")
    there = ServingLawPool(SolPool(installed / "sol"))
    with recording():
        for key in there.pool.bundleKeys():
            ids = there.pool.recordIds(key) or ()
            assert ids, f"{key}: shipped with no record"
            for recordId in ids:
                assert there.record(key, recordId) is not None, (
                    f"{key}/{recordId}: shipped and unreadable")
