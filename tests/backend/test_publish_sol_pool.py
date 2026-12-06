import tarfile
import json

import pytest

from scripts.publish_sol_pool import build
from backend.inference.sol_data import ServingLawPool


@pytest.fixture
def every_bundle_live(monkeypatch):
    """These tests pin the archive's FORMAT on hand-made bundles; which
    bundles ship (`ServingLawPool.liveKeys`) is
    `test_sol_pool_prune.test_publish_ships_only_live_bundles`'s."""
    monkeypatch.setattr(ServingLawPool, "liveKeys", lambda self: {
        path.name for path in self.root.glob("*/*")})


def test_sol_artifact_is_digestable_and_keeps_bundle_files(tmp_path,
                                                         every_bundle_live):
    root = tmp_path / "sol"
    bundle = root / "ab" / "bundle"
    bundle.mkdir(parents=True)
    (bundle / "manifest.json").write_text("{}", encoding="utf-8")
    (bundle / "records-00000.jsonl").write_text("{}\n", encoding="utf-8")
    archive = tmp_path / "pool.tar.gz"

    assert build(root, archive) == 1
    with tarfile.open(archive, "r:gz") as tar:
        assert tar.getnames() == [
            "sol", "sol/ab", "sol/ab/bundle",
            "sol/ab/bundle/manifest.json",
            "sol/ab/bundle/records-00000.jsonl",
        ]


def test_global_trace_bodies_ship_as_pool_files(tmp_path, every_bundle_live):
    """Every record of a global-mode pool names the one engine trace, so a
    bundle's `traces.json` is a few bytes and ships verbatim. The archive
    once factored those bodies into a shared table (a functions-mode pool
    held gigabytes of per-record inventories); with one trace there is
    nothing to factor."""
    root = tmp_path / "sol"
    first = root / "ab" / "first"
    second = root / "cd" / "second"
    for bundle, body in ((first, {"trace1": [["<engine>", "engine-1"]]}),
                         (second, {"trace2": [["<engine>", "engine-1"]]})):
        bundle.mkdir(parents=True)
        (bundle / "manifest.json").write_text("{}", encoding="utf-8")
        (bundle / "traces.json").write_text(json.dumps(body),
                                            encoding="utf-8")
    archive = tmp_path / "pool.tar.gz"

    assert build(root, archive) == 2
    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()
        body = json.loads(tar.extractfile("sol/ab/first/traces.json").read())
    assert "sol/cd/second/traces.json" in names
    assert body == {"trace1": [["<engine>", "engine-1"]]}
    assert "sol/traces-table.json" not in names
    assert "sol/trace-blocks.json" not in names
    assert not [name for name in names if name.endswith("traces.refs.json")]
