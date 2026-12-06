"""What the release entry point runs, in what order, and on what it runs it."""
from __future__ import annotations

import os
import pathlib

import pytest

import scripts.release as release


def test_a_child_imports_the_checkout_being_released(monkeypatch):
    """A child started as `python scripts/<name>.py` puts the script's
    directory on `sys.path`, not the checkout's, so `backend` came from
    whatever the shared venv's editable install points at — another
    worktree, on another branch (2026-12-06: the publish died on an import
    from it; had that code merely differed, the release would have
    published numbers computed by code nobody was releasing)."""
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    env = release._child_env()
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(release.ROOT)
    assert "/somewhere/else" in env["PYTHONPATH"].split(os.pathsep)


def test_a_release_publishes_direct_unless_told_to_keep_the_proxy(monkeypatch):
    """The box's proxy is for the general internet; through it the 126 MB
    SOL artifact uploaded at ~17 KB/s against ~1-4.5 MB/s direct."""
    monkeypatch.setattr(release, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.delenv("HA_RELEASE_PROXY", raising=False)
    release._load_credentials()
    assert "https_proxy" not in os.environ
    assert "HTTP_PROXY" not in os.environ
    assert "HTTPS_PROXY" not in release._child_env()

    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    monkeypatch.setenv("HA_RELEASE_PROXY", "keep")
    release._load_credentials()
    assert os.environ["https_proxy"] == "http://127.0.0.1:7890"


def test_prepare_warms_then_publishes_then_prunes(monkeypatch):
    calls = []

    def fake_run(command, env=None):
        calls.append((command, env))

    probed = []
    monkeypatch.setattr(release, "_load_credentials", lambda: None)
    monkeypatch.setattr(release, "_run", fake_run)
    monkeypatch.setattr(release, "verify", lambda: None)
    monkeypatch.setattr(release, "_gallery_entries_can_ship", probed.append)

    release.prepare(7)

    # What a release can publish of the Gallery cache is settled before the
    # warm, not after it: the question takes minutes and the warm hours.
    assert probed == [release._cache_dir(
        "HA_GALLERY_CACHE_DIR",
        str(pathlib.Path.home() / ".cache" / "huggingarch" / "gallery"))]
    # The warm is the first step: a partial bundle is grown by the warm
    # itself now (`SolPool.write` keeps what it holds and adds what it is
    # offered), not by a migration run before it.
    first = calls[0]
    assert first[0][1:3] == ["-m", "backend.warm_caches"]
    assert "--batch-only" not in first[0]
    assert "--nice" in first[0] and "0" in first[0]
    assert first[1] == {
        "HA_SWEEP_CACHE_DIR": "/tmp/huggingarch-release-sweep"
    }
    # The prune is last: the publish has shipped the live bundles, and what
    # it deletes is this box's disk (`scripts/release.prepare`).
    assert calls[-1][0][1] == "scripts/prune_sol_pool.py"
    assert [command[1] for command, _env in calls[1:-1]] == [
        "scripts/publish_sol_pool.py",
        "scripts/publish_gallery_cache.py",
        "scripts/publish_sweep_cache.py",
    ]


def _gallery_dir(root, traces: list[str]):
    """A Gallery cache holding one entry per trace, written through the
    tier's own backend so the entries are the shape the publisher reads
    (`GALLERY_CACHE.files`): a value and the id of the code trace it was
    computed under (`measure.cache.TRACE_FIELD`)."""
    from backend.gallery_cache_artifact import GALLERY_CACHE
    from backend.measure.cache import TRACE_FIELD

    disk = GALLERY_CACHE.entries[0].disk(root)
    for index, trace in enumerate(traces):
        disk.put(f"entry-{index}",
                 {TRACE_FIELD: trace, "value": {"params": index + 1}})
    return root


def test_a_gallery_cache_this_release_cannot_publish_says_so_before_the_warm(
        tmp_path):
    """An entry naming a trace this machine does not keep is refused by the
    whole archive, and the cache keeps every generation's entries — so the
    refusal is about entries this release did not write. On 2026-12-06 it
    stopped the publish after a 6h45m warm (441 entries, seven
    generations); the probe asks in minutes."""
    from backend.code_trace.provider import TRACES, provider

    # A trace this machine keeps, kept the way one comes to be kept: a
    # writer stores it beside the entry it computed (`SolPool.write`,
    # `measure.cache`). The orphan below is one no writer here ever stored.
    kept = TRACES.put(provider().trace())
    release._gallery_entries_can_ship(_gallery_dir(tmp_path / "kept", [kept]))

    orphan = _gallery_dir(tmp_path / "orphan", [kept, "0123456789abcdef"])
    with pytest.raises(ValueError, match="does not keep"):
        release._gallery_entries_can_ship(orphan)


def test_an_empty_gallery_cache_is_nothing_for_the_probe_to_prove(tmp_path):
    """The warm writes the entries, so a cache with none is not a release
    this probe should stop; a publish of nothing fails on its own terms."""
    release._gallery_entries_can_ship(tmp_path / "absent")
    (tmp_path / "empty").mkdir()
    release._gallery_entries_can_ship(tmp_path / "empty")
