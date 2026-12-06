"""What the release entry point runs, in what order, and on what it runs it."""
from __future__ import annotations

import os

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

    monkeypatch.setattr(release, "_load_credentials", lambda: None)
    monkeypatch.setattr(release, "_run", fake_run)
    monkeypatch.setattr(release, "verify", lambda: None)

    release.prepare(7)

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
