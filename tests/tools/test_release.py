"""What the release entry point runs, in what order."""
from __future__ import annotations

import scripts.release as release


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
