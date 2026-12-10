"""`/health`'s build report: the transformers version and commit time the
top bar shows."""
from __future__ import annotations

import subprocess
from pathlib import Path

import transformers

from backend.api import _app


def test_the_report_names_the_transformers_this_process_imported():
    # A second route: the imported module's own version, not package metadata.
    assert _app._build_report()["transformers"] == transformers.__version__


def test_the_deploy_stamp_wins_over_git(monkeypatch):
    monkeypatch.setenv("HA_GIT_COMMITTED_AT", "2026-12-02T10:00:00+00:00")
    assert _app._committed_at() == "2026-12-02T10:00:00+00:00"


def test_a_checkout_reads_its_head_commit_time(monkeypatch):
    monkeypatch.delenv("HA_GIT_COMMITTED_AT", raising=False)
    root = Path(_app.__file__).resolve().parents[2]
    head = subprocess.run(["git", "show", "-s", "--format=%cI", "HEAD"], cwd=root,
                          capture_output=True, text=True, check=True).stdout.strip()
    assert _app._committed_at() == head


def test_health_carries_the_build(monkeypatch):
    from fastapi.testclient import TestClient
    body = TestClient(_app.app).get("/health").json()
    assert body["detail"]["build"] == _app._build_report()
