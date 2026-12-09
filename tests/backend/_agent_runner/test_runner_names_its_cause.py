"""A run the agent's own service ended says so, whichever stream drove it.

Every run the runner drives — a generate, a fix, a review, a round inside a
repair campaign — ends on a `done` this module builds, so the question "did
this run fail on its task or on its agent" is answered here once rather than
by each stream remembering to ask. It did not used to be: only the generate
stream stamped it, so a fix run whose model service refused (a quota window,
a rotated key, a 5xx) reached its reader as an unexplained failure carrying
a tail of the CLI's standard error, and a repair campaign built on it had
nothing to carry either.
"""
from __future__ import annotations

import io
import json
import threading

import backend._agent_runner.runner as R
from backend.agents.base import AgentEnd
from backend.agents.kimi import KimiBackend
from tests.backend._agent_runner.test_agent_runner_scrub import (
    _FakeBackend, _FakeProc)

#: kimi-code's words when the account's window is spent, as the CLI prints
#: them on standard error before exiting 1
QUOTA = ("error: failed to run prompt: provider.api_error: 429 You've "
         "reached your 5-hour usage limit.")


class _RefusedBackend(KimiBackend):
    """The real backend whose CLI printed `QUOTA`, so the words are read by
    the patterns that deployment actually classifies with — not by a
    contract a test wrote for itself."""

    def spawn(self, prompt, env=None, workspace=None):
        proc = _FakeProc([], returncode=1)
        proc.stderr = io.StringIO(QUOTA + "\n")
        return proc

    def parse_event(self, evt):
        return []


def _done(monkeypatch, tmp_path, backend):
    monkeypatch.setattr(R, "get_backend", lambda cli: backend)
    frames = list(R.stream_agent_core(
        key="m", prep_result={"prompt": "p", "target_root": str(tmp_path)},
        agent_cli="fake", log_path=str(tmp_path / "log.txt"), log_header="h",
        launch_banner="B", procs_dict={}, locks_lock=threading.Lock(),
        release_fn=lambda k: None,
    ))
    events = [json.loads(f[len("data: "):].strip())
              for f in frames if f.startswith("data: ")]
    return next(e for e in events if e.get("type") == "done")


def test_a_run_its_service_refused_names_the_cause(monkeypatch, tmp_path):
    done = _done(monkeypatch, tmp_path, _RefusedBackend())
    assert done["success"] is False
    assert done["agent_end"] == AgentEnd.AGENT_UNAVAILABLE.value
    # the half a reader acts on: wait for the window, do not edit the spec
    assert done["error_kind"] == AgentEnd.AGENT_UNAVAILABLE.value


def test_a_run_that_failed_at_its_task_names_no_cause(monkeypatch, tmp_path):
    """`FAILED` is the CLI reporting a failure it could not name, and a
    successful run has none: neither tells a reader more than the run's own
    verdict, so neither is published as a cause."""
    done = _done(monkeypatch, tmp_path, _FakeBackend([
        {"type": "done", "success": False, "message": "validate failed"}]))
    assert "error_kind" not in done
    done = _done(monkeypatch, tmp_path, _FakeBackend([
        {"type": "done", "success": True, "agent_end": AgentEnd.OK.value}]))
    assert "error_kind" not in done
