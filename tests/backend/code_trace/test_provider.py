"""The one code-trace provider: the engine's global code hash, as every
cached value's trace (`backend.code_trace.provider`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from backend.code_trace.engine_hash import engine_code_version
from backend.code_trace.provider import (
    ENGINE_ITEM, Trace, TraceStore, provider, recording, run_recorded)


def test_the_trace_is_the_engine_code_hash():
    """Every value of one engine version names one item: that engine's
    hash, read where the trees own it."""
    trace = provider().trace()
    assert trace.items == ((ENGINE_ITEM, engine_code_version()),)
    assert provider().valid(trace)
    assert not provider().valid(Trace(((ENGINE_ITEM, "old"),)))


def test_a_trace_round_trips_through_its_content_address():
    trace = provider().trace()
    encoded = json.dumps(trace.to_json())
    read = Trace.from_json(json.loads(encoded))
    assert read == trace and read.id == trace.id


def test_trace_bodies_persist_by_content_id(tmp_path):
    store = TraceStore(str(tmp_path))
    trace = provider().trace()

    tid = store.put(trace)
    fresh = TraceStore(str(tmp_path))
    assert fresh.get(tid) == trace
    assert fresh.get("not-a-trace") is None


def test_recording_and_run_recorded_name_the_global_trace():
    with recording() as rec:
        pass
    assert rec["trace"] == provider().trace()

    value, trace = run_recorded(lambda x: x + 1, 1)
    assert value == 2
    assert trace == provider().trace()


def _asked(tmp: Path, name: str, source: str) -> str:
    """What a fresh process prints when it runs `source` (indented into a
    script of its own, so a body of several lines reads as written)."""
    script = tmp / f"ask_{name}.py"
    script.write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
        + textwrap.dedent(source).strip() + "\n", encoding="utf-8")
    env = dict(os.environ)
    out = subprocess.run([sys.executable, str(script)], cwd=tmp, env=env,
                         capture_output=True, text=True, timeout=300,
                         check=False)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout.strip().splitlines()[-1]


def test_a_reader_that_never_imported_the_engine_answers_the_same_hash(
        tmp_path):
    """The SOL pool and the result caches are read by processes that import
    neither `backend.fingerprint` nor the engine trees — a pool tool
    (`scripts/prune_sol_pool.py`), a one-off script. `GlobalHash` reads the
    hash where the engine trees own it (`engine_hash`), so such a process
    judges a warmed record by the same answer as the server. One that could
    not say what engine code it runs would read every record of a freshly
    warmed pool as stale, and silently: a release's prune refused with
    "warm this code first" on 2026-12-06 against a pool whose 3369 bundles
    were all current.

    Two routes, so the pair cannot agree by sharing a producer: the
    provider's own trace in a process that imported nothing, and
    `fingerprint.engine_code_version` — the name every cache key is built
    from — in a process that imported the engine."""
    bare = _asked(tmp_path, "bare", """
        from backend.code_trace.provider import ENGINE_ITEM, provider
        trace = provider().trace()
        assert trace.items[0][0] == ENGINE_ITEM, trace.items
        print(trace.items[0][1])
    """)
    keyed = _asked(tmp_path, "keyed", """
        from backend.fingerprint import engine_code_version
        print(engine_code_version())
    """)
    assert bare == keyed
    assert len(bare) == 16 and bare.isalnum(), bare


def test_the_engine_hash_does_not_hash_its_own_hasher():
    """`engine_hash` lives next door to the trees it reads, and only the
    trees are in the hash: were this package to enter it, every edit to the
    recording machinery would move the engine version and with it the
    release's artifact paths (`serving-law-v15/<engine_version>/…`)."""
    from backend.code_trace import engine_hash

    hashed = list(engine_hash.engine_files((".py",)))
    assert hashed, engine_hash.TREES
    assert not [p for p in hashed if "code_trace" in p.parts], hashed[:3]


def test_an_engine_tree_that_is_not_there_is_refused(monkeypatch, tmp_path):
    """A hash of nothing is an answer: `rglob` of a missing directory
    yields nothing, and `e3b0c44…` would read every warmed record as stale
    just as quietly as the stand-in this module replaced."""
    from backend.code_trace import engine_hash

    monkeypatch.setattr(engine_hash, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="not there"):
        list(engine_hash.engine_files((".py",)))
    (tmp_path / engine_hash.TREES[0]).mkdir()
    (tmp_path / engine_hash.TREES[1]).mkdir()
    engine_hash.code_chunks.cache_clear()
    try:
        with pytest.raises(ValueError, match="no engine source"):
            engine_hash.code_chunks()
    finally:
        engine_hash.code_chunks.cache_clear()
