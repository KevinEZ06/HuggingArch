"""The global-only code trace provider."""
from __future__ import annotations

import json

from backend.code_trace.provider import (
    ENGINE_ITEM, Trace, TraceStore, provider, recording, run_recorded,
    use_engine_code_version,
)


def test_the_trace_is_the_engine_code_hash():
    use_engine_code_version(lambda: "engine-version")
    trace = provider().trace()
    assert trace.items == ((ENGINE_ITEM, "engine-version"),)
    assert provider().valid(trace)
    assert not provider().valid(Trace(((ENGINE_ITEM, "old"),)))


def test_a_trace_round_trips_through_its_content_address():
    use_engine_code_version(lambda: "engine-version")
    trace = provider().trace()
    encoded = json.dumps(trace.to_json())
    read = Trace.from_json(json.loads(encoded))
    assert read == trace and read.id == trace.id


def test_trace_bodies_persist_by_content_id(tmp_path):
    store = TraceStore(str(tmp_path))
    use_engine_code_version(lambda: "engine-version")
    trace = provider().trace()

    tid = store.put(trace)
    fresh = TraceStore(str(tmp_path))
    assert fresh.get(tid) == trace
    assert fresh.get("not-a-trace") is None


def test_recording_and_run_recorded_name_the_global_trace():
    use_engine_code_version(lambda: "engine-version")
    with recording() as rec:
        pass
    assert rec["trace"] == provider().trace()

    value, trace = run_recorded(lambda x: x + 1, 1)
    assert value == 2
    assert trace == provider().trace()
