"""Result caches: a keyed cache over pluggable backends, with single-flight
and a remote tier bound from outside.

Every cached result — the Scaling sweeps, the gallery's entries, the
supported-models list — is held here; no caller hand-rolls a dict, a lock
and an eviction rule:

  * backends: `MemoryBackend` (LRU), `DiskBackend` (content-addressed JSON
    files, oldest-by-mtime evicted by a file-count and a byte budget),
    `TieredBackend` (memory in front of disk), `WriteBehindBackend`
    (a slow store's writes queued on `WRITE_BEHIND`);
  * `KeyedCache` — a keyed cache over a backend, with optional single-flight
    (concurrent misses for one key compute once) and an optional remote tier
    gated per call (`remote_ok`). The remote tier is bound after
    construction (`set_remote`): the service layer binds its Supabase store,
    so this module stays DB-agnostic.

What a cache key is lives beside it: `scope.make_key` (the one key hash) and
`scope.ResultIdentity` (what an estimate's result is a function of); a key is
version-folded by its caller (`backend.fingerprint.result_version` /
`cache_engine_version`), so a data edit lands on a fresh key and no
invalidation pass runs.

The code a value was computed by is the value's own: every entry is stored
with the id of its trace (`backend.code_trace.provider`), the trace body
once beside it (`TRACES`, and the remote tier for a shareable entry). A read
returns a value only while its trace matches this process's global engine
hash. A stale entry reads as a miss, and the recomputed value overwrites it.
Under `GlobalHash` the trace is the code hash the key already carries, so
every stored entry of the current engine is valid. Stdlib only (and
`backend.code_trace`, which is).
"""

from __future__ import annotations

import collections
import gc
import gzip
import io
import json
import logging
import os
import pathlib
import pickle
import queue
import re
import sys
import threading
import types
import zlib
from typing import Any, Callable, FrozenSet, List, Optional, Tuple

from backend.code_trace.provider import TRACES, Trace, provider, recording

_log = logging.getLogger(__name__)

#: The field of a stored entry naming its trace; the value is beside it.
TRACE_FIELD = "__code_trace__"
#: Where a trace body is kept in a remote tier, by id.
REMOTE_TRACE_PREFIX = "code-trace/"


# ---------------------------------------------------------------------------
# Backends. A backend is any object with get(key) / put(key, value) / clear().
# A durable backend behind a hot one (`TieredBackend`) also has nbytes(key):
# a stored value's JSON byte length without reading it, or None — what the
# hot tier is told when the value is promoted.
# ---------------------------------------------------------------------------


def private_copy(value: Any) -> Any:
    """`value` as a caller may mutate it: a memory tier hands out (and keeps)
    the stored object itself, so a caller that writes into a value it got
    from a cache, or put into one, writes into a copy. A pickle round trip —
    the copy `copy.deepcopy` makes, several times faster on the millions of
    small objects a sweep's points are."""
    return pickle.loads(pickle.dumps(value, pickle.HIGHEST_PROTOCOL))


class MemoryBackend:
    """Bounded LRU, in-process. Fast; lost on restart. Thread-safe.

    Bounded by entry count, and with `max_bytes` also by size: a value's
    size is its JSON byte length — the `nbytes` the caller passes when the
    tier behind knows it (`TieredBackend`: a file's length), else measured
    once by serialising it (values must then be JSON-serializable, as
    `DiskBackend`'s are) — and the least recently used entries are evicted
    until the kept ones fit. A value larger than the whole budget is not
    kept in memory at all — a tier behind this one still holds it. The
    budget counts JSON bytes, not the Python objects a value is held as,
    which are several times larger: a caller sizes it with that factor in
    mind, per process that holds one. A tier whose values are working
    objects rather than JSON payloads is given its own rule instead
    (`measure_with`, whose contract is stated at `KeyedCache.__init__`'s
    `size_of`)."""

    def __init__(self, max_entries: int = 256, max_bytes: Optional[int] = None):
        self._max = max_entries
        self._max_bytes = max_bytes
        self._size_of: Callable[[Any], int] = _json_size_of
        self._store: "collections.OrderedDict[str, Any]" = collections.OrderedDict()
        self._sizes: dict[str, int] = {}
        #: Keys whose value grew since it was measured (`resize`), their
        #: stored size now a floor rather than the truth. Measured at the
        #: next decision this tier makes (`_measure_grown`, under `put`),
        #: never on the growth itself.
        self._grown: set[str] = set()
        self._bytes = 0
        self._lock = threading.Lock()

    def measure_with(self, size_of: Callable[[Any], int]) -> None:
        """Size the values this tier holds with `size_of` rather than by
        serialising them — the rule a tier of working objects needs
        (`deep_size_of`). The rule's contract is stated where a caller
        supplies one (`KeyedCache.__init__`'s `size_of`); this is the
        backend-protocol method that cache installs it through, so it stays
        public, and the two below are what makes its invariant true rather
        than documented.

        ONE rule, and installed before the tier holds anything. An entry
        accounted by one rule and evicted under another is a budget that
        says nothing, so a tier that already holds entries refuses. And a
        rule already installed is never replaced: a cache in front of this
        tier installs its own at construction (adapted to the entry shape
        it stores), so a hook put straight onto the tier behind it — the
        very shape mismatch that adaptation exists for — is refused instead
        of quietly winning."""
        with self._lock:
            if self._size_of is not _json_size_of:
                raise ValueError(
                    "this tier already has a size rule and a tier takes "
                    "one; a cache in front of it installs its own "
                    "(KeyedCache(size_of=...))")
            if self._store:
                raise ValueError(
                    f"this tier already holds {len(self._store)} entries, "
                    "accounted by the rule it held them under; a size rule "
                    "is installed before the tier holds anything")
            self._size_of = size_of

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)  # LRU: mark most-recently used
                return self._store[key]
            return None

    def put(self, key: str, value: Any, nbytes: Optional[int] = None) -> None:
        size = 0
        if self._max_bytes is not None:
            size = int(nbytes) if nbytes is not None else self._size_of(value)
        self._measure_grown()
        with self._lock:
            self._drop(key)
            if self._max_bytes is not None and size > self._max_bytes:
                return
            self._store[key] = value
            self._sizes[key] = size
            self._bytes += size
            while len(self._store) > self._max or (
                    self._max_bytes is not None and self._bytes > self._max_bytes):
                # Evict least-recently used.
                self._drop(next(iter(self._store)))

    def resize(self, key: str, value: Any,
               nbytes: Optional[int] = None) -> bool:
        """Re-measure a mutable value already in this tier.

        A working value may grow after it is stored (`WALK_CELLS` builds its
        walk lazily). Its owner re-accounts it when a reader has finished
        building; if it no longer fits, it is evicted while the caller keeps
        the reference it already holds.

        Measuring a working value means walking its object graph
        (`deep_size_of`), which for a walk family is a fifth of the time the
        walk itself took (measured 2026-12-04: 8.11s a layout with every
        growth measured, 6.48s with none). The size is read for one
        question — must something be evicted — so growth without a size is
        remembered (`_grown`) and measured at the next decision rather than
        where it happened, and a caller that grows a value four times pays
        one measurement. A caller that states `nbytes` is measuring nothing
        and is accounted here, as before.

        What this tier then guarantees is bounded as of its last `put`: it
        was within budget when it last decided what to hold, and growth
        since is uncounted until the next one. A warm worker puts once per
        layout, so the window is one layout; a long-lived server puts least
        often of all, and its uncounted growth is the gap to watch if this
        budget is ever the thing that failed.
        """
        if self._max_bytes is None:
            return key in self._store
        if nbytes is None:
            with self._lock:
                if key not in self._store:
                    return False
                self._grown.add(key)
                return True
        size = int(nbytes)
        with self._lock:
            if key not in self._store:
                return False
            if size > self._max_bytes:
                self._drop(key)
                return False
            self._bytes += size - self._sizes[key]
            self._sizes[key] = size
            while len(self._store) > self._max or (
                    self._max_bytes is not None
                    and self._bytes > self._max_bytes):
                evicted = next(iter(self._store))
                self._drop(evicted)
                if evicted == key:
                    return False
            return True

    def _measure_grown(self) -> None:
        """Account every value that grew since it was measured (`_grown`),
        then evict down to the budget. Runs where this tier decides what it
        holds, so no decision reads a stale size; the measurement itself is
        outside the lock, as `put`'s is, because it walks an object graph."""
        while True:
            with self._lock:
                key = next(iter(self._grown), None)
                if key is None:
                    return
                self._grown.discard(key)
                value = self._store.get(key)
            if value is None:
                continue
            size = self._size_of(value)
            with self._lock:
                if key not in self._store:
                    continue
                if size > self._max_bytes:
                    self._drop(key)
                    continue
                self._bytes += size - self._sizes[key]
                self._sizes[key] = size
                while len(self._store) > self._max or (
                        self._bytes > self._max_bytes):
                    self._drop(next(iter(self._store)))

    def _drop(self, key: str) -> None:
        if key in self._store:
            del self._store[key]
            self._bytes -= self._sizes.pop(key)
            self._grown.discard(key)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._sizes.clear()
            self._grown.clear()
            self._bytes = 0


def _json_size_of(value: Any) -> int:
    return len(json.dumps(value).encode())


def reachable_ids(value: Any) -> FrozenSet[int]:
    """The ids `deep_size_of` would visit from `value` — the shared subtree
    a second value can be measured without charging (`deep_size_of`'s
    `ignore`)."""
    return frozenset(_deep_walk(value, frozenset())[1])


def deep_size_of(value: Any, *,
                 ignore: FrozenSet[int] = frozenset()) -> int:
    """The resident bytes an object graph attributes to one cache value.

    Shared children are counted once within a value and process-global code
    (modules, classes, functions, and builtins) is not charged to an entry.
    `ignore` holds ids already attributed elsewhere (`reachable_ids` of the
    shared root), so a value that merely references them is not charged for
    them: a walk family referencing its model's resolved spec measured 19MB
    by the plain rule and 1MB of its own, and a budget on the plain rule
    evicted on accounting, not on memory.
    This is the size function for in-process caches whose values are working
    objects rather than JSON payloads; the bytes still feed the same
    `MemoryBackend.max_bytes` budget and LRU eviction as JSON sizes.
    """
    return _deep_walk(value, ignore)[0]


def _deep_walk(value: Any, ignore: FrozenSet[int]) -> Tuple[int, set[int]]:
    """One traversal, two answers: the total size and the visited ids —
    `deep_size_of` reads the bytes, `reachable_ids` the ids, and one rule
    serves both. A plain loop, not a generator: this walk was measured at
    a fifth of a sweep cell's time in generator form, per-object `yield`
    being its whole cost at a hundred thousand objects per family."""
    shared_code = (
        type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
        types.MethodType, types.WrapperDescriptorType,
        types.MethodWrapperType, types.BuiltinMethodType,
    )
    seen: set[int] = set(ignore)
    stack: list[Any] = [value]
    total = 0
    while stack:
        obj = stack.pop()
        if isinstance(obj, shared_code) or id(obj) in seen:
            continue
        seen.add(id(obj))
        try:
            total += sys.getsizeof(obj)
        except TypeError:
            continue
        if isinstance(obj, dict):
            stack.extend(obj.keys())
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(obj)
        else:
            slots = getattr(obj, "__slots__", None)
            if slots is not None:
                for name in slots:
                    try:
                        stack.append(getattr(obj, name))
                    except AttributeError:
                        pass
            else:
                stack.extend(gc.get_referents(obj))
    return total, seen


#: The derivation registries a worker's job fills: each is state about the
#: MODEL the job ran, so the next job's model has no use for it, and kept it
#: is the several-GB growth that OOMs a 12-worker warm. A registry declares
#: itself here where it is defined (`per_job`), and the warm's between-jobs
#: hook drops all of them (`api.offload.clear_offline_worker_caches`) — one
#: declaration per registry, rather than a list of names in the hook that a
#: new registry is missed from (`capacity._KEPT_OVERLAYS` held 64 overlay
#: walks of ~28MB each, 1.8GB a worker, for exactly that reason).
_PER_JOB: List[Callable[[], Any]] = []


def per_job(clear: Callable[[], Any]) -> Callable[[], Any]:
    """Declare `clear` as the way to drop one per-job derivation registry
    (`_PER_JOB`); returns it, so a definition can wrap its own `clear`.

    Declared where the registry is defined, so the declaration runs when
    the module is imported — and a module this process never imported holds
    no bytes of its own to drop. The hook therefore needs no import of its
    own; adding one would put the list of names back in the hook. `clear`
    must drop only what THIS PROCESS holds (`KeyedCache.clear_local`), never
    a tier other processes read."""
    _PER_JOB.append(clear)
    return clear


def clears_per_job() -> Tuple[Callable[[], Any], ...]:
    """Every registered registry's clear, for a caller that drops them all
    (the warm) or asserts the set (the gate)."""
    return tuple(_PER_JOB)


def clear_per_job() -> None:
    """Drop every per-job derivation registry (`per_job`)."""
    for clear in _PER_JOB:
        clear()


_SIZE_UNITS = {"": 1, "b": 1, "k": 1 << 10, "kib": 1 << 10, "kb": 1 << 10,
               "m": 1 << 20, "mib": 1 << 20, "mb": 1 << 20,
               "g": 1 << 30, "gib": 1 << 30, "gb": 1 << 30}


def env_bytes(name: str, default: int) -> int:
    """A deployment's byte budget from the environment: a plain byte count
    or a size (`512MB`, `1.5GiB`, `2G`; the decimal spellings read 1024-based,
    the way an operator means them beside a disk size), `default` when unset.
    A malformed value is refused, not guessed: a mistyped budget stops the
    process at startup rather than silently becoming the default.

    A disk tier's budget is a fact about the volume it fills — production's
    cache volume is shared with the lake and the sol pool, a dev box's is not
    — so it is the operator's knob, with a default sized for production.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)", raw)
    if m is None or m.group(2).lower() not in _SIZE_UNITS:
        raise ValueError(f"{name}={raw!r}: expected bytes or a size like 512MB")
    return int(float(m.group(1)) * _SIZE_UNITS[m.group(2).lower()])


class DiskBackend:
    """Content-addressed JSON files under a directory, capped by file count
    and by total bytes (oldest-by-mtime evicted, the count as `max_files`
    and the bytes as `max_bytes`, `None` for no byte bound). Persists across
    restarts. Best-effort: a read or write failure never raises — the
    endpoint just recomputes.

    Values must be JSON-serializable. A changed key lands on a fresh file and
    the old one is orphaned, so the cap bounds orphan growth (e.g. one set per
    data edit); an entry whose trace went stale is replaced under its own key,
    atomically. The byte bound is what the count alone could not give: an
    entry is 21 KB or 150 MB by the value it holds, so a count of files says
    nothing about the disk it fills. One entry larger than the byte bound is
    kept alone (the newest file is never the one pruned): the bound caps
    growth at one oversized entry rather than a write-then-delete cycle.

    The file format is this class's, and only its: `<key>.json`, or with
    ``compress=True`` `<key>.json.gz` — the same JSON, gzip level 1 (a
    multi-megabyte entry stored at about a sixth of its size, for ~15% more
    read time and a compress at write). Whoever needs an entry's file or
    value — the release artifact that ships a cache directory — asks the
    backend (`suffix`, `files`, `decode`) rather than restating it. The byte
    bound counts the bytes on disk, compressed or not. A directory is one
    backend's: a file there in the other format is not an entry this backend
    reads (no backend reads both — an entry written before its tier changed
    format is a miss, recomputed), only a dead file its prune removes.

    ``prune_every`` amortizes the directory scan for a tier with many small
    entries: bounds are checked on every write by default, while a wide tier
    may check every N writes and accept at most N−1 entries over its bounds
    between scans."""

    _PLAIN, _GZIP = ".json", ".json.gz"

    def __init__(self, directory: os.PathLike | str, max_files: int = 2000,
                 max_bytes: Optional[int] = None, *, compress: bool = False,
                 prune_every: int = 1):
        self._dir = pathlib.Path(directory)
        self._max = max_files
        self._max_bytes = max_bytes
        self._compress = compress
        self._prune_every = max(1, int(prune_every))
        self._writes_since_prune = 0

    @property
    def suffix(self) -> str:
        """The suffix of this backend's entry files."""
        return self._GZIP if self._compress else self._PLAIN

    def _path(self, key: str) -> pathlib.Path:
        return self._dir / f"{key}{self.suffix}"

    def files(self) -> list[pathlib.Path]:
        """This backend's entry files: its suffix, no dotfile (a writer's
        temporary, a bootstrap marker)."""
        try:
            return [p for p in self._dir.glob(f"*{self.suffix}")
                    if p.is_file() and not p.name.startswith(".")]
        except OSError:
            return []

    def decode(self, data: bytes) -> Optional[Any]:
        """The value an entry file of this backend holds, None when it holds
        none (truncated, corrupt, or not this backend's format)."""
        try:
            return json.loads(gzip.decompress(data) if self._compress
                              else data)
        except (OSError, ValueError, EOFError, zlib.error):
            return None

    def get(self, key: str) -> Optional[Any]:
        try:
            data = self._path(key).read_bytes()
        except OSError:
            return None
        return self.decode(data)

    def nbytes(self, key: str) -> Optional[int]:
        """The stored value's JSON byte length without parsing it; None
        when there is no such file. Plain: the file's length. Compressed:
        the gzip trailer's ISIZE (the uncompressed length mod 2**32 — exact
        below 4 GiB, which a cache entry is)."""
        path = self._path(key)
        try:
            if not self._compress:
                return path.stat().st_size
            with open(path, "rb") as f:
                f.seek(-4, os.SEEK_END)
                return int.from_bytes(f.read(4), "little")
        except OSError:
            return None

    def put(self, key: str, value: Any) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            path = self._path(key)
            # Atomic write-tmp+rename: a reader in another process (the server
            # while `backend.api.warm` fills the same directory) sees either
            # no file or the whole file. The tmp name is unique per writer
            # thread so two writers of one key never share a half-written tmp.
            tmp = self._dir / f"{key}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as raw:
                if self._compress:
                    # No name and no time in the header: one value, one file.
                    with gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                       compresslevel=1, mtime=0) as zipped, \
                            io.TextIOWrapper(zipped, encoding="utf-8") as f:
                        json.dump(value, f)
                else:
                    with io.TextIOWrapper(raw, encoding="utf-8") as f:
                        json.dump(value, f)
            os.replace(tmp, path)
            self._writes_since_prune += 1
            if self._writes_since_prune >= self._prune_every:
                self._prune()
                self._writes_since_prune = 0
        except (OSError, TypeError, ValueError):
            pass

    def _prune(self) -> None:
        try:
            # The other format's files are dead here (see the class): an
            # entry this backend cannot read, kept by no bound but this one.
            other = self._PLAIN if self._compress else self._GZIP
            for p in self._dir.glob(f"*{other}"):
                if not p.name.startswith("."):
                    p.unlink(missing_ok=True)
            # One stat pass serves both bounds; the prune runs after every
            # write, so it is already O(files) and the sizes are free.
            files = []
            for p in self.files():
                try:
                    st = p.stat()
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, p))
            files.sort()
            total = sum(s for _, s, _ in files)
            while len(files) > 1 and (
                    len(files) > self._max
                    or (self._max_bytes is not None and total > self._max_bytes)):
                _, size, p = files.pop(0)
                p.unlink(missing_ok=True)
                total -= size
        except OSError:
            pass

    def clear(self) -> None:
        for p in self.files():
            p.unlink(missing_ok=True)
        self._writes_since_prune = 0


class TieredBackend:
    """Hot memory (`MemoryBackend`) in front of a durable backend that knows
    its values' sizes (`DiskBackend`).

    ``get`` checks memory, then durable (and promotes a durable hit into
    memory). ``put`` writes both, durable first. The durable tier's size of
    a value (`nbytes`, a file's length) is passed to the hot tier with it,
    so a byte-bounded hot tier never serialises a value again to size it —
    one larger than its budget is turned away at once. A code/spec change
    lands on a new key, so neither tier needs an invalidation pass.
    """

    def __init__(self, hot: Any, cold: Any):
        self._hot = hot
        self._cold = cold

    def get(self, key: str) -> Optional[Any]:
        hit = self._hot.get(key)
        if hit is not None:
            return hit
        hit = self._cold.get(key)
        if hit is not None:
            self._promote(key, hit)
        return hit

    def put(self, key: str, value: Any) -> None:
        self._cold.put(key, value)
        self._promote(key, value)

    def _promote(self, key: str, value: Any) -> None:
        # None (the durable write failed) leaves the hot tier to size it.
        self._hot.put(key, value, nbytes=self._cold.nbytes(key))

    def clear(self) -> None:
        self._hot.clear()
        self._cold.clear()


class WriteBehindQueue:
    """One daemon thread that performs backend writes off the caller's thread.

    A request that just computed a value must not wait on a slow durable
    store (a Supabase upsert that times out held the request for the whole
    timeout). Writes queue here and the caller returns. The queue is bounded:
    when the store is down and writes pile up, new ones are dropped and
    logged — a cache write is an optimization, never a backlog to replay.
    A batch job that must see its writes land before exiting calls
    ``drain`` (the warm entry point does).
    """

    def __init__(self, max_pending: int = 256):
        self._q: "queue.Queue[tuple[Any, str, Any]]" = queue.Queue(max_pending)
        self._thread: Optional[threading.Thread] = None
        self._start_lock = threading.Lock()

    def submit(self, backend: Any, key: str, value: Any) -> None:
        self._ensure_worker()
        try:
            self._q.put_nowait((backend, key, value))
        except queue.Full:
            _log.warning("write-behind queue full; dropping cache write %s", key[:12])

    def drain(self, timeout: Optional[float] = None) -> bool:
        """Block until every queued write has been attempted. True when the
        queue emptied within ``timeout`` (None waits indefinitely)."""
        done = threading.Event()

        def _join() -> None:
            self._q.join()
            done.set()

        threading.Thread(target=_join, daemon=True).start()
        return done.wait(timeout)

    def _ensure_worker(self) -> None:
        if self._thread is not None:
            return
        with self._start_lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="cache-write-behind", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while True:
            backend, key, value = self._q.get()
            try:
                backend.put(key, value)
            except Exception as exc:  # a failed cache write is a dropped write
                _log.warning("write-behind put %s failed: %s", key[:12], exc)
            finally:
                self._q.task_done()


# The process's write-behind queue: every `WriteBehindBackend` built without
# an explicit queue shares it, so one `drain()` flushes them all.
WRITE_BEHIND = WriteBehindQueue()


class WriteBehindBackend:
    """A backend whose ``put`` is queued on a `WriteBehindQueue` instead of
    run inline. ``get`` / ``clear`` pass straight through. Wrap the slow
    durable tier with it (the service layer wraps the Supabase remote) so
    the request that computed a value never blocks on storing it."""

    def __init__(self, inner: Any, writes: Optional[WriteBehindQueue] = None):
        self._inner = inner
        self._writes = writes if writes is not None else WRITE_BEHIND

    def get(self, key: str) -> Optional[Any]:
        return self._inner.get(key)

    def put(self, key: str, value: Any) -> None:
        self._writes.submit(self._inner, key, value)

    def clear(self) -> None:
        self._inner.clear()


# ---------------------------------------------------------------------------
# The cache.
# ---------------------------------------------------------------------------


class KeyedCache:
    """A keyed cache over a local backend, with optional single-flight and an
    optional shared ``remote`` tier gated per request.

    With ``single_flight=True`` a per-key lock ensures two concurrent misses for
    the same key compute the value once (the second waits, then reads what the
    first stored) — the classic double-checked pattern the gallery needs so a
    cold model isn't rendered N times under concurrent page loads.

    ``remote`` (any get/put/clear backend, e.g. a Supabase-backed store) sits
    BEHIND the local backend: a local miss falls through to it and a remote hit
    is promoted into the local tiers. It is gated by a per-call ``remote_ok`` so
    a result that must NOT be shared across requests (e.g. one that folds in a
    user's private calibration) stays on the local tiers only — those requests
    neither read nor write the remote tier. Unbound (``remote=None``, e.g. OSS
    self-host without Supabase) → local-only, exactly as before.

    ``size_of`` is how the local tier measures a value against its byte
    budget, for a cache whose values are working objects rather than JSON
    payloads (`deep_size_of`); its contract is stated at the parameter,
    where a caller supplies one.
    """

    def __init__(
        self,
        name: str,
        backend: Any,
        *,
        single_flight: bool = False,
        remote: Any = None,
        size_of: Optional[Callable[[Any], int]] = None,
    ):
        self.name = name
        self._backend = backend
        self._remote = remote
        self._single_flight = single_flight
        #: One lock per key a miss is being computed for, with how many
        #: callers hold or wait on it; dropped when the last one leaves, so
        #: the table holds only keys in flight.
        self._key_locks: dict[str, list] = {}
        self._locks_guard = threading.Lock()
        if size_of is not None:
            # `size_of` is a rule over the VALUE this cache's caller put,
            # and over nothing else — the one statement of that contract,
            # which `MemoryBackend.measure_with` and the class docstring
            # point at. An entry of this class is the value beside the id
            # of the trace that computed it, which is this class's own
            # shape, so the hook is adapted to it right here and that shape
            # never leaves this module. (A hook written against the entry
            # instead is the bug this parameter exists for: `WALK_CELLS`
            # read a field of the value off the entry, found none, and its
            # whole discount silently did nothing.) Every path that reaches
            # the local tier hands it an entry — a fresh value through
            # `_store`, a remote hit promoted as it was stored, a grown
            # value re-accounted through `resize` — so one adaptation
            # covers them all.
            #
            # The backend must be one that takes a size rule
            # (`MemoryBackend`): a `TieredBackend` has no `measure_with`
            # and raises here, at construction, rather than keeping JSON
            # accounting for working objects. Installed here and nowhere
            # else, which is also the only install that tier will accept.
            self._backend.measure_with(lambda stored: size_of(stored["value"]))

    def set_remote(self, remote: Any) -> None:
        """Bind the shared remote tier AFTER construction. Lets a core cache be
        built remote-less (this module stays DB-agnostic) and the service
        layer inject a Supabase backend at import — the same inversion the
        loader uses via ``set_spec_miss_hook``. Unbound → local-only."""
        self._remote = remote

    def get(self, key: str, *, remote_ok: bool = False) -> Optional[Any]:
        """Local-tier read; with ``remote_ok`` also falls through to the
        remote tier (and promotes a remote hit local). Same fail-closed
        default as ``get_or_compute``. None for a missing entry and for one
        whose trace the running code no longer satisfies."""
        return self._local_or_remote(key, remote_ok)

    def put(
        self,
        key: str,
        value: Any,
        *,
        trace: Optional[Trace] = None,
        remote_ok: bool = False,
        remote_if: Optional[Callable[[Any], bool]] = None,
    ) -> None:
        """Store `value`, computed by the code `trace` names — by default
        this process's global engine trace."""
        if trace is None:
            trace = provider().trace()
        self._store(key, value, trace, remote_ok, remote_if)

    def resize(self, key: str, value: Any) -> bool:
        """Re-account a mutable local value; see `MemoryBackend.resize`."""
        resize = getattr(self._backend, "resize", None)
        if resize is None:
            return False
        # A local entry is a value plus its trace id. Re-account that whole
        # entry — not a second, unwrapped representation of the mutable value.
        stored = self._backend.get(key)
        if not (isinstance(stored, dict) and TRACE_FIELD in stored
                and stored.get("value") is value):
            return False
        return bool(resize(key, stored))

    def _local_or_remote(self, key: str, remote_ok: bool) -> Optional[Any]:
        """Local hit, else (when shareable) a remote hit promoted into local;
        either only while its trace holds."""
        hit = self._backend.get(key)
        if hit is not None:
            return self._open(hit, remote_ok)
        if remote_ok and self._remote is not None:
            rhit = self._remote.get(key)
            if rhit is not None:
                value = self._open(rhit, remote_ok)
                if value is not None:
                    self._backend.put(key, rhit)  # promote: the next hit is local
                return value
        return None

    def _open(self, stored: Any, remote_ok: bool) -> Optional[Any]:
        """The value of a stored entry, or None when its trace is unknown
        here or stale (an entry from before traces is neither: a miss)."""
        if not (isinstance(stored, dict) and TRACE_FIELD in stored):
            return None
        trace = self._trace(stored[TRACE_FIELD], remote_ok)
        if trace is None or not provider().valid(trace):
            return None
        return stored["value"]

    def _trace(self, tid: str, remote_ok: bool) -> Optional[Trace]:
        trace = TRACES.get(tid)
        if trace is None and remote_ok and self._remote is not None:
            body = self._remote.get(REMOTE_TRACE_PREFIX + tid)
            if body is not None:
                try:
                    trace = Trace.from_json(body)
                except (TypeError, ValueError):
                    return None
                if trace.id != tid:
                    return None
                TRACES.put(trace)
        return trace

    def _store(self, key: str, value: Any, trace: Trace, remote_ok: bool,
               remote_if: Optional[Callable[[Any], bool]] = None) -> None:
        tid = TRACES.put(trace)
        stored = {TRACE_FIELD: tid, "value": value}
        self._backend.put(key, stored)
        if (
            remote_ok
            and self._remote is not None
            and (remote_if is None or remote_if(value))
        ):
            self._remote.put(REMOTE_TRACE_PREFIX + tid, trace.to_json())
            self._remote.put(key, stored)

    def get_or_compute(
        self,
        key: str,
        compute: Callable[[], Any],
        *,
        store_if: Optional[Callable[[Any], bool]] = None,
        remote_ok: bool = False,
        remote_if: Optional[Callable[[Any], bool]] = None,
    ) -> Any:
        """Return the cached value for ``key`` or compute + store it. ``store_if``
        gates whether a freshly-computed value is persisted (e.g. don't cache an
        error entry) — it is always returned regardless.

        ``remote_ok`` defaults to False (fail-closed): a caller must opt IN to the
        shared remote tier per request, so a forgotten flag keeps a result local
        rather than silently publishing it to the global table. ``remote_ok=True``
        reads and writes the remote tier (a shareable result). ``remote_if``
        further gates just the remote WRITE (the local store always happens):
        a value one machine produced but others must not inherit — e.g. an
        error entry from a transient failure — stays local."""
        hit = self._local_or_remote(key, remote_ok)
        if hit is not None:
            return hit
        if not self._single_flight:
            return self._compute(key, compute, store_if, remote_ok, remote_if)
        with self._locks_guard:
            entry = self._key_locks.setdefault(key, [threading.Lock(), 0])
            entry[1] += 1
        try:
            with entry[0]:
                hit = self._local_or_remote(key, remote_ok)  # filled while we waited
                if hit is not None:
                    return hit
                return self._compute(key, compute, store_if, remote_ok,
                                     remote_if)
        finally:
            with self._locks_guard:
                entry[1] -= 1
                if entry[1] == 0:
                    del self._key_locks[key]

    def _compute(self, key: str, compute: Callable[[], Any],
                 store_if: Optional[Callable[[Any], bool]], remote_ok: bool,
                 remote_if: Optional[Callable[[Any], bool]]) -> Any:
        """`compute()` as one recorded computation, stored with its trace."""
        with recording() as rec:
            value = compute()
        if store_if is None or store_if(value):
            self._store(key, value, rec["trace"], remote_ok, remote_if)
        return value

    def clear(self) -> None:
        self._backend.clear()
        if self._remote is not None:
            self._remote.clear()

    def clear_local(self) -> None:
        """Drop what THIS PROCESS holds, leaving the shared tier alone: the
        only clear a per-job registry may declare (`per_job`). `clear`
        empties the remote tier too — every process's answers, and other
        deployments' — which a worker finishing one model must never do.
        `WALK_CELLS` binds no remote today, so registering `clear` was
        right only by construction."""
        self._backend.clear()
