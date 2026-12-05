"""The one code-trace provider: the engine's global semantic hash.

A cached value names the code that computed it.  With only the global
provider, every value in one engine version names that engine's one code
hash; an edit to any engine file invalidates every cached value.  The trace
bodies still travel with cached artifacts so a reader can validate the
engine a producer used.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Iterator, Optional

from .source import digest


logger = logging.getLogger(__name__)

ENGINE_ITEM = "<engine>"
TRACE_DIR_ENV = "HA_CODE_TRACE_DIR"


@dataclass(frozen=True)
class Trace:
    """The code a cached value was computed by, as global identity."""

    items: tuple[tuple[str, str], ...]

    @property
    def id(self) -> str:
        return digest("\n".join(f"{item}\t{held}" for item, held in self.items))

    def to_json(self) -> list[list[str]]:
        return [list(pair) for pair in self.items]

    @classmethod
    def from_json(cls, value: Any) -> "Trace":
        return cls(tuple(sorted((str(k), str(h)) for k, h in value)))


class GlobalHash:
    """The engine's one semantic code hash as every record's trace."""

    def __init__(self, code_version: Callable[[], str]) -> None:
        self._code_version = code_version

    def trace(self) -> Trace:
        return Trace(((ENGINE_ITEM, self._code_version()),))

    def valid(self, trace: Trace) -> bool:
        return trace == self.trace()


class TraceStore:
    """Trace bodies, content-addressed, for records that name them."""

    def __init__(self, directory: Optional[str]) -> None:
        self.directory = directory
        self._mem: Dict[str, Trace] = {}
        self._lock = threading.Lock()

    def put(self, trace: Trace) -> str:
        tid = trace.id
        with self._lock:
            self._mem[tid] = trace
        if self.directory:
            path = Path(self.directory) / f"{tid}.json"
            if not path.exists():
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_name(
                        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                    with temporary.open("w", encoding="utf-8") as stream:
                        json.dump(trace.to_json(), stream,
                                  separators=(",", ":"))
                    os.replace(temporary, path)
                except OSError:
                    logger.debug("code trace %s not persisted", tid,
                                 exc_info=True)
        return tid

    def get(self, tid: str) -> Optional[Trace]:
        with self._lock:
            hit = self._mem.get(tid)
        if hit is not None or not self.directory:
            return hit
        try:
            path = Path(self.directory) / f"{tid}.json"
            with path.open(encoding="utf-8") as stream:
                trace = Trace.from_json(json.load(stream))
            if trace.id != tid:
                return None
            with self._lock:
                self._mem[tid] = trace
            return trace
        except (OSError, ValueError, TypeError):
            return None

TRACES = TraceStore(os.environ.get(
    TRACE_DIR_ENV,
    str(Path.home() / ".cache" / "huggingarch" / "code-traces")))

_PROVIDER: Optional[GlobalHash] = None
_ENGINE_CODE_VERSION: Optional[Callable[[], str]] = None


def use_engine_code_version(fn: Callable[[], str]) -> None:
    """Name the global code hash the provider's trace is."""
    global _ENGINE_CODE_VERSION
    _ENGINE_CODE_VERSION = fn


def _engine_code_version() -> str:
    if _ENGINE_CODE_VERSION is None:
        return "engine-not-imported"
    return _ENGINE_CODE_VERSION()


def provider() -> GlobalHash:
    """The process's one global provider."""
    global _PROVIDER
    if _PROVIDER is None:
        _PROVIDER = GlobalHash(_engine_code_version)
    return _PROVIDER


@contextlib.contextmanager
def recording() -> Iterator[dict[str, Trace]]:
    """Yield a slot that receives the global trace when the work is done."""
    out: dict[str, Trace] = {}
    try:
        yield out
    finally:
        out["trace"] = provider().trace()


def run_recorded(fn: Callable[..., Any],
                 *args: Any, **kwargs: Any) -> tuple[Any, Trace]:
    """Run one computation and return its value beside its global trace."""
    return fn(*args, **kwargs), provider().trace()
