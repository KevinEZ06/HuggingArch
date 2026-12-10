"""The engine's process-local memo mechanisms.

These are ordinary caches: ``memoize`` is ``functools.lru_cache``,
``memo_property`` is ``functools.cached_property``, and ``Memo`` is a
bounded, single-flight keyed table.  Code identity is global, so a memo hit
needs no second derivation to stay sound.
"""
from __future__ import annotations

import functools
import threading
from collections import OrderedDict
from typing import Any, Callable, Hashable, Optional


def memoize(maxsize: Any = 128, typed: bool = False) -> Any:
    """``functools.lru_cache``, with the same direct-call form."""
    if callable(maxsize) and not isinstance(maxsize, bool):
        return functools.lru_cache(128, typed)(maxsize)
    return functools.lru_cache(maxsize=maxsize, typed=typed)


memo_property = functools.cached_property


class Memo:
    """A keyed memo table: ``get(key, build)`` is built once per key."""

    def __init__(self, maxsize: Optional[int] = None) -> None:
        self.maxsize = maxsize
        self._table: "OrderedDict[Hashable, Any]" = OrderedDict()
        self._lock = threading.Lock()
        self._building: dict[Hashable, threading.Lock] = {}

    def _hit(self, key: Hashable) -> Optional[Any]:
        with self._lock:
            entry = self._table.get(key)
            if entry is not None:
                self._table.move_to_end(key)
            return entry

    def get(self, key: Hashable, build: Callable[[], Any]) -> Any:
        entry = self._hit(key)
        if entry is None:
            with self._lock:
                gate = self._building.setdefault(key, threading.Lock())
            with gate:
                entry = self._hit(key)
                if entry is None:
                    entry = self._build(key, build)
            with self._lock:
                if self._building.get(key) is gate:
                    del self._building[key]
        return entry

    def _build(self, key: Hashable, build: Callable[[], Any]) -> Any:
        value = build()
        with self._lock:
            self._table[key] = value
            while self.maxsize is not None and len(self._table) > self.maxsize:
                self._table.popitem(last=False)
        return value

    def clear(self) -> None:
        with self._lock:
            self._table.clear()

    def __len__(self) -> int:
        return len(self._table)
