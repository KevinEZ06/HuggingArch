"""A warm worker's between-jobs hook drops every per-job registry.

One job is one model. The registries a job fills — its walk families, the
spec whose objects they share, the overlay walks kept beside them — are
state about that model, and the next job's model has no use for them. Kept,
they are the growth that took a 12-worker warm to 117.8 GB of a 120 GiB box
(2026-12-04), with the production server in the same cgroup.

The hook used to name one registry. The overlay walks (64 entries of ~28 MB)
were never named, so they were never dropped. These tests hold the shape
that replaced the list of names: a registry declares itself where it is
defined (`cache.per_job`), and the hook drops whatever declared itself.
"""
from __future__ import annotations

import ast
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from backend.api import offload
from backend.inference import capacity, step_eval, walk_registry
from backend.measure import cache


def _fill_walk_cells() -> None:
    """One walk family in the registry, as the tier holds it.

    The entry is the type `WALK_CELLS` holds (`SharedWalkCells`), because
    its byte accounting reads the family's resolved spec. A stand-in spec
    has no content fingerprint, so the test states the one the accounting
    keys the spec's shared ids by.
    """
    monkey = pytest.MonkeyPatch()
    monkey.setattr(walk_registry, "data_version", lambda r: "stub-spec")
    try:
        walk_registry.WALK_CELLS.put("family", walk_registry.SharedWalkCells(
            resolved={"spec": "stub"}, cells=step_eval.StepCells(),
            key=walk_registry.WalkCellKey(None, "v", "{}", "tp=1", "as-shipped"),
            cache_key="family"))
    finally:
        monkey.undo()


#: Every per-job registry, as `(module, attribute, fill, held)`: how to put
#: one model's state in it and how to count what it holds. Not a second
#: list of what must be cleared — each entry asserts that the module itself
#: declared it (`test_every_model_sized_registry_declares_itself`) and that
#: filling it and running the hook empties it.
_REGISTRIES = (
    (walk_registry, "WALK_CELLS", _fill_walk_cells,
     lambda: len(walk_registry.WALK_CELLS._backend._store)),
    (walk_registry, "_SPEC_IDS",
     lambda: walk_registry._SPEC_IDS.__setitem__("v", ("spec", frozenset())),
     lambda: len(walk_registry._SPEC_IDS)),
    (capacity, "_KEPT_OVERLAYS",
     lambda: capacity._KEPT_OVERLAYS.__setitem__(("phase",), ["walk"]),
     lambda: len(capacity._KEPT_OVERLAYS)),
)


def test_the_hook_drops_every_declared_registry(monkeypatch):
    dropped = []
    monkeypatch.setattr(cache, "_PER_JOB",
                        [lambda: dropped.append("a"), lambda: dropped.append("b")])
    offload.clear_offline_worker_caches()
    assert dropped == ["a", "b"]


def test_a_filled_registry_is_empty_after_the_hook(subtests):
    """Each registry really holds something, and the hook really drops it.

    One entry per registry, filled and counted through its own module:
    asking a cleared cache for a key it never had (`get("absent") is None`)
    passes whether or not the hook ran, which is how this test first let
    `WALK_CELLS`' declaration be deletable without turning red."""
    for module, name, fill, held in _REGISTRIES:
        with subtests.test(registry=f"{module.__name__}.{name}"):
            fill()
            assert held() > 0, f"{name}: the fill held nothing to drop"
            offload.clear_offline_worker_caches()
            assert held() == 0, f"{name}: the hook left state behind"


def test_every_model_sized_registry_declares_itself():
    """Each registry's own module calls `per_job` on it: the declaration is
    beside the definition, so a new registry is one line away from being
    dropped and this test names no clear of its own. Red if a registry's
    declaration is deleted — which is how the overlay walks were missed."""
    for module, name, _fill, _held in _REGISTRIES:
        source = pathlib.Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        declared = {
            arg.value.id if isinstance(arg, ast.Attribute) else getattr(arg, "id", "")
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "per_job"
            for arg in node.args
        }
        # A registry declares itself directly (`per_job(X.clear)`) or
        # through a function that clears it under its lock.
        bodies = {
            fn.name: ast.dump(fn)
            for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
        }
        through = {fn for fn in declared if name in bodies.get(fn, "")}
        assert name in declared or through, (
            f"{module.__name__}.{name} is model-sized state and does not "
            f"declare itself with cache.per_job: a warm worker would keep it "
            f"across jobs")
