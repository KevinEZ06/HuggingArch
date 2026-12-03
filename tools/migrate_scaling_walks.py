#!/usr/bin/env python3
"""Extend pre-scaling SOL walk bundles without changing the engine.

A walk bundle written before the Scaling ladder grew is valid but partial.
``SolPool`` bundles are immutable by design, so the warm's ``write`` call
cannot append to one: it sees a valid bundle and leaves it alone. This
producer-side migration builds the complete bundle beside it — the old
record shards are hard-linked, only the missing layout laws are walked, and
the index/manifest are replaced atomically. The serving engine is unchanged
and still only reads the pool.

Run it before a release warm, under the same trace provider as production
(``scripts.release`` does):

    python tools/migrate_scaling_walks.py --workers 10
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.api.gallery_frontier import (
    FrontierView,
    _GALLERY_PRECISION,
    _layout_law,
    _walk_plan,
    walkRecord,
)
from backend.api.sweep_runtime import resolved_spec_for
from backend.api.warm import _scaling_models, scaling_walk_cards
from backend.code_trace.provider import (
    TRACES,
    provider,
    run_recorded,
)
from backend.fingerprint import result_version
from backend.inference.card import Card
from backend.inference.parallel_sweep import ParallelConfig
from backend.inference.sol_data import (
    ServingWalkKey,
    StepLawKey,
    walkRecordSchema,
)
from backend.inference.sol_pool import SolPool, poolSchemaVersion
from backend.inference.sweep_grid import GALLERY_SEQ_LENS
from backend.measure import pool as compute_pool


@dataclass(frozen=True)
class BundlePlan:
    """One complete walk bundle to produce, beside what is already there."""

    identity: Any
    model: str
    walk_card: str
    cards: Sequence[str]
    order: tuple[str, ...]
    missing: tuple[tuple[str, ParallelConfig], ...]
    metadata: Mapping[str, Any]

    @property
    def key(self) -> str:
        return self.identity.key


def _bundle_directory(pool: SolPool, key: str) -> Path:
    return pool.root / key[:2] / key


def _atomic_json(path: Path, value: Any) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        stream.write(
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                default=str,
            )
            + "\n"
        )
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _valid_existing(pool: SolPool, key: str, wanted: Iterable[str]) -> set[str]:
    """The wanted records whose trace this process still accepts."""
    out: set[str] = set()
    for name in wanted:
        trace = pool.recordTrace(key, name)
        if trace is not None and provider().valid(trace):
            out.add(name)
    return out


def _manifest(
    identity: Any, record_count: int, shard_count: int, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "schema": poolSchemaVersion,
        "identity": {
            "kind": identity.kind,
            "version": identity.version,
            "content": identity.content,
            "scope": identity.scope.key,
            "reads": identity.reads,
        },
        "key": identity.key,
        "record_count": record_count,
        "shard_count": shard_count,
        "metadata": dict(metadata),
    }


def extend_bundle(
    pool: SolPool,
    plan: BundlePlan,
    compute_missing: Callable[[Sequence[ParallelConfig]], Sequence[tuple[Any, Any]]],
    *,
    dry_run: bool = False,
) -> bool:
    """Replace one partial bundle with the complete plan.

    Existing record bytes are hard-linked, not copied or re-derived; the
    callback is asked for only the missing layouts. The swap is atomic under
    the pool's writer lock, so a reader sees either the old bundle or the
    complete one.
    """
    directory = _bundle_directory(pool, plan.key)
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock = directory.with_name(directory.name + ".writer")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"another writer holds {lock}") from exc
    staging = directory.with_name(f".{directory.name}.{os.getpid()}.new")
    retired = directory.with_name(f".{directory.name}.{os.getpid()}.old")
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    if retired.exists():
        if directory.exists():
            shutil.rmtree(retired, ignore_errors=True)
        else:
            # A previous swap stopped between the two renames; the retired
            # directory is the only copy of the old bundle.
            retired.rename(directory)
    output = None
    try:
        index = (
            _read_json(directory / "index.json")
            if (directory / "index.json").exists()
            else {}
        )
        existing = _valid_existing(pool, plan.key, plan.order)
        missing = tuple(item for item in plan.missing if item[0] not in existing)
        if not missing:
            return False
        if dry_run:
            return True

        computed = list(compute_missing([layout for _name, layout in missing]))
        if len(computed) != len(missing):
            raise ValueError(
                f"migration computed {len(computed)} records for "
                f"{len(missing)} missing layouts"
            )

        staging.mkdir()
        shard_count = 0
        for shard in sorted(directory.glob("records-*.jsonl")):
            os.link(shard, staging / shard.name)
            shard_count += 1

        slots: dict[str, list[Any]] = {}
        trace_map: dict[str, str] = {}
        bodies: dict[str, Any] = {}
        if index:
            old_slots = index.get("records") or {}
            old_traces = index.get("traces") or {}
            old_bodies = _read_json(directory / "traces.json")
            for name in plan.order:
                if name not in existing:
                    continue
                slots[name] = list(old_slots[name])
                trace_map[name] = str(old_traces[name])
            for trace_id in set(trace_map.values()):
                bodies[trace_id] = old_bodies[trace_id]

        shard_no = shard_count
        target = 0
        for (name, _layout), (value, trace) in zip(missing, computed, strict=True):
            encoded = json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                default=str,
            ).encode("utf-8")
            if output is None or target + len(encoded) > pool.shardBytes:
                if output is not None:
                    output.close()
                shard_no += 1
                target = 0
                shard_count += 1
                output = (staging / f"records-{shard_no:05d}.jsonl").open("wb")
            slots[name] = [
                shard_no,
                target,
                len(encoded),
                hashlib.sha256(encoded).hexdigest(),
            ]
            output.write(encoded)
            target += len(encoded)
            trace_id = trace.id
            TRACES.put(trace)
            trace_map[name] = trace_id
            bodies[trace_id] = trace.to_json()
        if output is None:
            # A bundle with only old records cannot reach here: no missing
            # layouts returned early.
            raise ValueError("a migration bundle states a new record")
        output.close()
        output = None

        _atomic_json(staging / "traces.json", bodies)
        _atomic_json(
            staging / "index.json",
            {
                "schema": poolSchemaVersion,
                "records": slots,
                "traces": trace_map,
                "order": list(plan.order),
                "record_count": len(slots),
            },
        )
        _atomic_json(
            staging / "manifest.json",
            _manifest(plan.identity, len(slots), shard_count, plan.metadata),
        )

        if directory.exists():
            directory.rename(retired)
        staging.rename(directory)
        shutil.rmtree(retired, ignore_errors=True)
        pool.clear()
        return True
    finally:
        if output is not None:
            output.close()
        shutil.rmtree(staging, ignore_errors=True)
        if retired.exists():
            if directory.exists():
                shutil.rmtree(retired, ignore_errors=True)
            else:
                retired.rename(directory)
        lock.rmdir()


def build_plan(model: str, walk_card: str) -> Optional[BundlePlan]:
    """The complete Scaling walk plan for one model and walk card."""
    resolved = resolved_spec_for(model)
    if resolved is None:
        return None
    version = result_version(resolved)
    view = FrontierView(walk_card)
    walk_key = ServingWalkKey.of_card(version, model=model, card=Card.of(walk_card))
    walk_plan = _walk_plan(resolved, view, scaling=True)
    layouts = [ParallelConfig.from_dict(layout) for layout in walk_plan["layouts"]]
    step_keys = [StepLawKey.of_layout(walk_key, layout) for layout in layouts]
    names = [key.record_name for key in step_keys]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate layout record for {model} on {walk_card}")
    return BundlePlan(
        identity=walk_key.identity,
        model=model,
        walk_card=walk_card,
        cards=tuple(walk_plan["cards"]),
        order=tuple(names),
        missing=tuple(zip(names, layouts, strict=True)),
        metadata={
            "cards": list(walk_plan["cards"]),
            "layoutsByCard": walk_plan["layoutsByCard"],
            "viewLayoutsByCard": _walk_plan(resolved, view)["layoutsByCard"],
            "contexts": list(GALLERY_SEQ_LENS),
            "facts": walk_key.facts.to_json(),
            "recordSchema": walkRecordSchema,
        },
    )


def _compute_layouts(
    model: str, cards: Sequence[str], layouts: Sequence[ParallelConfig]
) -> list[tuple[Any, Any]]:
    fn = functools.partial(run_recorded, None, _layout_law)
    items = [
        (model, list(cards), 0.9, _GALLERY_PRECISION.canonical(), layout)
        for layout in layouts
    ]
    return [
        (walkRecord(layout, value), trace)
        for layout, (value, trace) in zip(
            layouts, compute_pool.run_parallel(fn, items), strict=True
        )
    ]


def migrate(
    pool: SolPool,
    models: Sequence[str],
    walk_cards: Sequence[str],
    *,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Extend every incomplete model × card-environment bundle; return counts."""
    extended = added = 0
    for model in models:
        for walk_card in walk_cards:
            plan = build_plan(model, walk_card)
            if plan is None:
                print(f"skip {model} · {walk_card}: no resolved spec", flush=True)
                continue
            existing = _valid_existing(pool, plan.key, plan.order)
            missing = [name for name, _layout in plan.missing if name not in existing]
            print(
                f"{model} · {walk_card}: {len(missing)}/{len(plan.order)} "
                f"layouts missing",
                flush=True,
            )
            if not missing:
                continue
            if dry_run:
                extended += 1
                added += len(missing)
                continue
            callback = functools.partial(_compute_layouts, model, plan.cards)
            if extend_bundle(pool, plan, callback):
                extended += 1
                added += len(missing)
                print(f"  extended {len(missing)} layouts", flush=True)
    return extended, added


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pool-dir", default=None, help="SOL pool directory (default HA_SOL_POOL_DIR)"
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="model to migrate (repeatable; default all)",
    )
    parser.add_argument(
        "--gpu",
        action="append",
        dest="gpus",
        help="GPU whose environment's bundle is migrated (repeatable)",
    )
    parser.add_argument(
        "--workers", type=int, default=None, help="compute worker count"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.workers is not None:
        os.environ["HA_SWEEP_POOL_WORKERS"] = str(args.workers)
    os.environ.setdefault("HA_SWEEP_POOL_MAX_TASKS_PER_CHILD", "16")
    root = (
        Path(args.pool_dir).expanduser()
        if args.pool_dir
        else Path(
            os.environ.get(
                "HA_SOL_POOL_DIR", Path.home() / ".cache" / "huggingarch" / "sol-pool"
            )
        )
    )
    pool = SolPool(root)
    models = _scaling_models(list(args.models) if args.models else None)
    walk_cards = scaling_walk_cards(list(args.gpus) if args.gpus else None)
    extended, added = migrate(pool, models, walk_cards, dry_run=args.dry_run)
    compute_pool.shutdown()
    print(f"migrated {extended} bundles · added {added} layouts", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
