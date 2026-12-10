"""The warm's stages do not pay for each other.

Everything this file guards was found by hand, not by a test: the Scaling
stage walked the ladder's layouts for every model and the pool threw them
away (`SolPool.write` answered "what is here is still valid" to a writer
offering more), so the panel's cells computed those rungs per request —
measured 2026-12-05 at 43s a cell, 87 of a model's 110 sweep seconds, with
the projections it did make costing 0.15s apiece. Nothing turned red:
no number moved, the work was simply done again every warm.

So the gate is on the WORK, not on the answer. One cheap model, the three
stages in order, each stating what it may do:

* the Gallery stage walks, and what it writes is the environment's whole
  bundle — the ladder's layouts included (`_walk_plan`);
* the Scaling stage is then a READ for that environment: it walks nothing
  for a card the Gallery already covered;
* the model's sweep is pure projection: it computes no cell.

A regression in any of them shows up here as work, where before it showed
up only as a warm that took hours longer than it should.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from backend.inference.sol_data import ServingLawPool
from backend.inference.sol_pool import SolPool
from tests.snapshots import snapshot_config

#: The corpus's cheapest model (7 Gallery layouts, 33 with the ladder), so
#: the gate costs minutes rather than hours. What it guards is the SHAPE of
#: the pipeline, which no model is special in.
MODEL = "meta-llama/Llama-3.2-1B"


@pytest.mark.regression  # walks one model's bundles for real
def test_the_scaling_stage_reads_and_the_sweep_projects(monkeypatch, tmp_path):
    import backend.api.gallery_frontier as gallery
    import backend.api.sweep_runtime as sweep_runtime
    import backend.measure.pool as pool
    from backend.api.sweep_runtime import compute_parallel_sweep_cached
    from backend.api.warm import (ensureCardWalks, ensureSharedWalks,
                                  scaling_jobs)
    from backend.inference.sweep_grid import GALLERY_GPUS

    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.setattr(pool, "pool_enabled", lambda: False)
    laws = ServingLawPool(SolPool(tmp_path / "pool"))
    monkeypatch.setattr(gallery, "sharedSolPool", laws)
    monkeypatch.setattr(sweep_runtime, "sharedSolPool", laws)

    walks: list = []
    # Both walkers: a Gallery layout keeps its speculating walk beside plain
    # decode (`_layout_laws`), a ladder-only rung has plain decode alone
    # (`_layout_law`).
    for name in ("_layout_laws", "_layout_law"):
        original = getattr(gallery, name)
        monkeypatch.setattr(
            gallery, name,
            lambda item, _o=original: walks.append(item[4]) or _o(item))
    cells: list = []
    cell = sweep_runtime.run_layout_cell
    monkeypatch.setattr(sweep_runtime, "run_layout_cell",
                        lambda c: cells.append(c) or cell(c))

    # Stage 1: the Gallery's cards. It walks, and it writes the bundle every
    # reader of those environments asks for.
    assert asyncio.run(ensureCardWalks([MODEL], list(GALLERY_GPUS)))
    assert walks, "the Gallery stage walked nothing"
    def world(p):
        cfg = (p if isinstance(p, gallery.ParallelConfig)
               else gallery.ParallelConfig.from_dict(p))
        return cfg.cluster_size

    ladder = [p for p in walks if world(p) > 64]
    assert ladder, ("the Gallery stage must walk the ladder's rungs too, or "
                    "the Scaling stage has to and the pool must grow to "
                    "take them")

    # Stage 2: the Scaling series. Its own environments aside, this is a
    # read — the Gallery's cards are already walked.
    walks.clear()
    assert asyncio.run(ensureSharedWalks([MODEL], list(GALLERY_GPUS)))
    assert walks == [], f"the Scaling stage re-walked {len(walks)} layouts"

    # Stage 3: the panel's answer. Every cell projects off the bundles.
    for _kind, _label, request in scaling_jobs([MODEL], list(GALLERY_GPUS)):
        asyncio.run(compute_parallel_sweep_cached(request))
    assert cells == [], (
        f"the sweep computed {len(cells)} cells the bundles should answer: "
        f"{[str(getattr(c, 'payload', c))[:60] for c in cells][:4]}")


@pytest.mark.regression  # a request then a warm, one model's bundle
def test_a_warm_grows_the_bundle_a_cold_request_left_narrow(monkeypatch,
                                                            tmp_path):
    """A request that beat the warm does not leave the panel paying for it.

    A cold Gallery request walks what the page draws and keeps that; the
    warm then has to GROW that bundle to the environment's full set. The
    pool used to refuse — it answered "what is here is still valid" to a
    writer offering more — and the bundle stayed narrow for good, so every
    reader of the ladder's rungs computed them. Here the order is the
    awkward one on purpose: request first, warm second.
    """
    import backend.api.gallery_frontier as gallery
    import backend.measure.pool as pool

    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.setattr(pool, "pool_enabled", lambda: False)
    laws = ServingLawPool(SolPool(tmp_path / "pool"))
    monkeypatch.setattr(gallery, "sharedSolPool", laws)

    view = gallery.FrontierView("H100-SXM")
    resolved = gallery._resolve_one(MODEL)[1]
    plan = gallery._walk_plan(resolved, view)
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    bundle_key = stored.serving_key(view).identity.key

    # The request: what the page draws, kept.
    asyncio.run(gallery._compute_frontier(
        MODEL, view, (gallery.NO_MEASUREMENTS, "none"), {"walk": plan}))
    narrow = len(laws.pool.recordIds(bundle_key) or ())
    assert narrow, "the request kept no records"

    # The warm: the environment's full set, into the same bundle.
    from backend.api.warm import ensureCardWalks
    from backend.inference.sweep_grid import GALLERY_GPUS

    assert asyncio.run(ensureCardWalks([MODEL], list(GALLERY_GPUS)))
    grown = len(laws.pool.recordIds(bundle_key) or ())
    assert grown > narrow, (
        f"the warm did not grow the bundle the request left narrow: "
        f"{narrow} records before, {grown} after")
    held = {gallery.StepLawKey.of_layout(stored.serving_key(view), layout
                                        ).record_name
            for layout in plan["layouts"]}
    assert held <= set(laws.pool.recordIds(bundle_key) or ()), (
        "the grown bundle is missing layouts of its environment's set")
