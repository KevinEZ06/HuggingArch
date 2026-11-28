"""The SOL-pool migration that grows a partial Scaling walk bundle."""

from __future__ import annotations

from backend.code_trace.provider import recording
from backend.inference.sol_pool import SolPool
from backend.measure.scope import NONE, ResultIdentity
from tools.migrate_scaling_walks import BundlePlan, extend_bundle


def identity(name: str) -> ResultIdentity:
    return ResultIdentity(
        kind="migration-test",
        version=name,
        content={"name": name},
        scope=NONE,
        reads=False,
    )


def test_a_partial_bundle_is_extended_without_rewalking_old_records(tmp_path):
    pool = SolPool(tmp_path)
    who = identity("walk")
    with recording():
        assert pool.write(
            who,
            [
                ("old-0", {"record": 0}),
                ("old-1", {"record": 1}),
            ],
            metadata={"surface": "gallery"},
        )

    plan = BundlePlan(
        identity=who,
        model="test/model",
        walk_card="TEST",
        cards=("TEST",),
        order=("old-0", "old-1", "new-0"),
        missing=(("new-0", object()),),
        metadata={"surface": "gallery-and-scaling"},
    )

    def compute(layouts):
        with recording() as rec:
            value = {"record": 2}
        return [(value, rec["trace"])]

    assert extend_bundle(pool, plan, compute)

    assert pool.recordIds(who.key) == plan.order
    assert pool.record(who.key, "old-0") == {"record": 0}
    assert pool.record(who.key, "old-1") == {"record": 1}
    assert pool.record(who.key, "new-0") == {"record": 2}
    assert pool.manifest(who.key)["record_count"] == 3
    assert pool.manifest(who.key)["metadata"] == {"surface": "gallery-and-scaling"}

    # The second pass is a no-op: the complete bundle is already there.
    assert not extend_bundle(pool, plan, lambda layouts: [])


def test_a_dry_run_reports_missing_work_without_touching_the_pool(tmp_path):
    pool = SolPool(tmp_path)
    who = identity("dry")
    with recording():
        assert pool.write(who, [("old-0", {"record": 0})])
    before = pool.recordIds(who.key)

    plan = BundlePlan(
        identity=who,
        model="test/model",
        walk_card="TEST",
        cards=("TEST",),
        order=("old-0", "new-0"),
        missing=(("new-0", object()),),
        metadata={},
    )

    assert extend_bundle(pool, plan, lambda layouts: [], dry_run=True)
    assert pool.recordIds(who.key) == before
    assert pool.record(who.key, "new-0") is None


def test_a_migrated_record_has_the_shape_the_bundle_readers_open(monkeypatch):
    """A migrated layout is stored as the pool's walk record, not as the
    bare walk: `keepSharedWalk` and the Scaling projection both open
    `record["walk"]`, so a bare walk reads as missing to the one and fails
    the other."""
    import tools.migrate_scaling_walks as migration
    from backend.api.gallery_frontier import walkRecord
    from backend.inference.parallel_config import ParallelConfig

    layout = ParallelConfig(tp_attention=2, tp_dense_ffn=2, tp_moe_expert=2)
    walked = {"schema": "walk", "phases": {}}
    monkeypatch.setattr(
        migration.compute_pool, "run_parallel",
        lambda fn, items: [(walked, "trace") for _item in items])
    [(record, trace)] = migration._compute_layouts("model", ["CARD"], [layout])
    assert record == walkRecord(layout, walked)
    assert record["walk"] is walked
    assert record["parallel"] == layout.to_dict()
    assert trace == "trace"
