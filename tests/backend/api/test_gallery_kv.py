"""The gallery's KV leaderboard: each model's per-request cache under every
preset that sets only the cache, from the same facts walk."""
from __future__ import annotations

import backend.api.gallery_overview as g


def test_the_leaderboard_offers_the_cache_only_presets():
    assert list(g.KV_PRECISIONS) == ["as_shipped", "kv_fp8", "kv_nvfp4"]
    assert [p["id"] for p in g._kv_precisions()] == list(g.KV_PRECISIONS)


def test_each_precision_prices_the_cache_in_its_own_format():
    config, resolved, _ = g._resolve_one("meta-llama/Llama-3.2-1B")
    kv = g._model_facts_sync("meta-llama/Llama-3.2-1B", config, resolved)[
        "kv_per_request"]
    assert set(kv) == set(g.KV_PRECISIONS)
    for seq in map(str, g.KV_SEQ_LENS):
        shipped = kv["as_shipped"][seq]["result_bytes"]
        # BF16 → FP8 halves it; NVFP4 is half a byte plus an E4M3 scale
        # per 16 elements: 9/32 of BF16.
        assert kv["kv_fp8"][seq]["result_bytes"] == shipped / 2
        assert kv["kv_nvfp4"][seq]["result_bytes"] == shipped * 9 / 32


def test_each_precision_names_its_cache():
    config, resolved, _ = g._resolve_one("meta-llama/Llama-3.2-1B")
    facts = g._model_facts_sync("meta-llama/Llama-3.2-1B", config, resolved)
    ids = facts["kv_cache_identity"]
    assert set(ids) == set(g.KV_PRECISIONS)
    # Another cache format is another cache.
    assert len(set(ids.values())) == len(ids)


def test_each_precision_names_its_cache_dtypes():
    config, resolved, _ = g._resolve_one("meta-llama/Llama-3.2-1B")
    dtypes = g._model_facts_sync(
        "meta-llama/Llama-3.2-1B", config, resolved)["kv_dtypes"]
    assert dtypes["as_shipped"] == ["BF16"]
    assert set(dtypes) == set(g.KV_PRECISIONS)


def test_the_facts_name_the_architecture_the_model_is():
    """`arch_identity` is the digest the page folds its default selection
    on (`web/src/galleryPick.ts`): equal digests draw one curve. Served
    from `arch_dims_fingerprint`, not restated here — and present, because
    a facts entry without it folds nothing and nobody notices."""
    from backend.arch.loader import arch_dims_fingerprint

    def facts(model_id: str) -> dict:
        config, resolved, _ = g._resolve_one(model_id)
        return g._model_facts_sync(model_id, config, resolved)

    v3 = facts("deepseek-ai/DeepSeek-V3")
    assert v3["arch_identity"] == arch_dims_fingerprint(
        g._resolve_one("deepseek-ai/DeepSeek-V3")[1])
    # One architecture at one set of sizes under two names: one digest.
    assert facts("deepseek-ai/DeepSeek-R1")["arch_identity"] == v3["arch_identity"]
    # Another model is another digest.
    assert facts("meta-llama/Llama-3.2-1B")["arch_identity"] != v3["arch_identity"]


def test_a_model_with_no_spec_states_no_architecture():
    """The field is there and empty, rather than missing: the page reads
    `arch_identity` off every row, and a model that stands alone because
    its spec did not resolve must not fold onto another one that did."""
    assert g._empty_facts("nobody/unresolved")["arch_identity"] is None
