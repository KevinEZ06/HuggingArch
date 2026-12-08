"""A user's own module, as the describe path stores one: one overlay.

A module of your own is a draft component plus the host model that calls it,
both inside the caller's serving overlay — the only place such a model
exists, which is why the bench takes an `overlay_dir` at all. Two consumers
build the same thing (the bench's own gate test, and the worker's keep-gate
test), so it is built here once.
"""
from __future__ import annotations

import json
from pathlib import Path

from tests.offers_component import MODULE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MODELS = PROJECT_ROOT / "backend/arch/models"

MODEL_ID = "custom:probe"
#: The library model the host is written on, and the slot the module fills.
BASE = "llama"
SLOT = "attention"

__all__ = ["BASE", "MODEL_ID", "MODULE", "SLOT", "own_module_overlay"]


def _host_spec(*, in_its_slot: bool) -> str:
    """The host: the base model with one slot pointed at the module.

    The whole `components:` map, because `base:` replaces a mapping
    wholesale (`loader.merge_base_documents`) — and read off the base's own
    yaml rather than written down here, so renaming a slot in the library
    cannot leave this fixture benching a different graph and still green.
    """
    from backend.arch.yaml_load import load_yaml

    base = load_yaml((_MODELS / f"{BASE}.yaml").read_text()) or {}
    components = dict(base.get("components") or {})
    assert components.get(SLOT), f"{BASE}.yaml fills no {SLOT} slot"
    if in_its_slot:
        components[SLOT] = MODULE
    lines = "\n".join(f"  {slot}: {name}"
                      for slot, name in sorted(components.items()))
    return (f"base: {BASE}\nmatch:\n  model_id: [{MODEL_ID}]\n"
            f"drafts: [{MODULE}]\ncomponents:\n{lines}\n")


def own_module_overlay(tmp_path, monkeypatch, *,
                       in_its_slot: bool = True) -> str:
    """A serving overlay holding `MODULE` and the host `MODEL_ID`. With
    `in_its_slot=False` the host's slot points back at the library component
    instead — the draft still travels and is still listed under `drafts:`,
    but nothing calls it, which is the state a hand edit can leave behind."""
    from backend.spec_worker import overlay as ov
    from backend.spec_worker.bundle import FormalSource, normalize_bundle

    monkeypatch.setenv("HA_USER_SPECS_ROOT", str(Path(tmp_path) / "user_specs"))
    draft = (PROJECT_ROOT / "backend/arch/components/library"
             / "gqa_attention.yaml").read_text()
    config = json.loads(
        (PROJECT_ROOT / "backend/arch/snapshots"
         / "meta-llama__Llama-3.2-1B.json").read_text())["config"]
    bundle = normalize_bundle(
        MODEL_ID, _host_spec(in_its_slot=in_its_slot),
        [{"path": f"backend/arch/components/drafts/{MODULE}.yaml",
          "body": draft}],
        FormalSource.from_deployment())
    return ov.scratch_user_spec(
        "u1", MODEL_ID, bundle, {"model_id": MODEL_ID, "config": config})
