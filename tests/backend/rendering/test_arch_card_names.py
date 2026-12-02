"""The architecture view names a card by what its blocks are, never by
where its template runs in the whole stack.

A card draws some of a template's layers — a run, one position of a
cycle — and says which beside its name. A name that also said where the
template runs overall (`61 layers from 1`, Kimi-K3's KDA layers) put a
second, different layer set on the card: on the card for layers 1–2, on
each cycle position, on the variant for layers 4, 8, ….
"""
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from tests.snapshots import STRUCTURAL_SNAPSHOT_IDS, shared_loader
from backend.rendering import build_architecture_view

SNAPSHOTS_DIR = PROJECT_ROOT / "backend" / "arch" / "snapshots"

# First: Kimi-K3, whose KDA template runs both before a cycle and in three
# of its four positions, and in one of them beside its block-start variant.
_FIRST = "moonshotai/Kimi-K3"
_MODELS = sorted(STRUCTURAL_SNAPSHOT_IDS, key=lambda m: m != _FIRST)


def _view(model_id: str):
    from backend.arch.eval.program import Program
    snap = json.loads((SNAPSHOTS_DIR / f"{model_id.replace('/', '__')}.json")
                      .read_text())
    resolved = shared_loader().match(snap["config"], model_id=model_id)
    program = Program.of(resolved)
    summary = {"attention_info": {}, "hidden_size": 0, "num_layers": 0,
               "ffn_info": {"ffn_type": "moe", "num_experts": 0, "top_k": 0},
               "vocab_size": program.headline.vocab, "total_params": 0}
    view = build_architecture_view(summary, [], resolved, str, snap["config"])
    return view, program


def _cards(cards):
    """Every card that draws blocks, through cycles and kind cards."""
    for card in cards or ():
        if not isinstance(card, dict):
            continue
        if card.get("template") or card.get("variants"):
            yield card
        yield from _cards(card.get("cycle_blocks"))
        yield from _cards(card.get("variants"))


@pytest.mark.parametrize("model_id", _MODELS)
def test_a_card_is_named_by_what_it_is_not_where_its_template_runs(model_id):
    """Read against the walk's own invocations (`BlockMeta`), not the
    labeller: a card that names the layers it draws stands for some of
    its template's layers and reads the template's `bare_name` — never
    the stack-wide `short_name`, unless the two are the same — a kind
    card its kind; a card that names no layers draws the template whole
    and reads `short_name`. Every template reads one way on every card."""
    view, program = _view(model_id)
    meta, runs_at = {}, {}
    for block in program.blocks:
        meta.setdefault(block.name, block.meta)
        runs_at.setdefault(block.name, set()).update(
            block.meta.layer_indices or ())
    cards = list(_cards(view["layers"]))
    for section in view.get("extra_sections") or ():
        cards += _cards(section.get("sub_layers"))
    assert cards, model_id
    names: dict = {}
    for card in cards:
        if card.get("variants"):
            kinds = {meta[v["template"]].family_name for v in card["variants"]}
            assert {card["name"]} == kinds, (card["name"], kinds)
            continue
        m = meta[card["template"]]
        if "layers" not in card:
            assert card["name"] == m.short_name, (card["name"], m.short_name)
            continue
        # Some of the template's layers, named without where it runs.
        assert set(card["layers"]) <= runs_at[card["template"]], card["layers"]
        assert card["name"] == m.bare_name, (card["name"], m.bare_name,
                                             card["layers"])
        names.setdefault(card["template"], set()).add(card["name"])
    assert {t: n for t, n in names.items() if len(n) > 1} == {}
