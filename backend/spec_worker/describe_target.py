"""What a describe turn is asked to write: a model, or a module of its own.

A turn writes one of two things. A **model** is the whole thing: a config
and a spec, which is what describing has always produced. A **module** is a
component graph the library does not have — a different attention, a gate —
plus the small model that exercises it: the component's **host**, which
gives it bound dims, a role, a call site and a verdict from the same
validate (`checkpoint: absent`).

Both are one record. Which one a record holds is declared on the record
(`offers_component`, migration 0029) and nothing infers it from a name or a
slot, so this descriptor is that same fact while the turn runs: the route
builds it from the request, the prompt is written from it, and the record is
written with `offers_component=target.offers_component`. A follow-up turn
rebuilds it from the record rather than being told again, and so does a run
that is not a describe turn at all: Agent Fix re-walks an existing record,
so `record_jobs` builds one from that record's own column. Three builders,
one authority — which is what lets the keep-gate read a single producer
(`worker._offers_component`).

The difference between the two lives here, in one object, rather than as a
condition inside the task text: a prompt builder asks the target what to
write, and a third kind of target would be written here once.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .overlay import overlay_drafts_dir


@dataclass(frozen=True)
class DescribeTarget:
    """A turn's target. `component` names the module this turn writes, and
    `slot` the host slot that calls it; a model names neither."""

    component: Optional[str] = None
    #: The host slot the component fills. A first turn is told which one; a
    #: follow-up is not, because by then the host spec holds it and this is
    #: not a second copy of it.
    slot: Optional[str] = None

    @property
    def offers_component(self) -> Optional[str]:
        """What the record this turn writes offers, as the record's own
        column means it: the component for a module, nothing for a model."""
        return self.component

    @property
    def is_module(self) -> bool:
        return self.component is not None

    def draft_path(self, target_root: str) -> Path:
        """Where the component yaml goes: a draft file, not `library/`.
        A draft is visible only to the spec that lists it under `drafts:`
        (`arch/components/README.md`), which is what keeps one user's
        module out of every other spec's namespace."""
        return overlay_drafts_dir(Path(target_root)) / f"{self.component}.yaml"

    def heading(self, model_id: str) -> str:
        if self.is_module:
            return (f"# Task: write the module `{self.component}`, and "
                    f"`{model_id}` as the model that hosts it")
        return f"# Task: write the model `{model_id}` from its description"

    def files(self, model_id: str, spec_path, snapshot_path,
              target_root: str) -> list[str]:
        """The files the agent must write, in the order they are numbered in
        the prompt. The snapshot and the spec are common to both targets;
        a module adds its component yaml, and asks the spec to call it."""
        config = (
            f"`{snapshot_path}` — JSON of the form "
            f"`{{\"model_id\": \"{model_id}\", \"config\": {{...}}}}`. "
            f"`config` is the model's config.json: every number the spec "
            f"reads (`config.<field>`), `model_type`, and `torch_dtype` (the "
            f"dtype its weights are stored in). Use the field names "
            f"transformers models use (`hidden_size`, "
            f"`num_attention_heads`, …).")
        if not self.is_module:
            return [config, (
                f"`{spec_path}` — the spec. Compose it from library "
                f"components wherever one fits (read "
                f"`backend/arch/components/library/` and "
                f"`backend/arch/models/` for bases you can name with "
                f"`base:`); keep anything new inline under the file's "
                f"top-level `blocks:`, with no draft files. Set "
                f"`match: {{ model_id: [{model_id}] }}` and write no "
                f"top-level `name:`. Weight precision other than "
                f"`torch_dtype` (FP8 experts, …) goes in `quant_context`.")]
        return [
            f"`{self.draft_path(target_root)}` — the module itself: one "
            f"component yaml named `{self.component}`, with its own "
            f"`role:`"
            + (f" (`{self.slot}`)" if self.slot else "")
            + f" and its own `blocks:` / forward. This is the "
            f"file that is yours to keep and compare, so it holds the "
            f"graph — not the host. The system prompt's rule about asking "
            f"which existing components already hold a draft's graph "
            f"applies to it: if one of them IS what was asked for, say so "
            f"in your closing message instead of restating it.",
            config,
            f"`{spec_path}` — the host: the smallest spec that exercises "
            f"the module. Name a library model with `base:` so the dims "
            f"come from a real model, list your component under a "
            f"top-level `drafts: [{self.component}]`, and point "
            + (f"the `{self.slot}` slot" if self.slot
               else f"the slot that already calls it")
            + f" at it. `base:` is a shallow merge and a mapping is "
            f"replaced wholesale (`loader.merge_base_documents`), so write "
            f"the WHOLE `components:` map your base resolves to — its own "
            f"entries and the ones it inherits through its own `base:` — "
            f"with that one entry changed. A map holding only your entry "
            f"drops every other component and the spec no longer "
            f"evaluates. Set "
            f"`match: {{ model_id: [{model_id}] }}` and write no top-level "
            f"`name:`. Change nothing else about the base.",
        ]

    def closing(self) -> str:
        if self.is_module:
            return (f"Finish with a short message in the user's language: "
                    f"what the module does, which role it fills, and which "
                    f"host you put it in, then a list headed `Assumed:` "
                    f"with every value you chose that the description did "
                    f"not give, one `name: value` per line.")
        return ("Finish with a short message in the user's language: what "
                "you built and from which components, then a list headed "
                "`Assumed:` with every value you chose that the description "
                "did not give, one `name: value` per line.")


#: What a turn writes when nothing says otherwise.
A_MODEL = DescribeTarget()
