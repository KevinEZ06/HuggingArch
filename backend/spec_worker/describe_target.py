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
written with `offers_component=target.offers_component`. Only a FIRST
describe turn is told what to write; everything that re-walks a record
reads it off that record instead, through one builder (`of_record`) — a
follow-up turn, Agent Fix, Refine, a review, a re-check, a hand save, a
restore. Two builders, one authority — which is what lets the keep-gate read a single
producer (`worker._offers_component`).

The difference between the two lives here, in one object, rather than as a
condition inside the task text: a prompt builder asks the target what to
write, and a third kind of target would be written here once. The same
object answers the two questions a run that re-walks an EXISTING record
asks — what its prompt must say about the thing it is working on
(`working_rule`), and whether the bundle it produced still serves what the
record declares (`offered_by`) — so Agent Fix, Refine, a review, a hand
save and a restore read one authority instead of each deciding for itself
what a module record is.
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

    @classmethod
    def of_record(cls, record: dict) -> "DescribeTarget":
        """What an existing record offers, from the record's own column
        (`offers_component`, migration 0029).

        Every run that re-walks a record rather than being told what to
        write builds its target here — a describe follow-up, Agent Fix, a
        review, Refine, a re-check, a hand save, a restore — so they cannot
        read the column differently, and no raw read of the column is left
        in a consumer. The column is named, not `.get`: a row that
        does not answer for it is a bug in whoever read the row, and the
        two record backends both answer it (`records._read_leaf`,
        `spec_generations._RECORD_COLUMNS`). The slot is not re-read: by
        the time a record exists its host spec holds it, and a second copy
        would be a second answer.

        A model's record offers nothing, which is `A_MODEL`."""
        return cls(component=record["offers_component"])

    @property
    def offers_component(self) -> Optional[str]:
        """What the record this turn writes offers, as the record's own
        column means it: the component for a module, nothing for a model."""
        return self.component

    @property
    def is_module(self) -> bool:
        return self.component is not None

    def working_rule(self) -> str:
        """What every prompt built for this record has to say about WHAT it
        is working on — `""` for a model, which needs nothing said.

        A module's record holds two files of very different standing, and a
        run told only the model id reads the host as the thing it works on:
        the host IS the spec named after the model, and nothing in a
        generate / refine / fix / review prompt said otherwise. So a fix
        would faithfully repair the host — grow it, or point its slot back
        at a library component — and the record would go on offering a
        module it no longer serves.

        Written here because this object is already the one authority on
        what a record offers: a prompt builder asks the target, and a third
        kind of target words its rule once, in this file, instead of once
        per task body."""
        if not self.is_module:
            return ""
        return (
            f"## What this record offers: the module `{self.component}`\n\n"
            f"This record holds the component `{self.component}` plus the "
            f"smallest host model that exercises it. `{self.component}` is "
            f"the subject: it holds the graph, and a change to this record "
            f"is a change to it. The host is a probe — it gives the "
            f"component bound dims, a role and a call site — not a model "
            f"anyone deploys: keep it minimal, and do not grow it into a "
            f"fuller or more realistic model. The spec must go on listing "
            f"`{self.component}` under its top-level `drafts:` and calling "
            f"it at its slot; a result whose spec no longer serves "
            f"`{self.component}` is refused, and nothing is written back."
        )

    def offered_by(self, bundle) -> bool:
        """Whether `bundle` still serves what this target declares.

        Asked of the bundle, after normalization, because that is where the
        answer is made: `served_drafts` is the `drafts:` list normalization
        kept, so a draft the spec stopped listing has already fallen out,
        and one that resolved to a same-signature component of the shared
        tree counts as served although no file of its own travels.

        A target that declares no module is served by every bundle — there
        is nothing for one to drop."""
        if not self.is_module:
            return True
        return self.component in bundle.served_drafts

    def dropped_why(self) -> str:
        """Why a bundle `offered_by` rejects cannot be written as this
        record: one sentence, so a hand save, a restore and an agent fix
        refuse the same fact in the same words, each adding its own next
        step."""
        return (f"this record offers the module {self.component}, and these "
                f"files no longer serve it: "
                f"components/drafts/{self.component}.yaml has to be there "
                f"and listed under the spec's `drafts:`")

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
