#!/usr/bin/env python3
"""Which laws an engine change actually moved: two SOL pools, law by law.

A release's pool is keyed on the engine (`fingerprint.result_version`), so
every bundle of the previous release sits under a key no reader of this one
asks for and the warm is cold whatever the edit was. That is the price of
the global code hash, and it is paid in walk time, which nothing here
shortens — a law is unchanged only once it has been computed again.

What is worth knowing after the warm is which laws the edit moved. A law's
stored bytes are the canonical JSON of the record that holds it, and the
pool keeps their digest beside them (`SolPool.recordDigests`), so the answer
is a comparison of digests between two generations. No walk, no parse:
seconds for a whole pool.

A pool holds its laws two ways (`ServingLawPool._linked`), and each is
compared under what does not move with the engine:

* a layout whose records are all served laws is written once under
  ``domain:<digest of those laws>``, and every environment that answers it
  alike keeps a LINK to that bundle. The law is compared there. The link is
  compared nowhere: its bytes state the content bundle's key, engine
  version and all, so they move on every release whatever the law did.
  Links are counted, so a reader sees nothing went unaccounted for;
* a record an environment HOLDS itself — a refusal, an error, a pipelined
  layout whose rows are one stage's, a measure table beside such a law — is
  compared as its own kind, under the card environment it is of, and
  reported apart. A held law states its card's capacity facts in the same
  record, so its bytes are a law and those facts together.

Which of the two an environment record is cannot be read off its name: a
name is a function of its layout, and one layout is served on one card and
refused on another under that same name (115 such records on the release
box's pool). The record itself says, and it is asked
(`ServingLawPool.storedKind`) — which also answers `unreadable`, for bytes
no reader can answer from: the audit names those rather than assume what
they held.

What a content bundle holds is a layout's law and the measure tables written
beside it (`sol_law.splitMeasureViews`), and this compares both: they are
what the release stored. Its own key carries the digest of the laws in it,
so it is no pairing key across generations: a moved law lands under a key that never
existed before. What does pair is the deployment the bundle states — the
model, the layout, the precision and the producer's anchor — with the engine
version and that digest left out. Two cards that answer a layout's decisions
differently keep two content bundles of one deployment, so the laws of a
deployment are compared as a SET of digests per record: what both
generations hold is unchanged, the rest moved.

    python tools/sol_formula_diff.py \\
        --old-pool /path/to/previous-sol-pool \\
        --new-pool ~/.cache/huggingarch/sol-pool --list
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.inference.sol_data import ServingLawPool
from backend.inference.sol_pool import SolPool

#: A content bundle's card, as `ServingLawPool._linked` writes it: the
#: digest of the laws inside, in the place a card environment names a card.
CONTENT_CARD = "domain:"
#: What becomes of a record between two generations.
KINDS = ("same", "moved", "new", "gone")


def _deployment(content: dict) -> str:
    """The deployment a bundle's laws are OF, as its own manifest states it:
    its content identity without the model (the caller groups by that) and
    without the card — a content bundle's card is the digest of the very
    laws being compared, and keying on it would make every moved law a new
    one."""
    return json.dumps(
        {name: value for name, value in content.items()
         if name not in ("model", "card")},
        sort_keys=True, separators=(",", ":"), default=str)


def _laws(root: Path) -> tuple[dict[tuple[str, str, str], set[str]],
                               dict[tuple[str, str, str], set[str]],
                               dict[str, int],
                               dict[str, list[str]]]:
    """A pool's records, by what they hold (module docstring):

    * the content bundles' records, as
      ``(model, deployment, record) -> {digest}``: a layout's law and the
      measure tables written beside it;
    * the records an environment holds itself, as
      ``(model, card, record) -> {digest}``;
    * per model, how many links there are — compared nowhere, counted so a
      reader can see nothing went unaccounted for;
    * per model, the records whose bytes could not be read at all.

    That last one is a pool this cannot audit, not a record to guess at: a
    record the index names and the shard cannot answer is neither a law nor
    a link, and comparing its index digest would read an unreadable link as
    a law that moved. It is named in the report instead.
    """
    pool = SolPool(root)
    laws: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    held: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    links: dict[str, int] = defaultdict(int)
    unreadable: dict[str, list[str]] = defaultdict(list)
    served = ServingLawPool(pool)
    for key in pool.bundleKeys():
        manifest = pool.manifest(key) or {}
        content = (manifest.get("identity") or {}).get("content") or {}
        model = str(content.get("model") or "")
        card = str(content.get("card") or "")
        digests = pool.recordDigests(key)
        if card.startswith(CONTENT_CARD):
            deployment = _deployment(content)
            for recordId, digest in digests.items():
                laws[(model, deployment, recordId)].add(digest)
            continue
        for recordId, digest in digests.items():
            # The record says which it is; its name cannot
            # (`ServingLawPool.storedKind`).
            kind = served.storedKind(key, recordId)
            if kind == "unreadable":
                unreadable[model].append(f"{key}/{recordId}")
            elif kind == "link":
                links[model] += 1
            else:
                held[(model, card, recordId)].add(digest)
    return dict(laws), dict(held), dict(links), dict(unreadable)


def _classify(old: dict[tuple[str, str, str], set[str]],
              new: dict[tuple[str, str, str], set[str]],
              by_model: dict[str, dict[str, list[str]]],
              prefix: str) -> None:
    """Fold one kind of record's two generations into the per-model counts
    under `<prefix>same` … `<prefix>gone`."""
    for key, digests in new.items():
        model, _where, recordId = key
        counts = by_model[model]
        was = old.get(key)
        if was is None:
            counts[prefix + "new"].extend([recordId] * len(digests))
            continue
        # A record answered with other bytes than it was is one MOVED law,
        # not one gone and one new: those two are the surplus, where a
        # deployment holds more laws of this record (another card answering
        # its decisions otherwise) in one generation than in the other.
        here, there = digests - was, was - digests
        moved = min(len(here), len(there))
        counts[prefix + "same"].extend([recordId] * len(digests & was))
        counts[prefix + "moved"].extend([recordId] * moved)
        counts[prefix + "new"].extend([recordId] * (len(here) - moved))
        counts[prefix + "gone"].extend([recordId] * (len(there) - moved))
    for key, digests in old.items():
        if key not in new:
            by_model[key[0]][prefix + "gone"].extend([key[2]] * len(digests))


def diff(old_root: Path, new_root: Path) -> dict[str, dict[str, list[str]]]:
    """Per model: the content records unchanged, moved, new or gone; the
    same of the records an environment holds itself (`held_*`); the links,
    counted (`links`); and the records neither generation could be read out
    of (`unreadable`)."""
    old, old_held, old_links, old_bad = _laws(old_root)
    new, new_held, new_links, new_bad = _laws(new_root)
    by_model: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {kind: [] for kind in
                 KINDS + tuple("held_" + kind for kind in KINDS)
                 + ("links", "unreadable")})
    _classify(old, new, by_model, "")
    _classify(old_held, new_held, by_model, "held_")
    for model in set(old_links) | set(new_links):
        by_model[model]["links"] = [""] * max(old_links.get(model, 0),
                                              new_links.get(model, 0))
    for model in set(old_bad) | set(new_bad):
        by_model[model]["unreadable"] = (old_bad.get(model, [])
                                         + new_bad.get(model, []))
    return dict(by_model)


def report(old_root: Path, new_root: Path, *, show: bool = False) -> int:
    """Print the per-model counts; return how many laws moved."""
    found = diff(old_root, new_root)
    every = (KINDS + tuple("held_" + kind for kind in KINDS)
             + ("links", "unreadable"))
    totals = {kind: 0 for kind in every}
    for model in sorted(found):
        counts = found[model]
        for kind in every:
            totals[kind] += len(counts[kind])
        print(f"{model}: {len(counts['same'])} unchanged · "
              f"{len(counts['moved'])} moved · {len(counts['new'])} new · "
              f"{len(counts['gone'])} gone · held "
              f"{len(counts['held_same'])}/{len(counts['held_moved'])} "
              f"unchanged/moved · {len(counts['links'])} links", flush=True)
        if show:
            for kind in ("moved", "new", "gone", "held_moved"):
                for recordId in sorted(set(counts[kind]))[:40]:
                    print(f"    {kind}: {recordId}", flush=True)
        for where in counts["unreadable"][:40]:
            print(f"    UNREADABLE: {where}", flush=True)
    held = sum(totals[kind] for kind in ("same", "moved", "new"))
    share = (100.0 * totals["same"] / held) if held else 0.0
    held_total = sum(totals["held_" + kind]
                     for kind in ("same", "moved", "new"))
    print(f"TOTAL {held} content records (a layout's law and the measure "
          f"tables beside it) · {totals['same']} unchanged ({share:.1f}%) · "
          f"{totals['moved']} moved · {totals['new']} new · "
          f"{totals['gone']} gone", flush=True)
    print(f"      {held_total} records an environment holds itself (a "
          f"refusal, an error, a pipelined layout, a measure table) · "
          f"{totals['held_same']} unchanged · {totals['held_moved']} "
          f"moved · {totals['held_new']} new · {totals['held_gone']} "
          f"gone · {totals['links']} links compared nowhere", flush=True)
    if totals["unreadable"]:
        print(f"      {totals['unreadable']} records could not be read out "
              f"of their shard: this pool is not whole, and they are "
              f"compared as nothing", flush=True)
    return totals["moved"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--old-pool", type=Path, required=True)
    parser.add_argument("--new-pool", type=Path, required=True)
    parser.add_argument("--list", action="store_true", dest="show",
                        help="name the records that moved, are new or gone")
    arguments = parser.parse_args(argv)
    report(arguments.old_pool.expanduser(), arguments.new_pool.expanduser(),
           show=arguments.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
