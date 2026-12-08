"""The work order of a fix run: what someone said is wrong with a stored
spec, and who said it.

Agent Fix repairs named defects — it never free-runs over a spec nobody
complained about. "What to repair" used to be three separate formal
parameters decided by a chain of `if`s in the account route (`review_report`
for a NO_PASS review, `work_order` for a re-check's errors, the seeded
`BlockedBundle`'s refusals for a record that will not load), so a fourth
producer — a reviewer's comments on the pull request that contributes the
spec — had nowhere to be declared, and the account page could only offer Fix
when a review had already failed.

So the work order is one declared fact. Its producers are declared too, as
`Producers`: a caller hands over the reader for EVERY producer, so a caller
that forgets one fails to build it rather than quietly running a fix on a
smaller work order (which nothing would notice — a short order does not
crash, it just repairs less).

Each item's `Origin` says who produced it, and through the origin, how the
fix prompt must frame it (`Framing`):

  * `REFUSAL` — our own deterministic checks refused the spec (the loader's
    refusals, a re-check's validation errors). Every one must be resolved.
  * `AUDITED` — a review's report. Its findings are checked one by one
    against this run's snapshot before any of them orders an edit
    (`review_evidence`), so it is neither a refusal nor raw human text.
  * `CLAIM` — someone's words: a PR reviewer's comment, the owner's own
    instruction. config.json, the checkpoint and the staged source outrank
    them; a claim they contradict is reported back, not applied.

The framing is what the prompt actually branches on, and it is the whole
reason the distinction is declared rather than left to each section.

The producers live here rather than in the route that happens to read them,
so every caller — the account route, an admin route, a database-less local
run (`record_jobs`) — resolves the same list. Nothing here imports
`backend.service`: the PR producer is `github.pr_change_requests`, which
builds `Item`s in the service layer where the GitHub facts live, and this
module declares their shape (`pr_item`).
"""
from __future__ import annotations

import enum
import hashlib
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

from .bundle import record_fingerprint
from .outcome import GenerationStatus

#: A `CLAIM` item's text is truncated to this many characters: it is text a
#: person typed or pasted, and a pasted log must not crowd out the ground
#: truth. A `REFUSAL` or `AUDITED` item is NEVER truncated — a review report
#: is a structured document (validator block, Table F, Table S, then the
#: defects), and cutting its head off leaves `review_evidence` parsing a
#: table with no findings in it, which reads as "this review orders nothing".
TEXT_LIMIT = 4000

#: How many of an origin's items the account page previews.
PREVIEW_ITEMS = 5

#: An item's name in the prompt and in a fix run's answers (`Item.tag`).
TAG_PREFIX = "WO-"
TAG_LEN = 6


class Framing(enum.Enum):
    """How the fix prompt must present an item (see module docstring)."""

    REFUSAL = "refusal"
    AUDITED = "audited"
    CLAIM = "claim"


class Origin(enum.Enum):
    """Who produced an item. Declared in the order the prompt presents them:
    what our own checks refused, then the audited review, then the claims.
    That declaration order IS the order — there is no second list of it."""

    LOAD_REFUSAL = ("load_refusal", Framing.REFUSAL)
    RECHECK = ("recheck", Framing.REFUSAL)
    REVIEW = ("review", Framing.AUDITED)
    PR_FEEDBACK = ("pr_feedback", Framing.CLAIM)
    OWNER_NOTE = ("owner_note", Framing.CLAIM)

    def __init__(self, key: str, framing: Framing):
        self.key = key
        self.framing = framing


@dataclass(frozen=True, eq=False)
class Item:
    """One thing to repair. `where` points at it (a file:line, a PR comment's
    path:line) and `who` names the person behind a `CLAIM` — both are shown
    to the fix agent so it can go and check the claim.

    An item has a name of its own, its `tag` (`WO-` + a digest of what it
    says and who said it). The prompt shows it, the fix agent answers by it
    (`Answers`), and a repair loop tells rounds apart by it. The digest is
    of the item, not of its position: the same complaint read in a later
    round is the same item, and the digest is taken over everything the
    person said, not over the part that fits in a prompt. It is a short
    digest, though, and `tag` says what that costs."""

    origin: Origin
    text: str
    where: str = ""
    who: str = ""

    def __post_init__(self):
        text = (self.text or "").strip()
        if self.framing is Framing.CLAIM and len(text) > TEXT_LIMIT:
            # The tag is of what the person actually said, so it is taken
            # BEFORE the text is cut for the prompt: two 5,000-character
            # comments that differ only past the limit are two different
            # complaints, and one answered must not settle the other.
            object.__setattr__(self, "_full_text", text)
            text = text[:TEXT_LIMIT] + " …(truncated)"
        object.__setattr__(self, "text", text)

    def __eq__(self, other) -> bool:
        """Two items are the same item exactly when they have the same name
        (`tag`). One definition of identity: the field-by-field default would
        disagree with it — a CLAIM's `text` is cut for the prompt while its
        tag digests what the person actually said — so two complaints that
        differ only past the cut would be `==` and hash alike while naming
        different tags."""
        return isinstance(other, Item) and other.tag == self.tag

    def __hash__(self) -> int:
        return hash(self.tag)

    @property
    def framing(self) -> Framing:
        return self.origin.framing

    @property
    def tag(self) -> str:
        """This item's name in the prompt and in a fix run's answers.

        Short enough for a person to read in a log line, which is also its
        limit: 24 bits of digest, so a work order of a few dozen items has a
        collision chance in the 1e-5 range. Two items that collided would be
        read as one complaint — the fix would be ordered once and one answer
        would settle both. That is the cost of a readable name; nothing here
        relies on the tag being unforgeable."""
        full = getattr(self, "_full_text", self.text)
        digest = hashlib.sha1(
            "\n".join((self.origin.key, full, self.where, self.who))
            .encode("utf-8"), usedforsecurity=False).hexdigest()
        return f"{TAG_PREFIX}{digest[:TAG_LEN]}"


@dataclass(frozen=True)
class Read:
    """What one producer says: the items it names, and what it could not
    read.

    Three answers, not two, and one shape for all three — nothing (`Read()`),
    these items (`Read(items)`), and "some or all of this is unknown"
    (`Read(items, ("GitHub returned 502",))`). The third has to be sayable,
    because "GitHub returned 502" is not "the reviewers are happy": a
    producer that could not be read, read as a producer with nothing to say,
    makes a repair campaign report a record with an unresolved review thread
    on it as fully repaired. Silent read, green conclusion, nothing in
    between to notice.

    No `of()` classmethod, and no sequence accepted in its place: a reader
    whose type is `Read` cannot answer `()` for "I could not read it" by
    accident, and that mistake is the whole reason this type exists — the
    same argument `Producers` makes for having no defaults.

    Partial is the common case and the reason this is a value rather than an
    exception: a pull request whose threads were read but whose authors'
    write access could not be checked names SOME items and leaves the rest
    unknown. `resolve` merges both halves onto the order
    (`WorkOrder.unread`)."""

    items: tuple[Item, ...] = ()
    #: One plain sentence per thing that could not be read, for the person.
    unread: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorkOrder:
    """The items a fix run is asked to repair, in the order the prompt
    presents them. Empty means there is nothing to fix — Agent Fix refuses
    rather than letting an agent rewrite a spec nobody complained about —
    and empty WITH `unread` entries means something else again: nobody can
    say whether there is anything to fix."""

    items: tuple[Item, ...] = ()
    #: One sentence per thing a producer could not read (`Read.unread`), in the
    #: producers' declaration order. An order with entries here is not a
    #: statement that nothing names a defect, and no consumer may read it as
    #: one: the page says so, and a campaign stops instead of concluding.
    unread: tuple[str, ...] = ()

    @classmethod
    def of(cls, *groups: Iterable[Item], unread: Sequence[str] = ()) -> "WorkOrder":
        """One work order from several producers' items, deduplicated on
        each item's own name (`Item.tag`) so the same complaint read twice
        orders one edit."""
        seen: dict[str, Item] = {}
        for group in groups:
            for item in group or ():
                if not item.text:
                    continue
                # Deduplicated on the item's own name, so "the same item" is
                # one definition (`Item.tag`) rather than one here and
                # another where the answers are matched. Two reviewers who
                # write the same sentence on the same line are two items,
                # because `who` is part of who asked.
                seen.setdefault(item.tag, item)
        rank = {origin: i for i, origin in enumerate(Origin)}
        return cls(tuple(sorted(seen.values(), key=lambda it: rank[it.origin])),
                   tuple(unread))

    def __bool__(self) -> bool:
        return bool(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def of_origin(self, origin: Origin) -> tuple[Item, ...]:
        return tuple(it for it in self.items if it.origin is origin)

    def of_framing(self, framing: Framing) -> tuple[Item, ...]:
        return tuple(it for it in self.items if it.framing is framing)

    def origins(self) -> tuple[Origin, ...]:
        """The origins present, in the prompt's order."""
        return tuple(o for o in Origin if self.of_origin(o))

    def texts(self, origin: Origin) -> tuple[str, ...]:
        return tuple(it.text for it in self.of_origin(origin))

    def review_report(self) -> str:
        """The NO_PASS review's report, or "" when no review produced an
        item. The prompt builder hands it to `ReviewEvidence.audit`, which
        checks each finding against this run's snapshot before any of it
        becomes a work order — hence `Framing.AUDITED`, and hence no
        truncation."""
        reports = self.texts(Origin.REVIEW)
        return reports[0] if reports else ""

    def plus_refusals(self, errors: Sequence[str]) -> "WorkOrder":
        """This order with the refusals of the bundle a fix run actually
        seeded.

        The page resolves an order earlier, from its own read of the same
        deployment source, so a refusal can appear twice — and `of`
        deduplicates on the item's own name, so twice is once. This read is
        the one that counts: the run holds the bundle it is about to edit,
        and a refusal that appeared since the page asked is still ordered."""
        return WorkOrder.of(from_load_refusals(errors), self.items,
                            unread=self.unread)

    def summary(self) -> list[dict]:
        """What the account page shows about this order: one row per origin,
        with up to `PREVIEW_ITEMS` of its items. The UI labels the Agent Fix
        button from this and never re-derives what Fix would work from.

        `unread` producers are not rows here — they named nothing, so they
        have no items; the endpoint carries them beside this list.

        An `AUDITED` row previews nothing: a review's text is one document
        whose first lines are its validator block, not a list of
        complaints, and the drawer already shows the review itself."""
        out = []
        for origin in self.origins():
            items = self.of_origin(origin)
            previews = () if origin.framing is Framing.AUDITED else items
            out.append({
                "origin": origin.key,
                "framing": origin.framing.value,
                "count": len(items),
                "items": [{"text": it.text[:300], "where": it.where,
                           "who": it.who}
                          for it in previews[:PREVIEW_ITEMS]],
            })
        return out


# ── what a fix run did with them ──────────────────────────────────────────

class Verb(enum.Enum):
    """What a fix run did with one item. Two words, because there are only
    two outcomes a later round can act on: the spec changed for it, or it
    did not and the run said why. "Said nothing about it" is not a third
    word — it is the absence of an answer, and the next round re-orders it."""

    APPLIED = "applied"
    DECLINED = "declined"


@dataclass(frozen=True)
class Answer:
    """One item, and what the fix run did with it. `reason` is the run's own
    words — for a DECLINED claim, what the ground truth says instead."""

    item: Item
    verb: Verb
    reason: str = ""

    @property
    def tag(self) -> str:
        return self.item.tag


#: How a fix run answers one item — exactly the line the prompt asks for:
#: an optional bullet (`-`, `*`, `1.`, a quote marker) and optional bold
#: around the tag, then the tag, a colon, the verb, and the reason. The
#: markdown an agent reaches for is accepted because the alternative is an
#: answered item read as unanswered, which costs a whole round.
#:
#: Anchored on that shape on purpose, and the verb must be the WHOLE word
#: that answers: after it the clause ends — the line stops, or punctuation
#: starts the reason. Another word may not qualify it. A looser pattern
#: reads "WO-ab12cd — I have NOT applied this; config.json says 64",
#: "WO-ab12cd: applied? No — declined" and "WO-ab12cd: applied nothing,
#: config.json says 64" as APPLIED, and the direction of that error is the
#: dangerous one: it reports an untouched defect as repaired and settles it,
#: so no later round orders it again. A sentence the pattern does not match
#: counts as no answer, which only costs the item another round — but it
#: costs one, so the punctuation that may start the reason is stated as a
#: rule rather than listed: ANY punctuation, in any script, except a
#: question mark. A question is not an answer ("applied? No — declined"),
#: and that is the one direction where guessing wrong is dangerous.
#:
#: What follows the punctuation is the agent's reason, and it is NOT read:
#: "applied, nothing was changed" is taken as APPLIED with a confusing
#: reason, because telling that apart from a real reason means reading
#: English. What catches it is the evidence, not the pattern — an APPLIED
#: answer settles its item only if the round changed the stored spec
#: (`Answers.settled`), and the item's producer keeps naming it until it is
#: really fixed. The remaining gap is a round that edited for one item while
#: miswording another, which is the round-level evidence cost `docs/design.md`
#: §6.8 states.
_CLAUSE_END = r"[^\w\s?？]"
_ANSWER_LINE = re.compile(
    rf"^[\s>*#+-]*(?:\d+[.)]\s*)?\**`?{TAG_PREFIX}([0-9a-f]{{{TAG_LEN}}})`?\**"
    rf"\s*[:：]\s*\**(applied|declined)\**"
    rf"\s*(?:{_CLAUSE_END}+\s*(.*))?$",
    re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class Answers:
    """What a fix run said it did with the order it was given.

    The fix agent used to report this in prose only, so nothing downstream
    could tell "I set rope_theta to 500000" from "I left this alone, because
    config.json says otherwise" — both read as a successful run. A repair
    loop needs the difference: an item nobody answered is still outstanding
    and the next round re-orders it, while an answered one is settled and
    re-ordering it would spin the loop on a claim the run has already
    rejected."""

    answers: tuple[Answer, ...] = ()

    @classmethod
    def read(cls, text: str, order: "WorkOrder") -> "Answers":
        """The answers in a fix run's prose, for the items it was given.

        Only the order's own tags count: a tag the run invented names no
        item and is dropped, which also means an answer cannot settle
        something nobody ordered. The last answer for an item wins — a run
        that corrects itself later in its summary means the later line.

        `text` is the run's OWN prose (`fixer.stream_fix` collects the agent
        -authored frames), so a work order item's text — a PR comment, say —
        cannot answer itself by quoting a line like this."""
        by_tag = {item.tag: item for item in order.items}
        found: dict[str, Answer] = {}
        for match in _ANSWER_LINE.finditer(text or ""):
            tag = f"{TAG_PREFIX}{match.group(1).lower()}"
            item = by_tag.get(tag)
            if item is None:
                continue
            found[tag] = Answer(item, Verb(match.group(2).lower()),
                                (match.group(3) or "").strip())
        return cls(tuple(found[item.tag] for item in order.items
                         if item.tag in found))

    def __bool__(self) -> bool:
        return bool(self.answers)

    def __len__(self) -> int:
        return len(self.answers)

    def tags(self) -> frozenset[str]:
        """Every item this run answered, settled or not."""
        return frozenset(answer.tag for answer in self.answers)

    def settled(self, *, spec_changed: bool) -> frozenset[str]:
        """The items an answer puts to rest — what a later round does not
        order again.

        `spec_changed` is whether the run that wrote these answers actually
        changed the stored spec — the whole round's spec, which is the only
        evidence there is: nothing tells which item an edit belongs to, so a
        round that edited for one item and merely claimed another settles
        both. Item-level evidence would mean the fix reporting which lines
        each item cost it, and that is not asked for today. The backstop is
        that the item's own producer keeps naming it: a reviewer's comment
        stays unresolved on GitHub, so the next campaign orders it again. An APPLIED answer is a claim about an edit,
        so it settles nothing when no edit landed: a run that reports
        "applied" and leaves the spec byte-identical has not applied
        anything, and settling on its word would retire a reviewer's request
        nobody acted on. A DECLINED answer is settled either way — not
        editing is exactly what it says it did.

        Beyond that, only a `CLAIM`. A claim's producer cannot tell that it was dealt
        with: a reviewer's comment stays unresolved on GitHub until a human
        resolves it, and the author's note is in the request that started the
        run, so without this they would be ordered for ever. Everything else
        is named by a check that will stop naming it: a load refusal is gone
        when the spec loads, a re-check error when the re-check passes, a
        review's findings when the next review does not repeat them. Those
        must NOT be settled by the fix agent's own say-so — "WO-x: applied"
        would then retire a deterministic refusal that is still standing."""
        settled = {a.tag for a in self.declined_claims()}
        if spec_changed:
            settled |= {a.tag for a in self.answers
                        if a.item.framing is Framing.CLAIM}
        return frozenset(settled)

    def declined_claims(self) -> tuple["Answer", ...]:
        """The requests this run answered rather than changed, and that are
        therefore still sitting with the person who made them.

        A CLAIM only — the same half of `settled`'s rule, and the reason is
        the same one: a claim is settled on the fix's word BECAUSE its
        producer cannot tell that it was dealt with, so a human is the only
        thing that can close it (a reviewer's comment stays unresolved on
        GitHub until a reviewer resolves it). A declined finding of a check
        is nobody's request: the check keeps naming it until it is really
        fixed, and the day it stops naming it there is no one to reply to.

        Declared here, next to `settled`, because the two are one rule read
        two ways. A consumer that asked "which answers were DECLINED" on its
        own got the verb and not the framing, and told the person to go and
        reply to a reviewer who had never asked for anything."""
        return tuple(a for a in self.answers
                     if a.verb is Verb.DECLINED
                     and a.item.framing is Framing.CLAIM)

    def of_verb(self, verb: Verb) -> tuple[Answer, ...]:
        return tuple(a for a in self.answers if a.verb is verb)

    def summary(self) -> list[dict]:
        """What the page shows about them: one row per answered item."""
        return [{"tag": a.tag, "origin": a.item.origin.key,
                 "verb": a.verb.value, "reason": a.reason[:300],
                 "text": a.item.text[:300], "who": a.item.who,
                 "where": a.item.where}
                for a in self.answers]


# ── producers ─────────────────────────────────────────────────────────────

def from_load_refusals(errors: Sequence[str]) -> tuple[Item, ...]:
    """The loader's refusals of the saved spec (a `BlockedBundle`'s errors)."""
    return tuple(Item(Origin.LOAD_REFUSAL, text) for text in errors or ())


def from_recheck(record: dict) -> tuple[Item, ...]:
    """The validation errors a re-check stored on a `needs_repair` record.
    Decided on the record's status, never on report text: a record in any
    other status has no re-check errors outstanding."""
    if record.get("status") != GenerationStatus.NEEDS_REPAIR:
        return ()
    return tuple(Item(Origin.RECHECK, text)
                 for text in record.get("repairable_errors") or ())


def from_review(row: Optional[dict], *, record: dict) -> tuple[Item, ...]:
    """A review row's report, when its verdict is NO_PASS **and** it judged
    the bundle the record holds now. A PASS orders nothing: a spec a review
    passed is repaired only on what someone else (a re-check, the PR's
    reviewers, its author) says is still wrong. A NO_PASS of an older bundle
    orders nothing either — its findings were read against text a later fix
    has already replaced, which is also what keeps a repair loop from
    repairing the same stale report forever. A row from before reviews were
    bound to a bundle has no fingerprint and is taken as it stands."""
    if not row or str(row.get("verdict")) != "no_pass":
        return ()
    report = (row.get("report") or "").strip()
    if not report:
        return ()
    judged = row.get("bundle_fingerprint")
    if judged and judged != record_fingerprint(record):
        return ()
    # The item is the report, and nothing else: no row id in it. A review
    # that finds the same thing again writes a NEW row, so an identity that
    # carried the row id would be a new item every round — and a finding the
    # fix answered rather than applied (library-level, say) would be ordered
    # again every round, which is exactly the spin `Answers.settled` exists
    # to stop. There is nowhere else to point at anyway: the report is shown
    # in full.
    return (Item(Origin.REVIEW, report),)


def pr_item(author: str, body: str, where: str = "") -> Item:
    """One unresolved change request on the PR that contributes the spec.
    Whether a given comment may produce one is GitHub's fact, so that is
    decided where the fact lives (`github.pr_change_requests`) — a comment
    from someone without write access to the repository never reaches the
    agent's prompt — but the item's shape is declared here with every other
    origin's."""
    return Item(Origin.PR_FEEDBACK, body, where=where, who=author)


def from_owner_note(note: str, *, who: str = "") -> tuple[Item, ...]:
    """What the record's owner typed into Agent Fix. A claim like any other:
    it is checked against the ground truth before it is applied."""
    note = (note or "").strip()
    return (Item(Origin.OWNER_NOTE, note, who=who),) if note else ()


@dataclass(frozen=True)
class Producers:
    """The reader for every producer a work order can have. A caller builds
    one and `resolve` assembles the order from it; because no field has a
    default, a caller that forgets a producer cannot build it at all —
    which is the point. A short work order is not a visible failure (the fix
    just repairs less), so this must fail at the call, not at the outcome.

    The readers are called once, when the order is resolved: `load_errors`
    (the refusals that stop the saved bundle from loading; a caller with no
    bundle to read — one that will seed its own, see
    `WorkOrder.plus_refusals` — answers `()`), `review_items` (what the record's newest
    review names — `from_review` over the row the caller read), `pr_items`
    (`github.pr_change_requests` for the record's PR, or `Read()` when it has
    none). `owner_note` is what the person asking for the fix typed,
    `owner_handle` who they are.

    The two readers that go somewhere else — the reviews table and GitHub —
    answer with a `Read`: items plus what they could not read. That is the
    whole reason the type exists, and `()` cannot stand in for it. The order
    then carries the gap (`WorkOrder.unread`) instead of a producer that was
    unreachable looking like a producer with nothing to say.
    """

    load_errors: Callable[[], Sequence[str]]
    review_items: Callable[[], "Read"]
    pr_items: Callable[[], "Read"]
    owner_note: str
    owner_handle: str


def resolve(record: dict, producers: Producers, *,
            settled: frozenset[str] = frozenset()) -> WorkOrder:
    """The whole work order for a record — the one place that decides what
    Agent Fix would work from. Every caller (the account route, an admin
    route, an offline driver, a repair loop) reaches it through `Producers`,
    so none of them can answer "is there anything to fix" differently.

    `settled` is what a fix run's answers put to rest (`Answers.settled` —
    claims, and only claims; that rule lives there, and this only subtracts
    the tags it is given). A repair loop carries them from round to round:
    a reviewer's comment stays unresolved on GitHub however the fix answered
    it, so re-ordering it would ask the same agent the same question until
    the budget ran out. Its answer is what the human gets instead."""
    answers = [
        # The producers that read the record itself cannot half-answer: the
        # record (or the bundle seeded from it) is in hand, so a `Read` with
        # nothing unread is the whole truth. The two that read somewhere
        # else — the reviews table and the pull request — answer with a
        # `Read` of their own.
        Read(from_load_refusals(producers.load_errors())),
        Read(from_recheck(record)),
        producers.review_items(),
        producers.pr_items(),
        Read(from_owner_note(producers.owner_note,
                             who=producers.owner_handle)),
    ]
    order = WorkOrder.of(
        *(answer.items for answer in answers),
        unread=[why for answer in answers for why in answer.unread],
    )
    if not settled:
        return order
    return WorkOrder(tuple(it for it in order.items if it.tag not in settled),
                     order.unread)
