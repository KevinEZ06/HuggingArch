"""Repairing a record is a campaign, not a single run.

("Campaign" and not "repair loop" because this repo already calls something
else a repair round: the verdict-gate retry inside ONE agent run
(`limits.max_repair_rounds`). A campaign round is a whole fix run plus the
review that checks it.)

A fix run repairs what a work order names; whether the repair actually took
is a question only a review can answer, and a review that comes back
NO_PASS names the next round's work. That rule — **fix, then re-verify,
until nothing names a defect any more** — has lived nowhere: the account
page offered Agent Fix and Agent Review as two buttons, and the person
clicking them was the loop. So the loop existed only in a browser tab (and
only while it stayed open), nothing bounded it, and nothing could say
afterwards what the rounds had actually achieved.

This module is that loop, and it is the only place it is written down. It
knows nothing about agents, HTTP or GitHub: the two runs and the reading of
the record arrive as `Steps` (every field required, as in
`work_order.Producers` — a caller that forgets one cannot build it), so the
rule can be tested round by round without an agent, and so a second caller
cannot grow a second version of it.

How a round ends is `Stop`, and there are only ways a round can end:

  * nothing names a defect any more — the campaign did its job;
  * nothing named one to begin with (the refusal a single fix also gives);
  * the last round changed neither the spec nor anyone's mind — asking the
    same agent the same question again would only spend the budget;
  * the budget ran out with work still named;
  * a run failed, or a review could not reach a verdict, so nothing
    confirms the spec that is now stored.

What keeps the loop from spinning is `work_order.Answers`: an item the fix
run DECLINED (the ground truth contradicts it, it is library-level) is
settled even though its producer still names it — a reviewer's comment stays
unresolved on GitHub until a human resolves it. Settled items are out of the
next round's order, and their reasons are what the human is shown instead.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Callable, Generator

from .bundle import record_fingerprint
from .work_order import Answers, WorkOrder


class Stop(enum.Enum):
    """Why a campaign ended, and what to tell the person who started it.

    One member per outcome someone would do something different about, and
    each member says one thing: how the campaign ended. Whether somebody is
    still waiting for a reply is a SECOND fact about the same campaign, not
    a second set of members — it can be true of any ending, and
    `Campaign.waiting` is where it is declared. Writing it into the endings
    instead made a cell of a grid (the verdict × whether a request was
    answered), and then only one of that grid's cells said it out loud: a
    campaign that answered a request and ran out of rounds never mentioned
    the person who is waiting."""

    VERIFIED = ("verified",
                "Nothing names a defect in this spec any more, and the "
                "review after the last fix passed it.")
    NO_PASS = ("no_pass",
               "Everything named was either repaired or answered, and this "
               "spec's latest review still says NO_PASS — so the publish "
               "gate will too. Read that review's findings in this record's "
               "Agent Fix panel.")
    UNVERIFIED = ("unverified",
                  "A review could not reach a verdict, so nothing confirms "
                  "the spec that is stored now. Run a review.")
    UNREAD = ("unread",
              "Nothing that could be read names a defect any more, and "
              "something could not be read — so nothing here says this spec "
              "is repaired. Try the repair again once it can be read.")
    NOTHING_NAMED = ("nothing_named",
                     "Nothing named a defect in this spec, so there was "
                     "nothing to repair.")
    NO_PROGRESS = ("no_progress",
                   "The last fix left the spec as it was, so repeating it "
                   "would not help. What it could not do, it answered.")
    ROUNDS = ("rounds",
              "The repair used all the rounds it is allowed, and something "
              "is still outstanding.")
    # The three endings with no sentence of their own: a run that could not
    # start was refused in the words of whoever refused it, and that
    # sentence already says what happened and to which run (the counter's
    # own "out of runs this hour"; "another fix of this record is already
    # going"; "the server had no room to run the review"). Said again here
    # it was said twice, and the generic half was the vaguer of the two —
    # "this repair's next run" where the refusal knew it was the fix. What
    # is left here is only what the refusal cannot know: what the person
    # does next.
    ALLOWANCE = ("allowance",
                 "Something is still outstanding, so start the repair "
                 "again later.")
    TAKEN = ("taken",
             "Nothing was lost — start the repair again once that run has "
             "finished.")
    BUSY = ("busy",
            "Nothing was lost — start the repair again shortly.")
    STOPPED = ("stopped",
               "The repair stopped: it no longer holds this record.")
    WITHDRAWN = ("withdrawn",
                 "A repair can no longer run on this record.")
    FAILED = ("failed", "A run in the campaign failed.")

    def __init__(self, key: str, message: str):
        self.key = key
        self.message = message

    @property
    def broke(self) -> bool:
        """Whether the campaign itself broke, as opposed to ending with
        something still outstanding.

        Three questions get asked about an ending and they are three
        different things: did the campaign break (this), did it repair the
        spec (`Campaign.repaired`), and is somebody still waiting for a
        reply (`Campaign.waiting`). A run's own `success` is this one —
        "did this run do its work" — and reading "repaired" for it painted
        every ending but one red: a campaign that answered a request rather
        than changing the spec did its work and has something for the person
        to read, and the page flashed "the repair failed" over it."""
        return self is Stop.FAILED



class Ran(enum.Enum):
    """How one of a round's two runs ended — or did not start.

    One word per thing the campaign does about it: a run that finished hands
    its result to the next step; one that failed ends the campaign red; one
    whose key another run of this record already holds ends it as "wait for
    your other run"; one the server had no room for ends it as "come back
    shortly"; one the actor's allowance would not pay for ends it as "you
    are out of runs this hour"; and one the person stopped the repair out
    from under ends it as stopped, whatever else the round managed. The
    first two of those four are not one word, because nothing is wrong with
    the spec in either and yet what the person does about them differs —
    folding them into one said "the server is busy" to somebody whose own
    fix was still running.

    The last four are all "this run never started", and the step is where
    that is known — it is the step that takes the record's key and spends
    the allowance. That is also why the allowance is not a question the loop
    asks: it was, and the question then sat above two exits that start no
    run at all (a stalled campaign and a spent round budget), so both of
    them charged for a run nobody made."""

    DONE = "done"
    FAILED = "failed"
    TAKEN = "taken"
    NO_ROOM = "no_room"
    NO_ALLOWANCE = "no_allowance"
    STOPPED = "stopped"


@dataclass(frozen=True)
class Standing:
    """Where the record stands between rounds: the record as it is stored
    now, and what still names a defect in it. One read of the RECORD answers
    what a round needs from it — the text its runs act on, the order they
    repair, and the fingerprint progress is measured by — so a round cannot
    resolve an order against one revision of the record and seed its fix
    from another. (A fix run then loads the deployment's own forward source
    to seed its bundle and adds whatever that refuses,
    `WorkOrder.plus_refusals`; those refusals are facts about the checkout,
    not about the record, and the run that holds the bundle owns them.)"""

    record: dict
    order: WorkOrder
    #: Why a repair may not run on this record at all (empty when it may):
    #: it was deleted, it went pending, a library spec replaced it. The same
    #: answer the launcher refuses with, asked again every round — a record
    #: can become any of those WHILE a campaign is running, and the round
    #: that reads it is the only place that could notice.
    refusal: str = ""

    @property
    def fingerprint(self) -> str:
        """The stored bundle, as `work_order.from_review` fingerprints it:
        progress is "the spec is not the text it was", and that is the same
        question a review row asks about the bundle it judged."""
        return record_fingerprint(self.record)


@dataclass(frozen=True)
class Said:
    """What one of a round's runs said as it ended, and the cause it named
    as it did — whatever ended it, in the one vocabulary that names those
    (`outcome.RunErrorKind`, published by every run as `done.error_kind`:
    the agent's own ending, or the verdict a deterministic gate reached
    about the spec).

    The two travel together because a reader acts on them together: "the
    model service refused this run" and a tail of the CLI's error output
    answer different halves of "what do I do now", and the half that
    decides it was the one being dropped. A refusal that kept a run from
    starting at all names no cause here — it is already in the words of
    whoever refused it."""

    message: str = ""
    #: `RunErrorKind` the run published, "" when it named none
    error_kind: str = ""


@dataclass(frozen=True)
class Round:
    """One fix and the review that checked it."""

    number: int
    #: the items this round was given, by tag (`work_order.Item.tag`)
    ordered: tuple[str, ...]
    #: what the fix run said it did with them
    answers: Answers
    #: the review's verdict after the fix; "" when no review ran (the fix
    #: itself failed, so there was nothing to verify)
    verdict: str
    #: the record's bundle fingerprint before the fix and after the review
    before: str
    after: str

    @property
    def moved(self) -> bool:
        """Whether this round changed the one thing a later round builds on:
        the stored spec. Not "did the run answer anything" — an answer that
        settles its item removes it from the next order, and the campaign
        then ends at the top of the loop with nothing named; an answer that
        does NOT settle its item (a review, which is a new item every time it
        is written) would otherwise read as progress for ever, and a spec
        whose findings are all library-level would burn every round."""
        return self.after != self.before

    def event(self) -> dict:
        return {"type": "round", "number": self.number,
                "ordered": list(self.ordered), "verdict": self.verdict,
                "answers": self.answers.summary(), "moved": self.moved}


@dataclass(frozen=True)
class Campaign:
    """The rounds a repair ran, and why it stopped."""

    stop: Stop
    rounds: tuple[Round, ...] = ()
    #: The specific cause, in the words of whoever produced it: the refusal
    #: a round read off the record, the producer that could not be read, the
    #: message of the run that failed. `Stop.message` is the same sentence
    #: for every campaign that ends that way, so without this the person is
    #: told "it was deleted, it is waiting on a re-check, or a library spec
    #: replaced it" when one round already knew which.
    reason: str = ""
    #: Why the run that ended this campaign could not do its work, when the
    #: cause was its agent and not the spec (`Said.error_kind`). The page
    #: draws it as the badge every other run with that cause gets, instead
    #: of leaving a person to find "5-hour usage limit" at the end of a
    #: thousand characters of standard error.
    error_kind: str = ""

    @property
    def waiting(self) -> tuple:
        """The requests this campaign answered rather than changed, and that
        are therefore still sitting with whoever made them
        (`work_order.Answers.declined_claims`, which owns that rule —
        nothing but a human closes a claim).

        A fact about the campaign and not about how it ended, because it can
        be true of ANY ending: a campaign that declined a reviewer's comment
        and then ran out of rounds leaves the same person waiting as one
        that declined it and passed its review. Written into the endings
        instead, only one ending said so."""
        return tuple(a for r in self.rounds
                     for a in r.answers.declined_claims())

    @property
    def repaired(self) -> bool:
        """Whether this campaign reached its goal: a review passed the spec
        it left behind, and nobody is waiting on an answer it gave. A PASS
        says the spec as it stands is right; it does not say the reviewer
        who asked for something was answered, so reading the verdict alone
        called a record with an unanswered reviewer repaired and painted it
        green."""
        return self.stop is Stop.VERIFIED and not self.waiting

    @property
    def message(self) -> str:
        """What the person is told: the cause when there is one, the stop's
        own sentence, and the one thing that is true of any ending — that
        somebody is still waiting for a reply. The only place these are
        joined — a launcher that joined them again would be a second answer
        to "why did my repair stop"."""
        waiting = ("" if not self.waiting else
                   f"{len(self.waiting)} of the requests "
                   if len(self.waiting) > 1 else "One of the requests ")
        if waiting:
            waiting = (waiting + "was answered rather than changed, so it is "
                       "still sitting with whoever made it: read the answer "
                       "in this record's Agent Fix panel and reply to them."
                       if len(self.waiting) == 1 else
                       waiting + "were answered rather than changed, so they "
                       "are still sitting with whoever made them: read the "
                       "answers in this record's Agent Fix panel and reply "
                       "to them.")
        # The cause leads: it is the specific thing that happened, and the
        # stop's own sentence is what is true of every campaign that ended
        # that way. Three endings have no sentence of their own at all —
        # there the cause is the whole answer and the stop adds the next
        # step.
        return " ".join(p for p in (self.reason, self.stop.message, waiting)
                        if p).strip()

    @property
    def answers(self) -> tuple:
        """Every answer the campaign collected, in the order it got them."""
        return tuple(a for r in self.rounds for a in r.answers.answers)


@dataclass(frozen=True)
class Steps:
    """What a campaign needs from the world, each of them required.

    `standing` re-reads the record and resolves its work order, minus the
    tags given (what earlier rounds settled). `fix` runs one fix of a round's
    standing, `review` the review that checks it — each takes the standing
    its round read, so the runs act on the record the order was resolved
    from. Both stream their events (a campaign yields them on, so the page
    shows one continuous run) and return `(Ran, what it said as it ended,
    result)`: the result is what the fix answered (`work_order.Answers`) or
    the verdict the review recorded — the reviewer's own word, "error" when
    it reached none. The middle value is that run's own last message,
    returned WITH its outcome rather than read off the shared event stream,
    so "why did my repair stop" always comes from the run that stopped it
    (`Said`: its words, and the cause it named as it ended).
    """

    standing: Callable[[frozenset], Standing]
    fix: Callable[[Standing], Generator[dict, None, tuple]]
    review: Callable[[Standing], Generator[dict, None, tuple]]
    #: Whether this campaign is still the one that holds its record. False
    #: once someone stopped it (`runtime.stop` frees the key), and also once
    #: its reservation has been reclaimed. Asked before EVERY run, not once
    #: per round: a stop between the fix and the review kills no agent —
    #: there is none running in that gap — so the loop itself is what
    #: notices, or it starts a review the person has already been told did
    #: not happen.
    #:
    #: Whether the actor can AFFORD the next run is not asked here. A run
    #: costs an allowance only once it is actually being started, and the
    #: step is what starts it (`Ran.NO_ALLOWANCE`), so the spend sits next
    #: to the key it needs rather than above the loop's early exits.
    alive: Callable[[], bool]


@dataclass
class _Ledger:
    """The campaign's own state while it runs: what is settled, and the
    rounds so far."""

    settled: set = field(default_factory=set)
    rounds: list = field(default_factory=list)

    #: The unread-producer sentences already said in the log.
    told: set = field(default_factory=set)

    def done(self, stop: Stop, said: Said | str = "") -> Campaign:
        """The campaign, as it ended. `said` is the run that ended it, or
        the plain words of whoever refused — one of the two, never a third
        thing the caller assembles."""
        if isinstance(said, str):
            said = Said(said)
        return Campaign(stop, tuple(self.rounds), said.message,
                        said.error_kind)


def run(steps: Steps, *, rounds: int) -> Generator[dict, None, Campaign]:
    """Repair a record: fix what its work order names, re-verify, and go
    again while that is still making progress. Yields the rounds' events (one
    `round` event each), and returns the `Campaign`.

    `rounds` bounds how many rounds the campaign may spend, and
    `steps.alive` is asked before each agent run it would start. What a run
    COSTS is the step's business, not the loop's: a run that could not be
    paid for comes back as `Ran.NO_ALLOWANCE` from the step that would have
    started it. The loop stops earlier on its own terms — nothing named, a
    fix that left the spec as it was, a stop, a run that failed or had no
    room — so either budget is the backstop, not the usual reason."""
    ledger = _Ledger()
    while True:
        # Read at the top of every round, so a round repairs the spec the
        # round before it stored and sees the review row that round wrote.
        standing = steps.standing(frozenset(ledger.settled))
        if standing.refusal:
            return ledger.done(Stop.WITHDRAWN, standing.refusal)
        for why in standing.order.unread:
            # Said before anything is decided about this round, and said
            # once: the same producer is unreadable every round it stays
            # down, and three copies of one sentence read like three
            # failures. The stop carries it at the end (`Campaign.reason`).
            if why not in ledger.told:
                ledger.told.add(why)
                yield {"type": "log", "text": why}
        if not standing.order:
            stop = _nothing_left(ledger, standing)
            reason = " ".join(standing.order.unread)
            if stop is Stop.UNREAD and ledger.rounds \
                    and ledger.rounds[-1].verdict == "pass":
                # It knows one more thing than the stop's own sentence does,
                # and leaving it out makes that sentence false: a review DID
                # pass the spec as it stands. What is missing is everything
                # the unreadable producer might still name.
                reason = ("The last review passed the spec as it now "
                          "stands. " + reason)
            return ledger.done(stop, reason)
        if not steps.alive():
            # Asked before "no progress": a campaign someone stopped after a
            # round that changed nothing would otherwise be told "repeating
            # it would not help" when the true answer is "you stopped it".
            return ledger.done(Stop.STOPPED)
        if ledger.rounds and not ledger.rounds[-1].moved:
            # The last fix left the spec as it was, and something is still
            # named: another round would ask the same agent the same question
            # against the same text. (Checked after the two stops above, so a
            # round that changed nothing because it ANSWERED everything is
            # read as answered, not as stalled.)
            return ledger.done(Stop.NO_PROGRESS)
        number = len(ledger.rounds) + 1
        if number > rounds:
            return ledger.done(Stop.ROUNDS)
        yield {"type": "log", "text": (
            f"Fix {number} of {rounds} — then verify. "
            f"{len(standing.order)} item(s) to repair.")}
        fix_ran, fix_said, answers = yield from steps.fix(standing)
        # Asked between the two runs as well as before them: a stop in this
        # gap kills no agent (there is none running), frees the record's key
        # and lets the person start a new campaign — while this one would
        # otherwise go on to start a review, take the key the new campaign
        # needs, and write a review row nobody asked for. What the fix
        # stored stands; the review is what is skipped.
        stopped = not steps.alive()
        verdict = ""
        review_ran, review_said = Ran.DONE, Said()
        fixed = standing
        if fix_ran is Ran.DONE:
            # The review judges what the fix STORED, so the record is read
            # again between them: a review of the text the round started
            # from would verify the spec the fix replaced. A record that
            # went away or went pending in between gets no review — there is
            # nothing a review could judge, and `review` would be handed an
            # empty record.
            fixed = steps.standing(frozenset(ledger.settled))
            # What the fix answered is settled now that the stored spec can
            # be compared: an APPLIED answer means an edit, so it settles
            # nothing when the spec came back byte-identical
            # (`Answers.settled`).
            ledger.settled |= set(answers.settled(
                spec_changed=fixed.fingerprint != standing.fingerprint))
            if not fixed.refusal and not stopped:
                review_ran, review_said, verdict = (
                    yield from steps.review(fixed))
        done = Round(number, tuple(it.tag for it in standing.order.items),
                     answers, verdict, standing.fingerprint,
                     fixed.fingerprint)
        ledger.rounds.append(done)
        yield done.event()
        if Ran.STOPPED in (fix_ran, review_ran):
            # The step knows it first: a stop can land while a run is being
            # started, and the step is what was starting it. Told "the
            # server was busy" instead, the person would go looking for a
            # cause that was theirs all along.
            return ledger.done(Stop.STOPPED)
        def never_started(which: Ran, stop: Stop) -> Campaign:
            """A round ending because one of its runs never started, in that
            run's own words.

            WHICH run it was matters to the person: a fix that never started
            leaves the spec as it was, while a review that never started
            leaves a fix's edits stored and unchecked — the record's latest
            review is still the one from before them."""
            return ledger.done(stop, Said(
                review_said.message + " The fix before it ran, and what it "
                "changed is stored; nothing has reviewed it yet.",
                review_said.error_kind,
            ) if review_ran is which else fix_said)

        for which, stop in ((Ran.TAKEN, Stop.TAKEN),
                            (Ran.NO_ROOM, Stop.BUSY)):
            # Two endings and not one: nothing is wrong with the spec in
            # either, and yet the person waits for their own other run in
            # the first and comes back later in the second.
            if which in (fix_ran, review_ran):
                return never_started(which, stop)
        if fix_ran is Ran.FAILED or review_ran is Ran.FAILED:
            # The failing run's own words, which came back WITH its outcome:
            # the person reading this is the one who has to decide what to
            # do next, and "a run failed" is not enough to decide on.
            return ledger.done(Stop.FAILED, review_said if
                               review_ran is Ran.FAILED else fix_said)
        if fixed.refusal:
            return ledger.done(Stop.WITHDRAWN, fixed.refusal)
        if stopped:
            # The fix's work is stored either way; the review is what this
            # round did not get to.
            return ledger.done(Stop.STOPPED)
        if Ran.NO_ALLOWANCE in (fix_ran, review_ran):
            return never_started(Ran.NO_ALLOWANCE, Stop.ALLOWANCE)
        if review_ran is Ran.DONE and verdict not in ("pass", "no_pass"):
            # The review ran but reached no verdict (`reviewer._final_verdict`
            # returns "error" when the deterministic gate could not run, or a
            # PASS whose evidence does not check out). Nothing confirms the
            # spec this round stored, and the next round would repair on top
            # of it — so the campaign stops and says so, rather than spending
            # its budget building on text nobody checked.
            #
            # With the review's own words and cause: a review STOPPED AT ITS
            # TIME BUDGET comes through here and not through `Stop.FAILED`
            # (it ends on its own terms, reporting `error`), so the ending
            # that most needs them is this one. "Give it more time" and "the
            # PASS it wrote does not check out" are different things to do,
            # and the stop's own sentence tells them apart for nobody.
            return ledger.done(Stop.UNVERIFIED, review_said)


def _nothing_left(ledger: "_Ledger", standing: Standing) -> Stop:
    """The stop for a record nothing names a defect in any more.

    Unless a producer could not be read (`work_order.WorkOrder.unread`): an
    order that is empty because GitHub was down says nothing about the spec,
    and calling that repaired would be the one wrong answer here — green,
    final, and wrong.

    Otherwise it is the last review's verdict — the reviewer's own word
    (`reviewer._final_verdict`): a PASS is the goal, a standing NO_PASS
    means the publish gate will read NO_PASS too, and anything else means
    no review reached a verdict about the spec that is stored now.

    Only that: whether somebody is still waiting for a reply is a fact
    about the campaign rather than about how it ended
    (`Campaign.waiting`), and it is said by the campaign's own message
    whichever ending this is. Deciding it here made two facts compete for
    one word, and the one that lost was silent."""
    if standing.order.unread:
        return Stop.UNREAD
    if not ledger.rounds:
        return Stop.NOTHING_NAMED
    verdict = ledger.rounds[-1].verdict
    if verdict == "pass":
        return Stop.VERIFIED
    return Stop.NO_PASS if verdict == "no_pass" else Stop.UNVERIFIED


__all__ = ["Campaign", "Ran", "Round", "Standing", "Steps", "Stop", "run"]
