"""The repair loop: fix, re-verify, and know when to stop.

A repair used to be two buttons and a person clicking them, so the rule
"a fix is not done until a review says so" lived in a browser tab. These
drive `backend.spec_worker.campaign` with scripted rounds — no agent, no
HTTP — and pin what the loop does with each answer it can get back: the spec
changed, nobody's mind changed, a run failed, the review reached no verdict,
the budget ran out.
"""
from __future__ import annotations

import pytest

from backend.spec_worker import campaign
from backend.spec_worker.work_order import (
    Answer,
    Answers,
    Verb,
    WorkOrder,
    from_owner_note,
    pr_item,
)
from tests.work_orders import RECORD, review_order

CLAIM = pr_item("maintainer", "d_head should be 128")
NOTE = from_owner_note("the router runs in fp32")[0]


def _order(*items) -> WorkOrder:
    return WorkOrder.of(items)


class Script:
    """A record under repair, and the rounds a campaign runs on it.

    `pending` is what still names a defect each round (minus what rounds
    settled, as the real producers behave); `fix` is the scripted outcome of
    each round's fix — `(ran, answers, edit)`, where `ran` is how the run
    ended (`campaign.Ran`) and `edit` is the new spec text when the round
    changed the stored spec. A run also hands back what it said as it ended
    (the real steps do, `Steps`); the scripted ones say nothing unless the
    test is about that. `refusals` says when the record stops being one
    a repair may run on at all (one entry per read, `""` = it may).
    """

    def __init__(self, pending, fixes, verdicts=("no_pass",) * 9,
                 allowance=99, refusals=(), stopped_after=99):
        self.record = dict(RECORD)
        self.pending = list(pending)
        self.fixes = list(fixes)
        self.verdicts = list(verdicts)
        self.allowance = allowance
        self.refusals = list(refusals)
        self.stopped_after = stopped_after
        self.reads = 0
        self.spends = 0
        self.seen: list[tuple] = []
        self.events: list[dict] = []

    # the three readers a campaign needs. The allowance is NOT one of them:
    # a run costs one only once it is being started, so the scripted steps
    # spend it themselves, exactly where the real ones do
    # (`record_jobs`'s own `_round_slot`, through `run_claim.take_claim`).
    def _take_a_run(self) -> bool:
        self.allowance -= 1
        if self.allowance < 0:
            return False
        self.spends += 1
        return True

    def standing(self, settled):
        refusal = (self.refusals[self.reads]
                   if self.reads < len(self.refusals) else "")
        self.reads += 1
        order = self.pending[min(len(self.rounds_run()),
                                 len(self.pending) - 1)]
        left = WorkOrder(tuple(it for it in order.items
                               if it.tag not in settled), order.unread)
        return campaign.Standing(dict(self.record), left, refusal=refusal)

    def fix(self, standing):
        if not self._take_a_run():
            yield {"type": "log", "text": "out of runs"}
            return (campaign.Ran.NO_ALLOWANCE,
                    campaign.Said("No runs left this hour."), Answers())
        ok, answers, edit = self.fixes[len(self.rounds_run())]
        self.seen.append(("fix", standing.record["spec_yaml"],
                          tuple(it.tag for it in standing.order.items)))
        yield {"type": "log", "text": "fixing"}
        if edit:
            self.record["spec_yaml"] = edit
        return ok, campaign.Said(), answers

    def review(self, standing):
        if not self._take_a_run():
            yield {"type": "log", "text": "out of runs"}
            return (campaign.Ran.NO_ALLOWANCE,
                    campaign.Said("No runs left this hour."), "")
        self.seen.append(("review", standing.record["spec_yaml"]))
        yield {"type": "log", "text": "reviewing"}
        done = len([s for s in self.seen if s[0] == "review"]) - 1
        ran = self.verdicts[done]
        if isinstance(ran, campaign.Ran):
            return ran, campaign.Said(), ""
        return campaign.Ran.DONE, campaign.Said(f"Review: {ran.upper()}"), ran

    def alive(self):
        return len(self.rounds_run()) < self.stopped_after

    def run(self, rounds=3) -> campaign.Campaign:
        steps = campaign.Steps(
            standing=self.standing, fix=self.fix, review=self.review,
            alive=self.alive)
        gen = campaign.run(steps, rounds=rounds)
        while True:
            try:
                self.events.append(next(gen))
            except StopIteration as end:
                # What this guards: the spend stays inside the steps. The
                # scripted steps count it where the real ones pay for it, so
                # putting the allowance back into the loop (which is how
                # this branch once charged for two exits that start no run)
                # makes every test in this file red. It is NOT a second
                # route to the loop's own arithmetic — the loop cannot spend
                # anything, having no allowance to ask. That cross-check is
                # `test_record_jobs.py`'s, against the real steps.
                started = len(self.seen)
                assert self.spends == started, (
                    f"spent {self.spends} runs, started {started}")
                return end.value

    def rounds_run(self) -> list:
        return [s for s in self.seen if s[0] == "fix"]


def test_a_record_nothing_names_a_defect_in_runs_no_round():
    script = Script([WorkOrder()], [])
    done = script.run()
    assert done.stop is campaign.Stop.NOTHING_NAMED
    assert not done.rounds and not script.rounds_run()
    assert not done.repaired


def test_a_fix_that_satisfies_everything_ends_the_campaign_after_one_round():
    """The loop's own goal: nothing names a defect any more, and the review
    that said so was the last word."""
    script = Script([_order(CLAIM), WorkOrder()],
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    verdicts=("pass",))
    done = script.run()
    assert done.stop is campaign.Stop.VERIFIED and done.repaired
    assert len(done.rounds) == 1
    assert [r.verdict for r in done.rounds] == ["pass"]


def test_a_declined_claim_is_not_ordered_again():
    """What keeps a campaign from spinning: a claim the fix DECLINED (the
    ground truth contradicts it) stays unresolved on the pull request, so
    its producer keeps naming it. The next round must not ask the same
    agent the same question — the answer is what the human gets."""
    declined = Answers((Answer(CLAIM, Verb.DECLINED,
                               "config.json says 64"),))
    script = Script([_order(CLAIM, NOTE), _order(CLAIM, NOTE)],
                    [(campaign.Ran.DONE, declined, "n_layers: 62"),
                     (campaign.Ran.DONE, Answers((Answer(NOTE, Verb.APPLIED, "set"),)),
                      "n_layers: 63")])
    done = script.run()
    assert [tags for _, _, tags in script.rounds_run()] == [
        (CLAIM.tag, NOTE.tag), (NOTE.tag,)]
    # The spec's own latest review still says NO_PASS, which is what the
    # person has to read first — the publish gate reads the same verdict.
    assert done.stop is campaign.Stop.NO_PASS and not done.repaired
    assert [a.verb for a in done.answers] == [Verb.DECLINED, Verb.APPLIED]


@pytest.mark.parametrize("verdict,declined,stop,repaired,waiting", [
    # The discriminating case first: a request that was answered rather than
    # changed leaves somebody waiting WHATEVER the verdict said, and a PASS
    # over one of those is not a repaired spec. Read off the verdict alone,
    # this case came back repaired and green.
    ("pass", True, campaign.Stop.VERIFIED, False, True),
    ("no_pass", True, campaign.Stop.NO_PASS, False, True),
    ("no_pass", False, campaign.Stop.NO_PASS, False, False),
    ("pass", False, campaign.Stop.VERIFIED, True, False),
])
def test_how_a_campaign_ended_and_who_is_still_waiting_are_two_answers(
        verdict, declined, stop, repaired, waiting):
    """An order can empty out with the review passing or refusing the spec,
    and — independently — with a request answered rather than changed, which
    is still sitting with whoever made it. Two facts about one campaign: the
    ending says the first, `Campaign.waiting` the second, and the person is
    told both. Written into the endings instead, the one that lost the
    tie-break was never mentioned at all."""
    answers = Answers((Answer(CLAIM, Verb.DECLINED, "config.json says 64"),)
                      if declined
                      else (Answer(CLAIM, Verb.APPLIED, "set it"),))
    script = Script([_order(CLAIM), WorkOrder()],
                    [(campaign.Ran.DONE, answers, "n_layers: 62")],
                    verdicts=(verdict,))
    done = script.run()
    assert done.stop is stop
    assert done.repaired is repaired
    assert bool(done.waiting) is waiting
    assert ("reply to them" in done.message) is waiting
    # None of the four is a run that broke: the campaign did its work, and
    # the job row (and the page's flash) ask that question and not the other
    # one.
    assert not done.stop.broke


def test_a_review_with_no_verdict_is_not_answered_away_by_a_declined_claim():
    """Both at once: a claim was answered rather than changed AND the review
    reached no verdict. How it ended is "nothing confirms the spec that is
    stored" — and the person is ALSO told somebody is waiting, because that
    is a second fact about the same campaign rather than a rival ending."""
    declined = Answers((Answer(CLAIM, Verb.DECLINED, "config.json says 64"),))
    script = Script([_order(CLAIM), WorkOrder()],
                    [(campaign.Ran.DONE, declined, "n_layers: 62")],
                    verdicts=("error",))
    done = script.run()
    assert done.stop is campaign.Stop.UNVERIFIED
    assert "Run a review." in done.message and "reply to them" in done.message
    assert not done.repaired


def test_a_round_that_changes_neither_the_spec_nor_the_order_is_the_last():
    """No progress is read off the round's own inputs — the stored spec is
    what it was and nothing new is answered — not off a retry counter."""
    script = Script([_order(CLAIM)] * 3, [(campaign.Ran.DONE, Answers(), "")] * 3)
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.NO_PROGRESS
    assert len(script.rounds_run()) == 1
    assert done.rounds[-1].moved is False


def test_each_round_acts_on_the_spec_the_round_before_stored():
    """A fix writes the record back, so a campaign that seeded every round
    from its first read would repair the same text twice and call the
    difference progress."""
    script = Script([_order(CLAIM, NOTE)] * 3,
                    [(campaign.Ran.DONE, Answers((Answer(CLAIM, Verb.APPLIED, "a"),)),
                      "n_layers: 62"),
                     (campaign.Ran.DONE, Answers((Answer(NOTE, Verb.APPLIED, "b"),)),
                      "n_layers: 63")])
    script.run(rounds=2)
    assert [step[1] for step in script.seen] == [
        RECORD["spec_yaml"], "n_layers: 62",      # round 1: fix, review
        "n_layers: 62", "n_layers: 63"]           # round 2 read what it stored


def test_a_failed_fix_ends_the_campaign_without_a_review():
    """Nothing to verify, and another round would repeat the failure."""
    script = Script([_order(CLAIM)] * 2, [(campaign.Ran.FAILED, Answers(), "")])
    done = script.run()
    assert done.stop is campaign.Stop.FAILED
    assert [s[0] for s in script.seen] == ["fix"]
    assert done.rounds[-1].verdict == ""


def test_a_review_that_reaches_no_verdict_leaves_the_spec_unconfirmed():
    """The order is empty, but an `error` review confirms nothing — saying
    "repaired" here would report a spec nobody checked as verified."""
    script = Script([_order(CLAIM), WorkOrder()],
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    verdicts=("error",))
    done = script.run()
    assert done.stop is campaign.Stop.UNVERIFIED
    assert not done.repaired and not done.waiting


def test_the_round_budget_stops_a_campaign_that_keeps_making_progress():
    script = Script([_order(CLAIM, NOTE)] * 4,
                    [(campaign.Ran.DONE, Answers((Answer(CLAIM, Verb.APPLIED, "a"),)),
                      "n_layers: 62"),
                     (campaign.Ran.DONE, Answers(), "n_layers: 63")])
    done = script.run(rounds=2)
    # The rounds it was allowed, not the hour's runs: the person's next step
    # differs (start it again now vs come back in an hour), so the two are
    # two answers.
    assert done.stop is campaign.Stop.ROUNDS
    assert len(done.rounds) == 2


def test_an_actor_out_of_allowance_spends_no_round():
    """A campaign runs two agents per round on someone's key, so the
    allowance is spent per run — by the step that starts one."""
    script = Script([_order(CLAIM)] * 3, [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    allowance=1)
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.ALLOWANCE
    assert len(script.rounds_run()) == 1


def test_the_campaign_reports_its_rounds_as_it_goes_and_as_a_whole():
    script = Script([_order(CLAIM), WorkOrder()],
                    [(campaign.Ran.DONE, Answers((Answer(CLAIM, Verb.APPLIED, "set 128"),)),
                      "n_layers: 62")],
                    verdicts=("pass",))
    done = script.run()
    rounds = [e for e in script.events if e.get("type") == "round"]
    assert [r["number"] for r in rounds] == [1]
    assert rounds[0]["answers"][0]["verb"] == "applied"
    assert done.stop is campaign.Stop.VERIFIED and done.repaired is True
    assert done.message and len(done.rounds) == 1


def test_a_campaign_cannot_be_built_without_every_step():
    """Each step is required, so a caller that forgets one is refused where
    it builds the campaign rather than discovering it a round later.

    Written field by field, because the obvious form — one call with a stale
    keyword — passes for the wrong reason: a keyword that no longer exists
    is a TypeError too, so the test stayed green through a rename while
    never once asking what it says it asks.
    """
    whole = dict(standing=lambda s: None, fix=lambda st: None,
                 review=lambda st: None, alive=lambda: True)
    assert campaign.Steps(**whole)
    for missing in whole:
        with pytest.raises(TypeError):
            campaign.Steps(**{k: v for k, v in whole.items()
                              if k != missing})


def test_a_run_the_server_had_no_room_for_ends_the_campaign_as_try_again():
    """Nothing is wrong with the spec and nothing was lost: a busy server is
    not a failed repair, and the person is told to come back."""
    script = Script([_order(CLAIM)] * 2,
                    [(campaign.Ran.NO_ROOM, Answers(), "")])
    done = script.run()
    assert done.stop is campaign.Stop.BUSY and not done.repaired
    assert [s[0] for s in script.seen] == ["fix"]


def test_a_review_with_no_room_ends_the_campaign_as_try_again():
    script = Script([_order(CLAIM)] * 2,
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    verdicts=(campaign.Ran.NO_ROOM,))
    done = script.run()
    assert done.stop is campaign.Stop.BUSY
    assert len(done.rounds) == 1 and done.rounds[-1].verdict == ""


def test_a_stop_between_rounds_is_noticed_by_the_loop():
    """A stop frees the record's key but kills no agent, so the round that
    would start next is the only place that can see it."""
    script = Script([_order(CLAIM)] * 3,
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62"),
                     (campaign.Ran.DONE, Answers(), "n_layers: 63")],
                    stopped_after=1)
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.STOPPED
    assert len(script.rounds_run()) == 1


def test_a_record_a_repair_may_not_run_on_is_withdrawn():
    """It was deleted, it went pending, or a library spec replaced it — the
    same refusal the launcher gives, asked again every round because a record
    can become any of those while the campaign runs."""
    script = Script([_order(CLAIM)] * 3,
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    refusals=("", "", "the record no longer exists"))
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.WITHDRAWN
    assert len(script.rounds_run()) == 1


def test_a_record_withdrawn_between_the_fix_and_the_review_gets_no_review():
    """There would be nothing for a review to judge, and the review step
    would be handed a record that is gone."""
    script = Script([_order(CLAIM)] * 3,
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    refusals=("", "a library spec replaced it"))
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.WITHDRAWN
    assert [s[0] for s in script.seen] == ["fix"]


def test_a_review_that_reaches_no_verdict_stops_the_campaign():
    """Not just when the order happens to be empty: the next round would
    repair on top of a spec nobody confirmed, and spend the budget doing it.
    (A review reaches no verdict when its deterministic gate could not run,
    or its PASS does not survive the evidence check.)"""
    script = Script([_order(CLAIM, NOTE)] * 4,
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62"),
                     (campaign.Ran.DONE, Answers(), "n_layers: 63")],
                    verdicts=("error", "no_pass"))
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.UNVERIFIED
    assert len(script.rounds_run()) == 1


def test_an_order_whose_producer_could_not_be_read_is_not_a_repaired_spec():
    """The one answer that must never come out green: GitHub is down, so the
    PR's unresolved change request is invisible, the order looks empty — and
    a campaign that read that as "nothing names a defect" would report the
    record as repaired."""
    unread = WorkOrder(unread=("The pull request's review comments could not "
                               "be read from GitHub just now.",))
    script = Script([_order(CLAIM), unread],
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    verdicts=("pass",))
    done = script.run()
    assert done.stop is campaign.Stop.UNREAD and not done.repaired
    # and it is said out loud while the repair runs, not only at the end
    assert any("GitHub" in e.get("text", "") for e in script.events)


def test_nothing_named_and_nothing_unreadable_is_still_nothing_to_repair():
    script = Script([WorkOrder()], [])
    assert script.run().stop is campaign.Stop.NOTHING_NAMED


def test_an_applied_answer_with_no_edit_settles_nothing():
    """"Applied" is a claim about an edit. A run that says it applied a
    reviewer's request and leaves the spec byte-identical has not applied
    it — settling on its word would retire a request nobody acted on. The
    next round orders it again, and because that round changes nothing
    either, the campaign stops as no progress instead of reporting the spec
    as repaired."""
    said_so = Answers((Answer(CLAIM, Verb.APPLIED, "set d_head to 128"),))
    script = Script([_order(CLAIM)] * 3, [(campaign.Ran.DONE, said_so, "")] * 3,
                    verdicts=("pass",) * 3)
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.NO_PROGRESS and not done.repaired
    assert [tags for _, _, tags in script.rounds_run()] == [(CLAIM.tag,)]


def test_a_declined_answer_settles_even_when_the_round_edited_nothing_for_it():
    """Not editing is exactly what DECLINED says it did — so it is settled on
    its reason, not on an edit. (The round here does change the spec, for the
    other item, so a second round runs and can be checked.)"""
    declined = Answers((Answer(CLAIM, Verb.DECLINED, "config.json says 64"),))
    script = Script([_order(CLAIM, NOTE)] * 3,
                    [(campaign.Ran.DONE, declined, "n_layers: 62"),
                     (campaign.Ran.DONE, Answers(), "n_layers: 63")])
    script.run(rounds=2)
    assert [tags for _, _, tags in script.rounds_run()] == [
        (CLAIM.tag, NOTE.tag), (NOTE.tag,)]


def test_the_stop_is_told_with_the_cause_whoever_produced_it_gave():
    """`Stop.message` is the same sentence for every campaign that ends that
    way. The cause is not: a round already read "a library spec replaced
    it", and a person told "it was deleted, it is waiting on a re-check, or
    a library spec replaced it" has to go and find out which. The cause
    leads, because it is the specific half."""
    script = Script([_order(CLAIM)] * 3,
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    refusals=("", "", "A library spec replaced this record."))
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.WITHDRAWN
    assert done.message.startswith("A library spec replaced this record.")
    # And the stop's own sentence does not offer the person a list to pick
    # from: the cause above is the answer, so guessing alongside it is noise.
    assert "it was deleted" not in done.message
    assert "waiting on a re-check" not in done.message

    unread = WorkOrder(unread=("GitHub could not be read.",))
    script = Script([unread], [])
    ended = script.run()
    assert ended.stop is campaign.Stop.UNREAD
    assert ended.message.startswith("GitHub could not be read.")


def test_a_failed_campaign_says_what_the_run_said():
    """Not "a run in the campaign failed" alone: the person reading it is the
    one who has to decide what to do next."""
    class Talker(Script):
        def fix(self, standing):
            assert self._take_a_run()
            self.seen.append(("fix", standing.record["spec_yaml"],
                              tuple(it.tag for it in standing.order.items)))
            # A step event says something else on purpose: the campaign reads
            # what the run HANDED BACK, not the last message that happened to
            # pass through the shared stream.
            yield {"type": "step", "phase": "fix", "success": False,
                   "message": "some earlier line of the log"}
            return (campaign.Ran.FAILED,
                    campaign.Said("The forward source for acme/Foo is "
                                  "unavailable."),
                    Answers())

    done = Talker([_order(CLAIM)] * 2, [None]).run()
    assert done.stop is campaign.Stop.FAILED
    assert done.message.startswith(
        "The forward source for acme/Foo is unavailable.")
    assert "some earlier line of the log" not in done.message


def test_a_run_that_never_started_says_so_and_not_what_the_last_one_said():
    """The words of a run that could not start at all — the record's fix key
    is held by someone else's tab, so no agent runs and no step event is
    produced. What the person must not read is the PREVIOUS round's review
    reporting itself as the cause."""
    class Blocked(Script):
        def fix(self, standing):
            if self.rounds_run():
                yield {"type": "log", "text": "no room"}
                return (campaign.Ran.FAILED,
                        campaign.Said("A fix is already running on this record."),
                        Answers())
            return (yield from super().fix(standing))

    done = Blocked([_order(CLAIM)] * 3,
                   [(campaign.Ran.DONE, Answers(), "n_layers: 62"), None],
                   verdicts=("no_pass", "no_pass")).run()
    assert done.stop is campaign.Stop.FAILED
    assert done.message.startswith("A fix is already running on this record.")
    assert "NO_PASS" not in done.message


def test_a_stop_between_the_fix_and_the_review_skips_the_review():
    """The gap nothing could see: a stop there kills no agent (none is
    running), frees the record's key, and lets the person start again —
    while this campaign would otherwise start a review, take the key the new
    one needs, and write a review row nobody asked for."""
    class StopAfterFix(Script):
        def fix(self, standing):
            out = yield from super().fix(standing)
            self.stopped_after = 0          # stopped while the fix was running
            return out

    script = StopAfterFix([_order(CLAIM)] * 3,
                          [(campaign.Ran.DONE, Answers(), "n_layers: 62")])
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.STOPPED
    assert [s[0] for s in script.seen] == ["fix"]
    # the round is still reported: the fix's work is stored, only the review
    # did not happen
    assert len(done.rounds) == 1 and done.rounds[-1].verdict == ""


def test_the_allowance_is_asked_per_run_not_per_round():
    """The unit is one agent run. A round whose fix used the last of the
    allowance stores that fix and stops for want of the review — it does not
    run a review the person has not got left, and a failed fix is not
    charged for the review it never reached."""
    script = Script([_order(CLAIM)] * 3,
                    [(campaign.Ran.DONE, Answers(), "n_layers: 62")],
                    allowance=1)
    done = script.run(rounds=3)
    assert done.stop is campaign.Stop.ALLOWANCE
    assert [s[0] for s in script.seen] == ["fix"]      # no review
    assert len(done.rounds) == 1 and done.rounds[-1].verdict == ""
    # and the stop says what is stored and what is missing
    assert "No runs left this hour." in done.message


def test_a_declined_request_is_not_reported_as_a_defect_that_is_gone():
    """An order empties out two ways, and the person does something
    different about each: the fix made the edit, or it answered that the
    request was wrong — and a REQUEST that was answered is still sitting
    with whoever made it, because nothing but a human closes it. Read off
    the verdict alone, a round that declined a reviewer's claim and passed
    its review reported every defect gone, and the page painted it green."""
    script = Script([_order(CLAIM), WorkOrder()],
                    [(campaign.Ran.DONE,
                      Answers((Answer(CLAIM, Verb.DECLINED,
                                      "config.json says 64"),)),
                      "n_layers: 62")],
                    verdicts=("pass",))
    done = script.run()
    # The review passed the spec, so that is how it ENDED; what the person
    # must still do is reply to the reviewer whose request was answered
    # rather than applied, and this is not a repaired spec until they have.
    assert done.stop is campaign.Stop.VERIFIED
    assert not done.repaired and len(done.waiting) == 1
    assert "reply to them" in done.message


def test_a_declined_finding_of_a_check_leaves_nobody_to_reply_to():
    """The discriminating half: a review's finding is not a person's
    request. The check that named it keeps naming it until it is really
    fixed, so the day it stops, the defect IS gone — and telling the person
    to go and reply to whoever asked sends them after a reviewer who never
    asked for anything.

    Which answers leave someone waiting is `Answers.declined_claims`, the
    same half of the rule `settled` reads. Asked here off the verb alone,
    this case came back as "someone is still waiting"."""
    finding = review_order("- **a defect**: fix it").items[0]
    script = Script([_order(finding), WorkOrder()],
                    [(campaign.Ran.DONE,
                      Answers((Answer(finding, Verb.DECLINED,
                                      "the validator is wrong"),)),
                      "n_layers: 62")],
                    verdicts=("pass",))
    done = script.run()
    assert done.stop is campaign.Stop.VERIFIED and done.repaired
    assert not done.waiting and "reply to them" not in done.message


def test_a_campaign_that_repaired_everything_says_no_such_thing():
    clean = Script([_order(CLAIM), WorkOrder()],
                   [(campaign.Ran.DONE,
                     Answers((Answer(CLAIM, Verb.APPLIED, "set it to 128"),)),
                     "n_layers: 62")],
                   verdicts=("pass",))
    done = clean.run()
    assert done.stop is campaign.Stop.VERIFIED and done.repaired
    assert not done.waiting and "reply to them" not in done.message


def test_a_campaign_its_agent_stopped_carries_the_cause_not_just_the_words():
    """A run the model service refused — a spent quota window, a rotated
    key, a 5xx — ends the campaign on its agent and not on the spec, and the
    campaign says which in the vocabulary every other run uses
    (`done.error_kind`). Without it the one fact that decides what the
    person does next (wait, rather than edit their spec) reached them only
    as a sentence at the end of a tail of the CLI's standard error."""
    class Refused(Script):
        def fix(self, standing):
            assert self._take_a_run()
            self.seen.append(("fix", standing.record["spec_yaml"],
                              tuple(it.tag for it in standing.order.items)))
            yield {"type": "log", "text": "fixing"}
            return (campaign.Ran.FAILED,
                    campaign.Said("Exit code 1: … provider.api_error: 429 "
                                  "You've reached your 5-hour usage limit.",
                                  "agent_unavailable"),
                    Answers())

    done = Refused([_order(CLAIM)] * 2, [None]).run()
    assert done.stop is campaign.Stop.FAILED
    assert done.error_kind == "agent_unavailable"
    assert "5-hour usage limit" in done.message


def test_a_review_stopped_at_its_budget_says_so_and_not_only_that_it_stopped():
    """A review cut off by its time budget ends ITS OWN WAY — it reports
    `error` rather than failing — so it leaves the campaign through
    `Stop.UNVERIFIED` and not through `Stop.FAILED`. That is the ending that
    most needs its words: "it ran out of time, give it more" and "the PASS
    it wrote does not check out" are different things for a person to do,
    and the stop's own sentence is the same for both."""
    class Cut(Script):
        def review(self, standing):
            assert self._take_a_run()
            self.seen.append(("review", standing.record["spec_yaml"]))
            yield {"type": "log", "text": "reviewing"}
            return (campaign.Ran.DONE,
                    campaign.Said("Agent execution exceeded 30 minutes and "
                                  "was stopped.", "timed_out"),
                    "error")

    done = Cut([_order(CLAIM)] * 2,
               [(campaign.Ran.DONE, Answers(), "n_layers: 62")]).run()
    assert done.stop is campaign.Stop.UNVERIFIED
    assert done.error_kind == "timed_out"
    assert done.message.startswith("Agent execution exceeded 30 minutes")
