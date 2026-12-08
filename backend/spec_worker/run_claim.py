"""What has to be true before an agent run starts, and what it costs.

Every agent run this deployment SERVES — a generate, a refine, a describe
(keyed by model), and a review, a fix, a re-check, an admission, a pull
request or a whole repair campaign (keyed by record) — begins the same way:
take the run's key, make sure anybody still wants it, pay for it out of the
actor's allowance, and undo all of that if it turns out not to start. That
is one rule, and this module is the only place it is written down.

The one agent run outside it is the CLI's own (`custom_model.py`, which
takes a model's key and streams an agent against it): nothing counts a
local operator's runs, so it has no allowance to spend, and it is named
here rather than left for a reader to discover — an invariant stated wider
than it holds is how the last two rounds of this feature each found a
launcher nobody had folded in.

It lives beside the keys and the job table (`runtime`) rather than with the
jobs that use it, because none of it is about a record or a model: it is
about one run's key and one run's bill. Two implementations of it — one per
key shape — agreed for a while and then stopped: the model-keyed one charged
above its launcher and had to remember a refund on every way of being
refused, while an hour's allowance that is quietly shorter than it says is
invisible, because the next click is simply refused sooner.

The claim is a VALUE, not a sequence of calls (`take_claim` → `Claim.launch` /
`Claim.give_back`): a run that holds its key and has been paid for carries
both of those facts with it, so the undo cannot be paired with the wrong key
or forget the spend, and the run's own name (`kind`) is said once where it is
claimed rather than again at every step that reports it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from backend import spec_worker as _sw


@dataclass(frozen=True)
class Allowance:
    """An actor's own allowance of agent runs, as the two halves a claim
    needs of it:

    * `spend` — take one run, answering `""` when it was there to take and
      otherwise why it was not, IN THE WORDS OF WHOEVER COUNTS THEM. This
      layer does not know how many runs an hour is, nor what a deployment
      calls them, so it does not write that sentence.
    * `give_back` — return one, for the cases where a run that was paid for
      never started at all (`Claim.give_back`).

    Both halves belong to the counter (`routes/spec._allowance`). The
    give-back exists because "the key is held and the run is about to start"
    is still not "the run started": launching it can raise, and so can the
    caller's own preparation between the two — and then the key and the
    spend are both owed back. One undo, both halves, so neither can be
    forgotten on its own.
    """

    spend: Callable[[], str]
    give_back: Callable[[], None]


@dataclass(frozen=True)
class Claim:
    """One agent run that holds its key and has been paid for: it either
    launches or is given back.

    What it carries is what the undo needs and what every answer about this
    run has to say — its key, its name, and the allowance it was paid from.
    Handed around as three arguments instead, the pairing was the caller's
    to remember: five launchers called `start_job` with no undo at all, and
    the run's name was written twice per call site with nothing keeping the
    two copies the same."""

    #: the concurrency key this run holds (`runtime.acquire`)
    run_key: str
    #: which run this is (`record_jobs.RecordJob`, or a model-keyed verb),
    #: stamped on every answer about it: a caller has to poll whatever
    #: started, and an answer with no name on it left the account page with
    #: a run it could not name, so it tracked nothing.
    kind: str
    #: what this run was paid from, or None when nothing counts runs here
    allowance: Optional[Allowance]

    def launch(self, run_fn, *, model_id: str, user_id: Optional[str],
               agent_cli=None, agent_env=None) -> dict:
        """Start this run's job and answer what started; the claim is given
        back if it cannot be started at all.

        The one place the undo is paired with the launch. What `start_job`
        itself wrote before raising is `start_job`'s to take back
        (`runtime._forget_job`) — a caller reaching into the job tables
        would be keeping its own copy of another module's bookkeeping."""
        try:
            _sw.start_job(self.run_key, run_fn, model_id=model_id,
                          user_id=user_id, kind=self.kind,
                          agent_cli=agent_cli, agent_env=agent_env)
        except BaseException:
            self.give_back()
            raise
        return {"status": "started", "run_key": self.run_key,
                "kind": self.kind}

    def run_here(self, run):
        """Drive a run that executes in the CALLER's own generator (a repair
        campaign's rounds, which run under the campaign's job rather than
        starting jobs of their own), and give this claim back if that run
        never started.

        The second pairing, beside `launch`, and for the same reason: "a run
        that never started costs nothing" has to hold wherever a claimed run
        is handed on, and a round's run is handed to a generator rather than
        to a thread. Without it the key and the spend were owed back by
        nobody for everything that happens before the run's own first step —
        beginning its durability row, binding it — and a repair whose round
        died there held this record's key for the campaign's whole lease.

        A run that HAS started owns its key: these runs release it on their
        own paths (`stream_review`, `stream_fix`, and the prep refusals
        above them), which is why starting is the line this draws. Taking
        the first step is where that line is: everything before it is this
        claim's to undo, everything after it is the run's. A run that
        returns without a single step has still run its body to its end,
        so it is on the run's side of the line too.

        `run` is a generator, and it is closed here whatever ends this
        wrapper — a close or throw from the caller, a failure, or its own
        return — so the run's own `finally` (its durability row, its
        release) runs when this wrapper ends, not whenever the interpreter
        gets round to collecting a dropped frame."""
        started = False
        try:
            while True:
                try:
                    evt = next(run)
                except StopIteration as end:
                    return end.value
                started = True
                yield evt
        except BaseException:
            if not started:
                self.give_back()
            raise
        finally:
            run.close()

    def give_back(self) -> None:
        """Undo a claimed run that never started: release its key and give
        the spend back, together, because they are the two halves of one
        fact — the run did not happen.

        Called by `launch` when `start_job` raised, and by a caller whose
        own preparation after the claim failed (allocating the run's
        overlay, seeding the leaf the agent edits). Without it the invariant
        a claim exists for ("a run that never started costs nothing") held
        for every refusal and quietly failed for the one case where the
        thing refusing is the launch itself."""
        _sw.release(self.run_key)
        if self.allowance is not None:
            self.allowance.give_back()


def take_claim(run_key: str, *, kind: str, running: str, busy: str,
               allowance: Optional[Allowance], agent: bool = True,
               wanted: Optional[Callable[[], str]] = None
               ) -> tuple[Optional[Claim], Optional[dict]]:
    """Claim a run: `(the claim, None)` once it holds its key and has paid,
    or `(None, the refusal to answer with)`.

    Everything that has to be true for a run to start is asked here, in this
    order: the key is free, the run is still wanted, and the actor has a run
    to spend. Each refusal answers in the asker's own words — `wanted` and
    `Allowance.spend` return `""` or a sentence, the way
    `record_jobs.why_unopenable` does — and carries `kind` and `run_key`, so
    a caller never has to work out which run an answer is about.

    `running` and `busy` are the two refusals this layer cannot word,
    because they are about the caller's own action: `running` when another
    run of this same key is already in flight, `busy` when the server has no
    room for any. Two sentences and not one — "another run of yours is
    already going" and "the server is full" are different things to do
    something about, and one sentence standing for both told a person whose
    own fix was still running that the server was busy.
    (`record_jobs.RecordJob` writes both from the job's own noun.)
    `overloaded` is the server's status, not the caller's: the service route
    turns it into a 503.

    `wanted` is asked once the key is held and before anything is paid: a
    run nobody wants any more must not start. A repair campaign's rounds are
    the case — the person can stop the campaign while one of its runs is
    being started, and taking the key is exactly the moment when a stop
    cannot see the run yet (the key is held, nothing is registered as
    running under it).

    `allowance` is spent HERE, and only after the key is held, because this
    is the one place that knows a run is really about to start. It has no
    default, and `None` (nothing counts runs here — an admin, a self-hosted
    deployment) is something a caller has to say: a forgotten allowance
    would be a silently free agent run, and nothing downstream could tell.

    `agent=False` reserves the key without a VM agent permit — for a repair
    campaign, which runs no agent of its own and would otherwise hold one of
    a VM's three permits for a thread that only waits (`runtime.acquire`),
    and for a re-check, which runs no agent at all."""
    def refused(status: str, message: str) -> tuple[None, dict]:
        return None, {"status": status, "run_key": run_key, "kind": kind,
                      "message": message}

    status = _sw.acquire(run_key, agent=agent)
    if status == "duplicate":
        return refused("already_running", running)
    if status == "overloaded":
        return refused("overloaded", busy)
    no = wanted() if wanted is not None else ""
    if no:
        _sw.release(run_key)
        return refused("stopped", no)
    no = allowance.spend() if allowance is not None else ""
    if no:
        _sw.release(run_key)
        return refused("quota_exceeded", no)
    return Claim(run_key, kind, allowance), None


__all__ = ["Allowance", "Claim", "take_claim"]
