"""Where a walk is right: the decisions it took that its environment could
have taken otherwise.

A walk binds a program to a deployment and a workload, and along the way
decides things a framework's dispatch reads — which fusion binds, which
launch runs — off facts the walk does not fix: the workload's counts it
leaves laws (the batch, a speculative verify width) and, from stage 2 on,
the card's facts (`docs/dispatch_dependencies.md`). Each such decision is a
`Dependency`: a predicate over that environment, and the truth the walk
took. A walk is right exactly where every one of its dependencies reads the
truth it took — its `WalkDomain`, one conjunction. That is a verifying
trace (Mokhov, Mitchell & Peyton Jones, "Build systems à la carte", 2018):
a result is reused wherever every dependency it read answers the same.

A decision a walk could not take — an extent it left a law, read by a
dispatch condition — is taken as not holding, and recorded like any other:
the domain then excludes the points where it holds, and a reader there
asks another walk. A reader asks the domain (`admits`, `refusals`); it
never re-derives what the walk decided.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import sympy as sp

from backend.arch.law_text import read_walk_law
from backend.code_trace.memo import memoize

from .dim import least_of, varies


@memoize(maxsize=None)
def _read(text: str) -> Any:
    """A predicate as the walk wrote it, read back; a constant one as
    SymPy's constant, so every reading substitutes alike."""
    read = read_walk_law(text)
    if isinstance(read, bool):
        return sp.true if read else sp.false
    return read


@dataclass(frozen=True, order=True)
class Dependency:
    """One decision of a walk its environment could take otherwise: a
    predicate over the environment's variables, and the truth the walk took.

    The predicate is text, as the walk wrote it: it is asked of every
    environment the walk is read in, so no reader of the walk at one point
    (`Point.read`) may substitute it."""

    predicate: str
    taken: bool

    @classmethod
    def of(cls, predicate: Any, taken: bool) -> "Dependency":
        return cls(sp.sstr(predicate), bool(taken))

    @classmethod
    def within(cls, conditions: Sequence[Tuple[Any, Sequence[int]]],
               taken: bool) -> "Dependency":
        """The decision "every extent lies in its values" over `(extent,
        values)` pairs — a dispatch condition's `dims`."""
        return cls.of(within(conditions), taken)

    def variables(self) -> FrozenSet[str]:
        """The environment's variables the predicate reads."""
        return frozenset(str(s) for s in _read(self.predicate).free_symbols)

    def truth_at(self, env: Mapping[str, Any]) -> bool:
        """The predicate's truth in `env` (its variables by name); refused
        where `env` binds too few of them to say."""
        predicate = _read(self.predicate)
        at = predicate.subs({s: env[s.name] for s in predicate.free_symbols
                             if s.name in env})
        if varies(at):
            raise ValueError(
                f"{self.predicate} reads "
                f"{sorted(str(s) for s in at.free_symbols)}, which the "
                f"environment {dict(env)} does not bind")
        return bool(at)

    def holds_at(self, env: Mapping[str, Any]) -> bool:
        """Whether `env` takes this decision as the walk did."""
        return self.truth_at(env) == self.taken

    def to_json(self) -> List[Any]:
        return [self.predicate, self.taken]

    @classmethod
    def from_json(cls, value: Sequence[Any]) -> "Dependency":
        predicate, taken = value
        return cls(str(predicate), bool(taken))


def within(conditions: Sequence[Tuple[Any, Sequence[int]]]) -> Any:
    """The predicate "every extent lies in its values" over `(extent,
    values)` pairs — a dispatch condition's `dims` — true for none."""
    # One conjunct per distinct extent and values (several members of a
    # match read one extent), in a stable order. Each extent is a law in
    # the workload's counts — what an environment binds — never in a name
    # only a model's binding knows.
    distinct = {(sp.sstr(law), tuple(int(v) for v in values)): law
                for law, values in conditions}
    names = [s for law in distinct.values() for s in law.free_symbols
             if least_of(s) is None]
    if names:
        raise ValueError(
            f"a dispatch decision over {sorted(map(str, names))}, which "
            f"are not the workload's counts: no environment binds them")
    return sp.And(*(sp.Or(*(sp.Eq(distinct[key], v) for v in key[1]))
                    for key in sorted(distinct)))


class CardVocabulary:
    """The variables a card answers a walk with, declared once: `cc` (the
    CUDA compute capability as `10 * major + minor`, 0 for none),
    `device_<d>` (1 for the card's device), `peak_<f>` (1 where it lists a
    peak column for MMA family `f`). A build asks them through its
    answerer (`Answers`); the inference layer binds them off the sheet
    (`framework_bindings.CardEnvironment`)."""

    CC = "cc"
    DEVICE = "device_"
    PEAK = "peak_"

    @staticmethod
    def symbol(name: str) -> sp.Symbol:
        return sp.Symbol(name, integer=True)

    @classmethod
    def capability(cls) -> sp.Symbol:
        return cls.symbol(cls.CC)

    @classmethod
    def device(cls, name: str) -> sp.Symbol:
        return cls.symbol(cls.DEVICE + name)

    @classmethod
    def peak(cls, family: str) -> sp.Symbol:
        return cls.symbol(cls.PEAK + family)

    @classmethod
    def covers(cls, name: str) -> bool:
        """Whether `name` is a card variable."""
        return name == cls.CC or name.startswith((cls.DEVICE, cls.PEAK))


class AnotherWalk(ValueError):
    """A walk read where it is not right (`WalkDomain.admit`): the step
    there dispatches otherwise, and is another walk's to answer — unlike a
    refused point (`dim.Assumption`), which no walk answers."""

    def __init__(self, refused: Sequence[Dependency],
                 env: Mapping[str, Any]) -> None:
        self.refused = tuple(refused)
        super().__init__(
            f"the walk took {[d.to_json() for d in self.refused]}, which "
            f"{dict(env)} takes otherwise: that step is another walk")


@dataclass(frozen=True)
class WalkDomain:
    """Where a walk is right: every environment that takes each of its
    dependencies as it did (`Dependency`) — one conjunction. A walk with no
    dependency is right everywhere."""

    dependencies: FrozenSet[Dependency] = frozenset()

    @classmethod
    def of(cls, dependencies: Iterable[Dependency]) -> "WalkDomain":
        return cls(frozenset(dependencies))

    def meet(self, other: "WalkDomain") -> "WalkDomain":
        """Where both walks are right: a walk built of two decides both."""
        return WalkDomain(self.dependencies | other.dependencies)

    def refusals(self, env: Mapping[str, Any]) -> List[Dependency]:
        """The dependencies `env` takes otherwise: empty where the walk is
        right."""
        return sorted(d for d in self.dependencies if not d.holds_at(env))

    def admits(self, env: Mapping[str, Any]) -> bool:
        return not self.refusals(env)

    def admit(self, env: Mapping[str, Any]) -> None:
        """Refuse reading the walk at `env` where it is not right
        (`AnotherWalk`): the one gate every reader of a walk at a point
        passes — the serving layers at a point, rows moved to it, a law read
        there."""
        refused = self.refusals(env)
        if refused:
            raise AnotherWalk(refused, env)

    def variables(self) -> FrozenSet[str]:
        """The environment's variables the walk depends on."""
        return frozenset(v for d in self.dependencies for v in d.variables())

    def restrict(self, env: Mapping[str, Any]) -> "WalkDomain":
        """The residual domain where `env` fixes the variables it binds (a
        card's, `card.CardEnvironment`): a dependency `env` decides as the
        walk took it drops, one it decides otherwise leaves the domain empty
        (`NOWHERE`), and the rest keep what `env` does not bind."""
        kept = []
        for dependency in self.dependencies:
            predicate = _read(dependency.predicate)
            at = predicate.subs({s: env[s.name] for s in predicate.free_symbols
                                 if s.name in env})
            if not varies(at):
                if bool(at) != dependency.taken:
                    return NOWHERE
                continue
            kept.append(Dependency.of(at, dependency.taken))
        return WalkDomain.of(kept)

    def numbers_taken(self) -> List[Dependency]:
        """The counts the walk took as numbers (`pinned_domain`; not
        `Workload.pins`, the counts a step pins by name): its
        dependencies `Eq(count, number)` taken true over a workload count,
        not a card's variable."""
        out = []
        for dependency in self.dependencies:
            predicate = _read(dependency.predicate)
            if (dependency.taken and isinstance(predicate, sp.Eq)
                    and len(predicate.free_symbols) == 1
                    and not CardVocabulary.covers(
                        str(next(iter(predicate.free_symbols))))
                    and not varies(predicate.rhs)):
                out.append(dependency)
        return sorted(out)

    def canonical_key(self) -> Tuple[int, str]:
        """The one order of kept walks (`first_right`, and a producer
        choosing among records): most counts pinned first — a walk taken as
        numbers at a point is that point's own — then the canonical text."""
        return (-len(self.numbers_taken()), json.dumps(self.to_json()))

    def contradicts(self, env: Mapping[str, Any]) -> bool:
        """Whether `env` decides some dependency otherwise: the walk is
        right at no point under it (`restrict` is `NOWHERE`)."""
        return self.restrict(env) == NOWHERE

    def to_json(self) -> List[Any]:
        return [d.to_json() for d in sorted(self.dependencies)]

    @classmethod
    def from_json(cls, value: Sequence[Any]) -> "WalkDomain":
        return cls(frozenset(Dependency.from_json(d) for d in value))


def first_right(candidates: Iterable[Any], env: Mapping[str, Any], *,
                domain_of: Callable[[Any], "WalkDomain"],
                admits: Optional[Callable[[Any, "WalkDomain"], bool]] = None
                ) -> Any:
    """Of `candidates` (kept walks, builds, records — anything `domain_of`
    gives a `WalkDomain` of), the one a reader on the card of environment
    `env` reads: the first in the canonical order (`WalkDomain.
    canonical_key`) whose domain `env` does not contradict and, with
    `admits`, whose residual there (`restrict`) it admits — the point the
    reader asks; None where none is. The one statement of which kept walk a
    reader reads, whatever keeps them (`step_eval.Cell.serving`,
    `capacity.ContextAnchors`, `capacity._kept_overlay`): every reader of
    a point reads the same one, in every process. Where two are right at a
    point their rows there are the same (docs R3), so the order moves no
    number; it moves which object a reader holds."""
    for candidate in sorted(candidates,
                            key=lambda c: domain_of(c).canonical_key()):
        there = domain_of(candidate).restrict(env)
        if there == NOWHERE:
            continue
        if admits is not None and not admits(candidate, there):
            continue
        return candidate
    return None


#: The domain of a walk with no dependency: right everywhere.
EVERYWHERE = WalkDomain()

#: The empty domain: a walk right nowhere — one dependency that never
#: holds as taken (`WalkDomain.restrict` under an environment that decides
#: a dependency otherwise).
NOWHERE = WalkDomain.of([Dependency("False", True)])


class Answers:
    """The recording answerer of one build: the environment the build may
    ask (a card's variables, by name), and every decision it took off it.

    `decide(predicate)` reads the predicate in the environment. A predicate
    still reading workload counts the walk left laws there — an extent a
    dispatch condition reads (`within`) — is taken as not holding: the walk
    could not decide it. Either way, a predicate that read anything is
    recorded with the truth taken (`Dependency`), so the build's domain
    (`domain`) is every decision it took off what it did not fix — one
    decision, one dependency. Closed when the build finishes (`close`): a
    decision asked after that would be a dependency the published domain
    does not state, and is refused."""

    def __init__(self, env: Mapping[str, Any], *, records: bool = True
                 ) -> None:
        self.env = env
        self._taken: dict = {}
        self._closed = False
        self._records = records

    def reading(self) -> "Answers":
        """An answerer over the same environment that records nothing: for
        a reader of the build that is no part of its rows (the as-shipped
        precision a panel compares against), asked after the domain is
        stated."""
        return Answers(self.env, records=False)

    def decision(self, predicate: Any) -> Tuple[bool, Optional[Dependency]]:
        """The truth taken for `predicate`, and the dependency recorded
        (None for a predicate that read nothing)."""
        if not isinstance(predicate, sp.Basic):
            return bool(predicate), None
        free = predicate.free_symbols
        if not free:
            return bool(predicate), None
        at = predicate.subs({s: self.env[s.name] for s in free
                             if s.name in self.env})
        if varies(at):
            unbound = sorted(str(s) for s in at.free_symbols
                             if least_of(s) is None)
            if unbound:
                raise ValueError(
                    f"a decision over {unbound}, which neither the "
                    f"environment {sorted(self.env)} nor the workload's "
                    f"counts bind")
            truth = False
        else:
            truth = bool(at)
        dependency = Dependency.of(predicate, truth)
        if self._records and dependency not in self._taken:
            if self._closed:
                raise ValueError(
                    f"{dependency.to_json()} was decided after the build's "
                    f"domain was stated")
            self._taken[dependency] = None
        return truth, dependency

    def decide(self, predicate: Any) -> bool:
        """The truth taken for `predicate` (`decision`)."""
        return self.decision(predicate)[0]

    def domain(self) -> WalkDomain:
        return WalkDomain.of(self._taken)

    def close(self) -> WalkDomain:
        """The build's domain; no decision is taken after this."""
        self._closed = True
        return self.domain()


def pinned_domain(pins: Iterable[Tuple[str, Any]]) -> WalkDomain:
    """The domain of the counts a walk takes as numbers (`Workload.pins`,
    by symbol name): each equal to its number, taken true — read at another
    number, the step is another walk."""
    return WalkDomain.of(Dependency.of(sp.Eq(sp.Symbol(name), value), True)
                         for name, value in pins)
