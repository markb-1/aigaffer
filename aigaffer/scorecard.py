"""How well the bot does, kept a gameweek at a time.

Once a gameweek's points are final, the week the bot advised is scored against
simple alternatives: the average manager, making no transfer, captaining the
dearest attacker, the planner with nobody to overrule it, the projections
themselves. Each comparison comes to one number a gameweek, so a week counts
once however many players were in it, and the weeks' numbers are what say
whether a difference is likely to be real (:func:`standing`).

The comparisons are of one gameweek, from the same squad, with the game's
automatic substitutions (:mod:`aigaffer.scoring`). Everything set against a
result is something stored before the deadline — the decision record, the run's
snapshot, its evaluation record — or a fact the API keeps. What cannot be known
is recorded as missing, with one of :data:`REASONS`, and never guessed.

Nothing here is read by anything that decides: no solver, projection, prompt,
report or text. The weeks are kept in ``state/eval/scorecard.json``, and
:mod:`aigaffer.scorecard_page` draws the page from that file alone.
"""

import json
import os
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from typing import TYPE_CHECKING

from aigaffer.backtest import _spearman as spearman
from aigaffer.chips import BENCH_BOOST, CHIP_API_NAMES, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD
from aigaffer.data.models import Bootstrap, EntryWeek, Fixture
from aigaffer.detailed.snapshot import load_snapshot
from aigaffer.evallog import EVAL_DIR, eval_path
from aigaffer.executed import NO_CHIP, Executed, Verdict
from aigaffer.recording import VERDICT_MODES
from aigaffer.scoring import (
    Actual,
    armband_points,
    autosub_points,
    eleven_after_subs,
    points_of,
)
from aigaffer.solver.lineup import Lineup, pick_lineup
from aigaffer.solver.optimizer import FORWARD, HIT_POINTS, MIDFIELDER

if TYPE_CHECKING:
    from aigaffer.config import Config
    from aigaffer.data.fpl_api import FplClient
    from aigaffer.store import Store

# The comparisons with a verdict of their own, in the page's order.
MEASURES = (
    "points",
    "transfers",
    "captain_premium",
    "captain_planner",
    "gaffer_planner",
    "eleven",
    "minutes_ninety",
    "minutes_model",
)

# Why a week has no number for a measure: the whole list, as the page words
# it. A reason is a fact about the stored records or a rule of the comparison.
# An API error is neither — it leaves the week unscored, to be asked for again.
REASONS = {
    "no_entry": "no team was entered",
    "no_verdict": "no report was saved before the deadline",
    "draft": "the bot drafted a squad of its own that week",
    "no_lineup": "the bench wasn't recorded yet",
    "no_planner": "the planner's own choice wasn't recorded",
    "no_projection": "the projections weren't saved",
    "no_price": "a price at the deadline isn't known",
    "free_hit_week": "a Free Hit isn't a transfer",
    "wildcard_week": "a Wildcard isn't a transfer",
    "one_sided_chip": "only one of the two changed the whole squad with a chip",
    "planner_team_unknown": "the planner's Free Hit team wasn't recorded",
    "recorded_moves_unknown": "the squad before the week's first move isn't known",
    "no_calls": "no minutes calls",
    "no_model_minutes": "the model's own minutes weren't recorded",
}

# The chips that field another fifteen: a week only one side plays one is not
# a comparison of the same squad, and neither costs a hit.
REBUILDS = (FREE_HIT, WILDCARD)


# A minutes call this far from the model's own number changed it; one nearer
# only agreed with it.
MOVED_MINUTES = 5.0


class Missing(Exception):
    """A measure this week cannot have, for one of :data:`REASONS`."""


@dataclass(frozen=True)
class WeekInputs:
    """One final gameweek, and what was stored about it beforehand.

    ``average`` is FPL's; ``entry`` the team as played. ``before`` is the
    fifteen that carried in from the week before, for records too old to say
    what they were solved from. ``actual`` is everyone's ``(minutes, points)``,
    ``games`` how many fixtures each player's club had. ``snapshot`` is the
    verdict's own run's and ``log`` the week's evaluation record, neither yet
    checked against the verdict. ``prices`` are the deadline's, for a week with
    no snapshot to read them from.
    """

    gw: int
    average: int
    entry: EntryWeek
    before: list[int] | None
    actual: Actual
    games: dict[int, int]
    positions: dict[int, int]
    verdict: Verdict | None
    snapshot: dict | None
    log: dict | None
    executed: Executed | None
    prices: dict[int, int]


# The parts of a scored week, besides what it says of the measures.
WEEK_KEYS = frozenset(
    ("net", "average", "advised", "differs", "moves", "chip", "eleven", "pool", "calls")
)


@dataclass(frozen=True)
class _Team:
    """A fifteen as it would have been fielded."""

    lineup: Lineup
    hits: int = 0

    @property
    def fifteen(self) -> list[int]:
        return [*self.lineup.xi, *self.lineup.bench]


def score_week(week: WeekInputs) -> dict:
    """``week`` scored: the record ``state/eval/scorecard.json`` keeps.

    ``diff`` has each measure's number — the bot's less the alternative's, so
    positive is good — and ``missing`` the reason for each it has none for. The
    rest is what the page says beside them. ``advised`` is what the advised team
    would have scored, chip and hits counted; ``differs`` is how the team
    fielded was not that one, None when it cannot be told.
    """
    net = week.entry.points - week.entry.event_transfers_cost
    scored = {
        "net": net,
        "average": week.average,
        "advised": None,
        "differs": None,
        "moves": None,
        "chip": None,
        "eleven": None,
        "pool": None,
        "calls": None,
        "diff": {"points": net - week.average},
        "missing": {},
    }
    if week.verdict is None:
        scored["missing"] = dict.fromkeys(MEASURES[1:], "no_verdict")
        return scored

    advice = _Advice(week)
    scored["differs"] = advice.differs()
    scored["advised"] = _known(advice.score)
    scored["moves"] = _known(lambda: len(advice.moves))
    scored["chip"] = _known(advice.chip_gain)
    scored["pool"] = advice.pool()
    scored["calls"] = calls = advice.calls()
    eleven = _known(advice.eleven)
    scored["eleven"] = eleven

    measures: dict[str, Callable[[], float]] = {
        "transfers": advice.transfers,
        "captain_premium": advice.captain_premium,
        "captain_planner": advice.captain_planner,
        "gaffer_planner": advice.gaffer_planner,
        "eleven": lambda: (lambda e: e["scored"] - e["projected"])(advice.eleven()),
        "minutes_ninety": lambda: _saved(calls, "n", "ninety", "miss", "no_calls"),
        "minutes_model": lambda: _saved(calls, "model_n", "model", "own", "no_model_minutes"),
    }
    for name, measure in measures.items():
        try:
            scored["diff"][name] = _tidy(measure())
        except Missing as reason:
            scored["missing"][name] = str(reason)
    return scored


class _Advice:
    """The verdict a week was played on, as the teams it can be compared with."""

    def __init__(self, week: WeekInputs) -> None:
        self.week = week
        self.record = record = week.verdict.decision
        self.chip = record.get("chip") or NO_CHIP
        self.captain, self.vice = record["captain"], record["vice"]
        self.draft = bool(record.get("initial_draft"))
        self.snapshot = week.snapshot if self._same_run(week.snapshot) else None
        self.log = week.log if self._same_log(week.log) else None

    # --- which records belong to it ---

    def _same_run(self, snapshot: dict | None) -> bool:
        """Is ``snapshot`` of this very decision? A rerun overwrites the file
        and adds a record, so the two can part company."""
        if snapshot is None:
            return False
        plan = snapshot["plans"].get(snapshot["chosen"]) or {}
        return (
            snapshot["captain"] == self.captain
            and (snapshot["decision"].get("chip") or NO_CHIP) == self.chip
            and plan.get("in") == self.record["transfers_in"]
            and plan.get("out") == self.record["transfers_out"]
        )

    def _same_log(self, log: dict | None) -> bool:
        """Is ``log`` of this decision, from a run that ended before the
        deadline? One still going when it passed may hold what was read after."""
        if log is None:
            return False
        ended = datetime.fromisoformat(log["ts"]) + timedelta(seconds=log["health"]["run_seconds"])
        decided = log["decided"]
        return (
            ended <= datetime.fromisoformat(log["deadline_at"])
            and decided["captain"] == self.captain
            and decided["vice"] == self.vice
            and (decided["chip"] or NO_CHIP) == self.chip
            and decided["in"] == self.record["transfers_in"]
            and decided["out"] == self.record["transfers_out"]
        )

    # --- the squads ---

    @property
    def solved_from(self) -> list[int]:
        """The fifteen the run worked from, any recorded moves already in it."""
        squad = self.record.get("squad_before") or self.week.before
        if squad is None:
            raise Missing("no_lineup")
        return squad

    @property
    def base(self) -> set[int]:
        """The fifteen before the week's first move, recorded ones included."""
        if not self.record.get("executed_from"):
            return set(self.solved_from)
        row = self.week.executed
        if row is None:
            raise Missing("recorded_moves_unknown")
        return set(row.squad_after) - set(row.transfers_in) | set(row.transfers_out)

    @property
    def fifteen(self) -> set[int]:
        """The team the verdict meant for the week."""
        if self.chip == FREE_HIT and self.record.get("freehit_squad"):
            return set(self.record["freehit_squad"])
        if self.draft:
            return set(self.record["transfers_in"])
        return self._after(self.record["transfers_in"], self.record["transfers_out"])

    def _after(self, came: list[int], went: list[int]) -> set[int]:
        return set(self.solved_from) - set(went) | set(came)

    @property
    def moves(self) -> set[int]:
        """Everyone signed this week, recorded moves and the verdict's. None on
        a week whose fifteen is another team altogether."""
        if self.draft or self.chip == FREE_HIT:
            return set()
        return self.fifteen - self.base

    @property
    def hits(self) -> int:
        """Every hit of the week, as a count: the verdict's own, and those of
        the moves already recorded when it was made."""
        if self.chip in REBUILDS or self.draft:
            return 0
        own = self.record.get("hits") or 0
        if not self.record.get("executed_from"):
            return own
        recorded = len(set(self.solved_from) - self.base)
        return own + max(0, recorded - self.week.executed.ft_before)

    @property
    def team(self) -> _Team:
        bench = self.record.get("bench")
        if not bench:
            raise Missing("no_lineup")
        hits = self.hits
        return _Team(_lineup(self.fifteen, bench, self.captain, self.vice), hits)

    # --- what they score ---

    def _score(self, team: _Team) -> int:
        """Automatic substitutions, armband and hits; no chip."""
        points = autosub_points(team.lineup, self.week.positions, self.week.actual)
        return points - HIT_POINTS * team.hits

    def score(self) -> int:
        """What the advised team would have scored, its chip counted."""
        gain = self.chip_gain() if self.chip in (BENCH_BOOST, TRIPLE_CAPTAIN) else None
        return self._score(self.team) + (gain["gain"] if gain else 0)

    def chip_gain(self) -> dict | None:
        """The chip the verdict played and what it added this week, or None for
        no chip. No figure for a wildcard: one week cannot judge it."""
        if self.chip == NO_CHIP:
            return None
        gain = None
        try:
            actual = self.week.actual
            if self.chip == BENCH_BOOST:
                # All fifteen count, where without it the substitutes would
                # have come on for whoever missed.
                team = self.team
                without = eleven_after_subs(team.lineup, self.week.positions, actual)
                gain = points_of(team.fifteen, actual) - points_of(without, actual)
            elif self.chip == TRIPLE_CAPTAIN:
                gain = armband_points(self.captain, self.vice, actual)
            elif self.chip == FREE_HIT:
                gain = self._score(self.team) - self._score(self._holding())
        except Missing:
            pass
        return {"name": self.chip, "gain": gain}

    def _holding(self) -> _Team:
        """The squad before any move, fielded on the run's own projections, with
        the week's armband: the captain, or the vice, if he is in that eleven.
        The armband is another decision, with a row of its own."""
        xp = self._xp()
        base = sorted(self.base)
        if any(pid not in xp for pid in base):
            raise Missing("no_projection")
        lineup = pick_lineup(base, self.week.positions, xp)
        wearers = [
            pid
            for pid in dict.fromkeys([self.captain, self.vice, lineup.captain, lineup.vice])
            if pid in lineup.xi
        ]
        return _Team(
            Lineup(xi=lineup.xi, captain=wearers[0], vice=wearers[1], bench=lineup.bench)
        )

    def _xp(self) -> dict[int, float]:
        if self.snapshot is None:
            raise Missing("no_projection")
        return {
            pid: row["x"].get(self.week.gw, 0.0) for pid, row in self.snapshot["players"].items()
        }

    # --- the measures ---

    def transfers(self) -> float:
        if self.draft:
            raise Missing("draft")
        if self.chip in REBUILDS:
            raise Missing("free_hit_week" if self.chip == FREE_HIT else "wildcard_week")
        self._xp()
        if not self.moves:
            return 0
        return self._score(self.team) - self._score(self._holding())

    def captain_premium(self) -> float:
        """Against the dearest midfielder or forward in the same team: the
        advised fifteen when the record has it, else the one fielded."""
        if self.draft:
            raise Missing("draft")
        attackers = self.attackers()
        rows = self.snapshot["players"] if self.snapshot is not None else {}
        prices = {
            pid: rows[pid]["pr"] if pid in rows else self.week.prices.get(pid) for pid in attackers
        }
        if not prices or None in prices.values():
            raise Missing("no_price")
        owned = (self.log or {}).get("fpl") or {}
        dearest = max(
            attackers,
            key=lambda pid: (prices[pid], (owned.get(str(pid)) or [0, 0])[1] or 0, -pid),
        )
        # With the same second choice behind him as the week's captain had.
        second = self.vice if self.vice != dearest else self.captain
        return self._armband(self.captain, self.vice) - self._armband(dearest, second)

    def attackers(self) -> list[int]:
        fifteen = (
            self.fifteen
            if self.record.get("squad_before")
            else {pick.element for pick in self.week.entry.picks}
        )
        return sorted(
            pid for pid in fifteen if self.week.positions.get(pid) in (MIDFIELDER, FORWARD)
        )

    def _armband(self, captain: int, vice: int) -> int:
        return armband_points(captain, vice, self.week.actual)

    def _planner(self) -> dict:
        """The planner's own answer, when it was for the same squad's week."""
        theirs = self.record.get("solver_actions")
        if not theirs:
            raise Missing("draft" if self.draft else "no_planner")
        chip = theirs.get("chip") or NO_CHIP
        if chip != self.chip and (chip in REBUILDS or self.chip in REBUILDS):
            raise Missing("one_sided_chip")
        return theirs

    def captain_planner(self) -> float:
        theirs = self._planner()
        return self._armband(self.captain, self.vice) - self._armband(
            theirs["captain"], theirs["vice"]
        )

    def gaffer_planner(self) -> float:
        """The whole week against the planner's, chips out of both: a chip
        saved is still in hand, and would read here as a loss."""
        theirs = self._planner()
        mine = self.team
        bench = self.record.get("solver_bench")
        if not bench:
            raise Missing("no_lineup")
        if self.chip == FREE_HIT:
            planned = self._planned_free_hit(theirs, bench)
        else:
            swaps = theirs["transfers"]
            fifteen = self._after([came for _, came in swaps], [went for went, _ in swaps])
            hits = (
                0
                if self.chip == WILDCARD
                else max(0, len(swaps) - (self.record.get("free_transfers") or 0))
            )
            # The recorded moves' hits are the same on both sides.
            hits += self.hits - (self.record.get("hits") or 0) if self.chip != WILDCARD else 0
            planned = _Team(_lineup(fifteen, bench, theirs["captain"], theirs["vice"]), hits)
        return self._score(mine) - self._score(planned)

    def _planned_free_hit(self, theirs: dict, bench: list[int]) -> _Team:
        """The planner's temporary team: in the evaluation record since there
        has been one, and before that known only when it is plainly the same."""
        kept = (self.log or {}).get("planner") or {}
        if kept.get("fh"):
            return _Team(_lineup(kept["fh"], kept["bench"], kept["captain"], kept["vice"]))
        same = (theirs["captain"], theirs["vice"], bench) == (
            self.captain, self.vice, self.record.get("bench"),
        )
        if not same:
            raise Missing("planner_team_unknown")
        return self.team

    def eleven(self) -> dict:
        """The advised eleven, projected and scored, no armband. ``scored`` is
        the men the projection was of; ``subs`` has the bench come on."""
        xp, lineup = self._xp(), self.team.lineup
        if any(pid not in xp for pid in lineup.xi):
            raise Missing("no_projection")
        actual = self.week.actual
        return {
            "projected": round(sum(xp[pid] for pid in lineup.xi), 2),
            "scored": points_of(lineup.xi, actual),
            "subs": points_of(eleven_after_subs(lineup, self.week.positions, actual), actual),
        }

    def pool(self) -> dict | None:
        """Everyone the run projected, against what he did: how far off on
        average, and how well the order held — among all of them, and among
        those who played, since much of the first is who would not."""
        if self.snapshot is None:
            return None
        xp, actual = self._xp(), self.week.actual
        scored = {pid: actual.get(pid, (0, 0)) for pid in xp}
        played = [pid for pid in xp if scored[pid][0] > 0]

        def order(value: dict[int, float], pids: list[int]) -> float:
            return round(spearman([value[p] for p in pids], [scored[p][1] for p in pids]), 3)

        fpl = None
        forecasts = {
            int(pid): pair[0]
            for pid, pair in ((self.log or {}).get("fpl") or {}).items()
            if pair[0] is not None and int(pid) in xp and self.week.games.get(int(pid)) == 1
        }
        if forecasts:
            pids = list(forecasts)
            fpl = {"n": len(pids), "order": order(forecasts, pids), "ours": order(xp, pids)}
        return {
            "n": len(xp),
            "bias": round(mean(scored[p][1] - xp[p] for p in xp), 2),
            "order": order(xp, list(xp)),
            "order_played": order(xp, played),
            "fpl": fpl,
        }

    def calls(self) -> dict | None:
        """The minutes calls the decision was costed on: what they missed by in
        all, beside calling everyone at ninety and, where it was kept, the
        model. One match only: a call is for a match, and a week of two or of
        none does not test it. ``split`` has those with the model's minutes in
        two, the calls that moved its number and the ones that agreed with it,
        and each side's misses squared beside the misses."""
        called: dict[int, float] = {}
        for entry in self.record.get("adjustments") or []:
            called[entry["player_id"]] = float(entry["expected_minutes"])
        called = {pid: m for pid, m in called.items() if self.week.games.get(pid) == 1}
        if not called:
            return None
        minutes = {pid: self.week.actual.get(pid, (0, 0))[0] for pid in called}
        kept = self.record.get("model_minutes") or {}
        model = {pid: kept[str(pid)] for pid in called if kept.get(str(pid)) is not None}

        def missed(guess: dict[int, float]) -> float:
            return round(sum(abs(guess[pid] - minutes[pid]) for pid in guess), 1)

        def squared(guess: dict[int, float]) -> float:
            return round(sum((guess[pid] - minutes[pid]) ** 2 for pid in guess), 1)

        def half(pids: set[int]) -> dict:
            own, theirs = ({pid: guess[pid] for pid in pids} for guess in (called, model))
            return {
                "n": len(pids),
                "own": missed(own),
                "model": missed(theirs),
                "own_sq": squared(own),
                "model_sq": squared(theirs),
            }

        moved = {pid for pid in model if abs(called[pid] - model[pid]) >= MOVED_MINUTES}
        split = {"moved": half(moved), "agreed": half(set(model) - moved)}
        return {
            "n": len(called),
            "miss": missed(called),
            "ninety": missed(dict.fromkeys(called, 90.0)),
            "model_n": len(model),
            "model": missed(model),
            "own": missed({pid: called[pid] for pid in model}),
            **({"split": split} if model else {}),
        }

    def differs(self) -> list[str] | None:
        """How the team fielded was not the one advised: ``squad``; ``eleven``,
        the same squad; ``bench``, the same eleven with the substitutes in
        another order; ``captain``, or only the ``vice``. None when the record
        cannot say."""
        try:
            fifteen = self.fifteen
        except Missing:
            return None
        entry = self.week.entry
        fielded = {pick.element for pick in entry.picks}
        found = []
        if fielded != fifteen:
            found.append("squad")
        elif self.record.get("bench"):
            bench = _benched(entry)
            if set(bench) != set(self.record["bench"]):
                found.append("eleven")
            elif bench != self.record["bench"]:
                found.append("bench")
        if next((p.element for p in entry.picks if p.is_captain), None) != self.captain:
            found.append("captain")
        elif next((p.element for p in entry.picks if p.is_vice_captain), None) != self.vice:
            found.append("vice")
        return found


def _benched(entry: EntryWeek) -> list[int]:
    """The substitutes as they were entered, in order. The API serves a finished
    week with its substitutions made, each man in the other's place."""
    swapped = {went: came for came, went in entry.automatic_subs}
    return [
        swapped.get(pick.element, pick.element)
        for pick in sorted(entry.picks, key=lambda pick: pick.position)
        if pick.position > 11
    ]


def fielded_points(entry: EntryWeek, positions: dict[int, int], actual: Actual) -> int:
    """The team as entered, scored by the rules everything here is scored by,
    its chip counted and its hits not: FPL's own total, or ``actual`` is not
    what the week's players did."""
    bench = _benched(entry)
    fifteen = [pick.element for pick in entry.picks]
    captain = next(pick.element for pick in entry.picks if pick.is_captain)
    vice = next(pick.element for pick in entry.picks if pick.is_vice_captain)
    armband = armband_points(captain, vice, actual)
    if entry.active_chip == CHIP_API_NAMES[BENCH_BOOST]:
        return points_of(fifteen, actual) + armband
    lineup = Lineup(xi=sorted(set(fifteen) - set(bench)), captain=captain, vice=vice, bench=bench)
    points = autosub_points(lineup, positions, actual)
    return points + (armband if entry.active_chip == CHIP_API_NAMES[TRIPLE_CAPTAIN] else 0)


def _lineup(fifteen: set[int] | list[int], bench: list[int], captain: int, vice: int) -> Lineup:
    xi = sorted(set(fifteen) - set(bench))
    if len(xi) != 11 or len(bench) != 4:
        raise Missing("no_lineup")
    return Lineup(xi=xi, captain=captain, vice=vice, bench=list(bench))


def _known(work: Callable):
    try:
        return work()
    except Missing:
        return None


def _saved(calls: dict | None, count: str, other: str, own: str, reason: str) -> float:
    """Minutes a call nearer than the alternative, on average."""
    if not calls:
        raise Missing("no_calls")
    if not calls[count]:
        raise Missing(reason)
    return (calls[other] - calls[own]) / calls[count]


def _tidy(value: float) -> float:
    """A number as it is stored: the same bytes wherever it was worked out."""
    return round(value, 2) if isinstance(value, float) else value


# --- what the weeks add up to -------------------------------------------------

# Fewer weeks than this say nothing, whatever they say.
MIN_WEEKS = 8

BETTER, WORSE = "Better", "Worse"
LEANING_BETTER, LEANING_WORSE = "Leaning better", "Leaning worse"
NO_DIFFERENCE = "No clear difference"
TOO_EARLY = "Too early"

# Student's t, two-sided, for 1, 2, 3… degrees of freedom: a season has at
# most thirty-eight weeks, so at most thirty-seven.
T_99 = (
    63.657, 9.925, 5.841, 4.604, 4.032, 3.707, 3.499, 3.355, 3.250, 3.169,
    3.106, 3.055, 3.012, 2.977, 2.947, 2.921, 2.898, 2.878, 2.861, 2.845,
    2.831, 2.819, 2.807, 2.797, 2.787, 2.779, 2.771, 2.763, 2.756, 2.750,
    2.744, 2.738, 2.733, 2.728, 2.724, 2.719, 2.715,
)
T_95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    2.040, 2.037, 2.035, 2.032, 2.030, 2.028, 2.026,
)


@dataclass(frozen=True)
class Standing:
    """A measure over the weeks it has: ``differed`` of them not zero, the
    ``mean`` a week, and the 99% range round it (None for a single week)."""

    weeks: int
    differed: int
    total: float
    mean: float
    low: float | None
    high: float | None
    verdict: str


def standing(values: list[float]) -> Standing | None:
    """What ``values``, one a gameweek, say so far; None for none.

    Looked at afresh every week, a range that would be wrong one time in twenty
    is wrong far more often than that by the season's end. So a difference is
    called only when the 99% range leaves zero out; one that only the 95% range
    does is leaning, and is said to be no more.
    """
    if not values:
        return None
    n, average = len(values), mean(values)
    if n == 1:
        return Standing(1, int(values[0] != 0), values[0], average, None, None, TOO_EARLY)
    error = stdev(values) / sqrt(n)
    freedom = min(n - 1, len(T_99)) - 1
    wide, narrow = T_99[freedom] * error, T_95[freedom] * error
    if n < MIN_WEEKS:
        verdict = TOO_EARLY
    elif abs(average) > wide:
        verdict = BETTER if average > 0 else WORSE
    elif abs(average) > narrow:
        verdict = LEANING_BETTER if average > 0 else LEANING_WORSE
    else:
        verdict = NO_DIFFERENCE
    return Standing(
        weeks=n,
        differed=sum(value != 0 for value in values),
        total=sum(values),
        mean=average,
        low=average - wide,
        high=average + wide,
        verdict=verdict,
    )


# --- the file -----------------------------------------------------------------

BOOK = "scorecard.json"
# How often each week has failed, kept beside it and never committed: what a
# scheduler had trouble fetching is its own affair, and two of them committing
# different counts would be a conflict over nothing. The committed file says
# only which weeks are scored, so the same weeks are the same bytes.
TRIES = "scorecard-tries.json"
# A new version builds the whole file again from the stored records. It is for a
# change to what is already in a week. Something added to a week keeps the
# version, and is filled in where it can be (:func:`_with_split`).
VERSION = 1
# The file's path in the repository, for the other scheduler's copy of it.
BOOK_IN_REPO = f"state/{EVAL_DIR}/{BOOK}"


def read_book(path: Path) -> dict:
    """The weeks scored so far. A file that is not there, cannot be read or is
    another version's is an empty one: every week in it can be scored again."""
    empty = {"v": VERSION, "weeks": {}}
    try:
        book = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty
    if not isinstance(book, dict) or book.get("v") != VERSION:
        return empty
    weeks = book.get("weeks")
    if not isinstance(weeks, dict):
        return empty
    return {
        "v": VERSION,
        "weeks": {gw: week for gw, week in weeks.items() if gw.isdigit() and _whole(week)},
    }


def _whole(week: object) -> bool:
    """Has ``week`` every part the page reads? One that has not is scored again."""
    if not isinstance(week, dict):
        return False
    diff, missing = week.get("diff"), week.get("missing")
    if not isinstance(diff, dict) or not isinstance(missing, dict):
        return False
    return not diff or ("points" in diff and WEEK_KEYS <= week.keys())


def read_tries(path: Path) -> dict[str, int]:
    """How often each week has failed here; none, when that cannot be read."""
    try:
        tries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(tries, dict):
        return {}
    return {gw: n for gw, n in tries.items() if gw.isdigit() and isinstance(n, int)}


def _book_text(book: dict) -> str:
    """A week a line, in order, so that a new week is one line of a diff."""

    weeks = book["weeks"]
    lines = [
        f"{json.dumps(gw)}: {json.dumps(weeks[gw], allow_nan=False)}"
        for gw in sorted(weeks, key=int)
    ]
    return f'{{"v": {book["v"]}, "weeks": {{\n' + ",\n".join(lines) + "\n}}\n"


def write_if_changed(path: Path, text: str) -> None:
    """``path`` holding ``text``: left alone when it does already, and never
    seen half-written."""
    body = text.encode("utf-8")
    if path.exists() and path.read_bytes() == body:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(body)
    os.replace(temporary, path)


# --- the tick -----------------------------------------------------------------

# The whole tick's time for requests. The state lock is held meanwhile, and the
# next report must never wait for a scorecard.
BUDGET_SECONDS = 60.0
# And for asking the peer a second time, which a slow API must not use up.
CHECK_SECONDS = 15.0
# After this many failures a week waits until another has been scored, then has
# as many again: a broken week is not asked about every hour for ever.
MAX_TRIES = 6

STOPPED = "scorecard: stopped before GW{gw} was scored ({reason})"
UNSCORED = "scorecard: GW{gw} could not be scored ({reason})"
SKIPPED = "scorecard: skipped ({reason})"
NOT_DRAWN = "scorecard: the page was not drawn ({reason})"
PEER_AHEAD = "scorecard: the peer scheduler has scored since — standing down"


class TimeUp(Exception):
    """The tick's time for requests has run out."""


class Unusable(Exception):
    """The API answered, and the answer cannot be right."""


class _Budget:
    """Requests, and one allowance of time for all of them.

    A request's own timeout is not enough: it is per read, so a server that
    dribbles is never late, and each is tried three times. So each is made in a
    thread that can be left behind. The thread is a daemon and only reads.
    """

    def __init__(self, seconds: float) -> None:
        self._ends = time.monotonic() + seconds

    def ask(self, question: Callable, *args):
        answer: dict = {}

        def work() -> None:
            try:
                answer["value"] = question(*args)
            except BaseException as error:  # handed to the tick, below
                answer["error"] = error

        left = self._ends - time.monotonic()
        if left <= 0:
            raise TimeUp
        thread = threading.Thread(target=work, name="scorecard", daemon=True)
        thread.start()
        thread.join(left)
        if "error" in answer:
            raise answer["error"]
        if "value" not in answer:
            raise TimeUp
        return answer["value"]


def scorecard_tick(
    cfg: "Config",
    client: "FplClient",
    store: "Store",
    *,
    behind: Callable[[], bool] | None = None,
    seconds: float = BUDGET_SECONDS,
) -> None:
    """The schedule's scorecard: score what is final, draw the page, and never
    raise.

    ``client``'s bootstrap is the tick's own, already fetched; with no week due
    nothing else is asked. ``behind`` says whether the peer scheduler has moved
    the file on since this checkout was made, when writing here would only make
    a conflict of it: asked before the scoring, to save it, and again before the
    writing, because the scoring can take a minute. A tick that scores nothing
    changes nothing that is committed. Errors are printed by type: a message can carry a URL,
    and a URL the team.
    """
    try:
        budget = _Budget(seconds)
        bootstrap = budget.ask(client.bootstrap)
        path = cfg.state_dir / EVAL_DIR / BOOK
        tries_path = path.with_name(TRIES)
        book, tries = read_book(path), read_tries(tries_path)
        if _next_due(book, tries, _finals(bootstrap), set()) is not None:
            if behind is not None and budget.ask(behind):
                print(PEER_AHEAD)
                return
            before = dict(tries)
            if _score_due(_Records(cfg, client, store, bootstrap, budget), book, tries):
                if behind is not None and _Budget(CHECK_SECONDS).ask(behind):
                    print(PEER_AHEAD)
                    return
                write_if_changed(path, _book_text(book))
            if tries != before:
                write_if_changed(tries_path, json.dumps(tries, sort_keys=True) + "\n")
    except Exception as error:  # the scorecard is a luxury; the tick is not
        print(SKIPPED.format(reason=type(error).__name__))
        return
    try:
        # Here, because the page is drawn from this module's sums.
        from aigaffer import scorecard_page

        if book["weeks"]:
            scorecard_page.publish(cfg.state_dir, book)
    except Exception as error:
        print(NOT_DRAWN.format(reason=type(error).__name__))


def _finals(bootstrap: Bootstrap) -> list[int]:
    """The gameweeks whose points have stopped moving."""
    return [event.id for event in bootstrap.events if event.finished and event.data_checked]


def _wants_scoring(week: dict | None) -> bool:
    """Not scored yet, or scored with the model's minutes by code from before
    the calls were split. Such a week stays as it is until it is scored again."""
    if week is None:
        return True
    calls = week.get("calls")
    return bool(calls and calls.get("model_n") and "split" not in calls)


def _with_split(week: dict, again: dict) -> dict:
    """``week`` as it stands, with the split from scoring it ``again`` and not
    one other thing. None when that scoring was not of the same calls, which
    settles it: such a week is not asked for a third time."""
    calls = week["calls"]
    split = (again.get("calls") or {}).get("split")
    if split is not None:
        for total, part in (("model_n", "n"), ("own", "own"), ("model", "model")):
            if round(sum(half[part] for half in split.values()), 1) != calls[total]:
                split = None
                break
    return {**week, "calls": {**calls, "split": split}}


def _next_due(
    book: dict, tries: dict[str, int], finals: list[int], seen: set[int]
) -> int | None:
    """The week to score next: one that has failed least, the newest of those."""
    due = [
        gw
        for gw in finals
        if _wants_scoring(book["weeks"].get(str(gw)))
        and gw not in seen
        and tries.get(str(gw), 0) < MAX_TRIES
    ]
    return min(due, key=lambda gw: (tries.get(str(gw), 0), -gw), default=None)


def _score_due(records: "_Records", book: dict, tries: dict[str, int]) -> int:
    """Every week due, into ``book``, until one cannot be had from the API; the
    failures into ``tries``. How many were scored."""
    try:
        records.open()
    except Exception as error:
        print(SKIPPED.format(reason=type(error).__name__))
        return 0
    finals, seen, scored = _finals(records.bootstrap), set(), 0
    # Final, and not in the team's own history yet: a moment to wait.
    seen.update(gw for gw in finals if gw > records.last_entered)
    while (gw := _next_due(book, tries, finals, seen)) is not None:
        seen.add(gw)
        key = str(gw)
        try:
            answers = records.ask(gw)
        except Exception as error:
            # Time used up by the weeks before it is not a fault of this one's.
            if not (isinstance(error, TimeUp) and scored):
                tries[key] = tries.get(key, 0) + 1
            print(STOPPED.format(gw=gw, reason=type(error).__name__))
            return scored
        try:
            week = score_week(answers) if answers else _not_entered()
            before = book["weeks"].get(key)
            book["weeks"][key] = week if before is None else _with_split(before, week)
        except Exception as error:
            tries[key] = tries.get(key, 0) + 1
            print(UNSCORED.format(gw=gw, reason=type(error).__name__))
            continue
        scored += 1
        for other in [w for w, n in tries.items() if w == key or n >= MAX_TRIES]:
            del tries[other]
    return scored


def _not_entered() -> dict:
    """A week before there was a team: no numbers, and nothing to ask for."""
    return {"diff": {}, "missing": dict.fromkeys(MEASURES, "no_entry")}


class _Records:
    """What the weeks are scored from: the API within ``budget``, and the store."""

    def __init__(
        self, cfg: "Config", client: "FplClient", store: "Store", bootstrap: Bootstrap, budget: _Budget
    ) -> None:
        self.cfg, self.client, self.store = cfg, client, store
        self.bootstrap, self.budget = bootstrap, budget
        self.positions = {player.id: player.element_type for player in bootstrap.elements}
        self.events = {event.id: event for event in bootstrap.events}
        self.entered: set[int] = set()
        self.fixtures: list[Fixture] = []
        self._entries: dict[int, EntryWeek] = {}

    def open(self) -> None:
        """The two answers every week shares."""
        history = self.budget.ask(self.client.season_history, self.cfg.team_id)
        self.entered = {row.event for row in history}
        self.fixtures = self.budget.ask(self.client.fixtures)
        if not self.fixtures:
            raise Unusable

    @property
    def last_entered(self) -> int:
        return max(self.entered, default=0)

    def ask(self, gw: int) -> WeekInputs | None:
        """Everything ``gw`` is scored from; None when no team was entered. Any
        request that fails is raised, and so is an answer that cannot be right:
        a week is scored whole or not at all, and once."""
        if gw not in self.entered:
            return None
        event = self.events[gw]
        verdict = self.store.latest_verdict(gw, VERDICT_MODES, at_or_before=event.deadline_time)
        live = self.budget.ask(self.client.live, gw)
        entry = self._entry(gw)
        before = None
        if verdict is not None and not verdict.decision.get("squad_before"):
            before = self._carried_in(gw)
        matches = Counter(
            team
            for fixture in self.fixtures
            if fixture.event == gw
            for team in (fixture.team_h, fixture.team_a)
        )
        if not matches:
            raise Unusable
        actual = {pid: (stats.minutes, stats.total_points) for pid, stats in live.items()}
        # The one sum that can be checked: the team's points are FPL's to say.
        if fielded_points(entry, self.positions, actual) != entry.points:
            raise Unusable
        week = WeekInputs(
            gw=gw,
            average=event.average_entry_score,
            entry=entry,
            before=before,
            actual=actual,
            games={player.id: matches[player.team] for player in self.bootstrap.elements},
            positions=self.positions,
            verdict=verdict,
            snapshot=self._snapshot(gw, verdict),
            log=self._log(gw),
            executed=self.store.executed(gw),
            prices={},
        )
        return replace(week, prices=self._prices(week))

    def _entry(self, gw: int) -> EntryWeek:
        if gw not in self._entries:
            self._entries[gw] = self.budget.ask(self.client.entry_week, self.cfg.team_id, gw)
        return self._entries[gw]

    def _carried_in(self, gw: int) -> list[int] | None:
        """The fifteen ``gw`` began with: the last week's, or the one before a
        free hit's, whose team went back."""
        for before in sorted((w for w in self.entered if w < gw), reverse=True):
            entry = self._entry(before)
            if entry.active_chip != CHIP_API_NAMES[FREE_HIT]:
                return sorted(pick.element for pick in entry.picks)
        return None

    def _snapshot(self, gw: int, verdict: Verdict | None) -> dict | None:
        if verdict is None:
            return None
        return _sound(
            lambda: load_snapshot(self.cfg.state_dir, gw, verdict.mode),
            lambda snapshot: (
                snapshot["captain"],
                snapshot["vice"],
                snapshot["decision"].get("chip"),
                snapshot["plans"].get(snapshot["chosen"]),
                [(row["x"].get(gw, 0.0) + 0.0, row["pr"] + 0) for row in snapshot["players"].values()],
            ),
        )

    def _log(self, gw: int) -> dict | None:
        return _sound(
            lambda: json.loads(eval_path(self.cfg.state_dir, gw).read_text(encoding="utf-8")),
            lambda log: (
                datetime.fromisoformat(log["ts"]) - datetime.fromisoformat(log["deadline_at"]),
                log["health"]["run_seconds"] + 0,
                [log["decided"][key] for key in ("in", "out", "chip", "captain", "vice")],
                [(int(pid), forecast, owned) for pid, (forecast, owned) in log["fpl"].items()],
                log["planner"].get("fh"),
            ),
        )

    def _prices(self, week: WeekInputs) -> dict[int, int]:
        """The attackers' prices that week, from their own histories, when no
        snapshot has them: a request a man, so only for the old weeks."""
        if week.verdict is None:
            return {}
        advice = _Advice(week)
        if advice.draft or advice.snapshot is not None:
            return {}
        prices = {}
        for pid in _known(advice.attackers) or []:
            rows = self.budget.ask(self.client.element_history, pid)
            if not rows:  # everyone who was in a team has a season to show
                raise Unusable
            known = [r for r in rows if r.round <= week.gw and r.value is not None]
            if known:
                prices[pid] = max(known, key=lambda row: row.round).value
        return prices


def _sound(load: Callable, read: Callable) -> dict | None:
    """What ``load`` finds, if ``read`` can get out of it all that is used here.
    These are records a run left behind as a courtesy: one that is missing,
    damaged or of another shape is none at all, and must not cost the week."""
    try:
        found = load()
        read(found)
    except Exception:
        return None
    return found
