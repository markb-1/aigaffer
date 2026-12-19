"""Whether the T-3h reminder shouts: the size of the gap, and the real news.

The reminder used to shout on any difference between the solver's day-old
answer and its fresh one. Near-tied plans swap places on a breath of news, or
on a solve that stopped at its time limit, so it cried wolf: GW16's Wildcard
against a Triple Captain was worth +0.03 on the day's numbers and still opened
with a warning. This module decides instead, in three steps.

**The news.** For every man the operative plan fields, benches, buys or sells,
his FPL status and chance of playing at the deadline run (read off that run's
snapshot) against now (:func:`news_items`). A status flag change, or a chance
that moved by :data:`NEWS_CHANCE_STEP` or more, is a line. News never changes
the checklist. It is reported, and it unlocks a shout that the size test alone
would hold back (below).

**Whether it still fits.** Prices move overnight. The verdict's moves are added
up against today's bank, selling prices and the three-a-club rule
(:func:`afford`). Planned moves that no longer fit are always a shout: the
checklist cannot be entered as written.

**Whether it can still be played.** The window solver only considers men
whose FPL status is available, so a planned buy who has been flagged since
the deadline is off today's board and the plan cannot be re-scored with him
in it. A planned buy with a news line who is off the board is always a
shout (``news+blocked``): he is about to spend a transfer on a doubt.

**The size.** The stored plan's week-1 moves and chip are re-scored on today's
board, with weeks 2+ free. This is the same pinned window solve the full report
uses to re-plan around a decision already taken. The fresh solve's net beats
that re-score by ``gain``. :func:`size_up` shouts only when ``gain`` clears
the bar (:data:`MATERIAL_GAIN`, or :data:`CHIP_GAIN` when the fresh plan plays
a different chip) **and** either the solver's own stored answer, re-scored the
same way, trails by as much (the news moved the solver, not just the gaffer's
settled overrides) or a news line touches a man the plan buys, starts or
captains.

Each re-score that stops unproven sits below its optimum, so it can only
inflate ``gain``. An unproven re-score therefore never makes a shout on size
alone. It is retried once with a longer limit, and then needs the news arm.
An unproven fresh solve errs the other way, and the news lines are the net
under it. Nothing here raises into the reminder: a re-score that fails is
``unscored``, and the text stays calm.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from aigaffer.data.models import Player
from aigaffer.solver.lineup import FORWARD, MIDFIELDER, Lineup, pick_lineup

# The bars, in window-net points. 2.0 sits above every best-vs-runner-up gap
# the deadline shortlists showed in GW8-16 (0.11 to 1.81). A chip changes the
# whole road and asks more of the owner than a swap does, so a different chip
# must clear twice as much.
MATERIAL_GAIN = 2.0
CHIP_GAIN = 4.0
# A chance of playing that moved this far, either way, is news.
NEWS_CHANCE_STEP = 25
# At or under this chance, a starter or an armband gets the plan's own re-pick.
DOUBT_CHANCE = 50
# Statuses that mean he will not play: chance 0 when FPL gives no number.
OUT_STATUSES = frozenset("isun")

CAPTAIN, VICE, STARTER, BENCH, BUY, SALE = (
    "captain", "vice", "starter", "bench", "buy", "sale",
)
# The roles whose news unlocks a shout: men the plan buys, starts or captains.
PLAYING_ROLES = frozenset({CAPTAIN, VICE, STARTER, BUY})

# Triggers, as the decision record keeps them.
SAME, CALM, SIZE, NEWS_SIZE, UNAFFORDABLE, BLOCKED, UNSCORED = (
    "same", "calm", "size", "news+size", "unaffordable", "news+blocked", "unscored",
)

_PERCENT = re.compile(r"(\d{1,3})% chance")


def chance_of(status: str | None, news: str | None, given: int | None = None) -> int | None:
    """A chance of playing, in percent, or None when nothing says.

    ``given`` is FPL's own ``chance_of_playing_next_round`` when there is
    one. The deadline snapshot keeps only the status and the news text, and
    FPL writes the chance into the text ("Knock - 75% chance of playing"). With
    no number, an available man is 100 and an injured, suspended or
    unavailable one is 0. A doubt with no number is unknown.
    """
    if given is not None:
        return given
    match = _PERCENT.search(news or "")
    if match:
        return int(match.group(1))
    if status == "a":
        return 100
    if status in OUT_STATUSES:
        return 0
    return None


@dataclass(frozen=True)
class NewsItem:
    """One man's FPL news between the deadline run and now."""

    pid: int
    role: str
    then_status: str
    then_chance: int | None
    now_status: str
    now_chance: int | None
    news: str

    @property
    def doubtful(self) -> bool:
        """Out, or at :data:`DOUBT_CHANCE` or under: worth the re-pick line."""
        if self.now_status in OUT_STATUSES:
            return True
        return self.now_chance is not None and self.now_chance <= DOUBT_CHANCE


def roles(lineup: Lineup | None, buys: Iterable[int] = (), sales: Iterable[int] = ()) -> dict[int, str]:
    """Each man the plan touches and the one role the news line names him by.

    The armbands first, then the eleven, the bench, the buys still to make
    and the sales. A buy is also a starter or a bench man once he is in, and
    the line names what he will do this week.
    """
    found: dict[int, str] = {}
    for pid in sales:
        found[pid] = SALE
    for pid in buys:
        found[pid] = BUY
    if lineup is not None:
        for pid in lineup.bench:
            found[pid] = BENCH
        for pid in lineup.xi:
            found[pid] = STARTER
        found[lineup.vice] = VICE
        found[lineup.captain] = CAPTAIN
    return found


def news_items(
    roles_by_id: Mapping[int, str],
    then_rows: Mapping[int, dict] | None,
    players: Mapping[int, Player],
    *,
    arrivals: Mapping[int, str] | None = None,
) -> tuple[list[NewsItem], list[int]]:
    """The news lines' items, in the roles' order, and who could not be read.

    ``then_rows`` are the deadline snapshot's player rows (``st`` status,
    ``nw`` news). ``arrivals`` are the status flags of his signings when he
    entered them, which are newer than the snapshot for those men. A man with
    neither, or one the board no longer lists, is in the second list: unknown,
    not news.
    """
    items: list[NewsItem] = []
    missing: list[int] = []
    for pid, role in roles_by_id.items():
        player = players.get(pid)
        row = (then_rows or {}).get(pid)
        arrived = (arrivals or {}).get(pid)
        if player is None or (row is None and arrived is None):
            missing.append(pid)
            continue
        then_status = row["st"] if row is not None else arrived
        then_chance = chance_of(then_status, row["nw"] if row is not None else "")
        if arrived is not None and arrived != then_status:
            then_status, then_chance = arrived, chance_of(arrived, "")
        now_chance = chance_of(player.status, player.news, player.chance_of_playing_next_round)
        moved = (
            then_chance is not None
            and now_chance is not None
            and abs(now_chance - then_chance) >= NEWS_CHANCE_STEP
        )
        if then_status != player.status or moved:
            items.append(
                NewsItem(
                    pid=pid, role=role,
                    then_status=then_status, then_chance=then_chance,
                    now_status=player.status, now_chance=now_chance,
                    news=player.news or "",
                )
            )
    return items, sorted(missing)


@dataclass(frozen=True)
class Afford:
    """Planned moves that no longer fit: tenths of a pound short, and the
    clubs now over three."""

    short: int
    clubs: tuple[int, ...]

    def record(self) -> dict:
        return {"short": self.short, "clubs": list(self.clubs)}


def afford(
    squad: Iterable[int],
    bank: int,
    sells: Iterable[int],
    buys: Iterable[int],
    players: Mapping[int, Player],
    selling_prices: Mapping[int, int] | None,
) -> Afford | None:
    """None when the moves still fit today's prices and the club rule.

    Plain arithmetic, no solve: bank plus what each sale raises today, less
    what each buy costs today. A man the board no longer lists is a move that
    cannot be checked, and the check passes rather than shouting about a
    retired id. ``squad`` is the team the API serves now.
    """
    # Only the moves still to make: one he has already made in the app, with
    # no "Transfers made" text, is in the squad and the bank already.
    held = set(squad)
    sells = [pid for pid in sells if pid in held]
    buys = [pid for pid in buys if pid not in held]
    if not all(pid in players for pid in [*sells, *buys]):
        return None
    raised = sum((selling_prices or {}).get(pid, players[pid].now_cost) for pid in sells)
    money = bank + raised - sum(players[pid].now_cost for pid in buys)
    after = (set(squad) - set(sells)) | set(buys)
    counts = Counter(players[pid].team for pid in after if pid in players)
    clubs = tuple(sorted(club for club, count in counts.items() if count > 3))
    if money >= 0 and not clubs:
        return None
    return Afford(short=max(0, -money), clubs=clubs)


@dataclass(frozen=True)
class Rescore:
    """A stored plan's moves and chip, re-solved on today's board."""

    net: float
    proven: bool
    seconds: float


# A plan's week-1 decision, as the size test compares them: the signings, the
# sales and the chip.
Key = tuple[frozenset, frozenset, str]


def key_of(actions: Mapping | None) -> Key | None:
    """An actions dict's week-1 decision, or None for no dict."""
    if actions is None:
        return None
    pairs = actions.get("transfers") or []
    return (
        frozenset(bought for _, bought in pairs),
        frozenset(out for out, _ in pairs),
        actions.get("chip") or "none",
    )


@dataclass
class Gate:
    """What the size test found: whether to shout and the figures behind it."""

    trigger: str
    shout: bool
    bar: float
    gain: float | None = None
    moved: float | None = None
    up_to: bool = False
    fresh: float | None = None
    fresh_proven: bool | None = None
    verdict: Rescore | None = None
    solver: Rescore | None = None
    afford: Afford | None = None
    news: list[NewsItem] = field(default_factory=list)
    news_lines: list[str] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)
    # The window the nets are counted over, for the size line.
    events: list[int] = field(default_factory=list)
    # Planned buys whose price rose since the deadline run: (id, then, now).
    rises: list[tuple[int, int, int]] = field(default_factory=list)
    # Planned buys with news who are off today's board: the solver no longer
    # considers them, so the plan cannot be re-scored with them in it.
    blocked: list[int] = field(default_factory=list)

    def record(self) -> dict:
        """Small, for the reminder's decision record: what the bars get
        re-tuned from."""

        def rescored(found: Rescore | None) -> dict | None:
            if found is None:
                return None
            return {"net": round(found.net, 2), "proven": found.proven, "seconds": round(found.seconds, 1)}

        return {
            "trigger": self.trigger,
            "gain": None if self.gain is None else round(self.gain, 2),
            "moved": None if self.moved is None else round(self.moved, 2),
            "bar": self.bar,
            "fresh": None if self.fresh is None else round(self.fresh, 2),
            "fresh_proven": self.fresh_proven,
            "verdict": rescored(self.verdict),
            "solver": rescored(self.solver),
            "afford": None if self.afford is None else self.afford.record(),
            "blocked": list(self.blocked),
            "news": list(self.news_lines),
            "missing": list(self.missing),
        }


def bar_for(fresh_chip: str, verdict_chip: str) -> float:
    """:data:`CHIP_GAIN` when the fresh plan plays a different chip."""
    return CHIP_GAIN if fresh_chip != verdict_chip else MATERIAL_GAIN


def size_up(
    *,
    fresh: float,
    fresh_proven: bool | None,
    fresh_key: Key,
    verdict_key: Key,
    solver_key: Key | None,
    news_arm: bool,
    rescore: Callable[[Key, bool], Rescore | None],
    room: Callable[[], bool],
) -> Gate:
    """The size test, cheapest first.

    ``rescore(key, retry)`` re-solves a week-1 decision on today's board and
    returns None when it cannot (no board, a failure, an infeasible pin).
    ``retry`` asks for the longer limit. ``room()`` is the run's time budget.
    ``solver_key`` None means size alone may never shout (a legacy record
    with no solver answer, or the week after "Transfers made", whose solver
    side is his own entry). Then only ``news_arm`` can unlock a shout.

    The order keeps a calm week cheap. A fresh plan that matches the verdict
    needs no solve. The verdict is re-scored first. Only a gain that clears
    the bar pays for the retry and the solver's re-score.
    """
    bar = bar_for(fresh_key[2], verdict_key[2])
    gate = Gate(trigger=CALM, shout=False, bar=bar, fresh=fresh, fresh_proven=fresh_proven)
    if fresh_key == verdict_key:
        gate.trigger, gate.gain = SAME, 0.0
        return gate

    def measured(key: Key) -> Rescore | None:
        if not room():
            return None
        found = rescore(key, False)
        if found is not None and not found.proven and best(found) - found.net >= bar and room():
            again = rescore(key, True)
            if again is not None and (again.proven or again.net > found.net):
                found = again
        return found

    def best(*found: Rescore | None) -> float:
        return max([fresh, *(f.net for f in found if f is not None)])

    verdict = measured(verdict_key)
    gate.verdict = verdict
    if verdict is None:
        gate.trigger = UNSCORED
        return gate
    gate.gain = best(verdict) - verdict.net
    if gate.gain < bar:
        return gate

    solver: Rescore | None = None
    if solver_key is not None:
        if solver_key == verdict_key:
            solver = verdict
        elif solver_key == fresh_key:
            # The fresh answer is the solver's own day-old one: the news did
            # not move the solver at all, whatever the verdict's gap.
            solver = Rescore(net=fresh, proven=bool(fresh_proven), seconds=0.0)
        else:
            solver = measured(solver_key)
    gate.solver = solver
    gate.gain = best(verdict, solver) - verdict.net
    if solver is not None:
        gate.moved = best(verdict, solver) - solver.net
    size_arm = (
        verdict.proven
        and solver is not None
        and solver.proven
        and gate.moved is not None
        and gate.moved >= bar
    )
    if gate.gain >= bar and size_arm:
        gate.trigger, gate.shout = SIZE, True
    elif gate.gain >= bar and news_arm:
        gate.trigger, gate.shout = NEWS_SIZE, True
        gate.up_to = not verdict.proven
    elif gate.gain >= bar and (
        not verdict.proven
        or (solver_key is not None and (solver is None or not solver.proven))
    ):
        # Past the bar, but on a figure that could not be proven or measured:
        # calm, and the record says why.
        gate.trigger = UNSCORED
    return gate


def news_arm(items: Iterable[NewsItem]) -> bool:
    """A news line about a man the plan buys, starts or captains."""
    return any(item.role in PLAYING_ROLES for item in items)


# What a held starter's projection is lifted by in the re-pick, so that only
# a doubtful man's slot is open: far above any one week's points.
HELD = 1000.0


def repick_advice(
    items: Iterable[NewsItem],
    planned: Lineup | None,
    positions: Mapping[int, int],
    gw_xp: Mapping[int, float],
    attacking: Mapping[int, float] | None = None,
) -> list[tuple[int, list[int], tuple[int, int] | None]]:
    """For each doubtful starter or armband: the bench man who takes his slot,
    and the new armbands when his was one.

    The re-pick holds every other starter of the plan in place, so the only
    open slots are the doubtful men's and only the plan's own bench can fill
    them: the advice never re-argues the rest of the gaffer's eleven, which
    may differ from a model-minutes pick on his own settled calls. The
    armbands move only when the news man wore one. A doubtful captain hands
    it to his vice, and a new vice is the best fit attacker left. A doubtful
    vice is replaced and the captain stays. Returns
    ``(pid, replaced_by, armbands)`` entries in the news order.
    """
    if planned is None:
        return []
    doubts = [
        item for item in items
        if item.doubtful and item.role in (CAPTAIN, VICE, STARTER) and item.pid in planned.xi
    ]
    if not doubts:
        return []
    doubtful = {item.pid for item in doubts}
    fifteen = [*planned.xi, *planned.bench]
    held = {
        pid: gw_xp.get(pid, 0.0) + (HELD if pid in planned.xi and pid not in doubtful else 0.0)
        for pid in fifteen
    }
    xi = pick_lineup(fifteen, dict(positions), held).xi
    joined = [pid for pid in xi if pid not in planned.xi]
    replaced: dict[int, list[int]] = {}
    for pid in (item.pid for item in doubts if item.pid not in xi):
        same = [other for other in joined if positions[other] == positions[pid]]
        taken = (same or joined)[:1]
        replaced[pid] = taken
        joined = [other for other in joined if other not in taken]

    key = attacking if attacking else gw_xp

    def best(exclude: set[int]) -> int | None:
        fit = [pid for pid in xi if pid not in exclude and pid not in doubtful]
        attackers = [pid for pid in fit if positions[pid] in (MIDFIELDER, FORWARD)] or fit
        return min(attackers, key=lambda pid: (-key.get(pid, 0.0), pid)) if attackers else None

    captain, vice = planned.captain, planned.vice
    if captain in doubtful:
        captain = vice if vice not in doubtful else best(set())
    if vice in doubtful or vice == captain:
        vice = best({captain})
    armbands = None
    if (captain, vice) != (planned.captain, planned.vice) and None not in (captain, vice):
        armbands = (captain, vice)
    # The armband change rides the captain's line when he is hit, else the vice's.
    wearer = planned.captain if planned.captain in doubtful else planned.vice

    advice = []
    for item in doubts:
        bands = armbands if item.pid == wearer else None
        if replaced.get(item.pid) or bands:
            advice.append((item.pid, replaced.get(item.pid, []), bands))
    return advice
