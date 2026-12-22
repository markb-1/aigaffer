"""The biggest bets: what the decided plan loses without its main choices.

Once the week is final, its chip and up to three of its buys are each put to
one question: how much better is this plan than the best one without it? A buy
is answered by solving the same window again with him out of the pool and this
week's chip held as decided; a chip by the best plan that does not play it this
week. The gap is always the decided plan less that one, so a plan the gaffer
chose over the solver's is judged as he sent it.

* A buy is **close** when taking a tenth off his points, as the plan counts
  them, would wipe out the gap; a chip when the gap is inside its margin.
* A solve that stopped on its time limit can only have missed a better plan. On
  the plan without the bet that makes the gap a ceiling: close stays close, and
  anything else is **not settled**. On the decided plan it makes the gap too
  small, so his moves are priced again first, and if that is not proven either
  only a clear bet against a proven answer stands.
* A bet with no answer, or no time left to ask, is left out and recorded.

Nothing here can change the week: it is read after the decision, on copies of
its board, and the caller treats any failure as no section.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil, floor
from time import monotonic

from aigaffer.chips import BENCH_BOOST, TRIPLE_CAPTAIN, WILDCARD, held_for
from aigaffer.report.render import NO_CHIP, chip_label, plural
from aigaffer.solver.multiweek import _free_hit_prices
from aigaffer.solver.optimizer import Plan
from aigaffer.solver.plans import PRICED, WildcardNow, solve_window
from aigaffer.whatif import WHATIF_MARGIN

MAX_BUYS = 3
PHONE_LINES = 2
NAMES = 4
# How far a buy's points must fall short to count as a fair chance of error.
SHORTFALL = 0.10
# Bench Boost and Triple Captain are first guesses, not calibrated.
CHIP_MARGIN = {**WHATIF_MARGIN, BENCH_BOOST: 4.0, TRIPLE_CAPTAIN: 4.0}

# Seconds: one solve, all of them together, and when in the run they must end.
SOLVE_SECONDS = 90
TOTAL_SECONDS = 300
RUN_CUTOFF_SECONDS = 20 * 60
# Room for a solve's start and stop round its limit, and the least worth asking.
SOLVE_MARGIN = 15
LEAST_SECONDS = 30
FREE_HIT_SECONDS = 5

CLOSE, CLEAR, UNSETTLED = "close", "clear", "not settled"

HEADING = "## Biggest bets"
ALL_CLOSE = (
    "All of these are close calls. That says how fine the choices are, not that any"
    " player is a worry."
)
ONE_CLOSE = "This is a close call. That says how fine the choice is, not that anything is wrong with it."
NONE_SETTLED = (
    "There was not enough time to test this plan's biggest bets properly, so there is no"
    " verdict on them this time."
)
LATER_WEEKS = "Later weeks count for less in these numbers."
PANEL_DIFFERS = (
    "The Chip EV panel says {panel} because it was worked out before the gaffer"
    " changed any minutes."
)
OUT_OF_TIME = "The check ran out of time."

NO_TIME = "out of time"
NO_PLAN = "no plan without it"
NO_COUNT = "his points were not read"
NO_PRICE = "not priced on the final minutes"
ENTERED = "moves already entered"

_WEEKS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight")


@dataclass(frozen=True)
class Bet:
    """One bet and its answer. ``key`` is a player's id or a chip; ``gap`` the
    decided plan's objective (``decided``) less the best without it."""

    kind: str
    key: int | str
    label: str
    gap: float
    decided: float
    without: float
    proven: bool
    weeks: int
    seconds: float = 0.0
    counted: float | None = None
    margin: float | None = None
    later_week: int | None = None
    # Whether the chip can still be played after the window.
    keeps: bool = True
    keep: list[int] = field(default_factory=list)
    buy: list[int] = field(default_factory=list)
    other: dict | None = None
    # The Chip EV panel's figure, when only his minutes make it another number.
    panel: str | None = None

    @property
    def break_even(self) -> float | None:
        """The share of his counted points, as a percentage, that is the gap."""
        return 100 * self.gap / self.counted if self.counted else None

    def record(self) -> dict:
        return {
            "kind": self.kind, "id": self.key, "label": self.label, "proven": self.proven,
            "gap": round(self.gap, 2), "with": round(self.decided, 2),
            "without": round(self.without, 2),
            "counted": _rounded(self.counted), "break_even": _rounded(self.break_even),
            "margin": self.margin, "later_week": self.later_week, "other": self.other,
            "seconds": round(self.seconds, 1),
        }


@dataclass(frozen=True)
class Bets:
    """A run's bets, as the report, the phone and the record have them."""

    window: list[int]
    decided: float
    proven: bool = True
    repriced: bool = False
    seconds: float = 0.0
    bets: list[Bet] = field(default_factory=list)
    left_out: list[dict] = field(default_factory=list)

    def record(self) -> dict:
        return {
            "window": list(self.window), "decided": round(self.decided, 2), "proven": self.proven,
            "repriced": self.repriced, "seconds": round(self.seconds, 1),
            "bets": [bet.record() for bet in self.bets], "left_out": list(self.left_out),
        }

    def section(
        self, names: dict[int, str] | None = None, against: dict[int | str, str] | None = None
    ) -> str | None:
        """The report's section; None with no bet to show. ``against`` is the
        gaffer's line for each bet he wrote one for."""
        if not self.bets:
            return None
        if all(bet.label == UNSETTLED for bet in self.bets):
            return f"{HEADING}\n\n{NONE_SETTLED}"
        names, against = names or {}, against or {}
        lines = [HEADING, ""]
        if all(bet.label == CLOSE for bet in self.bets):
            lines += [ALL_CLOSE if len(self.bets) > 1 else ONE_CLOSE, ""]
        lines += [f"- {says(bet, names, against.get(bet.key))}" for bet in self.bets]
        return "\n".join([*lines, "", LATER_WEEKS])

    def phone(self, names: dict[int, str] | None = None) -> list[str]:
        """The close calls for the phone, one short line each."""
        close = [bet for bet in self.bets if bet.label == CLOSE]
        return [f"Close call: {_short(bet, names or {})}." for bet in close[:PHONE_LINES]]


# --- finding them ------------------------------------------------------------------


def find_bets(
    choice: Plan,
    board: dict,
    *,
    chip: str,
    priced_here: bool,
    wildcard: WildcardNow | None,
    entered: bool,
    end_by: float,
    panel: WildcardNow | None = None,
) -> Bets | None:
    """The decided plan's bets, or None when it makes none.

    ``board`` is the window on the final minutes (``Sweep.board``).
    ``priced_here`` says ``choice`` was solved on it. A plan from an earlier
    board, or one its solve never proved, is first priced again there, moves
    and chip pinned. ``wildcard`` is
    that board's wildcard row, and ``panel`` the first solve's when his minutes
    are what separates the two. ``entered`` is a chip the owner has already
    played, which is no longer a bet. ``end_by`` is the
    :func:`time.monotonic` time every solve must be over by.
    """
    playing = chip != NO_CHIP and not entered
    if not playing and not choice.transfers_in:
        return None
    started = monotonic()
    clock = _Clock(min(started + TOTAL_SECONDS, end_by))
    window = list(board["events"])
    left_out: list[dict] = []

    repriced = False
    if not priced_here or not choice.path.proven:
        again = _priced_again(choice, board, clock)
        if again is None and not priced_here:
            left_out.append({"kind": "plan", "id": None, "why": NO_PRICE})
            return Bets(
                window, choice.objective, proven=False, seconds=monotonic() - started,
                left_out=left_out,
            )
        if again is not None and (
            not priced_here or again.path.proven or again.objective > choice.objective
        ):
            choice, repriced = again, True

    counted = choice.path.counted
    ranked = sorted(
        choice.transfers_in,
        key=lambda pid: (-counted.get(pid, 0.0), -board["players"][pid].now_cost, pid),
    )
    asks: list[tuple[str, int | str, Callable[[], Bet | str]]] = []
    if playing:
        asks.append(("chip", chip, lambda: _chip_bet(choice, board, chip, wildcard, panel, clock)))
    asks += [
        ("buy", pid, lambda pid=pid: _buy_bet(choice, board, pid, clock))
        for pid in ranked[:MAX_BUYS]
    ]
    bets: list[Bet] = []
    for kind, key, ask in asks:
        try:
            answer = ask()
        except Exception as error:  # one bet, not the others
            answer = type(error).__name__
        if isinstance(answer, Bet):
            bets.append(answer)
        else:
            left_out.append({"kind": kind, "id": key, "why": answer})
    return Bets(
        window, choice.objective, proven=choice.path.proven, repriced=repriced,
        seconds=monotonic() - started, bets=bets, left_out=left_out,
    )


@dataclass(frozen=True)
class _Clock:
    """When the bets' solves must be over."""

    end: float

    def limit(self) -> int | None:
        """The seconds the next solve may take, or None for no more solves."""
        left = int(self.end - monotonic()) - SOLVE_MARGIN
        return min(SOLVE_SECONDS, left) if left >= LEAST_SECONDS else None


def _priced_again(choice: Plan, board: dict, clock: _Clock) -> Plan | None:
    """His moves and chip on the final board, or None without an answer that is
    his opening. Its path says whether it was proven."""
    limit = clock.limit()
    if limit is None:
        return None
    chip = choice.path.week1_chip
    try:
        answer = solve_window(
            board, pin_chip=(chip, True), time_limit=limit, label="bets: his plan",
            moves=(list(choice.transfers_in), list(choice.transfers_out)),
        )
    except Exception:
        return None
    if answer is None:
        return None
    plan, path = answer
    his = (sorted(choice.transfers_in), sorted(choice.transfers_out), chip)
    same = (sorted(plan.transfers_in), sorted(plan.transfers_out), path.week1_chip) == his
    return plan if same else None


def _chip_bet(
    choice: Plan, board: dict, chip: str, wildcard: WildcardNow | None,
    panel: WildcardNow | None, clock: _Clock,
) -> Bet | str:
    margin, seconds, other = CHIP_MARGIN[chip], 0.0, None
    # Playing one on top of moves already entered refunds their hits, which
    # this does not count. The run's own wildcard row is refused for it too.
    if chip == WILDCARD and board["lock"] is not None:
        return ENTERED
    window = board["events"]
    held = held_for(board["held_chips"], chip, window[0])
    if chip == WILDCARD and wildcard is not None and wildcard.off_objective is not None:
        without, proven, later = wildcard.off_objective, wildcard.off_proven, wildcard.later_week
    else:
        limit = clock.limit()
        if limit is None:
            return NO_TIME
        started = monotonic()
        answer = solve_window(board, pin_chip=(chip, False), time_limit=limit, label=f"bets: no {chip}")
        seconds = monotonic() - started
        if answer is None:
            return NO_PLAN
        plan, path = answer
        without, proven, other = plan.objective, path.proven, _moves(plan, board)
        later = next((move.event for move in path.moves if move.chip == chip), None)
    # Two of a kind can be held, one a half: the other one's week is not this
    # one waiting.
    if held is None or later is None or not held.allows(later):
        later = None
    gap = choice.objective - without
    return Bet(
        "chip", chip, _label(gap < margin, choice.path.proven, proven), gap, choice.objective, without, proven,
        len(board["events"]), seconds, margin=margin, later_week=later,
        keeps=held is not None and held.stop_event > window[-1], other=other,
        panel=_panel(gap, choice, wildcard, panel) if chip == WILDCARD else None,
    )


def _panel(gap: float, choice: Plan, final: WildcardNow | None, first: WildcardNow | None) -> str | None:
    """The panel's figure, when it prints differently and nothing but his
    minutes can be why: both rows proven, and his plan the final row's own."""
    if final is None or first is None or {final.status, first.status} != {PRICED}:
        return None
    if first.raw is None or abs(choice.objective - final.on_objective) > 1e-6:
        return None
    said = f"{first.raw:.1f}"
    return None if said == f"{gap:.1f}" else said


def _buy_bet(choice: Plan, board: dict, pid: int, clock: _Clock) -> Bet | str:
    counted = choice.path.counted.get(pid)
    if counted is None:
        return NO_COUNT
    started = monotonic()
    if clock.limit() is None:
        return NO_TIME
    without_him = _without(board, pid)
    limit = clock.limit()
    if limit is None:
        return NO_TIME
    answer = None if without_him is None else solve_window(
        without_him, pin_chip=(choice.path.week1_chip, True), time_limit=limit,
        label=f"bets: no {pid}",
    )
    seconds = monotonic() - started
    if answer is None:
        return NO_PLAN
    plan, path = answer
    gap = choice.objective - plan.objective
    owned = set(board["current_squad"])
    worth = board["projections"]
    fresh = sorted(
        set(plan.squad) - set(choice.squad),
        key=lambda p: (-(worth[p].total if p in worth else 0.0), p),
    )
    return Bet(
        "buy", pid, _label(gap <= SHORTFALL * counted, choice.path.proven, path.proven), gap,
        choice.objective, plan.objective, path.proven, len(board["events"]), seconds, counted=counted,
        keep=[p for p in fresh if p in owned], buy=[p for p in fresh if p not in owned],
        other=_moves(plan, board),
    )


def _without(board: dict, pid: int) -> dict | None:
    """A copy of ``board`` with ``pid`` out of the pool. The free hit's prices
    stand unless he is in one of its teams; None when it cannot be priced."""
    board = {
        **board,
        "players": {p: player for p, player in board["players"].items() if p != pid},
        "projections": {p: xp for p, xp in board["projections"].items() if p != pid},
    }
    prices = board["freehit_prices"]
    if prices and any(pid in squad for _, squad, _ in prices.values()):
        board["freehit_prices"] = _free_hit_prices(
            board["players"], board["projections"], board["current_squad"], board["bank"],
            board["events"], FREE_HIT_SECONDS, selling_prices=board["selling_prices"],
            held_chips=board["held_chips"],
        )
        if board["freehit_prices"] is None:
            return None
    return board


def _label(close: bool, decided_proven: bool, without_proven: bool) -> str:
    """Close needs the decided plan's number to be exact, and clear needs the
    other plan's to be: each side's doubt can only move the gap one way."""
    if close:
        return CLOSE if decided_proven else UNSETTLED
    return CLEAR if without_proven else UNSETTLED


def _moves(plan: Plan, board: dict) -> dict:
    path = plan.path
    chips = {} if path.week1_chip == NO_CHIP else {str(board["events"][0]): path.week1_chip}
    chips.update({str(move.event): move.chip for move in path.moves if move.chip != NO_CHIP})
    return {
        "in": list(plan.transfers_in), "out": list(plan.transfers_out), "hits": plan.hits,
        "chips": chips,
    }


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


# --- saying them -------------------------------------------------------------------


def says(bet: Bet, names: dict[int, str], against: str | None = None) -> str:
    """One bet as the report prints it, without the bullet."""
    head = f"**{_title(bet, names)}: {bet.label}.**"
    if bet.label == UNSETTLED:
        parts = [head, OUT_OF_TIME]
    else:
        parts = [head, _chip_worth(bet) if bet.kind == "chip" else _buy_worth(bet)]
        if bet.panel is not None:
            parts.append(PANEL_DIFFERS.format(panel=bet.panel))
    if against:
        parts.append(f"Against: {against}")
    if bet.kind == "buy" and bet.label != UNSETTLED:
        parts.append(_instead(bet, names))
    return " ".join(part for part in parts if part)


def _title(bet: Bet, names: dict[int, str]) -> str:
    if bet.kind == "chip":
        return f"{chip_label(bet.key)} now"
    return names.get(bet.key, f"Player {bet.key}")


def _about(points: float) -> str:
    return f"about {plural(floor(points + 0.5), 'point')}"


def _at_most(points: float) -> str:
    return f"{plural(ceil(points - 1e-6), 'point')} at most"


def _buy_worth(bet: Bet) -> str:
    if bet.gap < 0:
        better = _better_without(bet)
        return f"{better[0].upper()}{better[1:]}."
    weeks = "this week" if bet.weeks == 1 else (
        f"over {_WEEKS[bet.weeks] if bet.weeks < len(_WEEKS) else bet.weeks} weeks"
    )
    if bet.gap < 0.5:
        return f"Worth less than half a point {weeks}."
    if bet.proven:
        return f"Worth {_about(bet.gap)} {weeks}."
    return f"Worth {_at_most(bet.gap)} {weeks}: the check ran out of time."


def _better_without(bet: Bet) -> str:
    """The words for a buy the solver would not make, for a sentence's middle."""
    points = -bet.gap
    if points < 0.5:
        return "the solver finds a plan just as good without him"
    if bet.proven:
        much = _about(points)
    else:
        much = "at least " + (plural(floor(points), "point") if points >= 1 else "half a point")
    return f"the solver scores a plan without him {much} higher"


def _waiting(bet: Bet) -> str:
    if bet.later_week is not None:
        return f"waiting until GW{bet.later_week}"
    return "keeping it" if bet.keeps else "not playing it"


def _ceiling(points: float) -> str:
    return f"{ceil(points * 10 - 1e-6) / 10:.1f}"


def _worse(bet: Bet) -> str:
    """How far a chip is behind waiting; against an unproven plan, at least."""
    if bet.proven:
        return f"{-bet.gap:.1f}"
    return f"at least {floor(-bet.gap * 10 + 1e-6) / 10:.1f}"


def _chip_worth(bet: Bet) -> str:
    waiting = _waiting(bet)
    if f"{abs(bet.gap):.1f}" == "0.0":
        return f"The solver scores it level with {waiting}."
    if bet.gap < 0:
        return f"The solver scores {waiting} {_worse(bet)} points higher."
    if bet.proven:
        return f"Worth {bet.gap:.1f} points more than {waiting}."
    return f"Worth {_ceiling(bet.gap)} points at most over {waiting}: the check ran out of time."


def _instead(bet: Bet, names: dict[int, str]) -> str:
    room = NAMES
    keep = [names.get(p, str(p)) for p in bet.keep]
    buy = [names.get(p, str(p)) for p in bet.buy]
    # A buy is the bigger change, so at least one keeps its place.
    shown_keep = keep[: room - min(len(buy), 1)]
    shown_buy = buy[: room - len(shown_keep)]
    parts = [
        f"{verb} {_list(shown)}" for verb, shown in (("keep", shown_keep), ("buy", shown_buy)) if shown
    ]
    if not parts:
        return ""
    more = len(keep) + len(buy) - len(shown_keep) - len(shown_buy)
    return f"Without him: {' and '.join(parts)}{f', plus {more} more' if more else ''}."


def _list(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _short(bet: Bet, names: dict[int, str]) -> str:
    title = _title(bet, names)
    if bet.kind == "chip":
        waiting = _waiting(bet)
        if f"{abs(bet.gap):.1f}" == "0.0":
            return f"{title}, level with {waiting}"
        if bet.gap < 0:
            return f"{title}, {_worse(bet)} points worse than {waiting}"
        much = f"{bet.gap:.1f}" if bet.proven else f"at most {_ceiling(bet.gap)}"
        return f"{title}, {much} points better than {waiting}"
    if bet.gap < 0:
        return f"{title}, {_better_without(bet)}"
    if bet.gap < 0.5:
        return f"{title}, worth less than half a point"
    return f"{title}, worth {_about(bet.gap) if bet.proven else _at_most(bet.gap)}"
