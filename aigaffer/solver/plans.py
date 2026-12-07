"""The shortlist a manager actually chooses from.

The optimizer answers one question at a time — the best squad reachable in
exactly n moves — and the decision lives in the comparison between those
answers, not in any one of them. A free transfer worth 1.2 points next to a
two-hit worth 9.6 is a judgement a reader can make; a single number handed
down is one they have to take on trust. So the same board is solved at every
transfer count a manager would consider, and the results are laid out
best first for the report to print.

Past ``MAX_TRANSFERS`` moves the answer is a wildcard, not a transfer plan,
which is why the shortlist stops at three — unless the manager has more free
transfers than that banked, in which case it stops where his bank does. Five
free moves are five moves that cost nothing, and a shortlist that never asked
for the fourth and fifth cannot recommend them.

Two engines can answer. The window goes first: it plans several gameweeks at
once and only the first of them is ever played, so what lands on the shortlist
is that opening gameweek with the rest of the window hanging off it as a path.
When the window has nothing to say — an infeasible board, or a sweep of solves
that all ran out of time, or a manager who asked for the other engine — the
same questions go to the single-week solver instead, because a gameweek with a
deadline needs a recommendation more than it needs the better model.

Which engine answered is written down nowhere. A plan off the window carries
its path and a plan off the single-week solver does not, and a caller wanting
to label a report reads that.
"""

import sys
from collections.abc import Iterable
from dataclasses import dataclass
from time import monotonic

from aigaffer.chips import HeldChip, playable_in
from aigaffer.data.free_transfers import MAX_FREE_TRANSFERS
from aigaffer.data.models import Player
from aigaffer.model.xp import PlayerProjection
from aigaffer.solver.multiweek import (
    FREE_HIT,
    WILDCARD,
    PlannedPath,
    _free_hit_prices,
    optimize_path,
)
from aigaffer.solver.optimizer import MAX_TRANSFERS, Plan, Week1Lock, optimize

# The window gets a minute for the one solve a decision is worth; a sweep is
# half a dozen of them and the deadline does not move. A solve that overruns
# with a squad in hand still comes back with it, unproven — only one that
# overruns with nothing at all is dropped — so the limit decides how good the
# plan is, not whether there is one.
#
# Twenty seconds proved every window until the chips' end-game, when a board
# with three chips still to place in six weeks stopped proving at all. On that
# board the solves proved optimal in 23 to 103 seconds, and twenty came back a
# point short with the chips in other weeks; forty-five found the proven plan
# on both machines it was measured on, proving some solves and not others.
# Proving all of them takes ninety and more, which two sweeps an hour cannot
# afford: a deadline run sweeps before the gaffer and again when he re-solves,
# and the budget it has to fit is set out in the manager (agent.py). The test
# in tests/test_plans.py holds a full sweep to six minutes.
SWEEP_TIME_LIMIT = 45


# What the wildcard row says when it has a number, and each reason it does
# not. Only PRICED carries a figure to show; every other status is
# "unavailable" on the panel, for the reason it names.
PRICED = "priced"
NOT_HELD = "not_held"
LOCKED = "locked"
NO_WINDOW = "no_window"
NO_ANSWER = "no_answer"
UNPROVEN = "unproven"
ERROR = "error"
NOT_ASKED = "not_asked"


@dataclass(frozen=True)
class WildcardNow:
    """What playing the wildcard this gameweek adds over the window, measured
    the way the window measures its plans.

    ``raw`` is ``on_objective − off_objective``: **on**, the best window path
    that plays the wildcard this gameweek; **off**, the best that does not —
    free to play it later in the window, or another chip now. Both are window
    objectives on the sweep's own board: decayed, captain counted, an eleven
    picked every week, later transfers and hits, the bench at the window's
    weights, and each path's chip bars. So it is the chip what-if's ``net``
    (:mod:`aigaffer.whatif`) on the sweep's time limit, and its sign is the
    window's own preference: positive, the window would rather wildcard now.

    ``value`` is the figure the panel shows: ``raw`` whenever both sides
    answered. When either stopped on its time limit (``status`` UNPROVEN) it is
    still shown, marked rough — the same honesty the what-if's "Solver unsure"
    line keeps — and the briefing tells the gaffer an unproven estimate is not,
    on its own, grounds to overturn the plan's chip week. None, which the panel
    reads as "unavailable" for ``status``, is kept for a comparison that does
    not exist: not held, locked, no window, no answer, an error. ``raw`` is the
    same number and is what the keep-call guard on dropping an earlier
    wildcard call reads.

    ``later_week`` is the week the off side plays the wildcard inside the
    window, if it does, so the panel can say "against the best plan, which
    plays it in GW15". ``extra_side`` is the side the extra solve priced: the
    sweep's own unpinned solve is always the other.

    One caveat on agreeing with the recommendation: the shortlist drops a plan
    whose opening fifteen an earlier, fewer-move plan already reached, so in
    the rare board where the unpinned wildcard answer and a pinned count land on
    the same fifteen the recommendation is the pinned plan, and the row's sign
    describes the unpinned optimum instead.
    """

    value: float | None
    raw: float | None
    status: str
    later_week: int | None = None
    events: tuple[int, ...] = ()
    on_objective: float | None = None
    off_objective: float | None = None
    on_proven: bool = False
    off_proven: bool = False
    extra_side: str | None = None
    seconds: float = 0.0

    def record(self) -> dict:
        """The decision record's ``wildcard_ev``: its presence marks a record
        whose ``chip_evs.wildcard`` is on this basis."""
        return {
            "basis": "window",
            "status": self.status,
            "value": self.value,
            "raw": self.raw,
            "later_week": self.later_week,
            "events": list(self.events),
            "on": self.on_objective,
            "off": self.off_objective,
            "on_proven": self.on_proven,
            "off_proven": self.off_proven,
            "extra_side": self.extra_side,
            "seconds": round(self.seconds, 1),
        }


def unavailable(status: str, events: Iterable[int] = ()) -> WildcardNow:
    return WildcardNow(value=None, raw=None, status=status, events=tuple(events))


@dataclass(frozen=True)
class Sweep:
    """The shortlist, and the wildcard row priced off the same board.

    ``board`` is every argument the window's solves were handed but the
    opening count and the time limit — the hoisted free-hit prices included —
    so a later question about the same window (:func:`solve_window`) is asked
    on the board this sweep answered. None when the window did not answer and
    the shortlist is the single-week solver's.
    """

    plans: list[Plan]
    wildcard: WildcardNow
    board: dict | None = None


def _logged_path(
    forced: int | None, label: str | None = None, **kwargs
) -> tuple[Plan, PlannedPath] | None:
    """One window solve, with a line in the log: the opening count it was
    pinned to (or "free", or ``label``), the seconds it took, and whether CBC
    proved it — the one record of whether the sweep's time limit is enough on
    the machine it runs on. It goes to stderr: a dry run prints the report on
    stdout, and a log line must never mix into that."""
    started = monotonic()
    answer = optimize_path(forced_first_transfers=forced, **kwargs)
    took = monotonic() - started
    if label is None:
        label = "free" if forced is None else str(forced)
    if answer is None:
        state = "no plan"
    else:
        state = "proven" if answer[1].proven else "unproven"
    print(f"solver: window {label}: {took:.1f}s, {state}", file=sys.stderr)
    return answer


def solve_window(
    board: dict,
    *,
    count: int | None = None,
    pin_chip: tuple[str, bool] | None = None,
    time_limit: int = SWEEP_TIME_LIMIT,
    label: str | None = None,
) -> tuple[Plan, PlannedPath] | None:
    """One more window solve on a sweep's ``board`` (:attr:`Sweep.board`).

    ``count`` pins the opening moves (None leaves them free, under the usual
    cap), ``pin_chip`` fixes one chip's week-1 decision as
    :func:`~aigaffer.solver.multiweek.optimize_path` reads it, and the solve
    is logged like every sweep solve. A None ``pin_chip`` is not sent at all.
    Raises whatever the solver raises: the caller decides what a failed extra
    solve costs, and it is never the week.
    """
    extra = {} if pin_chip is None else {"pin_chip": pin_chip}
    return _logged_path(count, label=label, time_limit=time_limit, **board, **extra)


def transfer_counts(free_transfers: int) -> tuple[int, ...]:
    """The forced transfer counts worth solving for, none to the most.

    The most is three, or the bank if it holds more: a plan that spends only
    free transfers is never off the table for costing too much.
    """
    return tuple(range(max(MAX_TRANSFERS, free_transfers) + 1))


def generate_plans(
    players: dict[int, Player],
    xp: dict[int, PlayerProjection],
    current_squad: list[int],
    bank: int,
    free_transfers: int,
    *,
    projections_events: list[int] | None = None,
    decay: float = 0.85,
    planner: str = "multi",
    held_chips: tuple[HeldChip, ...] = (),
    bars: dict[str, dict[int, float]] | None = None,
    selling_prices: dict[int, int] | None = None,
    lock: Week1Lock | None = None,
) -> list[Plan]:
    """Candidate plans, best objective first: :func:`sweep_plans` without the
    wildcard row."""
    return sweep_plans(
        players, xp, current_squad, bank, free_transfers,
        projections_events=projections_events, decay=decay, planner=planner,
        held_chips=held_chips, bars=bars, selling_prices=selling_prices,
        lock=lock, price_wildcard=False,
    ).plans


def sweep_plans(
    players: dict[int, Player],
    xp: dict[int, PlayerProjection],
    current_squad: list[int],
    bank: int,
    free_transfers: int,
    *,
    projections_events: list[int] | None = None,
    decay: float = 0.85,
    planner: str = "multi",
    held_chips: tuple[HeldChip, ...] = (),
    bars: dict[str, dict[int, float]] | None = None,
    selling_prices: dict[int, int] | None = None,
    lock: Week1Lock | None = None,
    price_wildcard: bool = False,
) -> Sweep:
    """Candidate plans, best objective first, and — with ``price_wildcard`` —
    the wildcard row (:class:`WildcardNow`) priced off the same board.

    The row costs at most one more window solve. The sweep's unpinned solve
    (run whenever a wildcard may be played this week) is already the best
    path of one side — on if it wildcards this week, off if it does not, since
    without a wildcard its cap is every pinned count's — so one solve pinned to
    the other side (``pin_chip``) completes the pair, on the same hoisted
    free-hit prices. That solve is never added to the shortlist: the plans and
    the recommendation are exactly what they are without it. Every way the row
    cannot be priced fairly is a status rather than a figure, and nothing in
    the pricing can raise past this function.

    ``projections_events`` is the window to plan over — gameweek ids in order,
    the first of them the one being decided — and ``decay`` is what a gameweek
    further out is worth against it. Without a window there is nothing for the
    multi-week solver to plan across, so the single-week solver answers alone;
    a ``planner`` of ``"single"`` says the same thing on purpose, and anything
    else at all means the window, since a misspelling should not be able to
    quietly turn the better engine off.

    ``held_chips`` are the chips in hand, each with the window of gameweeks
    it may still be played in, or empty when the chip planner is switched off;
    ``bars`` is what each must clear a gameweek, keyed by the held chip's id
    and then by gameweek id (None reads the solver's flat fallback constants).
    Both ride straight through to every windowed solve, unchanged: one place
    derives them and the sweep only carries them. Empty chips, the default,
    build the pre-chip model to the byte and leave the single-week fallback
    untouched (it never saw a chip in the first place).

    ``selling_prices`` is the purchase ledger's answer for the squad we hold —
    what each sale would actually raise, against the ``now_cost`` every buy
    still pays — and like the chips it is derived in one place and only
    carried here: the same dict rides to every windowed solve, to the hoisted
    free-hit pricing, and to every single-week fallback solve, so no engine
    can be selling at money another engine was refused.

    ``lock`` is the owner's recorded week, carried to every solve; a recorded
    free hit (``lock.hold``) is a hold week, so each engine is asked the one
    count it allows: none.

    A wildcard playable this week, or a recorded one (``lock.free``), adds
    one more solve per engine that is not pinned to a count, since pinning a
    count keeps the cap a wildcard lifts.

    A transfer count the budget or the pool cannot support comes back from
    the optimizer as None and is simply left out — infeasible is an answer,
    and a squad with nothing worth buying should say so by offering fewer
    plans, not by failing. A window where *every* count came back None is not
    an answer at all, and the single-week solver is asked instead; one
    surviving plan is enough to keep it out of it, since a shortlist of one
    real window beats a shortlist of four guesses at the wrong question.
    """
    hold = lock is not None and lock.hold
    free_week = lock is not None and lock.free
    free_answer: tuple[Plan, PlannedPath] | None = None
    solve_kwargs: dict | None = None
    if planner != "single" and projections_events:
        # Only a free hit some week of this window may play is priced: one held
        # for the other half of the season builds no binary here, and has no
        # price to hoist.
        fh_playable = any(
            chip.chip == FREE_HIT
            for chip in playable_in(held_chips, projections_events)
        )
        # The free hit is the one chip priced by a solve of its own — a CBC
        # sub-solve a gameweek — and its price depends on the board, not on the
        # opening move a sweep pins: the pool, the budget and each week's points
        # are the same across every count. So it is priced once here and handed
        # to all of them, sparing the sub-solves the five extra passes the sweep
        # would otherwise pay for. None is a window that cannot field a free-hit
        # squad, which every count would return None on — the empty sweep that
        # falls through to the single-week solver, reached here without the work.
        # Only the weeks a held free hit may be played in are priced, exactly
        # the weeks each solve would price for itself, so the hoisted dict and
        # a standalone solve's are the same dict.
        freehit_prices = (
            _free_hit_prices(
                players, xp, current_squad, bank, projections_events,
                SWEEP_TIME_LIMIT, selling_prices=selling_prices,
                held_chips=held_chips,
            )
            if fh_playable
            else None
        )
        if not fh_playable or freehit_prices is not None:
            # Everything every window solve below is handed but its count and
            # its limit: the board a later question re-asks (solve_window).
            board = dict(
                players=players,
                projections=xp,
                current_squad=current_squad,
                bank=bank,
                free_transfers=free_transfers,
                events=projections_events,
                decay=decay,
                held_chips=held_chips,
                freehit_prices=freehit_prices,
                selling_prices=selling_prices,
                bars=bars,
                lock=lock,
            )
            # The window reads a free-transfer bank as five at the most, so a
            # sixth forced opening move is a question about a board it does not
            # believe in. Below that the counts are the single-week solver's own.
            opened: list[Plan | None] = []
            for count in (
                (0,) if hold
                else transfer_counts(min(free_transfers, MAX_FREE_TRANSFERS))
            ):
                answer = _logged_path(count, time_limit=SWEEP_TIME_LIMIT, **board)
                # The path comes back beside the plan and is already on it, so
                # the second half of the pair is nothing the shortlist carries.
                opened.append(answer[0] if answer is not None else None)

            # A wildcard played this week lifts the opening cap, and the lift
            # lives only in the unpinned solve: pinning the count to n pins the
            # week's moves to n and so keeps the cap at three (five with a big
            # bank), which no wildcard rebuild fits in. The sweep never takes
            # that branch, so without this a wildcard the window plans for the
            # gameweek in hand would be a three-move one. One unpinned solve
            # lets the chip be played in full; _shortlist drops it by squad if
            # it declines the wildcard and lands on a plan already there, so
            # the worst case is the time spent. With no wildcard that may be
            # played this week there is nothing for it to find and the sweep
            # is exactly the pinned solves.
            # A recorded wildcard (``lock.free``) is the same week already
            # played, so it asks for the unpinned solve whether or not a
            # wildcard is still held.
            if not hold and (
                free_week
                or any(
                    chip.chip == WILDCARD
                    for chip in playable_in(held_chips, projections_events[:1])
                )
            ):
                solve_kwargs = dict(board, time_limit=SWEEP_TIME_LIMIT)
                answer = _logged_path(None, **solve_kwargs)
                free_answer = answer
                opened.append(answer[0] if answer is not None else None)

            planned = _shortlist(opened)
            if planned:
                wildcard = (
                    _priced_wildcard(
                        free_answer, solve_kwargs, held_chips, projections_events, lock,
                        [plan for plan in opened if plan is not None],
                    )
                    if price_wildcard
                    else unavailable(NOT_ASKED, projections_events)
                )
                return Sweep(planned, wildcard, board)

    counts = (0,) if hold else transfer_counts(free_transfers)
    solved = [
        optimize(
            players, xp, current_squad, bank, free_transfers,
            forced_transfers=count, selling_prices=selling_prices, lock=lock,
        )
        for count in counts
    ]
    if free_week and not hold:
        # A recorded wildcard's week is free and uncapped, and a pinned count
        # keeps the cap: one unpinned solve lets the fallback make more than
        # three moves too. This engine plays no chips, so only a lock asks.
        solved.append(
            optimize(
                players, xp, current_squad, bank, free_transfers,
                selling_prices=selling_prices, lock=lock,
            )
        )
    # No window answered, so there is no window plan to price the wildcard
    # against; the single-week solver plays no chips.
    status = _unwindowed_status(held_chips, projections_events, lock) if price_wildcard else NOT_ASKED
    return Sweep(_shortlist(solved), unavailable(status, projections_events or ()))


def _unwindowed_status(
    held_chips: tuple[HeldChip, ...], events: list[int] | None, lock: Week1Lock | None
) -> str:
    """Why there is no row when the window did not answer: the reasons that
    would have stopped it anyway come first, so the panel names the real one."""
    if lock is not None:
        return LOCKED
    if not events or not _wildcard_playable_now(held_chips, events):
        return NOT_HELD
    return NO_WINDOW


def _wildcard_playable_now(held_chips: tuple[HeldChip, ...], events: list[int]) -> bool:
    return any(chip.chip == WILDCARD for chip in playable_in(held_chips, events[:1]))


def _priced_wildcard(
    free_answer: tuple[Plan, PlannedPath] | None,
    solve_kwargs: dict | None,
    held_chips: tuple[HeldChip, ...],
    events: list[int],
    lock: Week1Lock | None,
    swept: list[Plan] = (),
) -> WildcardNow:
    """The wildcard row, never raising: anything that goes wrong in the
    pricing is the status ``error`` and one line on stderr, and the sweep's
    plans are returned regardless."""
    try:
        return _wildcard_now(free_answer, solve_kwargs, held_chips, events, lock, swept)
    except Exception as error:  # the row, not the week
        print(f"solver: wildcard row skipped: {type(error).__name__}", file=sys.stderr)
        return unavailable(ERROR, events)


def _wildcard_now(
    free_answer: tuple[Plan, PlannedPath] | None,
    solve_kwargs: dict | None,
    held_chips: tuple[HeldChip, ...],
    events: list[int],
    lock: Week1Lock | None,
    swept: list[Plan] = (),
) -> WildcardNow:
    """The pair, priced. Each side is the solve that covers it — the sweep's
    unpinned one, or the extra one pinned to the other side — and is proven
    exactly when that solve is. Its figure is the best path found on that side
    by any solve of the sweep: a covering solve that stopped on its time limit
    can hold an incumbent below a plan a pinned count already reached (the
    roll, say), and measured against that incumbent the row would flatter
    whichever side it is not. A proven covering solve already beats every plan
    on its side, so the best is then its own."""
    # A week the owner has already entered: pricing a wildcard on top of his
    # recorded moves needs the what-if's hit refund, which this is not.
    if lock is not None:
        return unavailable(LOCKED, events)
    if not _wildcard_playable_now(held_chips, events):
        return unavailable(NOT_HELD, events)
    if solve_kwargs is None or free_answer is None:
        return unavailable(NO_ANSWER, events)

    free_plays = free_answer[1].week1_chip == WILDCARD
    extra_side = "off" if free_plays else "on"
    started = monotonic()
    extra = _logged_path(
        None,
        label=f"wildcard {extra_side}",
        pin_chip=(WILDCARD, not free_plays),
        **solve_kwargs,
    )
    seconds = monotonic() - started
    if extra is None:
        return WildcardNow(
            value=None, raw=None, status=NO_ANSWER, events=tuple(events),
            extra_side=extra_side, seconds=seconds,
        )
    on, off = (free_answer, extra) if free_plays else (extra, free_answer)
    found = [plan for plan in [*swept, extra[0]] if plan.path is not None]
    best_on = max(
        [on[0], *(p for p in found if p.path.week1_chip == WILDCARD)],
        key=lambda plan: plan.objective,
    )
    best_off = max(
        [off[0], *(p for p in found if p.path.week1_chip != WILDCARD)],
        key=lambda plan: plan.objective,
    )
    raw = best_on.objective - best_off.objective
    proven = on[1].proven and off[1].proven
    later = sorted(move.event for move in best_off.path.moves if move.chip == WILDCARD)
    return WildcardNow(
        value=raw,
        raw=raw,
        status=PRICED if proven else UNPROVEN,
        later_week=later[0] if later else None,
        events=tuple(events),
        on_objective=best_on.objective,
        off_objective=best_off.objective,
        on_proven=on[1].proven,
        off_proven=off[1].proven,
        extra_side=extra_side,
        seconds=seconds,
    )


def _shortlist(candidates: Iterable[Plan | None]) -> list[Plan]:
    """The plans worth printing out of what a sweep came back with.

    Two counts should not land on the same fifteen, since the moves a squad
    took are implied by the squad itself, but nothing in either solver's
    contract promises that and the same plan printed twice reads as a bug.
    The first sighting wins, and because both sweeps hand their answers over
    in ascending order of moves and the sort below is stable, that is the one
    that got there in fewer moves.
    """
    plans: list[Plan] = []
    seen: set[tuple[int, ...]] = set()

    for plan in candidates:
        if plan is None:
            continue
        squad = tuple(sorted(plan.squad))
        if squad in seen:
            continue
        seen.add(squad)
        plans.append(plan)

    return sorted(plans, key=lambda plan: plan.objective, reverse=True)


def recommend(plans: list[Plan]) -> Plan:
    """The plan to put at the top of the report.

    Best objective, and among plans worth the same the one that moves least:
    a transfer that buys no points still spends a free transfer that next
    week might need, and the squad it leaves behind is no better.
    """
    return max(plans, key=lambda plan: (plan.objective, -len(plan.transfers_in)))
