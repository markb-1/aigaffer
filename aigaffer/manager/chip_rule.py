"""The chip rule, in code: the solver's chip is played unless there is news.

The owner's rule (the playbook states it to the gaffer): a chip the solver
plans for this week is one it found nothing later worth waiting for. When the
chip calendar agrees — every later week the chip may be played in has a bar of
0, and no week beyond the window is saved for — the chip is played in the week
the solver picks, and the gaffer may decline it only for concrete team news on
a player the chip turns on.

This module only answers the two questions, with no I/O:

* :func:`bound_chip` — does the rule bind one of the chips a decision declines?
  Anything it cannot tell (no calendar, a fallen-back one, a missing bar) is a
  no: the rule plays a chip only on the calendar's own numbers.
* :func:`news_behind` — what concrete news is there on the players the chip
  turns on? An adjustment the gaffer made this run that moves a man's minutes
  by :data:`NEWS_MINUTES` or more, for a reason other than "nailed", or a fresh
  injury, ban, illness or doubt in the news ledger.

The agent decides what follows (:class:`aigaffer.manager.agent._Conversation`).
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from aigaffer.chips import BENCH_BOOST, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD, HeldChip, held_for
from aigaffer.news_ledger import DOUBT, ILL, INJURED, ROTATION, SUSPENDED, TEST_ON_DAY, Judged
from aigaffer.solver.calendar import ChipCalendar

# How far an adjustment must move a man's minutes off the model's to be news:
# a sixth of a match. Under 5 is the same minutes (continuity.MINUTES_MOVED);
# 15 is the size of a real doubt, and a token tweak never reaches it.
NEWS_MINUTES = 15.0
# The adjust_players categories that are news. "nailed" says nothing new.
ADJUSTED_NEWS = (INJURED, SUSPENDED, ILL, DOUBT, TEST_ON_DAY, ROTATION)
# The ledger categories that are news when fresh. A test on the day is never
# fresh on read (one look per run), and rotation is a lineup call, not news.
LEDGER_NEWS = (INJURED, SUSPENDED, ILL, DOUBT)


@dataclass(frozen=True)
class News:
    """One player's news that unlocked a decline: who, what kind, and the
    minutes it moved (from the model's, to the news's)."""

    player_id: int
    category: str
    before: float | None
    after: float

    def record(self) -> dict:
        return {
            "player_id": self.player_id,
            "category": self.category,
            "from": self.before,
            "to": self.after,
        }


def bound_chip(
    declined: Iterable[str],
    *,
    held: tuple[HeldChip, ...],
    calendar: ChipCalendar | None,
    event: int,
) -> str | None:
    """The first of ``declined`` the rule binds this week, or None."""
    for kind in declined:
        if binds(kind, held=held, calendar=calendar, event=event):
            return kind
    return None


def binds(
    kind: str, *, held: tuple[HeldChip, ...], calendar: ChipCalendar | None, event: int
) -> bool:
    """Whether the calendar says nothing later is worth saving ``kind`` for.

    The held chip of that kind playable this week; its calendar entry saving it
    for no week beyond the window; and every later window week it may be played
    in carrying a bar, each exactly 0. A chip in its last week has no later
    week, and binds: that is the expiry backstop."""
    if calendar is None or calendar.fell_back:
        return False
    chip = held_for(held, kind, event)
    if chip is None:
        return False
    entry = next((e for e in calendar.entries if e.held.id == chip.id), None)
    if entry is None or entry.saved_for is not None:
        return False
    window = range(event, calendar_end(calendar, event) + 1)
    later = [w for w in window if w > event and chip.allows(w)]
    return all(entry.bars.get(w) == 0 for w in later)


def calendar_end(calendar: ChipCalendar, event: int) -> int:
    """The last window week the calendar priced: the latest bar it holds."""
    weeks = [w for entry in calendar.entries for w in entry.bars]
    return max(weeks, default=event)


def relevant_players(
    kind: str,
    *,
    chip_plan_squad: Iterable[int],
    freehit_xi: Iterable[int],
    current_xi: Iterable[int],
    standing: Iterable[int],
    captains: Iterable[int],
) -> frozenset[int]:
    """The players whose availability bears on ``kind`` this week.

    Free hit: its eleven and the current eleven. Triple captain: the captain
    (the chip plan's and the finalized one). Bench boost: the fifteen the chip
    plan fields, bench and all. Wildcard: the squad it rebuilds and the one it
    rebuilds into."""
    if kind == FREE_HIT:
        return frozenset(freehit_xi) | frozenset(current_xi)
    if kind == TRIPLE_CAPTAIN:
        return frozenset(captains)
    if kind == BENCH_BOOST:
        return frozenset(chip_plan_squad)
    if kind == WILDCARD:
        return frozenset(standing) | frozenset(chip_plan_squad)
    return frozenset()


def news_behind(
    *,
    relevant: frozenset[int],
    record: Iterable[Mapping],
    ledger: Mapping[int, Judged],
    minutes: Mapping[int, float],
) -> list[News]:
    """Concrete news on the ``relevant`` players, in player-id order, one each.

    ``record`` is every adjust_players record made this run; ``ledger`` the
    news ledger as this run judged it; ``minutes`` the model's own expected
    minutes. A man the model has no minutes for has nothing to move off, so an
    adjustment of his is not news (the ledger may still be).

    Only his last word on each man counts, as it is the minutes in force: a
    doubt he recorded and then walked back is news he no longer stands by."""
    latest = {entry.get("player_id"): entry for entry in record}
    found: dict[int, News] = {}
    for pid, entry in latest.items():
        if pid not in relevant:
            continue
        if entry.get("category") not in ADJUSTED_NEWS:
            continue
        model = minutes.get(pid)
        after = entry.get("expected_minutes")
        if model is None or not isinstance(after, (int, float)):
            continue
        if abs(float(after) - float(model)) >= NEWS_MINUTES:
            found[pid] = News(pid, entry["category"], float(model), float(after))
    for pid, judged in ledger.items():
        if pid not in relevant or pid in found:
            continue
        if judged.fresh and judged.entry.category in LEDGER_NEWS:
            model = minutes.get(pid)
            found[pid] = News(
                pid,
                judged.entry.category,
                None if model is None else float(model),
                float(judged.entry.expected_minutes),
            )
    return [found[pid] for pid in sorted(found)]
