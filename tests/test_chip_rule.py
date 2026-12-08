"""The chip rule's two questions: does it bind, and is there news against it."""

from aigaffer.chips import BENCH_BOOST, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD, HeldChip
from aigaffer.manager.chip_rule import (
    NEWS_MINUTES,
    News,
    bound_chip,
    news_behind,
    relevant_players,
)
from aigaffer.news_ledger import Entry, Judged
from aigaffer.solver.calendar import CalendarEntry, ChipCalendar

EVENT = 15
FH = HeldChip(FREE_HIT, 2, 19)
TC = HeldChip(TRIPLE_CAPTAIN, 1, 19)
WC = HeldChip(WILDCARD, 2, 19)
BB2 = HeldChip(BENCH_BOOST, 20, 38)
HELD = (FH, TC, WC, BB2)
FIRST_SET = {w: 0.0 for w in range(15, 20)}


def calendar(*entries, fell_back=False):
    return ChipCalendar(tuple(entries), 0.97, {}, 38, fell_back)


# The run-66 calendar: the first set has nothing later; the second set's bench
# boost is saved for GW22.
RUN66 = calendar(
    CalendarEntry(TC, None, None, dict(FIRST_SET)),
    CalendarEntry(WC, None, None, dict(FIRST_SET)),
    CalendarEntry(FH, None, None, dict(FIRST_SET)),
    CalendarEntry(BB2, 22, 11.4, {20: 10.7}),
)


def bound(declined, cal=RUN66, held=HELD, event=EVENT):
    return bound_chip(declined, held=held, calendar=cal, event=event)


def test_binds_the_free_hit_on_the_run_66_calendar():
    assert bound([FREE_HIT]) == FREE_HIT


def test_a_later_bar_above_nothing_leaves_it_free():
    bars = dict(FIRST_SET) | {18: 3.2}
    assert bound([FREE_HIT], calendar(CalendarEntry(FH, None, None, bars))) is None


def test_a_week_beyond_the_window_saved_for_leaves_it_free():
    assert bound([FREE_HIT], calendar(CalendarEntry(FH, 21, 4.6, dict(FIRST_SET)))) is None


def test_a_missing_later_bar_is_not_a_bar_of_nothing():
    bars = {w: 0.0 for w in (15, 16, 17, 19)}
    # The window still reaches GW19 through the triple captain's bars.
    cal = calendar(CalendarEntry(FH, None, None, bars), CalendarEntry(TC, None, None, dict(FIRST_SET)))
    assert bound([FREE_HIT], cal) is None


def test_a_fallen_back_calendar_never_binds():
    assert bound([FREE_HIT], calendar(*RUN66.entries, fell_back=True)) is None


def test_no_calendar_never_binds():
    assert bound([FREE_HIT], None) is None


def test_a_chip_not_held_never_binds():
    assert bound([FREE_HIT], held=(TC, WC)) is None


def test_the_last_week_binds_with_nothing_later():
    cal = calendar(CalendarEntry(FH, None, None, {19: 0.0}))
    assert bound([FREE_HIT], cal, event=19) == FREE_HIT


def test_the_first_declined_chip_that_binds_is_named():
    bars = dict(FIRST_SET) | {17: 2.0}
    cal = calendar(CalendarEntry(TC, None, None, bars), CalendarEntry(FH, None, None, dict(FIRST_SET)))
    assert bound([TRIPLE_CAPTAIN, FREE_HIT], cal) == FREE_HIT


# --- news -------------------------------------------------------------------------

MINUTES = {1: 85.0, 2: 90.0, 3: 70.0, 40: 88.0}
XI = frozenset({1, 2, 3})


def adjust(pid, minutes, category="doubt"):
    return {"player_id": pid, "expected_minutes": minutes, "category": category}


def judged(pid, category, fresh=True, minutes=0.0):
    entry = Entry(
        player_id=pid, gw=EVENT, category=category, expected_minutes=minutes, tier=1,
        quote_date="2026-12-08", source=None, note="", return_gw=None,
        checked_at="2026-12-08T10:00:00+00:00", run="early", fpl={},
    )
    return Judged(entry, fresh, None if fresh else "stale")


def news(record=(), ledger=None, relevant=XI):
    return news_behind(relevant=relevant, record=record, ledger=ledger or {}, minutes=MINUTES)


def test_no_adjustments_and_no_ledger_is_no_news():
    assert news() == []


def test_a_real_minutes_change_on_a_relevant_player_is_news():
    assert news([adjust(1, 0, "injured")]) == [News(1, "injured", 85.0, 0.0)]


def test_a_token_tweak_is_not_news():
    assert news([adjust(1, 84)]) == []
    assert news([adjust(1, 85 - NEWS_MINUTES + 1)]) == []


def test_news_on_a_player_the_chip_does_not_turn_on_is_not_news():
    assert news([adjust(40, 0, "injured")]) == []


def test_a_nailed_note_is_not_news_however_far_it_moves():
    assert news([adjust(3, 90, "nailed")]) == []


def test_a_man_the_model_has_no_minutes_for_is_not_adjustment_news():
    assert news([adjust(9, 0, "injured")], relevant=frozenset({9})) == []


def test_a_fresh_ledger_doubt_is_news_and_a_stale_one_is_not():
    assert news(ledger={2: judged(2, "doubt", minutes=45)}) == [News(2, "doubt", 90.0, 45.0)]
    assert news(ledger={2: judged(2, "doubt", fresh=False)}) == []


def test_ledger_rotation_and_test_on_day_are_not_news():
    assert news(ledger={2: judged(2, "rotation"), 3: judged(3, "test_on_day")}) == []


def test_relevant_players_per_chip():
    kw = dict(
        chip_plan_squad=[1, 2, 3, 20], freehit_xi=[30, 31], current_xi=[1, 2],
        standing=[1, 2, 3, 4], captains=[1, 8],
    )
    assert relevant_players(FREE_HIT, **kw) == {30, 31, 1, 2}
    assert relevant_players(TRIPLE_CAPTAIN, **kw) == {1, 8}
    assert relevant_players(BENCH_BOOST, **kw) == {1, 2, 3, 20}
    assert relevant_players(WILDCARD, **kw) == {1, 2, 3, 4, 20}


def test_news_he_walked_back_is_not_news():
    # The last word on a man is the one that counts: 85 → 45, then back to 85.
    assert news([adjust(1, 45), adjust(1, 85)]) == []
    assert news([adjust(1, 45), adjust(1, 80)]) == []


def test_news_he_stands_by_after_a_change_of_mind_is_news():
    assert news([adjust(1, 80), adjust(1, 40, "injured")]) == [News(1, "injured", 85.0, 40.0)]
