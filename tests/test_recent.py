"""Recent minutes: what a player actually played, and the one case flagged."""

from aigaffer.data.models import Bootstrap, Event, Fixture, GwHistory
from aigaffer.orchestrator import _played
from aigaffer.recent import (
    RECENT_MATCHES,
    REGULAR_MINUTES,
    dropped,
    dropped_text,
    recent,
    recent_text,
)


def _row(rnd: int, minutes: int, fixture: int = 0) -> GwHistory:
    return GwHistory(round=rnd, minutes=minutes, total_points=0, fixture=fixture or rnd * 10)


def test_recent_is_the_last_five_matches_oldest_first():
    history = [_row(r, 90) for r in range(1, 8)] + [_row(8, 0)]
    assert recent(history) == [(4, 90), (5, 90), (6, 90), (7, 90), (8, 0)]
    assert RECENT_MATCHES == 5


def test_recent_of_nothing_is_nothing():
    assert recent([]) == []
    assert recent_text([]) == ""


def test_a_fit_regular_who_played_zero_last_match_is_flagged():
    rm = [(9, 90), (10, 90), (11, 90), (12, 90), (13, 0)]
    assert dropped(rm, "a")
    assert recent_text(rm) == "90 90 90 90 0 (to GW13)"
    assert dropped_text("Pellow", rm) == (
        "Pellow: listed fit, 0 mins in his last match (GW13) after 90 90 90 90"
    )


def test_only_a_fit_listing_is_flagged():
    rm = [(9, 90), (10, 90), (11, 90), (12, 90), (13, 0)]
    for status in ("d", "i", "s", "u", "n"):
        assert not dropped(rm, status)


def test_a_player_who_never_plays_is_not_flagged():
    assert not dropped([(9, 0), (10, 0), (11, 0), (12, 0), (13, 0)], "a")
    assert not dropped([(9, 5), (10, 0), (11, 5), (12, 11), (13, 0)], "a")


def test_a_zero_needs_a_match_before_it():
    assert not dropped([(13, 0)], "a")


def test_a_last_match_played_is_not_flagged():
    assert not dropped([(9, 90), (10, 90), (11, 90), (12, 0), (13, 1)], "a")


def test_the_regular_threshold_is_inclusive():
    # 45 average before the zero: flagged; a minute under: not.
    assert REGULAR_MINUTES == 45
    assert dropped([(10, 90), (11, 0), (12, 45), (13, 45), (14, 0)], "a")
    assert not dropped([(10, 90), (11, 0), (12, 45), (13, 44), (14, 0)], "a")


def test_a_blank_gameweek_is_not_a_zero():
    # His club had no GW12 fixture: there is no row, so GW11 is "the match before".
    history = [_row(9, 90), _row(10, 90), _row(11, 90), _row(13, 90)]
    rm = recent(history)
    assert rm == [(9, 90), (10, 90), (11, 90), (13, 90)]
    assert not dropped(rm, "a")
    assert recent_text(rm) == "90 90 90 90 (to GW13)"


def test_a_double_gameweek_is_two_matches():
    second_missed = [(9, 90), (10, 90), (11, 90), (12, 90), (12, 0)]
    first_missed = [(9, 90), (10, 90), (11, 90), (12, 0), (12, 90)]
    assert dropped(second_missed, "a")
    assert not dropped(first_missed, "a")
    assert recent_text(second_missed) == "90 90 90 90 0 (to GW12)"


def test_lists_from_json_are_read_like_tuples():
    assert dropped([[9, 90], [10, 90], [11, 0]], "a")
    assert recent_text([[9, 90], [10, 0]]) == "90 0 (to GW10)"


def _bootstrap(finished: set[int]) -> Bootstrap:
    events = [
        Event(id=gw, deadline_time="2026-09-01T10:00:00Z", finished=gw in finished, is_next=False, is_current=False)
        for gw in range(1, 15)
    ]
    return Bootstrap.model_construct(events=events, elements=[], teams=[])


def test_a_phantom_post_deadline_zero_is_never_flagged():
    # GW14's deadline has gone: the API serves a 0-minute row for a match that
    # has not kicked off. Through the run's own cut it never reaches recent().
    raw = {7: [_row(r, 90, fixture=r * 10) for r in range(9, 14)] + [_row(14, 0, fixture=140)]}
    fixtures = [
        Fixture.model_construct(id=r * 10, finished=True, finished_provisional=True)
        for r in range(9, 14)
    ] + [Fixture.model_construct(id=140, finished=False, finished_provisional=False)]
    played = _played(raw, _bootstrap(set(range(1, 14))), fixtures)
    rm = recent(played[7])
    assert rm[-1] == (13, 90)
    assert not dropped(rm, "a")
    # Fed the raw rows instead, the same player would be flagged: the cut is
    # what keeps him out, which is why recent() only ever reads played ones.
    assert dropped(recent(raw[7]), "a")
