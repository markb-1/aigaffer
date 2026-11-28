"""Tests for the scout's hold: it waits for the round in play to be played.

The scout window opens sixty hours before the deadline, which in a week with
a Sunday round and a Tuesday deadline is Sunday morning — before most of the
round has kicked off, so the scout would advise off minutes six matches
short. Since the deadline report is anchored to the scout's call, that early
word carries. So inside the scout window the scout waits until the current
round's last kickoff plus a settle time, and a round that runs into the
deadline window gets no scout at all: the deadline report covers it.

The hold reads kickoff times and the clock and nothing else, so it is bounded
by construction; anything that stops the round's end being worked out means
no hold, and the scout runs as it always did.

The fixtures here are invented, shaped like real weeks: a round ending on a
Sunday before a Tuesday deadline, one ending on a Thursday before a Saturday
deadline, and the ordinary Saturday week.
"""

import argparse
import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from aigaffer import __main__ as cli
from aigaffer.config import DEADLINE_ANCHOR_HOURS, SCOUT_HORIZON_HOURS, SCOUT_SETTLE_HOURS
from aigaffer.data.models import Event, Fixture
from aigaffer.orchestrator import decide_mode, scout_release
from aigaffer.store import Store


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


# --- the clock ---------------------------------------------------------------

# A Tuesday deadline after a round whose last match kicks off Sunday 16:30:
# the scout window opens Sunday 06:30, ten hours before that kickoff.
SUNDAY_ROUND_DEADLINE = utc(2025, 12, 2, 18, 30)
SUNDAY_LAST_KICKOFF = utc(2025, 11, 30, 16, 30)

# A Saturday 11:00 deadline after a midweek round whose last match kicks off
# Thursday 20:00: the window opens Wednesday 23:00.
THURSDAY_ROUND_DEADLINE = utc(2025, 12, 6, 11, 0)
THURSDAY_LAST_KICKOFF = utc(2025, 12, 4, 20, 0)


def test_the_settle_time_is_two_and_a_half_hours():
    assert SCOUT_SETTLE_HOURS == 2.5
    assert scout_release(SUNDAY_LAST_KICKOFF) == utc(2025, 11, 30, 19, 0)


@pytest.mark.parametrize(
    "now, mode",
    [
        (utc(2025, 11, 30, 6, 35), None),  # the window has opened; six matches to go
        (utc(2025, 11, 30, 16, 35), None),  # the last match has just kicked off
        (utc(2025, 11, 30, 18, 59), None),
        (utc(2025, 11, 30, 19, 0), "scout"),  # last kickoff + 2.5h
        (utc(2025, 11, 30, 19, 35), "scout"),  # the tick that lands it: T-47h
        (utc(2025, 12, 2, 0, 35), "deadline"),
        (utc(2025, 12, 2, 15, 35), "reminder"),
    ],
)
def test_a_sunday_round_holds_the_scout_until_sunday_evening(now, mode):
    assert decide_mode(now, SUNDAY_ROUND_DEADLINE, last_kickoff=SUNDAY_LAST_KICKOFF) == mode


@pytest.mark.parametrize(
    "now, mode",
    [
        (utc(2025, 12, 3, 23, 35), None),  # the window's first tick
        (utc(2025, 12, 4, 12, 35), None),
        (utc(2025, 12, 4, 22, 29), None),
        (utc(2025, 12, 4, 22, 35), "scout"),  # T-36.4h
        (utc(2025, 12, 5, 17, 35), "deadline"),
    ],
)
def test_a_thursday_round_holds_the_scout_until_thursday_night(now, mode):
    assert decide_mode(now, THURSDAY_ROUND_DEADLINE, last_kickoff=THURSDAY_LAST_KICKOFF) == mode


def test_an_ordinary_saturday_week_scouts_at_sixty_hours_as_before():
    deadline = utc(2025, 8, 23, 10, 0)
    monday_night = utc(2025, 8, 18, 19, 0)
    opens = deadline - timedelta(hours=SCOUT_HORIZON_HOURS)
    assert decide_mode(opens, deadline, last_kickoff=monday_night) == "scout"
    assert decide_mode(opens - timedelta(minutes=1), deadline, last_kickoff=monday_night) == "early"


def test_a_friday_night_deadline_after_a_monday_round_is_unchanged():
    deadline = utc(2025, 9, 12, 18, 30)
    monday_night = utc(2025, 9, 8, 19, 0)
    opens = deadline - timedelta(hours=SCOUT_HORIZON_HOURS)
    assert decide_mode(opens, deadline, last_kickoff=monday_night) == "scout"


def test_a_friday_night_deadline_after_a_wednesday_round_waits_for_it():
    deadline = utc(2025, 9, 12, 18, 30)
    wednesday_night = utc(2025, 9, 10, 19, 0)
    opens = deadline - timedelta(hours=SCOUT_HORIZON_HOURS)  # Wednesday 06:30
    assert decide_mode(opens, deadline, last_kickoff=wednesday_night) is None
    assert decide_mode(utc(2025, 9, 10, 21, 30), deadline, last_kickoff=wednesday_night) == "scout"


def test_a_round_that_runs_into_the_deadline_window_has_no_scout():
    # The round's last match kicks off sixteen hours before the deadline:
    # every moment of the scout window is held, and then the deadline report
    # takes over — the week's one report before it is the deadline's.
    deadline = utc(2025, 12, 6, 11, 0)
    friday_night = utc(2025, 12, 5, 19, 0)
    moment = deadline - timedelta(hours=SCOUT_HORIZON_HOURS)
    while moment < deadline - timedelta(hours=DEADLINE_ANCHOR_HOURS):
        assert decide_mode(moment, deadline, last_kickoff=friday_night) is None
        moment += timedelta(minutes=15)
    assert decide_mode(moment, deadline, last_kickoff=friday_night) == "deadline"


def test_without_a_last_kickoff_the_scout_is_never_held():
    opens = SUNDAY_ROUND_DEADLINE - timedelta(hours=SCOUT_HORIZON_HOURS)
    assert decide_mode(opens, SUNDAY_ROUND_DEADLINE) == "scout"


def test_a_naive_last_kickoff_is_read_as_utc_for_the_hold_too():
    naive = SUNDAY_LAST_KICKOFF.replace(tzinfo=None)
    assert decide_mode(utc(2025, 11, 30, 18, 59), SUNDAY_ROUND_DEADLINE, last_kickoff=naive) is None
    assert decide_mode(utc(2025, 11, 30, 19, 0), SUNDAY_ROUND_DEADLINE, last_kickoff=naive) == "scout"


def test_the_early_look_is_not_held():
    # Beyond the horizon the last kickoff is the early look's anchor and
    # nothing else, however recent it is.
    deadline = utc(2025, 8, 23, 10, 0)
    ended = utc(2025, 8, 18, 19, 0)
    evening_after = utc(2025, 8, 19, 18, 0)
    assert decide_mode(evening_after, deadline, last_kickoff=ended) == "early"


# --- the command line --------------------------------------------------------

_ids = iter(range(1, 100_000))


def fixture(event, kickoff, *, played=False):
    """An invented fixture, its kickoff an ISO string as the API serves it."""
    if isinstance(kickoff, datetime):
        kickoff = kickoff.isoformat().replace("+00:00", "Z")
    return Fixture(
        id=next(_ids), event=event, team_h=1, team_a=2, kickoff_time=kickoff,
        finished=played, finished_provisional=played,
    )


class Client:
    """A client whose bootstrap is a deadline that many hours away and a
    current round 1, and whose fixtures are what the test hands it — or the
    exception it raises. It counts the fixtures requests."""

    def __init__(self, hours_to_deadline, fixtures=(), *, current=True, raises=None):
        now = datetime.now(UTC)
        self.event = SimpleNamespace(id=2, deadline_time=now + timedelta(hours=hours_to_deadline))
        self._current = SimpleNamespace(id=1) if current else None
        self._fixtures = list(fixtures)
        self._raises = raises
        self.fixture_requests = 0

    def bootstrap(self):
        return SimpleNamespace(next_event=lambda: self.event, current_event=lambda: self._current)

    def fixtures(self):
        self.fixture_requests += 1
        if self._raises is not None:
            raise self._raises
        return self._fixtures


def ago(hours: float) -> datetime:
    return datetime.now(UTC) - timedelta(hours=hours)


def auto():
    return argparse.Namespace(command="auto", force=False)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "state.db")


def test_auto_holds_the_scout_while_the_round_is_in_play(store):
    client = Client(40, [fixture(1, ago(30), played=True), fixture(1, ago(1))])
    assert cli._mode(auto(), client, store) == (None, 2)
    assert client.fixture_requests == 1


def test_auto_runs_the_scout_once_the_round_has_settled(store):
    client = Client(40, [fixture(1, ago(30), played=True), fixture(1, ago(3), played=True)])
    assert cli._mode(auto(), client, store) == ("scout", 2)


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("no route"), httpx.ReadTimeout("slow"), RuntimeError("anything at all")],
)
def test_a_fixtures_request_that_fails_does_not_hold_the_scout(store, capsys, failure):
    client = Client(40, raises=failure)
    assert cli._mode(auto(), client, store) == ("scout", 2)
    assert "the scout is not held" in capsys.readouterr().out


def test_an_unparseable_kickoff_does_not_hold_the_scout(store, capsys):
    client = Client(40, [fixture(1, "half past never")])
    assert cli._mode(auto(), client, store) == ("scout", 2)
    assert "the scout is not held" in capsys.readouterr().out


def test_the_first_gameweek_has_no_round_to_wait_for(store):
    client = Client(40, current=False)
    assert cli._mode(auto(), client, store) == ("scout", 2)
    assert client.fixture_requests == 0


def test_a_postponed_fixture_does_not_hold_the_scout(store):
    # Unscheduled: no round, no kickoff. The round it left ended without it.
    client = Client(40, [fixture(1, ago(20), played=True), fixture(None, None)])
    assert cli._mode(auto(), client, store) == ("scout", 2)


def test_a_postponed_fixture_that_keeps_its_round_does_not_hold_the_scout(store):
    # Rescheduled months away under its old round number: past the deadline.
    client = Client(
        40, [fixture(1, ago(20), played=True), fixture(1, datetime.now(UTC) + timedelta(days=60))]
    )
    assert cli._mode(auto(), client, store) == ("scout", 2)


def test_a_fixture_with_no_kickoff_cannot_hold_the_scout(store):
    client = Client(40, [fixture(1, ago(20), played=True), fixture(1, None)])
    assert cli._mode(auto(), client, store) == ("scout", 2)
    client = Client(40, [fixture(1, None)])
    assert cli._mode(auto(), client, store) == ("scout", 2)


def test_no_fixtures_request_once_the_scout_has_run(store):
    store.save_run(2, "scout", "md", {})
    client = Client(40, [fixture(1, ago(1))])
    assert cli._mode(auto(), client, store) == (None, 2)
    assert client.fixture_requests == 0


def test_the_hold_is_asked_even_when_the_early_look_ran(store):
    # The early look's gate is the early look's; the scout's hold has its own.
    store.save_run(2, "early", "md", {})
    client = Client(40, [fixture(1, ago(1))])
    assert cli._mode(auto(), client, store) == (None, 2)
    assert client.fixture_requests == 1


@pytest.mark.parametrize("hours", [10.0, 2.0])
def test_no_fixtures_request_inside_the_deadline_window(store, hours):
    client = Client(hours, [fixture(1, ago(1))])
    assert cli._mode(auto(), client, store)[0] in ("deadline", "reminder")
    assert client.fixture_requests == 0


def test_a_store_error_is_not_read_as_no_hold(tmp_path):
    class Broken:
        def has_run(self, gw, mode):
            raise sqlite3.OperationalError("disk I/O error")

    with pytest.raises(sqlite3.OperationalError):
        cli._mode(auto(), Client(40, [fixture(1, ago(1))]), Broken())


def test_a_scout_named_by_hand_is_never_held(store):
    client = Client(40, [fixture(1, ago(1))])
    named = argparse.Namespace(command="scout", force=False)
    assert cli._mode(named, client, store) == ("scout", 2)
    assert client.fixture_requests == 0


def test_a_release_with_a_started_match_unplayed_says_so(store, capsys):
    # Released on the clock, but one match that kicked off is not marked
    # played — a delayed kickoff, an abandonment. The scout still runs; the
    # journal says what its minutes will be missing.
    client = Client(40, [fixture(1, ago(20), played=True), fixture(1, ago(3))])
    assert cli._mode(auto(), client, store) == ("scout", 2)
    assert "1 match of GW1 that has kicked off is not played yet" in capsys.readouterr().out


def test_a_settled_release_says_nothing(store, capsys):
    client = Client(40, [fixture(1, ago(20), played=True), fixture(1, ago(3), played=True)])
    assert cli._mode(auto(), client, store) == ("scout", 2)
    assert capsys.readouterr().out == ""


# --- the week, tick by tick --------------------------------------------------

# An invented run of rounds shaped like a real fortnight: round 12 ends on a
# Sunday afternoon two days before round 13's Tuesday deadline; round 13 runs
# Tuesday to Thursday night before round 14's Saturday-morning deadline; round
# 14 ends the next Sunday, a full week before round 15's.
DEADLINES = {
    11: utc(2026, 11, 21, 11, 0),
    12: utc(2026, 11, 27, 18, 30),
    13: utc(2026, 12, 1, 18, 30),
    14: utc(2026, 12, 5, 11, 0),
    15: utc(2026, 12, 12, 13, 30),
}
KICKOFFS = {
    12: [utc(2026, 11, 27, 20, 0), utc(2026, 11, 28, 12, 30), utc(2026, 11, 28, 15, 0),
         utc(2026, 11, 28, 15, 0), utc(2026, 11, 28, 17, 30), utc(2026, 11, 29, 14, 0),
         utc(2026, 11, 29, 14, 0), utc(2026, 11, 29, 14, 0), utc(2026, 11, 29, 14, 0),
         utc(2026, 11, 29, 16, 30)],
    13: [utc(2026, 12, 1, 19, 30), utc(2026, 12, 1, 20, 0), utc(2026, 12, 2, 19, 30),
         utc(2026, 12, 2, 19, 30), utc(2026, 12, 2, 20, 0), utc(2026, 12, 2, 20, 0),
         utc(2026, 12, 2, 20, 15), utc(2026, 12, 2, 20, 15), utc(2026, 12, 3, 19, 30),
         utc(2026, 12, 3, 20, 0)],
    14: [utc(2026, 12, 5, 12, 30), utc(2026, 12, 5, 15, 0), utc(2026, 12, 6, 16, 30)],
}


class Season:
    """The bootstrap and fixtures as the API would serve them at ``now``."""

    def __init__(self):
        self.now = None
        self.fixture_requests = []
        self.fixture_list = [
            fixture(gw, kickoff) for gw, kickoffs in KICKOFFS.items() for kickoff in kickoffs
        ]

    def bootstrap(self):
        past = [gw for gw, deadline in DEADLINES.items() if deadline <= self.now]
        ahead = [gw for gw, deadline in DEADLINES.items() if deadline > self.now]
        current, upcoming = max(past, default=None), min(ahead, default=None)
        events = {
            gw: Event(id=gw, deadline_time=deadline, is_next=gw == upcoming,
                      is_current=gw == current, finished=False)
            for gw, deadline in DEADLINES.items()
        }
        return SimpleNamespace(
            next_event=lambda: events.get(upcoming),
            current_event=lambda: events.get(current),
        )

    def fixtures(self):
        self.fixture_requests.append(self.now)
        return self.fixture_list


def test_a_fortnight_of_hourly_ticks(monkeypatch, store):
    season = Season()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return season.now

    monkeypatch.setattr(cli, "datetime", Clock)

    runs = []
    tick = utc(2026, 11, 28, 0, 35)
    while tick <= utc(2026, 12, 7, 23, 35):
        season.now = tick
        mode, gw = cli._mode(auto(), season, store)
        if mode is not None:
            store.save_run(gw, mode, "md", {})
            runs.append((tick, gw, mode))
        tick += timedelta(hours=1)

    assert runs == [
        (utc(2026, 11, 29, 19, 35), 13, "scout"),  # not 06:35, before six matches
        (utc(2026, 12, 1, 0, 35), 13, "deadline"),
        (utc(2026, 12, 1, 15, 35), 13, "reminder"),
        (utc(2026, 12, 3, 22, 35), 14, "scout"),  # not Wednesday 23:35, before one
        (utc(2026, 12, 4, 17, 35), 14, "deadline"),
        (utc(2026, 12, 5, 8, 35), 14, "reminder"),
        (utc(2026, 12, 7, 18, 35), 15, "early"),  # the early look, as it always was
    ]
    # Fixtures were asked for only by ticks that could use them: beyond the
    # horizon before the early look, inside the scout window before the scout.
    for asked in season.fixture_requests:
        season.now = asked
        event = season.bootstrap().next_event()
        hours = (event.deadline_time - asked).total_seconds() / 3600
        assert hours > DEADLINE_ANCHOR_HOURS
        if hours <= SCOUT_HORIZON_HOURS:
            assert asked <= utc(2026, 11, 29, 19, 35) or utc(2026, 12, 2, 23, 0) < asked <= utc(2026, 12, 3, 22, 35)
