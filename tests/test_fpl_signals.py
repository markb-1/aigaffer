"""Parsing FPL's own signals: card risks, loans, set pieces, price forecasts.

Every one of them is a nicety the briefing can live without, so the rule under
test is the same for each: a missing, null or misshapen value is no signal,
and never a bootstrap that will not parse.
"""

import copy
from datetime import datetime, timezone

import pytest

from aigaffer.data.models import Bootstrap, Player
from tests.fixtures import BOOTSTRAP_JSON

NOTE = (
    "This player currently has 4 Premier League yellow cards and will face a"
    " 1-match suspension on receiving their next."
)
RISK = {"property": "suspension_risk", "notes": NOTE, "gameweek": None, "url": None}
LOAN = {"property": "loan_ineligible", "notes": "On loan.", "gameweek": 18, "url": None}
TONIGHT = {"offset": 0, "projected_percent": "102.8", "likelihood": 5}
ORDERS = (
    "penalties_order",
    "corners_and_indirect_freekicks_order",
    "direct_freekicks_order",
)
MISSHAPEN = [None, "soon", 7, {"a": 1}, [None, 3, "x", {}, []]]


def player(**signals) -> Player:
    return Player.model_validate({
        "id": 1, "web_name": "A", "team": 1, "element_type": 4, "now_cost": 55,
        "status": "a", "minutes": 90, "starts": 1, "total_points": 2, "bonus": 0,
        "saves": 0, **signals,
    })


def test_the_signals_parse_as_the_api_serves_them():
    parsed = player(
        scout_risks=[RISK, LOAN],
        penalties_order=1,
        corners_and_indirect_freekicks_order=2,
        direct_freekicks_order=None,
        price_change_projections=[TONIGHT],
    )

    card, loan = parsed.scout_risks
    assert (card.property, card.notes, card.gameweek) == ("suspension_risk", NOTE, None)
    assert (loan.property, loan.gameweek) == ("loan_ineligible", 18)
    assert parsed.penalties_order == 1
    assert parsed.corners_and_indirect_freekicks_order == 2
    assert parsed.direct_freekicks_order is None
    (tonight,) = parsed.price_change_projections
    assert (tonight.offset, tonight.likelihood) == (0, 5)


def test_a_payload_without_the_signals_has_none():
    bare = player()

    assert bare.scout_risks == []
    assert bare.price_change_projections == []
    assert [getattr(bare, field) for field in ORDERS] == [None] * 3


@pytest.mark.parametrize("field", ["scout_risks", "price_change_projections"])
@pytest.mark.parametrize("value", MISSHAPEN)
def test_a_misshapen_list_is_no_signal(field, value):
    assert getattr(player(**{field: value}), field) == []


@pytest.mark.parametrize("field", ORDERS)
@pytest.mark.parametrize("value", [None, "first", [1], {"order": 1}, 1.5])
def test_a_misshapen_order_is_no_order(field, value):
    assert getattr(player(**{field: value}), field) is None


def test_one_bad_entry_does_not_cost_the_good_ones():
    parsed = player(
        scout_risks=[{"notes": "no property"}, RISK, "x"],
        price_change_projections=[{"offset": 0, "likelihood": "??"}, TONIGHT],
    )

    assert [risk.property for risk in parsed.scout_risks] == ["suspension_risk"]
    assert [p.likelihood for p in parsed.price_change_projections] == [5]


def test_a_risk_survives_a_bad_note_or_gameweek():
    (risk,) = player(scout_risks=[{**RISK, "notes": None, "gameweek": "TBC"}]).scout_risks

    assert (risk.property, risk.notes, risk.gameweek) == ("suspension_risk", "", None)


# --- the next price change ----------------------------------------------------


def bootstrap(**top) -> Bootstrap:
    return Bootstrap.model_validate({**copy.deepcopy(BOOTSTRAP_JSON), **top})


def change_times(*times) -> dict:
    return {"settings": {"price_change_deadlines": list(times)}}


def test_the_next_price_change_is_the_first_of_the_times():
    parsed = bootstrap(
        game_config=change_times("2026-12-17T00:00:00Z", "2026-12-18T00:00:00Z")
    )

    assert parsed.next_price_change == datetime(2026, 12, 17, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "config",
    [
        None, [], "x", 3, {}, {"settings": None}, {"settings": []},
        {"settings": {}}, {"settings": {"price_change_deadlines": None}},
        {"settings": {"price_change_deadlines": "2026-12-17T00:00:00Z"}},
        {"settings": {"price_change_deadlines": {"0": "2026-12-17T00:00:00Z"}}},
        change_times(),
        change_times(None),
        change_times("tonight"),
        # Parses as 1970 if it is let.
        change_times(0),
        # No timezone: comparing one with the deadline raises.
        change_times("2026-12-17T00:00:00"),
        change_times("2026-12-17"),
        # A bad first time must not promote tomorrow's into its place.
        change_times(None, "2026-12-18T00:00:00Z"),
    ],
)
def test_a_price_change_time_that_is_not_one_is_none(config):
    assert bootstrap(game_config=config).next_price_change is None


def test_a_payload_with_no_game_config_has_no_price_change_time():
    assert bootstrap().next_price_change is None
