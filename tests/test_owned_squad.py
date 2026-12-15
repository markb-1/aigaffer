"""Tests for the squad a manager owns after a free hit.

Between a free hit's deadline and the next one, the current gameweek *is* the
free-hit week and its picks are the one-week team. FPL reverts the squad to
the last gameweek before the chip, so that is the fifteen (and the bank) the
coming week is planned from.
"""

import copy
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from aigaffer.data.fpl_api import FplClient
from aigaffer.data.models import Player
from aigaffer.data.owned_squad import owned_squad
from aigaffer.ledger import observe
from aigaffer.orchestrator import fetch_inputs, prepare_week, run_pipeline
from aigaffer.recording import VERDICT_MODES, transfers_made
from aigaffer.report.still_to_change import carried_team
from aigaffer.store import Store
from tests.fixtures import (
    HISTORY_JSON,
    HISTORY_PATH,
    PICKS_15_IDS,
    PICKS_15_JSON,
    PICKS_PATH,
    PIPELINE_BOOTSTRAP_JSON,
    PIPELINE_ELEMENTS_JSON,
    PIPELINE_FIXTURES_JSON,
    TEAM_ID,
    CountingTransport,
    config,
    make_client,
    pipeline_routes,
)
from tests.test_recording import FakeSync

# The one-week team: five of the real fifteen swapped for players he does
# not own (keeper, two defenders, a midfielder and a forward, like for like).
SWAPPED_OUT = [1, 3, 13, 5, 7]
SWAPPED_IN = [9, 10, 12, 17, 18]
FREE_HIT_IDS = [
    SWAPPED_IN[SWAPPED_OUT.index(pid)] if pid in SWAPPED_OUT else pid
    for pid in PICKS_15_IDS
]


def picks_payload(event: int, ids: list[int], *, bank: int, value: int, points: int,
                  rank: int, subs: list[dict] | None = None) -> dict:
    payload = copy.deepcopy(PICKS_15_JSON)
    payload["entry_history"].update(
        event=event, bank=bank, value=value, total_points=points, overall_rank=rank
    )
    for pick, pid in zip(payload["picks"], ids):
        pick["element"] = pid
    payload["automatic_subs"] = subs or []
    return payload


def picks_path(event: int) -> str:
    return f"/api/entry/{TEAM_ID}/event/{event}/picks/"


REAL = picks_payload(
    1, PICKS_15_IDS, bank=28, value=1000, points=61, rank=2_345_678,
    subs=[{"element_in": 2, "element_out": 1, "event": 1}],
)
FREE_HIT = picks_payload(
    2, FREE_HIT_IDS, bank=3, value=1012, points=140, rank=1_234_567,
    subs=[{"element_in": 4, "element_out": 9, "event": 2}],
)


def counting_client(routes: dict) -> tuple[FplClient, CountingTransport]:
    transport = CountingTransport(routes)
    return FplClient(http=httpx.Client(transport=transport), sleep=lambda _: None), transport


def test_the_week_after_a_free_hit_plans_from_the_squad_that_comes_back():
    # The live shape: GW2 was a free hit, its picks are the temporary team,
    # GW1's are the squad FPL reverts to.
    client, transport = counting_client({picks_path(1): REAL, picks_path(2): FREE_HIT})
    served = client.picks(TEAM_ID, 2)

    squad = owned_squad(client, TEAM_ID, served, [{"name": "freehit", "event": 2}])

    assert sorted(squad.player_ids) == sorted(PICKS_15_IDS)
    assert squad.bank == 28, "the bank comes back with the squad"
    assert squad.event == 2, "still the free-hit week, so the ledger sits it out"
    assert squad.standing.total_points == 140, "the season so far includes the free hit"
    assert squad.standing.overall_rank == 1_234_567
    assert squad.standing.bank == 28 and squad.standing.value == 1000
    # The subs travel with the picks they were applied to: GW1's, which undo
    # GW1's served picks back to the team entered; never the temporary team's.
    assert squad.automatic_subs == [(2, 1)]
    assert transport.counts[picks_path(1)] == 1


def test_the_picks_own_word_is_enough_when_the_chip_history_lags():
    # Two endpoints: the history may not list the chip yet, but the picks say
    # which chip they were played on and cannot disagree with themselves.
    client, transport = counting_client(
        {picks_path(1): REAL, picks_path(2): {**FREE_HIT, "active_chip": "freehit"}}
    )
    served = client.picks(TEAM_ID, 2)

    squad = owned_squad(client, TEAM_ID, served, [])

    assert sorted(squad.player_ids) == sorted(PICKS_15_IDS)
    assert squad.bank == 28 and squad.event == 2
    assert transport.counts[picks_path(2)] == 1


@pytest.mark.parametrize("chip", ["wildcard", "3xc", "bboost", None])
def test_another_chip_on_the_picks_is_the_served_squad(chip):
    client, transport = counting_client(
        {picks_path(1): REAL, picks_path(2): {**FREE_HIT, "active_chip": chip}}
    )
    served = client.picks(TEAM_ID, 2)

    assert owned_squad(client, TEAM_ID, served, []) is served
    assert transport.counts[picks_path(1)] == 0


def test_no_free_hit_is_the_served_squad_and_no_extra_request():
    client, transport = counting_client({picks_path(1): REAL, picks_path(2): FREE_HIT})
    served = client.picks(TEAM_ID, 2)

    squad = owned_squad(client, TEAM_ID, served, [{"name": "wildcard", "event": 2}])

    assert squad is served
    assert transport.counts[picks_path(1)] == 0


def test_an_older_free_hit_does_not_reach_back():
    client, transport = counting_client({picks_path(1): REAL, picks_path(2): FREE_HIT})
    served = client.picks(TEAM_ID, 2)

    squad = owned_squad(client, TEAM_ID, served, [{"name": "freehit", "event": 1}])

    assert squad is served
    assert transport.counts[picks_path(1)] == 0


def test_free_hits_in_consecutive_weeks_walk_back_past_both():
    # One free hit from each chip set, played back to back across the turn.
    second = picks_payload(3, FREE_HIT_IDS, bank=7, value=1015, points=200, rank=999)
    client, transport = counting_client(
        {picks_path(1): REAL, picks_path(2): FREE_HIT, picks_path(3): second}
    )
    served = client.picks(TEAM_ID, 3)
    chips = [{"name": "freehit", "event": 2}, {"name": "freehit", "event": 3}]

    squad = owned_squad(client, TEAM_ID, served, chips)

    assert sorted(squad.player_ids) == sorted(PICKS_15_IDS)
    assert squad.bank == 28 and squad.event == 3
    assert squad.standing.total_points == 200
    assert transport.counts[picks_path(2)] == 0, "a free-hit week is never the one to revert to"


def test_no_squad_is_still_no_squad():
    client, _ = counting_client({})

    assert owned_squad(client, TEAM_ID, None, [{"name": "freehit", "event": 2}]) is None


def test_a_reverted_week_the_api_refuses_is_an_error_not_the_temporary_team():
    # Planning from the free-hit team is the bug; a run that cannot see the
    # squad it owns must fail and let the next tick try, not guess.
    client, _ = counting_client({picks_path(2): FREE_HIT})
    served = client.picks(TEAM_ID, 2)

    with pytest.raises(httpx.HTTPStatusError):
        owned_squad(client, TEAM_ID, served, [{"name": "freehit", "event": 2}])


def test_the_ledger_sits_out_the_week_and_prices_the_squad_that_comes_back(tmp_path):
    players = {e["id"]: Player.model_validate(e) for e in PIPELINE_ELEMENTS_JSON}
    store = Store(tmp_path / "aigaffer.db")
    # The ledger as GW2's pre-deadline runs left it: the real fifteen at GW1.
    for pid in PICKS_15_IDS:
        store.record_purchase(pid, buy_price=players[pid].now_cost - 2, gw_seen=1)
    before = store.purchases()
    client, _ = counting_client({picks_path(1): REAL, picks_path(2): FREE_HIT})
    chips = [{"name": "freehit", "event": 2}]
    squad = owned_squad(client, TEAM_ID, client.picks(TEAM_ID, 2), chips)

    observed = observe(store, squad, players, chips)

    assert store.purchases() == before, "nothing learned from the free-hit week"
    assert store.squad_record(2) is None
    assert sorted(observed.selling_prices) == sorted(PICKS_15_IDS), "every held player priced"
    assert observed.selling_prices[5] == players[5].now_cost - 1, "a riser gives half back"
    assert carried_team(squad, 3, chips) is None, "the entered team behind it is not in hand"


# --- through the run -------------------------------------------------------
#
# The pipeline universe moved on a week: GW1 played with the real fifteen,
# GW2 played on a free hit and is now the current gameweek, GW3 is next.


def free_hit_world() -> dict:
    bootstrap = copy.deepcopy(PIPELINE_BOOTSTRAP_JSON)
    first, second = bootstrap["events"]
    first.update(is_current=False, is_previous=True, finished=True)
    second.update(is_current=True, is_next=False, finished=True)
    bootstrap["events"].append(
        {
            "id": 3,
            "name": "Gameweek 3",
            "deadline_time": "2025-08-29T17:30:00Z",
            "finished": False,
            "is_previous": False,
            "is_current": False,
            "is_next": True,
            "average_entry_score": 0,
        }
    )
    fixtures = copy.deepcopy(PIPELINE_FIXTURES_JSON)
    for fixture in fixtures:
        if fixture["event"] == 2:
            fixture.update(finished=True, finished_provisional=True)
    routes = pipeline_routes(bootstrap, fixtures)
    del routes[PICKS_PATH]
    routes[picks_path(1)] = REAL
    routes[picks_path(2)] = FREE_HIT
    routes[HISTORY_PATH] = {
        **HISTORY_JSON,
        "chips": [{"name": "freehit", "time": "2025-08-22T10:00:00Z", "event": 2}],
    }
    return routes


def test_the_run_plans_from_the_squad_that_comes_back(tmp_path):
    cfg = config(state_dir=tmp_path / "state")

    week = prepare_week(cfg, make_client(free_hit_world()), Store(tmp_path / "aigaffer.db"))

    assert week.inputs.event.id == 3
    assert sorted(week.inputs.squad.player_ids) == sorted(PICKS_15_IDS)
    assert week.inputs.squad.bank == 28
    assert week.inputs.squad.event == 2
    assert week.inputs.squad.standing.total_points == 140
    assert sorted(week.effective.squad.player_ids) == sorted(PICKS_15_IDS)


def test_a_week_with_no_free_hit_asks_for_the_picks_once(tmp_path):
    transport = CountingTransport(pipeline_routes())
    client = FplClient(http=httpx.Client(transport=transport), sleep=lambda _: None)

    inputs = fetch_inputs(config(state_dir=tmp_path / "state"), client)

    assert sorted(inputs.squad.player_ids) == sorted(PICKS_15_IDS)
    picks = {path: n for path, n in transport.counts.items() if path.endswith("/picks/")}
    assert picks == {PICKS_PATH: 1}
    assert transport.counts[HISTORY_PATH] == 1, "the chip history, asked once"


def test_a_report_after_a_free_hit_sells_only_players_he_owns(tmp_path):
    cfg = config(state_dir=tmp_path / "state")
    store = Store(cfg.state_dir / "aigaffer.db")

    run_pipeline(cfg, make_client(free_hit_world()), store, "scout", send=False)

    decision = store.latest_verdict(3, VERDICT_MODES).decision
    assert set(decision["transfers_out"]) <= set(PICKS_15_IDS)
    assert not set(decision["transfers_in"]) & set(PICKS_15_IDS)
    assert sorted(decision["squad_before"]) == sorted(PICKS_15_IDS)


def test_transfers_made_after_a_free_hit_records_onto_the_squad_that_comes_back(tmp_path):
    # The recorder reads the squad off the API too: left on the temporary
    # team, it would refuse every verdict solved from the owned one as stale.
    cfg = config(state_dir=tmp_path / "state")
    store = Store(cfg.state_dir / "aigaffer.db")
    run_pipeline(cfg, make_client(free_hit_world()), store, "scout", send=False)
    decision = store.latest_verdict(3, VERDICT_MODES).decision
    lock = tmp_path / "inbox" / "state.lock"

    reply = transfers_made(
        cfg, make_client(free_hit_world()), FakeSync(lock), lock,
        sent_at=datetime.now(UTC) + timedelta(seconds=1),
    )

    assert reply.startswith("Recorded for GW3 (from "), reply
    row = store.executed(3)
    owned = (set(PICKS_15_IDS) - set(decision["transfers_out"])) | set(decision["transfers_in"])
    assert sorted(row.squad_after) == sorted(owned)
