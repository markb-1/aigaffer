"""The evaluation log's record, built by hand: what it keeps, and its size."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from aigaffer import evallog
from aigaffer.data.models import Player
from aigaffer.evallog import MAX_BYTES, TooLarge, build_eval, minute_calls, model_minutes, team, write_eval
from aigaffer.model.xp import PlayerProjection
from aigaffer.solver.lineup import Lineup
from aigaffer.solver.multiweek import PlannedPath
from aigaffer.solver.optimizer import Plan

GW = 16
DEADLINE = datetime(2026, 12, 19, 11, 0, tzinfo=UTC)
CLOCK = datetime(2026, 12, 18, 17, 35, tzinfo=UTC)
# Two keepers, five defenders, five midfielders, three forwards, over and over.
SHAPE = [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]


def player(pid: int) -> Player:
    return Player(
        id=pid, web_name=f"P{pid}", team=1, element_type=SHAPE[(pid - 1) % 15], now_cost=50,
        status="a", minutes=0, starts=0, total_points=0, bonus=0, saves=0,
        ep_next=f"{pid % 9}.5", selected_by_percent=f"{pid % 70}.1",
    )


def projection(pid: int) -> PlayerProjection:
    points = float(pid % 15) / 2
    return PlayerProjection(
        player_id=pid, per_gw={GW: points}, total=points, attacking_per_gw={GW: points}
    )


def plan(first: int = 1, moves: int = 0, freehit: int | None = None) -> Plan:
    squad = list(range(first, first + 15))
    path = PlannedPath(
        moves=[], objective=1.0, weekly_xp={},
        week1_chip="none" if freehit is None else "free_hit",
        week1_freehit_squad=None if freehit is None else list(range(freehit, freehit + 15)),
        week1_freehit_xi=None,
    )
    return Plan(
        squad=squad, xi=squad[:11], transfers_in=squad[:moves], transfers_out=[900 + n for n in range(moves)],
        hits=0, xp_total=1.0, objective=1.0, path=path,
    )


LINEUP = Lineup(xi=list(range(1, 12)), captain=11, vice=10, bench=[12, 13, 14, 15])
TEAM = team([], [], "none", LINEUP, None)


def build(pool: int = 30, plans=None, chosen: int | None = 0, **overrides) -> dict:
    players = {pid: player(pid) for pid in range(1, pool + 1)}
    xp = {pid: projection(pid) for pid in players}
    arguments = dict(
        event=SimpleNamespace(id=GW, deadline_time=DEADLINE), clock=CLOCK, stamp="Fri 18 Dec 2026 17:35 UTC",
        source="manager", chosen=chosen, calls={}, pool=list(players), players=players, costed=xp,
        plans={0: plan()} if plans is None else plans, planner={"plan": 0, **TEAM}, decided=TEAM, health={},
    )
    arguments.update(overrides)
    return build_eval(**arguments)


def call(pid: int, minutes: float) -> dict:
    return {"player_id": pid, "expected_minutes": minutes, "reason": "r"}


# --- minutes ----------------------------------------------------------------


def test_the_models_minutes_are_kept_for_every_call_applied_or_not():
    assert model_minutes({7: 54.04, 8: 80.0}, [call(7, 72.0)], [call(9, 10.0)]) == {"7": 54.0, "9": None}


def test_a_call_made_again_after_the_re_solve_keeps_both_numbers():
    xp = {7: projection(7)}
    record = [call(7, 25.0), call(7, 40.0)]
    assert minute_calls(GW, {7: 54.0}, xp, record, applied=[call(7, 25.0)]) == {
        "7": {"model": 54.0, "called": 40.0, "used": 25.0, "xp_model": 3.5}
    }


def test_a_call_never_re_solved_on_was_not_used():
    kept = minute_calls(GW, {}, {}, [call(7, 40.0)], applied=[])
    assert kept == {"7": {"model": None, "called": 40.0, "used": None, "xp_model": None}}


# --- the record -------------------------------------------------------------


def test_every_player_in_the_pool_has_fpls_two_numbers():
    record = build(pool=15, players={**{p: player(p) for p in range(1, 15)}, 15: player(15).model_copy(update={"ep_next": None})})
    assert record["fpl"]["3"] == [3.5, 3.1]
    assert record["fpl"]["15"] == [None, 15.1]
    assert len(record["fpl"]) == 15


def test_a_plan_is_lined_up_on_the_costed_projections():
    entry = build()["plans"]["0"]
    # projection() climbs with the id inside a fifteen until 15, worth nothing.
    assert entry["captain"] == 14 and entry["vice"] == 13
    assert entry["bench"][0] == 1 and 15 in entry["bench"]
    assert "fh" not in entry


def test_a_free_hit_plan_is_the_temporary_team():
    entry = build(plans={0: plan(freehit=16)})["plans"]["0"]
    assert entry["chip"] == "free_hit"
    assert entry["fh"] == list(range(16, 31))
    assert {entry["captain"], entry["vice"], *entry["bench"]} <= set(entry["fh"])


def test_the_record_names_its_run():
    record = build(chosen=None)
    assert (record["v"], record["gw"], record["chosen"]) == (1, GW, None)
    assert record["ts"] == CLOCK.isoformat() and record["deadline_at"] == DEADLINE.isoformat()
    assert record["snapshot"] == "Fri 18 Dec 2026 17:35 UTC"


# --- size -------------------------------------------------------------------


def written(tmp_path, record) -> int:
    return write_eval(tmp_path, GW, record).stat().st_size


def test_a_big_week_fits(tmp_path):
    plans = {n: plan(first=1 + n, moves=n % 4, freehit=100) for n in range(60)}
    record = build(pool=200, plans=plans)
    assert "trimmed" not in record and len(record["plans"]) == 60
    assert written(tmp_path, record) <= MAX_BYTES


def test_an_oversized_week_keeps_the_chosen_plan_and_the_ones_that_hold(tmp_path):
    plans = {n: plan(first=1 + n % 50, moves=0 if n in (3, 9) else 1, freehit=100) for n in range(400)}
    record = build(pool=200, plans=plans, chosen=7)
    assert sorted(record["plans"], key=int) == ["3", "7", "9"]
    assert record["trimmed"] is True
    assert written(tmp_path, record) <= MAX_BYTES


def test_a_week_that_still_does_not_fit_is_not_written(tmp_path):
    with pytest.raises(TooLarge):
        write_eval(tmp_path, GW, build(health={"x": "y" * MAX_BYTES}))
    assert list(tmp_path.rglob("*.json")) == [] and list(tmp_path.rglob("*.tmp")) == []


def test_the_write_replaces_the_file_whole(tmp_path):
    path = write_eval(tmp_path, GW, build())
    assert path == tmp_path / "eval" / "gw16.json"
    write_eval(tmp_path, GW, build(chosen=None))
    assert json.loads(path.read_text(encoding="utf-8"))["chosen"] is None
    assert [p.name for p in path.parent.iterdir()] == ["gw16.json"]


def test_a_number_json_has_no_word_for_is_refused(tmp_path):
    with pytest.raises(ValueError):
        write_eval(tmp_path, GW, build(health={"x": float("nan")}))
    assert evallog.eval_path(tmp_path, GW).exists() is False
