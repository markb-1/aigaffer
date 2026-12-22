"""The scorecard's sums: one week scored by hand at a time, then the ranges.

The squad is test_replay's: 1-2 keepers, 3-7 defenders, 8-12 midfielders,
13-15 forwards; the eleven is 1, 3-5, 8-12, 13-14 with captain 12 and vice 13,
and the bench 2, 6, 7, 15. Everyone plays 90 and scores 2 unless a test says
otherwise: 22 for the eleven, 24 with the armband.
"""

import copy

import pytest

from aigaffer import scorecard as sc
from aigaffer.data.models import EntryWeek
from aigaffer.executed import Verdict
from aigaffer.scorecard import WeekInputs, score_week, standing
from aigaffer.scoring import armband_points, autosub_points, eleven_after_subs
from tests.fixtures import make_executed
from tests.test_replay import DEF, FWD, GK, LINEUP, MID, _positions

SQUAD = list(range(1, 16))
XI = LINEUP.xi
BENCH = [2, 6, 7, 15]
# 16 a defender, 17 a midfielder, 18 a forward, 19 a keeper: not in the squad.
POSITIONS = {**_positions(), 16: DEF, 17: MID, 18: FWD, 19: GK}
GW = 9


# Every attacker's price: 14 is the dearest.
PRICES = dict.fromkeys(range(8, 16), 60) | {14: 140}


def played(**changes) -> dict[int, tuple[int, int]]:
    """Everyone's 90 minutes and 2 points, with ``p12=(0, 0)`` style changes."""
    return {p: (90, 2) for p in range(1, 20)} | {int(k[1:]): v for k, v in changes.items()}


def entry(xi=XI, bench=BENCH, captain=12, vice=13, *, points=24, cost=0, chip=None, subs=()):
    picks = [
        {"element": p, "position": n, "multiplier": 1, "is_captain": p == captain, "is_vice_captain": p == vice}
        for n, p in enumerate([*xi, *bench], 1)
    ]
    return EntryWeek(picks=picks, points=points, event_transfers_cost=cost, active_chip=chip, automatic_subs=list(subs))


def record(**changes) -> dict:
    """A hold, as the deadline run stores one."""
    base = {
        "event": GW, "squad_before": SQUAD, "transfers_in": [], "transfers_out": [], "hits": 0,
        "free_transfers": 1, "captain": 12, "vice": 13, "bench": BENCH, "chip": "none",
        "freehit_squad": None, "freehit_xi": None, "executed_from": None, "adjustments": [],
        "solver_actions": {"transfers": [], "captain": 12, "vice": 13, "chip": "none"},
        "solver_bench": BENCH,
    }
    return {**base, **changes}


def planner(**changes) -> dict:
    return {**record()["solver_actions"], **changes}


def snapshot(decision: dict, xp=None, games=1, price=None) -> dict:
    """The run's snapshot: everyone projected at 3 unless ``xp`` says."""
    xp, price = xp or {}, price or {}
    return {
        "gw": GW, "captain": decision["captain"], "vice": decision["vice"], "chosen": 0,
        "plans": {0: {"in": decision["transfers_in"], "out": decision["transfers_out"]}},
        "decision": {"chip": decision["chip"]},
        "players": {
            p: {"x": {GW: xp.get(p, 3.0)}, "pr": price.get(p, 50), "f": {GW: [["A", True]] * games}}
            for p in POSITIONS
        },
    }


def week(decision=None, actual=None, **changes) -> dict:
    decision = record() if decision is None else decision
    given = dict(
        gw=GW, average=20, entry=entry(), before=None, actual=actual or played(),
        games=dict.fromkeys(POSITIONS, 1), positions=POSITIONS,
        verdict=Verdict("deadline", "2025-10-30T17:00:00+00:00", decision),
        snapshot=snapshot(decision), log=None, executed=None, prices={},
    )
    given.update(changes)
    return score_week(WeekInputs(**given))


# --- the parts of a score ---------------------------------------------------


def test_the_eleven_after_subs_and_the_armband_are_the_whole_score():
    actual = played(p12=(0, 0), p14=(0, 0), p6=(90, 5), p7=(90, 4))
    eleven = eleven_after_subs(LINEUP, POSITIONS, actual)
    assert eleven == sorted([1, 3, 4, 5, 8, 9, 10, 11, 13, 6, 7])
    assert armband_points(12, 13, actual) == 2, "the captain missed, so the vice"
    assert autosub_points(LINEUP, POSITIONS, actual) == 9 * 2 + 5 + 4 + 2


def test_nobody_wears_an_armband_neither_man_played_for():
    assert armband_points(12, 13, played(p12=(0, 0), p13=(0, 0))) == 0


# --- points -----------------------------------------------------------------


def test_points_are_the_fielded_teams_less_hits_in_points():
    scored = week(entry=entry(points=60, cost=8))
    assert (scored["net"], scored["average"], scored["diff"]["points"]) == (52, 20, 32)


def test_the_advised_teams_own_score_takes_hits_as_a_count():
    moved = record(transfers_in=[16, 17], transfers_out=[3, 8], hits=1)
    assert week(moved)["advised"] == 24 - 4


# --- whether the advice was the team fielded --------------------------------


def test_the_team_fielded_as_advised_differs_in_nothing():
    assert week()["differs"] == []


def test_each_kind_of_difference_is_named():
    other = entry(xi=[1, 3, 4, 6, 8, 9, 10, 11, 12, 13, 14], bench=[2, 5, 7, 15], captain=13, vice=12)
    assert week(entry=other)["differs"] == ["eleven", "captain"]
    moved = record(transfers_in=[16], transfers_out=[3])
    assert week(moved)["differs"] == ["squad"]


def test_automatic_subs_are_undone_before_the_elevens_are_compared():
    subbed = entry(xi=[1, 3, 4, 5, 8, 9, 10, 11, 12, 13, 6], bench=[2, 14, 7, 15], subs=[(6, 14)])
    assert week(entry=subbed)["differs"] == []


def test_a_bench_in_another_order_or_another_vice_can_score_differently_too():
    assert week(entry=entry(bench=[2, 7, 6, 15]))["differs"] == ["bench"]
    assert week(entry=entry(vice=14))["differs"] == ["vice"]
    # 6 came on for 14: the order entered is still the advised one.
    subbed = entry(xi=[1, 3, 4, 5, 8, 9, 10, 11, 12, 13, 6], bench=[2, 14, 7, 15], subs=[(6, 14)])
    assert week(entry=subbed)["differs"] == []


def test_an_early_record_is_compared_on_last_weeks_squad():
    early = record(squad_before=None, transfers_in=[16], transfers_out=[3], bench=None)
    assert week(early, before=SQUAD)["differs"] == ["squad"]
    assert week(record(squad_before=None, bench=None), before=SQUAD)["differs"] == []
    assert week(early, before=None)["differs"] is None


# --- the captain ------------------------------------------------------------


def test_the_captain_against_the_dearest_attacker_in_the_team():
    actual = played(p12=(90, 8), p14=(90, 3))
    decision = record()
    scored = week(decision, actual, snapshot=snapshot(decision, price={14: 140, 3: 200}))
    assert scored["diff"]["captain_premium"] == 5, "14 is dearest; 3 costs more but defends"


def test_prices_from_the_players_history_stand_in_for_a_snapshot():
    scored = week(actual=played(p12=(90, 8)), snapshot=None, prices=PRICES)
    assert scored["diff"]["captain_premium"] == 6


def test_one_price_not_known_is_a_dearest_attacker_not_known():
    partly = {pid: price for pid, price in PRICES.items() if pid != 15}
    assert week(snapshot=None, prices=partly)["missing"]["captain_premium"] == "no_price"


def test_the_first_draft_is_not_the_squad_that_started():
    draft = record(initial_draft=True, squad_before=None, transfers_in=SQUAD, solver_actions=None)
    scored = week(draft)
    assert scored["missing"]["captain_premium"] == "draft"
    assert scored["differs"] == []


def test_the_captain_against_the_planners():
    theirs = record(solver_actions=planner(captain=8))
    assert week(theirs, played(p12=(90, 2), p8=(90, 9)))["diff"]["captain_planner"] == -7


@pytest.mark.parametrize("chip", ["free_hit", "wildcard"])
def test_a_planner_with_another_squad_for_the_week_is_not_compared(chip):
    scored = week(record(solver_actions=planner(captain=18, chip=chip)))
    assert scored["missing"]["captain_planner"] == "one_sided_chip"
    assert scored["missing"]["gaffer_planner"] == "one_sided_chip"


# --- the gaffer against the planner -----------------------------------------


def test_the_planners_hits_come_from_its_moves_and_the_free_transfers():
    theirs = record(
        free_transfers=1,
        solver_actions=planner(transfers=[[3, 16], [8, 17], [15, 18]]),
        solver_bench=[2, 6, 7, 18],
    )
    # Same points, but three moves on one free transfer: two hits, eight points.
    assert week(theirs)["diff"]["gaffer_planner"] == 8


def test_a_wildcard_on_both_sides_costs_neither_a_hit():
    both = record(
        chip="wildcard", free_transfers=1, transfers_in=[16, 17], transfers_out=[3, 8], hits=0,
        solver_actions=planner(chip="wildcard", transfers=[[3, 16], [8, 17], [15, 18]]),
        solver_bench=[2, 6, 7, 18],
    )
    assert week(both)["diff"]["gaffer_planner"] == 0


@pytest.mark.parametrize("chip", ["bench_boost", "triple_captain"])
def test_a_chip_one_side_saved_is_not_a_loss(chip):
    theirs = record(solver_actions=planner(chip=chip))
    assert week(theirs, played(p12=(90, 10), p15=(90, 9)))["diff"]["gaffer_planner"] == 0


FREE_HIT = dict(chip="free_hit", freehit_squad=[*range(2, 16), 19], freehit_xi=[19, *XI[1:]])


def test_two_free_hits_match_only_when_the_planners_team_is_known():
    same = record(**FREE_HIT, solver_actions=planner(chip="free_hit"))
    assert week(same)["diff"]["gaffer_planner"] == 0
    other = record(**FREE_HIT, solver_actions=planner(chip="free_hit", captain=14))
    assert week(other)["missing"]["gaffer_planner"] == "planner_team_unknown"
    log = eval_log(other, planner={"captain": 14, "vice": 13, "bench": BENCH, "fh": [*range(2, 16), 19]})
    scored = week(other, played(p14=(90, 7)), log=log)
    assert scored["diff"]["gaffer_planner"] == 2 - 7


# --- transfers against holding ----------------------------------------------


def test_a_transfer_is_scored_against_the_squad_before_it():
    moved = record(transfers_in=[17], transfers_out=[8], hits=1, bench=BENCH)
    # 17 scores 9 where 8 scored 2; the hit costs 4.
    scored = week(moved, played(p17=(90, 9)))
    assert scored["diff"]["transfers"] == 7 - 4
    assert scored["moves"] == 1


def test_a_hold_is_nothing_gained_by_definition():
    scored = week(snapshot=snapshot(record(), xp={15: 9.0}))
    assert scored["diff"]["transfers"] == 0 and scored["moves"] == 0


def test_both_teams_wear_the_weeks_armband():
    # 14 is projected best, so holding would captain him; the week's captain
    # is in both teams, and the armband is not the transfer's doing.
    moved = record(transfers_in=[17], transfers_out=[8])
    scored = week(moved, played(p14=(90, 12)), snapshot=snapshot(moved, xp={14: 9.0}))
    assert scored["diff"]["transfers"] == 0


def test_a_signing_captained_at_once_leaves_the_vice_the_holders_armband():
    moved = record(transfers_in=[17], transfers_out=[12], captain=17)
    scored = week(moved, played(p17=(90, 10)))
    # 17's ten counts twice; holding has 12's two, and 13's two more.
    assert scored["diff"]["transfers"] == 20 - 4


@pytest.mark.parametrize(("chip", "reason"), [("free_hit", "free_hit_week"), ("wildcard", "wildcard_week")])
def test_a_rebuilt_squad_is_not_a_transfer(chip, reason):
    chipped = record(**FREE_HIT) if chip == "free_hit" else record(chip=chip, transfers_in=[17], transfers_out=[8])
    assert week(chipped)["missing"]["transfers"] == reason


def test_moves_already_recorded_count_with_the_verdicts_own():
    # Before the week: 3 and 8. Recorded first: 16 and 17 in, on one free
    # transfer, so one hit. Then the verdict sells 15 for 18, one more.
    solved_from = sorted(set(SQUAD) - {3, 8} | {16, 17})
    decision = record(
        squad_before=solved_from, transfers_in=[18], transfers_out=[15], hits=1, free_transfers=0,
        bench=[2, 6, 7, 18], executed_from=[["scout", "2025-10-28T00:00:00+00:00"]],
    )
    row = make_executed(
        gw=GW, transfers_in=[16, 17], transfers_out=[3, 8], squad_after=solved_from, ft_before=1, ft_after=0,
    )
    scored = week(decision, played(p17=(90, 11)), executed=row)
    assert scored["moves"] == 3
    assert scored["advised"] == 24 + 9 - 8
    assert scored["diff"]["transfers"] == 9 - 8


def test_recorded_moves_with_no_file_are_not_guessed():
    decision = record(executed_from=[["scout", "2025-10-28T00:00:00+00:00"]])
    scored = week(decision)
    assert scored["missing"]["transfers"] == "recorded_moves_unknown"
    assert scored["advised"] is None


# --- chips ------------------------------------------------------------------


def test_a_bench_boost_is_worth_what_the_automatic_subs_would_not_have_brought():
    # 14 misses. Without the chip 6 comes on for him (5); with it all fifteen
    # count. So the chip added 2, 7 and 15, and not 6.
    chipped = record(chip="bench_boost")
    scored = week(chipped, played(p14=(0, 0), p6=(90, 5), p2=(90, 1), p7=(90, 3), p15=(90, 4)))
    assert scored["chip"] == {"name": "bench_boost", "gain": 1 + 3 + 4}


def test_a_triple_captain_is_the_armband_once_more():
    assert week(record(chip="triple_captain"), played(p12=(90, 11)))["chip"]["gain"] == 11
    absent = played(p12=(0, 0), p13=(90, 6))
    assert week(record(chip="triple_captain"), absent)["chip"]["gain"] == 6


def test_a_free_hit_is_set_against_the_standing_squad():
    chipped = record(**FREE_HIT)
    assert week(chipped, played(p19=(90, 9)))["chip"] == {"name": "free_hit", "gain": 7}


def test_one_week_cannot_judge_a_wildcard():
    chipped = record(chip="wildcard", transfers_in=[17], transfers_out=[8])
    assert week(chipped)["chip"] == {"name": "wildcard", "gain": None}


def test_chips_are_in_the_advised_score():
    boosted = week(record(chip="bench_boost"))
    assert boosted["advised"] == 15 * 2 + 2
    assert week(record(chip="triple_captain"))["advised"] == 22 + 4
    assert week()["chip"] is None


# --- projections ------------------------------------------------------------


def test_the_eleven_is_judged_as_picked_with_the_subs_beside_it():
    scored = week(actual=played(p14=(0, 0), p6=(90, 5)))
    assert scored["eleven"] == {"projected": 33.0, "scored": 20, "subs": 25}
    assert scored["diff"]["eleven"] == -13.0


def test_every_projected_player_counts_towards_the_pool():
    # 1 and 2 were projected best and did not play; the rest came in exactly
    # as projected. The order is spoilt for all of them and perfect for those
    # who played.
    xp = {p: float(p) for p in POSITIONS} | {1: 30.0, 2: 31.0}
    actual = {p: (90, p) if p > 2 else (0, 0) for p in POSITIONS}
    pool = week(snapshot=snapshot(record(), xp=xp), actual=actual)["pool"]
    assert pool["n"] == 19 and pool["bias"] == round(-61 / 19, 2)
    assert 0 < pool["order"] < 0.6 and pool["order_played"] == 1.0
    assert pool["fpl"] is None


def eval_log(decision, planner=None, fpl=None, ts="2025-10-30T17:00:00+00:00", seconds=600,
             deadline="2025-10-31T11:00:00+00:00"):
    return {
        "ts": ts, "deadline_at": deadline, "health": {"run_seconds": seconds}, "fpl": fpl or {},
        "planner": planner or {}, "decided": {
            "in": decision["transfers_in"], "out": decision["transfers_out"], "chip": decision["chip"],
            "captain": decision["captain"], "vice": decision["vice"],
        },
    }


def test_fpls_forecast_is_ranked_on_the_same_players():
    decision = record()
    fpl = {str(p): [float(20 - p), 1.0] for p in POSITIONS} | {"19": [None, 1.0]}
    xp = {p: float(p) for p in POSITIONS}
    actual = {p: (90, p) for p in POSITIONS}
    games = dict.fromkeys(POSITIONS, 1) | {18: 2}
    pool = week(snapshot=snapshot(decision, xp=xp), actual=actual, games=games, log=eval_log(decision, fpl=fpl))["pool"]
    assert pool["fpl"] == {"n": 17, "order": -1.0, "ours": 1.0}


# --- minutes ----------------------------------------------------------------


def call(pid, minutes):
    return {"player_id": pid, "expected_minutes": minutes, "reason": "r"}


def test_the_last_call_on_a_player_is_the_one_scored():
    decision = record(adjustments=[call(12, 20.0), call(12, 80.0), call(14, 60.0)], model_minutes={"12": 70.0, "14": None})
    scored = week(decision, played(p12=(90, 2), p14=(50, 1)))
    # His misses: 10 and 10. Everyone at 90: 0 and 40. The model, on 12: 20.
    assert scored["calls"] == {
        "n": 2, "miss": 20.0, "ninety": 40.0, "model_n": 1, "model": 20.0, "own": 10.0,
        "split": {
            "moved": {"n": 1, "own": 10.0, "model": 20.0, "own_sq": 100.0, "model_sq": 400.0},
            "agreed": {"n": 0, "own": 0.0, "model": 0.0, "own_sq": 0.0, "model_sq": 0.0},
        },
    }
    assert scored["diff"]["minutes_ninety"] == 10.0
    assert scored["diff"]["minutes_model"] == 10.0


def test_a_call_moves_the_model_at_five_minutes_and_agrees_with_it_under_that():
    calls = [call(12, 75.0), call(13, 65.0), call(14, 74.9)]
    decision = record(adjustments=calls, model_minutes={"12": 70.0, "13": 70.0, "14": 70.0})
    split = week(decision, played(p12=(90, 2), p13=(90, 2), p14=(60, 2)))["calls"]["split"]
    assert (split["moved"]["n"], split["agreed"]["n"]) == (2, 1)
    assert (split["moved"]["own_sq"], split["moved"]["model_sq"]) == (15.0**2 + 25.0**2, 2 * 20.0**2)
    assert (split["agreed"]["own_sq"], split["agreed"]["model_sq"]) == (222.0, 100.0)


def test_a_week_without_the_models_minutes_is_not_split():
    assert "split" not in week(record(adjustments=[call(12, 80.0)]))["calls"]


def test_a_double_or_blank_gameweek_is_no_test_of_a_minutes_call():
    decision = record(adjustments=[call(12, 80.0), call(14, 60.0)])
    scored = week(decision, games=dict.fromkeys(POSITIONS, 1) | {12: 2, 14: 0})
    assert scored["calls"] is None and scored["missing"]["minutes_ninety"] == "no_calls"


def test_minutes_from_before_the_model_was_kept_are_missing_not_guessed():
    scored = week(record(adjustments=[call(12, 80.0)]))
    assert scored["diff"]["minutes_ninety"] == -10.0
    assert scored["missing"]["minutes_model"] == "no_model_minutes"


# --- which records count ----------------------------------------------------


def test_a_snapshot_of_another_decision_is_not_used():
    other = snapshot(record(captain=14))
    scored = week(snapshot=other)
    assert scored["missing"]["eleven"] == "no_projection" and scored["pool"] is None


@pytest.mark.parametrize(
    "changes",
    [{"ts": "2025-10-31T10:55:00+00:00"}, {"deadline": "2025-10-30T17:05:00+00:00"}],
    ids=["ran-past", "deadline-came-first"],
)
def test_a_log_still_running_at_the_deadline_is_not_used(changes):
    decision = record()
    fpl = {str(p): [1.0, 1.0] for p in POSITIONS}
    assert week(log=eval_log(decision, fpl=fpl, **changes))["pool"]["fpl"] is None
    assert week(log=eval_log(decision, fpl=fpl))["pool"]["fpl"] is not None


def test_a_log_of_another_decision_is_not_used():
    fpl = {str(p): [1.0, 1.0] for p in POSITIONS}
    assert week(log=eval_log(record(captain=14), fpl=fpl))["pool"]["fpl"] is None


def test_a_week_with_no_verdict_still_has_its_points():
    scored = week(verdict=None, snapshot=None)
    assert scored["diff"] == {"points": 4}
    assert set(scored["missing"]) == set(sc.MEASURES) - {"points"}
    assert set(scored["missing"].values()) == {"no_verdict"}


def test_an_early_record_scores_what_it_can():
    early = record(squad_before=None, bench=None, solver_bench=None)
    scored = week(early, snapshot=None, prices=PRICES)
    assert set(scored["diff"]) == {"points", "captain_premium", "captain_planner"}
    assert scored["missing"]["gaffer_planner"] == "no_lineup"
    assert scored["missing"]["transfers"] == "no_projection"


def test_every_reason_is_one_the_page_has_words_for():
    for decision in (record(squad_before=None, bench=None), record(**FREE_HIT), record(chip="wildcard")):
        for pieces in ({}, {"snapshot": None}, {"verdict": None}):
            assert set(week(decision, **pieces)["missing"].values()) <= set(sc.REASONS)


def test_a_week_is_json_and_does_not_touch_its_records():
    import json

    decision = record(adjustments=[call(12, 80.0)])
    kept = copy.deepcopy(decision)
    json.dumps(week(decision), allow_nan=False)
    assert decision == kept


# --- what the weeks add up to -----------------------------------------------


def test_seven_weeks_are_too_early_whatever_they_say():
    assert standing([5.0, 6.0, 5.0, 6.0, 5.0, 6.0, 5.0]).verdict == sc.TOO_EARLY


def test_eight_clear_weeks_are_better_or_worse():
    values = [5.0, 6.0, 5.0, 6.0, 5.0, 6.0, 5.0, 6.0]
    assert standing(values).verdict == sc.BETTER
    assert standing([-v for v in values]).verdict == sc.WORSE


def test_a_range_clear_of_zero_at_95_alone_is_only_leaning():
    # Mean 1, sd 1.195: 99% is ±1.48, 95% is ±1.00 short of it.
    values = [0.0, 2.2, 0.0, 2.2, 0.0, 2.2, 0.2, 2.0]
    found = standing(values)
    assert found.low < 0 < found.high
    assert found.verdict == sc.LEANING_BETTER
    assert standing([-v for v in values]).verdict == sc.LEANING_WORSE


def test_weeks_that_never_differ_are_no_difference():
    found = standing([0.0] * 10)
    assert (found.mean, found.low, found.high, found.verdict) == (0.0, 0.0, 0.0, sc.NO_DIFFERENCE)
    assert found.differed == 0


def test_the_range_is_the_textbooks():
    # Ten values, mean 2, sd sqrt(10/9): half = 3.250 * sd / sqrt(10).
    found = standing([1.0, 3.0] * 5)
    assert (found.weeks, found.total, found.mean) == (10, 20.0, 2.0)
    assert round(found.high - 2.0, 3) == round(3.250 * (10 / 9) ** 0.5 / 10 ** 0.5, 3)


def test_no_weeks_at_all_is_none():
    assert standing([]) is None
    one = standing([3.0])
    assert one.low is None and one.verdict == sc.TOO_EARLY
