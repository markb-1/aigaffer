"""The wildcard row: what playing the wildcard this gameweek adds over the
window, priced off the sweep's own board (:func:`aigaffer.solver.plans.sweep_plans`).

The stubbed tests pin down the wiring: the sweep's unpinned solve is one side,
one more solve pinned to the other side is the other, nothing extra reaches
the shortlist, and every way the row cannot be priced fairly is a status, not
a figure. The last tests run the real solver on small invented boards.
"""

import pytest

from aigaffer.chips import WILDCARD, HeldChip, whole_season
from aigaffer.solver import plans as plans_module
from aigaffer.solver.multiweek import PlannedMove, PlannedPath
from aigaffer.solver.optimizer import Plan, Week1Lock
from aigaffer.solver.plans import (
    ERROR,
    LOCKED,
    NO_ANSWER,
    NO_WINDOW,
    NOT_HELD,
    PRICED,
    SWEEP_TIME_LIMIT,
    UNPROVEN,
    generate_plans,
    sweep_plans,
)
from tests.test_multiweek import DECAY, SQUAD as SPINE_SQUAD, six_arrivals, spine

SQUAD = list(range(1, 16))
PLAYERS = {"players": "stand-in"}
XP = {"xp": "stand-in"}
EVENTS = [10, 11, 12]
WC = whole_season(WILDCARD)


def _plan(transfers: int, objective: float, *, week1="none", moves=(), proven=True) -> Plan:
    into = list(range(101, 101 + transfers))
    path = PlannedPath(
        moves=list(moves),
        objective=objective,
        weekly_xp={event: objective / len(EVENTS) for event in EVENTS},
        week1_chip=week1,
        proven=proven,
    )
    return Plan(
        squad=SQUAD[transfers:] + into,
        xi=[],
        transfers_in=into,
        transfers_out=SQUAD[:transfers],
        hits=0,
        xp_total=objective,
        objective=objective,
        path=path,
    )


def _stub(monkeypatch, answers: dict) -> list[dict]:
    """Answer each solve from ``answers``, keyed by the pinned opening count,
    "free" for the sweep's unpinned solve, and ("pin", played) for the
    wildcard row's pinned solve. A value that is an exception is raised."""
    calls: list[dict] = []

    def fake(*args, forced_first_transfers=None, pin_chip=None, **kwargs):
        calls.append({"forced": forced_first_transfers, "pin": pin_chip, **kwargs})
        if pin_chip is not None:
            key = ("pin", pin_chip[1])
        elif forced_first_transfers is None:
            key = "free"
        else:
            key = forced_first_transfers
        answer = answers[key]
        if isinstance(answer, Exception):
            raise answer
        return None if answer is None else (answer, answer.path)

    monkeypatch.setattr(plans_module, "optimize_path", fake)
    return calls


def _sweep(**overrides):
    kwargs = dict(
        projections_events=EVENTS, decay=0.9, held_chips=WC, price_wildcard=True,
    )
    kwargs.update(overrides)
    return sweep_plans(PLAYERS, XP, SQUAD, 25, 1, **kwargs)


def _counts(objective=lambda n: 100.0 + n) -> dict:
    return {n: _plan(n, objective(n)) for n in range(4)}


# ------------------------------------------------------------------ the pair


def test_an_unpinned_answer_without_the_wildcard_is_off_and_one_solve_prices_on(monkeypatch):
    answers = _counts()
    answers["free"] = _plan(2, 104.0, moves=[PlannedMove(11, [], [], 0, chip=WILDCARD)])
    answers[("pin", True)] = _plan(9, 99.0, week1=WILDCARD)
    calls = _stub(monkeypatch, answers)

    row = _sweep().wildcard

    pinned = [call for call in calls if call["pin"] is not None]
    assert [call["pin"] for call in pinned] == [(WILDCARD, True)]
    assert pinned[0]["time_limit"] == SWEEP_TIME_LIMIT
    assert pinned[0]["held_chips"] == WC and pinned[0]["decay"] == 0.9
    assert row.status == PRICED
    assert row.value == pytest.approx(99.0 - 104.0)
    assert row.raw == row.value
    assert (row.on_objective, row.off_objective) == (99.0, 104.0)
    assert row.extra_side == "on"
    # The off side plays it in GW11: the row is "now vs later".
    assert row.later_week == 11
    assert row.events == tuple(EVENTS)


def test_an_unpinned_answer_that_wildcards_is_on_and_one_solve_prices_off(monkeypatch):
    answers = _counts()
    answers["free"] = _plan(9, 120.0, week1=WILDCARD)
    answers[("pin", False)] = _plan(1, 103.5)
    calls = _stub(monkeypatch, answers)

    row = _sweep().wildcard

    assert [call["pin"] for call in calls if call["pin"] is not None] == [(WILDCARD, False)]
    assert row.status == PRICED
    assert row.value == pytest.approx(120.0 - 103.5)
    assert row.extra_side == "off"
    assert row.later_week is None


def test_the_extra_solve_never_reaches_the_shortlist(monkeypatch):
    answers = _counts()
    answers["free"] = _plan(2, 104.0)
    # Better than anything the sweep found: were it shortlisted, it would be
    # recommended, and the row would have changed the decision.
    answers[("pin", True)] = _plan(9, 500.0, week1=WILDCARD)
    _stub(monkeypatch, answers)
    with_row = _sweep().plans
    without = generate_plans(
        PLAYERS, XP, SQUAD, 25, 1, projections_events=EVENTS, decay=0.9, held_chips=WC,
    )

    assert [p.objective for p in with_row] == [p.objective for p in without]
    assert 500.0 not in [p.objective for p in with_row]


def test_the_record_carries_the_basis_and_both_sides():
    from aigaffer.solver.plans import WildcardNow

    record = WildcardNow(
        value=-2.0, raw=-2.0, status=UNPROVEN, later_week=15, events=(14, 15),
        on_objective=10.0, off_objective=12.0, on_proven=False, off_proven=True,
        extra_side="on", seconds=20.04,
    ).record()

    assert record["basis"] == "window"
    assert record["raw"] == record["value"] == -2.0 and record["status"] == UNPROVEN
    assert record["later_week"] == 15 and record["events"] == [14, 15]
    assert record["seconds"] == 20.0


# -------------------------------------------------------------- degrade paths


def test_an_unproven_extra_solve_is_still_priced_and_marked_unproven(monkeypatch):
    answers = _counts()
    answers["free"] = _plan(2, 104.0)
    answers[("pin", True)] = _plan(9, 110.0, week1=WILDCARD, proven=False)
    _stub(monkeypatch, answers)

    row = _sweep().wildcard

    assert row.status == UNPROVEN
    assert row.value == row.raw == pytest.approx(6.0)
    assert (row.on_proven, row.off_proven) == (False, True)


def test_an_unproven_unpinned_solve_still_prices_the_raw_figure(monkeypatch):
    answers = _counts()
    answers["free"] = _plan(2, 104.0, proven=False)
    answers[("pin", True)] = _plan(9, 101.0, week1=WILDCARD)
    calls = _stub(monkeypatch, answers)

    row = _sweep().wildcard

    assert any(call["pin"] is not None for call in calls)
    assert row.status == UNPROVEN
    assert row.value == row.raw == pytest.approx(-3.0)
    assert (row.on_proven, row.off_proven) == (True, False)


def test_an_unproven_side_takes_the_best_plan_the_sweep_found_on_that_side(monkeypatch):
    # The live GW14 shape: the unpinned solve stops on its time limit with an
    # incumbent (262.0) worse than the roll a pinned count already found
    # (268.3). Both are plans that do not wildcard now, so the off side is the
    # better of them — measured against the incumbent alone, a wildcard now
    # (266.5) would look 4.5 better than a plan the sweep recommends.
    answers = {0: _plan(0, 268.3), 1: _plan(1, 266.8), 2: _plan(2, 267.3), 3: _plan(3, 266.4)}
    answers["free"] = _plan(5, 262.0, proven=False)
    answers[("pin", True)] = _plan(9, 266.5, week1=WILDCARD)
    _stub(monkeypatch, answers)

    row = _sweep().wildcard

    assert row.off_objective == 268.3
    assert row.value == pytest.approx(266.5 - 268.3)
    # Still rough: the solve that covers every plan without it was not proven.
    assert row.status == UNPROVEN and not row.off_proven


def test_a_pinned_count_that_wildcards_can_lift_the_on_side(monkeypatch):
    answers = _counts()
    answers[3] = _plan(3, 130.0, week1=WILDCARD)
    answers["free"] = _plan(5, 104.0)
    answers[("pin", True)] = _plan(9, 120.0, week1=WILDCARD, proven=False)
    _stub(monkeypatch, answers)

    row = _sweep().wildcard

    assert row.on_objective == 130.0
    # Count 3 wildcards, so it is not an off-side plan: off is the best of the rest.
    assert row.off_objective == 104.0


def test_no_answer_from_the_extra_solve_is_unavailable(monkeypatch):
    answers = _counts()
    answers["free"] = _plan(2, 104.0)
    answers[("pin", True)] = None
    _stub(monkeypatch, answers)

    row = _sweep().wildcard

    assert row.status == NO_ANSWER and row.value is None and row.raw is None


def test_no_unpinned_answer_is_unavailable_without_an_extra_solve(monkeypatch):
    answers = _counts()
    answers["free"] = None
    calls = _stub(monkeypatch, answers)

    row = _sweep().wildcard

    assert row.status == NO_ANSWER and row.raw is None
    assert all(call["pin"] is None for call in calls)


@pytest.mark.parametrize(
    "held",
    [(), (HeldChip(WILDCARD, 11, 19),)],
    ids=["not held", "not playable this week"],
)
def test_a_wildcard_not_playable_this_week_is_unavailable_without_a_solve(monkeypatch, held):
    calls = _stub(monkeypatch, _counts())

    row = _sweep(held_chips=held).wildcard

    assert row.status == NOT_HELD and row.value is None and row.raw is None
    assert all(call["pin"] is None and call["forced"] is not None for call in calls)


def test_a_recorded_week_is_unavailable_without_a_pinned_solve(monkeypatch):
    answers = _counts()
    answers["free"] = _plan(2, 104.0)
    calls = _stub(monkeypatch, answers)
    lock = Week1Lock(keep=frozenset({101}), shun=frozenset({1}), hold=False, free=False)

    row = _sweep(lock=lock).wildcard

    assert row.status == LOCKED and row.raw is None
    assert all(call["pin"] is None for call in calls)


def test_the_single_week_planner_has_no_row(monkeypatch):
    monkeypatch.setattr(
        plans_module, "optimize",
        lambda *a, **k: Plan(SQUAD, [], [], [], 0, 50.0, 50.0),
    )
    calls = _stub(monkeypatch, {})

    row = _sweep(planner="single").wildcard

    assert row.status == NO_WINDOW and row.raw is None
    assert calls == []


def test_a_window_that_fell_back_to_the_single_week_solver_has_no_row(monkeypatch):
    monkeypatch.setattr(
        plans_module, "optimize",
        lambda *a, **k: Plan(SQUAD, [], [], [], 0, 50.0, 50.0),
    )
    answers = {n: None for n in range(4)}
    answers["free"] = None
    _stub(monkeypatch, answers)

    sweep = _sweep()

    assert sweep.plans  # the fallback still answers the week
    assert sweep.wildcard.status == NO_WINDOW


def test_a_pricing_that_raises_is_an_error_status_and_the_plans_still_come_back(monkeypatch, capsys):
    answers = _counts()
    answers["free"] = _plan(2, 104.0)
    answers["free"] = _plan(5, 104.0)
    answers[("pin", True)] = RuntimeError("cbc fell over")
    _stub(monkeypatch, answers)

    sweep = _sweep()

    assert sweep.wildcard.status == ERROR and sweep.wildcard.raw is None
    assert [p.objective for p in sweep.plans][0] == 104.0
    assert "wildcard row skipped: RuntimeError" in capsys.readouterr().err


def test_generate_plans_never_prices_the_row(monkeypatch):
    answers = _counts()
    answers["free"] = _plan(2, 104.0)
    calls = _stub(monkeypatch, answers)

    generate_plans(PLAYERS, XP, SQUAD, 25, 1, projections_events=EVENTS, held_chips=WC)

    assert all(call["pin"] is None for call in calls)


# ---------------------------------------------------------- the real solver


def _zero_bars(events):
    return {chip.id: {event: 0.0 for event in events} for chip in WC}


def test_a_wildcard_that_rebuilds_a_bad_squad_is_worth_plenty(capsys):
    # Six men worth 20 a week from this gameweek on, against a bank of one
    # free transfer: the wildcard signs all six now, without a hit.
    events = [5, 6, 7, 8]
    players, projections = six_arrivals(events, opening=20.0)

    sweep = sweep_plans(
        players, projections, SPINE_SQUAD, 0, 1,
        projections_events=events, decay=DECAY, held_chips=WC,
        bars=_zero_bars(events), price_wildcard=True,
    )

    row = sweep.wildcard
    assert row.status == PRICED, row
    assert row.value > 4.0
    assert "solver: window wildcard " in capsys.readouterr().err


def test_a_squad_that_is_already_right_gains_nothing_from_a_wildcard():
    events = [5, 6, 7]
    players, projections = spine(events)

    row = sweep_plans(
        players, projections, SPINE_SQUAD, 0, 1,
        projections_events=events, decay=DECAY, held_chips=WC,
        bars=_zero_bars(events), price_wildcard=True,
    ).wildcard

    assert row.status == PRICED, row
    assert row.value <= 0.05


def test_a_baseline_that_wildcards_later_makes_now_the_worse_week():
    # The same six men, worth nothing until the second gameweek: the best plan
    # wildcards then, and the row says playing it now is worse than that, and
    # names the week it is being compared with.
    events = [5, 6, 7, 8]
    players, projections = six_arrivals(events)

    sweep = sweep_plans(
        players, projections, SPINE_SQUAD, 0, 1,
        projections_events=events, decay=DECAY, held_chips=WC,
        bars=_zero_bars(events), price_wildcard=True,
    )

    row = sweep.wildcard
    assert row.status == PRICED, row
    assert row.later_week == 6
    assert row.value < 0
    # The row agrees with the plan: the recommendation holds the wildcard.
    best = max(sweep.plans, key=lambda plan: plan.objective)
    assert best.path.week1_chip != WILDCARD
    assert best.objective == pytest.approx(row.off_objective)
