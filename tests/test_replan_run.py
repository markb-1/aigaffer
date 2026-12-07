"""The re-plan after the decision, through the whole pipeline.

The pipeline universe of tests/test_orchestrator.py, with the solve's pick
doctored to have been built for a free hit this week — the GW15 shape — and the
window's one extra solve (``solve_window``) stubbed with a plan built for no
chip this week. Nothing here solves a window for real.
"""

from dataclasses import replace

import pytest

from aigaffer import orchestrator
from aigaffer.manager.agent import NOT_REPLANNED, REPLANNED
from aigaffer.store import Store
from tests.test_orchestrator import (
    PAST_THE_FLOOR,
    config,
    decided,
    gaffer_cfg,
    make_client,
    pipeline_routes,
    stub_gaffer,
    unavailable,
)

BOARD = {"board": "stub"}
REPLANNED_NET = 999.0


@pytest.fixture
def fh_pick(monkeypatch):
    """The solve's pick plays a free hit this week, on a board that can be
    re-asked."""
    real = orchestrator.solve

    def built_for_a_free_hit(inputs, projections, cfg, selling_prices=None, calendar=None, **kwargs):
        solved = real(inputs, projections, cfg, selling_prices, calendar, **kwargs)
        assert solved.choice.path is not None, "the fixture's window answers"
        path = replace(solved.choice.path, week1_chip="free_hit")
        choice = replace(solved.choice, path=path)
        plans = [choice if plan is solved.choice else plan for plan in solved.plans]
        return replace(solved, choice=choice, plans=plans, board=BOARD)

    monkeypatch.setattr(orchestrator, "solve", built_for_a_free_hit)


def no_chip_twin(plan, objective=REPLANNED_NET):
    from aigaffer.solver.multiweek import PlannedMove

    # Its own road: the free hit it did not play now, later on.
    path = replace(
        plan.path, week1_chip="none", proven=True,
        moves=[PlannedMove(event=4, transfers_in=[], transfers_out=[], hits=0, chip="free_hit")],
    )
    twin = replace(plan, objective=objective, path=path)
    return twin, path


def run(tmp_path, monkeypatch, decide, answer_for=None, error=None, **cfg):
    """One deadline run; the report, the record and the stub's calls."""
    calls: list = []
    if decide is not None:
        gaffer = stub_gaffer(monkeypatch, decide)
        settings = gaffer_cfg(tmp_path, **cfg)
    else:
        gaffer = None
        settings = config(state_dir=tmp_path / "state", **cfg)

    def fake(board, *, count=None, pin_chip=None, time_limit=45, label=None):
        calls.append((board, pin_chip, time_limit))
        if error is not None:
            raise error
        consult = gaffer.consults[0] if gaffer is not None and gaffer.consults else None
        return answer_for(consult) if answer_for is not None else None

    monkeypatch.setattr(orchestrator, "solve_window", fake)
    store = Store(tmp_path / "aigaffer.db")
    report = orchestrator.run_pipeline(
        settings, make_client(pipeline_routes()), store, "deadline", send=False,
        now=PAST_THE_FLOOR,
    )
    return report, store.decision(2, "deadline"), calls


def roll_twin(consult):
    return no_chip_twin(consult.solve0.choice)


# --- a fallback is re-planned wholesale -------------------------------------------


def test_a_fallback_over_a_free_hit_pick_is_re_planned_without_the_chip(fh_pick, monkeypatch, tmp_path):
    report, record, calls = run(tmp_path, monkeypatch, unavailable, roll_twin)

    assert calls == [(BOARD, ("none", True), orchestrator.REPLAN_TIME_LIMIT)]
    assert record["chip"] == "none"
    assert record["week1_chip"] == "none"
    assert record["objective"] == REPLANNED_NET
    assert record["replan"]["status"] == REPLANNED
    assert record["replan"]["adopted"] == "fallback"
    assert record["replan"]["where"] == "after"
    # The solver's own answer still says what it would have played.
    assert record["solver_actions"]["chip"] == "free_hit"
    assert "not re-planned" not in report
    assert f"{REPLANNED_NET:.1f} net  <- recommended (re-planned for this week's chip)" in report
    assert "chip now: Free Hit (not played)  (same moves, as first planned)" in report
    # The fallback leaves the chip to the owner, and says the solver wanted it.
    assert any("the solver's plan played the Free Hit" in check["text"] for check in record["checks"])
    assert "## Checks" in report


def test_out_of_run_time_it_is_not_re_planned_and_prints_no_stale_net(fh_pick, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(orchestrator, "REPLAN_BY_SECONDS", 0)

    report, record, calls = run(tmp_path, monkeypatch, unavailable, roll_twin)

    assert calls == []
    assert record["replan"]["status"] == NOT_REPLANNED
    assert record["replan"]["reason"] == "out of run time"
    assert record["week1_chip"] == "free_hit"
    assert "net not re-planned" in report
    assert any(check["id"] == "C2" for check in record["checks"])
    out = capsys.readouterr().out
    assert "re-plan skipped: out of run time" in out
    assert orchestrator.NOT_CURRENT in out


def test_a_re_plan_that_fails_is_not_re_planned(fh_pick, monkeypatch, tmp_path, capsys):
    report, record, calls = run(
        tmp_path, monkeypatch, unavailable, roll_twin, error=RuntimeError("cbc said no")
    )

    assert len(calls) == 1
    assert record["replan"]["status"] == NOT_REPLANNED
    assert "cbc said no" not in report and "cbc said no" not in str(record)
    assert "re-plan skipped: RuntimeError" in capsys.readouterr().out
    assert "net not re-planned" in report


def test_a_re_plan_with_no_answer_is_not_re_planned(fh_pick, monkeypatch, tmp_path):
    report, record, calls = run(tmp_path, monkeypatch, unavailable, lambda consult: None)

    assert record["replan"]["status"] == NOT_REPLANNED
    assert "net not re-planned" in report


# --- a gaffer's decision the conversation could not re-plan -----------------------


def declines(consult):
    return decided(consult, plan=consult.solve0.choice)


def test_a_late_decline_with_the_same_opening_is_adopted(fh_pick, monkeypatch, tmp_path):
    report, record, calls = run(tmp_path, monkeypatch, declines, roll_twin)

    assert record["replan"]["status"] == REPLANNED
    assert record["replan"]["adopted"] == "same_moves"
    assert record["objective"] == REPLANNED_NET


def test_a_late_decline_with_another_opening_keeps_his_moves_not_re_planned(fh_pick, monkeypatch, tmp_path):
    def other(consult):
        twin, _ = no_chip_twin(consult.solve0.choice)
        moved = next(
            p for p in consult.solve0.plans
            if set(p.transfers_in) != set(consult.solve0.choice.transfers_in)
        )
        return replace(twin, squad=moved.squad, transfers_in=moved.transfers_in,
                       transfers_out=moved.transfers_out), twin.path

    report, record, calls = run(tmp_path, monkeypatch, declines, other)

    assert record["replan"]["status"] == NOT_REPLANNED
    assert record["replan"]["reason"] == "the re-planned opening is not the gaffer's"
    assert "net not re-planned" in report


def test_a_decision_the_conversation_already_re_planned_is_not_solved_again(fh_pick, monkeypatch, tmp_path):
    def spent(consult):
        decision = declines(consult)
        return replace(decision, replan_spent=True, replan={"status": NOT_REPLANNED, "where": "conversation"})

    report, record, calls = run(tmp_path, monkeypatch, spent, roll_twin)

    assert calls == []
    assert record["replan"] == {"status": NOT_REPLANNED, "where": "conversation"}


def test_a_decision_that_plays_its_plans_chip_is_left_alone(fh_pick, monkeypatch, tmp_path):
    def plays(consult):
        return decided(consult, plan=consult.solve0.choice, chip="free_hit", justification="x" * 10)

    report, record, calls = run(tmp_path, monkeypatch, plays, roll_twin)

    assert calls == []
    assert "replan" not in record
    assert record["week1_chip"] == "free_hit" == record["chip"]
    assert "GW2: Free Hit (this week)" in report


# --- no manager -----------------------------------------------------------------


def test_with_no_manager_the_pick_plays_its_chip_and_the_road_ahead_says_so(fh_pick, monkeypatch, tmp_path):
    report, record, calls = run(tmp_path, monkeypatch, None, roll_twin)

    assert calls == []
    assert record["chip"] == "free_hit"
    assert "GW2: Free Hit (this week)" in report
    assert "chip now: Free Hit" in report
    assert "replan" not in record


def test_an_ordinary_week_keeps_its_record_shape(monkeypatch, tmp_path):
    # No chip anywhere: no replan, no checks keys; week1_chip is "none".
    report, record, calls = run(tmp_path, monkeypatch, None)

    assert calls == []
    assert "replan" not in record and "checks" not in record
    assert record.get("week1_chip") in (None, "none")
    assert "## Checks" not in report


# --- the plan adopted is the plan the snapshot calls chosen ------------------------


def snapshot(tmp_path):
    from aigaffer.detailed.snapshot import load_snapshots

    (snap,) = load_snapshots(tmp_path / "state", 2)
    return snap


def chosen(snap):
    return snap["plans"][snap["chosen"]]


@pytest.mark.parametrize("decide", [unavailable, declines])
def test_an_adopted_re_plan_is_the_snapshots_chosen_plan(fh_pick, monkeypatch, tmp_path, decide):
    report, record, calls = run(tmp_path, monkeypatch, decide, roll_twin)

    plan = chosen(snapshot(tmp_path))
    assert record["replan"]["status"] == REPLANNED
    assert plan["net"] == REPLANNED_NET
    assert plan["week1_chip"] == "none"
    assert not plan.get("stale")
    assert plan["resolved"] is True


def test_the_phones_road_ahead_reads_the_adopted_re_plan(fh_pick, monkeypatch, tmp_path):
    from aigaffer import weekplan

    run(tmp_path, monkeypatch, unavailable, roll_twin)

    text = weekplan._road_and_chips(snapshot(tmp_path))
    assert "GW4: Free Hit" in text
