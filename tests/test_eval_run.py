"""The evaluation log through the whole pipeline: when it is written, what it
says about the week that was sent, and that no failure of it reaches a report,
a text or the decision record.

The universe and the gaffer's stub are tests/test_orchestrator.py's.
"""

import json
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from aigaffer import evallog, orchestrator, runhealth
from aigaffer.detailed.snapshot import load_snapshots
from aigaffer.news_ledger import ledger_path
from aigaffer.store import Store
from tests.fixtures import PICKS_15_IDS, PICKS_PATH, make_client, make_executed, pipeline_routes
from tests.test_manager_agent import Block, FakeClient, reply, text
from tests.test_orchestrator import (
    DEADLINE,
    FH_SQUAD,
    FH_XI,
    GRANT,
    TOKEN,
    config,
    decided,
    gaffer_cfg,
    lineup_for,
    stub_gaffer,
    unavailable,
)

BEFORE = DEADLINE - timedelta(hours=10)
GW = 2


class Ran:
    """One run and everything it left behind."""

    def __init__(self, root, report, sent, gaffer):
        self.root, self.report, self.sent, self.gaffer = root, report, sent, gaffer
        self.path = evallog.eval_path(root / "state", GW)

    @property
    def eval(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def decision(self, mode="deadline") -> dict:
        return Store(self.root / "aigaffer.db").decision(GW, mode)

    @property
    def snapshot(self) -> dict:
        return load_snapshots(self.root / "state", GW)[-1]


@pytest.fixture
def run(monkeypatch, tmp_path):
    sent: list[str] = []
    monkeypatch.setattr(orchestrator, "send_report", lambda *args, **_: sent.append(args[2]))

    def one(decide=decided, mode="deadline", now: datetime = BEFORE, name="run", routes=None, ledger=None, entered=None, **kwargs):
        sent.clear()
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        if ledger is not None:
            path = ledger_path(root / "state")
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(ledger), encoding="utf-8")
        phone = dict(telegram_token=TOKEN, telegram_chat_id="42")
        if decide is None:
            gaffer, cfg = None, config(state_dir=root / "state", **phone)
        else:
            gaffer, cfg = stub_gaffer(monkeypatch, decide), gaffer_cfg(root, **phone)
        store = Store(root / "aigaffer.db")
        if entered is not None:
            store.save_executed(entered)
        report = orchestrator.run_pipeline(
            cfg, make_client(routes or pipeline_routes()), store, mode,
            now=now, **kwargs,
        )
        return Ran(root, report, list(sent), gaffer)

    return one


def call(pid, minutes):
    return {"player_id": pid, "expected_minutes": minutes, "reason": "news (club)"}


def re_solved(consult, first=20.0, then=None):
    """He writes Grant down, re-solves, keeps the solver's answer, and may
    then change the number without solving again."""
    solved, adjusted = consult.resolver({GRANT: first})
    registry = dict(enumerate([*consult.solve0.plans, *solved.plans]))
    calls = [call(GRANT, first)] + ([] if then is None else [call(GRANT, then)])
    return replace(
        decided(consult, plan=solved.choice), lineup=solved.lineup,
        captain=solved.lineup.captain, vice=solved.lineup.vice, projections=adjusted,
        adjustments=calls[:1], unapplied=calls[1:], record=calls, registry=registry,
    )


def found(minutes, quoted="2026-08-20"):
    return {**call(GRANT, minutes), "category": "doubt", "tier": 2, "quote_date": quoted,
            "source": "paper", "return_gw": None}


def with_news(consult, then=None):
    """``re_solved``, his record as the conversation keeps it, and the plan the
    re-solve ranked first."""
    decision = re_solved(consult, 20.0, then)
    record = [found(20.0)] + ([] if then is None else [found(then)])
    return replace(decision, record=record, solver_top=decision.plan)


def earlier_entry(minutes, quoted="2026-08-20"):
    """The ledger as the scout left it."""
    return {str(GRANT): {
        "player_id": GRANT, "gw": GW, "category": "doubt", "expected_minutes": minutes, "tier": 2,
        "quote_date": quoted, "source": "paper", "note": "n", "return_gw": None,
        "checked_at": (BEFORE - timedelta(hours=20)).isoformat(), "run": "scout",
        "fpl": {"status": "a", "chance_of_playing_next_round": None, "news": "", "news_added": None},
    }}


def overruled(consult):
    """The solver's own plan, with a captain and a vice it would not pick."""
    return decided(consult, plan=consult.solve0.choice)


# --- when it is written -----------------------------------------------------


def test_a_deadline_run_writes_the_file(run):
    ran = run()
    assert ran.eval["gw"] == GW and ran.eval["ts"] == BEFORE.isoformat()
    assert ran.eval["source"] == "manager"
    assert ran.eval["snapshot"] == ran.snapshot["ts"]
    assert ran.eval["chosen"] == ran.snapshot["chosen"]
    assert set(ran.eval["plans"]) == {str(pid) for pid in ran.snapshot["plans"]}
    assert set(ran.eval["fpl"]) == {str(pid) for pid in ran.snapshot["players"]}


def test_a_week_with_no_gaffer_is_logged_too(run):
    ran = run(decide=None)
    assert ran.eval["source"] == "solver" and ran.eval["calls"] == {}
    sheet = ("in", "out", "chip", "captain", "vice", "bench")
    assert {k: ran.eval["decided"][k] for k in sheet} == {k: ran.eval["planner"][k] for k in sheet}


@pytest.mark.parametrize("mode", ["early", "scout", "reminder"])
def test_no_other_run_writes_one(run, mode):
    assert not run(mode=mode).path.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"save": False, "send": False},
        {"overtaken": lambda gw, mode: True},
        {"decide": unavailable},  # ten hours out, so withheld for another tick
        {"now": DEADLINE},
        {"now": DEADLINE + timedelta(hours=1)},
    ],
    ids=["dry", "overtaken", "withheld", "on-the-deadline", "past-it"],
)
def test_a_run_that_is_not_the_weeks_word_writes_none(run, kwargs):
    assert not run(**kwargs).path.exists()


def test_a_draft_writes_none(run):
    routes = pipeline_routes()
    del routes[PICKS_PATH]
    assert not run(decide=None, routes=routes).path.exists()


def test_it_waits_for_the_phone_and_not_for_the_reasons(run, monkeypatch):
    order = []
    monkeypatch.setattr(orchestrator, "send_report", lambda *a, **k: order.append("phone"))
    real = orchestrator.write_eval
    monkeypatch.setattr(orchestrator, "write_eval", lambda *a: (order.append("eval"), real(*a)))
    monkeypatch.setattr(orchestrator, "_add_reasons", lambda *a: order.append("reasons"))
    run()
    assert order == ["phone", "eval", "reasons", "eval"]


def test_the_second_write_changes_health_alone(run, monkeypatch):
    written = []
    real = orchestrator.write_eval
    monkeypatch.setattr(
        orchestrator, "write_eval",
        lambda directory, gw, record: (written.append(json.dumps(record)), real(directory, gw, record)),
    )
    talk = reply(text("no tool call"), stop="end_turn")
    talk.usage = Block(input_tokens=50, output_tokens=5)
    monkeypatch.setattr(
        "aigaffer.manager.detailed_writer.build_review_client", lambda cfg: FakeClient([talk, talk])
    )
    ran = run()
    first, second = map(json.loads, written)
    assert "reasons" not in first["health"]["tokens"]
    assert second["health"]["tokens"]["reasons"] == {
        "requests": 2, "in": 100, "cache_write": 0, "cache_read": 0, "out": 10,
    }
    assert {**first, "health": None} == {**second, "health": None}
    assert ran.eval == second


# --- what it says -----------------------------------------------------------


def test_the_planner_is_what_the_solver_chose_before_he_was_asked(run):
    ran = run(decide=lambda consult: re_solved(consult, first=0.0))
    record, planner = ran.decision(), ran.eval["planner"]
    solver = record["solver_actions"]
    assert [list(pair) for pair in zip(planner["out"], planner["in"])] == solver["transfers"]
    assert (planner["captain"], planner["vice"], planner["chip"]) == (
        solver["captain"], solver["vice"], solver["chip"],
    )
    assert planner["bench"] == record["solver_bench"]
    solve0 = ran.gaffer.consults[0].solve0
    assert planner["plan"] == next(i for i, p in enumerate(solve0.plans) if p is solve0.choice)


def test_decided_is_his_armbands_where_the_plan_has_the_solvers(run):
    ran = run(decide=overruled)
    record, log = ran.decision(), ran.eval
    sheet = log["decided"]
    assert (sheet["captain"], sheet["vice"], sheet["bench"], sheet["chip"]) == (
        record["captain"], record["vice"], record["bench"], record["chip"],
    )
    assert (sheet["in"], sheet["out"]) == (record["transfers_in"], record["transfers_out"])
    assert log["plans"][str(log["chosen"])]["captain"] != sheet["captain"]


FREE_HIT_SQUAD = [1, 9, 3, 4, 10, 12, 13, 5, 6, 11, 14, 17, 7, 15, 18]


@pytest.fixture
def free_hit_pick(monkeypatch):
    """The solve's pick was built for a free hit this week."""
    real = orchestrator.solve

    def solve(*args, **kwargs):
        solved = real(*args, **kwargs)
        path = replace(
            solved.choice.path, week1_chip="free_hit", week1_freehit_squad=FREE_HIT_SQUAD,
            week1_freehit_xi=FREE_HIT_SQUAD[:11],
        )
        choice = replace(solved.choice, path=path)
        return replace(
            solved, choice=choice, board=None,
            plans=[choice if plan is solved.choice else plan for plan in solved.plans],
        )

    monkeypatch.setattr(orchestrator, "solve", solve)


def test_a_declined_chip_is_the_plans_and_not_the_decisions(run, free_hit_pick):
    log = run(decide=overruled).eval
    plan = log["plans"][str(log["chosen"])]
    assert plan["chip"] == "free_hit" and plan["fh"] == sorted(FREE_HIT_SQUAD)
    assert log["planner"]["fh"] == sorted(FREE_HIT_SQUAD)
    assert log["decided"]["chip"] == "none" and "fh" not in log["decided"]


def test_a_free_hit_played_is_the_temporary_team(run, free_hit_pick):
    log = run(decide=None).eval
    sheet = log["decided"]
    assert sheet["chip"] == "free_hit" and sheet["fh"] == sorted(FREE_HIT_SQUAD)
    assert {sheet["captain"], sheet["vice"], *sheet["bench"]} <= set(FREE_HIT_SQUAD)


# --- the model's minutes ----------------------------------------------------


def test_the_record_keeps_the_models_minutes_beside_his(run):
    for mode in ("early", "scout", "deadline"):
        ran = run(decide=lambda c: re_solved(c, 20.0, then=40.0), mode=mode, name=mode)
        record = ran.decision(mode)
        model = record["model_minutes"][str(GRANT)]
        assert model not in (20.0, 40.0) and model > 0
        # His calls are the three keys they always were.
        assert record["adjustments"] == [call(GRANT, 20.0)]
        assert record["unapplied"] == [call(GRANT, 40.0)]


def test_the_log_tells_his_last_word_from_the_number_used(run):
    ran = run(decide=lambda c: re_solved(c, 20.0, then=40.0))
    kept = ran.eval["calls"][str(GRANT)]
    assert (kept["called"], kept["used"]) == (40.0, 20.0)
    assert kept["model"] == ran.decision()["model_minutes"][str(GRANT)]
    row = ran.snapshot["players"][GRANT]
    assert row["xm"] == 20.0, "the snapshot has the minutes the decision was costed on"
    assert kept["xp_model"] > row["x"][GW]


NEWS = ("category", "tier", "quote_date", "chance", "carried")


def test_a_call_keeps_the_news_behind_it(run):
    kept = run(decide=with_news, ledger=earlier_entry(20.0)).eval["calls"][str(GRANT)]
    assert [kept[key] for key in NEWS] == ["doubt", 2, "2026-08-20", None, True]
    fresh = run(decide=with_news, ledger=earlier_entry(60.0), name="fresh").eval["calls"][str(GRANT)]
    assert fresh["carried"] is False


def test_a_call_with_no_ledger_entry_is_kept_with_what_is_known(run):
    kept = run(decide=with_news).eval["calls"][str(GRANT)]
    assert (kept["category"], kept["carried"]) == ("doubt", None)
    bare = run(decide=lambda c: re_solved(c, 20.0), name="bare").eval["calls"][str(GRANT)]
    assert [bare[key] for key in NEWS] == [None] * 5 and bare["called"] == 20.0


def test_a_call_he_never_re_solved_on_has_no_eleven_to_undo(run):
    def noted(consult):
        return replace(decided(consult), adjustments=[], unapplied=[call(GRANT, 0.0)], record=[found(0.0)])

    kept = run(decide=noted).eval
    assert kept["calls"][str(GRANT)]["used"] is None
    assert kept["calls"][str(GRANT)]["flips_eleven"] is None
    assert kept["top_after_calls"] is None


def starter_ruled_out(consult, fifteen=None, chip="none"):
    """The solver's own plan kept, and one of its outfield starters called to
    nothing, which benches him."""
    plan = consult.solve0.choice
    team = plan if fifteen is None else replace(plan, squad=fifteen)
    starter = lineup_for(team, consult.inputs, consult.projections).xi[-1]
    _, adjusted = consult.resolver({starter: 0.0})
    calls = [call(starter, 0.0)]
    return replace(
        decided(consult, plan=plan, chip=chip), projections=adjusted, adjustments=calls, record=calls,
        lineup=lineup_for(plan, consult.inputs, adjusted),
    )


def test_a_call_that_benched_a_starter_is_told_from_one_that_did_not(run):
    log = run(decide=starter_ruled_out).eval
    (called, kept), = log["calls"].items()
    assert int(called) in log["decided"]["bench"]
    assert kept["flips_eleven"] is True


def test_the_eleven_that_is_picked_again_is_the_free_hits(run, free_hit_pick):
    log = run(decide=lambda c: starter_ruled_out(c, FREE_HIT_SQUAD, "free_hit")).eval
    (called, kept), = log["calls"].items()
    assert log["decided"]["fh"] == sorted(FREE_HIT_SQUAD) and int(called) in log["decided"]["bench"]
    assert kept["flips_eleven"] is True


def test_no_call_could_have_changed_a_free_hit_he_entered_himself(run):
    entered = make_executed(
        chip="free_hit", transfers_in=[], transfers_out=[], squad_after=sorted(PICKS_15_IDS), bank_after=28,
        ft_after=1, buy_prices={}, sell_prices={}, freehit_squad=FH_SQUAD, freehit_xi=FH_XI,
        arrival_status=dict.fromkeys((9, 10, 12, 17, 18), "a"),
    )
    log = run(decide=with_news, entered=entered).eval
    assert log["decided"]["fh"] == sorted(FH_SQUAD) and GRANT in FH_XI
    assert log["calls"][str(GRANT)]["used"] == 20.0
    assert log["calls"][str(GRANT)]["flips_eleven"] is None


def test_the_plan_the_solver_ranked_first_after_his_calls_is_named(run):
    ran = run(decide=with_news)
    log = ran.eval
    assert log["top_after_calls"] == log["chosen"] != log["planner"]["plan"]
    assert ran.snapshot["plans"][log["top_after_calls"]]["resolved"] is True


def test_a_week_with_no_calls_keeps_no_model_minutes(run):
    silent = run(decide=lambda c: replace(decided(c), adjustments=[]))
    assert "model_minutes" not in silent.decision()
    assert "model_minutes" not in run(decide=None, name="alone").decision()


# --- run health -------------------------------------------------------------


def test_the_runs_health_is_kept(run):
    health = run().eval["health"]
    assert health["searches"] == 2
    assert health["solves"]["n"] > 0
    assert health["run_seconds"] >= 0
    assert health["search_errors"] == {}
    assert runhealth.record() is None, "nothing is counted once the run is over"


# --- nothing here can cost a run --------------------------------------------


def boom(*args, **kwargs):
    raise RuntimeError("secret words")


def normal_and_broken(run, monkeypatch, *targets):
    """A run as it is, then the same one with ``targets`` raising."""
    decide = lambda c: re_solved(c, 20.0, then=40.0)  # noqa: E731
    whole = run(decide=decide, name="whole")
    for owner, name in targets:
        monkeypatch.setattr(owner, name, boom)
    return whole, run(decide=decide, name="broken")


def same_week(whole, broken, without=()):
    assert broken.report == whole.report
    assert broken.sent == whole.sent and len(whole.sent) == 1
    ours = {k: v for k, v in whole.decision().items() if k not in without}
    theirs = broken.decision()
    # How long a solve took is the machine's to say, not the week's.
    for record in (ours, theirs):
        for timed in ("proof", "wildcard_ev"):
            if record.get(timed):
                record[timed].pop("seconds", None)
    assert theirs == ours


def test_model_minutes_that_fail_cost_their_key_alone(run, monkeypatch, capsys):
    whole, broken = normal_and_broken(run, monkeypatch, (orchestrator, "model_minutes"))
    assert "model_minutes" in whole.decision() and "model_minutes" not in broken.decision()
    same_week(whole, broken, without=("model_minutes",))
    out = capsys.readouterr().out
    assert "model minutes skipped: RuntimeError" in out and "secret words" not in out


@pytest.mark.parametrize("name", ["build_eval", "write_eval", "minute_calls"])
def test_a_log_that_fails_costs_the_log_alone(run, monkeypatch, capsys, name):
    whole, broken = normal_and_broken(run, monkeypatch, (orchestrator, name))
    assert whole.path.exists() and not broken.path.exists()
    same_week(whole, broken)
    out = capsys.readouterr().out
    assert "eval log skipped: RuntimeError" in out and "secret words" not in out


@pytest.mark.parametrize("name, lost", [("call_news", NEWS), ("flips_eleven", ("flips_eleven",))])
def test_a_fact_about_the_calls_that_fails_costs_itself_alone(run, monkeypatch, capsys, name, lost):
    whole = run(decide=with_news, name="whole")
    monkeypatch.setattr(orchestrator, name, boom)
    broken = run(decide=with_news, name="broken")
    same_week(whole, broken)
    ours, theirs = whole.eval["calls"][str(GRANT)], broken.eval["calls"][str(GRANT)]
    assert theirs == {key: value for key, value in ours.items() if key not in lost}
    assert set(lost) <= set(ours)
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "secret words" not in out


def test_counters_that_fail_cost_the_counts_alone(run, monkeypatch):
    whole, broken = normal_and_broken(run, monkeypatch, (runhealth, "RunHealth"))
    same_week(whole, broken)
    assert "solves" in whole.eval["health"]
    assert set(broken.eval["health"]) == {"searches", "run_seconds"}


def test_a_choice_outside_the_registry_is_logged_with_no_id(run):
    def unlisted(consult):
        # He rolls; the registry holds only the solver's transfer.
        return replace(decided(consult), registry={0: consult.solve0.choice})

    ran = run(decide=unlisted)
    assert ran.eval["chosen"] is None
    assert ran.eval["decided"]["captain"] == ran.decision()["captain"]


def test_an_interrupted_write_is_never_committed(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    def interrupted(*args):
        raise OSError("stopped")

    monkeypatch.setattr(evallog.os, "replace", interrupted)
    with pytest.raises(OSError):
        evallog.write_eval(tmp_path, GW, {})
    [left] = [p.relative_to(tmp_path) for p in tmp_path.rglob("*.tmp")]

    def ignored(path) -> bool:
        return subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", f"state/{path}"],
            cwd=Path(__file__).resolve().parent.parent,
        ).returncode == 0

    assert ignored(left) and not ignored("eval/gw2.json")
