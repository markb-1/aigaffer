"""The proof through a run: which deadline each solve is given, and which plan
the record's proof is allowed to speak for.

The run's first solve may prove until a quarter of an hour into the run; the
gaffer's re-solves only until his own budget ends, so a proof can never
lengthen his worst case. The record carries whether the plan going out was
proven — the plan's own word — and the proof only when the plan going out is
the very plan the proof spoke for: the gaffer's pick off the shortlist is not.
"""

from dataclasses import replace
from time import monotonic

from aigaffer import orchestrator
from aigaffer.manager.agent import TIME_BUDGET_SECONDS
from aigaffer.solver.plans import Proof
from tests.test_orchestrator import decided, gaffer_run, pipeline_routes  # noqa: F401


def spy_sweep(monkeypatch, proof_for=lambda sweep: None) -> list[float | None]:
    """Record each sweep's ``prove_by``; hand back a proof of ``proof_for``."""
    asked: list[float | None] = []
    real = orchestrator.sweep_plans

    def spy(*args, **kwargs):
        asked.append(kwargs.get("prove_by"))
        sweep = real(*args, **{**kwargs, "prove_by": None})
        plan = proof_for(sweep)
        if plan is None:
            return sweep
        return replace(sweep, proof=Proof(
            "proven", count=len(plan.transfers_in), seconds=81.2, before=plan.objective,
            after=plan.objective, adopted=True, proven=True, plan=plan,
            moves_before=len(plan.transfers_in), moves_after=len(plan.transfers_in),
        ))

    monkeypatch.setattr(orchestrator, "sweep_plans", spy)
    return asked


def roll(sweep):
    return next(plan for plan in sweep.plans if not plan.transfers_in)


def test_the_first_solve_may_prove_for_a_quarter_of_an_hour(monkeypatch, tmp_path):
    asked = spy_sweep(monkeypatch)
    started = monotonic()

    gaffer_run(monkeypatch, tmp_path)

    assert len(asked) == 1
    assert 0 < asked[0] - started <= orchestrator.PROOF_RUN_CUTOFF_SECONDS + 1
    assert asked[0] - started > orchestrator.PROOF_RUN_CUTOFF_SECONDS - 60


def test_the_gaffers_resolve_may_prove_only_inside_his_budget(monkeypatch, tmp_path):
    asked = spy_sweep(monkeypatch)

    def resolves(consult):
        consult.resolver({})
        return decided(consult)

    started = monotonic()
    gaffer_run(monkeypatch, tmp_path, decide=resolves)
    ended = monotonic()

    assert len(asked) == 2
    # His budget's end, read while the run was under way.
    assert started + TIME_BUDGET_SECONDS <= asked[1] <= ended + TIME_BUDGET_SECONDS


def test_the_record_carries_the_proof_of_the_plan_that_went_out(monkeypatch, tmp_path):
    spy_sweep(monkeypatch, proof_for=roll)

    _, store, _ = gaffer_run(monkeypatch, tmp_path)

    decision = store.decision(2, "scout")
    assert decision["proof"]["status"] == "proven"
    assert decision["proof"]["seconds"] == 81.2
    assert decision["proven"] is True


def test_a_plan_the_gaffer_picked_instead_carries_no_proof(monkeypatch, tmp_path):
    # The proof spoke for the roll; he finalizes another plan off the list.
    spy_sweep(monkeypatch, proof_for=roll)

    def another(consult):
        return decided(consult, plan=next(p for p in consult.solve0.plans if p.transfers_in))

    _, store, _ = gaffer_run(monkeypatch, tmp_path, decide=another)

    decision = store.decision(2, "scout")
    assert "proof" not in decision
    assert "proven" in decision, "his plan still says whether its own solve proved it"


def test_a_plan_from_his_resolve_carries_that_resolves_proof(monkeypatch, tmp_path):
    spy_sweep(monkeypatch, proof_for=roll)

    def from_resolve(consult):
        solved, _ = consult.resolver({})
        return decided(consult, plan=next(p for p in solved.plans if not p.transfers_in))

    _, store, _ = gaffer_run(monkeypatch, tmp_path, decide=from_resolve)

    assert store.decision(2, "scout")["proof"]["status"] == "proven"


def test_a_run_with_no_proof_records_none(monkeypatch, tmp_path):
    spy_sweep(monkeypatch)

    _, store, _ = gaffer_run(monkeypatch, tmp_path)

    assert "proof" not in store.decision(2, "scout")


def test_the_reminders_solve_may_prove_for_a_quarter_of_an_hour(monkeypatch, tmp_path):
    from tests.test_orchestrator import gaffer_cfg, make_client, pipeline_routes

    _, store, _ = gaffer_run(monkeypatch, tmp_path, mode="deadline")
    asked = spy_sweep(monkeypatch)
    started = monotonic()

    orchestrator.run_pipeline(
        gaffer_cfg(tmp_path), make_client(pipeline_routes()), store, "reminder",
        send=False, save=False,
    )

    assert len(asked) == 1
    assert started + orchestrator.PROOF_RUN_CUTOFF_SECONDS - 60 < asked[0]
    assert asked[0] <= monotonic() + orchestrator.PROOF_RUN_CUTOFF_SECONDS
