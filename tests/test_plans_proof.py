"""The proof: one longer solve spent on the plan the sweep recommends.

The sweep's solves stop on their time limit on a slow box, and the margins the
chip weeks and the ranking are decided on are smaller than what an unproven
incumbent can be short by. So once the sweep has a recommendation, the one
solve that produced it is asked again at a longer limit, with everything else
exactly as it was. A better answer, or a proven one, replaces it; an answer no
better and no surer is churn, and is not adopted. The proof never starts when
it could not finish by the deadline the caller gives, and without a deadline
the sweep is exactly what it was.
"""

from time import monotonic

import pytest

from aigaffer.chips import FREE_HIT, TRIPLE_CAPTAIN, WILDCARD, whole_season
from aigaffer.solver import plans as plans_module
from aigaffer.solver.multiweek import PlannedMove, PlannedPath
from aigaffer.solver.plans import (
    PROOF_MARGIN,
    PROOF_TIME_LIMIT,
    SWEEP_TIME_LIMIT,
    Proof,
    sweep_plans,
)
from tests.test_plans import EVENTS, PLAYERS, SQUAD, XP, canned, stub_free_hit_prices


def window_plan(
    transfers: int,
    objective: float,
    *,
    proven: bool = False,
    chip_week: int | None = None,
    squad: list[int] | None = None,
    week1_chip: str = "none",
):
    """A window answer: ``transfers`` opening moves, worth ``objective``, with
    a triple captain planned for ``chip_week`` (or none)."""
    plan = canned(transfers, objective, squad)
    plan.path = PlannedPath(
        moves=[
            PlannedMove(
                event=EVENTS[1], transfers_in=[], transfers_out=[], hits=0,
                chip=TRIPLE_CAPTAIN if chip_week == EVENTS[1] else "none",
            ),
            PlannedMove(
                event=EVENTS[2], transfers_in=[], transfers_out=[], hits=0,
                chip=TRIPLE_CAPTAIN if chip_week == EVENTS[2] else "none",
            ),
        ],
        objective=objective,
        weekly_xp={event: objective / len(EVENTS) for event in EVENTS},
        proven=proven,
        week1_chip=week1_chip,
    )
    return plan


class Solver:
    """``optimize_path`` stubbed per (count, limit): the sweep's answers at
    the sweep's limit, the proof's at the proof's."""

    def __init__(self, sweep: dict, proof: dict | None = None):
        self.sweep = sweep
        self.proof = proof or {}
        self.calls: list[tuple] = []

    def __call__(self, players, projections, current_squad, bank, free_transfers, events,
                 decay, forced_first_transfers=None, time_limit=None, **kwargs):
        self.calls.append((forced_first_transfers, time_limit, kwargs.get("pin_chip")))
        table = self.sweep if time_limit == SWEEP_TIME_LIMIT else self.proof
        answer = table[forced_first_transfers]
        if isinstance(answer, Exception):
            raise answer
        return None if answer is None else (answer, answer.path)

    def proofs(self) -> list[tuple]:
        return [call for call in self.calls if call[1] == PROOF_TIME_LIMIT]


def sweep(monkeypatch, solver: Solver, *, prove_by: float | None, held=(), ft=1, **kwargs):
    monkeypatch.setattr(plans_module, "optimize_path", solver)
    stub_free_hit_prices(monkeypatch, {})
    return sweep_plans(
        PLAYERS, XP, SQUAD, 0, ft, projections_events=EVENTS, held_chips=held,
        prove_by=prove_by, **kwargs,
    )


def far() -> float:
    return monotonic() + 3600


def counts(objectives: dict[int, float], **kwargs) -> dict:
    return {n: window_plan(n, value, **kwargs) for n, value in objectives.items()}


SWEPT = {0: 268.07, 1: 265.05, 2: 267.62, 3: 266.66}


def test_without_a_deadline_the_sweep_is_exactly_what_it_was(monkeypatch):
    solver = Solver(counts(SWEPT))

    result = sweep(monkeypatch, solver, prove_by=None)

    assert solver.proofs() == []
    assert result.proof is None
    assert [plan.objective for plan in result.plans] == [268.07, 267.62, 266.66, 265.05]


def test_the_recommended_count_is_asked_again_at_the_longer_limit(monkeypatch):
    better = window_plan(0, 268.446, proven=True, chip_week=EVENTS[1])
    solver = Solver(counts(SWEPT), {0: better})

    result = sweep(monkeypatch, solver, prove_by=far())

    assert solver.proofs() == [(0, PROOF_TIME_LIMIT, None)], "chip weeks left free"
    assert result.plans[0] is better
    assert result.proof.status == "proven"
    assert result.proof.adopted is True
    assert result.proof.plan is better
    assert (result.proof.before, result.proof.after) == (268.07, 268.446)
    assert result.proof.changed is True, "the chip weeks moved"
    assert (result.proof.count, result.proof.moves_before, result.proof.moves_after) == (0, 0, 0)


def test_the_same_plan_proven_is_adopted_and_unchanged(monkeypatch):
    sweep_answers = counts(SWEPT)
    same = window_plan(0, 268.07, proven=True)
    solver = Solver(sweep_answers, {0: same})

    result = sweep(monkeypatch, solver, prove_by=far())

    assert result.proof.status == "proven"
    assert result.proof.adopted is True and result.proof.changed is False
    assert result.plans[0].path.proven is True


def test_a_better_answer_still_unproven_is_adopted_and_stays_rough(monkeypatch):
    better = window_plan(1, 267.81)
    solver = Solver(counts({0: 260.0, 1: 265.05, 2: 259.0, 3: 258.0}), {1: better})

    result = sweep(monkeypatch, solver, prove_by=far())

    assert result.plans[0] is better
    assert result.proof.status == "unproven"
    assert result.proof.adopted is True
    assert result.proof.plan is better and better.path.proven is False


def test_an_answer_no_better_and_no_surer_is_churn_and_is_not_adopted(monkeypatch):
    # Equal objective, a different chip week, unproven: nothing learned.
    swept = counts(SWEPT)
    elsewhere = window_plan(0, 268.07, chip_week=EVENTS[2])
    solver = Solver(swept, {0: elsewhere})

    result = sweep(monkeypatch, solver, prove_by=far())

    assert result.plans[0] is swept[0]
    assert result.proof.status == "unproven"
    assert result.proof.adopted is False
    assert result.proof.plan is swept[0]


def test_a_worse_answer_keeps_the_sweeps_plan(monkeypatch):
    swept = counts(SWEPT)
    solver = Solver(swept, {0: window_plan(0, 267.0, proven=True)})

    result = sweep(monkeypatch, solver, prove_by=far())

    assert result.plans[0] is swept[0]
    assert result.proof.status == "worse" and result.proof.adopted is False
    assert result.proof.plan is swept[0]


def test_a_proof_that_comes_back_empty_keeps_the_sweeps_plan(monkeypatch):
    swept = counts(SWEPT)
    solver = Solver(swept, {0: None})

    result = sweep(monkeypatch, solver, prove_by=far())

    assert result.plans[0] is swept[0]
    assert result.proof.status == "no_answer"


def test_a_proof_that_raises_never_costs_the_sweep(monkeypatch, capsys):
    swept = counts(SWEPT)
    solver = Solver(swept, {0: RuntimeError("cbc fell over")})

    result = sweep(monkeypatch, solver, prove_by=far())

    assert [plan.objective for plan in result.plans] == [268.07, 267.62, 266.66, 265.05]
    assert result.proof.status == "error"
    assert "RuntimeError" in capsys.readouterr().err


def test_an_already_proven_recommendation_is_not_asked_again(monkeypatch):
    solver = Solver(counts({0: 268.446, 1: 265.0, 2: 264.0, 3: 263.0}, proven=True))

    result = sweep(monkeypatch, solver, prove_by=far())

    assert solver.proofs() == []
    assert result.proof.status == "already_proven"
    assert result.proof.plan is result.plans[0]


def test_no_proof_starts_that_could_not_finish_by_the_deadline(monkeypatch):
    solver = Solver(counts(SWEPT), {0: window_plan(0, 268.446, proven=True)})

    result = sweep(
        monkeypatch, solver, prove_by=monotonic() + PROOF_TIME_LIMIT + PROOF_MARGIN - 5
    )

    assert solver.proofs() == []
    assert result.proof.status == "no_time"
    assert result.proof.plan is result.plans[0]


def test_the_guard_leaves_room_for_the_model_build():
    # Measured on the VM: 180.5 s wall at a 180 s limit, the build on top.
    assert PROOF_MARGIN >= 10
    assert PROOF_TIME_LIMIT == 180


def test_a_recommendation_from_the_free_solve_is_proven_unpinned(monkeypatch):
    held = whole_season(WILDCARD)
    swept = counts({0: 260.0, 1: 261.0, 2: 262.0, 3: 263.0})
    swept[None] = window_plan(7, 265.30, week1_chip=WILDCARD)
    proven_free = window_plan(0, 268.446, proven=True, squad=SQUAD, week1_chip=FREE_HIT)
    solver = Solver(swept, {None: proven_free})

    result = sweep(monkeypatch, solver, prove_by=far(), held=held, price_wildcard=True)

    assert (None, PROOF_TIME_LIMIT, None) in solver.proofs()
    assert result.plans[0] is proven_free
    assert result.proof.count is None
    assert (result.proof.moves_before, result.proof.moves_after) == (7, 0), (
        "an unpinned proof can change how many moves the plan makes"
    )
    # The wildcard row's covering side is the proven free answer now: it
    # declines the wildcard, so the extra solve prices the "on" side.
    assert (None, SWEEP_TIME_LIMIT, (WILDCARD, True)) in solver.calls
    assert result.wildcard.off_proven is True


def test_a_proof_landing_on_another_counts_fifteen_keeps_the_better_copy(monkeypatch):
    held = whole_season(WILDCARD)
    swept = counts({0: 260.0, 1: 261.0, 2: 262.0, 3: 263.0})
    swept[None] = window_plan(7, 265.0)
    # The proof finds the count-2 fifteen, with a better path off it.
    onto = window_plan(2, 266.0, proven=True, squad=swept[2].squad)
    solver = Solver(swept, {None: onto})

    result = sweep(monkeypatch, solver, prove_by=far(), held=held)

    squads = [tuple(sorted(plan.squad)) for plan in result.plans]
    assert len(squads) == len(set(squads))
    assert result.plans[0] is onto
    assert swept[2] not in result.plans


def test_a_proof_never_moves_the_recommendation_to_another_count(monkeypatch):
    better = window_plan(0, 268.446, proven=True)
    solver = Solver(counts(SWEPT), {0: better})

    result = sweep(monkeypatch, solver, prove_by=far())

    assert len(result.plans[0].transfers_in) == 0


def test_the_record_says_what_was_proven():
    proof = Proof(
        status="proven", count=0, seconds=81.24, before=268.07, after=268.446,
        adopted=True, changed=True, moves_before=0, moves_after=0, proven=True,
    )

    assert proof.record() == {
        "status": "proven", "count": 0, "limit": PROOF_TIME_LIMIT, "seconds": 81.2,
        "before": 268.07, "after": 268.446, "adopted": True, "changed": True,
        "moves_before": 0, "moves_after": 0, "proven": True,
    }


@pytest.mark.parametrize("free_transfers", [1, 5])
def test_the_single_week_fallback_has_no_proof(monkeypatch, free_transfers):
    solver = Solver({n: None for n in range(6)})
    monkeypatch.setattr(plans_module, "optimize", lambda *a, **k: canned(0, 50.0))

    result = sweep(monkeypatch, solver, prove_by=far(), ft=free_transfers)

    assert result.proof is None
    assert solver.proofs() == []
