"""The window's armband for every later gameweek, read off the solve.

Each test board is one of :mod:`tests.test_multiweek`'s, so the optimum is
already worked out there with a pencil; here the question is only who wears
the armband in each later week — the solver's man (what the week's points were
priced on) and the man the week-of lineup rule would actually captain — and
that reading the solve back never changes a number of it.
"""

import pulp
import pytest

from aigaffer.chips import HeldChip, whole_season
from aigaffer.model.xp import PlayerProjection, decayed_total
from aigaffer.solver import multiweek
from aigaffer.solver.multiweek import FREE_HIT, TRIPLE_CAPTAIN, WeekArmband, optimize_path
from tests.test_multiweek import (
    DECAY,
    FIFTEEN_HEROES,
    SQUAD,
    spine,
    spine_captained,
    spine_with_heroes,
)


@pytest.fixture
def solved_problems(monkeypatch):
    """Every PuLP problem solved during the test, kept after its solve so a
    test can read the solver's own variables back."""
    kept: list[pulp.LpProblem] = []
    original = pulp.LpProblem.solve

    def keeping(problem, *args, **kwargs):
        status = original(problem, *args, **kwargs)
        kept.append(problem)
        return status

    monkeypatch.setattr(pulp.LpProblem, "solve", keeping)
    return kept


def _window_problem(kept: list[pulp.LpProblem]) -> pulp.LpProblem:
    return next(p for p in kept if p.name == "aigaffer_transfer_path")


def _solver_captain(problem: pulp.LpProblem, w: int) -> int:
    """The man the window's ``captain`` variable put the armband on in window
    week ``w`` (1-based), read straight off the solved variables."""
    prefix = f"captain{w}_"
    worn = [
        (var.value() or 0.0, int(var.name[len(prefix):]))
        for var in problem.variables()
        if var.name.startswith(prefix)
    ]
    value, pid = max(worn)
    assert value > 0.5
    return pid


def test_a_triple_captain_week_names_the_solvers_captain_and_its_points(solved_problems):
    # test_multiweek's monster board: 12 is worth 40.0 in GW11 and the triple
    # captain lands there. The window's armband in GW11 is 12; he is a
    # midfielder, so the week-of rule captains him too.
    players, projections = spine_captained([10, 11], {10: 6.0, 11: 40.0})

    plan, path = optimize_path(
        players, projections, SQUAD, bank=0, free_transfers=1, events=[10, 11],
        decay=DECAY, held_chips=whole_season(TRIPLE_CAPTAIN),
    )

    problem = _window_problem(solved_problems)
    week = path.weekly_armband[11]
    assert week.solver_captain == _solver_captain(problem, 2) == 12
    assert week.solver_captain_xp == pytest.approx(40.0)
    assert week.captain == 12
    assert week.captain_xp == pytest.approx(40.0)
    # The next-best starter by points: 11 at 5.9.
    assert week.vice == 11
    assert week.vice_xp == pytest.approx(5.9)
    # The week's points are weekly_xp's, the third armband included, and the
    # captain named is the one they counted: 89 started + 2 x 40.
    assert week.xp == pytest.approx(path.weekly_xp[11]) == pytest.approx(169.0)
    assert week.xp - 2 * week.solver_captain_xp == pytest.approx(89.0)


def test_week_one_is_not_read_out():
    # The week being decided has the plan's own captain — the lineup's, or the
    # gaffer's — so the path names no armband for it at all.
    players, projections = spine([10, 11, 12])

    _, path = optimize_path(
        players, projections, SQUAD, bank=0, free_transfers=1, events=[10, 11, 12],
        decay=DECAY,
    )

    assert set(path.weekly_armband) == {11, 12}
    for event in (11, 12):
        assert path.weekly_armband[event].solver_captain == 12
        assert path.weekly_armband[event].xp == pytest.approx(path.weekly_xp[event])


def test_a_defender_the_solver_captains_is_not_the_man_the_week_would_captain(solved_problems):
    # A defender (3) worth 10.0 in GW11: the window's armband goes on him —
    # it captains on points, any position — but the week-of rule only ever
    # gives it to a midfielder or forward, so that week's captain is 12 (6.0),
    # vice 11 (5.9). The solver's pick and points are still kept.
    players, projections = spine([10, 11])
    defender = {10: 4.4, 11: 10.0}
    projections[3] = PlayerProjection(
        player_id=3, per_gw=defender, total=decayed_total(defender, DECAY)
    )

    _, path = optimize_path(
        players, projections, SQUAD, bank=0, free_transfers=1, events=[10, 11],
        decay=DECAY,
    )

    problem = _window_problem(solved_problems)
    week = path.weekly_armband[11]
    assert week.solver_captain == _solver_captain(problem, 2) == 3
    assert week.solver_captain_xp == pytest.approx(10.0)
    assert (week.captain, week.vice) == (12, 11)
    assert (week.captain_xp, week.vice_xp) == (pytest.approx(6.0), pytest.approx(5.9))
    assert week.xp == pytest.approx(path.weekly_xp[11])


def test_the_week_of_captain_follows_the_attacking_ceiling_when_there_is_one():
    # With attacking figures on the projections, the week-of armband goes to
    # the biggest goal threat among the attackers, as the live lineup does:
    # 13 (a forward on 4.1 total) carries the ceiling in GW11.
    players, projections = spine([10, 11])
    for pid, projection in projections.items():
        attack = 3.0 if pid == 13 else 0.5
        projections[pid] = PlayerProjection(
            player_id=pid, per_gw=projection.per_gw, total=projection.total,
            attacking_per_gw={10: 0.5, 11: attack},
        )

    _, path = optimize_path(
        players, projections, SQUAD, bank=0, free_transfers=1, events=[10, 11],
        decay=DECAY,
    )

    week = path.weekly_armband[11]
    assert week.solver_captain == 12
    assert week.captain == 13
    assert week.captain_xp == pytest.approx(4.1)


def test_the_vice_is_broken_on_id_when_two_starters_tie():
    # 12 at 7.0 is clear; 10 and 11 tie on 5.9, so the vice is the lower id.
    players, projections = spine([10, 11])
    for pid, points in ((12, 7.0), (10, 5.9), (11, 5.9)):
        per_gw = {10: points, 11: points}
        projections[pid] = PlayerProjection(
            player_id=pid, per_gw=per_gw, total=decayed_total(per_gw, DECAY)
        )

    _, path = optimize_path(
        players, projections, SQUAD, bank=0, free_transfers=1, events=[10, 11],
        decay=DECAY,
    )

    week = path.weekly_armband[11]
    assert (week.solver_captain, week.captain, week.vice) == (12, 12, 10)


def test_a_free_hit_week_reads_its_armband_off_the_free_hit_eleven(solved_problems):
    # The heroes are worth 8.0 in GW11 alone; a free hit there fields them.
    # The standing squad's captain variable means nothing that week, so the
    # armband is the free-hit eleven's: every hero is on 8.0, so the solver's
    # man is the lowest id among the eleven's best, at 8.0, and the week-of
    # rule picks the lowest-id attacker. The week's points shown are the
    # eleven and the armband (11 x 8 + 8 = 96), not weekly_xp's 99.2, which
    # also counts the free hit's weighted bench.
    events = [10, 11]
    players, projections = spine_with_heroes(events, 11, 8.0)
    held = (HeldChip(FREE_HIT, 2, 19),)

    _, path = optimize_path(
        players, projections, SQUAD, bank=0, free_transfers=0, events=events,
        decay=DECAY, held_chips=held, bars={"free_hit@19": {10: 0.0, 11: 0.0}},
    )

    assert [move.chip for move in path.moves] == [FREE_HIT]
    week = path.weekly_armband[11]
    heroes = {pid for pid, _ in FIFTEEN_HEROES}
    assert week.solver_captain in heroes
    assert week.captain in heroes and week.vice in heroes
    assert week.solver_captain_xp == pytest.approx(8.0)
    # The free hit's own armband variable lands on the same points. The free
    # hit is priced a week at a time in window order, so GW11's is the second.
    fh = [p for p in solved_problems if p.name == "aigaffer_free_hit_week"][1]
    armband = sum(
        projections[int(var.name[len("fhcap_"):])].per_gw.get(11, 0.0) * (var.value() or 0.0)
        for var in fh.variables()
        if var.name.startswith("fhcap_")
    )
    assert week.solver_captain_xp == pytest.approx(armband)
    assert week.xp == pytest.approx(96.0)
    assert path.weekly_xp[11] == pytest.approx(99.2)


def test_reading_the_armbands_changes_no_number_of_the_solve(monkeypatch):
    # The read-out is after the solve: with it stubbed out, the plan, the path
    # and every weekly number are the same.
    players, projections = spine_captained([10, 11, 12], {10: 6.0, 11: 40.0, 12: 6.0})
    kwargs = dict(
        bank=0, free_transfers=1, events=[10, 11, 12], decay=DECAY,
        held_chips=whole_season(TRIPLE_CAPTAIN),
    )
    plan, path = optimize_path(players, projections, SQUAD, **kwargs)
    monkeypatch.setattr(multiweek, "_week_armband", lambda *a, **k: None)
    bare_plan, bare_path = optimize_path(players, projections, SQUAD, **kwargs)

    assert bare_path.weekly_armband == {}
    assert plan.objective == bare_plan.objective
    assert plan.xp_total == bare_plan.xp_total
    assert path.weekly_xp == bare_path.weekly_xp
    assert path.moves == bare_path.moves
    assert plan.squad == bare_plan.squad


def test_an_old_path_has_no_armbands():
    path = multiweek.PlannedPath(moves=[], objective=0.0, weekly_xp={})
    assert path.weekly_armband == {}
    assert WeekArmband.__dataclass_params__.frozen
