"""What each player is counted for in a window's objective (``PlannedPath.counted``).

The spine is tests/test_multiweek.py's: midfielder 12 (6.0) is its captain,
15 (3.9) the best man on its bench.
"""

import pytest

from aigaffer.chips import whole_season
from aigaffer.solver.multiweek import (
    BENCH_BOOST,
    CHURN_EPSILON,
    FREE_HIT,
    TRIPLE_CAPTAIN,
    WILDCARD,
    optimize_path,
)
from aigaffer.solver.optimizer import LEGACY, WINDOW
from tests.test_multiweek import DECAY, SQUAD, blooming, spine

EVENTS = [10, 11, 12]
WEEKS = 1 + DECAY + DECAY**2


def solved(board, chip=None, settings=LEGACY, bar=0.0):
    players, projections = board
    held = whole_season(chip) if chip else ()
    bars = {c.id: {event: bar for event in EVENTS} for c in held}
    plan, path = optimize_path(
        players, projections, SQUAD, 20, 1, EVENTS, DECAY, held_chips=held, bars=bars,
        pin_chip=(chip, True) if chip else None, settings=settings,
    )
    return plan, path


def test_a_starter_a_captain_and_a_bench_man():
    _, path = solved(spine(EVENTS))

    assert path.counted[8] == pytest.approx(5.6 * WEEKS)
    assert path.counted[12] == pytest.approx(12.0 * WEEKS)
    assert path.counted[15] == pytest.approx(0.39 * WEEKS)


def test_the_bench_is_counted_by_order():
    _, path = solved(spine(EVENTS), settings=WINDOW)

    assert path.counted[15] == pytest.approx(3.9 * 0.25 * WEEKS)
    assert path.counted[2] == pytest.approx(0.5 * 0.03 * WEEKS)


def test_a_boosted_bench_counts_in_full_and_a_tripled_captain_three_times():
    _, boosted = solved(spine(EVENTS), BENCH_BOOST)
    _, tripled = solved(spine(EVENTS), TRIPLE_CAPTAIN)

    assert boosted.counted[15] == pytest.approx(3.9 + 0.39 * (WEEKS - 1))
    assert tripled.counted[12] == pytest.approx(18.0 + 12.0 * (WEEKS - 1))


@pytest.mark.parametrize("settings", [LEGACY, WINDOW], ids=["legacy", "window"])
@pytest.mark.parametrize("chip", [None, BENCH_BOOST, TRIPLE_CAPTAIN, WILDCARD, FREE_HIT])
def test_the_counts_add_up_to_the_plans_own_points(chip, settings):
    plan, path = solved(blooming(EVENTS, 3), chip, settings, bar=1.5)
    bought = len(plan.transfers_in) + sum(len(move.transfers_in) for move in path.moves)

    assert sum(path.counted.values()) == pytest.approx(
        plan.xp_total + path.bars_paid + CHURN_EPSILON * bought
    )
