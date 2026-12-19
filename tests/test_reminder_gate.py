"""The reminder's gate: the size of the gap, the real news, whether it fits."""

import pytest

from aigaffer.data.models import Player
from aigaffer.reminder_gate import (
    CALM,
    CHIP_GAIN,
    MATERIAL_GAIN,
    NEWS_SIZE,
    SAME,
    SIZE,
    UNSCORED,
    NewsItem,
    Rescore,
    afford,
    chance_of,
    key_of,
    news_arm,
    news_items,
    repick_advice,
    roles,
    size_up,
)
from aigaffer.solver.lineup import Lineup


def player(pid, *, status="a", news="", chance=None, cost=50, team=1) -> Player:
    return Player(
        id=pid, web_name=f"P{pid}", team=team, element_type=3, now_cost=cost,
        status=status, news=news, chance_of_playing_next_round=chance,
        minutes=0, starts=0, total_points=0, bonus=0, saves=0,
        ep_next="0.0", selected_by_percent="0.0",
    )


# GW16 as it happened, in ids that mean nothing: the verdict played the triple
# captain with one move, the solver's day-old answer two moves, and the fresh
# solve a wildcard of six. On the day's numbers the three were 0.07 apart.
TC, WC = "triple_captain", "wildcard"
VERDICT = (frozenset({566}), frozenset({31}), TC)
SOLVER = (frozenset({368, 566}), frozenset({31, 427}), TC)
FRESH = (frozenset({95, 115, 194, 366, 566, 586}), frozenset({31, 86, 334, 346, 427, 504}), WC)


def scorer(nets: dict, proven: dict | None = None, retry_nets: dict | None = None):
    """A rescore that answers from tables, and remembers what it was asked."""
    asked = []

    def rescore(key, retry):
        asked.append((key, retry))
        table = retry_nets if retry and retry_nets is not None else nets
        if key not in table:
            return None
        return Rescore(net=table[key], proven=(proven or {}).get((key, retry), True), seconds=6.0)

    rescore.asked = asked
    return rescore


def sized(fresh, *, solver=SOLVER, news=False, nets=None, proven=None, retry_nets=None,
          fresh_key=FRESH, verdict=VERDICT, room=lambda: True, fresh_proven=True):
    rescore = scorer(nets or {}, proven, retry_nets)
    gate = size_up(
        fresh=fresh, fresh_proven=fresh_proven, fresh_key=fresh_key, verdict_key=verdict,
        solver_key=solver, news_arm=news, rescore=rescore, room=room,
    )
    return gate, rescore.asked


def test_the_gw16_near_tie_is_calm_and_costs_one_rescore():
    gate, asked = sized(268.91, nets={VERDICT: 268.88, SOLVER: 268.84})

    assert gate.shout is False and gate.trigger == CALM
    assert gate.gain == pytest.approx(0.03)
    assert gate.bar == CHIP_GAIN, "the fresh plan changes the chip"
    assert asked == [(VERDICT, False)], "a calm gain never pays for the solver's re-score"


def test_a_fresh_plan_that_is_the_verdict_needs_no_solve():
    gate, asked = sized(270.0, fresh_key=VERDICT)

    assert gate.trigger == SAME and gate.shout is False and asked == []


def test_a_material_gain_that_moved_the_solver_too_shouts():
    fresh = (frozenset({7}), frozenset({31}), TC)
    gate, asked = sized(271.0, fresh_key=fresh, nets={VERDICT: 268.5, SOLVER: 268.7})

    assert gate.bar == MATERIAL_GAIN
    assert gate.shout is True and gate.trigger == SIZE
    assert gate.gain == pytest.approx(2.5) and gate.moved == pytest.approx(2.3)
    assert [key for key, _ in asked] == [VERDICT, SOLVER]


def test_a_chip_change_must_clear_the_higher_bar():
    calm, _ = sized(271.0, nets={VERDICT: 268.0, SOLVER: 268.0})
    loud, _ = sized(272.5, nets={VERDICT: 268.0, SOLVER: 268.0})

    assert calm.shout is False and calm.gain == pytest.approx(3.0)
    assert loud.shout is True and loud.trigger == SIZE


def test_the_gaffers_settled_override_is_not_news():
    # He sold a man on his own minutes the solver does not share: the verdict
    # trails on model minutes by the size of his override, but the solver's own
    # answer is as good as the fresh one, so the news moved nothing.
    nearly = (frozenset({368, 9}), frozenset({31, 427}), TC)
    gate, _ = sized(271.0, fresh_key=nearly, nets={VERDICT: 268.0, SOLVER: 270.9})

    assert gate.gain == pytest.approx(3.0) and gate.moved == pytest.approx(0.1)
    assert gate.shout is False


def test_a_fresh_answer_that_is_the_solvers_own_moved_nothing():
    gate, asked = sized(271.0, fresh_key=SOLVER, nets={VERDICT: 268.0})

    assert gate.moved == 0.0 and gate.shout is False
    assert [key for key, _ in asked] == [VERDICT], "no solve to price the solver's own answer"


def test_news_on_his_own_pick_unlocks_the_shout():
    # Change 1: his planned buy is ruled out; the solver never bought him, so
    # the solver did not move, but the plan he holds did.
    fresh = (frozenset({368, 566}), frozenset({31, 427}), TC)
    gate, _ = sized(271.0, fresh_key=fresh, news=True, nets={VERDICT: 268.0, SOLVER: 270.9})

    assert gate.shout is True and gate.trigger == NEWS_SIZE


def test_an_unproven_rescore_is_retried_and_never_shouts_on_size_alone():
    fresh = (frozenset({7}), frozenset({31}), TC)
    gate, asked = sized(
        271.0, fresh_key=fresh, nets={VERDICT: 266.0, SOLVER: 268.0},
        proven={(VERDICT, False): False, (VERDICT, True): False},
        retry_nets={VERDICT: 266.5, SOLVER: 268.0},
    )

    assert (VERDICT, True) in asked, "retried once with the longer limit"
    assert gate.verdict.net == 266.5 and gate.verdict.proven is False
    assert gate.shout is False


def test_an_unproven_rescore_with_news_shouts_as_up_to():
    fresh = (frozenset({7}), frozenset({31}), TC)
    gate, _ = sized(
        271.0, fresh_key=fresh, news=True, nets={VERDICT: 266.0, SOLVER: 268.0},
        proven={(VERDICT, False): False, (VERDICT, True): False},
    )

    assert gate.shout is True and gate.up_to is True


def test_a_proven_retry_replaces_the_unproven_figure():
    fresh = (frozenset({7}), frozenset({31}), TC)
    gate, _ = sized(
        271.0, fresh_key=fresh, nets={VERDICT: 266.0, SOLVER: 268.0},
        proven={(VERDICT, False): False}, retry_nets={VERDICT: 270.0, SOLVER: 268.0},
    )

    assert gate.verdict.proven is True and gate.gain == pytest.approx(1.0)
    assert gate.shout is False


def test_an_unproven_fresh_solve_below_a_rescore_is_no_gap():
    fresh = (frozenset({7}), frozenset({31}), TC)
    gate, _ = sized(266.0, fresh_key=fresh, nets={VERDICT: 268.0}, fresh_proven=False)

    assert gate.gain == 0.0 and gate.shout is False


def test_a_rescore_that_cannot_run_is_unscored_and_calm():
    gate, _ = sized(275.0, nets={})

    assert gate.trigger == UNSCORED and gate.shout is False


def test_no_time_left_is_unscored_and_calm():
    gate, asked = sized(275.0, nets={VERDICT: 260.0}, room=lambda: False)

    assert gate.trigger == UNSCORED and gate.shout is False and asked == []


def test_with_no_solver_side_only_news_can_shout():
    # A legacy record, or the week after "Transfers made".
    quiet, _ = sized(275.0, solver=None, nets={VERDICT: 260.0})
    news, _ = sized(275.0, solver=None, news=True, nets={VERDICT: 260.0})

    assert quiet.shout is False
    assert news.shout is True and news.trigger == NEWS_SIZE


def test_the_record_is_small_and_rounded():
    gate, _ = sized(268.91, nets={VERDICT: 268.884})

    assert gate.record() == {
        "trigger": CALM, "gain": 0.03, "moved": None, "bar": CHIP_GAIN,
        "fresh": 268.91, "fresh_proven": True,
        "verdict": {"net": 268.88, "proven": True, "seconds": 6.0},
        "solver": None, "afford": None, "blocked": [], "news": [], "missing": [],
    }


def test_key_of_reads_the_actions_shape():
    assert key_of({"transfers": [[31, 566]], "chip": TC}) == VERDICT
    assert key_of({"transfers": [], "chip": None}) == (frozenset(), frozenset(), "none")
    assert key_of(None) is None


@pytest.mark.parametrize(
    ("status", "news", "given", "expected"),
    [
        ("d", "Knock - 75% chance of playing", None, 75),
        ("i", "Hamstring injury - Expected back 26 Dec", None, 0),
        ("a", "", None, 100),
        ("s", "Suspended until 28 Dec", None, 0),
        ("d", "Illness - 25% chance of playing", None, 25),
        ("d", "Unknown", None, None),
        ("d", "Knock - 75% chance of playing", 50, 50),
    ],
)
def test_the_chance_of_playing_from_fpls_own_words(status, news, given, expected):
    assert chance_of(status, news, given) == expected


LINEUP = Lineup(xi=list(range(1, 12)), captain=1, vice=2, bench=[12, 13, 14, 15])


def test_roles_name_the_armbands_first_and_the_sales_last():
    found = roles(LINEUP, buys=[11], sales=[40])

    assert found[1] == "captain" and found[2] == "vice"
    assert found[3] == "starter" and found[11] == "starter", "a buy who starts is a starter"
    assert found[12] == "bench" and found[40] == "sale"


def test_news_is_a_status_change_or_a_big_chance_move_either_way():
    then = {
        1: {"st": "a", "nw": ""},
        3: {"st": "d", "nw": "Knock - 75% chance of playing"},
        4: {"st": "d", "nw": "Knock - 75% chance of playing"},
        5: {"st": "d", "nw": "Knock - 75% chance of playing"},
        6: {"st": "i", "nw": "Thigh"},
    }
    players = {
        1: player(1, status="i", news="Hamstring injury - Expected back 26 Dec"),
        3: player(3, status="a"),  # cleared: 75 -> 100
        4: player(4, status="d", news="Knock - 50% chance of playing", chance=50),  # 75 -> 50
        5: player(5, status="d", news="Knock - 75% chance of playing", chance=75),  # unchanged
        6: player(6, status="i", news="Thigh"),  # 0 -> 0, no change
        7: player(7),  # not in the snapshot
    }
    items, missing = news_items({1: "captain", 3: "starter", 4: "bench", 5: "starter", 6: "bench", 7: "buy"}, then, players)

    assert [(item.pid, item.then_chance, item.now_chance) for item in items] == [
        (1, 100, 0), (3, 75, 100), (4, 75, 50),
    ]
    assert missing == [7]
    assert items[0].doubtful and not items[1].doubtful and items[2].doubtful


def test_an_arrivals_status_is_newer_than_the_snapshot():
    then = {9: {"st": "a", "nw": ""}}
    items, _ = news_items({9: "starter"}, then, {9: player(9, status="d", news="Knock - 75% chance of playing")}, arrivals={9: "d"})

    assert items == [], "doubtful when he entered him and doubtful now: no news"


def test_the_news_arm_is_for_men_the_plan_plays_or_buys():
    def item(role):
        return NewsItem(pid=1, role=role, then_status="a", then_chance=100, now_status="i", now_chance=0, news="")

    assert news_arm([item("captain")]) and news_arm([item("buy")]) and news_arm([item("starter")])
    assert not news_arm([item("bench")]) and not news_arm([item("sale")])


def test_moves_that_still_fit_pass():
    players = {1: player(1, cost=50), 2: player(2, cost=52)}
    assert afford([1, 3], 2, [1], [2], players, {1: 50}) is None


def test_a_planned_buy_that_rose_overnight_no_longer_fits():
    players = {1: player(1, cost=50), 2: player(2, cost=53)}
    found = afford([1], 2, [1], [2], players, {1: 50})

    assert found.short == 1 and found.clubs == ()


def test_moves_he_already_made_in_the_app_are_not_counted_again():
    # He made the swap without texting "Transfers made": the buy is in the
    # squad, the sale gone, the bank already paid. Nothing is still to fit.
    players = {1: player(1, cost=50), 2: player(2, cost=60)}
    assert afford([2], 0, [1], [2], players, {1: 50}) is None


def test_a_planned_buy_that_breaks_the_club_rule_is_caught():
    players = {pid: player(pid, team=4) for pid in (1, 2, 3, 5)} | {9: player(9, team=7)}
    found = afford([1, 2, 3, 9], 10, [9], [5], players, None)

    assert found.short == 0 and found.clubs == (4,)


# A legal fifteen in 3-4-3: keeper 1; defenders 2-4; midfielders 5-8;
# forwards 9-11; bench keeper 12, defenders 13 and 14, midfielder 15.
SHAPE = {1: 1, 2: 2, 3: 2, 4: 2, 5: 3, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4, 12: 1, 13: 2, 14: 2, 15: 3}
PLAN = Lineup(xi=list(range(1, 12)), captain=5, vice=6, bench=[12, 13, 14, 15])
# The model's numbers today: every starter 5.0, the bench below, and 15 (a
# midfielder on the bench) a model-minutes pick over forward 9 — the kind of
# difference the gaffer's own minute calls make, and none of the news's business.
XP = {pid: 5.0 for pid in range(1, 12)} | {12: 1.0, 13: 3.0, 14: 2.0, 15: 6.0}
ATTACK = {pid: 1.0 for pid in range(1, 16)} | {5: 3.0, 10: 2.5, 6: 2.0}


def out(pid, role="starter"):
    return NewsItem(pid=pid, role=role, then_status="a", then_chance=100, now_status="i", now_chance=0, news="")


def advice(*items, xp=None):
    xp = dict(XP if xp is None else xp)
    for item in items:
        xp[item.pid] = 0.0
    return repick_advice(list(items), PLAN, SHAPE, xp, ATTACK)


def test_one_man_out_is_benched_for_one_man_and_nothing_else_moves():
    # Probe 1: defender 3 out. The model would also start 15 over 9; that is
    # not the news, so the line names the defender who takes his slot alone.
    assert advice(out(3)) == [(3, [13], None)]


def test_two_men_out_each_get_their_own_replacement():
    # Probe 2: defender 3 and forward 9 out: each gets one bench man, never
    # the same pair twice.
    assert advice(out(3), out(9)) == [(3, [13], None), (9, [15], None)]


def test_a_vice_out_moves_the_vice_and_never_the_gaffers_captain():
    # Probe 3: vice 6 out; the model ranks 10 the best attacker after the
    # captain. The captain stays the gaffer's.
    assert advice(out(6, "vice")) == [(6, [15], (5, 10))]


def test_a_captain_out_hands_the_armband_to_his_vice():
    assert advice(out(5, "captain")) == [(5, [15], (6, 10))]


def test_bench_news_and_a_fit_starter_give_no_advice():
    fine = NewsItem(pid=7, role="starter", then_status="d", then_chance=25, now_status="d", now_chance=75, news="")
    assert advice(out(13, "bench")) == [] and repick_advice([fine], PLAN, SHAPE, XP, ATTACK) == []


def test_a_doubt_who_still_starts_only_moves_the_armband():
    doubt = NewsItem(pid=5, role="captain", then_status="a", then_chance=100, now_status="d", now_chance=50, news="")

    # Still worth his place over every bench man on today's numbers.
    assert repick_advice([doubt], PLAN, SHAPE, XP | {15: 4.0}, ATTACK) == [(5, [], (6, 10))]


def test_an_unproven_figure_past_the_bar_is_labelled_unscored():
    fresh = (frozenset({7}), frozenset({31}), TC)
    gate, _ = sized(
        271.0, fresh_key=fresh, nets={VERDICT: 266.0, SOLVER: 266.0},
        proven={(SOLVER, False): False, (SOLVER, True): False},
    )

    assert gate.shout is False and gate.trigger == UNSCORED
