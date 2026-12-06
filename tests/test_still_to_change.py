"""The "still to change" line: the plan against the team FPL will carry over.

Every player here is invented. The squad is the fifteen below. The served
picks put them in positions 1-15 as FPL does: the XI type-sorted, then the
bench keeper at 12 and the outfield bench in order.
"""

from aigaffer.data.models import Pick, Player, Squad
from aigaffer.report.still_to_change import (
    Carried,
    carried_team,
    still_to_change,
)
from aigaffer.solver.lineup import Lineup

GK, DEF, MID, FWD = 1, 2, 3, 4

ROSTER = [
    # id, name, position
    (1, "Aske", GK),
    (2, "Brill", DEF),
    (3, "Corrie", DEF),
    (4, "Dunmore", DEF),
    (5, "Ellery", MID),
    (6, "Fenwick", MID),
    (7, "Gaskell", MID),
    (8, "Harlow", MID),
    (9, "Ibbot", FWD),
    (10, "Jessop", FWD),
    (11, "Kilner", FWD),
    (12, "Lumb", GK),
    (13, "Mardle", DEF),
    (14, "Nuttall", MID),
    (15, "Oakes", DEF),
    # Not in the squad: signings.
    (21, "Pyke", DEF),
    (22, "Quayle", MID),
    (23, "Rudd", FWD),
    (24, "Sallis", GK),
    (25, "Tranter", DEF),
]


def _player(pid: int, name: str, position: int) -> Player:
    return Player(
        id=pid, web_name=name, team=1, element_type=position, now_cost=50,
        status="a", minutes=0, starts=0, total_points=0, bonus=0, saves=0,
    )


PLAYERS = {pid: _player(pid, name, pos) for pid, name, pos in ROSTER}

# Served order: XI 1-11, bench GK 12, outfield bench 13-15.
SERVED = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]


def squad(
    order=SERVED, captain=9, vice=5, event=13, subs=(),
) -> Squad:
    return Squad(
        picks=[
            Pick(
                element=pid, position=slot, is_captain=pid == captain,
                is_vice_captain=pid == vice,
            )
            for slot, pid in enumerate(order, start=1)
        ],
        bank=0,
        event=event,
        automatic_subs=list(subs),
    )


def carried(**kwargs) -> Carried:
    team = carried_team(squad(**kwargs), 14, [])
    assert team is not None
    return team


def lineup(xi, bench, captain, vice) -> Lineup:
    return Lineup(xi=sorted(xi), captain=captain, vice=vice, bench=list(bench))


XI = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
BENCH = [12, 13, 14, 15]


# --- the carried team -------------------------------------------------------


def test_the_carried_team_is_the_served_picks_when_nobody_was_subbed():
    team = carried()
    assert team.gw == 13
    assert team.xi == frozenset(XI)
    assert team.bench == (12, 13, 14, 15)
    assert (team.captain, team.vice) == (9, 5)


def test_an_auto_sub_is_undone_back_to_the_team_entered():
    # Entered: Corrie (3) started, Mardle (13) first on the bench. Corrie
    # played no minutes, so FPL serves Mardle in the XI and Corrie on the
    # bench in Mardle's slot. The entered team is what carries.
    served = [1, 2, 13, 4, 5, 6, 7, 8, 9, 10, 11, 12, 3, 14, 15]
    team = carried(order=served, subs=[(13, 3)])
    assert team.xi == frozenset(XI)
    assert team.bench == (12, 13, 14, 15)


def test_a_cross_type_auto_sub_is_undone_by_set_not_by_xi_slot():
    # Entered: Gaskell (MID 7) started, Oakes (DEF 15) last on the bench.
    # Gaskell blanked; Oakes came on. FPL re-sorts the served XI by type, so
    # Oakes is not in Gaskell's old slot: only the set and the bench slot
    # can be trusted.
    served = [1, 2, 3, 4, 15, 5, 6, 8, 9, 10, 11, 12, 13, 14, 7]
    team = carried(order=served, subs=[(15, 7)])
    assert team.xi == frozenset(XI)
    assert team.bench == (12, 13, 14, 15)


def test_a_bench_keeper_auto_sub_is_undone():
    served = [12, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 13, 14, 15]
    team = carried(order=served, subs=[(12, 1)])
    assert team.xi == frozenset(XI)
    assert team.bench == (12, 13, 14, 15)


def test_an_auto_sub_that_does_not_match_the_served_shape_is_no_team():
    # The pair read the wrong way round: "in" on the bench, "out" in the XI.
    assert carried_team(squad(subs=[(13, 3)]), 14, []) is None
    # A player nobody picked.
    assert carried_team(squad(subs=[(99, 3)]), 14, []) is None


def test_no_squad_is_no_team():
    assert carried_team(None, 14, []) is None


def test_picks_from_another_gameweek_are_no_team():
    assert carried_team(squad(event=14), 14, []) is None
    assert carried_team(squad(event=12), 14, []) is None


def test_the_week_after_a_free_hit_is_no_team():
    # The served picks are the temporary team; the squad reverts.
    assert carried_team(squad(), 14, [{"name": "freehit", "event": 13}]) is None
    # A free hit some other week is nothing to this one.
    assert carried_team(squad(), 14, [{"name": "freehit", "event": 5}]) is not None


def test_malformed_picks_are_no_team():
    assert carried_team(squad(order=SERVED[:14]), 14, []) is None
    assert carried_team(squad(order=[*SERVED[:14], 1]), 14, []) is None


def test_armbands_that_cannot_be_read_are_unknown():
    team = carried(captain=99)
    assert team.captain is None
    # An armband on the bench is not one FPL would carry.
    assert carried(vice=13).vice is None


# --- the line ---------------------------------------------------------------


def line(team=None, plan=None, chip="none", **kwargs):
    return still_to_change(
        carried() if team is None else team,
        plan if plan is not None else lineup(XI, BENCH, 9, 5),
        chip,
        PLAYERS,
        **kwargs,
    )


def test_a_roll_with_the_armband_and_bench_left_as_last_week():
    # Last week's captain and bench, this week's plan a different captain,
    # one swap and a new bench order: the case the line exists for.
    plan = lineup(
        [1, 2, 3, 4, 5, 6, 7, 13, 9, 10, 11],
        [12, 8, 15, 14],
        captain=10, vice=9,
    )
    assert line(plan=plan) == (
        "Still to change from your GW13 team: captain Ibbot → Jessop"
        " · vice Ellery → Ibbot · start Mardle, bench Harlow"
        " · bench order Harlow, Oakes, Nuttall (skip any you've already done)"
    )


def test_only_the_bench_order_differs():
    plan = lineup(XI, [12, 15, 14, 13], 9, 5)
    assert line(plan=plan) == (
        "Still to change from your GW13 team: bench order Oakes, Nuttall, Mardle"
        " (skip any you've already done)"
    )


def test_a_keeper_swap_reads_as_a_start_and_a_bench():
    plan = lineup([12, *XI[1:]], [1, 13, 14, 15], 9, 5)
    assert line(plan=plan) == (
        "Still to change from your GW13 team: start Lumb, bench Aske"
        " (skip any you've already done)"
    )


def test_an_identical_team_says_just_confirm():
    assert line() == "Your GW13 team as entered matches the plan — just confirm."


def test_a_signing_takes_the_slot_of_the_player_sold():
    # Brill (DEF, XI) out, Pyke (DEF) in: Pyke carries into Brill's XI slot.
    # The plan starts him, which is named anyway — a target, harmless if
    # FPL already put him there — and nothing else moves.
    plan = lineup([1, 21, 3, 4, 5, 6, 7, 8, 9, 10, 11], BENCH, 9, 5)
    assert line(plan=plan, pending=([2], [21])) == (
        "Still to change from your GW13 team after the transfers: start Pyke"
        " (skip any you've already done)"
    )


def test_a_signing_for_a_bench_player_who_must_start():
    # Mardle (DEF, bench 13) out, Pyke (DEF) in and starting over Corrie.
    plan = lineup([1, 2, 21, 4, 5, 6, 7, 8, 9, 10, 11], [12, 3, 14, 15], 9, 5)
    assert line(plan=plan, pending=([13], [21])) == (
        "Still to change from your GW13 team after the transfers:"
        " start Pyke, bench Corrie · bench order Corrie, Nuttall, Oakes"
        " (skip any you've already done)"
    )


def test_a_benched_signing_in_the_sold_players_bench_slot_is_just_the_order():
    # Mardle (bench 13) out, Pyke in and first on the bench: in-slot, so the
    # order is the same — and the order is printed anyway, because the
    # signing's bench slot is the one thing about him not to assume.
    plan = lineup(XI, [12, 21, 14, 15], 9, 5)
    assert line(plan=plan, pending=([13], [21])) == (
        "Still to change from your GW13 team after the transfers:"
        " bench order Pyke, Nuttall, Oakes (skip any you've already done)"
    )


def test_with_the_transfers_an_identical_team_says_just_confirm():
    # A benched outfield signing always prints the order (above); a keeper
    # signed for the bench keeper, and benched, is the clean case.
    plan = lineup(XI, [24, 13, 14, 15], 9, 5)
    assert line(plan=plan, pending=([12], [24])) == (
        "After the transfers below, your GW13 team as entered matches the plan"
        " — just confirm."
    )


def test_two_same_position_transfers_split_across_xi_and_bench_are_not_guessed():
    # Brill (XI) and Mardle (bench) both out, two defenders in: which one
    # FPL starts depends on how the owner pairs them in the app.
    plan = lineup([1, 21, 3, 4, 5, 6, 7, 8, 9, 10, 11], [12, 25, 14, 15], 10, 9)
    assert line(plan=plan, pending=([2, 13], [21, 25])) == (
        "Still to change from your GW13 team after the transfers:"
        " captain Ibbot → Jessop · vice Ellery → Ibbot"
        " · set the XI and bench as planned (skip any you've already done)"
    )


def test_two_same_position_bench_transfers_always_print_the_order():
    # Mardle (DEF, bench 13) and Oakes (DEF, bench 15) out: both signings
    # carry onto the bench, but in which order is the owner's pairing.
    plan = lineup(XI, [12, 21, 14, 25], 9, 5)
    assert line(plan=plan, pending=([13, 15], [21, 25])) == (
        "Still to change from your GW13 team after the transfers:"
        " bench order Pyke, Nuttall, Tranter (skip any you've already done)"
    )


def test_a_sold_captain_prints_both_armbands_as_targets():
    # Whether a signing inherits the armband is not something to predict.
    plan = lineup([1, 2, 3, 4, 5, 6, 7, 8, 23, 10, 11], BENCH, 10, 5)
    assert line(plan=plan, pending=([9], [23])) == (
        "Still to change from your GW13 team after the transfers:"
        " captain Jessop · vice Ellery · start Rudd (skip any you've already done)"
    )


def test_unreadable_armbands_print_both_as_targets():
    assert line(team=carried(captain=99)) == (
        "Still to change from your GW13 team: captain Ibbot · vice Ellery"
        " (skip any you've already done)"
    )


def test_moves_already_made_are_applied_without_after_the_transfers():
    # "Transfers made": Mardle out, Pyke in, already entered.
    plan = lineup([1, 2, 21, 4, 5, 6, 7, 8, 9, 10, 11], [12, 3, 14, 15], 9, 5)
    assert line(plan=plan, made=([13], [21])) == (
        "Still to change from your GW13 team: start Pyke, bench Corrie"
        " · bench order Corrie, Nuttall, Oakes (skip any you've already done)"
    )


def test_a_planned_wildcard_or_free_hit_is_a_whole_new_fifteen():
    for chip, name in (("wildcard", "Wildcard"), ("free_hit", "Free Hit")):
        assert line(chip=chip, pending=([2], [21])) == (
            f"Still to change: a whole new fifteen ({name}) — enter it,"
            " then set the XI, bench and armbands as planned."
        )


def test_an_entered_free_hit_is_no_line():
    assert line(chip="free_hit", chip_entered=True) is None


def test_bench_boost_is_the_armbands_alone():
    plan = lineup([1, 2, 3, 4, 5, 6, 7, 13, 9, 10, 11], [12, 8, 15, 14], 10, 5)
    assert line(plan=plan, chip="bench_boost") == (
        "Still to change from your GW13 team: captain Ibbot → Jessop"
        " (skip any you've already done)"
    )
    assert line(chip="bench_boost") == (
        "Your GW13 team as entered matches the plan — just confirm."
    )


def test_not_undoing_the_auto_sub_would_have_printed_a_wrong_line():
    # The served picks read as if entered: Mardle in the XI, Corrie benched.
    served = [1, 2, 13, 4, 5, 6, 7, 8, 9, 10, 11, 12, 3, 14, 15]
    wrong = carried_team(squad(order=served), 14, [])
    right = carried(order=served, subs=[(13, 3)])
    assert line(team=wrong) != line(team=right)
    assert line(team=right) == "Your GW13 team as entered matches the plan — just confirm."


# --- degrades: no line, never a wrong one -------------------------------------


def test_no_carried_team_or_no_lineup_is_no_line():
    assert still_to_change(None, lineup(XI, BENCH, 9, 5), "none", PLAYERS) is None
    assert still_to_change(carried(), None, "none", PLAYERS) is None


def test_a_plan_on_a_different_fifteen_is_no_line():
    # The stored verdict planned around a player the carried team lacks.
    plan = lineup([1, 21, 3, 4, 5, 6, 7, 8, 9, 10, 11], BENCH, 9, 5)
    assert line(plan=plan) is None
    # And moves that do not start from the carried team.
    assert line(plan=plan, pending=([22], [21])) is None


def test_unequal_moves_in_a_position_are_no_line():
    plan = lineup([1, 21, 3, 4, 5, 6, 7, 8, 9, 10, 11], BENCH, 9, 5)
    assert line(plan=plan, pending=([2], [22])) is None
    assert line(plan=plan, pending=([2, 13], [21])) is None


def test_a_player_the_board_does_not_know_is_no_line():
    players = {pid: p for pid, p in PLAYERS.items() if pid != 14}
    assert still_to_change(carried(), lineup(XI, BENCH, 9, 5), "none", players) is None


def test_a_lineup_that_cannot_be_fielded_is_no_line():
    assert line(plan=lineup(XI[:10], [11, 12, 13, 14, 15], 9, 5)) is None
    # Two keepers starting, and an outfielder in the bench keeper's place.
    assert line(plan=lineup([1, 12, *XI[1:10]], [11, 13, 14, 15], 9, 5)) is None


def test_a_carried_team_with_two_keepers_starting_is_no_line():
    team = Carried(gw=13, xi=frozenset([1, 12, *XI[1:10]]), bench=(11, 13, 14, 15),
                   captain=9, vice=5)
    assert line(team=team) is None


def test_the_line_stays_phone_length():
    # A bad week (both armbands, two starts, two benched, a new bench
    # order) with every name as long as a double-barrelled one in the game.
    long = {
        pid: p.model_copy(update={"web_name": f"{p.web_name}-Pottery"[:13]})
        for pid, p in PLAYERS.items()
    }
    plan = lineup([1, 2, 3, 4, 5, 6, 13, 14, 9, 10, 11], [12, 8, 7, 15], 10, 11)
    text = still_to_change(carried(), plan, "none", long)
    assert text is not None and "start" in text and "bench order" in text
    assert len(text) <= 280
