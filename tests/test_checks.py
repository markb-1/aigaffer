"""The checks printed under a decision: C1, C2, C6 and the fallback line."""

from aigaffer import checks
from aigaffer.checks import Check, run_checks
from aigaffer.chips import BENCH_BOOST, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD, HeldChip
from aigaffer.solver.calendar import CalendarEntry, ChipCalendar
from aigaffer.solver.lineup import ChipEvs, Lineup
from aigaffer.solver.multiweek import PlannedMove, PlannedPath
from aigaffer.solver.optimizer import Plan

EVENT = 15
WINDOW_END = 20

# Invented players: 1-11 start, 12-15 on the bench.
NAMES = {
    1: "Keeper",
    2: "Ashdown",
    3: "Brindle",
    4: "Corwen",
    5: "Dunmore",
    6: "Elvey",
    7: "Farrant",
    8: "Garside",
    9: "Holroyd",
    10: "Ingle",
    11: "Jessop",
    12: "Spare",
    13: "Kellow",
    14: "Lomax",
    15: "Moberly",
}
SQUAD = list(NAMES)
LINEUP = Lineup(xi=list(range(1, 12)), captain=11, vice=10, bench=[12, 13, 14, 15])
CHIPS = ChipEvs(bench_boost=2.0, triple_captain=3.0, free_hit=4.0, wildcard=None)


def plan(week1_chip: str = "none", moves: list[PlannedMove] | None = None) -> Plan:
    """A window plan: the standing squad, and a path with its chip weeks."""
    return Plan(
        squad=SQUAD,
        xi=LINEUP.xi,
        transfers_in=[],
        transfers_out=[],
        hits=0,
        xp_total=100.0,
        objective=100.0,
        path=PlannedPath(moves=moves or [], objective=100.0, weekly_xp={}, week1_chip=week1_chip),
    )


def move(event: int, chip: str) -> PlannedMove:
    return PlannedMove(event=event, transfers_in=[], transfers_out=[], hits=0, chip=chip)


def calendar(*entries: CalendarEntry, fell_back: bool = False) -> ChipCalendar:
    return ChipCalendar(
        entries=entries, discount=0.97, proxy_scale={}, horizon_end=19, fell_back=fell_back
    )


def free_hit_entry(bar: float = 0.0, value: float | None = None) -> CalendarEntry:
    held = HeldChip(FREE_HIT, 1, 19)
    return CalendarEntry(held, None, value, {w: bar for w in range(EVENT, 20)})


def run(**overrides) -> list[Check]:
    current = plan()
    args = dict(
        event=EVENT,
        window_end=WINDOW_END,
        choice=current,
        chip="none",
        executed=None,
        solver_choice=current,
        solver_chip="none",
        calendar=None,
        chips=CHIPS,
        wildcard_raw=None,
        rationale="",
        chip_justification="",
        lineup=LINEUP,
        names=NAMES,
        squad=SQUAD,
    )
    args.update(overrides)
    return run_checks(**args)


def texts(found: list[Check], id: str | None = None) -> list[str]:
    return [check.text for check in found if id is None or check.id == id]


# The GW15 shape before the fix: the solver's plan plays the free hit this
# week, the gaffer declines it, and the path was never re-planned.
PRE_FIX = plan(FREE_HIT, [move(16, TRIPLE_CAPTAIN), move(17, WILDCARD), move(20, BENCH_BOOST)])
DECLINED = "Free Hit declined: nothing blank this week."


def test_a_check_records_its_id_and_text():
    check = Check("C1", "Check: something.")
    assert check.record() == {"id": "C1", "text": "Check: something."}


# C1


def test_c1_fires_on_the_pre_fix_shape_and_names_the_solvers_week():
    found = run(
        choice=PRE_FIX, solver_choice=PRE_FIX, solver_chip=FREE_HIT,
        calendar=calendar(free_hit_entry()), rationale=DECLINED,
    )
    assert texts(found, "C1") == [
        "Check: the Free Hit expires after GW19 and no week is planned for it (the solver had GW15)."
    ]


def test_c1_fires_without_the_solvers_week_when_every_bar_is_zero():
    found = run(calendar=calendar(free_hit_entry()))
    assert texts(found, "C1") == [
        "Check: the Free Hit expires after GW19 and no week is planned for it."
    ]


def test_c1_is_silent_once_the_plan_has_the_free_hit_in_gw19():
    fixed = plan("none", [move(16, TRIPLE_CAPTAIN), move(17, WILDCARD), move(19, FREE_HIT)])
    found = run(
        choice=fixed, solver_choice=PRE_FIX, solver_chip=FREE_HIT,
        calendar=calendar(free_hit_entry()),
    )
    assert texts(found, "C1") == []


def test_c1_is_suppressed_below_half_a_point():
    weak = ChipEvs(bench_boost=0.0, triple_captain=0.0, free_hit=0.3, wildcard=None)
    found = run(chips=weak, calendar=calendar(free_hit_entry(value=0.4)))
    assert texts(found, "C1") == []


def test_c1_takes_the_calendar_value_when_this_weeks_ev_is_small():
    weak = ChipEvs(bench_boost=0.0, triple_captain=0.0, free_hit=0.3, wildcard=None)
    found = run(chips=weak, calendar=calendar(free_hit_entry(value=6.0)))
    assert len(texts(found, "C1")) == 1


def test_c1_is_silent_when_a_bar_is_above_zero_and_the_solver_had_no_week():
    # The calendar's own "saved for" line already says where it is going.
    found = run(calendar=calendar(free_hit_entry(bar=3.0)))
    assert texts(found, "C1") == []


def test_c1_ignores_a_chip_that_outlives_the_window_and_a_fallen_back_calendar():
    later = CalendarEntry(HeldChip(FREE_HIT, 20, 38), None, None, {20: 0.0})
    assert texts(run(calendar=calendar(later)), "C1") == []
    assert texts(run(calendar=calendar(free_hit_entry(), fell_back=True)), "C1") == []


def test_c1_never_suppresses_an_unpriced_wildcard_and_uses_its_raw_otherwise():
    wc = CalendarEntry(HeldChip(WILDCARD, 2, 19), None, None, {w: 0.0 for w in range(EVENT, 20)})
    assert len(texts(run(calendar=calendar(wc), wildcard_raw=None), "C1")) == 1
    assert texts(run(calendar=calendar(wc), wildcard_raw=0.2), "C1") == []
    assert texts(run(calendar=calendar(wc), wildcard_raw=4.0), "C1") == [
        "Check: the Wildcard expires after GW19 and no week is planned for it."
    ]


# C2 and the fallback line


def test_c2_fires_when_the_net_assumed_a_chip_not_played():
    found = run(choice=PRE_FIX, solver_choice=PRE_FIX, solver_chip=FREE_HIT, rationale=DECLINED)
    assert texts(found, "C2") == [
        "Check: the plan was built for a Free Hit this week, which isn't being played,"
        " and was not re-planned; its net and road ahead are not shown."
    ]


def test_c2_is_silent_on_a_current_plan():
    assert texts(run(choice=PRE_FIX, chip=FREE_HIT, rationale="Free Hit now."), "C2") == []
    assert texts(run(), "C2") == []


def test_the_fallback_line_says_the_week_was_re_planned_without_the_chip():
    found = run(solver_chip=FREE_HIT, fallback_replanned=True, rationale=DECLINED)
    assert texts(found, "C2") == [
        "Check: the solver's plan played the Free Hit this week; with no gaffer decision"
        " the chip is left to you, so the week was re-planned without it."
    ]


def test_checks_come_in_order_c2_c1_c6_then_the_fallback():
    found = run(
        choice=PRE_FIX, solver_choice=PRE_FIX, solver_chip=FREE_HIT,
        calendar=calendar(free_hit_entry()), rationale="Kellow is captain.",
        fallback_replanned=True,
    )
    assert [check.id for check in found] == ["C2", "C1", "C6", "C6", "C2"]
    assert found[-1].text.startswith("Check: the solver's plan played")


# C6 (a): the chip


def test_c6_flags_reasons_that_never_name_the_solvers_chip():
    found = run(solver_chip=FREE_HIT, rationale="Rolling the transfer. Jessop captain.")
    assert texts(found, "C6") == [
        "Check: the gaffer's reasons never mention the solver's Free Hit this week."
    ]


def test_c6_accepts_any_spelling_of_the_chip_and_its_abbreviation():
    for said in ("No FH this week.", "the free-hit can wait", "Free_Hit later", "fh is saved"):
        assert texts(run(solver_chip=FREE_HIT, chip_justification=said), "C6") == [], said
    assert texts(run(solver_chip=WILDCARD, rationale="The wild card waits."), "C6") == []


def test_c6_a_counts_a_chip_named_only_in_a_skipped_sentence():
    found = run(solver_chip=FREE_HIT, rationale="We would rather not play the Free Hit.")
    assert texts(found, "C6") == []


def test_c6_flags_a_chip_week_the_plan_does_not_have():
    choice = plan("none", [move(17, TRIPLE_CAPTAIN)])
    found = run(choice=choice, solver_choice=choice, rationale="Triple Captain in GW16.")
    assert texts(found, "C6") == ["Check: the reasons put the Triple Captain in GW16; the plan has it in GW17."]


def test_c6_flags_a_chip_week_when_the_plan_has_no_week_for_it():
    found = run(rationale="Saving the bench boost for GW19.")
    assert texts(found, "C6") == ["Check: the reasons put the Bench Boost in GW19; the plan has no week for it."]


def test_c6_is_silent_when_the_chip_week_matches():
    choice = plan("none", [move(17, TRIPLE_CAPTAIN)])
    assert texts(run(choice=choice, rationale="TC in GW17."), "C6") == []
    assert texts(run(choice=PRE_FIX, chip=FREE_HIT, rationale="Free Hit GW15."), "C6") == []


def test_c6_ignores_a_chip_week_in_the_past():
    assert texts(run(rationale="We played the wildcard in GW3."), "C6") == []


def test_c6_flags_a_chip_put_in_a_week_or_a_week_put_on_a_chip():
    for said in ("Play the Free Hit in GW16.", "We go with a GW16 Free Hit."):
        assert texts(run(rationale=said), "C6") == [
            "Check: the reasons put the Free Hit in GW16; the plan has no week for it."
        ], said
    choice = plan("none", [move(18, FREE_HIT)])
    assert texts(run(choice=choice, solver_choice=choice, rationale="We go with a GW16 Free Hit."), "C6") == [
        "Check: the reasons put the Free Hit in GW16; the plan has it in GW18."
    ]


def test_c6_needs_the_chip_and_the_week_side_by_side():
    # Both name one chip and one week without putting the chip in that week.
    for said in (
        "Be aware that the solver had the Free Hit pencilled in for this week,"
        " so its plan from GW16 on will be redone next run.",
        "The Free Hit is still available until GW19.",
    ):
        assert texts(run(rationale=said), "C6") == [], said


# C6 (b): the roles


def test_c6_flags_a_captain_the_lineup_does_not_have():
    found = run(rationale="Kellow is the captain this week.")
    assert texts(found, "C6") == ["Check: the reasons name Kellow as captain; the captain is Jessop."]
    assert texts(run(rationale="Captain Kellow."), "C6") == [
        "Check: the reasons name Kellow as captain; the captain is Jessop."
    ]


def test_c6_flags_a_vice_the_lineup_does_not_have():
    found = run(rationale="Vice-captain Holroyd for cover.")
    assert texts(found, "C6") == ["Check: the reasons name Holroyd as vice; the vice is Ingle."]
    assert texts(run(rationale="Garside as vice."), "C6") == [
        "Check: the reasons name Garside as vice; the vice is Ingle."
    ]


def test_c6_is_silent_when_the_roles_match():
    said = "Jessop is captain. Vice captain Ingle. Start Ashdown. Bench Kellow. Lomax on the bench."
    assert texts(run(rationale=said), "C6") == []


def test_c6_skips_conditional_and_comparative_sentences():
    assert texts(run(rationale="If Jessop is ruled out, captain Kellow."), "C6") == []
    assert texts(run(rationale="Picked Jessop over Kellow as captain."), "C6") == []
    assert texts(run(rationale="Kellow isn't captain."), "C6") == []


def test_c6_does_not_read_triple_captain_as_the_armband():
    choice = plan("none", [move(16, TRIPLE_CAPTAIN)])
    assert texts(run(choice=choice, rationale="Triple captain Kellow in GW16."), "C6") == []


def test_c6_ignores_a_name_outside_the_squad():
    assert texts(run(rationale="Captain Outsider."), "C6") == []


def test_c6_flags_a_start_on_the_bench_and_a_bench_who_starts():
    found = run(rationale="Start Kellow. Bench Jessop.")
    assert texts(found, "C6") == [
        "Check: the reasons start Kellow, who is on the bench.",
        "Check: the reasons bench Jessop, who starts.",
    ]


def test_c6_flags_a_start_for_someone_not_in_the_eleven():
    # On a free-hit week the fielded eleven is not the standing squad.
    names = {**NAMES, 99: "Nuttall"}
    found = run(rationale="Nuttall starts.", names=names, squad=SQUAD + [99])
    assert texts(found, "C6") == ["Check: the reasons start Nuttall, who is not in the eleven."]


def test_c6_skips_a_web_name_two_squad_players_share():
    names = {**NAMES, 13: "Jessop"}
    assert texts(run(rationale="Captain Jessop.", names=names), "C6") == []


def test_c6_role_lines_stop_at_three_and_never_repeat():
    said = "Captain Kellow. Kellow is captain. Start Lomax. Start Moberly. Bench Ashdown."
    found = texts(run(rationale=said), "C6")
    assert len(found) == 3
    assert len(set(found)) == 3


# Robustness


def test_a_check_that_raises_is_skipped_and_the_rest_still_run(monkeypatch, capsys):
    def broken(**_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(checks, "_c1", broken)
    found = run(
        choice=PRE_FIX, solver_choice=PRE_FIX, solver_chip=FREE_HIT,
        calendar=calendar(free_hit_entry()), rationale="Kellow is captain.",
    )
    assert [check.id for check in found] == ["C2", "C6", "C6"]
    assert "checks: C1 skipped: RuntimeError" in capsys.readouterr().out


def test_c1_in_a_week_not_re_planned_speaks_only_for_the_chip_it_was_built_for():
    # A stale plan names no later week for any chip, so without this every
    # expiring chip would say "no week planned" beside C2, which already says
    # the road was not re-planned. The wildcard had GW17; only the free hit,
    # which nothing now plays, keeps its line.
    wc = CalendarEntry(HeldChip(WILDCARD, 2, 19), None, None, {w: 0.0 for w in range(EVENT, 20)})
    found = run(
        choice=PRE_FIX, solver_choice=PRE_FIX, solver_chip=FREE_HIT,
        calendar=calendar(free_hit_entry(), wc), rationale=DECLINED,
    )
    assert texts(found, "C1") == [
        "Check: the Free Hit expires after GW19 and no week is planned for it (the solver had GW15)."
    ]
