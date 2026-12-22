"""The biggest bets (aigaffer/bets.py): this week's chip and its main buys, each
against the best plan without it.

The window's solve is stubbed almost throughout: ``answers`` maps what a solve
leaves out (a player's id, a chip, or "his moves" for a re-price) to its plan.
The board is fifteen owned men, 1 to 15, and buys from 101 up.
"""

import json

import pytest

from aigaffer import bets
from aigaffer.bets import CLEAR, CLOSE, UNSETTLED, find_bets
from aigaffer.chips import BENCH_BOOST, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD, HeldChip, whole_season
from aigaffer.solver.multiweek import PlannedMove, PlannedPath
from aigaffer.solver.optimizer import Plan, Week1Lock
from aigaffer.solver.plans import PRICED, UNPROVEN, WildcardNow
from tests.test_multiweek import DECAY, SQUAD, _build, blooming

EVENTS = [17, 18, 19, 20, 21, 22]
OWNED = [(pid, 1 + pid % 4, 50, {17: 4.0}) for pid in SQUAD]
BUYS = [
    (101, 3, 117, {17: 6.0}), (102, 3, 81, {17: 5.0}), (103, 2, 58, {17: 4.5}),
    (104, 2, 41, {17: 1.0}), (105, 3, 67, {17: 4.9}),
]


def board(**over):
    players, projections = _build(OWNED + BUYS)
    return {
        "players": players, "projections": projections, "current_squad": SQUAD, "bank": 5,
        "free_transfers": 2, "events": EVENTS, "decay": DECAY,
        "held_chips": whole_season(WILDCARD, FREE_HIT, BENCH_BOOST, TRIPLE_CAPTAIN),
        "freehit_prices": None, "selling_prices": None, "bars": None, "lock": None, **over,
    }


def plan(objective, ins=(), outs=None, *, chip="none", counted=None, proven=True, moves=()):
    ins = list(ins)
    outs = SQUAD[: len(ins)] if outs is None else list(outs)
    path = PlannedPath(
        moves=list(moves), objective=objective, weekly_xp={}, week1_chip=chip, proven=proven,
        counted={pid: 20.0 for pid in ins} if counted is None else counted,
    )
    return Plan(
        squad=[p for p in SQUAD if p not in outs] + ins, xi=[], transfers_in=ins,
        transfers_out=outs, hits=0, xp_total=objective, objective=objective, path=path,
    )


def left_out(asked, pin_chip, moves):
    if moves is not None:
        return "his moves"
    if pin_chip is not None and not pin_chip[1]:
        return pin_chip[0]
    [gone] = {101, 102, 103, 104, 105} - set(asked["players"])
    return gone


@pytest.fixture
def solver(monkeypatch):
    """Answer each solve from the test's ``answers``; ``calls`` keeps them, and
    each takes ``seconds`` of the bets' own clock."""

    class Stub:
        answers: dict = {}
        calls: list = []
        now = 1000.0
        seconds = 10.0

    stub = Stub()
    stub.calls = []

    def fake(asked, *, count=None, pin_chip=None, time_limit=45, label=None, moves=None):
        key = left_out(asked, pin_chip, moves)
        stub.calls.append({"key": key, "board": asked, "pin": pin_chip, "limit": time_limit, "moves": moves})
        stub.now += stub.seconds
        answer = stub.answers[key]
        if isinstance(answer, Exception):
            raise answer
        return None if answer is None else (answer, answer.path)

    monkeypatch.setattr(bets, "solve_window", fake)
    monkeypatch.setattr(bets, "monotonic", lambda: stub.now)
    return stub


def find(choice, *, on=None, **over):
    kwargs = dict(chip=choice.path.week1_chip, priced_here=True, wildcard=None, entered=False, end_by=1000.0 + 1200)
    return find_bets(choice, on or board(), **{**kwargs, **over})


# --- which buys, and what each is measured against ------------------------------


def test_the_three_buys_the_plan_counts_on_most_are_the_bets(solver):
    choice = plan(265.0, [101, 102, 103, 104], counted={101: 30.0, 102: 20.0, 103: 19.0, 104: 2.0})
    solver.answers = {pid: plan(260.0, [105]) for pid in (101, 102, 103)}

    found = find(choice)

    assert [bet.key for bet in found.bets] == [101, 102, 103]
    assert [call["key"] for call in solver.calls] == [101, 102, 103]


def test_a_tie_goes_to_the_dearer_man(solver):
    choice = plan(265.0, [103, 102])
    solver.answers = {pid: plan(260.0, [105]) for pid in (102, 103)}

    assert [bet.key for bet in find(choice).bets] == [102, 103]


def test_each_solve_is_the_decided_board_without_him_and_with_the_same_chip(solver):
    choice = plan(265.0, [101], chip=WILDCARD)
    solver.answers = {101: plan(260.0, [105], chip=WILDCARD), WILDCARD: None}
    here = board(held_chips=whole_season(WILDCARD))

    find(choice, on=here, entered=True)

    [call] = solver.calls
    assert call["pin"] == (WILDCARD, True) and call["moves"] is None
    assert set(here["players"]) - set(call["board"]["players"]) == {101}
    assert set(here["projections"]) - set(call["board"]["projections"]) == {101}
    same = set(here) - {"players", "projections"}
    assert {key: call["board"][key] for key in same} == {key: here[key] for key in same}
    assert 101 in here["players"], "the run's own board is not edited"


def test_the_free_hit_is_priced_again_only_for_a_man_in_its_teams(solver, monkeypatch):
    asked = []
    monkeypatch.setattr(bets, "_free_hit_prices", lambda players, *a, **k: asked.append(set(players)) or {4: "again"})
    here = board(freehit_prices={4: (50.0, [101, 1], [101])}, held_chips=whole_season(FREE_HIT))
    solver.answers = {101: plan(260.0, [105]), 102: plan(260.0, [105])}

    find(plan(265.0, [101, 102]), on=here)

    without_101, without_102 = (call["board"]["freehit_prices"] for call in solver.calls)
    assert without_101 == {4: "again"}
    assert without_102 is here["freehit_prices"]
    assert len(asked) == 1 and 101 not in asked[0]


# --- close or clear --------------------------------------------------------------


@pytest.mark.parametrize(
    ("without", "counted", "label"),
    [(263.38, 30.0, CLOSE), (263.38, 15.0, CLEAR), (262.53, 30.0, CLOSE), (262.5, 30.0, CLEAR), (266.0, 30.0, CLOSE)],
)
def test_a_buy_is_close_when_a_tenth_of_his_points_would_wipe_out_the_gap(solver, without, counted, label):
    solver.answers = {101: plan(without, [105])}

    [bet] = find(plan(265.53, [101], counted={101: counted})).bets

    assert bet.label == label
    assert bet.gap == pytest.approx(265.53 - without)
    assert bet.break_even == pytest.approx(100 * (265.53 - without) / counted)


def test_an_unproven_answer_is_never_clear(solver):
    solver.answers = {101: plan(255.0, [105], proven=False), 102: plan(264.0, [105], proven=False)}

    wide, near = find(plan(265.0, [101, 102])).bets

    assert (wide.label, near.label) == (UNSETTLED, CLOSE)
    assert not near.proven


def test_a_plan_he_overruled_is_measured_as_decided(solver):
    # The solver's own favourite is 268; he sends 265. The man he bought is
    # worth 265 less the best plan without him, which is a loss.
    solver.answers = {101: plan(267.4, [105])}

    [bet] = find(plan(265.0, [101])).bets

    assert bet.gap == pytest.approx(-2.4) and bet.label == CLOSE


def test_a_plan_from_an_earlier_board_is_priced_again_on_the_final_one(solver):
    # 280 was worked out on other minutes. On the final ones his moves are 265.
    solver.answers = {"his moves": plan(265.0, [101]), 101: plan(264.0, [105])}

    found = find(plan(280.0, [101]), priced_here=False)

    assert solver.calls[0]["moves"] == ([101], [1]) and solver.calls[0]["pin"] == ("none", True)
    assert found.repriced and found.decided == 265.0
    assert found.bets[0].gap == pytest.approx(1.0)


@pytest.mark.parametrize("again", [None, RuntimeError("cbc"), plan(265.0, [102])])
def test_no_bets_when_that_price_cannot_be_had(solver, again):
    solver.answers = {"his moves": again}

    found = find(plan(280.0, [101]), priced_here=False)

    assert found.bets == [] and found.section() is None and found.phone() == []
    assert found.record()["left_out"] == [{"kind": "plan", "id": None, "why": "not priced on the final minutes"}]


# --- a decided plan its own solve never proved --------------------------------------


def test_an_unproven_decided_plan_is_priced_again_and_that_price_is_used(solver):
    # Cut off at 254, his moves are worth 262.6: the man he buys loses 0.4 of a
    # point, not nine.
    solver.answers = {"his moves": plan(262.6, [101]), 101: plan(263.0, [105])}

    found = find(plan(254.0, [101], proven=False))

    assert [call["key"] for call in solver.calls] == ["his moves", 101]
    assert solver.calls[0]["moves"] == ([101], [1])
    assert found.repriced and found.proven and found.decided == 262.6
    assert found.bets[0].gap == pytest.approx(-0.4) and found.bets[0].label == CLOSE


def test_a_proven_decided_plan_on_the_final_board_is_not_asked_again(solver):
    solver.answers = {101: plan(264.0, [105])}

    found = find(plan(265.0, [101]))

    assert [call["key"] for call in solver.calls] == [101]
    assert found.proven and not found.repriced


@pytest.mark.parametrize("again", [None, RuntimeError("cbc"), plan(265.0, [101], proven=False), plan(270.0, [102])])
@pytest.mark.parametrize(
    ("without", "proven", "label"),
    [
        (250.0, True, CLEAR), (264.0, True, UNSETTLED), (276.0, True, UNSETTLED),
        (250.0, False, UNSETTLED), (264.0, False, UNSETTLED), (276.0, False, UNSETTLED),
    ],
)
def test_still_unproven_only_a_clear_bet_against_a_proven_answer_stands(solver, again, without, proven, label):
    solver.answers = {"his moves": again, 101: plan(without, [105], proven=proven)}

    found = find(plan(265.0, [101], proven=False))

    assert not found.proven and [bet.label for bet in found.bets] == [label]
    said = f"{found.section(names())}{found.phone(names())}"
    assert "at most" not in said and "at least" not in said and "Close call" not in said


def test_the_better_of_two_unproven_prices_is_kept(solver):
    solver.answers = {"his moves": plan(267.0, [101], proven=False), 101: plan(250.0, [105])}
    assert find(plan(265.0, [101], proven=False)).decided == 267.0

    solver.answers["his moves"] = plan(263.0, [101], proven=False)
    found = find(plan(265.0, [101], proven=False))
    assert found.decided == 265.0 and not found.repriced


def test_an_unproven_price_on_the_final_board_replaces_the_earlier_boards_number(solver):
    # 280 is on other minutes, so it is no number here however much bigger.
    solver.answers = {"his moves": plan(265.0, [101], proven=False), 101: plan(250.0, [105])}

    found = find(plan(280.0, [101]), priced_here=False)

    assert found.decided == 265.0 and not found.proven and found.bets[0].label == CLEAR


def test_an_unproven_wildcard_week_is_settled_by_the_same_rule(solver):
    solver.answers = {"his moves": None}

    [near] = find(plan(265.5, chip=WILDCARD, proven=False), wildcard=row(263.6)).bets
    [far] = find(plan(265.5, chip=WILDCARD, proven=False), wildcard=row(250.0)).bets

    assert (near.label, far.label) == (UNSETTLED, CLEAR)


def test_the_price_comes_out_of_the_same_cap(solver):
    solver.seconds = 85.0
    solver.answers = {"his moves": plan(265.0, [101, 102, 103], proven=False)}
    solver.answers.update({pid: plan(250.0, [105]) for pid in (101, 102, 103)})

    find(plan(265.0, [101, 102, 103], proven=False))

    assert [call["limit"] for call in solver.calls] == [90, 90, 90, 30]


# --- the chip --------------------------------------------------------------------


def row(off=263.5, *, on=265.5, off_proven=True, later=18):
    return WildcardNow(
        value=on - off, raw=on - off, status=PRICED if off_proven else UNPROVEN, later_week=later,
        on_objective=on, off_objective=off, on_proven=True, off_proven=off_proven,
    )


def test_the_wildcard_reads_the_runs_own_number(solver):
    [bet] = find(plan(265.5, chip=WILDCARD), wildcard=row()).bets

    assert solver.calls == []
    assert (bet.kind, bet.key, bet.label, bet.later_week) == ("chip", WILDCARD, CLOSE, 18)
    assert bet.gap == pytest.approx(2.0)


def test_a_weaker_wildcard_of_his_own_is_measured_as_decided(solver):
    [bet] = find(plan(262.0, chip=WILDCARD), wildcard=row()).bets

    assert bet.gap == pytest.approx(-1.5) and bet.label == CLOSE


@pytest.mark.parametrize(
    ("chip", "gap", "label"),
    [
        (WILDCARD, 7.9, CLOSE), (WILDCARD, 8.0, CLEAR),
        (FREE_HIT, 3.9, CLOSE), (FREE_HIT, 4.0, CLEAR),
        (BENCH_BOOST, 3.9, CLOSE), (BENCH_BOOST, 4.0, CLEAR),
        (TRIPLE_CAPTAIN, 3.9, CLOSE), (TRIPLE_CAPTAIN, 4.0, CLEAR),
    ],
)
def test_each_chips_margin(solver, chip, gap, label):
    later = [PlannedMove(20, [], [], 0, chip=chip)]
    solver.answers = {chip: plan(100.0 - gap, moves=later)}

    [bet] = find(plan(100.0, chip=chip)).bets

    assert solver.calls[0]["pin"] == (chip, False)
    assert bet.label == label and bet.later_week == 20


HALVES = (HeldChip(TRIPLE_CAPTAIN, 2, 19), HeldChip(TRIPLE_CAPTAIN, 20, 38))


def test_the_second_halfs_chip_is_not_this_one_waiting(solver):
    # In GW19 the first chip expires. The other plan's GW20 one is the second.
    here = board(events=[19, 20, 21], held_chips=HALVES)
    solver.answers = {TRIPLE_CAPTAIN: plan(94.0, moves=[PlannedMove(20, [], [], 0, chip=TRIPLE_CAPTAIN)])}

    found = find(plan(100.0, chip=TRIPLE_CAPTAIN), on=here)

    assert found.bets[0].later_week is None
    assert "Worth 6.0 points more than not playing it." in found.section(names())


def test_nor_is_the_second_wildcard_in_the_runs_own_row(solver):
    here = board(events=[19, 20, 21], held_chips=(HeldChip(WILDCARD, 2, 19), HeldChip(WILDCARD, 20, 38)))

    found = find(plan(265.5, chip=WILDCARD), on=here, wildcard=row(266.5, later=20))

    assert found.phone(names()) == ["Close call: Wildcard now, 1.0 points worse than not playing it."]


def test_a_later_week_inside_the_chips_own_window_is_waiting(solver):
    here = board(events=[18, 19, 20], held_chips=HALVES)
    later = [PlannedMove(19, [], [], 0, chip=TRIPLE_CAPTAIN), PlannedMove(20, [], [], 0, chip=TRIPLE_CAPTAIN)]
    solver.answers = {TRIPLE_CAPTAIN: plan(98.0, moves=later)}

    assert "than waiting until GW19." in find(plan(100.0, chip=TRIPLE_CAPTAIN), on=here).section(names())


def test_a_chip_that_outlives_the_window_is_kept(solver):
    solver.answers = {BENCH_BOOST: plan(98.0)}

    assert "than keeping it." in find(plan(100.0, chip=BENCH_BOOST)).section(names())


def test_a_wildcard_on_top_of_moves_already_entered_is_left_out(solver):
    here = board(lock=Week1Lock(keep=frozenset({3})))
    solver.answers = {101: plan(250.0, [105], chip=WILDCARD)}

    found = find(plan(265.0, [101], chip=WILDCARD), on=here)

    assert [bet.key for bet in found.bets] == [101]
    assert found.record()["left_out"] == [{"kind": "chip", "id": WILDCARD, "why": "moves already entered"}]


def test_a_chip_with_no_time_or_no_plan_is_left_out(solver):
    solver.answers = {TRIPLE_CAPTAIN: None}
    choice = plan(100.0, chip=TRIPLE_CAPTAIN)

    assert find(choice).record()["left_out"][0]["why"] == "no plan without it"
    solver.calls.clear()
    assert find(choice, end_by=solver.now + 40).record()["left_out"][0]["why"] == "out of time"
    assert solver.calls == []


def test_an_unproven_chip_gap_past_its_margin_is_not_settled(solver):
    solver.answers = {TRIPLE_CAPTAIN: plan(90.0, proven=False)}

    [bet] = find(plan(100.0, chip=TRIPLE_CAPTAIN)).bets

    assert bet.label == UNSETTLED


def test_a_free_hit_week_has_the_chip_and_no_buys(solver):
    # The standing squad makes no moves on a free hit, so there is no buy to test.
    solver.answers = {FREE_HIT: plan(98.0)}

    found = find(plan(100.0, chip=FREE_HIT))

    assert [(bet.kind, bet.key) for bet in found.bets] == [("chip", FREE_HIT)]


def test_a_chip_he_has_already_entered_is_no_bet(solver):
    solver.answers = {101: plan(260.0, [105])}

    found = find(plan(265.0, [101]), chip=WILDCARD, entered=True)

    assert [bet.key for bet in found.bets] == [101]


def test_no_chip_and_no_buys_is_nothing_at_all(solver):
    assert find(plan(265.0)) is None
    assert solver.calls == []


# --- what cannot be answered, and the clock ----------------------------------------


def test_a_bet_with_no_answer_is_left_out_and_the_rest_stand(solver):
    solver.answers = {101: None, 102: RuntimeError("cbc"), 103: plan(264.0, [105])}

    found = find(plan(265.0, [101, 102, 103]))

    assert [bet.key for bet in found.bets] == [103]
    assert found.record()["left_out"] == [
        {"kind": "buy", "id": 101, "why": "no plan without it"},
        {"kind": "buy", "id": 102, "why": "RuntimeError"},
    ]


def test_a_removal_that_leaves_no_legal_squad_is_left_out():
    # The real solver, on a board with exactly two keepers. The one he buys
    # stands in for a keeper already gone from the pool, so without him the
    # squad has only one.
    players, projections = blooming([10, 11], 1)
    players.pop(2), projections.pop(2)
    extra, more = _build([(200, 1, 50, {10: 4.0, 11: 4.0})])
    here = board(
        players={**players, **extra}, projections={**projections, **more},
        current_squad=[p for p in SQUAD if p != 2], events=[10, 11],
    )
    choice = plan(100.0, [200], counted={200: 10.0})

    found = find_bets(choice, here, chip="none", priced_here=True, wildcard=None, entered=False, end_by=1e12)

    assert found.bets == []
    assert found.record()["left_out"] == [{"kind": "buy", "id": 200, "why": "no plan without it"}]


def test_a_free_hit_that_cannot_be_priced_without_him_leaves_him_out(solver, monkeypatch):
    monkeypatch.setattr(bets, "_free_hit_prices", lambda *a, **k: None)
    here = board(freehit_prices={4: (50.0, [101], [101])})

    found = find(plan(265.0, [101]), on=here)

    assert solver.calls == [] and found.record()["left_out"][0]["why"] == "no plan without it"


def test_a_man_with_no_counted_points_read_is_left_out(solver):
    solver.answers = {101: plan(260.0, [105])}

    found = find(plan(265.0, [101], counted={}))

    assert found.bets == [] and found.record()["left_out"][0]["why"] == "his points were not read"


def test_the_cap_reached_after_one_solve_leaves_the_rest_out(solver):
    solver.seconds = 290.0
    solver.answers = {pid: plan(264.0, [105]) for pid in (101, 102, 103)}

    found = find(plan(265.0, [101, 102, 103]))

    assert [bet.key for bet in found.bets] == [101] and len(solver.calls) == 1
    assert [item["why"] for item in found.record()["left_out"]] == ["out of time", "out of time"]


def test_no_solve_may_run_past_the_cap_or_the_runs_cutoff(solver):
    solver.seconds = 85.0
    solver.answers = {pid: plan(264.0, [105]) for pid in (101, 102, 103)}
    solver.answers[TRIPLE_CAPTAIN] = plan(264.0)
    choice = plan(265.0, [101, 102, 103], chip=TRIPLE_CAPTAIN)

    find(choice)
    assert [call["limit"] for call in solver.calls] == [90, 90, 90, 30]

    solver.calls.clear()
    solver.now = 1000.0
    find(choice, end_by=1000.0 + 100)
    assert [call["limit"] for call in solver.calls] == [85]


def test_a_run_already_past_its_cutoff_asks_nothing(solver):
    found = find(plan(265.0, [101]), end_by=999.0)

    assert solver.calls == [] and found.bets == []


# --- the words -------------------------------------------------------------------


def names():
    return {**{pid: f"P{pid}" for pid in SQUAD}, 101: "B.Fernandes", 102: "Wirtz", 105: "Dewsbury-Hall"}


def said(solver, choice, answer, **over):
    """The one bullet of a section with one bet."""
    solver.answers = answer
    section = find(choice, **over).section(names())
    [bullet] = [line for line in section.splitlines() if line.startswith("- ")]
    return bullet.removeprefix("- ")


def test_a_close_buy_in_full(solver):
    # Out go 1 to 5 for him and four more; without him 2, 3 and 4 stay.
    choice = plan(265.53, [101, 102, 103, 104], [1, 2, 3, 4], counted={101: 30.0})
    without = plan(263.38, [105, 102, 103], [1, 5, 6])
    solver.answers = {101: without, 102: None, 103: None, 104: None}
    section = find(choice).section(names(), against={101: "United are bottom."})

    assert (
        "- **B.Fernandes: close.** Worth about 2 points over six weeks. Against: United are bottom."
        " Without him: keep P2, P3 and P4 and buy Dewsbury-Hall."
    ) in section


def test_four_names_at_most_and_then_a_count(solver):
    choice = plan(265.0, [101, 102, 103, 104], [1, 2, 3, 4], counted={101: 30.0})
    solver.answers = {101: plan(262.0, [105], [15]), 102: None, 103: None, 104: None}

    assert "Without him: keep P1, P2 and P3 and buy Dewsbury-Hall, plus 1 more." in find(choice).section(names())


@pytest.mark.parametrize(
    ("without", "proven", "words"),
    [
        (264.0, True, "**B.Fernandes: close.** Worth about 1 point over six weeks."),
        (264.7, True, "**B.Fernandes: close.** Worth less than half a point over six weeks."),
        (263.5, False, "**B.Fernandes: close.** Worth 2 points at most over six weeks: the check ran out of time."),
        (263.9, False, "**B.Fernandes: close.** Worth 2 points at most over six weeks: the check ran out of time."),
        (264.4, False, "**B.Fernandes: close.** Worth 1 point at most over six weeks: the check ran out of time."),
        (265.7, False, "**B.Fernandes: close.** The solver scores a plan without him at least half a point higher."),
        (250.0, True, "**B.Fernandes: clear.** Worth about 15 points over six weeks."),
        (265.3, True, "**B.Fernandes: close.** The solver finds a plan just as good without him."),
        (266.2, True, "**B.Fernandes: close.** The solver scores a plan without him about 1 point higher."),
        (267.2, False, "**B.Fernandes: close.** The solver scores a plan without him at least 2 points higher."),
    ],
)
def test_the_words_for_a_buy(solver, without, proven, words):
    bullet = said(solver, plan(265.0, [101]), {101: plan(without, [105], proven=proven)})

    assert bullet == f"{words} Without him: keep P1 and buy Dewsbury-Hall." or bullet == f"{words} Without him: buy Dewsbury-Hall."


def test_an_unsettled_bet_claims_nothing(solver):
    answers = {101: plan(250.0, [105]), 102: plan(250.0, [105], proven=False)}
    solver.answers = answers
    section = find(plan(265.0, [101, 102])).section(names())

    assert "\n- **Wirtz: not settled.** The check ran out of time.\n" in section


def test_when_nothing_is_settled_one_sentence_says_so(solver):
    solver.answers = {pid: plan(250.0, [105], proven=False) for pid in (101, 102)}
    found = find(plan(265.0, [101, 102]))

    assert found.section(names()) == f"## Biggest bets\n\n{bets.NONE_SETTLED}"
    assert found.section(names(), {101: "A hard run."}) == found.section(names())
    assert found.phone(names()) == [] and len(found.record()["bets"]) == 2


@pytest.mark.parametrize(
    ("off", "later", "proven", "words"),
    [
        (263.64, 18, True, "**Wildcard now: close.** Worth 1.9 points more than waiting until GW18."),
        (263.64, None, True, "**Wildcard now: close.** Worth 1.9 points more than keeping it."),
        (250.0, 18, True, "**Wildcard now: clear.** Worth 15.5 points more than waiting until GW18."),
        (265.52, 18, True, "**Wildcard now: close.** The solver scores it level with waiting until GW18."),
        (266.1, 18, True, "**Wildcard now: close.** The solver scores waiting until GW18 0.6 points higher."),
        (263.64, 18, False, "**Wildcard now: close.** Worth 1.9 points at most over waiting until GW18: the check ran out of time."),
        (263.68, 18, False, "**Wildcard now: close.** Worth 1.9 points at most over waiting until GW18: the check ran out of time."),
        (266.18, 18, False, "**Wildcard now: close.** The solver scores waiting until GW18 at least 0.6 points higher."),
    ],
)
def test_the_words_for_a_chip(solver, off, later, proven, words):
    choice = plan(265.5, chip=WILDCARD)

    assert said(solver, choice, {}, wildcard=row(off, later=later, off_proven=proven)) == words


def test_the_section_says_so_when_everything_is_close(solver):
    solver.answers = {101: plan(264.0, [105]), 102: plan(264.0, [105])}
    section = find(plan(265.0, [101, 102])).section(names())

    assert section.splitlines()[:3] == ["## Biggest bets", "", bets.ALL_CLOSE]
    assert section.splitlines()[-1] == bets.LATER_WEEKS

    solver.answers[102] = plan(250.0, [105])
    mixed = find(plan(265.0, [101, 102])).section(names())
    assert bets.ALL_CLOSE not in mixed and mixed.splitlines()[-1] == bets.LATER_WEEKS


def test_the_panels_other_number_is_explained_only_when_minutes_are_the_cause(solver):
    choice, final = plan(265.5, chip=WILDCARD), row(263.6)
    note = "The Chip EV panel says 1.5 because it was worked out before the gaffer changed any minutes."

    assert said(solver, choice, {}, wildcard=final, panel=row(264.0)).endswith(note)
    # The same tenth on both, no first row, or a cause that is not his minutes:
    # nothing is claimed.
    assert "panel" not in said(solver, choice, {}, wildcard=final, panel=row(263.62))
    assert "panel" not in said(solver, choice, {}, wildcard=final)
    assert "panel" not in said(solver, plan(264.0, chip=WILDCARD), {}, wildcard=final, panel=row(264.0))
    assert "panel" not in said(solver, choice, {}, wildcard=final, panel=row(264.0, off_proven=False))


def test_the_phone_gets_two_close_calls_at_most_chip_first(solver):
    solver.answers = {pid: plan(263.5, [105]) for pid in (101, 102)}
    choice = plan(265.5, [101, 102], chip=WILDCARD)

    assert find(choice, wildcard=row(263.6)).phone(names()) == [
        "Close call: Wildcard now, 1.9 points better than waiting until GW18.",
        "Close call: B.Fernandes, worth about 2 points.",
    ]


def test_the_phone_says_at_most_for_an_unproven_close_call(solver):
    solver.answers = {101: plan(263.5, [105], proven=False)}
    choice = plan(265.5, [101], chip=WILDCARD)

    assert find(choice, wildcard=row(263.6, off_proven=False)).phone(names()) == [
        "Close call: Wildcard now, at most 1.9 points better than waiting until GW18.",
        "Close call: B.Fernandes, worth 2 points at most.",
    ]


def test_the_phone_words_for_a_bet_the_solver_would_not_make(solver):
    solver.answers = {101: plan(266.8, [105]), 102: plan(265.6, [105])}
    choice = plan(265.5, [101, 102])

    assert find(choice).phone(names()) == [
        "Close call: B.Fernandes, the solver scores a plan without him about 1 point higher.",
        "Close call: Wirtz, the solver finds a plan just as good without him.",
    ]
    assert find(plan(265.5, chip=WILDCARD), wildcard=row(266.1)).phone(names()) == [
        "Close call: Wildcard now, 0.6 points worse than waiting until GW18.",
    ]


def test_the_phone_rounds_an_at_most_up(solver):
    solver.answers = {101: plan(263.1, [105], proven=False)}

    assert find(plan(265.5, [101], counted={101: 30.0})).phone(names()) == [
        "Close call: B.Fernandes, worth 3 points at most."
    ]


def test_clear_and_unsettled_bets_stay_off_the_phone(solver):
    solver.answers = {101: plan(250.0, [105]), 102: plan(250.0, [105], proven=False)}

    assert find(plan(265.0, [101, 102])).phone(names()) == []


def test_no_line_of_ours_has_a_dash_or_a_slogan(solver):
    solver.answers = {101: plan(264.0, [105]), 102: plan(264.0, [105])}
    found = find(plan(265.5, [101, 102], chip=WILDCARD), wildcard=row(263.6), panel=row(264.0))

    assert "—" not in "\n".join([found.section(names()), *found.phone(names())])


# --- the record --------------------------------------------------------------------


def test_the_record_keeps_what_scoring_the_calls_will_need(solver):
    later = [PlannedMove(20, [], [], 0, chip=BENCH_BOOST)]
    solver.answers = {101: plan(263.5, [105], [2], moves=later)}
    found = find(plan(265.5, [101], chip=WILDCARD, counted={101: 30.0}), wildcard=row(263.6))

    record = json.loads(json.dumps(found.record()))
    chip, buy = record["bets"]
    assert record["window"] == EVENTS and record["decided"] == 265.5 and record["repriced"] is False
    assert record["proven"] is True
    assert (buy["kind"], buy["id"], buy["label"], buy["proven"]) == ("buy", 101, CLOSE, True)
    assert (buy["gap"], buy["counted"], buy["break_even"]) == (2.0, 30.0, 6.67)
    assert (buy["with"], buy["without"]) == (265.5, 263.5)
    assert buy["other"] == {"in": [105], "out": [2], "hits": 0, "chips": {"20": BENCH_BOOST}}
    assert (chip["kind"], chip["id"], chip["margin"], chip["later_week"]) == ("chip", WILDCARD, 8.0, 18)


def test_the_section_written_again_with_his_line_is_otherwise_the_same(solver):
    # The section is rendered again once his words are in: the same bets, the
    # same words, his line added.
    solver.answers = {101: plan(264.0, [105])}
    found = find(plan(265.0, [101]))
    before = found.section(names())
    after = found.section(names(), against={101: "A hard run."})

    assert after.replace(" Against: A hard run.", "") == before
