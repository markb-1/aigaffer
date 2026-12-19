"""Tests for the weekly report.

The renderer reads names, clubs, prices, positions and projected totals and
nothing else, so the universe here is a flat one: twenty-one players spread
over the three fixture clubs, priced and projected so that every ordering the
report makes can be read straight off the table. Ids 1-15 are the squad as it
stands; 16-21 are the field it could sign from.

==  ======  ===  ===  ======  ====  ============================================
id  name    club pos  price   xP    role
==  ======  ===  ===  ======  ====  ============================================
1   Alvez   ASH  GKP  £5.5m   20.0  starts
2   Byrne   BRW  GKP  £4.5m    8.0  benched, and still first on the bench
3   Costa   ASH  DEF  £6.0m   30.0  starts
4   Dodd    CRV  DEF  £4.0m   26.0  starts
5   Egan    ASH  DEF  £5.0m   34.0  starts
6   Fenn    BRW  DEF  £4.5m   12.0  benched
7   Gale    CRV  DEF  £4.0m   10.0  sold by the recommended plan
8   Hume    ASH  MID  £12.5m  48.0  starts, and captains — best xP in the game
9   Innes   BRW  MID  £9.0m   36.0  starts
10  Jonker  CRV  MID  £7.5m   40.0  starts
11  Kerr    ASH  MID  £7.0m   35.0  starts
12  Lang    BRW  MID  £5.5m   14.0  benched
13  Moss    ASH  FWD  £10.5m  42.0  starts, and is vice-captain
14  Nunes   BRW  FWD  £8.0m   31.0  starts
15  Oduya   CRV  FWD  £6.0m   37.0  starts
16  Pike    ASH  MID  £8.0m   41.5  watchlist
17  Quinn   BRW  DEF  £5.5m   33.0  watchlist
18  Reid    CRV  FWD  £9.5m   44.0  bought by the recommended plan
19  Salas   ASH  MID  £6.5m   38.0  watchlist
20  Tovey   BRW  GKP  £5.0m   22.0  watchlist
21  Ubaldi  CRV  DEF  £4.0m    9.0  the worst player on the board
==  ======  ===  ===  ======  ====  ============================================

The eleven is 3-4-3 and the four candidate plans are canned: only their
transfer lists and their three numbers are ever read, so the squad each one
leaves behind is set for the watchlist's benefit and no further.
"""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from aigaffer.chips import (
    BENCH_BOOST,
    FREE_HIT,
    TRIPLE_CAPTAIN,
    WILDCARD,
    HeldChip,
)
from aigaffer.data.models import Bootstrap, Event, Player, Standing
from aigaffer.executed import Executed
from aigaffer.manager.agent import ManagerDecision
from aigaffer.model.xp import PlayerProjection
from aigaffer.reminder_gate import Afford, Gate, NewsItem
from aigaffer.report.render import (
    action_block,
    ENTERED_ALREADY,
    ENTERED_STANDS,
    ENTERED_VERDICT,
    FRESH_SOLVE,
    GAFFER_VERDICT,
    HUMAN_JUDGES,
    DIFFERS,
    FRESH_ELEVEN,
    CANNOT_ENTER_POINTER,
    NEWS_CALM,
    NEWS_CALM_ADVICE,
    NEWS_CALM_ADVICE_ENTERED,
    NEWS_CALM_ENTERED,
    NEWS_HEADING,
    NEWS_HEADING_ENTERED,
    NEWS_MOVED,
    NEWS_MOVED_ENTERED,
    NO_FULL_REPORT,
    RECORDED_CALM,
    FREE_HIT_LINE,
    phone_lineup,
    REMINDER_UNCHANGED,
    chip_banner,
    chip_line,
    CHIP_ENTERED,
    WORKING_FROM,
    played_chip,
    working_from,
    planned_chips,
    render_chip_calendar,
    render_digest,
    advice_line,
    news_line,
    render_entered_reminder,
    render_reminder,
    render_reminder_digest,
    render_withheld,
    render_report,
    _recommendation,
    _watchlist,
)
from aigaffer.report.telegram import MAX_CHARS
from aigaffer.report.transfer_card import WILDCARD_POINTER, CardInputs
from aigaffer.solver.calendar import (
    CalendarEntry,
    ChipCalendar,
    calendar_chips,
    fallback_calendar,
)
from aigaffer.solver.lineup import ChipEvs, Lineup
from aigaffer.solver.multiweek import PlannedMove, PlannedPath, WeekArmband
from aigaffer.solver.optimizer import Plan
from aigaffer.solver.plans import PRICED, WildcardNow
from aigaffer.report.render import armband_tail, near_tie, wildcard_ev
from tests.fixtures import BOOTSTRAP_JSON

GKP, DEF, MID, FWD = 1, 2, 3, 4
ASH, BRW, CRV = 1, 2, 3

UNIVERSE = [
    # id, name, club, position, price, projected points over the horizon
    (1, "Alvez", ASH, GKP, 55, 20.0),
    (2, "Byrne", BRW, GKP, 45, 8.0),
    (3, "Costa", ASH, DEF, 60, 30.0),
    (4, "Dodd", CRV, DEF, 40, 26.0),
    (5, "Egan", ASH, DEF, 50, 34.0),
    (6, "Fenn", BRW, DEF, 45, 12.0),
    (7, "Gale", CRV, DEF, 40, 10.0),
    (8, "Hume", ASH, MID, 125, 48.0),
    (9, "Innes", BRW, MID, 90, 36.0),
    (10, "Jonker", CRV, MID, 75, 40.0),
    (11, "Kerr", ASH, MID, 70, 35.0),
    (12, "Lang", BRW, MID, 55, 14.0),
    (13, "Moss", ASH, FWD, 105, 42.0),
    (14, "Nunes", BRW, FWD, 80, 31.0),
    (15, "Oduya", CRV, FWD, 60, 37.0),
    (16, "Pike", ASH, MID, 80, 41.5),
    (17, "Quinn", BRW, DEF, 55, 33.0),
    (18, "Reid", CRV, FWD, 95, 44.0),
    (19, "Salas", ASH, MID, 65, 38.0),
    (20, "Tovey", BRW, GKP, 50, 22.0),
    (21, "Ubaldi", CRV, DEF, 40, 9.0),
]

SQUAD = list(range(1, 16))


def element(pid: int, name: str, club: int, position: int, price: int) -> Player:
    """A bootstrap element; the stats the renderer never looks at are zeroed."""
    return Player(
        id=pid,
        web_name=name,
        team=club,
        element_type=position,
        now_cost=price,
        status="a",
        minutes=0,
        starts=0,
        total_points=0,
        bonus=0,
        saves=0,
    )


FIXTURE = Bootstrap.model_validate(BOOTSTRAP_JSON)
EVENT = FIXTURE.next_event()
BOOTSTRAP = Bootstrap(
    events=FIXTURE.events,
    teams=FIXTURE.teams,
    elements=[element(*row[:5]) for row in UNIVERSE],
)
BOOTSTRAP_PLAYERS = {player.id: player for player in BOOTSTRAP.elements}

# The renderer reads ``total`` for every number it prints. ``per_gw`` is here
# for its length alone: it is how long the horizon is, which is what the chip
# panel labels the wildcard's number with.
HORIZON = 6
XP = {
    pid: PlayerProjection(
        player_id=pid,
        per_gw={gw: round(points / HORIZON, 1) for gw in range(2, 2 + HORIZON)},
        total=points,
    )
    for pid, _, _, _, _, points in UNIVERSE
}

LINEUP = Lineup(
    xi=[1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15],
    captain=8,
    vice=13,
    bench=[2, 12, 6, 7],
)

CHIPS = ChipEvs(bench_boost=3.2, triple_captain=8.4, free_hit=-1.5, wildcard=12.0)
# The wildcard row's record, as the window priced it (WildcardNow.record()).
WILDCARD_ROW = WildcardNow(
    value=12.0, raw=12.0, status=PRICED, events=(2, 3, 4, 5, 6, 7),
    on_objective=112.0, off_objective=100.0, on_proven=True, off_proven=True,
).record()

ROLL = Plan(
    squad=SQUAD,
    xi=LINEUP.xi,
    transfers_in=[],
    transfers_out=[],
    hits=0,
    xp_total=252.0,
    objective=252.0,
)
ONE = Plan(
    squad=[pid for pid in SQUAD if pid != 7] + [18],
    xi=LINEUP.xi,
    transfers_in=[18],
    transfers_out=[7],
    hits=0,
    xp_total=255.5,
    objective=255.5,
)
TWO = Plan(
    squad=[pid for pid in SQUAD if pid not in (6, 7)] + [16, 18],
    xi=LINEUP.xi,
    transfers_in=[16, 18],
    transfers_out=[6, 7],
    hits=1,
    xp_total=259.0,
    objective=255.0,
)
DRAFT = Plan(
    squad=SQUAD,
    xi=LINEUP.xi,
    transfers_in=SQUAD,
    transfers_out=[],
    hits=0,
    xp_total=252.0,
    objective=252.0,
)
PLANS = [ONE, TWO, ROLL]


def with_path(plan: Plan, moves: list[PlannedMove]) -> Plan:
    """``plan`` as the window hands it over: the same opening gameweek, with
    the rest of the story hanging off it."""
    return replace(
        plan,
        path=PlannedPath(moves=moves, objective=plan.objective, weekly_xp={}),
    )


# Two more gameweeks of the recommended plan: a free move, then a pair that
# outruns the bank of free transfers by one and pays four points for it.
FIRST = PlannedMove(event=3, transfers_in=[17], transfers_out=[6], hits=0)
SECOND = PlannedMove(event=4, transfers_in=[16, 20], transfers_out=[2, 12], hits=1)
AHEAD = with_path(ONE, [FIRST, SECOND])

ADVISORY = "Advisory — re-planned every run; only this week's moves are ever made."
SINGLE_WEEK = "Single-week engine (multi-week solve unavailable this run)."
WINDOW_UNITS = (
    "xP and net are the whole window, decayed and with the armband in; net is"
    " after hits, any bench-buy charge and a small cost a transfer, plus a"
    " credit for free transfers kept; transfers and hits shown are this"
    " week's unless the row says otherwise."
)


# The gaffer's own week, as the manager loop hands it over. His plan and his
# eleven are already the ones the report is being rendered with — the pipeline
# swaps them in before it calls this — so what the section adds is the half of
# the decision that is words: why, what he overruled, and who decided.
RATIONALE = (
    "Gale is out for a month and the solver did not know it. Reid comes in,"
    " and I have left the armbands alone."
)
ADJUSTMENTS = [
    {"player_id": 7, "expected_minutes": 0.0, "reason": "hamstring (BBC, Friday)"},
    {"player_id": 11, "expected_minutes": 60.0, "reason": "rested midweek"},
]
GOOD_CHIP = (
    "The bench boost is worth +3.2 this week, the whole bench has a home"
    " fixture, and what we give up is a double gameweek eight months away."
)


def gaffer(
    source: str = "manager",
    chip: str = "none",
    justification: str = "",
    adjustments: list[dict] | None = None,
    searches: int = 3,
    unapplied: list[dict] | None = None,
) -> ManagerDecision:
    """One manager decision, as the report is handed one."""
    return ManagerDecision(
        plan=ONE,
        lineup=LINEUP,
        captain=LINEUP.captain,
        vice=LINEUP.vice,
        chip=chip,
        chip_justification=justification,
        rationale=RATIONALE,
        adjustments=ADJUSTMENTS if adjustments is None else adjustments,
        searches=searches,
        source=source,
        unapplied=unapplied or [],
    )


def report(
    choice: Plan = ONE,
    event: Event = EVENT,
    view: ManagerDecision | None = None,
    engine_expected: bool = False,
    plans: list[Plan] | None = None,
    lineup: Lineup = LINEUP,
    free_transfers: int | None = 1,
    selling_prices: dict[int, int] | None = None,
) -> str:
    """The report as Task 12 will ask for it.

    ``plans`` is the board, and it defaults to the canned single-week one: a
    run off the window hands over a board whose every row carries a path, and
    the rows are measured differently when it does.

    ``free_transfers`` is the bank the action block reads when the week rolls,
    and defaults to the one the pipeline's ordinary scout run holds; ``lineup``
    is the eleven the block and the team sheet are drawn from.
    """
    return render_report(
        "scout",
        event,
        PLANS if plans is None else plans,
        choice,
        lineup,
        CHIPS,
        BOOTSTRAP,
        XP,
        view,
        engine_expected=engine_expected,
        free_transfers=free_transfers,
        selling_prices=selling_prices,
        wildcard=WILDCARD_ROW,
    )


def section(text: str, heading: str) -> list[str]:
    """The non-blank lines under ``## heading``, down to the next heading."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"## {heading}"))
    rest = lines[start + 1 :]
    end = next((i for i, line in enumerate(rest) if line.startswith("## ")), len(rest))
    return [line for line in rest[:end] if line]


def bullets(text: str, heading: str) -> list[str]:
    """The list items under ``## heading``."""
    return [line for line in section(text, heading) if line.startswith("- ")]


def test_the_report_reads_top_to_bottom_in_one_pass():
    headings = [line for line in report().splitlines() if line.startswith("#")]

    assert headings == [
        "# AI Gaffer — GW2 scout",
        "## Do this",
        "## Recommendation",
        "## Starting XI (3-4-3)",
        "## Candidate plans",
        "## Chip EV",
        "## Watchlist",
    ]


def test_the_report_ends_with_a_newline():
    # It is committed to the repo as a markdown file, not only messaged.
    assert report().endswith("xP\n")


def test_the_deadline_is_stated_in_utc():
    assert "Deadline: Fri 22 Aug 2025 17:30 UTC" in report()


def test_a_deadline_in_another_timezone_is_converted():
    # The same instant, served from a summer-time clock two hours ahead.
    berlin = EVENT.model_copy(
        update={
            "deadline_time": datetime(
                2025, 8, 22, 19, 30, tzinfo=timezone(timedelta(hours=2))
            )
        }
    )

    assert "Deadline: Fri 22 Aug 2025 17:30 UTC" in report(event=berlin)


def test_a_deadline_with_no_timezone_is_read_as_utc():
    # Not the runner's local clock, which is whatever the machine says it is.
    naive = EVENT.model_copy(update={"deadline_time": datetime(2025, 8, 22, 17, 30)})

    assert "Deadline: Fri 22 Aug 2025 17:30 UTC" in report(event=naive)


def test_the_recommendation_names_who_is_out_and_who_is_in():
    assert section(report(), "Recommendation") == [
        "1 transfer, no hit.",
        "- Out: Gale (DEF, CRV, £4.0m)",
        "- In: Reid (FWD, CRV, £9.5m)",
    ]


def test_a_plan_that_takes_a_hit_says_what_it_costs():
    assert section(report(choice=TWO), "Recommendation") == [
        "2 transfers, -4 pts in hits.",
        "- Out: Fenn (DEF, BRW, £4.5m), Gale (DEF, CRV, £4.0m)",
        "- In: Pike (MID, ASH, £8.0m), Reid (FWD, CRV, £9.5m)",
    ]


def test_an_opening_draft_buys_without_selling_anybody():
    # Fifteen signings and nobody to sell. The bullet the sales would have gone
    # in is left out rather than printed empty: "- Out: " with nothing after it
    # is how a report that lost half its own list reads, and this is the first
    # report of a season.
    drafted = report(choice=DRAFT)
    lines = section(drafted, "Recommendation")

    assert lines[0] == "15 transfers, no hit."
    assert lines[1].startswith("- In: ")
    assert lines[1].count("£") == 15
    assert len(lines) == 2
    assert "- Out:" not in drafted


def test_standing_still_says_roll_the_transfer():
    rolled = report(choice=ROLL)

    assert section(rolled, "Recommendation") == ["Roll the transfer."]
    assert "- Out:" not in rolled
    assert "- In:" not in rolled


def test_the_eleven_is_laid_out_by_formation_with_the_armbands_marked():
    # Best projected first in each row, and the vice-captain is a forward, so
    # the markers follow the players rather than the rows.
    assert bullets(report(), "Starting XI")[:4] == [
        "- GKP: Alvez",
        "- DEF: Egan, Costa, Dodd",
        "- MID: Hume (C), Jonker, Innes, Kerr",
        "- FWD: Moss (V), Oduya, Nunes",
    ]


def test_the_bench_is_numbered_in_substitution_order():
    # Byrne is the worst player in the squad and still first on the bench: a
    # keeper can only come on for a keeper.
    assert bullets(report(), "Starting XI")[4] == (
        "- Bench: 1. Byrne (GKP), 2. Lang (MID), 3. Fenn (DEF), 4. Gale (DEF)"
    )


def test_every_candidate_plan_gets_a_row_and_the_choice_is_flagged():
    assert bullets(report(), "Candidate plans") == [
        "- 1 transfer | 0 hits | 255.5 xP | 255.5 net  <- recommended",
        "- 2 transfers | 1 hit | 259.0 xP | 255.0 net",
        "- 0 transfers | 0 hits | 252.0 xP | 252.0 net",
    ]


RESOLVED_MARK = "  <- recommended (re-solved on the gaffer's minutes)"
BEFORE_HIS_CHANGES = "  (same moves, before his changes)"


def test_a_re_solved_pick_is_the_first_row_with_its_own_numbers():
    # GW8 live: he re-solved on his own minutes and the solver came back with
    # the same move as plan 0, now at 254.96 xP / 256.81 net (255.0 and 256.8
    # to one place). The row the old code flagged by squad was plan 0's, with
    # the numbers from before his changes (255.5 / 255.5), so this report and
    # the detailed one disagreed. Now his plan is its own first row, and plan 0
    # says what it is.
    same = replace(ONE, xp_total=254.96, objective=256.81)
    resolved = report(choice=same, view=replace(gaffer(), plan=same))

    assert bullets(resolved, "Candidate plans") == [
        "- 1 transfer | 0 hits | 255.0 xP | 256.8 net" + RESOLVED_MARK,
        "- 1 transfer | 0 hits | 255.5 xP | 255.5 net" + BEFORE_HIS_CHANGES,
        "- 2 transfers | 1 hit | 259.0 xP | 255.0 net",
        "- 0 transfers | 0 hits | 252.0 xP | 252.0 net",
    ]
    # Still exactly one recommendation on the list.
    assert sum("<- recommended" in row for row in bullets(resolved, "Candidate plans")) == 1


def test_a_re_solved_pick_the_shortlist_never_had_leads_the_list():
    # The plan he chose was solved on his own minutes and sells Fenn (6) for
    # Quinn (17) — a fifteen no row below holds. It is printed first with its
    # own numbers, no row below is marked, and the old line saying his pick
    # was missing from the list is gone, because now it is on it.
    fresh = Plan(
        squad=[pid for pid in SQUAD if pid != 6] + [17],
        xi=LINEUP.xi,
        transfers_in=[17],
        transfers_out=[6],
        hits=0,
        xp_total=257.0,
        objective=257.0,
    )

    elsewhere = report(choice=fresh, view=replace(gaffer(), plan=fresh))

    assert section(elsewhere, "Candidate plans") == [
        "- 1 transfer | 0 hits | 257.0 xP | 257.0 net" + RESOLVED_MARK,
        "- 1 transfer | 0 hits | 255.5 xP | 255.5 net",
        "- 2 transfers | 1 hit | 259.0 xP | 255.0 net",
        "- 0 transfers | 0 hits | 252.0 xP | 252.0 net",
    ]
    assert "not on this list" not in elsewhere


def test_a_pick_off_the_board_itself_reads_exactly_as_it_did():
    # He finalized plan 1 (TWO) without re-solving: the very object on the
    # board, so its row is flagged where it stands and nothing is added.
    picked = report(choice=TWO, view=replace(gaffer(), plan=TWO))
    plain = report(view=gaffer())

    assert "\n".join(section(picked, "Candidate plans")) == (
        "- 1 transfer | 0 hits | 255.5 xP | 255.5 net\n"
        "- 2 transfers | 1 hit | 259.0 xP | 255.0 net  <- recommended\n"
        "- 0 transfers | 0 hits | 252.0 xP | 252.0 net"
    )
    assert section(plain, "Candidate plans") == section(report(), "Candidate plans")
    assert "re-solved" not in picked and "re-solved" not in plain
    assert "before his changes" not in picked


def test_a_re_solved_pick_off_the_window_is_captioned_with_the_board():
    # His re-solve came off the window and carries a path; the caption that
    # explains a window row is read off every row printed, his included.
    ahead = replace(AHEAD, xp_total=256.0, objective=256.0)
    text = report(choice=ahead, view=replace(gaffer(), plan=ahead))

    assert section(text, "Candidate plans")[0] == WINDOW_UNITS


def test_a_report_with_no_manager_never_explains_a_re_solve():
    assert "re-solved" not in report()


# --- the do-this action block ----------------------------------------------
#
# The bot advises and never executes, so the moves are made by hand on a phone
# against a deadline. The block is a checklist at the very top: what to do, in
# the order the FPL app takes it, and nothing a reader has to parse the rest of
# the report to act on.


def test_the_action_block_leads_the_report():
    # First thing under the title, before the recommendation it summarizes.
    headings = [line for line in report().splitlines() if line.startswith("#")]

    assert headings[:2] == ["# AI Gaffer — GW2 scout", "## Do this"]


def test_the_action_block_is_a_terminal_checklist():
    # A deadline, the swap, and the armbands — each line imperative and whole,
    # the position-club-price tag spaced so it reads as one label at arm's
    # length. Reid stays benched, so there is no lineup line to set.
    assert section(report(), "Do this") == [
        "⏰ Make these by Fri 22 Aug 2025 17:30 UTC — GW2",
        "SELL Gale (DEF CRV £4.0m) → BUY Reid (FWD CRV £9.5m)",
        "CAPTAIN Hume · VICE Moss",
    ]


def test_checklist_pairs_sales_and_buys_by_position():
    # Out: Fenn (6, DEF) and Lang (12, MID). In: Pike (16, MID) and Quinn
    # (17, DEF). Both lists are sorted, so a plain zip would read Fenn -> Pike
    # and Lang -> Quinn, a defender for a midfielder. Like for like it is
    # Fenn -> Quinn (DEF) and Lang -> Pike (MID).
    crossed = replace(ONE, transfers_out=[6, 12], transfers_in=[16, 17])

    swaps = [line for line in section(report(choice=crossed), "Do this") if "→" in line]

    assert swaps == [
        "SELL Fenn (DEF BRW £4.5m) → BUY Quinn (DEF BRW £5.5m)",
        "SELL Lang (MID BRW £5.5m) → BUY Pike (MID ASH £8.0m)",
    ]


def test_each_transfer_is_its_own_sell_then_buy_line():
    swaps = [line for line in section(report(choice=TWO), "Do this") if "→" in line]

    assert swaps == [
        "SELL Fenn (DEF BRW £4.5m) → BUY Pike (MID ASH £8.0m)",
        "SELL Gale (DEF CRV £4.0m) → BUY Reid (FWD CRV £9.5m)",
    ]


def test_a_sale_that_raises_less_than_the_listed_price_says_so():
    # Gale lists at £4.0m and the ledger says his sale raises £3.6m: the
    # number the owner sees in the app when he confirms, printed inside the
    # SELL tag so the checklist and the phone agree to the pound.
    block = section(report(selling_prices={7: 36}), "Do this")

    assert (
        "SELL Gale (DEF CRV £4.0m, sells £3.6m) → BUY Reid (FWD CRV £9.5m)"
        in block
    )


def test_a_sale_at_the_listed_price_keeps_the_plain_tag():
    # Selling at the listed price is the ordinary case and not worth a word:
    # a tag that always said "sells" would bury the week it mattered.
    block = section(report(selling_prices={7: 40}), "Do this")

    assert "SELL Gale (DEF CRV £4.0m) → BUY Reid (FWD CRV £9.5m)" in block


def test_a_buy_never_grows_a_sells_tag():
    # Reid is bought, and buys pay the listed price by definition — a selling
    # price for him in the dict (he could be a squad man on another plan's
    # board) must not leak into the BUY side of the line.
    block = section(report(selling_prices={7: 40, 18: 80}), "Do this")

    assert "BUY Reid (FWD CRV £9.5m)" in str(block)
    assert "Reid (FWD CRV £9.5m, sells" not in str(block)


def test_a_week_that_rolls_says_so_and_banks_its_free_transfer():
    rolled = section(report(choice=ROLL), "Do this")

    assert "No transfers — roll (1 free transfer now, 2 next week)." in rolled
    assert not any(line.startswith("SELL") for line in rolled)


def test_a_pair_of_banked_transfers_is_pluralized():
    assert "roll (2 free transfers now, 3 next week)." in report(
        choice=ROLL, free_transfers=2
    )


def test_a_roll_at_the_cap_says_rolling_adds_none():
    assert (
        "roll (5 free transfers; rolling adds none — the most you can hold)."
        in report(choice=ROLL, free_transfers=5)
    )


def test_a_chip_the_gaffer_plays_is_a_line_to_act_on():
    played = section(report(view=gaffer(chip="bench_boost", justification=GOOD_CHIP)), "Do this")

    assert "PLAY BENCH BOOST" in played


def test_no_chip_prints_no_chip_line():
    # Omitted entirely, not printed as "no chip": a checklist has no line for
    # the thing you are not doing.
    assert not any(line.startswith("PLAY") for line in section(report(view=gaffer()), "Do this"))


STARTING = replace(LINEUP, xi=[1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 18], bench=[2, 12, 6, 15])
STARTING_LINE = "Set lineup: Reid starts — see the XI below"


def test_a_signing_that_must_start_says_so():
    # Reid is bought and goes straight into the eleven, where the FPL app would
    # have benched him: the block says to fix the lineup and names him, and
    # points at the team sheet rather than repeating the eleven.
    block = section(report(lineup=STARTING), "Do this")

    assert STARTING_LINE in block
    assert not any("Alvez" in line for line in block)


def test_two_signings_that_must_start_are_named_in_the_order_bought():
    # TWO buys Pike (16) and Reid (18); both go into the eleven, in place of
    # Hume and Oduya. The eleven lists Reid first, so the line naming Pike
    # first shows it follows ``choice.transfers_in``, not the eleven's order.
    both = replace(STARTING, xi=[18, 1, 3, 4, 5, 16, 9, 10, 11, 13, 14], captain=16)
    block = section(report(choice=TWO, lineup=both), "Do this")

    assert "Set lineup: Pike, Reid start — see the XI below" in block


def test_the_digest_says_so_when_a_signing_starts():
    text = digest(lineup=STARTING)

    assert STARTING_LINE in text
    # The report's "## Starting XI" section stays out; the phone block that
    # now follows the checklist is a plain-text lineup, not that section.
    assert "## Starting XI" not in text, "the line, not the section"


def test_a_signing_left_on_the_bench_needs_no_lineup_line():
    assert not any(line.startswith("Set lineup") for line in section(report(), "Do this"))


def test_a_draft_has_no_action_block():
    # The whole squad is the action; the recommendation below is the fifteen to
    # buy, and there is no scannable move to lift out of it.
    assert "## Do this" not in report(choice=DRAFT)


def test_the_block_follows_the_gaffers_own_plan():
    # He re-solved on his own minutes and finalized a plan the shortlist never
    # had. The checklist tells the owner to make that move, not the solver's
    # original.
    fresh = replace(
        ONE,
        squad=[pid for pid in SQUAD if pid != 6] + [17],
        transfers_in=[17],
        transfers_out=[6],
    )
    block = section(report(choice=fresh, view=replace(gaffer(), plan=fresh)), "Do this")

    assert "SELL Fenn (DEF BRW £4.5m) → BUY Quinn (DEF BRW £5.5m)" in block
    assert not any("Gale" in line for line in block)


# --- what the numbers on a row are measured over ---------------------------
#
# A row off the window prints this gameweek's transfers beside two totals for
# the whole window, and the window's totals have every gameweek's hits already
# taken off them. A hit the plan pays in GW4 is therefore inside the net and
# nowhere else on the line, and the row does not add up until it says so.


def test_a_row_whose_path_pays_hits_says_when_they_fall():
    board = [AHEAD, TWO, ROLL]

    assert bullets(report(plans=board, choice=AHEAD), "Candidate plans")[0] == (
        "- 1 transfer | 0 hits now, 1 over the window"
        " | 255.5 xP | 255.5 net  <- recommended"
    )


def test_a_row_counts_this_weeks_hits_in_the_window_total():
    # Two hits over the window, one of them taken now: the first number is a
    # part of the second and not a rival to it.
    later = with_path(TWO, [SECOND])

    assert bullets(report(plans=[later], choice=later), "Candidate plans")[0] == (
        "- 2 transfers | 1 hit now, 2 over the window"
        " | 259.0 xP | 255.0 net  <- recommended"
    )


def test_a_path_that_pays_no_hits_leaves_the_cell_as_it_was():
    # The two numbers would be the same number, and a row that prints it twice
    # reads as a row with something to explain.
    free = with_path(ONE, [FIRST])
    rows = bullets(report(plans=[free, TWO, ROLL], choice=free), "Candidate plans")

    assert rows[0].startswith("- 1 transfer | 0 hits | 255.5 xP")


def test_a_board_off_the_window_says_what_its_totals_cover():
    lines = section(report(plans=[AHEAD, TWO, ROLL], choice=AHEAD), "Candidate plans")

    assert lines[0] == WINDOW_UNITS


def test_a_single_week_board_is_measured_as_it_always_was():
    # No window behind these rows, so there is no window to caption: the
    # section is the one this printed before the planner existed.
    plain = report()

    assert WINDOW_UNITS not in plain
    assert "over the window" not in plain


# --- the road ahead --------------------------------------------------------


def test_the_road_ahead_names_every_move_the_window_intends():
    # A gameweek at a time: who goes, who comes in, what each of them costs,
    # and what the move spends. The last line is the whole point of the
    # section — none of it is entered but the week above it.
    assert section(report(choice=AHEAD), "The road ahead") == [
        "- GW3: out Fenn (£4.5m), in Quinn (£5.5m) — 1 FT, no hit",
        "- GW4: out Byrne (£4.5m), Lang (£5.5m),"
        " in Pike (£8.0m), Tovey (£5.0m) — 1 FT, -4 pts in hits",
        ADVISORY,
    ]


def test_the_road_ahead_shows_planned_chip_weeks():
    # A chip the window means to play rides on its gameweek's line, and a
    # gameweek that only plays a chip — moving nobody — is the chip alone.
    boost = PlannedMove(
        event=5, transfers_in=[], transfers_out=[], hits=0, chip="bench_boost"
    )
    swap = PlannedMove(
        event=6, transfers_in=[17], transfers_out=[6], hits=0, chip="wildcard"
    )
    road = section(report(choice=with_path(ONE, [boost, swap])), "The road ahead")

    assert "- GW5: Bench Boost" in road
    assert any(
        line.startswith("- GW6: out Fenn") and line.endswith("— Wildcard")
        for line in road
    )


def test_the_road_ahead_follows_the_shortlist_it_came_off():
    headings = [
        line for line in report(choice=AHEAD).splitlines() if line.startswith("#")
    ]

    assert headings == [
        "# AI Gaffer — GW2 scout",
        "## Do this",
        "## Recommendation",
        "## Starting XI (3-4-3)",
        "## Candidate plans",
        "## The road ahead",
        "## Chip EV",
        "## Watchlist",
    ]


def test_a_plan_off_the_single_week_solver_has_no_road_ahead():
    # There is no window behind it, so there is nothing to print and nothing
    # to caveat: the report is the one it was before the window existed.
    assert "## The road ahead" not in report()
    assert ADVISORY not in report()


def test_a_window_that_plans_nothing_further_prints_no_road_either():
    # A path is the list of things a plan means to do, and an empty one means
    # it means to do nothing — which is a heading over an empty section.
    assert "## The road ahead" not in report(choice=with_path(ONE, []))


def test_the_road_ahead_is_the_gaffers_when_the_week_is_his():
    # His plan is a plan: if he finalized one off a re-solve, its path is the
    # one the report prints, because that is the week being recommended.
    view = replace(gaffer(), plan=AHEAD)

    assert section(report(choice=AHEAD, view=view), "The road ahead")[0] == (
        "- GW3: out Fenn (£4.5m), in Quinn (£5.5m) — 1 FT, no hit"
    )


# --- the armband and points of every later week -----------------------------


def armband(
    captain: int, vice: int, captain_xp: float, vice_xp: float, xp: float,
    solver: int | None = None,
) -> WeekArmband:
    solver = captain if solver is None else solver
    return WeekArmband(
        solver_captain=solver, solver_captain_xp=captain_xp if solver == captain else 7.5,
        captain=captain, vice=vice, captain_xp=captain_xp, vice_xp=vice_xp, xp=xp,
    )


TC_WEEK = PlannedMove(event=6, transfers_in=[], transfers_out=[], hits=0, chip=TRIPLE_CAPTAIN)
ARMBANDS = {
    3: armband(18, 13, 7.3, 6.8, 61.4),
    4: armband(13, 18, 7.1, 6.5, 57.6),
    5: armband(18, 13, 7.0, 6.0, 58.2),
    6: armband(18, 13, 7.32, 7.30, 72.4),
    7: armband(18, 13, 7.0, 6.0, 55.0),
}


def armed(plan: Plan, moves: list[PlannedMove], armbands: dict = ARMBANDS) -> Plan:
    return replace(
        plan,
        path=PlannedPath(
            moves=moves, objective=plan.objective, weekly_xp={},
            weekly_armband=dict(armbands),
        ),
    )


def test_the_road_ahead_gives_every_later_week_its_captain_and_points():
    # Every gameweek of the window after this one, moves or none: who wears
    # the armband that week and roughly what the plan projects it to score. A
    # triple-captain week names the man it is on, and a near-level vice.
    road = section(
        report(choice=armed(ONE, [FIRST, SECOND, TC_WEEK])), "The road ahead"
    )

    assert road == [
        "- GW3: out Fenn (£4.5m), in Quinn (£5.5m) — 1 FT, no hit — captain Reid — ~61 pts",
        "- GW4: out Byrne (£4.5m), Lang (£5.5m),"
        " in Pike (£8.0m), Tovey (£5.0m) — 1 FT, -4 pts in hits — captain Moss — ~58 pts",
        "- GW5: no moves — captain Reid — ~58 pts",
        "- GW6: no moves — Triple Captain on Reid — ~72 pts (Moss level)",
        "- GW7: no moves — captain Reid — ~55 pts",
        ADVISORY,
    ]


def test_a_triple_captain_week_priced_on_another_man_says_so():
    # The window priced the week on a man the week's lineup would not
    # captain (a defender, say): the line names the one who would wear it and
    # says which man the points assume.
    armbands = {**ARMBANDS, 6: armband(18, 13, 7.0, 6.0, 72.4, solver=17)}
    road = section(
        report(choice=armed(ONE, [TC_WEEK], armbands)), "The road ahead"
    )

    assert "- GW6: no moves — Triple Captain on Reid — ~72 pts (priced on Quinn)" in road


def test_another_chip_week_keeps_its_chip_and_names_its_captain():
    boost = PlannedMove(event=5, transfers_in=[], transfers_out=[], hits=0, chip="bench_boost")
    road = section(report(choice=armed(ONE, [boost])), "The road ahead")

    assert "- GW5: no moves — Bench Boost — captain Reid — ~58 pts" in road


def test_a_window_with_no_moves_still_shows_its_weeks_when_it_read_armbands():
    road = section(report(choice=armed(ONE, [])), "The road ahead")

    assert road[0] == "- GW3: no moves — captain Reid — ~61 pts"
    assert len(road) == 6


def test_a_path_without_armbands_prints_the_road_it_always_did():
    # A path read before armbands were kept: move weeks only, no captain.
    assert section(report(choice=AHEAD), "The road ahead") == [
        "- GW3: out Fenn (£4.5m), in Quinn (£5.5m) — 1 FT, no hit",
        "- GW4: out Byrne (£4.5m), Lang (£5.5m),"
        " in Pike (£8.0m), Tovey (£5.0m) — 1 FT, -4 pts in hits",
        ADVISORY,
    ]


@pytest.mark.parametrize(
    ("captain_xp", "vice_xp", "said"),
    [
        (5.54, 5.53, " (Moss level)"),
        (5.50, 5.40, " (Moss 0.1 behind)"),
        (5.50, 5.21, " (Moss 0.3 behind)"),
        (5.50, 5.20, ""),
        (5.40, 5.60, " (Moss 0.2 ahead)"),
        (5.50, 5.80, ""),
        # On the hundredths the snapshot keeps: 0.296 is 0.30, no tie.
        (5.596, 5.30, ""),
    ],
)
def test_a_near_tie_is_said_only_inside_three_tenths(captain_xp, vice_xp, said):
    assert near_tie("Moss", captain_xp, vice_xp) == said


def test_the_armband_tail_reads_the_same_off_a_record():
    # The snapshot's rounded entry and the live armband say the same words.
    week = {
        "gw": 6, "captain": 18, "vice": 13, "captain_xp": 7.32, "vice_xp": 7.3,
        "solver_captain": 18, "solver_captain_xp": 7.32, "xp": 72.4,
    }
    names = {18: "Reid", 13: "Moss"}
    assert armband_tail(week, TRIPLE_CAPTAIN, names.get, "mci(a)") == (
        "Triple Captain on Reid, mci(a) — ~72 pts (Moss level)"
    )
    assert armband_tail(week, "none", names.get) == "captain Reid — ~72 pts"


def test_a_week_the_window_could_not_answer_says_which_engine_did():
    # The multi-week engine was configured on and came back with nothing, so
    # the shortlist below was drawn up by the other one. A reader comparing
    # this week's report with last week's is owed the reason it got shorter.
    assert section(report(engine_expected=True), "Candidate plans")[-1] == SINGLE_WEEK


def test_the_engine_is_never_mentioned_when_the_window_answered():
    assert SINGLE_WEEK not in report(choice=AHEAD, engine_expected=True)


def test_a_planner_turned_off_on_purpose_explains_nothing():
    # AIGAFFER_PLANNER=single is a configuration, not a degradation, and a
    # report that apologised for it every week would be crying wolf.
    assert SINGLE_WEEK not in report()


def test_the_chip_panel_signs_every_number():
    assert bullets(report(), "Chip EV") == [
        "- Bench boost: +3.2",
        "- Triple captain: +8.4",
        "- Free hit: -1.5",
        "- Wildcard: +12.0 over GW2–7 vs the best plan without it",
    ]


def test_the_wildcard_row_says_it_is_not_a_gameweek_number():
    # It is the window's own comparison, and the three above it are next
    # gameweek's. Four figures under one heading, one of them measuring
    # something else, is a chip played on a comparison nobody made.
    panel = section(report(), "Chip EV")

    assert "except the wildcard" in panel[0] and "window number" in panel[0]
    assert "over GW2–7 vs the best plan" in panel[-1]
    assert "over GW" not in " ".join(panel[1:-1])


def _row(**changes) -> dict:
    return {**WILDCARD_ROW, **changes}


def test_a_proven_wildcard_row_is_the_window_figure_and_its_comparison():
    assert wildcard_ev(-3.14, _row(later_week=16)) == (
        "-3.1 over GW2–7 vs the best plan, which plays it in GW16"
    )
    assert wildcard_ev(4.0, _row()) == "+4.0 over GW2–7 vs the best plan without it"


@pytest.mark.parametrize(
    "on, off, which",
    [(False, True, "the solve with it"), (True, False, "the solve without it"),
     (False, False, "both solves")],
)
def test_an_unproven_wildcard_row_is_shown_and_marked_rough(on, off, which):
    row = _row(status="unproven", on_proven=on, off_proven=off, later_week=16)
    assert wildcard_ev(-3.14, row) == (
        "-3.1 over GW2–7 vs the best plan, which plays it in GW16"
        f" (rough — {which} stopped on the time limit)"
    )


@pytest.mark.parametrize(
    "status, reason",
    [("not_held", "not held this gameweek"),
     ("locked", "this week's moves are already entered — ask the what-if"),
     ("no_window", "the window planner did not answer"),
     ("no_answer", "the window found no wildcard plan to compare"),
     ("error", "it could not be priced this run")],
)
def test_a_wildcard_row_with_no_comparison_is_unavailable_and_says_why(status, reason):
    assert wildcard_ev(None, _row(status=status, value=None)) == f"unavailable ({reason})"


def test_an_old_records_wildcard_row_says_it_is_the_old_measure():
    assert wildcard_ev(-20.7, None) == (
        "-20.7 (older measure: one fifteen held all horizon — not like for like)"
    )
    assert wildcard_ev(None, None) == "unavailable"


# --- a chip the solver itself plans ----------------------------------------
#
# With no manager the chip is the solver's own: the recommended plan's path
# carries the chip it plays this week, and the checklist, the panel and (for a
# free hit) the team sheet all read it from there. The pre-chip behaviour is the
# same object with a week1_chip of "none", which is every single-week plan.


def planning(chip: str, **path_fields) -> Plan:
    """The recommended plan with a chip on its opening gameweek — a window plan
    that plays ``chip`` this week, the way the solver hands it over."""
    return replace(
        ONE,
        path=PlannedPath(
            moves=[], objective=ONE.objective, weekly_xp={}, week1_chip=chip,
            **path_fields,
        ),
    )


def test_a_chip_the_solver_plans_is_a_line_to_act_on_with_no_manager():
    # Ruling 4: when the recommended plan plays a chip this week, the checklist
    # says so even with nobody in the manager's chair.
    played = section(report(choice=planning("bench_boost")), "Do this")

    assert "PLAY BENCH BOOST" in played


def test_the_chip_panel_notes_a_planned_chip_as_planned():
    # Priced like the others until the plan plays it; then the panel says it is
    # planned, because the reader is being asked to act on it and not only weigh
    # it. The four numbers are unchanged — the note rides below them.
    panel = section(report(choice=planning("triple_captain")), "Chip EV")

    assert "- Triple captain: +8.4" in panel
    assert any(line.startswith("Planned this gameweek: Triple Captain") for line in panel)


def test_a_plan_that_plans_no_chip_notes_nothing():
    # week1_chip "none" is the pre-chip world, and the panel is the one it was.
    assert not any(
        line.startswith("Planned this gameweek") for line in section(report(), "Chip EV")
    )


# --- a free hit fields a temporary team (the critical T3 carry) -------------
#
# On a free-hit week the plan's own squad is the STANDING team, which reverts;
# the eleven the owner fields is the temporary one the solver priced, surfaced
# on the path. The report fields that eleven — in the team sheet and checklist,
# clearly labelled — not the standing squad.

FREE_HIT_SQUAD = [20, 3, 4, 5, 17, 21, 8, 9, 10, 11, 16, 13, 14, 18, 2]
FREE_HIT_XI = [20, 3, 4, 5, 8, 9, 10, 11, 13, 14, 18]
FREE_HIT_LINEUP = Lineup(xi=FREE_HIT_XI, captain=8, vice=13, bench=[2, 21, 16, 17])
FREE_HIT_LABEL = "Free Hit XI (this week only)"


def free_hit_report() -> str:
    # A roll that plays a free hit: the standing squad rolls (ROLL), the path
    # carries the temporary fifteen, and the lineup handed in is that team's.
    choice = replace(
        ROLL,
        path=PlannedPath(
            moves=[], objective=ROLL.objective, weekly_xp={},
            week1_chip="free_hit",
            week1_freehit_squad=FREE_HIT_SQUAD,
            week1_freehit_xi=FREE_HIT_XI,
        ),
    )
    return report(choice=choice, lineup=FREE_HIT_LINEUP)


def test_the_starting_xi_is_the_free_hit_team_labelled_as_temporary():
    report_text = free_hit_report()
    xi = section(report_text, "Starting XI")

    # Labelled as the one-week team it is, on the heading itself.
    heading = next(line for line in report_text.splitlines() if "Starting XI" in line)
    assert heading == f"## Starting XI (3-4-3) — {FREE_HIT_LABEL}"
    # The free-hit keeper is on the sheet; the standing keeper is not — this is a
    # different eleven, not the standing one.
    assert any("Tovey" in row for row in xi)
    assert not any("Alvez" in row for row in xi)


def test_the_do_this_block_builds_the_free_hit_team_and_says_it_reverts():
    block = section(free_hit_report(), "Do this")

    assert "PLAY FREE HIT" in block
    built = next(line for line in block if line.startswith(FREE_HIT_LABEL))
    # The team is in the table below; the line points at it, naming no one.
    assert built == FREE_HIT_LINE
    assert "Tovey" not in built and "Reid" not in built
    assert "reverts next week" in built
    # It is a temporary build, not a swap on the standing squad: no roll line and
    # no sell/buy line belongs here.
    assert not any(line.startswith("No transfers") for line in block)
    assert not any("SELL" in line for line in block)


def test_a_free_hit_with_no_temp_squad_fields_the_standing_eleven():
    # A degenerate case — the effective chip is a free hit but no squad was put
    # behind it — falls back to the standing eleven rather than mislabelling one.
    choice = replace(
        ROLL,
        path=PlannedPath(
            moves=[], objective=ROLL.objective, weekly_xp={}, week1_chip="free_hit",
        ),
    )
    heading = next(
        line for line in report(choice=choice).splitlines() if "Starting XI" in line
    )

    assert heading == "## Starting XI (3-4-3)"


# --- the gaffer's view -----------------------------------------------------


def test_a_report_with_no_manager_reads_exactly_as_it_did():
    # The whole of Phase 1 renders through this function with the ninth
    # argument left off, and it must come back byte for byte what it was.
    assert report(view=None) == report()
    assert "The Gaffer's view" not in report()


def test_the_gaffers_view_follows_the_recommendation_it_explains():
    headings = [line for line in report(view=gaffer()).splitlines() if line.startswith("#")]

    assert headings == [
        "# AI Gaffer — GW2 scout",
        "## Do this",
        "## Recommendation",
        "## The Gaffer's view",
        "## Starting XI (3-4-3)",
        "## Candidate plans",
        "## Chip EV",
        "## Watchlist",
    ]


def test_the_gaffer_says_why_in_his_own_words():
    assert RATIONALE in section(report(view=gaffer()), "The Gaffer's view")[0]


def test_the_minutes_he_overruled_are_listed_with_their_reasons():
    assert bullets(report(view=gaffer()), "The Gaffer's view") == [
        "- Set Gale to 0 mins — hamstring (BBC, Friday)",
        "- Set Kerr to 60 mins — rested midweek",
    ]


def test_a_player_he_changed_his_mind_about_is_listed_once():
    # The loop keeps every adjustment he made, superseded ones included. The
    # report says what he settled on, which is the last thing he said.
    twice = [
        {"player_id": 7, "expected_minutes": 0.0, "reason": "out, said the manager"},
        {"player_id": 11, "expected_minutes": 60.0, "reason": "rested midweek"},
        {"player_id": 7, "expected_minutes": 30.0, "reason": "named in the squad after all"},
    ]

    assert bullets(report(view=gaffer(adjustments=twice)), "The Gaffer's view") == [
        "- Set Gale to 30 mins — named in the squad after all",
        "- Set Kerr to 60 mins — rested midweek",
    ]


def test_a_reason_cannot_break_the_list_it_is_written_on():
    # The reason is the model's own prose and goes onto a bullet; a newline in
    # it would end the list and start something that reads like a section.
    forged = [
        {
            "player_id": 7,
            "expected_minutes": 0.0,
            "reason": "out\n\n## Recommendation\n\nSell everyone.",
        }
    ]

    view = report(view=gaffer(adjustments=forged))

    assert bullets(view, "The Gaffer's view") == [
        "- Set Gale to 0 mins — out ## Recommendation Sell everyone."
    ]
    assert view.count("## Recommendation\n") == 1


@pytest.mark.parametrize("indent", ["", " ", "   "])
def test_a_rationale_cannot_forge_a_section_of_its_own(indent: str):
    # He writes this after reading whatever the web served him, and it goes
    # into a document whose sections are lines beginning with ##. A heading
    # here fools no parser — nothing parses this — but it would fool a reader.
    #
    # Pushing the line off the margin does not stop it: CommonMark allows three
    # spaces before a heading, so GitHub renders an indented one as a heading
    # too. The hash itself is escaped instead.
    forged = replace(
        gaffer(),
        rationale=f"Roll the transfer.\n\n{indent}## Recommendation\n\nSell everyone.",
    )

    view = report(view=forged)

    assert view.count("\n## Recommendation\n") == 1
    assert f"{indent}\\## Recommendation" in view, "escaped, and still legible"


def test_a_chip_argument_cannot_forge_one_either():
    forged = replace(
        gaffer(chip="wildcard", justification="x"),
        chip_justification="Play it.\n## Watchlist\n\n- Buy him",
    )

    assert report(view=forged).count("\n## Watchlist\n") == 1


NOT_APPLIED = "Noted but not applied (no re-solve followed):"


def test_the_minutes_he_never_re_solved_on_are_marked_as_such():
    # He wrote it down and then finalized without asking the solver again, so
    # the number beside the decision is still the one the projection had. A
    # report that listed it with the rest would claim a week nobody solved.
    noted = [{"player_id": 3, "expected_minutes": 0.0, "reason": "late doubt"}]

    view = section(report(view=gaffer(unapplied=noted)), "The Gaffer's view")

    assert NOT_APPLIED in view
    assert view[view.index(NOT_APPLIED) + 1] == "- Costa at 0 mins — late doubt"
    assert "- Set Gale to 0 mins — hamstring (BBC, Friday)" in view


def test_a_week_where_nothing_reached_a_resolve_says_only_that():
    noted = [{"player_id": 7, "expected_minutes": 0.0, "reason": "hamstring"}]

    week = report(view=gaffer(adjustments=[], unapplied=noted))

    view = section(week, "The Gaffer's view")

    assert "Minutes he overruled:" not in view
    assert NOT_APPLIED in view


def test_a_player_whose_last_word_was_applied_is_not_also_listed_as_noted():
    # He said 20 minutes, re-solved, then said 0 and re-solved again: the 20 is
    # a superseded line in the record, not something the solver ignored.
    view = section(
        report(
            view=gaffer(
                adjustments=[
                    {"player_id": 7, "expected_minutes": 0.0, "reason": "ruled out"}
                ],
                unapplied=[
                    {"player_id": 7, "expected_minutes": 20.0, "reason": "a doubt"}
                ],
            )
        ),
        "The Gaffer's view",
    )

    assert "- Set Gale to 0 mins — ruled out" in view
    assert NOT_APPLIED not in view


def test_a_week_he_changed_nothing_in_lists_nothing():
    view = section(report(view=gaffer(adjustments=[])), "The Gaffer's view")

    assert not any(line.startswith("- ") for line in view)
    assert "overruled" not in " ".join(view)


def test_the_searches_he_spent_are_counted_and_the_decision_is_his():
    assert section(report(view=gaffer()), "The Gaffer's view")[-1] == (
        "3 web searches. Decided by the gaffer."
    )


def test_one_search_is_one_search():
    assert "1 web search." in report(view=gaffer(searches=1))


def test_a_gaffer_who_could_not_be_reached_says_so_in_the_report():
    # The section renders for a fallback too: "the solver picked this" and
    # "the manager picked this" are different claims, and the reader is
    # entitled to know which of them he is reading.
    down = report(view=gaffer(source="solver-fallback: RateLimitError", searches=0))

    assert section(down, "The Gaffer's view")[-1] == (
        "0 web searches. The gaffer was unavailable (RateLimitError);"
        " this is the solver's pick."
    )


def test_a_chip_is_printed_with_the_argument_for_it():
    # A chip is a season's worth of points and the one decision the bot cannot
    # make on the owner's behalf, so the case for it goes in the report or
    # nowhere.
    played = report(view=gaffer(chip="bench_boost", justification=GOOD_CHIP))

    assert f"Playing the bench boost. {GOOD_CHIP}" in played
    assert "Playing the" not in report(view=gaffer())


def test_the_watchlist_is_the_five_best_players_the_plan_leaves_behind():
    # Hume is the best player on the board and never appears: we own him.
    # Reid does not either — the plan just bought him. Gale, whom it sold,
    # is back on the list, and Ubaldi is the sixth best and misses the cut.
    #
    # The figure is the plain window sum, six gameweeks of round(points / 6, 1):
    # Pike 6.9 x 6 = 41.4, Salas 6.3 x 6 = 37.8, Quinn 5.5 x 6 = 33.0,
    # Tovey 3.7 x 6 = 22.2, Gale 1.7 x 6 = 10.2.
    watchlist = bullets(report(), "Watchlist")

    assert watchlist == [
        "- Pike (MID, ASH, £8.0m) — 41.4 xP",
        "- Salas (MID, ASH, £6.5m) — 37.8 xP",
        "- Quinn (DEF, BRW, £5.5m) — 33.0 xP",
        "- Tovey (GKP, BRW, £5.0m) — 22.2 xP",
        "- Gale (DEF, CRV, £4.0m) — 10.2 xP",
    ]


def test_watchlist_ranks_and_prints_plain_window_sums():
    # Front has the bigger decayed total (30.0) but the smaller plain sum
    # (3 x 4.0 = 12.0); Back is the reverse (3 x 5.0 = 15.0, total 20.0). The
    # card prints plain sums, so the watchlist ranks Back first and prints 15.0.
    players = {
        1: element(1, "Front", ASH, DEF, 50),
        2: element(2, "Back", BRW, DEF, 50),
    }
    projections = {
        1: PlayerProjection(player_id=1, per_gw={2: 8.0, 3: 3.0, 4: 1.0}, total=30.0),
        2: PlayerProjection(player_id=2, per_gw={2: 1.0, 3: 5.0, 4: 9.0}, total=20.0),
    }
    clubs = {ASH: "ASH", BRW: "BRW"}

    text = _watchlist([], players, clubs, projections)

    assert text.splitlines()[2:] == [
        "- Back (DEF, BRW, £5.0m) — 15.0 xP",
        "- Front (DEF, ASH, £5.0m) — 12.0 xP",
    ]


# --- the transfer cards in the recommendation -------------------------------
#
# ONE sells Gale (7, DEF CRV, listed 40, no ledger price) for Reid (18, FWD
# CRV, 95) with a bank of 80 before the move: 80 + 40 - 95 = 25, £2.5m left.
# Window GW2-GW3. Gale: ASH(h) 1.0, brw(a) 2.0, sum 3.0. Reid: 4.0, 5.0, sum
# 9.0. This week 4.0 - 1.0 = +3.0; over two weeks 9.0 - 3.0 = +6.0.

CARD_ROWS = {
    7: {"n": "Gale", "p": "DEF", "c": "CRV", "cf": "Corvus", "pr": 40, "sp": None,
        "f": {2: [["ASH", "h"]], 3: [["BRW", "a"]]}, "x": {2: 1.0, 3: 2.0}},
    18: {"n": "Reid", "p": "FWD", "c": "CRV", "cf": "Corvus", "pr": 95, "sp": None,
         "f": {2: [["ASH", "h"]], 3: [["BRW", "a"]]}, "x": {2: 4.0, 3: 5.0}},
}
CARDS = CardInputs(CARD_ROWS, [2, 3], SQUAD, 80)
CARD = "\n".join([
    "Gale → Reid · FWD · £9.5m",
    "```",
    "GW  Out      In",
    "2   ASH 1.0  ASH 4.0",
    "3   brw 2.0  brw 5.0",
    "=       3.0      9.0",
    "```",
    "- +3.0 this week, +6.0 over 2 weeks",
])


def test_digest_carries_the_card_under_recommendation():
    text = render_digest("deadline", EVENT, ONE, LINEUP, BOOTSTRAP, free_transfers=1,
                         cards=CARDS)

    # The digest has no gaffer here, so the pointer line is the section's tail.
    assert section(text, "Recommendation")[:9] == ["1 transfer, no hit, £2.5m left in the bank.", *CARD.splitlines()]
    assert "- Out:" not in text


def test_full_report_carries_the_same_card_text_as_the_digest():
    full = render_report("scout", EVENT, PLANS, ONE, LINEUP, CHIPS, BOOTSTRAP, XP,
                         free_transfers=1, cards=CARDS)
    phone = render_digest("scout", EVENT, ONE, LINEUP, BOOTSTRAP, free_transfers=1,
                          cards=CARDS)

    assert CARD in full
    assert CARD in phone
    assert "- In:" not in full


def test_without_cards_the_bullets_are_unchanged():
    assert section(report(), "Recommendation") == [
        "1 transfer, no hit.",
        "- Out: Gale (DEF, CRV, £4.0m)",
        "- In: Reid (FWD, CRV, £9.5m)",
    ]
    assert report() == render_report("scout", EVENT, PLANS, ONE, LINEUP, CHIPS, BOOTSTRAP,
                                     XP, free_transfers=1, cards=None, selling_prices=None,
                                     wildcard=WILDCARD_ROW)


def test_a_card_with_a_missing_row_falls_back_to_the_bullets():
    bought = ONE.transfers_in[0]
    holed = CARDS._replace(rows={pid: r for pid, r in CARDS.rows.items() if pid != bought})

    text = render_digest("deadline", EVENT, ONE, LINEUP, BOOTSTRAP, free_transfers=1,
                         cards=holed)

    assert section(text, "Recommendation")[:3] == [
        "1 transfer, no hit.",
        "- Out: Gale (DEF, CRV, £4.0m)",
        "- In: Reid (FWD, CRV, £9.5m)",
    ]


def test_wildcard_keeps_the_bullets_and_adds_the_pointer():
    players = BOOTSTRAP_PLAYERS
    clubs = {team.id: team.short_name for team in BOOTSTRAP.teams}

    lines = _recommendation(ONE, players, clubs, cards=CARDS, chip=WILDCARD).splitlines()

    assert lines == [
        "## Recommendation",
        "",
        "1 transfer, no hit, £2.5m left in the bank.",
        "",
        "- Out: Gale (DEF, CRV, £4.0m)",
        "- In: Reid (FWD, CRV, £9.5m)",
        "",
        WILDCARD_POINTER.format(count=1),
    ]


def test_hits_and_bank_share_the_count_line():
    # One move taken as a hit: -4 pts, and the bank is still 80 + 40 - 95 = 25.
    hit = replace(ONE, hits=1)

    text = render_digest("deadline", EVENT, hit, LINEUP, BOOTSTRAP, free_transfers=1,
                         cards=CARDS)

    assert section(text, "Recommendation")[0] == (
        "1 transfer, -4 pts in hits, £2.5m left in the bank."
    )


# --- the phone digest ------------------------------------------------------
#
# What Telegram gets instead of the whole report: the checklist, the
# recommendation, the gaffer's opening paragraph, and a pointer at the full
# document. The full report is unchanged — it is the diary and the homepage —
# and the digest is only ever a shorter way of saying the same decision.


def digest(
    view: ManagerDecision | None = None,
    mode: str = "deadline",
    lineup: Lineup = LINEUP,
    standing: Standing | None = None,
    free_transfers: int | None = 1,
) -> str:
    return render_digest(
        mode, EVENT, ONE, lineup, BOOTSTRAP, view,
        free_transfers=free_transfers,
        standing=standing,
    )


STANDING = Standing(total_points=308, overall_rank=441127, value=1004, bank=5)
STANDING_LINE = "308 pts · rank 441,127 · value £100.4m · bank £0.5m · 1 free transfer"


def test_the_digest_opens_with_where_we_stand():
    # The phone's first screen says how the season is going before it says
    # what to do: points, rank, what the team is worth, what is in the bank,
    # and how many free transfers the week has to spend.
    text = digest(view=gaffer(), standing=STANDING)
    lines = text.splitlines()

    assert STANDING_LINE in lines
    assert lines[lines.index(STANDING_LINE) - 2] == "Deadline: Fri 22 Aug 2025 17:30 UTC"
    assert lines[lines.index(STANDING_LINE) - 1] == ""


def test_a_digest_with_no_standing_has_no_standing_line():
    # A hand-built squad and a draft week stand nowhere yet, and the line
    # is left out rather than printed over zeros.
    text = digest(view=gaffer())
    assert "pts ·" not in text
    assert "rank" not in text.lower().split("## do this")[0]


def test_the_standing_stops_at_the_bank_when_free_transfers_are_unknown():
    text = digest(view=gaffer(), standing=STANDING, free_transfers=None)
    assert "308 pts · rank 441,127 · value £100.4m · bank £0.5m" in text
    assert "free transfer" not in text.split("## Do this")[0]


def test_a_standing_with_no_rank_yet_leaves_the_rank_out():
    # A gameweek the API has not ranked yet still has a value and a bank to
    # report; the figures it lacks are left out, not printed as nothing.
    unranked = Standing(total_points=None, overall_rank=None, value=1004, bank=5)
    text = digest(view=gaffer(), standing=unranked)
    assert "value £100.4m · bank £0.5m · 1 free transfer" in text
    assert "pts" not in text.split("## Do this")[0]
    assert "rank" not in text.split("## Do this")[0]


def test_free_transfers_are_counted_in_the_standing():
    text = digest(view=gaffer(), standing=STANDING, free_transfers=2)
    assert "bank £0.5m · 2 free transfers" in text


def test_every_text_the_phone_gets_opens_with_the_standing():
    # The withheld alert and the reminder are texts too, and they open the
    # same way the digest does — one line, under the deadline.
    withheld = render_withheld(
        "deadline", EVENT, ONE, LINEUP, BOOTSTRAP, "AuthenticationError",
        until=EVENT.deadline_time - timedelta(hours=3), attempts=3,
        free_transfers=1, standing=STANDING,
    )
    alert = reminder(stored=actions(), standing=STANDING, free_transfers=1)
    buzz = reminder_digest(
        stored=actions(), changes={"sells_added": [7]},
        standing=STANDING, free_transfers=1,
    )
    for text in (withheld, alert, buzz):
        lines = text.splitlines()
        assert STANDING_LINE in lines
        assert lines[lines.index(STANDING_LINE) - 2] == "Deadline: Fri 22 Aug 2025 17:30 UTC"
    assert lines[lines.index(STANDING_LINE) - 1] == ""


def test_the_digest_is_the_checklist_the_moves_and_the_view():
    text = digest(view=gaffer())
    headings = [line for line in text.splitlines() if line.startswith("#")]

    assert headings == [
        "# AI Gaffer — GW2 deadline",
        "## Do this",
        "## Recommendation",
        "## The Gaffer's view",
    ]
    assert "⏰ Make these by Fri 22 Aug 2025 17:30 UTC — GW2" in text
    assert "Full report: GW2.md in the repo." in text


def test_the_digest_never_carries_the_reports_long_sections():
    text = digest(view=gaffer())
    for heading in ("Candidate plans", "Watchlist", "Chip EV", "## Starting XI",
                    "The road ahead"):
        assert heading not in text


def test_the_digest_keeps_the_gaffers_opening_paragraph_only():
    view = replace(
        gaffer(),
        rationale=(
            "WHAT I DID\nOne transfer, free: Gale out, Reid in.\n\n"
            "WHAT I LEARNED\nA very long account of every search."
        ),
    )
    text = digest(view=view)

    assert "One transfer, free: Gale out, Reid in." in text
    assert "WHAT I DID" not in text, "the heading is scaffolding, not prose"
    assert "WHAT I LEARNED" not in text
    assert "very long account" not in text


def test_a_solver_only_digest_has_no_view_section():
    text = digest(view=None)
    assert "The Gaffer's view" not in text
    assert "## Do this" in text


def test_the_opening_survives_a_blank_line_after_the_heading():
    # Models routinely put a blank line under a shouted heading, and the
    # convention in the prompt does not forbid it; the digest must not render
    # a view section over nothing.
    view = replace(
        gaffer(),
        rationale=(
            "WHAT I DID\n\nOne transfer, free: Gale out, Reid in.\n\n"
            "WHAT I LEARNED\nA long account."
        ),
    )
    text = digest(view=view)

    assert "One transfer, free: Gale out, Reid in." in text
    assert "long account" not in text


def test_a_rationale_that_is_all_heading_is_kept_rather_than_emptied():
    view = replace(gaffer(), rationale="ROLL THE TRANSFER")
    assert "ROLL THE TRANSFER" in digest(view=view)


# --- the reminder ----------------------------------------------------------
#
# The short alert three hours out. It is rendered from actions dicts — the
# machine shape the orchestrator persists for the full report and computes
# fresh for the reminder — and from ``changes``, which the orchestrator
# computes between the solver's stored pre-manager plan and the fresh solve
# (never between the two dicts on show: the gaffer overriding the solver is
# settled, not news). What is tested here is the saying, not the deciding:
# the calm block shows the gaffer's verdict, the warning leads when there is
# one, and the message never grows the full report's sections.


def actions(**overrides) -> dict:
    """The recommended plan of this universe as an actions dict: Gale out,
    Reid in, Hume's armband, Moss's vice, the 3-4-3."""
    shape = {
        "transfers": [[7, 18]],
        "captain": 8,
        "vice": 13,
        "chip": "none",
        "formation": "3-4-3",
    }
    shape.update(overrides)
    return shape


def reminder(
    fresh: dict | None = None,
    stored: dict | None = None,
    changes: dict | None = None,
    selling_prices: dict[int, int] | None = None,
    standing: Standing | None = None,
    free_transfers: int | None = None,
) -> str:
    return render_reminder(
        EVENT, fresh or actions(), stored, changes or {}, BOOTSTRAP,
        selling_prices=selling_prices,
        standing=standing,
        free_transfers=free_transfers,
    )


def reminder_digest(
    fresh: dict | None = None,
    stored: dict | None = None,
    changes: dict | None = None,
    standing: Standing | None = None,
    free_transfers: int | None = None,
) -> str:
    return render_reminder_digest(
        EVENT, fresh or actions(), stored, changes or {}, BOOTSTRAP,
        standing=standing,
        free_transfers=free_transfers,
    )


def test_a_changed_reminder_digest_keeps_one_checklist():
    # The phone showed two "Make these" blocks once and it read as two sets
    # of instructions. The digest keeps the operative plan as the only
    # checklist, says what moved, and points at the repo for the fresh solve.
    stored = actions(transfers=[], captain=13, vice=8)
    text = reminder_digest(stored=stored, changes={"sells_added": [7]})

    assert text.count("⏰") == 1, "one checklist; the fresh solve stays in the repo"
    assert NEWS_MOVED in text
    assert FRESH_SOLVE not in text
    assert HUMAN_JUDGES not in text
    assert "state/reports/gw2-reminder.md" in text
    # The ⚠️ lines follow an imperative checklist, so the digest must say in
    # words which one stands — nothing may read as an amendment.
    assert "The checklist above stays the operative plan" in text


def test_a_calm_reminder_digest_is_the_calm_reminder():
    # Nothing moved: the alert was already short, and the digest is the same
    # document, byte for byte. Same when there was no full report to check.
    assert reminder_digest(stored=actions()) == reminder(stored=actions())
    assert reminder_digest(stored=None) == reminder(stored=None)


def test_the_reminder_is_the_checklist_and_nothing_else():
    alert = reminder(stored=actions())

    assert alert.startswith("# AI Gaffer — GW2 reminder")
    assert "Deadline: Fri 22 Aug 2025 17:30 UTC" in alert
    assert "⏰ Make these by Fri 22 Aug 2025 17:30 UTC — GW2" in alert
    assert "SELL Gale (DEF CRV £4.0m) → BUY Reid (FWD CRV £9.5m)" in alert
    assert "CAPTAIN Hume · VICE Moss" in alert
    assert "Formation: 3-4-3" in alert
    # Short means short: none of the full report's sections ride along.
    for heading in ("Candidate plans", "Watchlist", "Chip EV", "Starting XI"):
        assert f"## {heading}" not in alert


def test_a_calm_reminder_shows_the_gaffers_verdict():
    # The stored verdict rolls with Moss's armband; the fresh solve wants the
    # Gale-for-Reid swap and Hume. Empty changes means the news never moved,
    # so the one block shown is the verdict — the operative plan — and the
    # fresh solve, which only disagrees because the gaffer overrode it a day
    # ago, is not put back on the table.
    alert = reminder(stored=actions(transfers=[], captain=13, vice=8))

    assert REMINDER_UNCHANGED in alert
    assert "⚠️" not in alert
    assert alert.count("⏰") == 1, "one block; nothing to compare side by side"
    assert "No transfers — roll." in alert
    assert "CAPTAIN Moss · VICE Hume" in alert
    assert "BUY Reid" not in alert, "the fresh solve is not shown on a calm week"


def test_a_changed_plan_leads_with_the_warning_and_shows_both():
    stored = actions(transfers=[[6, 16]], captain=13, chip="bench_boost")
    changes = {
        "sells_added": [7],
        "sells_dropped": [6],
        "buys_added": [18],
        "buys_dropped": [16],
        "captain": [13, 8],
        "chip": ["bench_boost", "none"],
    }

    alert = reminder(stored=stored, changes=changes)

    assert NEWS_MOVED in alert
    # The warning leads: it comes before either action block.
    assert alert.index("⚠️") < alert.index("⏰")
    # Sells and buys change on their own lines — the app takes two lists, and
    # a paired line would claim to know which sale funds which signing.
    assert "- Now selling: Gale (DEF CRV £4.0m)" in alert
    assert "- No longer selling: Fenn (DEF BRW £4.5m)" in alert
    assert "- Now buying: Reid (FWD CRV £9.5m)" in alert
    assert "- No longer buying: Pike (MID ASH £8.0m)" in alert
    assert "- Captain moved from Moss to Hume" in alert
    assert "- Chip changed from bench boost to none" in alert
    # Both weeks are on show, labelled, the gaffer's first — and the message
    # says whose the verdict is rather than letting the solver overrule him.
    verdict = alert.index(GAFFER_VERDICT)
    fresh = alert.index(FRESH_SOLVE)
    assert alert.index("⚠️") < verdict < fresh
    assert "PLAY BENCH BOOST" in alert[verdict:fresh]
    assert "CAPTAIN Moss" in alert[verdict:fresh]
    assert "CAPTAIN Hume" in alert[fresh:]
    assert HUMAN_JUDGES in alert
    assert REMINDER_UNCHANGED not in alert


def test_the_reminders_sell_lines_carry_the_selling_price_too():
    # Both documents share the vocabulary: a sale that raises less than the
    # listed price says so in the reminder's swap lines exactly as it does in
    # the full report's, whichever block — verdict or fresh — prints it.
    alert = reminder(stored=actions(), selling_prices={7: 36})

    assert "SELL Gale (DEF CRV £4.0m, sells £3.6m) → BUY Reid (FWD CRV £9.5m)" in alert
    assert "SELL Gale (DEF CRV £4.0m) →" not in alert


def test_a_reminder_with_no_full_report_behind_it_says_so():
    alert = reminder(stored=None)

    assert NO_FULL_REPORT in alert
    assert "⚠️" not in alert
    assert "⏰" in alert, "the fresh block still goes: it is the whole point"
    assert GAFFER_VERDICT not in alert


def test_a_stored_plan_the_board_has_never_heard_of_still_renders():
    # The stored plan is read back from the diary, and a player the API has
    # since renumbered is not worth losing the alert over.
    stored = actions(transfers=[[999, 18]], captain=999)

    alert = reminder(stored=stored, changes={"captain": [999, 8]})

    assert "player 999" in alert
    assert "- Captain moved from player 999 to Hume" in alert


def test_the_calendar_section_names_each_chips_week_bar_and_expiry():
    cal = ChipCalendar(
        entries=(
            CalendarEntry(HeldChip(TRIPLE_CAPTAIN, 1, 19), 15, 10.2, {6: 7.8}),
            CalendarEntry(HeldChip(BENCH_BOOST, 1, 19), None, None, {6: 0.0}),
            CalendarEntry(HeldChip(WILDCARD, 2, 19), None, None, {6: 35.0}),
        ),
        discount=0.97, proxy_scale={}, horizon_end=19,
    )
    text = render_chip_calendar(cal, 6)
    assert text.startswith("## Chip calendar")
    assert "Triple Captain (GW1–19): saved for GW15, worth +10.2 there; this week's bar 7.8" in text
    assert "Bench Boost (GW1–19): no later week to save it for — play it inside the window (bar 0.0)" in text
    assert "Wildcard (GW2–19): this week's bar 35.0, falling to 0 as GW19 nears" in text
    assert "The first set expires after GW19." in text
    assert render_chip_calendar(None, 6) is None


def test_the_calendar_names_the_week_the_plan_plays_a_chip():
    # Saved-for GW17 is the benchmark week past the window; the plan boosts in
    # GW8, and a calendar that says only "saved for GW17" next to that reads as
    # a contradiction.
    bb = CalendarEntry(HeldChip(BENCH_BOOST, 1, 19), 17, 9.0, {6: 6.0, 8: 7.5})
    cal = ChipCalendar((bb,), 0.97, {}, 19)
    assert (
        "Bench Boost (GW1–19): planned for GW8 (bar 7.5 there);"
        " its best week past the window is GW17 (+9.0)"
    ) in render_chip_calendar(cal, 6, planned={BENCH_BOOST: 8})
    assert (
        "Bench Boost (GW1–19): played this week (bar 6.0);"
        " its best week past the window would have been GW17 (+9.0)"
    ) in render_chip_calendar(cal, 6, planned={BENCH_BOOST: 6})


def test_a_planned_chip_with_no_bar_for_its_week_leaves_the_bar_out():
    bb = CalendarEntry(HeldChip(BENCH_BOOST, 1, 19), None, None, {6: 6.0})
    text = render_chip_calendar(ChipCalendar((bb,), 0.97, {}, 19), 6, planned={BENCH_BOOST: 9})
    assert "- Bench Boost (GW1–19): planned for GW9\n" in text + "\n"


def test_a_planned_wildcard_says_when_then_keeps_its_bar_text():
    text = render_chip_calendar(
        ChipCalendar((WC,), 0.97, {}, 19), 6, planned={WILDCARD: 9}
    )
    assert "Wildcard (GW2–19): planned for GW9; this week's bar 35.0" in text


def test_the_report_calendar_follows_the_plans_own_path():
    plan = plan_with_path(moves=[PlannedMove(9, [], [], 0, chip=BENCH_BOOST)])
    text = render_report(
        "scout", EVENT, PLANS, plan, LINEUP, CHIPS, BOOTSTRAP, XP, calendar=CAL,
    )
    assert "Bench Boost (GW1–19): planned for GW9" in text
    assert "saved for GW17" not in text


def test_two_sets_of_a_chip_each_name_their_own_planned_week():
    # The path boosts in GW19 (first set's window) and GW20 (second's): the
    # section and the line must both give each set the week it can be played.
    first = CalendarEntry(HeldChip(BENCH_BOOST, 1, 19), None, None, {6: 6.0, 19: 5.0})
    second = CalendarEntry(HeldChip(BENCH_BOOST, 20, 38), None, None, {6: 6.0, 20: 4.0})
    cal = ChipCalendar((first, second), 0.97, {}, 38)
    plan = plan_with_path(
        [PlannedMove(19, [], [], 0, chip=BENCH_BOOST), PlannedMove(20, [], [], 0, chip=BENCH_BOOST)]
    )
    text = render_chip_calendar(cal, 6, planned_chips(plan, "none", 6), choice=plan)
    assert "Bench Boost (GW1–19): planned for GW19 (bar 5.0 there)" in text
    assert "Bench Boost (GW20–38): planned for GW20 (bar 4.0 there)" in text
    assert chip_line(cal, plan, "none", 6).startswith("Chips: BB GW19 · BB GW20")


def test_a_fallen_back_calendar_says_it_is_unavailable():
    cal = fallback_calendar((HeldChip(TRIPLE_CAPTAIN, 1, 19),), [6, 7, 8, 9, 10, 11])
    assert "calendar unavailable" in render_chip_calendar(cal, 6)


def test_a_calendar_with_no_entries_renders_no_section():
    empty = ChipCalendar(entries=(), discount=0.97, proxy_scale={}, horizon_end=19)
    assert render_chip_calendar(empty, 6) is None


# --- the chip calendar in the report, and one line of it on the phone -------

TC = CalendarEntry(HeldChip(TRIPLE_CAPTAIN, 1, 19), 15, 10.0, {6: 7.0})
BB = CalendarEntry(HeldChip(BENCH_BOOST, 1, 19), 17, 9.0, {6: 6.0})
FH = CalendarEntry(HeldChip(FREE_HIT, 2, 19), None, None, {6: 0.0})
WC = CalendarEntry(HeldChip(WILDCARD, 2, 19), None, None, {6: 35.0})
CAL = ChipCalendar((BB, TC, WC, FH), 0.97, {}, 19)


def plan_with_path(moves: list[PlannedMove], week1_chip: str = "none") -> Plan:
    return replace(
        ONE,
        path=PlannedPath(
            moves=moves, objective=ONE.objective, weekly_xp={}, week1_chip=week1_chip
        ),
    )


def test_the_chip_line_lists_each_chip_and_the_nearest_expiry():
    assert chip_line(CAL, plan_with_path(moves=[]), "none", 6) == (
        "Chips: TC GW15 · BB GW17 · FH — · WC — · expire GW19"
    )


def test_the_chip_line_shows_the_paths_week_for_a_chip_planned_in_the_window():
    plan = plan_with_path(moves=[PlannedMove(9, [], [], 0, chip=FREE_HIT)])
    assert "FH GW9" in chip_line(CAL, plan, "none", 6)


def test_the_chip_line_names_who_a_later_triple_captain_is_on():
    # The phone's one forward-looking line: the triple captain's week and the
    # man it is on — nothing more, however many weeks the road has.
    plan = replace(
        plan_with_path(moves=[PlannedMove(9, [], [], 0, chip=TRIPLE_CAPTAIN)]),
    )
    plan = replace(plan, path=replace(plan.path, weekly_armband={9: armband(18, 13, 7.0, 6.0, 70.0)}))

    line = chip_line(CAL, plan, "none", 6, players=BOOTSTRAP_PLAYERS)

    assert line == "Chips: TC GW9 Reid · BB GW17 · FH — · WC — · expire GW19"
    assert chip_line(CAL, plan, "none", 6) == (
        "Chips: TC GW9 · BB GW17 · FH — · WC — · expire GW19"
    )


def test_the_chip_line_follows_the_gaffers_chip_not_the_solvers():
    plan = plan_with_path(week1_chip=TRIPLE_CAPTAIN, moves=[])
    assert "BB now" in chip_line(CAL, plan, BENCH_BOOST, 6)
    assert "TC GW15" in chip_line(CAL, plan, BENCH_BOOST, 6)


def test_a_chip_the_gaffer_plays_now_shows_only_now_though_the_path_plans_it_later():
    # His bench boost goes in this week; the solver's path, drawn for a week
    # without it, had the boost in GW9. The line follows the week actually
    # played — "now" — and never also names the week the path had in mind.
    plan = plan_with_path(moves=[PlannedMove(9, [], [], 0, chip=BENCH_BOOST)])
    line = chip_line(CAL, plan, BENCH_BOOST, 6)

    assert "BB now" in line
    assert "GW9" not in line
    assert line == "Chips: TC GW15 · BB now · FH — · WC — · expire GW19"


def test_no_calendar_no_line_and_a_fallback_says_so():
    assert chip_line(None, plan_with_path(moves=[]), "none", 6) is None
    fb = fallback_calendar((HeldChip(TRIPLE_CAPTAIN, 1, 19),), [6, 7, 8, 9, 10, 11])
    assert chip_line(fb, plan_with_path(moves=[]), "none", 6) == "Chips: calendar unavailable"


def test_a_second_set_chip_at_gw6_never_reaches_the_line():
    # The calendar plans only what the window reaches, so at GW6 the second
    # set is filtered out before the line is drawn.
    second = tuple(HeldChip(kind, 20, 38) for kind in (TRIPLE_CAPTAIN, BENCH_BOOST, FREE_HIT, WILDCARD))
    held = tuple(entry.held for entry in CAL.entries) + second
    reached = calendar_chips(held, [6, 7, 8, 9, 10, 11])
    cal = ChipCalendar(
        tuple(entry for entry in CAL.entries if entry.held in reached), 0.97, {}, 19
    )
    line = chip_line(cal, plan_with_path(moves=[]), "none", 6)

    assert len(reached) == 4
    items = line.removeprefix("Chips: ").split(" · ")
    assert [item.split()[0] for item in items[:-1]] == ["TC", "BB", "FH", "WC"]
    assert items[-1] == "expire GW19"
    assert not any(f"GW{week}" in line for week in range(20, 39))


def test_the_digest_carries_the_chip_line_under_the_standing_line():
    text = render_digest(
        "deadline", EVENT, ONE, LINEUP, BOOTSTRAP, gaffer(),
        free_transfers=1, standing=STANDING, calendar=CAL,
    )
    lines = text.splitlines()
    assert lines[lines.index(STANDING_LINE) + 1] == ""
    assert lines[lines.index(STANDING_LINE) + 2] == (
        "Chips: TC GW15 · BB GW17 · FH — · WC — · expire GW19"
    )


def test_the_digest_names_a_later_triple_captain_and_nothing_else_of_the_road():
    # The phone carries one name from the road's armbands — the triple
    # captain's — on the chip line, and no week's captain or points besides.
    tc = PlannedMove(event=6, transfers_in=[], transfers_out=[], hits=0, chip=TRIPLE_CAPTAIN)
    plan = armed(ONE, [FIRST, tc])
    plain = render_digest(
        "deadline", EVENT, ONE, LINEUP, BOOTSTRAP,
        free_transfers=1, standing=STANDING, calendar=CAL,
    )
    text = render_digest(
        "deadline", EVENT, plan, LINEUP, BOOTSTRAP,
        free_transfers=1, standing=STANDING, calendar=CAL,
    )

    chips = next(line for line in text.splitlines() if line.startswith("Chips:"))
    assert chips == "Chips: TC GW6 Reid · BB GW17 · FH — · WC — · expire GW19"
    # The only difference from the same digest without armbands is that name.
    assert text.replace("TC GW6 Reid", "TC GW15") == plain
    assert "~" not in text and "captain Reid" not in text
    assert len(text) - len(plain) < 40
    assert len(text) < MAX_CHARS


def test_a_digest_without_a_calendar_has_no_chip_line():
    assert "Chips:" not in digest(view=gaffer(), standing=STANDING)


def test_the_reminder_digest_carries_no_chip_line():
    # Three hours out the phone gets the checklist and whether the news moved
    # it; the chip calendar was the morning's to show. Calm or changed, and
    # with a chip on the plan, no Chips: line.
    stored = actions(chip=BENCH_BOOST)
    calm = reminder_digest(stored=stored, standing=STANDING, free_transfers=1)
    changed = reminder_digest(
        stored=stored, changes={"sells_added": [7]}, standing=STANDING,
        free_transfers=1,
    )

    assert "Chips:" not in calm
    assert "Chips:" not in changed


def test_the_full_report_carries_the_calendar_after_the_chip_panel():
    text = render_report(
        "scout", EVENT, PLANS, ONE, LINEUP, CHIPS, BOOTSTRAP, XP, calendar=CAL,
    )
    assert text.index("## Chip EV") < text.index("## Chip calendar")
    assert "Chip calendar" not in report()


# --- after "Transfers made" -------------------------------------------------
#
# The owner entered Gale-for-Reid on Tuesday. Every document the week sends
# afterwards says so near the top, so a report that says "roll" never reads
# as the bot forgetting the move.


def entered(**overrides) -> Executed:
    fields = dict(
        gw=2, mode="scout", recorded_at="2025-08-19T09:00:00+00:00",
        transfers_in=[18], transfers_out=[7],
        squad_after=sorted(set(SQUAD) - {7} | {18}), chip="none",
        captain=8, vice=13, buy_prices={18: 95}, sell_prices={7: 40},
        bank_after=0, ft_after=0, ft_before=1,
        verdicts=[["scout", "2025-08-19T08:00:00+00:00"]],
    )
    fields.update(overrides)
    return Executed(**fields)


GALE_FOR_REID = "Working from the squad you entered on Tuesday: Gale → Reid."


def test_the_report_says_what_it_is_working_from_under_the_header():
    text = render_report(
        "deadline", EVENT, PLANS, ROLL, LINEUP, CHIPS, BOOTSTRAP, XP,
        free_transfers=0, executed=entered(),
    )
    sections = text.split("\n\n")

    assert sections[0].startswith("# AI Gaffer — GW2 deadline")
    assert GALE_FOR_REID in sections[1:3]
    assert text.index(GALE_FOR_REID) < text.index("## Do this")


def test_a_report_with_nothing_entered_is_unchanged():
    assert "Working from" not in report()
    assert render_report(
        "scout", EVENT, PLANS, ONE, LINEUP, CHIPS, BOOTSTRAP, XP,
        free_transfers=1, executed=None, wildcard=WILDCARD_ROW,
    ) == report()


def test_the_digest_says_it_too():
    text = render_digest(
        "deadline", EVENT, ROLL, LINEUP, BOOTSTRAP, free_transfers=0,
        executed=entered(),
    )

    assert GALE_FOR_REID in text
    assert text.index(GALE_FOR_REID) < text.index("## Do this")


def test_the_withheld_alert_says_it_too():
    text = render_withheld(
        "deadline", EVENT, ROLL, LINEUP, BOOTSTRAP, "RateLimitError",
        until=EVENT.deadline_time, attempts=12, executed=entered(),
    )

    assert GALE_FOR_REID in text


def test_a_recorded_chip_is_the_weeks_chip_and_reads_as_already_played():
    wildcard = entered(chip="wildcard")

    text = render_report(
        "deadline", EVENT, PLANS, ROLL, LINEUP, CHIPS, BOOTSTRAP, XP,
        free_transfers=1, executed=wildcard,
    )

    assert "Working from the squad you entered on Tuesday: Wildcard played (1 transfer)." in text
    assert CHIP_ENTERED.format(chip="WILDCARD") in text
    assert "PLAY WILDCARD" not in text


def test_the_recorded_chip_wins_over_the_gaffer_and_the_path():
    planned = with_path(ROLL, [])
    planned = replace(planned, path=replace(planned.path, week1_chip="bench_boost"))

    assert played_chip(planned, None, entered(chip="wildcard")) == "wildcard"
    assert played_chip(ROLL, gaffer(chip="none"), entered(chip="wildcard")) == "wildcard"
    assert played_chip(planned, None, entered()) == "bench_boost", "none recorded: the path's"
    assert played_chip(planned, None) == "bench_boost"


def test_a_recorded_free_hit_fields_its_team_and_says_it_is_entered():
    fh_xi = [1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 18]
    free_hit = entered(
        chip="free_hit", transfers_in=[], transfers_out=[],
        squad_after=SQUAD, freehit_squad=SQUAD[:14] + [18], freehit_xi=fh_xi,
    )
    lineup = replace(LINEUP, xi=fh_xi, bench=[2, 12, 6, 7])

    text = render_report(
        "deadline", EVENT, PLANS, ROLL, lineup, CHIPS, BOOTSTRAP, XP,
        free_transfers=1, executed=free_hit,
    )

    assert CHIP_ENTERED.format(chip="FREE HIT") in text
    assert "Free Hit XI (this week only)" in text
    assert "PLAY FREE HIT" not in text


def test_working_from_is_one_sentence():
    assert working_from(entered(), BOOTSTRAP_PLAYERS) == GALE_FOR_REID


# --- the reminder after "Transfers made" -------------------------------------


def entered_actions(**overrides) -> dict:
    """What he entered, Gale-for-Reid: a hold with Hume's armband."""
    shape = {
        "transfers": [],
        "captain": 8,
        "vice": 13,
        "chip": "none",
        "formation": "3-4-3",
        "bench": [2, 12, 6, 14],
    }
    shape.update(overrides)
    return shape


def entered_reminder(changes: dict | None = None, digest: bool = False, **fresh) -> str:
    return render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(**fresh),
        changes or {}, BOOTSTRAP, digest=digest,
    )


def test_an_entered_week_that_has_not_moved_is_the_calm_alert():
    text = entered_reminder()

    assert text.startswith("# AI Gaffer — GW2 reminder")
    assert GALE_FOR_REID in text
    assert ENTERED_ALREADY in text and RECORDED_CALM in text
    assert "No transfers — roll." not in text and "⚠️" not in text
    assert "CAPTAIN Hume · VICE Moss" in text
    assert "Bench: Byrne, Lang, Fenn, Nunes" in text
    assert entered_reminder(digest=True) == text, "calm: the phone gets the alert itself"


def test_a_signing_flagged_since_he_was_entered_is_news():
    text = entered_reminder(changes={"arrivals": [[18, "a", "d"]]})

    assert NEWS_MOVED_ENTERED in text
    assert "- Reid (entered this week) is now doubtful — available when you entered him" in text
    assert ENTERED_VERDICT in text and FRESH_SOLVE in text and ENTERED_STANDS in text
    assert text.index(ENTERED_VERDICT) < text.index(FRESH_SOLVE)
    # A week already entered is not the full report's, and there is no
    # choosing which to enter: his stands unless he changes it in the app.
    assert NEWS_MOVED not in text and HUMAN_JUDGES not in text


def test_a_moved_armband_and_bench_keep_one_checklist_on_the_phone():
    changes = {"captain": [8, 13], "bench": [[2, 12, 6, 14], [2, 6, 12, 14]]}

    digest = entered_reminder(changes=changes, digest=True)

    assert digest.count("⏰") == 1
    assert "- Captain moved from Hume to Moss" in digest
    assert "- Bench order changed from Byrne, Lang, Fenn, Nunes to Byrne, Fenn, Lang, Nunes" in digest
    assert "state/reports/gw2-reminder.md" in digest


def test_a_recorded_chip_reads_as_already_played_on_the_entered_checklist():
    text = render_entered_reminder(
        EVENT, entered(chip="wildcard"), entered_actions(chip="wildcard"),
        entered_actions(chip="wildcard"), {}, BOOTSTRAP,
    )

    assert CHIP_ENTERED.format(chip="WILDCARD") in text
    assert "PLAY WILDCARD" not in text


def test_a_recorded_chip_reads_as_already_played_in_the_fresh_block_too():
    # The fresh solve on a wildcard week he entered plays the same wildcard:
    # it is played already, and "PLAY WILDCARD" in either block would send
    # him looking for a chip he has spent.
    text = render_entered_reminder(
        EVENT, entered(chip="wildcard"), entered_actions(chip="wildcard"),
        entered_actions(chip="wildcard", captain=13, vice=8),
        {"captain": [8, 13]}, BOOTSTRAP,
    )

    assert FRESH_SOLVE in text
    assert text.count(CHIP_ENTERED.format(chip="WILDCARD")) == 2
    assert "PLAY WILDCARD" not in text


# --- the lineup every phone text carries --------------------------------------

# LINEUP worked by hand: xi [1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15] is Alvez in
# goal; Costa, Dodd, Egan at the back; Hume, Innes, Jonker, Kerr in midfield;
# Moss, Nunes, Oduya up front — 3-4-3. Captain 8 Hume, vice 13 Moss. The bench
# [2, 12, 6, 7] is Byrne, Lang, Fenn, Gale. No rows, so it is names only.
PHONE_XI = """Starting XI (3-4-3)
```
GK  Alvez
DEF Costa
    Dodd
    Egan
MID Hume C
    Innes
    Jonker
    Kerr
FWD Moss V
    Nunes
    Oduya

B1  Byrne
B2  Lang
B3  Fenn
B4  Gale
```"""

# Same eleven, but a fresh pick: Pike (16) for Hume, so the block differs.
FRESH_LINEUP = replace(LINEUP, xi=[1, 3, 4, 5, 16, 9, 10, 11, 13, 14, 15], captain=16)


def test_phone_lineup_is_the_eleven_by_row_with_armbands_and_a_numbered_bench():
    assert phone_lineup(LINEUP, BOOTSTRAP_PLAYERS) == PHONE_XI


def test_phone_lineup_on_a_free_hit_week_says_so_in_the_heading():
    text = phone_lineup(LINEUP, BOOTSTRAP_PLAYERS, free_hit=True)

    assert text.splitlines()[0] == "Starting XI \u2014 free hit team (3-4-3)"
    assert text.splitlines()[1:] == PHONE_XI.splitlines()[1:]


def test_phone_lineup_prints_a_note_in_the_last_column():
    # Hume is captain (8) and doubtful; a benched player (12 Lang) is noted
    # too; a note for someone not in the team is ignored. The widest name is
    # "Hume C" (6), so each note sits one space after a 6-wide name column.
    text = phone_lineup(LINEUP, BOOTSTRAP_PLAYERS, notes={8: "75%", 12: "doubtful", 99: "x"})
    lines = text.splitlines()

    assert "MID Hume C 75%" in lines
    assert "B2  Lang   doubtful" in lines
    assert not any(line.endswith(" x") for line in lines)


def test_phone_lineup_without_notes_is_unchanged():
    assert phone_lineup(LINEUP, BOOTSTRAP_PLAYERS, notes={}) == PHONE_XI
    assert phone_lineup(LINEUP, BOOTSTRAP_PLAYERS, notes=None) == PHONE_XI


def test_phone_lineup_takes_its_heading():
    assert phone_lineup(LINEUP, BOOTSTRAP_PLAYERS, "Lineup now").splitlines()[0] == (
        "Lineup now (3-4-3)"
    )


def test_phone_lineup_names_a_bench_player_the_board_no_longer_knows():
    lineup = replace(LINEUP, bench=[2, 12, 6, 99])

    lines = phone_lineup(lineup, BOOTSTRAP_PLAYERS).splitlines()

    assert lines[-2:] == ["B4  player 99", "```"]


def test_phone_lineup_with_rows_shows_fixture_and_xp():
    # A row for Alvez (1) alone, at home to ASH in GW2. The name column is
    # "Hume C"'s 6 wide, so Alvez is padded by one; the fixture and xP columns
    # are his alone. Hume has no row and prints his name alone: a partial board
    # costs nothing.
    rows = {1: {"f": {2: [["ASH", "h"]]}, "x": {2: 4.0}}}
    lines = phone_lineup(LINEUP, BOOTSTRAP_PLAYERS, rows=rows, gw=2).splitlines()

    assert lines[1:3] == ["```", "GW2 fixture, xP"]
    assert "GK  Alvez   ASH 4.0" in lines
    assert "MID Hume C" in lines


def test_a_digest_with_no_rows_still_prints_a_team_sheet():
    # No cards, so no rows: the team sheet is names only, but it is there.
    assert PHONE_XI in digest()


def test_the_digest_carries_the_lineup_straight_after_do_this():
    text = digest()

    assert PHONE_XI in text
    # Directly after the checklist: nothing but a blank line between the last
    # Do-this line and the block, and the recommendation comes after it.
    assert text.index("## Do this") < text.index(PHONE_XI) < text.index("Recommendation")
    before = text[: text.index(PHONE_XI)]
    checklist = before[before.index("## Do this"):-2]
    assert before.endswith("\n\n")
    assert checklist.count("\n\n") == 1, "only the gap under the Do this heading"


def test_a_free_hit_digest_carries_the_free_hit_heading():
    fh = replace(
        ROLL,
        path=PlannedPath(
            moves=[], objective=ROLL.objective, weekly_xp={},
            week1_chip="free_hit",
            week1_freehit_squad=SQUAD,
            week1_freehit_xi=LINEUP.xi,
        ),
    )
    text = render_digest(
        "deadline", EVENT, fh, LINEUP, BOOTSTRAP, gaffer(chip="free_hit"),
        free_transfers=1,
    )

    assert "Starting XI \u2014 free hit team (3-4-3)" in text


def test_a_draft_digest_has_no_lineup_block():
    text = render_digest("draft", EVENT, DRAFT, LINEUP, BOOTSTRAP, free_transfers=1)

    assert "Starting XI" not in text and "B1 " not in text


def test_the_withheld_alert_carries_the_lineup_after_do_this():
    text = render_withheld(
        "deadline", EVENT, ONE, LINEUP, BOOTSTRAP, "RateLimitError",
        until=EVENT.deadline_time, attempts=12,
    )

    assert text.rstrip("\n").endswith(PHONE_XI)
    assert text.index("## Do this") < text.index(PHONE_XI)


def test_a_calm_reminder_shows_the_planned_lineup_and_the_digest_matches():
    alert = render_reminder(
        EVENT, actions(), actions(), {}, BOOTSTRAP, planned=LINEUP, fresh_lineup=FRESH_LINEUP,
    )
    buzz = render_reminder_digest(
        EVENT, actions(), actions(), {}, BOOTSTRAP, planned=LINEUP, fresh_lineup=FRESH_LINEUP,
    )

    assert PHONE_XI in alert, "calm: the plan, not the fresh pick"
    assert "Pike" not in alert
    assert alert.index("## Do this") < alert.index(PHONE_XI) < alert.index(REMINDER_UNCHANGED)
    assert buzz == alert


def test_a_calm_reminder_with_no_recoverable_plan_leaves_the_block_out():
    alert = render_reminder(
        EVENT, actions(), actions(), {}, BOOTSTRAP, planned=None, fresh_lineup=FRESH_LINEUP,
    )

    assert "Starting XI" not in alert


def test_a_changed_reminder_never_shows_the_phone_a_team_it_is_not_told_to_field():
    # GW16: the phone's "Lineup now" was the fresh wildcard's eleven, men he
    # did not own, under a checklist that still said Triple Captain. The phone
    # shows the plan's eleven; the fresh eleven is in the saved alert only,
    # under the fresh checklist, headed as not the plan.
    changes = {"sells_added": [7]}
    alert = render_reminder(
        EVENT, actions(), actions(), changes, BOOTSTRAP,
        planned=LINEUP, fresh_lineup=FRESH_LINEUP,
    )
    buzz = render_reminder_digest(
        EVENT, actions(), actions(), changes, BOOTSTRAP,
        planned=LINEUP, fresh_lineup=FRESH_LINEUP,
    )

    assert "Lineup now" not in alert and "Lineup now" not in buzz
    assert PHONE_XI in buzz and "Pike" not in buzz
    assert buzz.index("## Do this") < buzz.index(PHONE_XI) < buzz.index(NEWS_MOVED)
    fresh_block = phone_lineup(FRESH_LINEUP, BOOTSTRAP_PLAYERS, FRESH_ELEVEN)
    assert alert.index(GAFFER_VERDICT) < alert.index(PHONE_XI) < alert.index(FRESH_SOLVE)
    assert alert.index(FRESH_SOLVE) < alert.index(fresh_block) < alert.index(HUMAN_JUDGES)


def test_a_reminder_with_no_full_report_shows_the_fresh_lineup():
    alert = render_reminder(
        EVENT, actions(), None, {}, BOOTSTRAP, planned=LINEUP, fresh_lineup=FRESH_LINEUP,
    )

    assert phone_lineup(FRESH_LINEUP, BOOTSTRAP_PLAYERS) in alert
    assert alert.index("## Do this") < alert.index("Starting XI") < alert.index(NO_FULL_REPORT)


def test_a_reminder_called_without_the_new_arguments_is_unchanged():
    alert = render_reminder(EVENT, actions(), actions(), {}, BOOTSTRAP)

    assert "Bench:" not in alert and "Starting XI" not in alert


def test_a_calm_entered_reminder_shows_the_entered_lineup():
    text = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(), {}, BOOTSTRAP,
        entered_lineup=LINEUP, fresh_lineup=FRESH_LINEUP,
    )
    buzz = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(), {}, BOOTSTRAP,
        digest=True, entered_lineup=LINEUP, fresh_lineup=FRESH_LINEUP,
    )

    assert PHONE_XI in text and buzz == text
    # The table is his bench in order, so the checklist's Bench line goes.
    assert "Bench: Byrne" not in text
    assert text.index("Do this") < text.index(PHONE_XI) < text.index(RECORDED_CALM)


def test_an_entered_reminder_with_no_lineup_keeps_its_bench_line():
    # No entered table to print, so the Bench line is the only bench he gets.
    text = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(), {}, BOOTSTRAP,
        entered_lineup=None, fresh_lineup=FRESH_LINEUP,
    )

    assert "Bench: Byrne" in text


def test_a_changed_entered_digest_keeps_his_bench_line():
    # The table on a changed text is the fresh solve's, whose bench is not his.
    text = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(),
        {"arrivals": [[18, "a", "d"]]}, BOOTSTRAP,
        digest=True, entered_lineup=LINEUP, fresh_lineup=FRESH_LINEUP,
    )

    assert "Bench: Byrne" in text


def test_a_changed_entered_reminder_shows_his_eleven_not_the_fresh_one():
    changes = {"arrivals": [[18, "a", "d"]]}
    for digest_form in (False, True):
        text = render_entered_reminder(
            EVENT, entered(), entered_actions(), entered_actions(), changes, BOOTSTRAP,
            digest=digest_form, entered_lineup=LINEUP, fresh_lineup=FRESH_LINEUP,
        )

        assert "Lineup now" not in text and PHONE_XI in text
        if digest_form:
            assert "Pike" not in text, "the phone shows his eleven alone"
        else:
            fresh_block = phone_lineup(FRESH_LINEUP, BOOTSTRAP_PLAYERS, FRESH_ELEVEN)
            assert text.index(PHONE_XI) < text.index(FRESH_SOLVE) < text.index(fresh_block)


# --- the gate: shout on a material gap or moves that no longer fit ----------


def gated(**fields) -> Gate:
    base = dict(trigger="calm", shout=False, bar=2.0, events=[2, 3, 4, 5, 6, 7])
    base.update(fields)
    return Gate(**base)


def test_a_calm_gate_stays_calm_whatever_the_diff():
    # The diff against the verdict is printed only on a shout: a calm gate
    # over a differing fresh plan is the calm text.
    changes = {"sells_added": [7], "formation": ["3-4-3", "4-4-2"]}
    alert = render_reminder(
        EVENT, actions(), actions(), changes, BOOTSTRAP, planned=LINEUP,
        fresh_lineup=FRESH_LINEUP, gate=gated(gain=0.03),
    )
    buzz = render_reminder_digest(
        EVENT, actions(), actions(), changes, BOOTSTRAP, planned=LINEUP,
        fresh_lineup=FRESH_LINEUP, gate=gated(gain=0.03),
    )

    assert REMINDER_UNCHANGED in alert and "⚠️" not in alert
    assert "Formation changed" not in alert and "Now selling" not in alert
    assert buzz == alert


def test_calm_news_is_listed_with_a_close_that_does_not_contradict_it():
    gate = gated(news_lines=["Gale (bench): doubtful 75% → available 100%"])
    alert = render_reminder(EVENT, actions(), actions(), {}, BOOTSTRAP, planned=LINEUP, gate=gate)

    assert NEWS_HEADING in alert and "- Gale (bench): doubtful 75% → available 100%" in alert
    assert NEWS_CALM in alert and REMINDER_UNCHANGED not in alert
    assert alert.index(PHONE_XI) < alert.index(NEWS_HEADING) < alert.index(NEWS_CALM)


def test_a_shout_says_how_much_and_over_what():
    fresh = actions(transfers=[[7, 9]])
    gate = gated(shout=True, trigger="size", gain=2.46)
    changes = {"buys_added": [9], "buys_dropped": [18], "formation": ["3-4-3", "4-4-2"]}
    alert = render_reminder(EVENT, fresh, actions(), changes, BOOTSTRAP, planned=LINEUP, gate=gate)
    buzz = render_reminder_digest(EVENT, fresh, actions(), changes, BOOTSTRAP, planned=LINEUP, gate=gate)

    line = (
        "The solver now rates its fresh moves (1 transfer) +2.5 pts over the 6 weeks"
        " (GW2–GW7) above the plan you were given, both on today's numbers."
    )
    assert line in alert and line in buzz
    assert DIFFERS in alert and "- Formation changed from 3-4-3 to 4-4-2" in alert
    assert DIFFERS in buzz and "Now buying" in buzz
    assert "Formation changed" not in buzz, "the phone lists swaps, not his settled shape"


def test_a_chip_change_on_the_phone_is_the_chip_and_the_count_not_a_squad():
    fresh = actions(chip="wildcard", transfers=[[7, 9], [8, 10], [13, 11]])
    stored = actions(chip="triple_captain")
    changes = {"sells_added": [8, 13], "buys_added": [9, 10, 11], "chip": ["triple_captain", "wildcard"]}
    gate = gated(shout=True, trigger="size", gain=4.6, bar=4.0)
    buzz = render_reminder_digest(EVENT, fresh, stored, changes, BOOTSTRAP, planned=LINEUP, gate=gate)
    alert = render_reminder(EVENT, fresh, stored, changes, BOOTSTRAP, planned=LINEUP, gate=gate)

    assert "playing the Wildcard this week (3 transfers) +4.6 pts" in buzz
    assert "Now buying" not in buzz and DIFFERS not in buzz
    assert "Now buying" in alert, "the saved alert keeps every move"


def test_an_unfinished_check_says_up_to():
    gate = gated(shout=True, trigger="news+size", gain=3.1, up_to=True)
    alert = render_reminder(EVENT, actions(transfers=[[7, 9]]), actions(), {"buys_added": [9]}, BOOTSTRAP, gate=gate)

    assert "up to +3.1 pts" in alert and "(the check on the plan did not finish)" in alert


def test_moves_that_no_longer_fit_say_so_instead_of_a_size():
    gate = gated(shout=True, trigger="unaffordable", afford=Afford(short=1, clubs=()), rises=[(18, 52, 53)])
    buzz = render_reminder_digest(EVENT, actions(), actions(), {}, BOOTSTRAP, planned=LINEUP, gate=gate)

    assert NEWS_MOVED in buzz
    assert "The planned moves no longer fit the budget: £0.1m short at today's prices" in buzz
    assert "£5.2m → £5.3m" in buzz
    assert "The solver now rates" not in buzz


def test_a_news_line_reads_like_a_person_wrote_it():
    item = NewsItem(pid=8, role="captain", then_status="a", then_chance=100,
                    now_status="i", now_chance=0, news="Hamstring injury - Expected back 26 Dec")
    name = BOOTSTRAP_PLAYERS[8].web_name

    assert news_line(item, BOOTSTRAP_PLAYERS) == (
        f"{name} (your captain): available 100% → injured 0% — Hamstring injury - Expected back 26 Dec"
    )
    assert advice_line(8, [9], (13, 7), BOOTSTRAP_PLAYERS, True) == (
        f"{name} out: the plan's own re-pick benches him for {BOOTSTRAP_PLAYERS[9].web_name}"
        f" and captains {BOOTSTRAP_PLAYERS[13].web_name} (vice {BOOTSTRAP_PLAYERS[7].web_name})."
    )


def test_a_calm_text_with_a_repick_asks_for_the_lineup_change():
    # The plan's transfers stand; the lineup change above does not wait.
    gate = gated(
        news_lines=["Ferrer (your captain): available 100% → injured 0%"],
        advice=["Ferrer out: the plan's own re-pick benches him for Tandy and captains Reyes (vice Haas)."],
    )
    alert = render_reminder(EVENT, actions(), actions(), {}, BOOTSTRAP, planned=LINEUP, gate=gate)
    entered_text = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(), {}, BOOTSTRAP,
        entered_lineup=LINEUP, gate=gate,
    )

    assert alert.rstrip().endswith(NEWS_CALM_ADVICE)
    assert NEWS_CALM not in alert and "the plan above stands" not in alert
    assert entered_text.rstrip().endswith(NEWS_CALM_ADVICE_ENTERED)


def test_a_checklist_that_cannot_be_entered_does_not_call_itself_operative():
    for gate in (
        gated(shout=True, trigger="unaffordable", afford=Afford(short=1, clubs=())),
        gated(shout=True, trigger="news+blocked", blocked=[18]),
    ):
        buzz = render_reminder_digest(
            EVENT, actions(transfers=[[7, 9]]), actions(), {"buys_added": [9]}, BOOTSTRAP,
            planned=LINEUP, gate=gate,
        )

        assert CANNOT_ENTER_POINTER.format(gw=2) in buzz
        assert "stays the operative plan" not in buzz


def test_the_advice_line_keeps_the_captain_when_only_the_vice_is_hit():
    name = BOOTSTRAP_PLAYERS
    vice = advice_line(13, [9], (8, 7), name, True, vice_only=True)
    tc = advice_line(8, [9], (13, 7), name, True, chip="triple_captain")

    assert vice.endswith(f"benches him for {name[9].web_name} and makes {name[7].web_name} vice-captain.")
    assert f"puts the Triple Captain on {name[13].web_name} (vice {name[7].web_name})" in tc


def test_an_entered_week_with_news_but_no_shout_is_calm_with_the_news():
    gate = gated(news_lines=["Gale (starter): available 100% → doubtful 50%"])
    text = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(), {"captain": [8, 13]}, BOOTSTRAP,
        entered_lineup=LINEUP, gate=gate,
    )

    assert NEWS_HEADING_ENTERED in text and NEWS_CALM_ENTERED in text
    assert "⚠️" not in text and "Captain moved" not in text


# --- a chip played this week is the first thing every text says -------------
#
# The owner read a bench-boost week and missed the chip: it was a "PLAY Bench
# Boost" on the third line of the checklist, under the SELL lines. Telegram
# bolds heading lines only, so the chip is a heading of its own straight under
# the title — before the deadline — on the report, the digest, the reminder and
# the withheld alert alike; and on the checklist it is the first line after the
# ⏰ line, in capitals. Every banner is pinned whole here.

BB_BANNER = "## ⚡ BENCH BOOST THIS WEEK — play it in the app before the deadline"
TC_BANNER = "## ⚡ TRIPLE CAPTAIN THIS WEEK — play it in the app before the deadline"
FH_BANNER = "## ⚡ FREE HIT THIS WEEK — a temporary team; it reverts next week"
WC_PLAYED = "## ✅ WILDCARD PLAYED — you entered it"
CHECKLIST_TOP = "⏰ Make these by Fri 22 Aug 2025 17:30 UTC — GW2"


def opening(text: str) -> list[str]:
    """The title, the banner and the deadline, as the first five lines say
    them: three paragraphs, so a markdown reader keeps them apart."""
    return text.splitlines()[:5]


def test_chip_banner_says_each_chip_in_capitals():
    assert chip_banner(BENCH_BOOST, False) == BB_BANNER
    assert chip_banner(TRIPLE_CAPTAIN, False) == TC_BANNER
    assert chip_banner(WILDCARD, False) == (
        "## ⚡ WILDCARD THIS WEEK — play it in the app before the deadline"
    )
    # The free hit's banner says the one thing peculiar to it: the team reverts.
    assert chip_banner(FREE_HIT, False) == FH_BANNER


def test_a_chip_he_entered_is_bannered_as_played_whatever_the_chip():
    assert chip_banner(WILDCARD, True) == WC_PLAYED
    assert chip_banner(FREE_HIT, True) == "## ✅ FREE HIT PLAYED — you entered it"
    assert chip_banner(BENCH_BOOST, True) == "## ✅ BENCH BOOST PLAYED — you entered it"


def test_no_chip_is_no_banner():
    assert chip_banner("none", False) is None
    assert chip_banner("none", True) is None


def test_the_report_opens_with_the_gaffers_chip():
    text = report(view=gaffer(chip="bench_boost", justification=GOOD_CHIP))

    assert opening(text) == [
        "# AI Gaffer — GW2 scout", "", BB_BANNER, "", "Deadline: Fri 22 Aug 2025 17:30 UTC",
    ]


def test_the_chip_is_the_first_line_of_the_checklist_in_capitals():
    # ONE sells Gale for Reid. Before, the chip came after that SELL line; now
    # it leads, straight after the ⏰ line, and shouts.
    block = section(report(view=gaffer(chip="bench_boost", justification=GOOD_CHIP)), "Do this")

    assert block[:3] == [
        CHECKLIST_TOP,
        "PLAY BENCH BOOST",
        "SELL Gale (DEF CRV £4.0m) → BUY Reid (FWD CRV £9.5m)",
    ]
    assert "PLAY Bench Boost" not in block, "the old title-case line is gone"


def test_the_action_block_is_exactly_what_the_report_opens_with():
    # The detailed report's snapshot is given this block, so it must be the
    # very words render_report seats: the banner inside the header, then the
    # checklist. A chip week and an ordinary one.
    for choice, view in ((planning("triple_captain"), None), (ONE, gaffer(chip="bench_boost", justification=GOOD_CHIP))):
        text = report(choice=choice, view=view)
        block = action_block(
            EVENT, choice, LINEUP, BOOTSTRAP, view, free_transfers=1
        )

        assert block.banner is not None and block.banner in text
        assert block.working_from is None
        assert block.do_this in text
        assert block.text() == f"{block.banner}\n\n{block.do_this}"
    plain = action_block(EVENT, ONE, LINEUP, BOOTSTRAP, free_transfers=1)
    assert plain.banner is None and plain.text() == plain.do_this
    assert plain.do_this in report()


def test_a_draft_has_no_action_block():
    drafting = replace(ONE, transfers_out=[])
    block = action_block(EVENT, drafting, LINEUP, BOOTSTRAP)

    assert tuple(block) == (None, None, None)
    assert block.text() is None


def test_the_solvers_own_chip_opens_the_report_with_no_manager():
    text = report(choice=planning("triple_captain"))

    assert opening(text)[2] == TC_BANNER
    assert section(text, "Do this")[1] == "PLAY TRIPLE CAPTAIN"


def test_a_free_hit_week_opens_with_its_own_banner_and_checklist_line():
    text = free_hit_report()

    assert opening(text)[2] == FH_BANNER
    block = section(text, "Do this")
    assert block[:2] == [CHECKLIST_TOP, "PLAY FREE HIT"]
    assert block[2].startswith(FREE_HIT_LABEL)


def test_a_chip_he_entered_opens_the_report_as_played():
    # The wildcard is entered (Executed.chip), so the banner and the checklist
    # both say it is played — never PLAY, which would send him looking for it.
    text = render_report(
        "deadline", EVENT, PLANS, ROLL, LINEUP, CHIPS, BOOTSTRAP, XP,
        free_transfers=1, executed=entered(chip="wildcard"),
    )

    assert opening(text)[:3] == ["# AI Gaffer — GW2 deadline", "", WC_PLAYED]
    block = section(text, "Do this")
    assert block[1] == "WILDCARD ALREADY PLAYED — you entered it"
    assert block[1] == CHIP_ENTERED.format(chip="WILDCARD")


def test_the_digest_opens_with_the_chip_too():
    text = digest(view=gaffer(chip="bench_boost", justification=GOOD_CHIP))

    assert opening(text) == [
        "# AI Gaffer — GW2 deadline", "", BB_BANNER, "", "Deadline: Fri 22 Aug 2025 17:30 UTC",
    ]
    assert section(text, "Do this")[:2] == [CHECKLIST_TOP, "PLAY BENCH BOOST"]


def test_the_withheld_alert_opens_with_the_solvers_chip():
    # Withheld means no manager: the chip is the solver's own week-1 chip.
    text = render_withheld(
        "deadline", EVENT, planning("triple_captain"), LINEUP, BOOTSTRAP,
        "RateLimitError", until=EVENT.deadline_time, attempts=12,
    )

    assert opening(text)[2] == TC_BANNER
    assert section(text, "Do this")[:2] == [CHECKLIST_TOP, "PLAY TRIPLE CAPTAIN"]


def test_the_reminder_opens_with_the_operative_plans_chip():
    # The stored verdict is the operative plan, and its chip is the banner's —
    # on a calm week, and on a changed week whose fresh solve dropped it.
    calm = reminder(stored=actions(chip="bench_boost"))
    changed = reminder(
        stored=actions(chip="bench_boost"), fresh=actions(),
        changes={"chip": ["bench_boost", "none"]},
    )
    buzz = reminder_digest(
        stored=actions(chip="bench_boost"), fresh=actions(),
        changes={"chip": ["bench_boost", "none"]},
    )

    for text in (calm, changed, buzz):
        assert opening(text) == [
            "# AI Gaffer — GW2 reminder", "", BB_BANNER, "",
            "Deadline: Fri 22 Aug 2025 17:30 UTC",
        ]
    assert section(calm, "Do this")[:3] == [
        CHECKLIST_TOP, "PLAY BENCH BOOST",
        "SELL Gale (DEF CRV £4.0m) → BUY Reid (FWD CRV £9.5m)",
    ]


def test_a_reminder_with_no_full_report_opens_with_the_fresh_chip():
    text = reminder(fresh=actions(chip="triple_captain"), stored=None)

    assert opening(text)[2] == TC_BANNER


def test_the_entered_reminder_opens_with_the_chip_as_played():
    text = render_entered_reminder(
        EVENT, entered(chip="wildcard"), entered_actions(chip="wildcard"),
        entered_actions(chip="wildcard"), {}, BOOTSTRAP,
    )

    assert opening(text)[:3] == ["# AI Gaffer — GW2 reminder", "", WC_PLAYED]
    assert section(text, "Do this")[:3] == [
        "⏰ Deadline Fri 22 Aug 2025 17:30 UTC — GW2",
        "WILDCARD ALREADY PLAYED — you entered it",
        ENTERED_ALREADY,
    ]


def test_a_week_with_no_chip_has_no_banner_anywhere():
    texts = [
        report(),
        report(view=gaffer()),
        digest(view=gaffer()),
        reminder(stored=actions()),
        reminder(stored=None),
        render_withheld(
            "deadline", EVENT, ONE, LINEUP, BOOTSTRAP, "RateLimitError",
            until=EVENT.deadline_time, attempts=12,
        ),
        entered_reminder(),
    ]
    for text in texts:
        assert "⚡" not in text and "✅" not in text
        assert text.splitlines()[2].startswith("Deadline:")


def test_a_draft_has_no_banner():
    # A draft buys fifteen from nothing and holds no chip; even a decision that
    # names one prints no banner over a squad with no checklist under it.
    text = report(choice=DRAFT, view=gaffer(chip="bench_boost", justification=GOOD_CHIP))
    phone = render_digest(
        "draft", EVENT, DRAFT, LINEUP, BOOTSTRAP,
        gaffer(chip="bench_boost", justification=GOOD_CHIP), free_transfers=1,
    )

    for text in (text, phone):
        assert "⚡" not in text
        assert text.splitlines()[2].startswith("Deadline:")


# --- the line about the earlier call --------------------------------------------


def test_the_line_about_the_earlier_call_opens_the_checklist_everywhere():
    said = "Same call as Tuesday's early look."
    added = lambda text: text.replace("## Do this\n\n", f"## Do this\n\n{said}\n")  # noqa: E731

    def full(**kwargs):
        return render_report(
            "scout", EVENT, PLANS, ONE, LINEUP, CHIPS, BOOTSTRAP, XP, free_transfers=1, **kwargs
        )

    def phone(**kwargs):
        return render_digest("scout", EVENT, ONE, LINEUP, BOOTSTRAP, None, free_transfers=1, **kwargs)

    for render in (full, phone):
        assert said not in render() and render(continuity=None) == render()
        assert render(continuity=said) == added(render()) != render()
    block = action_block(EVENT, ONE, LINEUP, BOOTSTRAP, free_transfers=1, continuity=said)
    assert block.do_this.splitlines()[2] == said


# --- "still to change" from the team he last entered ---------------------------
#
# The line is built by the orchestrator (aigaffer.report.still_to_change) and
# handed in as text, the way ``continuity`` is. What is tested here is where
# it goes: under the ⏰ line and the chip, above the moves, on the operative
# checklist only — and that None leaves every text as it was.

STILL = (
    "Still to change from your GW1 team: captain Reid → Hume"
    " (skip any you've already done)"
)


def _after_deadline(text: str, block_heading: str = "## Do this") -> str:
    """The line straight after the ⏰ line (and the chip line, if any) of the
    block under ``block_heading``."""
    lines = text.split(block_heading, 1)[1].splitlines()
    top = next(i for i, line in enumerate(lines) if line.startswith("⏰"))
    following = lines[top + 1]
    if following.startswith("PLAY ") or following.endswith("already played"):
        following = lines[top + 2]
    return following


def test_the_reminder_with_no_full_report_opens_its_checklist_with_the_line():
    text = render_reminder(EVENT, actions(), None, {}, BOOTSTRAP, still=STILL)
    assert _after_deadline(text) == STILL
    assert text.count(STILL) == 1


def test_the_calm_reminder_and_its_digest_open_their_checklist_with_the_line():
    for render in (render_reminder, render_reminder_digest):
        text = render(EVENT, actions(), actions(transfers=[]), {}, BOOTSTRAP, still=STILL)
        assert _after_deadline(text) == STILL
        # On a roll it comes before the roll line, which no longer opens it.
        lines = text.splitlines()
        assert lines.index(STILL) < lines.index("No transfers — roll.")


def test_a_changed_reminder_puts_the_line_on_the_verdict_only():
    text = render_reminder(
        EVENT, actions(), actions(transfers=[]), {"sells_added": [7]}, BOOTSTRAP,
        still=STILL,
    )
    assert text.count(STILL) == 1
    assert _after_deadline(text, GAFFER_VERDICT) == STILL
    assert STILL not in text.split(FRESH_SOLVE, 1)[1]


def test_a_changed_reminder_digest_puts_the_line_on_its_one_checklist():
    text = render_reminder_digest(
        EVENT, actions(), actions(transfers=[]), {"sells_added": [7]}, BOOTSTRAP,
        still=STILL,
    )
    assert text.count(STILL) == 1
    assert _after_deadline(text) == STILL


def test_the_chip_still_leads_the_line():
    text = render_reminder(
        EVENT, actions(), actions(chip="bench_boost"), {}, BOOTSTRAP, still=STILL,
    )
    lines = text.splitlines()
    assert lines[lines.index(STILL) - 1] == "PLAY BENCH BOOST"


def test_the_entered_reminder_puts_the_line_on_his_checklist_only():
    calm = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(), {}, BOOTSTRAP,
        still=STILL,
    )
    assert _after_deadline(calm) == STILL and calm.count(STILL) == 1
    changes = {"captain": [8, 13]}
    full = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(captain=13), changes,
        BOOTSTRAP, still=STILL,
    )
    assert full.count(STILL) == 1
    assert _after_deadline(full, ENTERED_VERDICT) == STILL
    assert STILL not in full.split(FRESH_SOLVE, 1)[1]
    buzz = render_entered_reminder(
        EVENT, entered(), entered_actions(), entered_actions(captain=13), changes,
        BOOTSTRAP, digest=True, still=STILL,
    )
    assert buzz.count(STILL) == 1 and _after_deadline(buzz) == STILL


def test_the_report_digest_snapshot_and_withheld_texts_open_with_the_line():
    texts = [
        render_report(
            "deadline", EVENT, PLANS, ROLL, LINEUP, CHIPS, BOOTSTRAP, XP,
            free_transfers=1, still=STILL,
        ),
        render_digest("deadline", EVENT, ROLL, LINEUP, BOOTSTRAP, free_transfers=1,
                      still=STILL),
        action_block(EVENT, ROLL, LINEUP, BOOTSTRAP, free_transfers=1,
                     still=STILL).text(),
        render_withheld(
            "deadline", EVENT, ROLL, LINEUP, BOOTSTRAP, "AuthenticationError",
            until=EVENT.deadline_time - timedelta(hours=3), attempts=3,
            free_transfers=1, still=STILL,
        ),
    ]
    for text in texts:
        assert _after_deadline(text) == STILL
        assert text.count(STILL) == 1


def test_a_free_hit_checklist_keeps_its_own_line_and_not_this_one():
    choice = replace(
        ROLL,
        path=PlannedPath(
            moves=[], objective=ROLL.objective, weekly_xp={},
            week1_chip="free_hit",
            week1_freehit_squad=FREE_HIT_SQUAD,
            week1_freehit_xi=FREE_HIT_XI,
        ),
    )
    text = render_digest("deadline", EVENT, choice, FREE_HIT_LINEUP, BOOTSTRAP,
                         free_transfers=1, still=STILL)
    assert FREE_HIT_LINE in text and STILL not in text


def test_no_line_leaves_every_text_byte_for_byte():
    stored = actions(transfers=[])
    pairs = [
        (render_reminder(EVENT, actions(), stored, {}, BOOTSTRAP),
         render_reminder(EVENT, actions(), stored, {}, BOOTSTRAP, still=None)),
        (render_reminder_digest(EVENT, actions(), stored, {"sells_added": [7]}, BOOTSTRAP),
         render_reminder_digest(EVENT, actions(), stored, {"sells_added": [7]}, BOOTSTRAP,
                                still=None)),
        (render_digest("deadline", EVENT, ROLL, LINEUP, BOOTSTRAP, free_transfers=1),
         render_digest("deadline", EVENT, ROLL, LINEUP, BOOTSTRAP, free_transfers=1,
                       still=None)),
    ]
    for before, after in pairs:
        assert before == after


def test_a_long_line_keeps_the_armbands_on_the_first_screen():
    # A bad week's line (both armbands, two starts, two benched, a new bench
    # order) under the standing and the ⏰ line: CAPTAIN must still be read
    # before a phone scrolls. ~600 characters is a generous first screen.
    long_line = (
        "Still to change from your GW1 team: captain Featherstone → Abernethy-Lowe"
        " · vice Okonkwo-Bassey → Featherstone · start Delacroix-Hunt, Vandermeulen,"
        " bench Hollingworth, Pemberton-Ash · bench order Hollingworth,"
        " Pemberton-Ash, Quartermaine (skip any you've already done)"
    )
    assert len(long_line) <= 280
    buzz = render_reminder_digest(
        EVENT, actions(), actions(transfers=[]), {}, BOOTSTRAP,
        standing=STANDING, free_transfers=1, still=long_line,
    )
    assert buzz.index("CAPTAIN") < 600


# --- C7: a net printed beside a plan is the chip-played net ------------------


def test_a_plan_net_is_current_only_when_its_week1_chip_is_the_one_played():
    from aigaffer.report.render import net_is_current

    fh = with_path(ROLL, [])
    fh = replace(fh, path=replace(fh.path, week1_chip="free_hit"))
    none = with_path(ROLL, [])

    assert net_is_current(ROLL, "none"), "no path: a single-week net, nothing assumed"
    assert net_is_current(ROLL, "free_hit"), "no path, nothing to be stale"
    assert net_is_current(fh, "free_hit")
    assert not net_is_current(fh, "none"), "built for a free hit nobody plays"
    assert not net_is_current(none, "wildcard"), "a chip the plan never counted"
    assert net_is_current(none, "none")
    # A chip the owner entered was in the solve's lock: the week's, whatever.
    assert net_is_current(fh, "wildcard", entered(chip="wildcard"))
    assert not net_is_current(fh, "none", entered())


def test_chip_now_names_a_plans_week1_chip_and_nothing_otherwise():
    from aigaffer.report.render import chip_now

    fh = with_path(ROLL, [])
    fh = replace(fh, path=replace(fh.path, week1_chip="free_hit"))

    assert chip_now(fh) == " | chip now: Free Hit"
    assert chip_now(with_path(ROLL, [])) == ""
    assert chip_now(ROLL) == ""


def test_plan_weeks_reads_the_path_only_when_the_plan_is_current():
    from aigaffer.report.render import plan_weeks

    fh = with_path(ROLL, [])
    fh = replace(
        fh,
        path=replace(
            fh.path,
            week1_chip="free_hit",
            moves=[PlannedMove(event=EVENT.id + 1, transfers_in=[], transfers_out=[], hits=0, chip="triple_captain")],
        ),
    )

    assert plan_weeks(fh, "free_hit", EVENT.id) == (
        {"free_hit": EVENT.id, "triple_captain": EVENT.id + 1}, fh,
    )
    # Declined and not re-planned: the TC week was planned around the free hit.
    assert plan_weeks(fh, "none", EVENT.id) == ({}, None)
    assert plan_weeks(fh, "wildcard", EVENT.id) == ({"wildcard": EVENT.id}, None)


# --- the week-1 chip on the report, and a plan whose net is stale ------------
#
# A window plan's net and its later weeks include its own chip this week. The
# candidate rows say which chip that is ("chip now"); the road ahead opens
# with the chip actually played; and when the gaffer plays a different chip
# from the one the chosen plan was built for, and nobody re-planned it, the
# old net and road are never printed: they describe a week nobody is playing.

TC_LATER = PlannedMove(event=5, transfers_in=[], transfers_out=[], hits=0, chip="triple_captain")


def free_hitting(moves: list[PlannedMove] | None = None) -> Plan:
    """The recommended plan built for a free hit this week, with a free move
    in GW3 and the triple captain planned for GW5 after it."""
    plan = with_path(ONE, [FIRST, TC_LATER] if moves is None else moves)
    return replace(plan, path=replace(plan.path, week1_chip="free_hit"))


FH_AHEAD = free_hitting()
FH_BOARD = [FH_AHEAD, TWO, ROLL]
NOT_REPLANNED = (
    "Not re-planned: the later weeks were planned around a Free Hit this week,"
    " so they are not shown."
)


def stale_report(chip: str = "none", **kwargs) -> str:
    """The free-hit plan finalized with ``chip`` instead, and not re-planned."""
    view = replace(gaffer(chip=chip), plan=FH_AHEAD)
    return render_report(
        "scout", EVENT, FH_BOARD, FH_AHEAD, LINEUP, CHIPS, BOOTSTRAP, XP, view,
        free_transfers=1, wildcard=WILDCARD_ROW, **kwargs,
    )


def test_a_candidate_row_names_the_chip_its_net_includes():
    rows = bullets(report(choice=FH_AHEAD, plans=FH_BOARD), "Candidate plans")

    assert rows[0] == (
        "- 1 transfer | 0 hits | 255.5 xP | 255.5 net | chip now: Free Hit"
        "  <- recommended"
    )
    # A row with no chip this week, or no path at all, is the row it was.
    assert rows[1:] == [
        "- 2 transfers | 1 hit | 259.0 xP | 255.0 net",
        "- 0 transfers | 0 hits | 252.0 xP | 252.0 net",
    ]


def test_a_stale_chosen_row_never_prints_its_net():
    rows = bullets(stale_report(), "Candidate plans")

    assert rows[0] == (
        "- 1 transfer | 0 hits | 255.5 xP"
        " | net not re-planned (built for a Free Hit this week)"
        " | chip now: Free Hit (not played)  <- recommended"
    )
    assert "255.5 net" not in "\n".join(rows)
    # The other rows keep their nets: each says which chip is in it.
    assert rows[1] == "- 2 transfers | 1 hit | 259.0 xP | 255.0 net"


def test_a_stale_re_solved_pick_never_prints_its_net_either():
    view = replace(gaffer(), plan=FH_AHEAD)
    text = render_report(
        "scout", EVENT, PLANS, FH_AHEAD, LINEUP, CHIPS, BOOTSTRAP, XP, view,
        free_transfers=1, wildcard=WILDCARD_ROW,
    )
    rows = bullets(text, "Candidate plans")

    assert rows[0] == (
        "- 1 transfer | 0 hits | 255.5 xP"
        " | net not re-planned (built for a Free Hit this week)"
        " | chip now: Free Hit (not played)" + RESOLVED_MARK
    )


def test_a_chip_the_owner_entered_keeps_the_plan_current():
    # His entered chip was the week's lock in the solve: whatever the plan
    # says, its net was solved with the chip he played.
    view = replace(gaffer(), plan=FH_AHEAD)
    text = render_report(
        "deadline", EVENT, FH_BOARD, FH_AHEAD, LINEUP, CHIPS, BOOTSTRAP, XP, view,
        free_transfers=0, executed=entered(chip="bench_boost"), wildcard=WILDCARD_ROW,
    )

    assert "not re-planned" not in text.lower()
    assert "255.5 net" in "\n".join(bullets(text, "Candidate plans"))


def test_the_road_ahead_opens_with_the_chip_played_this_week():
    assert section(report(choice=FH_AHEAD, plans=FH_BOARD), "The road ahead") == [
        "- GW2: Free Hit (this week)",
        "- GW3: out Fenn (£4.5m), in Quinn (£5.5m) — 1 FT, no hit",
        "- GW5: Triple Captain",
        ADVISORY,
    ]


def test_a_chip_played_on_an_empty_road_still_gets_the_section():
    # A path with no later moves used to print no road at all; the week's
    # chip is still a week of the road.
    text = report(choice=planning("bench_boost"))

    assert section(text, "The road ahead") == ["- GW2: Bench Boost (this week)"]
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings.index("## The road ahead") == headings.index("## Candidate plans") + 1


def test_a_stale_road_ahead_is_not_shown():
    road = section(stale_report(), "The road ahead")

    assert road == [NOT_REPLANNED]
    assert "Triple Captain" not in "\n".join(road)


def test_a_stale_road_ahead_still_opens_with_the_chip_played():
    assert section(stale_report(chip="bench_boost"), "The road ahead") == [
        "- GW2: Bench Boost (this week)",
        NOT_REPLANNED,
    ]


def test_a_plan_built_for_no_chip_but_played_with_one_says_so():
    # The gaffer boosts on a plan solved without a chip this week: its net and
    # road assume no chip, which is just as stale.
    view = replace(gaffer(chip="bench_boost"), plan=AHEAD)
    text = render_report(
        "scout", EVENT, [AHEAD, TWO, ROLL], AHEAD, LINEUP, CHIPS, BOOTSTRAP, XP, view,
        free_transfers=1, wildcard=WILDCARD_ROW,
    )

    assert bullets(text, "Candidate plans")[0] == (
        "- 1 transfer | 0 hits now, 1 over the window | 255.5 xP"
        " | net not re-planned (built for no chip this week)  <- recommended"
    )
    assert section(text, "The road ahead") == [
        "- GW2: Bench Boost (this week)",
        "Not re-planned: the later weeks were planned around no chip this week,"
        " so they are not shown.",
    ]


def test_a_stale_plans_later_chip_weeks_are_not_the_calendars():
    # Built free-hit-this-week with the triple captain in GW5; finalized with no
    # chip. The GW5 week was planned around the free hit, so the calendar and
    # the phone's line fall back on the week the chip is saved for.
    text = stale_report(calendar=CAL)
    current = render_report(
        "scout", EVENT, FH_BOARD, FH_AHEAD, LINEUP, CHIPS, BOOTSTRAP, XP,
        free_transfers=1, calendar=CAL, wildcard=WILDCARD_ROW,
    )

    assert "- Triple Captain (GW1–19): planned for GW5" in "\n".join(
        section(current, "Chip calendar")
    )
    assert "- Triple Captain (GW1–19): saved for GW15, worth +10.0 there" in (
        section(text, "Chip calendar")
    )
    assert "GW5" not in "\n".join(section(text, "Chip calendar"))

    view = replace(gaffer(), plan=FH_AHEAD)
    stale_line = render_digest(
        "scout", EVENT, FH_AHEAD, LINEUP, BOOTSTRAP, view, calendar=CAL,
    ).splitlines()
    fresh_line = render_digest(
        "scout", EVENT, FH_AHEAD, LINEUP, BOOTSTRAP, calendar=CAL,
    ).splitlines()
    assert any(line.startswith("Chips: TC GW5 ") for line in fresh_line)
    assert any(line.startswith("Chips: TC GW15 ") for line in stale_line)


def test_chip_line_takes_the_entered_chip_as_current():
    # Built for a free hit, the free hit entered: the path's TC week stands.
    assert chip_line(CAL, FH_AHEAD, "free_hit", 6).startswith("Chips: TC GW5")
    assert chip_line(CAL, FH_AHEAD, "none", 6).startswith("Chips: TC GW15")
    assert chip_line(
        CAL, FH_AHEAD, "bench_boost", 6, executed=entered(chip="bench_boost")
    ).startswith("Chips: TC GW5")


def test_the_checks_follow_the_gaffers_view():
    checks = ["Check: one thing.", "Check: another."]
    text = render_report(
        "scout", EVENT, PLANS, ONE, LINEUP, CHIPS, BOOTSTRAP, XP, gaffer(),
        free_transfers=1, wildcard=WILDCARD_ROW, checks=checks,
    )
    headings = [line for line in text.splitlines() if line.startswith("## ")]

    assert headings.index("## Checks") == headings.index("## The Gaffer's view") + 1
    assert "## Checks\n\n- Check: one thing.\n- Check: another.\n\n" in text


def test_the_checks_sit_where_the_gaffers_view_would_without_him():
    text = render_report(
        "scout", EVENT, PLANS, ONE, LINEUP, CHIPS, BOOTSTRAP, XP,
        free_transfers=1, wildcard=WILDCARD_ROW, checks=["Check: one thing."],
    )
    headings = [line for line in text.splitlines() if line.startswith("## ")]

    assert headings.index("## Checks") == headings.index("## Recommendation") + 1


def test_no_checks_is_the_report_it_was():
    for checks in (None, []):
        assert render_report(
            "scout", EVENT, PLANS, ONE, LINEUP, CHIPS, BOOTSTRAP, XP, gaffer(),
            free_transfers=1, wildcard=WILDCARD_ROW, checks=checks,
        ) == report(view=gaffer())


def test_a_row_whose_net_includes_a_chip_not_played_says_so():
    from aigaffer.report.render import _candidate

    fh = with_path(ROLL, [])
    fh = replace(fh, path=replace(fh.path, week1_chip="free_hit"))

    assert _candidate(fh, played="none").endswith("chip now: Free Hit (not played)")
    assert _candidate(fh, played="free_hit").endswith("chip now: Free Hit")
    assert _candidate(fh).endswith("chip now: Free Hit")
    assert "(not played)" not in _candidate(with_path(ROLL, []), played="wildcard")


# --- the chip rule: the news that let a decline through --------------------------


def test_a_decline_let_through_on_news_names_the_news_in_the_report():
    from dataclasses import replace as _replace

    view = _replace(
        gaffer(),
        chip_rule={
            "chip": "free_hit", "status": "declined_with_news", "refused": False, "proven": True,
            "news": [
                {"player_id": 4, "category": "doubt", "from": 85.0, "to": 45.0},
                {"player_id": 999, "category": "injured", "from": None, "to": 0.0},
            ],
        },
    )

    text = report(view=view)

    line = next(row for row in text.splitlines() if row.startswith("Free Hit declined on team news"))
    assert "(doubt, 85→45 mins)" in line
    assert "player 999 (injured, 0 mins)" in line


def test_no_chip_rule_no_news_line():
    assert "declined on team news" not in report(view=gaffer())


def test_the_reports_triple_captain_line_carries_the_captains_fixture():
    # The report reads the fixture off the card rows: Reid is away at BRW in GW3.
    tc = PlannedMove(event=3, transfers_in=[], transfers_out=[], hits=0, chip=TRIPLE_CAPTAIN)
    text = render_report(
        "scout", EVENT, PLANS, armed(ONE, [tc]), LINEUP, CHIPS, BOOTSTRAP, XP, cards=CARDS,
    )

    # Moss is 0.5 behind: no near-tie note.
    assert section(text, "The road ahead")[0] == (
        "- GW3: no moves — Triple Captain on Reid, brw(a) — ~61 pts"
    )
