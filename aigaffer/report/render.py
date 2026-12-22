"""The week's decision, written down.

The same string is committed to the repo as a managerial diary and sent to
Telegram, where nothing is rendered at all — so the markdown stays at the
plain end of the language. Headings and list items, because a run of bare
lines collapses into one paragraph when something does render it, and a
bulleted line reads the same either way. No pipe tables: the alignment row
they need is noise to a reader who only ever sees the source.

Every number is spelled out where it is used rather than left to a column
header — ``1 transfer | 0 hits | 255.5 xP | 255.5 net`` — because a row that
has to be read against something else three lines up is a row that gets
misread on a phone. Prices are turned into pounds here and nowhere else:
they travel as tenths of a million right up to the moment they are printed.

The renderer decides nothing. It is handed the plans, the choice among them,
the eleven and the chip numbers, and it says what they are.

One section is not about this week at all. A recommendation off the multi-week
planner carries the rest of the window it was chosen for, and "the road ahead"
prints it — under a standing caveat, because only the gameweek above it is ever
entered and the rest is re-planned from scratch on the next run. A
recommendation off the single-week solver has no such thing to print, and when
the window was configured on and could not answer, the shortlist says so: which
engine drew a list up is part of what the list means.

:func:`deadline`, :func:`price`, :func:`plural`, :func:`hits_taken` and
:func:`carries_a_path` are public because they are the house vocabulary rather
than this module's private business: the manager's briefing
(:mod:`aigaffer.manager.briefing`) says the same things to a different reader
and must say them the same way. The deadline especially — reading a naive
timestamp as the runner's local clock is a mistake worth making once — and the
hits, where the report and the briefing are printing this gameweek's number
beside a total for several.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, NamedTuple

from aigaffer.chips import BENCH_BOOST, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD
from aigaffer.data.free_transfers import MAX_FREE_TRANSFERS, after_roll
from aigaffer.data.models import Bootstrap, Event, Player, Standing
from aigaffer.data.schedule import games_text
from aigaffer.model.xp import PlayerProjection
from aigaffer.recent import dropped, dropped_note
from aigaffer.report.lineup_table import lineup_table
from aigaffer.report.transfer_card import (
    CardInputs,
    bank_left,
    covers,
    pair_moves,
    transfer_cards,
)
from aigaffer.solver.lineup import ChipEvs, Lineup
from aigaffer.solver.multiweek import armbands_record
from aigaffer.solver.optimizer import (
    DEFENDER,
    FORWARD,
    GOALKEEPER,
    HIT_POINTS,
    MIDFIELDER,
    Plan,
    projected_points,
)

if TYPE_CHECKING:  # the manager imports this module, so never the reverse
    from aigaffer.chips import HeldChip
    from aigaffer.executed import Executed
    from aigaffer.solver.calendar import ChipCalendar
    from aigaffer.manager.agent import ManagerDecision
    from aigaffer.solver.multiweek import PlannedMove
    from aigaffer.reminder_gate import Gate, NewsItem

POSITIONS = {GOALKEEPER: "GKP", DEFENDER: "DEF", MIDFIELDER: "MID", FORWARD: "FWD"}
OUTFIELD = (DEFENDER, MIDFIELDER, FORWARD)

# The chip whose fields on a free-hit week hold the temporary team. Named so the
# renderer and the orchestrator agree on which chip fields an eleven of its own.
FREE_HIT = "free_hit"

WATCHLIST_SIZE = 5
DEADLINE_FORMAT = "%a %d %b %Y %H:%M UTC"

# The manager's own vocabulary, repeated here rather than imported: the manager
# package imports this module for the house formatting, so the dependency runs
# one way only and a report that reached back into it would close the circle.
# ``ManagerDecision.source`` is either this word or ``solver-fallback: reason``,
# and ``ManagerDecision.chip`` is either this word or a chip.
DECIDED = "manager"
NO_CHIP = "none"

# The two headings the minute lists carry. An adjustment only reaches the
# projections through a re-solve, so the second list is what he wrote down and
# never spent — a note about the week, not a part of the decision under it.
OVERRULED = "Minutes he overruled:"
NOT_APPLIED = "Noted but not applied (no re-solve followed):"

# What the chip panel is measuring, said once above it. The wildcard is the odd
# one out and carries its own units on its own line.
CHIP_UNITS = (
    "Points each chip would add this gameweek — except the wildcard, which is a"
    " window number: the best plan that wildcards this week against the best"
    " plan that does not (it may play it later — the row says when), over the"
    " whole window, as the plans above are scored."
)

# The two marks the shortlist puts on a re-solve. He adjusted somebody's
# minutes and solved again, and the plan that came back is an object of its
# own with its own numbers: it leads the list, marked as his and as re-solved,
# so the report and the detailed report quote one net for one decision. A row
# below with the same fifteen is the solver's first answer to the same moves,
# priced on the minutes he then changed, and it says so rather than look like
# a second recommendation or a rival to his.
RESOLVED_PICK = "  <- recommended (re-solved on the gaffer's minutes)"
BEFORE_HIS_CHANGES = "  (same moves, before his changes)"
# The same two marks when the pick is the plan re-planned for the chip this week
# actually plays (the orchestrator's _replan, or the gaffer's _replanned).
REPLANNED_PICK = "  <- recommended (re-planned for this week's chip)"
AS_FIRST_PLANNED = "  (same moves, as first planned)"

# What the shortlist says when the window was asked and had nothing to say. It
# is printed only when the better engine was configured on and did not answer:
# a run that asked for the single-week solver got what it asked for, and a
# report that apologised for it every week would be crying wolf.
SINGLE_WEEK = "Single-week engine (multi-week solve unavailable this run)."

# What a row on a window's board is measured in, said once above the list.
# Every number on it is honest and two of them are counted over different
# stretches of time: the transfers are this Saturday's, and the two totals are
# the whole window's with every gameweek's hits already taken off. Printed only
# when the board came off the window — a single-week row has one stretch of
# time in it and nothing to explain.
WINDOW_UNITS = (
    "xP and net are the whole window, decayed and with the armband in; net is"
    " after hits, any bench-buy charge and a small cost a transfer, plus a"
    " credit for free transfers kept; transfers and hits shown are this"
    " week's unless the row says otherwise."
)

# What the chip-EV panel says once the solver actually plans one this week: the
# number above is not only a price now, it is a move the plan makes. Named so
# the panel can distinguish a chip priced from a chip planned.
PLANNED_THIS_WEEK = (
    "Planned this gameweek: {chip}. The solver's plan plays it now, not only"
    " prices it — see the Do this block."
)

# The label a free-hit week hangs on the eleven it fields. The team on the sheet
# is the temporary one the chip buys for a week, not the standing squad, and it
# reverts — so the section and the checklist both say so, in the same words.
FREE_HIT_XI = "Free Hit XI (this week only)"
# The checklist's free-hit line. The eleven is in the table under it, so the
# line points there rather than naming the team a second time.
FREE_HIT_LINE = f"{FREE_HIT_XI}: see the XI below — a temporary team; it reverts next week"

# The lineup block every phone text carries (see :func:`phone_lineup`). The
# tags are the table's position labels; the keeper's is the two-letter GK the
# checklist's players already say.
PHONE_HEADING = "Starting XI"
PHONE_FREE_HIT = " \u2014 free hit team"
PHONE_ROWS = (
    (GOALKEEPER, "GK"),
    (DEFENDER, "DEF"),
    (MIDFIELDER, "MID"),
    (FORWARD, "FWD"),
)

# What every document says, near the top, once the owner has texted
# "Transfers made" for the week: which squad it is working from, so a report
# that says "roll" never reads as the bot forgetting the moves he made.
WORKING_FROM = "Working from the squad you entered on {day}: {moves}."
# A chip he has already entered, on the checklist where "PLAY" would be: it
# is the week's chip, and the one thing he must not do is look for it again.
# The chip and the verb are in capitals, as "PLAY BENCH BOOST" is, because it
# is the first line of the checklist; the clause after the dash is an aside
# and stays in the case an aside is written in.
CHIP_ENTERED = "{chip} ALREADY PLAYED — you entered it"

# The banner a chip week opens every document with, straight under the title
# and before the deadline (see :func:`chip_banner`). The owner read a
# bench-boost week and missed the chip: it was one line of the checklist,
# under the sales. Telegram bolds heading lines and nothing else, so the banner
# is a heading — the only way to make a line bold on the phone. The free hit
# has its own words because what is peculiar to it is the thing to know before
# entering anything: the team built for it is gone again next week.
CHIP_BANNER = "## ⚡ {chip} THIS WEEK — play it in the app before the deadline"
FREE_HIT_BANNER = "## ⚡ FREE HIT THIS WEEK — a temporary team; it reverts next week"
CHIP_PLAYED_BANNER = "## ✅ {chip} PLAYED — you entered it"

# The line under the path, every week. The gameweeks after this one are solved
# on a projection of a projection and re-planned from scratch on the next run;
# printed without this they would read as a commitment, and the one thing a
# reader must not do is hold a move back this week because a plan he read a
# fortnight ago says it belongs in the next.
ADVISORY = "Advisory — re-planned every run; only this week's moves are ever made."
# The road ahead of a plan built for a different chip this week from the one
# played, and not re-planned: its later weeks describe a week nobody is
# playing, so they are replaced by this. Shared with the detailed report and
# the weekplan, so the three say it in the same words.
NOT_REPLANNED = (
    "Not re-planned: the later weeks were planned around {built_for} this week,"
    " so they are not shown."
)

# A later week of the road that moves nobody, when the road gives every week
# a line (it does once the path carries armbands: each week then has a captain
# and points to show, moves or none).
NO_MOVES = "no moves"
# A triple-captain week whose captain and vice are closer than this, in
# projected points, says so: a pick a whisker either way is not a pick to
# trust. Under LEVEL the two are level. Read on the hundredths the record
# keeps, so the report and the detailed report always agree.
NEAR_TIE = 0.3
LEVEL = 0.05

# The reminder's four fixed sentences. The calm one closes the ordinary
# reminder; the loud one opens the rare one, and it is deliberately the only
# line in either document that shouts — a warning that appears every week is a
# warning nobody reads by October. Loud means the *news* moved: the shout is
# earned by the solver disagreeing with its own day-old answer, never by the
# gaffer having disagreed with the solver, which was settled at T-18h.
REMINDER_UNCHANGED = (
    "The news has not moved since the full report — the plan above stands."
)
NEWS_MOVED = "⚠️ THE NEWS HAS MOVED since the full report"
NO_FULL_REPORT = (
    "There was no full report to compare against — the day-before run never"
    " happened. This is the solver's fresh answer, unreviewed."
)
# What a changed reminder must say about authority, in so many words: the
# verdict was the gaffer's — or the solver's wearing his label, at the full report with
# the manager in the loop — and the fresh block is a solver that has read
# nothing. Neither overrules the other; the person holding the phone does.
HUMAN_JUDGES = (
    "The verdict is the gaffer's and the fresh solve is the solver's;"
    " neither overrules the other. Read both, then enter one."
)

# The reminder after "Transfers made". Its checklist is a week already
# entered, so it says so instead of "make these"; its calm line is the one
# the owner is waiting for; and a changed week shows what he entered first,
# then the fresh solve.
ENTERED_ALREADY = "Transfers entered — nothing more to make."
RECORDED_CALM = "Transfers recorded; nothing has moved since you entered them."
ENTERED_VERDICT = "## What you entered (the operative plan)"
# The loud line and the authority line, for a week already entered: the news
# is measured from his entry, not from a report he has acted on, and there is
# no choosing which plan to enter — his stands until he changes it.
NEWS_MOVED_ENTERED = "⚠️ THE NEWS HAS MOVED since you entered your transfers"
ENTERED_STANDS = (
    "Your entered plan stands unless you change it in the app. The fresh"
    " solve is the solver's alone, and it overrules nothing."
)

# The reminder's gate (:mod:`aigaffer.reminder_gate`) in words. Real news is
# listed under its own heading, loud week or calm; a calm week with news closes
# on a line that does not contradict it. A loud week says what changed and how
# much, and heads what the solver would do differently as information about
# the solver, never as an instruction.
NEWS_HEADING = "News since the full report:"
NEWS_HEADING_ENTERED = "News since you entered your transfers:"
NEWS_CALM = "None of it moves the plan materially — the plan above stands."
NEWS_CALM_ENTERED = (
    "Transfers recorded; none of the news moves your entered plan materially."
)
# The same closes when a re-pick line asks for a lineup change: the transfers
# stand, the change above is to be made, and the rest of the plan stands.
NEWS_CALM_ADVICE = (
    "None of it changes the transfers — make the lineup change above;"
    " the rest of the plan stands."
)
NEWS_CALM_ADVICE_ENTERED = (
    "Transfers recorded; none of the news changes them — make the lineup"
    " change above; the rest of your entered plan stands."
)
# The loud phone's close when the checklist cannot be entered as written
# (moves that no longer fit, or a planned buy flagged off the board): the
# swaps listed are the solver's way round it, not an order.
CANNOT_ENTER_POINTER = (
    "The checklist above cannot be entered as written. Any swaps listed are"
    " the solver's way round it — information, not an order; its full answer"
    " is in state/reports/gw{gw}-reminder.md in the repo."
)
DIFFERS = "The solver's answer differs from the plan:"
# The fresh solve's eleven, in the saved alert only, under its own checklist:
# the phone never shows a team it does not tell him to field.
FRESH_ELEVEN = "The solver's fresh eleven (not the plan above)"
# How a news line names the man's part in the plan.
ROLE_WORDS = {
    "captain": " (your captain)",
    "vice": " (your vice-captain)",
    "starter": " (starter)",
    "bench": " (bench)",
    "buy": " (planned buy)",
    "sale": " (planned sale)",
}

# The FPL status flags in words, for a signing whose flag changed.
STATUS_WORDS = {
    "a": "available",
    "d": "doubtful",
    "i": "injured",
    "s": "suspended",
    "u": "unavailable",
    "n": "not available",
}

# The two blocks a changed reminder shows side by side, in this order: the
# decision that was actually made — the operative plan — then the news that
# questions it.
GAFFER_VERDICT = "## The gaffer's verdict (the operative plan)"
FRESH_SOLVE = "## The solver's fresh answer"

# Where the phone digest sends the reader for everything it left out. The
# root file is the polished verdict the homepage shows; the reminder's saved
# alert is the one place the fresh solve still appears in full.
FULL_REPORT_POINTER = "Full report: GW{gw}.md in the repo."
FRESH_SOLVE_POINTER = (
    "The checklist above stays the operative plan. The solver's differing"
    " fresh answer is in state/reports/gw{gw}-reminder.md in the repo."
)

# The most of the gaffer's opening the digest will quote. Not a judgement on
# his prose — the full paragraph is in the report either way — but a phone
# message has a reader with a deadline, and the cap is what keeps one
# unusually discursive opening from rebuilding the wall the digest replaced.
DIGEST_PROSE_CAP = 600

# What the phone gets instead of a digest when the manager was asked and did
# not decide while there was still time to ask him again: why, in the words
# the report would have used; until when the ticks keep trying; and the
# solver's checklist, so the owner is never without a plan to act on. It is
# an alert and not a report — nothing was saved, so there is nothing to point
# at — and it is sent once per reason, not once per tick.
WITHHELD_NOTICE = (
    "⚠️ The gaffer did not decide ({reason}). This report is withheld; the"
    " next tick will ask him again — hourly until {until}, at most {attempts}"
    " times in all — and the full report follows if he recovers. Until then,"
    " the solver's fallback:"
)


def render_report(
    mode: str,
    event: Event,
    plans: list[Plan],
    choice: Plan,
    lineup: Lineup,
    chips: ChipEvs,
    bootstrap: Bootstrap,
    projections: dict[int, PlayerProjection],
    gaffer: "ManagerDecision | None" = None,
    *,
    engine_expected: bool = False,
    free_transfers: int | None = None,
    selling_prices: dict[int, int] | None = None,
    calendar: "ChipCalendar | None" = None,
    executed: "Executed | None" = None,
    cards: CardInputs | None = None,
    continuity: str | None = None,
    wildcard: dict | None = None,
    still: str | None = None,
    checks: list[str] | None = None,
    bets: str | None = None,
) -> str:
    """The whole report as one markdown string. Pure; no I/O.

    ``choice`` is the plan being recommended and is expected to be one of
    ``plans`` — it is flagged there by identity. Every player id in the plans
    and the lineup must be a ``bootstrap`` element, which it is: they came
    from there. The string ends in a newline, because it is written out as a
    file as well as sent as a message.

    ``free_transfers`` is the bank, and it is read in one place: the action
    block at the top says how many the week is banking when it rolls. It is not
    needed to draft — a draft has no action block — so it defaults to None, and
    a None on a week that rolls simply drops the count rather than guessing one.

    ``gaffer`` is the manager's decision, when there was a manager: the plan
    and the eleven above are his by then, and the section this adds is the
    half of a decision that is words rather than numbers — why, what he
    overruled, and whose pick this actually is. Omitted, the report is byte
    for byte the one this wrote before there was a manager at all.

    ``engine_expected`` says the multi-week planner was configured on. Whether
    it *answered* is written on the recommendation — a plan off the window
    carries a path and a plan off the single-week solver does not — and the
    two together are the only way to tell a fallback from a run that asked for
    the single-week solver on purpose. The renderer decides nothing: the caller
    knows what it configured, and this knows what came back.

    ``selling_prices`` is the purchase ledger's answer for the squad we hold,
    and it is read in one place: the action block's SELL tags, which append
    what the sale actually raises when that is not the listed price — the
    number the owner sees in the app when he confirms. Omitted, or agreeing
    with ``now_cost`` everywhere, the report is byte for byte the one this
    wrote before there was a ledger at all.

    ``calendar`` is the chip calendar, and it adds one section after the chip
    panel; None, or a calendar with no chip to plan, adds nothing.

    ``executed`` is the owner's recorded week, when he has texted "Transfers
    made": the report then says, under its header, what squad it is working
    from, and the week's chip is the one he entered. None is the report as it
    always was.

    ``cards`` is what the transfer cards read (the run's player rows, the
    window, the squad and the bank before the moves). Omitted, the
    recommendation keeps its Out and In bullets as they were.

    ``continuity`` is the line that opens "Do this": whether this is the call
    made earlier in the gameweek or a changed one
    (:func:`aigaffer.continuity.report_line`). None prints nothing.
    ``wildcard`` is the wildcard row's record (``WildcardNow.record()``) for
    the chip panel's wildcard line; None reads as a record that predates it.

    ``checks`` is the week's printed checks, each line already worded by the
    caller and starting "Check:". They are a section of their own right after
    the gaffer's view — or where it would be, with no gaffer — because they
    are read against the decision just explained. None or empty adds nothing.

    ``bets`` is the plan's biggest bets (:mod:`aigaffer.bets`), a whole section
    already worded, straight after the gaffer's view. None adds nothing.

    A chosen plan whose net and path assumed a different chip this week from
    the one played (:func:`net_is_current`) never shows them: its candidate
    row says the net was not re-planned, the road ahead says the same of the
    later weeks, and the chip calendar ignores the path's later chip weeks.
    """
    players = {player.id: player for player in bootstrap.elements}
    clubs = {team.id: team.short_name for team in bootstrap.teams}
    road = choice.path.moves if choice.path is not None else []
    armbands = armbands_record(choice.path)
    # The chip this week plays, decided in one place. It moves the checklist, the
    # team sheet's label and the panel's note together, so none of them can say
    # a different thing about the same decision.
    chip = played_chip(choice, gaffer, executed)
    free_hit = _free_hitting(choice, chip, executed)
    weeks, planned = plan_weeks(choice, chip, event.id, executed)
    chip_section = render_chip_calendar(calendar, event.id, weeks, planned)
    stale = not net_is_current(choice, chip, executed)
    # The banner, the "working from" block and the checklist are the action
    # block, built once by the function the detailed report also calls.
    action = action_block(
        event, choice, lineup, bootstrap, gaffer,
        free_transfers=free_transfers, selling_prices=selling_prices, executed=executed,
        continuity=continuity, still=still,
    )

    sections = [
        _header(mode, event, banner=action.banner),
        *([] if action.working_from is None else [action.working_from]),
        *([] if action.do_this is None else [action.do_this]),
        _recommendation(choice, players, clubs, cards=cards, chip=chip),
        *([] if gaffer is None else [_gaffer(gaffer, players)]),
        *([] if bets is None else [bets]),
        *([_checks(checks)] if checks else []),
        _team_sheet(lineup, players, projections, free_hit),
        _candidates(
            plans,
            choice,
            decided=gaffer is not None,
            fell_back=engine_expected and choice.path is None,
            chip=chip,
            executed=executed,
            replanned=_replanned(gaffer),
        ),
        *(
            [
                _road_ahead(
                    road, players, event.id, chip, _built_for(choice) if stale else None,
                    weeks=armbands, fixture=_fixture_of(cards),
                )
            ]
            if road or armbands or chip != NO_CHIP
            else []
        ),
        _chip_panel(chips, horizon_of(projections), chip, wildcard),
        *([] if chip_section is None else [chip_section]),
        _watchlist(choice.squad, players, clubs, projections),
    ]
    return "\n\n".join(sections) + "\n"


class ActionBlock(NamedTuple):
    """What a report opens with once its title is down: the three parts of
    "what to do", kept apart because the gameweek report seats them in two
    places (the banner inside the header, between title and deadline) and the
    detailed report in one. Each is None where the week has none."""

    banner: str | None
    working_from: str | None
    do_this: str | None

    def text(self) -> str | None:
        """The parts as one block, in reading order, blank line between; None
        when there is nothing to say (a draft with no entered week)."""
        parts = [part for part in self if part is not None]
        return "\n\n".join(parts) if parts else None


def action_block(
    event: Event,
    choice: Plan,
    lineup: Lineup,
    bootstrap: Bootstrap,
    gaffer: "ManagerDecision | None" = None,
    *,
    free_transfers: int | None = None,
    selling_prices: dict[int, int] | None = None,
    executed: "Executed | None" = None,
    continuity: str | None = None,
    still: str | None = None,
) -> ActionBlock:
    """The chip banner, the executed week's "working from" block and the
    "Do this" checklist, from the arguments :func:`render_report` is given.

    This is the one place that decides them. The gameweek report calls it, and
    so does the run that writes the detailed report's snapshot, so the long
    read opens with exactly the words the phone got and the two cannot drift
    apart. ``lineup`` is the one fielded (a free hit's temporary team on a
    free-hit week). A draft has no checklist and no banner, being the one
    report whose whole squad is the action.
    """
    players = {player.id: player for player in bootstrap.elements}
    clubs = {team.id: team.short_name for team in bootstrap.teams}
    chip = played_chip(choice, gaffer, executed)
    free_hit = _free_hitting(choice, chip, executed)
    entered = executed is not None and executed.chip == chip != NO_CHIP
    drafting = _drafting(choice)
    return ActionBlock(
        banner=None if drafting else chip_banner(chip, entered),
        working_from=None if executed is None else working_from(executed, players),
        do_this=None
        if drafting
        else _do_this(
            event, choice, lineup, players, clubs, chip, free_hit,
            free_transfers, selling_prices, chip_entered=entered,
            continuity=continuity, still=still,
        ),
    )


def render_reminder(
    event: Event,
    fresh: dict,
    stored: dict | None,
    changes: dict,
    bootstrap: Bootstrap,
    *,
    selling_prices: dict[int, int] | None = None,
    standing: Standing | None = None,
    free_transfers: int | None = None,
    planned: Lineup | None = None,
    fresh_lineup: Lineup | None = None,
    rows: Mapping[int, dict] | None = None,
    still: str | None = None,
    gate: "Gate | None" = None,
) -> str:
    """The short alert, three hours out. Pure; no I/O.

    Not a report: the reminder exists so that the phone buzzes once with the
    operative plan and whether anything real has moved under it. It is built
    from **actions dicts** — ``transfers`` as ``[out, in]`` pairs,
    ``captain``, ``vice``, ``chip``, ``formation``: ``stored`` is the gaffer's
    verdict read back from the deadline record, ``fresh`` is this run's
    solver-only solve. ``changes`` is ``diff_actions(stored, fresh)``: what
    the fresh plan would change from the checklist he holds, printed only
    when the alert shouts.

    ``gate`` (:class:`aigaffer.reminder_gate.Gate`) decides whether it shouts,
    and the renderer only says so. It carries the size of the gap, whether the
    moves still fit, and the news lines. None is a caller from before the
    gate, which shouts on any change, as the reminder used to.

    Three shapes. ``stored`` is None when the full report never ran, and the
    fresh block goes out with one line admitting there was nothing to check
    it against. A calm gate over a stored plan is the ordinary reminder: the
    gaffer's verdict, its eleven, any news lines, and a calm close. A loud gate
    leads with the one loud line either document is allowed and says why (the
    size, or moves that no longer fit), then the news, then what the solver
    would do differently. After that come both weeks, labelled: the verdict
    with its eleven first, because it is the decision that was actually made,
    then the fresh solve with its own eleven under it, headed as not the plan.
    The reader judges.

    The stored plan is read back from the diary and rendered against today's
    bootstrap, so a player the API has since dropped or renumbered prints as
    ``player {id}`` rather than costing the alert. ``selling_prices`` is this
    run's ledger reading, and both blocks read it.

    ``planned`` is the deadline verdict's own lineup, rebuilt from its record
    by the orchestrator, and is the eleven every stored-plan shape shows.
    ``fresh_lineup`` is this run's solve, shown only when there was no full
    report, or in the loud alert under the fresh checklist. ``rows`` are this
    run's player rows for the men on show; None prints names alone. ``still``
    goes in the operative checklist only.
    """
    players = {player.id: player for player in bootstrap.elements}
    clubs = {team.id: team.short_name for team in bootstrap.teams}
    shout = _shouts(gate, changes)

    def block(heading: str, actions: dict, operative: bool = False) -> str:
        return _actions_block(
            heading, event, actions, players, clubs, selling_prices,
            still=still if operative else None,
        )

    def lineup_block(lineup: Lineup | None, actions: dict, heading: str) -> list[str]:
        if lineup is None:
            return []
        return [
            phone_lineup(
                lineup, players, heading, actions["chip"] == FREE_HIT,
                rows=rows, gw=event.id,
            )
        ]

    sections = [
        _header(
            "reminder", event, standing, free_transfers,
            chip_banner(_operative(fresh, stored)["chip"], False),
        )
    ]
    if stored is None:
        sections += [block("## Do this", fresh, True)]
        sections += lineup_block(fresh_lineup, fresh, PHONE_HEADING)
        sections += [NO_FULL_REPORT]
    elif not shout:
        sections += [block("## Do this", stored, True)]
        sections += lineup_block(planned, stored, PHONE_HEADING)
        sections += _calm_close(
            gate, players, NEWS_HEADING, REMINDER_UNCHANGED, NEWS_CALM, NEWS_CALM_ADVICE
        )
    else:
        sections += [_alarm(gate, changes, fresh, stored, players, clubs, NEWS_MOVED, NEWS_HEADING)]
        sections += [block(GAFFER_VERDICT, stored, True)]
        sections += lineup_block(planned, stored, PHONE_HEADING)
        sections += [block(FRESH_SOLVE, fresh)]
        sections += lineup_block(fresh_lineup, fresh, FRESH_ELEVEN)
        sections += [HUMAN_JUDGES]
    return "\n\n".join(sections) + "\n"


def render_digest(
    mode: str,
    event: Event,
    choice: Plan,
    lineup: Lineup,
    bootstrap: Bootstrap,
    gaffer: "ManagerDecision | None" = None,
    *,
    free_transfers: int | None = None,
    selling_prices: dict[int, int] | None = None,
    standing: Standing | None = None,
    calendar: "ChipCalendar | None" = None,
    executed: "Executed | None" = None,
    cards: CardInputs | None = None,
    continuity: str | None = None,
    still: str | None = None,
    bets: list[str] | None = None,
) -> str:
    """The report as the phone gets it. Pure; no I/O.

    The full report is a document — plans, road, chip panel, watchlist — and
    on a phone it reads as a wall. What a person entering the moves needs is
    the checklist, the moves priced, the gaffer's opening paragraph, and a
    pointer at the rest, and that is the whole of this. The full report is
    unchanged and goes where it always went: the diary and the homepage. The
    digest is never saved — it is a shorter way of *saying* the decision,
    not a second record of it.

    ``standing`` is where the season stands, and it opens the digest under
    the deadline as one line; None leaves the line out. ``calendar`` adds one
    more under it: each chip's week and the nearest expiry (:func:`chip_line`).
    ``executed`` is what the owner has entered this week: the digest then says
    what squad it is working from, after the header and its chip line.
    ``cards`` is the transfer cards' input, as :func:`render_report` takes it:
    under the recommendation each move gets its card. None prints the bullets.
    ``continuity`` opens the checklist, as it does the full report's.
    ``bets`` are the close calls among the plan's biggest bets
    (:mod:`aigaffer.bets`), a line each above the pointer; none, no lines.

    Straight after the checklist it carries the whole eleven and the bench
    (:func:`phone_lineup`), because the full report that holds them is on
    GitHub and the phone is where the lineup is set. ``lineup`` is already the
    fielded one — the temporary free-hit team on a free-hit week — so the
    block says "free hit team" in its heading then. A draft has no checklist
    and no block: fifteen buys are not a lineup to field. The table reads
    its fixtures and xP from ``cards.rows``; with no cards it is names only.
    A man on the sheet whose row says he is listed fit but played 0 in his
    last match after playing regularly gets ``0' GW13`` in the notes column
    (:func:`_minutes_notes`): the one fact the owner must check before the
    deadline, and the gaffer's prose is not sure to say it.
    """
    players = {player.id: player for player in bootstrap.elements}
    clubs = {team.id: team.short_name for team in bootstrap.teams}
    chip = played_chip(choice, gaffer, executed)
    free_hit = _free_hitting(choice, chip, executed)
    entered = executed is not None and executed.chip == chip != NO_CHIP
    banner = None if _drafting(choice) else chip_banner(chip, entered)

    sections = [_header(mode, event, standing, free_transfers, banner)]
    # A draft holds no chips, so its calendar is None and there is no line.
    line = chip_line(calendar, choice, chip, event.id, executed=executed, players=players)
    if line is not None:
        sections[0] += "\n\n" + line
    if executed is not None:
        sections.append(working_from(executed, players))
    if not _drafting(choice):
        sections.append(
            _do_this(
                event, choice, lineup, players, clubs, chip, free_hit,
                free_transfers, selling_prices, chip_entered=entered,
                continuity=continuity, still=still,
            )
        )
        sections.append(
            phone_lineup(
                lineup, players, free_hit=free_hit,
                rows=cards.rows if cards else None, gw=event.id,
                notes=_minutes_notes(lineup, cards.rows if cards else None),
            )
        )
    sections.append(_recommendation(choice, players, clubs, cards=cards, chip=chip))
    if gaffer is not None:
        sections.append(_gaffer_digest(gaffer))
    if bets:
        sections.append("\n".join(bets))
    sections.append(FULL_REPORT_POINTER.format(gw=event.id))
    return "\n\n".join(sections) + "\n"


def _minutes_notes(lineup: Lineup, rows: Mapping[int, dict] | None) -> dict[int, str] | None:
    """``{pid: "0' GW13"}`` for each man on the sheet, eleven or bench, whose
    row (``rm`` and ``st``) says :func:`aigaffer.recent.dropped`. None when
    nobody is, or there are no rows, so the table is the one it always was."""
    if not rows:
        return None
    notes = {
        pid: dropped_note(row["rm"])
        for pid in [*lineup.xi, *lineup.bench]
        if (row := rows.get(pid)) and dropped(row.get("rm") or [], row.get("st", ""))
    }
    return notes or None


def render_withheld(
    mode: str,
    event: Event,
    choice: Plan,
    lineup: Lineup,
    bootstrap: Bootstrap,
    reason: str,
    until: datetime,
    attempts: int,
    *,
    free_transfers: int | None = None,
    selling_prices: dict[int, int] | None = None,
    standing: Standing | None = None,
    executed: "Executed | None" = None,
    rows: Mapping[int, dict] | None = None,
    still: str | None = None,
) -> str:
    """The alert the phone gets for a withheld report. Pure; no I/O.

    ``choice`` and ``lineup`` are the solver's own week — the one the report
    would have carried under the manager's fallback label — and ``reason`` is
    that label's reason. ``until`` is when the ticks stop asking and let the
    solver's report through, printed the way the deadline is; ``attempts`` is
    the other thing that stops them, the most ticks the report can be held.
    ``standing`` and ``free_transfers`` open the alert the way they open the
    digest: a withheld week is still a text, and carries the same lineup block
    after its checklist (:func:`phone_lineup`), with fixtures and xP from
    ``rows`` when the run has them.
    """
    players = {player.id: player for player in bootstrap.elements}
    clubs = {team.id: team.short_name for team in bootstrap.teams}
    chip = played_chip(choice, None, executed)
    free_hit = _free_hitting(choice, chip, executed)
    entered = executed is not None and executed.chip == chip != NO_CHIP
    banner = None if _drafting(choice) else chip_banner(chip, entered)

    sections = [
        _header(mode, event, standing, free_transfers, banner),
        *([] if executed is None else [working_from(executed, players)]),
        WITHHELD_NOTICE.format(reason=reason, until=_utc(until), attempts=attempts),
    ]
    if not _drafting(choice):
        sections.append(
            _do_this(
                event, choice, lineup, players, clubs, chip, free_hit,
                free_transfers, selling_prices, chip_entered=entered, still=still,
            )
        )
        sections.append(
            phone_lineup(lineup, players, free_hit=free_hit, rows=rows, gw=event.id)
        )
    return "\n\n".join(sections) + "\n"


def _operative(fresh: dict, stored: dict | None) -> dict:
    """The reminder's operative plan: the stored verdict, or the fresh solve
    when there was no full report to store one.

    The reminder has no ``played_chip``: it has no manager and no plan object,
    only actions dicts, and each checklist prints its own dict's chip. The
    banner follows the checklist that is the operative plan — the verdict
    shown first, calm or changed, or the fresh block when it is the only one —
    so the line above the checklist and the checklist itself name one chip.
    A fresh solve that has dropped or swapped the chip is news, and says so
    in the ⚠️ list; it does not get to retitle the alert.
    """
    return fresh if stored is None else stored


def render_reminder_digest(
    event: Event,
    fresh: dict,
    stored: dict | None,
    changes: dict,
    bootstrap: Bootstrap,
    *,
    selling_prices: dict[int, int] | None = None,
    standing: Standing | None = None,
    free_transfers: int | None = None,
    planned: Lineup | None = None,
    fresh_lineup: Lineup | None = None,
    rows: Mapping[int, dict] | None = None,
    still: str | None = None,
    gate: "Gate | None" = None,
) -> str:
    """The reminder as the phone gets it. Pure; no I/O.

    A calm week's alert, and a week with no full report to check, was
    already as short as it can honestly be, and the digest is that document
    byte for byte. The loud week is where the full alert grew two ⏰
    checklists, and two checklists on one phone screen read as two sets of
    instructions. So the digest keeps the operative plan as the only
    checklist, with its own eleven under it, says what moved and how much,
    and points at the saved alert for the solver's fresh answer. The phone
    never shows a lineup from a plan the text does not tell him to enter.

    When the fresh plan plays a different chip, its moves are a whole new team
    (a wildcard of six is twelve lines). The phone then gets the chip, the size
    and the move count in the size line, and the moves stay in the saved
    alert. Without a chip change, the one to three swaps are listed.

    The keyword arguments are :func:`render_reminder`'s, passed straight
    through so the calm digest stays that alert byte for byte.
    """
    if stored is None or not _shouts(gate, changes):
        return render_reminder(
            event, fresh, stored, changes, bootstrap,
            selling_prices=selling_prices,
            standing=standing,
            free_transfers=free_transfers,
            planned=planned,
            fresh_lineup=fresh_lineup,
            rows=rows,
            still=still,
            gate=gate,
        )
    players = {player.id: player for player in bootstrap.elements}
    clubs = {team.id: team.short_name for team in bootstrap.teams}
    sections = [
        _header(
            "reminder", event, standing, free_transfers,
            chip_banner(_operative(fresh, stored)["chip"], False),
        ),
        _actions_block(
            "## Do this", event, stored, players, clubs, selling_prices, still=still
        ),
        *(
            []
            if planned is None
            else [
                phone_lineup(
                    planned, players, PHONE_HEADING, stored["chip"] == FREE_HIT,
                    rows=rows, gw=event.id,
                )
            ]
        ),
        _alarm(gate, changes, fresh, stored, players, clubs, NEWS_MOVED, NEWS_HEADING, phone=True),
        _pointer(gate).format(gw=event.id),
    ]
    return "\n\n".join(sections) + "\n"


def render_entered_reminder(
    event: Event,
    executed: "Executed",
    baseline: dict,
    fresh: dict,
    changes: dict,
    bootstrap: Bootstrap,
    *,
    selling_prices: dict[int, int] | None = None,
    standing: Standing | None = None,
    free_transfers: int | None = None,
    digest: bool = False,
    entered_lineup: Lineup | None = None,
    fresh_lineup: Lineup | None = None,
    rows: Mapping[int, dict] | None = None,
    still: str | None = None,
    gate: "Gate | None" = None,
) -> str:
    """The T-3h reminder after "Transfers made". Pure; no I/O.

    ``baseline`` is what he entered as an actions dict (a hold, his armbands,
    the shape and bench of the verdict he entered); ``fresh`` the solver's
    fresh look at that squad; ``changes`` the diff between them. ``gate``
    decides whether it shouts, as for the ordinary reminder; None shouts on
    any change, as the reminder used to.

    Calm, it is the entered checklist, his eleven, any news, and the calm
    line. The phone gets the same document, because silence would read as a
    dead VM. Loud, the full alert leads with what moved and shows both weeks,
    his first, each with its own eleven. The digest keeps his as the one
    checklist with his eleven, and points at the repo for the fresh solve.
    Its loud line and its closing line are the entered week's own: the news
    is measured from his entry, and his plan stands until he changes it. A
    fresh plan playing the chip he already played says it is played.

    The calm checklist drops its ``Bench:`` line when the entered table is
    below it, the table being the bench in order; with no table (a record
    that cannot be rebuilt) the line is the only bench he gets, so it stays.

    ``still`` is what is still to change from the team he last entered in the
    app, with the moves he recorded applied (:mod:`aigaffer.report.still_to_change`).
    It goes in his checklist, never the fresh solve's. None prints nothing.
    """
    players = {player.id: player for player in bootstrap.elements}
    clubs = {team.id: team.short_name for team in bootstrap.teams}

    def block(heading: str, actions: dict, as_entered: bool, bench_below: bool = False) -> str:
        return _actions_block(
            heading, event, actions, players, clubs, selling_prices,
            entered=as_entered,
            chip_entered=actions["chip"] == executed.chip != NO_CHIP,
            bench_below=bench_below,
            # His entry is the operative plan; the fresh solve is information.
            still=still if as_entered else None,
        )

    def moved(phone: bool) -> str:
        return _alarm(
            gate, changes, fresh, baseline, players, clubs,
            NEWS_MOVED_ENTERED, NEWS_HEADING_ENTERED, phone=phone,
        )

    def his(lineup: Lineup | None) -> list[str]:
        if lineup is None:
            return []
        return [
            phone_lineup(
                lineup, players, free_hit=baseline["chip"] == FREE_HIT,
                rows=rows, gw=event.id,
            )
        ]

    sections = [
        _header(
            "reminder", event, standing, free_transfers,
            chip_banner(executed.chip, True),
        ),
        working_from(executed, players),
    ]
    if not _shouts(gate, changes):
        sections += [
            block("## Do this", baseline, True, bench_below=entered_lineup is not None)
        ]
        sections += his(entered_lineup)
        sections += _calm_close(
            gate, players, NEWS_HEADING_ENTERED, RECORDED_CALM, NEWS_CALM_ENTERED,
            NEWS_CALM_ADVICE_ENTERED,
        )
    elif digest:
        sections += [
            block("## Do this", baseline, True),
            *his(entered_lineup),
            moved(True),
            FRESH_SOLVE_POINTER.format(gw=event.id),
        ]
    else:
        sections += [
            moved(False),
            block(ENTERED_VERDICT, baseline, True),
            *his(entered_lineup),
            block(FRESH_SOLVE, fresh, False),
            *(
                []
                if fresh_lineup is None
                else [
                    phone_lineup(
                        fresh_lineup, players, FRESH_ELEVEN, fresh["chip"] == FREE_HIT,
                        rows=rows, gw=event.id,
                    )
                ]
            ),
            ENTERED_STANDS,
        ]
    return "\n\n".join(sections) + "\n"


def _pointer(gate: "Gate | None") -> str:
    """The loud phone's close: the checklist stands, unless it cannot be
    entered as written."""
    if gate is not None and (gate.afford is not None or gate.blocked):
        return CANNOT_ENTER_POINTER
    return FRESH_SOLVE_POINTER


def _shouts(gate: "Gate | None", changes: dict) -> bool:
    """Whether a reminder shouts: the gate's word, or for a caller from before
    the gate, any change at all."""
    return gate.shout if gate is not None else bool(changes)


def _news_block(gate: "Gate | None", heading: str) -> str | None:
    """The news lines and the re-pick advice under their heading, or None."""
    if gate is None or not (gate.news_lines or gate.advice):
        return None
    lines = [heading, ""]
    lines += [f"- {line}" for line in gate.news_lines]
    lines += [f"- {line}" for line in gate.advice]
    return "\n".join(lines)


def _calm_close(
    gate: "Gate | None",
    players: dict[int, Player],
    heading: str,
    calm: str,
    calm_with_news: str,
    calm_with_advice: str,
) -> list[str]:
    """A calm reminder's ending: the news, if any, then a close that does not
    contradict it — one that asks for the lineup change when a re-pick line
    names one."""
    news = _news_block(gate, heading)
    if news is None:
        return [calm]
    return [news, calm_with_advice if gate.advice else calm_with_news]


def _alarm(
    gate: "Gate | None",
    changes: dict,
    fresh: dict,
    stored: dict,
    players: dict[int, Player],
    clubs: dict[int, str],
    headline: str,
    heading: str,
    *,
    phone: bool = False,
) -> str:
    """The loud block: the headline, why (the size, or moves that no longer
    fit), the news, then what the solver's answer would change.

    With no gate it is the old list of changes under the headline. On the
    phone, a chip change leaves the moves to the saved alert (the size line
    names the chip and the count), and without one only the swaps are listed:
    an armband or a shape the gaffer chose differently is his settled call,
    and on a phone it would read as an instruction.
    """
    if gate is None:
        return _changed(changes, players, clubs, headline=headline)
    parts = [headline]
    if gate.afford is not None:
        parts.append(afford_line(gate, players, clubs))
    elif gate.blocked:
        parts.append(blocked_line(gate, players))
    elif gate.gain is not None:
        parts.append(size_line(gate, fresh, stored))
    news = _news_block(gate, heading)
    if news is not None:
        parts.append(news)
    chip_moved = fresh["chip"] != stored["chip"]
    if not (phone and chip_moved):
        lines = _change_lines(changes, players, clubs, swaps_only=phone)
        if lines:
            parts.append("\n".join([DIFFERS, "", *lines]))
    return "\n\n".join(parts)


def size_line(gate: "Gate", fresh: dict, stored: dict) -> str:
    """How much the solver now prefers its fresh answer, in points over the
    window, and what that answer is in words."""
    count = len(fresh.get("transfers") or [])
    moves = f"{count} transfer{'s' if count != 1 else ''}"
    if fresh["chip"] != stored["chip"] and fresh["chip"] != NO_CHIP:
        what = f"playing the {chip_label(fresh['chip'])} this week ({moves})"
    elif fresh["chip"] != stored["chip"]:
        what = f"keeping the {chip_label(stored['chip'])} for later ({moves})"
    else:
        what = f"its fresh moves ({moves})"
    window = ""
    if gate.events:
        weeks = len(gate.events)
        window = f" over the {weeks} weeks (GW{gate.events[0]}–GW{gate.events[-1]})"
    figure = f"up to +{gate.gain:.1f}" if gate.up_to else f"+{gate.gain:.1f}"
    tail = " (the check on the plan did not finish)" if gate.up_to else ""
    return (
        f"The solver now rates {what} {figure} pts{window} above the plan you"
        f" were given, both on today's numbers{tail}."
    )


def afford_line(gate: "Gate", players: dict[int, Player], clubs: dict[int, str]) -> str:
    """Why the planned moves cannot be entered as written."""
    found = gate.afford
    parts = []
    if found.short:
        rises = ", ".join(
            f"{_who(pid, players)} {price(then)} → {price(now)}" for pid, then, now in gate.rises
        )
        parts.append(
            f"The planned moves no longer fit the budget: {price(found.short)} short"
            f" at today's prices" + (f" ({rises})" if rises else "") + "."
        )
    if found.clubs:
        names = ", ".join(clubs.get(club, f"club {club}") for club in found.clubs)
        parts.append(f"The planned moves now put four men from {names} in the squad; three is the most.")
    return " ".join(parts)


def blocked_line(gate: "Gate", players: dict[int, Player]) -> str:
    """Why a plan whose buy has been flagged cannot be measured."""
    names = _names(gate.blocked, players)
    return (
        f"Planned buy {names} has been flagged since the full report (see below):"
        " the solver no longer considers him, so the plan cannot be re-scored"
        " with him in it. Check him before you buy."
    )


def news_line(item: "NewsItem", players: dict[int, Player]) -> str:
    """``Calvert-Lewin (bench): doubtful 75% → available 100%``, with FPL's
    own words after a dash when it has any."""

    def state(status: str, chance: int | None) -> str:
        words = _status(status)
        return words if chance is None else f"{words} {chance}%"

    line = (
        f"{_who(item.pid, players)}{ROLE_WORDS.get(item.role, '')}:"
        f" {state(item.then_status, item.then_chance)} → {state(item.now_status, item.now_chance)}"
    )
    return f"{line} — {item.news}" if item.news else line


def advice_line(
    pid: int,
    replaced: list[int],
    armbands: tuple[int, int] | None,
    players: dict[int, Player],
    out: bool,
    *,
    vice_only: bool = False,
    chip: str = NO_CHIP,
) -> str:
    """The plan's own re-pick for one doubtful man: who he is benched for, and
    the armbands when his was one. ``vice_only`` is a vice hit with the
    captain kept; on a Triple Captain week a new captain carries the chip."""
    said = []
    if replaced:
        said.append(f"benches him for {_names(replaced, players)}")
    if armbands is not None and vice_only:
        said.append(f"makes {_who(armbands[1], players)} vice-captain")
    elif armbands is not None:
        captains = "puts the Triple Captain on" if chip == TRIPLE_CAPTAIN else "captains"
        said.append(
            f"{captains} {_who(armbands[0], players)} (vice {_who(armbands[1], players)})"
        )
    return (
        f"{_who(pid, players)} {'out' if out else 'doubtful'}: the plan's own re-pick"
        f" {' and '.join(said)}."
    )


def _change_lines(
    changes: dict,
    players: dict[int, Player],
    clubs: dict[int, str],
    *,
    swaps_only: bool = False,
) -> list[str]:
    """The diff's lines, in the order the moves are entered in: arrivals,
    transfers, then the chip, the armbands, the shape and the bench.
    ``swaps_only`` keeps the transfers alone."""
    lines = []
    if not swaps_only:
        for pid, before, after in changes.get("arrivals", []):
            lines.append(
                f"- {_who(pid, players)} (entered this week) is now {_status(after)}"
                f" — {_status(before)} when you entered him"
            )
    for key, label in (
        ("sells_added", "Now selling"),
        ("sells_dropped", "No longer selling"),
        ("buys_added", "Now buying"),
        ("buys_dropped", "No longer buying"),
    ):
        for pid in changes.get(key, []):
            lines.append(f"- {label}: {_tagged(pid, players, clubs)}")
    if swaps_only:
        return lines
    if "chip" in changes:
        before, after = changes["chip"]
        lines.append(f"- Chip changed from {_spoken(before)} to {_spoken(after)}")
    for band in ("captain", "vice"):
        if band in changes:
            before, after = changes[band]
            lines.append(
                f"- {band.title()} moved from {_who(before, players)}"
                f" to {_who(after, players)}"
            )
    if "formation" in changes:
        before, after = changes["formation"]
        lines.append(f"- Formation changed from {before} to {after}")
    if "bench" in changes:
        before, after = changes["bench"]
        lines.append(
            f"- Bench order changed from {_names(before, players)}"
            f" to {_names(after, players)}"
        )
    return lines


def _gaffer_digest(gaffer: "ManagerDecision") -> str:
    """The manager's opening paragraph, and whose decision it is.

    The rationale's convention is three shouted headings, and the first
    paragraph under the first of them is what he did — the part the person
    at the phone acts on. Convention is not contract: a rationale in plain
    prose keeps its first paragraph the same way, and a shouted first line
    is dropped only when it is a heading and not a sentence.
    """
    lines = ["## The Gaffer's view", "", _prose(_opening(gaffer.rationale))]
    lines += ["", f"{searches_line(gaffer.searches)}. {source_line(gaffer.source)}"]
    return "\n".join(lines)


def _opening(rationale: str) -> str:
    """The first paragraph, minus a heading-shaped first line, capped.

    The heading may sit flush against its paragraph or a blank line above
    it — models write both — so the blanks after a dropped heading are
    skipped before the paragraph is collected. And a rationale that is
    nothing *but* a shouted line is prose after all: emptied, it would
    render a view section over nothing, so the original text stands.
    """
    lines = str(rationale).strip().splitlines()
    if lines and lines[0].strip() and lines[0] == lines[0].upper() and "." not in lines[0]:
        rest = lines[1:]
        while rest and not rest[0].strip():
            rest = rest[1:]
        if rest:
            lines = rest
    paragraph = []
    for line in lines:
        if not line.strip():
            break
        paragraph.append(line)
    text = "\n".join(paragraph).strip()
    if len(text) > DIGEST_PROSE_CAP:
        text = text[:DIGEST_PROSE_CAP].rsplit(" ", 1)[0] + " …"
    return text


def _changed(
    changes: dict,
    players: dict[int, Player],
    clubs: dict[int, str],
    headline: str = NEWS_MOVED,
) -> str:
    """The diff under the loud line, as a reminder with no gate prints it:
    :func:`_change_lines` after ``headline``."""
    return "\n".join([headline, "", *_change_lines(changes, players, clubs)])


def _status(code: str) -> str:
    """An FPL status flag in words, or the flag itself if the game invents one."""
    return STATUS_WORDS.get(code, code)


def _names(pids: list[int], players: dict[int, Player]) -> str:
    return ", ".join(_who(pid, players) for pid in pids)


def _actions_block(
    heading: str,
    event: Event,
    actions: dict,
    players: dict[int, Player],
    clubs: dict[int, str],
    selling_prices: dict[int, int] | None = None,
    *,
    entered: bool = False,
    chip_entered: bool = False,
    bench_below: bool = False,
    still: str | None = None,
) -> str:
    """One plan as the ⏰ checklist, under ``heading``.

    The same shape as the full report's "Do this" block, drawn from an
    actions dict instead of a plan: the deadline, the chip if one plays —
    first, in capitals — a swap to a line, the armbands, and — always, where the report only nudges
    when a signing starts — the formation, because a reminder with no team
    sheet under it has nowhere else to say the shape. A stored plan from
    before formations were kept simply drops the line.

    ``entered`` is a week the owner has already entered with "Transfers
    made": nothing is left to make, a recorded chip is already played, and
    the bench he set is shown, because its order is one of the few things
    left to change. ``chip_entered`` is a fresh plan whose chip is the one
    he has already played: it reads as played, never as "PLAY".
    ``bench_below`` says the same text prints this plan's lineup table, so the
    ``Bench:`` line would only repeat it and is left out.
    ``still`` is the line saying what is still to change from the team he last
    entered, under the chip line; None prints nothing.
    """
    top = (
        f"⏰ Deadline {deadline(event)} — GW{event.id}"
        if entered
        else f"⏰ Make these by {deadline(event)} — GW{event.id}"
    )
    lines = [heading, "", top]
    # The chip leads, as it does on the report's checklist (:func:`_chip_order`).
    if actions["chip"] != NO_CHIP:
        lines.append(_chip_order(actions["chip"], entered or chip_entered))
    if still:
        lines.append(still)
    if entered:
        lines.append(ENTERED_ALREADY)
    else:
        if not actions["transfers"]:
            lines.append("No transfers — roll.")
        lines += [
            _swap(out, bought, players, clubs, selling_prices)
            for out, bought in actions["transfers"]
        ]
    lines.append(
        f"CAPTAIN {_who(actions['captain'], players)}"
        f" · VICE {_who(actions['vice'], players)}"
    )
    if actions.get("formation"):
        lines.append(f"Formation: {actions['formation']}")
    if entered and actions.get("bench") and not bench_below:
        lines.append(f"Bench: {_names(actions['bench'], players)}")
    return "\n".join(lines)


def _swap(
    out: int,
    bought: int,
    players: dict[int, Player],
    clubs: dict[int, str],
    selling_prices: dict[int, int] | None = None,
) -> str:
    """``SELL Gale (DEF CRV £4.0m) → BUY Reid (FWD CRV £9.5m)`` — one move,
    sell first, the way the app takes it and the way the report says it. The
    SELL side alone reads the ledger: a sale that raises less than the listed
    price says so inside its tag, and a buy pays the listed price always."""
    return (
        f"SELL {_sale_tag(out, players, clubs, selling_prices)}"
        f" → BUY {_tagged(bought, players, clubs)}"
    )


def _tagged(pid: int, players: dict[int, Player], clubs: dict[int, str]) -> str:
    """:func:`_named`, or the id when this board has never heard of him.

    The report never needs the net — every id it prints came off this run's
    bootstrap — but the reminder prints a plan read back from the diary, and
    an id the API has since retired is not worth losing the alert over.
    """
    if pid in players:
        return _named(pid, players, clubs)
    return f"player {pid}"


def _sale_tag(
    pid: int,
    players: dict[int, Player],
    clubs: dict[int, str],
    selling_prices: dict[int, int] | None,
) -> str:
    """The SELL side's parenthesis: :func:`_tagged`, plus what the sale
    actually raises when that is not the listed price.

    ``SELL Gale (DEF CRV £4.0m, sells £3.6m)`` — the second figure is the one
    the app shows the owner when he confirms, so the checklist and the phone
    agree to the pound. Selling at the listed price is the ordinary case and
    prints nothing extra: a tag that always said "sells" would bury the week
    it mattered. A player the ledger has no price for is a player whose sale
    raises the listed price as far as anyone can say, which is the same
    silence.

    The tag is :func:`_named`'s own, with the sale spliced in before the
    closing paren rather than formatted a second time, so the two lines can
    never drift apart about what a parenthesis holds.
    """
    if pid not in players:
        return f"player {pid}"
    sells = (selling_prices or {}).get(pid)
    if sells is None or sells == players[pid].now_cost:
        return _named(pid, players, clubs)
    named = _named(pid, players, clubs)
    return f"{named[:-1]}, sells {price(sells)})"


def _spoken(chip: str) -> str:
    """A chip as a sentence says it: ``bench boost``, or ``none``."""
    return chip.replace("_", " ")


def _free_hitting(choice: Plan, chip: str, executed: "Executed | None" = None) -> bool:
    """Is this a free-hit week with a temporary team to field?

    Only then does the report field an eleven the standing squad is not: a free
    hit the solver actually planned carries the fifteen it priced. Any other
    chip, or a free hit nobody put a squad behind, leaves the standing team on
    the sheet. A free hit he has entered carries the eleven he entered.
    """
    if chip != FREE_HIT:
        return False
    if executed is not None and executed.chip == FREE_HIT and executed.freehit_xi:
        return True
    return choice.path is not None and bool(choice.path.week1_freehit_xi)


def chip_label(chip: str) -> str:
    """``bench_boost`` as a person reads it: ``Bench Boost``.

    Public because the manager's briefing names the same chips on the same
    paths, and a chip that reads one way in the report and another in the
    briefing is a chip nobody can match between the two documents.
    """
    return chip.replace("_", " ").title()


def chip_banner(chip: str, entered: bool) -> str | None:
    """The heading a chip week opens with, or None on a week with no chip.

    ``## ⚡ BENCH BOOST THIS WEEK — play it in the app before the deadline``.
    One helper for all four documents — report, digest, reminder, withheld
    alert — so a chip week cannot shout on the phone and whisper in the diary.
    The caller decides the chip, by the rule that document already uses for
    its checklist, and the banner only says it: the checklist and the line
    above it can never name two different chips.

    ``entered`` is a chip the owner has already played in the app: the banner
    then says so and stops telling him to play it, which would send him
    looking for a chip he has spent.
    """
    if chip == NO_CHIP:
        return None
    name = chip_label(chip).upper()
    if entered:
        return CHIP_PLAYED_BANNER.format(chip=name)
    if chip == FREE_HIT:
        return FREE_HIT_BANNER
    return CHIP_BANNER.format(chip=name)


def _chip_order(chip: str, entered: bool) -> str:
    """The checklist's chip line: ``PLAY BENCH BOOST``, or that it is played.

    In capitals and first under the ⏰ line, on every checklist that carries
    one. It used to follow the sales, and a chip is the one decision on the
    list that cannot be undone once the deadline passes and is easy to forget
    because nothing in the app prompts for it: the line the eye lands on first
    is the line nobody misses.
    """
    name = chip_label(chip).upper()
    return CHIP_ENTERED.format(chip=name) if entered else f"PLAY {name}"


def entered_moves(executed: "Executed", players: dict[int, Player]) -> str:
    """What the owner entered this gameweek, as one clause.

    ``Grant → Reyes``, ``no transfers``, ``Dodd → Kelly, Grant → Reyes``.
    The pairing is presentational, as it is on the checklist, and is the same
    one (:func:`~aigaffer.report.transfer_card.pair_moves`): like for like by
    position, so a defender is not read as replaced by a midfielder. A wildcard is
    counted rather than listed — fifteen arrows is not a clause — and any
    other chip follows the moves. Shared by the inbox's echo, the reports'
    "working from" line and the briefing, so all three say it one way.
    """
    if executed.chip == WILDCARD:
        count = plural(len(executed.transfers_in), "transfer")
        return f"{chip_label(WILDCARD)} played ({count})"
    pairs = [
        f"{_who(out, players)} → {_who(bought, players)}"
        for out, bought in pair_moves(
            executed.transfers_out,
            executed.transfers_in,
            lambda pid: players[pid].element_type if pid in players else None,
        )
    ]
    moves = ", ".join(pairs) if pairs else "no transfers"
    if executed.chip != NO_CHIP:
        moves += f"; {chip_label(executed.chip)} played"
    return moves


def working_from(executed: "Executed", players: dict[int, Player]) -> str:
    """The "working from" line: the day he recorded it and what he entered."""
    day = datetime.fromisoformat(executed.recorded_at).astimezone(UTC).strftime("%A")
    return WORKING_FROM.format(day=day, moves=entered_moves(executed, players))


def played_chip(
    choice: Plan, gaffer: "ManagerDecision | None", executed: "Executed | None" = None
) -> str:
    """The chip this week actually plays, or ``"none"``.

    One place decides it, so the checklist, the panel and the record cannot come
    to disagree. With a manager it is his: he is the decision, and he may play a
    chip the solver planned, a different one, or none. Without a manager it is
    the solver's own week-1 chip, which the window sets on the recommended
    plan's path — a plan off the single-week solver has no path and plays
    nothing, which is the pre-chip behaviour to the byte. A chip the owner has
    already entered (``executed``) is the week's chip whatever anyone now
    plans: it is played.
    """
    if executed is not None and executed.chip != NO_CHIP:
        return executed.chip
    if gaffer is not None:
        return gaffer.chip
    if choice.path is not None:
        return choice.path.week1_chip
    return NO_CHIP


def net_is_current(
    plan: Plan, chip: str, executed: "Executed | None" = None
) -> bool:
    """Whether ``plan``'s net, path and planned chip weeks were solved with the
    chip this week actually plays (C7).

    A window plan's objective and its later weeks assume its own week-1 chip:
    a free hit counted this week is why no free hit appears later on. Shown
    beside a different chip, they describe a week nobody is playing. A plan
    with no path assumes nothing; a chip the owner has entered was in the
    solve already (the week's lock), so it is current whatever the plan says.
    One predicate, so every gate on a stale plan and the check that reports
    one can never disagree.
    """
    if plan.path is None:
        return True
    if executed is not None and executed.chip != NO_CHIP:
        return True
    return plan.path.week1_chip == chip


def chip_now(plan: Plan) -> str:
    """`` | chip now: Free Hit`` — the chip a plan's net includes this week —
    or nothing. A plan line that shows the later weeks' chips and not this
    one's is how a net with a free hit in it got read as a plain roll."""
    if plan.path is None or plan.path.week1_chip == NO_CHIP:
        return ""
    return f" | chip now: {chip_label(plan.path.week1_chip)}"


def _header(
    mode: str,
    event: Event,
    standing: Standing | None = None,
    free_transfers: int | None = None,
    banner: str | None = None,
) -> str:
    """The title, the deadline, and — given a standing — how the season is
    going, each a paragraph of its own so a markdown reader keeps them apart
    (the reminder alert is saved as one; see the module docstring). The
    standing sits under the deadline rather than in the heading because the
    heading is what the store and the diary are keyed by, and it must not
    change week to week for a reason that is not the week.

    ``banner`` is the chip week's :func:`chip_banner`, and it goes between the
    title and the deadline: the first thing read after which week this is.
    None — every week with no chip — is the header as it always was."""
    lines = [f"# AI Gaffer — GW{event.id} {mode}", ""]
    if banner is not None:
        lines += [banner, ""]
    lines.append(f"Deadline: {deadline(event)}")
    if standing is not None:
        lines += ["", _standing_line(standing, free_transfers)]
    return "\n".join(lines)


def _standing_line(standing: Standing, free_transfers: int | None = None) -> str:
    """How the season is going, in one line a phone shows whole.

    Points, the rank they buy, what the team is worth, what is in the bank,
    and how many free transfers the week has to spend — the five figures a
    manager glances at before reading what to do. The first four are the
    API's own account of the last gameweek played (:class:`Standing`); the
    fifth is ours, replayed from the transfer history. A figure there is no
    value for — a rank the API has not computed yet, a count nobody made —
    is left off rather than printed as nothing.
    """
    parts = []
    if standing.total_points is not None:
        parts.append(f"{standing.total_points} pts")
    if standing.overall_rank is not None:
        parts.append(f"rank {standing.overall_rank:,}")
    parts += [f"value {price(standing.value)}", f"bank {price(standing.bank)}"]
    if free_transfers is not None:
        parts.append(plural(free_transfers, "free transfer"))
    return " · ".join(parts)


def deadline(event: Event) -> str:
    """The deadline in UTC, whatever clock it arrived on."""
    return _utc(event.deadline_time)


def _utc(stamp: datetime) -> str:
    """``stamp`` in UTC, in the deadline's format.

    A naive datetime is read as UTC rather than handed to ``astimezone``,
    which would take it for the runner's local time and quietly move the
    deadline by however many hours that machine happens to be out.
    """
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(UTC).strftime(DEADLINE_FORMAT)


def _drafting(choice: Plan) -> bool:
    """A squad bought from nothing: players in, and none sold.

    The one week a plan buys without selling. Every other week the squad is
    already fifteen and every move is a swap, so a plan that sells nobody is a
    plan drafting from an empty squad — which is the one report with no action
    block, because the whole squad is the action and the recommendation below is
    already the fifteen to buy.
    """
    return bool(choice.transfers_in) and not choice.transfers_out


def _do_this(
    event: Event,
    choice: Plan,
    lineup: Lineup,
    players: dict[int, Player],
    clubs: dict[int, str],
    chip: str,
    free_hit: bool,
    free_transfers: int | None,
    selling_prices: dict[int, int] | None = None,
    chip_entered: bool = False,
    continuity: str | None = None,
    still: str | None = None,
) -> str:
    """The week's moves as a checklist, first and imperative.

    The bot advises and never executes: the moves are made by hand, on a phone,
    against a deadline. So the top of the report is a short list of exactly what
    to do: the deadline, the chip if there is one, the transfers in the order
    the FPL app takes them, the armbands, and a nudge to fix the lineup when a
    signing has to start. The chip leads, in capitals, because it is the line
    a reader skimming the sales once missed (:func:`_chip_order`). Everything below it explains this; this is the part he
    acts on, and it draws from the same decision without adding a fact to it.

    ``chip`` is the chip this week plays, ``"none"`` for most weeks. A free-hit
    week is its own checklist: the chip fields a whole temporary team that
    reverts, so there is no swap on the standing squad to make — the block
    points at the eleven to build and says it is for one week, and ``lineup``
    is already that temporary team rather than the standing one.

    A signing that starts is the one lineup change worth flagging here. FPL
    puts a signing in the slot of the player sold, so one bought for a bench
    player stays on the bench unless the lineup is changed by hand, and the
    owner cannot be assumed to know which slot his sale held. The line names
    the signings who must start and points at the eleven rather than
    repeating it: every text that
    carries this block carries the team sheet below or beside it (the lineup
    table on the phone, the Starting XI in the report), and a team named twice
    reads as two things to check.

    ``chip_entered`` says the chip came from what he entered, and the line says
    so instead of telling him to play it.

    ``still`` is the line saying what is still to change from the team he last
    entered (:mod:`aigaffer.report.still_to_change`), built by the caller.
    None, or a free-hit week, prints nothing, and the checklist is as it was.
    """
    lines = [
        "## Do this",
        "",
        # Before the checklist, so a changed call is read before it is entered.
        *([] if not continuity else [continuity]),
        f"⏰ Make these by {deadline(event)} — GW{event.id}",
    ]
    # The chip is the first line under the deadline, in capitals: see
    # :func:`_chip_order` for why it moved up from under the sales.
    if chip != NO_CHIP:
        lines.append(_chip_order(chip, chip_entered))
    # What is still to change from the team FPL carries over, before the
    # moves, so a roll week never opens on "nothing to do". Not on a free
    # hit, whose own line already says the team is a new one.
    if still and not free_hit:
        lines.append(still)
    if free_hit:
        lines.append(FREE_HIT_LINE)
        lines.append(
            f"CAPTAIN {_who(lineup.captain, players)}"
            f" · VICE {_who(lineup.vice, players)}"
        )
        return "\n".join(lines)

    lines += _moves(choice, players, clubs, free_transfers, selling_prices, chip=chip)
    lines.append(
        f"CAPTAIN {_who(lineup.captain, players)} · VICE {_who(lineup.vice, players)}"
    )
    starting = [pid for pid in choice.transfers_in if pid in lineup.xi]
    if starting:
        verb = "starts" if len(starting) == 1 else "start"
        lines.append(f"Set lineup: {_names(starting, players)} {verb} — see the XI below")
    return "\n".join(lines)


def phone_lineup(
    lineup: Lineup,
    players: dict[int, Player],
    heading: str = PHONE_HEADING,
    free_hit: bool = False,
    notes: dict[int, str] | None = None,
    *,
    rows: Mapping[int, dict] | None = None,
    gw: int | None = None,
) -> str:
    """The eleven and the bench as a table, for every text the phone gets.

    The full report holds the team sheet, but it lives on GitHub; the phone
    had only the checklist, so the owner scrolled back for the eleven and could
    field one that was a day out of date. This is the lineup to field, short
    enough to ride every update text. The first line is the heading and the
    shape; the rest is the fenced :func:`~aigaffer.report.lineup_table.lineup_table`,
    a position at a time in ``lineup.xi`` order with ``C``/``V`` after the
    armbands, then the bench in substitution order. No markdown heading:
    ``send_message`` bolds and escapes the text itself.

    ``rows`` are the run's snapshot-shaped player rows
    (:func:`aigaffer.detailed.snapshot.player_rows`) and ``gw`` the gameweek
    the text is about: with them each row carries that week's fixture and xP.
    Without them, or with no row for anyone in the eleven, it is a table of
    names, so a week with no numbers still gets its team sheet. A man with no
    row prints his name alone.

    ``free_hit`` appends " \u2014 free hit team" to the heading, the phone's
    version of :data:`FREE_HIT_XI` (which reads as a label on the full
    report's heading, not as a title): the team on the sheet is the temporary
    one, not the standing squad. A bench id the board does not know prints as
    ``player {id}``, as everywhere in this module; the eleven's players must
    be on the board, as :func:`formation` needs their positions.

    ``notes`` maps a player id to a short doubt (``75%``, ``60 mins``) printed
    in a last column, eleven or bench: the what-if text uses it to flag a
    newcomer he might field. Omitted, or for an id not in the team, it
    changes nothing.
    """
    by_type: dict[int, list[int]] = defaultdict(list)
    for pid in lineup.xi:
        by_type[players[pid].element_type].append(pid)
    groups = [(tag, by_type[position]) for position, tag in PHONE_ROWS if by_type[position]]
    suffix = PHONE_FREE_HIT if free_hit else ""
    table = lineup_table(
        groups,
        lineup.bench,
        captain=lineup.captain,
        vice=lineup.vice,
        name=lambda pid: _who(pid, players),
        rows=rows,
        gw=gw,
        notes=notes,
    )
    return "\n".join([f"{heading}{suffix} ({formation(lineup, players)})", *table])


def _moves(
    choice: Plan,
    players: dict[int, Player],
    clubs: dict[int, str],
    free_transfers: int | None,
    selling_prices: dict[int, int] | None = None,
    *,
    chip: str = NO_CHIP,
) -> list[str]:
    """The transfers a swap to a line, or the one line that makes none.

    Sell then buy, the way the app takes a transfer, so a line is a move he can
    make without holding two of them in his head. A week that rolls says
    how many free transfers he has now and how many next week holds (see
    :func:`~aigaffer.data.free_transfers.after_roll`), because "bank 2" was read
    as the count after the roll and the next week's number is the one he checks
    it against; a run that was handed
    no count drops it rather than inventing one. The SELL tag carries the
    ledger's selling price when it differs from the listed one — see
    :func:`_sale_tag`.
    """
    if not choice.transfers_in and not choice.transfers_out:
        if free_transfers is None:
            return ["No transfers — roll."]
        after = after_roll(free_transfers, chip)
        if after == free_transfers:
            return [
                f"No transfers — roll ({plural(free_transfers, 'free transfer')};"
                " rolling adds none — the most you can hold)."
                if free_transfers >= MAX_FREE_TRANSFERS
                else f"No transfers — roll ({plural(free_transfers, 'free transfer')};"
                " none added after this chip)."
            ]
        return [
            f"No transfers — roll ({plural(free_transfers, 'free transfer')} now,"
            f" {after} next week)."
        ]
    return [
        f"SELL {_sale_tag(out, players, clubs, selling_prices)}"
        f" → BUY {_named(bought, players, clubs)}"
        for out, bought in pair_moves(
            choice.transfers_out,
            choice.transfers_in,
            lambda pid: players[pid].element_type,
        )
    ]


def _named(pid: int, players: dict[int, Player], clubs: dict[int, str]) -> str:
    """``Gale (DEF CRV £4.0m)`` — the checklist's own parenthesis.

    Spaces, not the commas :func:`_described` uses: on a line read at arm's
    length the position, club and price want to run together as one tag on the
    name rather than read as a list of three things.
    """
    player = players[pid]
    return (
        f"{player.web_name} ({POSITIONS[player.element_type]}"
        f" {clubs[player.team]} {price(player.now_cost)})"
    )


def formation(lineup: Lineup, players: dict[int, Player]) -> str:
    """``3-4-3`` — the shape of the eleven, defenders through forwards.

    Public because the decision record keeps it now: the reminder three hours
    out diffs the fresh solve against the full report's plan, and a shape that
    moved is one of the things it has to be able to say. The orchestrator
    computes it once, off the same lineup the record's armbands come off.
    """
    counts: dict[int, int] = defaultdict(int)
    for pid in lineup.xi:
        counts[players[pid].element_type] += 1
    return "-".join(str(counts[position]) for position in OUTFIELD)


def _recommendation(
    choice: Plan,
    players: dict[int, Player],
    clubs: dict[int, str],
    *,
    cards: CardInputs | None = None,
    chip: str = NO_CHIP,
) -> str:
    """What to do, and what it costs.

    Given ``cards`` the bare Out/In bullets are replaced by one transfer card
    per move (:mod:`aigaffer.report.transfer_card`), which is what the phone
    needs to judge the move without opening the app. The count-and-cost line
    stays above them and is where the bank lives now: once a week, "£x.xm left
    in the bank", rather than repeated on every card. It is only printed when
    the cards cover every move (a bank worked from a partial set of rows would
    be wrong); otherwise the line is the bare count and cost. A Wildcard week
    keeps the bullets, because fifteen cards is a wall, and adds the card
    module's pointer line at the detailed report.
    A Free Hit week arrives with no transfers on ``choice`` (the temporary team
    lives on the path), so it prints "Roll the transfer." and no pointer, by
    design. With no ``cards``, or when the card module has none to give (a
    pair the run holds no rows for), the bullets print exactly as they always
    did.

    An opening draft buys fifteen and sells nobody, and it is the only plan
    that does: every other week swaps like for like. So the sales bullet is
    omitted when there are none rather than printed with nothing after it,
    which is how a report that has lost half its own list reads.
    """
    lines = ["## Recommendation", ""]
    if not choice.transfers_in and not choice.transfers_out:
        lines.append("Roll the transfer.")
        return "\n".join(lines)

    moves = plural(len(choice.transfers_in), "transfer")
    cost = f"-{choice.hits * HIT_POINTS} pts in hits" if choice.hits else "no hit"
    if cards is not None and covers(cards, choice.transfers_out, choice.transfers_in):
        bank = price(bank_left(cards, choice.transfers_out, choice.transfers_in))
        lines += [f"{moves}, {cost}, {bank} left in the bank.", ""]
    else:
        lines += [f"{moves}, {cost}.", ""]
    rendered = (
        []
        if cards is None
        else transfer_cards(cards, choice.transfers_out, choice.transfers_in, chip)
    )
    if rendered and chip != WILDCARD:
        return "\n".join(lines) + "\n" + "\n\n".join(rendered)
    if choice.transfers_out:
        lines.append("- Out: " + _listed(choice.transfers_out, players, clubs))
    lines.append("- In: " + _listed(choice.transfers_in, players, clubs))
    if rendered:
        lines += ["", *rendered]
    return "\n".join(lines)


def _gaffer(gaffer: "ManagerDecision", players: dict[int, Player]) -> str:
    """The manager's week in his own words, and whose week it actually is.

    Five things, in the order they are worth reading: what he decided and why,
    the chip he is spending if he is spending one, the minutes he overruled to
    get there, the minutes he only wrote down, and — last, because it qualifies
    everything above it — how much research it cost and whether the manager
    reached a decision at all. A failed conversation prints this section too: a
    report that quietly reverts to the solver is a report that has told the
    reader something untrue about where its recommendation came from.

    The two minute lists are not one list. An adjustment reaches the numbers
    only through a re-solve, so anything he said after the last one — or never
    re-solved on at all — is a note beside this decision rather than a part of
    it, and printing the two together would credit the recommendation with a
    minutes model it was never costed on.
    """
    lines = ["## The Gaffer's view", "", _prose(gaffer.rationale)]

    if gaffer.chip != NO_CHIP:
        spoken = gaffer.chip.replace("_", " ")
        lines += ["", f"Playing the {spoken}. {_prose(gaffer.chip_justification)}"]

    news = _rule_news(getattr(gaffer, "chip_rule", None), players)
    if news:
        lines += ["", news]

    applied = settled(gaffer.adjustments)
    if applied:
        lines += ["", OVERRULED, ""]
        lines += [
            f"- Set {_who(record['player_id'], players)}"
            f" to {record['expected_minutes']:.0f} mins"
            f" — {_one_line(record['reason'])}"
            for record in applied
        ]

    unspent = noted(gaffer.unapplied, applied)
    if unspent:
        lines += ["", NOT_APPLIED, ""]
        lines += [
            f"- {_who(record['player_id'], players)}"
            f" at {record['expected_minutes']:.0f} mins"
            f" — {_one_line(record['reason'])}"
            for record in unspent
        ]

    lines += ["", f"{searches_line(gaffer.searches)}. {source_line(gaffer.source)}"]
    return "\n".join(lines)


def _rule_news(rule: dict | None, players: dict[int, Player]) -> str:
    """``Free Hit declined on team news: Mbeumo (doubt, 85→45 mins).`` — the
    news that let the gaffer decline a chip the chip rule binds, so the owner
    can check it. Report only, never the phone; empty for anything else, an
    old record included."""
    if not isinstance(rule, dict) or rule.get("status") != "declined_with_news":
        return ""
    items = []
    for item in rule.get("news") or []:
        try:
            moved = f"{float(item['to']):.0f} mins"
            if item.get("from") is not None:
                moved = f"{float(item['from']):.0f}→{moved}"
            items.append(
                f"{_one_line(_who(int(item['player_id']), players))}"
                f" ({_one_line(str(item['category']))}, {moved})"
            )
        except (KeyError, TypeError, ValueError):  # a line, not the report
            continue
    if not items:
        return ""
    return f"{chip_label(str(rule.get('chip')))} declined on team news: {'; '.join(items)}."


def searches_line(count: int) -> str:
    """``1 web search``, ``3 web searches``. The house :func:`plural` adds an
    s and would make it "web searchs"; a noun that pluralizes differently is
    spelled out where it is used rather than taught to the vocabulary."""
    return f"{count} web search" if count == 1 else f"{count} web searches"


def noted(unapplied: list[dict], applied: list[dict]) -> list[dict]:
    """The minutes that changed nothing, one line per player.

    A player who was adjusted, re-solved on, and then adjusted again is not a
    player the solver ignored: his last word is in ``applied`` and the earlier
    one is a superseded line of the record, so he is listed once, above. What
    is left here is the players whose latest number never reached a re-solve at
    all, which is the only thing the heading claims.
    """
    spoken = {record["player_id"] for record in applied}
    return [
        record
        for record in settled(unapplied)
        if record["player_id"] not in spoken
    ]


def settled(adjustments: list[dict]) -> list[dict]:
    """One entry per player: the last thing he said about each of them.

    The manager's record keeps every adjustment he made, in the order he made
    them, superseded ones included — it is the conversation's own history and
    the store keeps it whole. What the projection actually used, though, is
    the last number set for each player, and that is what a report claiming
    "he set Gale to 30 minutes" has to say. Each player keeps the place he
    first appears in, because that is the order he thought about them in.
    """
    settled: dict[int, dict] = {}
    for record in adjustments:
        settled[record["player_id"]] = record
    return list(settled.values())


def _who(pid: int, players: dict[int, Player]) -> str:
    """His name, or his id if this board has never heard of him. Nothing here
    is worth losing a written report over."""
    player = players.get(pid)
    return player.web_name if player is not None else f"player {pid}"


def source_line(source: str) -> str:
    """Whose pick this is, said plainly.

    ``source`` is ``manager`` or ``solver-fallback: <reason>``, and the reason
    is a class name or a phrase of ours — never an exception's own words,
    which can carry a key or a token.
    """
    if source == DECIDED:
        return "Decided by the gaffer."
    reason = source.partition(": ")[2] or source
    return f"The gaffer was unavailable ({reason}); this is the solver's pick."


def _prose(text: str) -> str:
    """A paragraph of his, kept out of the report's own structure.

    The rationale and the argument for a chip are written by a model that has
    just spent the afternoon reading whatever the web served it, and they land
    in a document whose sections are carried by lines beginning with ``##`` —
    a document that is committed to the repo and read on a phone. A forged
    heading here would fool no parser, because nothing parses this; it would
    fool a reader, which is the worse of the two.

    So the hash that would open a section is escaped, and the line reads as the
    sentence it is. Indenting it instead — which is what this did first — is
    not enough: CommonMark allows three spaces before an ATX heading, so a
    pushed-off line is still a heading on GitHub, where the diary is read. A
    backslash is a heading nowhere; on the phone, where nothing is rendered at
    all, it costs one visible character in a line that was trying to lie.

    The line breaks are kept: this is prose, and a paragraph flattened into one
    line is a paragraph nobody finishes.
    """
    return "\n".join(_unheaded(line) for line in str(text).splitlines())


def _unheaded(line: str) -> str:
    """One line of his, made unable to open a section of ours."""
    body = line.lstrip()
    if not body.startswith("#"):
        return line
    return f"{line[: len(line) - len(body)]}\\{body}"


def _one_line(text: str) -> str:
    """Somebody else's sentence, flattened onto the line it was given.

    The reason is the model's own prose and it goes onto a list item. A
    newline in it ends the list; a newline and two hashes start a section that
    the solver never produced, in a document that is committed to the repo and
    sent to a phone.
    """
    return " ".join(str(text).split())


def _team_sheet(
    lineup: Lineup,
    players: dict[int, Player],
    projections: dict[int, PlayerProjection],
    free_hit: bool = False,
) -> str:
    """The eleven a row to a position, then the bench in the order it is read.

    Within a row the best projected total goes first — the same number the
    watchlist ranks on, and near enough to the next gameweek alone that the
    armbands were chosen on. It is a way of laying out an eleven that is
    already picked, not a second opinion about it: the bench keeps the order
    it was given, because that order is a substitution list.

    ``free_hit`` says this eleven is the temporary team a free hit fields, not
    the standing squad, so the heading says which — the standing squad reverts
    and is not the team taken to the deadline this week.
    """
    rows: dict[int, list[str]] = defaultdict(list)
    for pid in _ranked(lineup.xi, players, projections):
        rows[players[pid].element_type].append(_armband(pid, lineup, players))

    label = f" — {FREE_HIT_XI}" if free_hit else ""
    lines = [f"## Starting XI ({formation(lineup, players)}){label}", ""]
    lines += [
        f"- {label}: " + ", ".join(rows[position])
        for position, label in POSITIONS.items()
    ]
    lines.append(
        "- Bench: "
        + ", ".join(
            f"{order}. {players[pid].web_name} ({POSITIONS[players[pid].element_type]})"
            for order, pid in enumerate(lineup.bench, start=1)
        )
    )
    return "\n".join(lines)


def _candidates(
    plans: list[Plan],
    choice: Plan,
    decided: bool = False,
    fell_back: bool = False,
    chip: str | None = None,
    executed: "Executed | None" = None,
    replanned: bool = False,
) -> str:
    """Every plan the solver came back with, in the order it ranked them.

    Exactly one row carries the recommendation, and that has to hold however
    the recommendation was arrived at. In the ordinary run — no manager, or a
    manager who finalized a plan off this board — the choice is one of these
    objects, the row is found by identity, and the section reads as it always
    has.

    ``decided`` says a manager chose. A manager who re-solved on his own
    minutes finalizes a plan object the solver minted after this list was
    drawn up, and its numbers are his: the projections it was costed on are
    the ones he adjusted. That plan is printed first, with its own totals and
    :data:`RESOLVED_PICK`. Matching it to a row by squad, which is what this
    did before, put the recommendation beside the numbers from *before* his
    changes — GW8 printed 258.0 net here while the detailed report said
    256.81 for the same decision. A row with the same fifteen is still shown,
    in its place, marked :data:`BEFORE_HIS_CHANGES`; a re-solve that reached
    a fifteen no row holds leaves every row unmarked, since the pick is now on
    the list either way.

    A board off the window is captioned, because its rows mix two stretches of
    time — see :data:`WINDOW_UNITS`, and :func:`hits_taken` for the one cell
    that carries both. The caption is read off the rows printed, his re-solve
    included, since it is the rows it is explaining: a single-week board
    prints the section exactly as it printed before there was a window at all.

    ``fell_back`` says the window was asked and had nothing to say about the
    plan being recommended — the caller reads it off that plan — and it goes
    under the list.

    ``chip`` is the chip the week plays (:func:`played_chip`) and ``executed``
    what the owner entered. A marked row — the pick, and the same moves before
    his changes — whose net was solved for a different chip this week
    (:func:`net_is_current`) prints that it was not re-planned instead of the
    net: the number describes a week nobody is playing. Every other row keeps
    its net, which its own "chip now" labels. None is the board as it always
    was: the chip is the chosen plan's own, and nothing is stale.

    ``replanned`` says the pick is the plan re-planned for the chip played,
    and the two marks say that rather than "his minutes".
    """
    resolved = decided and not any(plan is choice for plan in plans)
    pick = _pick(plans, choice)
    shown = [choice, *plans] if resolved else plans

    def stale(plan: Plan) -> bool:
        # The chosen plan only: any other row's net is the net of the chip its
        # own "chip now" names, which is what it was solved for.
        return plan is choice and chip is not None and not net_is_current(plan, chip, executed)

    lines = ["## Candidate plans", ""]
    if any(carries_a_path(plan) for plan in shown):
        lines += [WINDOW_UNITS, ""]
    picked, before = (
        (REPLANNED_PICK, AS_FIRST_PLANNED) if replanned else (RESOLVED_PICK, BEFORE_HIS_CHANGES)
    )
    # The week's chip, for the "(not played)" mark — none when the owner has
    # entered one, which every plan on the board was solved under.
    played = None if executed is not None and executed.chip != NO_CHIP else chip
    if resolved:
        lines.append(_candidate(choice, stale(choice), played) + picked)
    for index, plan in enumerate(plans):
        mark = ""
        if index == pick:
            mark = before if resolved else "  <- recommended"
        lines.append(_candidate(plan, stale(plan), played) + mark)
    if fell_back:
        lines += ["", SINGLE_WEEK]
    return "\n".join(lines)


def _replanned(gaffer: "ManagerDecision | None") -> bool:
    """Whether the decision's plan is the one re-planned for the chip played."""
    replan = getattr(gaffer, "replan", None) if gaffer is not None else None
    return bool(replan) and replan.get("status") == "replanned"


def _candidate(plan: Plan, stale: bool = False, played: str | None = None) -> str:
    """One row of the shortlist, unmarked: moves, hits, xP and net, and the
    chip the net includes this week (:func:`chip_now`) when there is one.

    ``stale`` is a chosen row whose net assumed a chip this week that is not
    the one played: it says so in the net's place, naming the chip it was
    built for, and never prints the number. ``played`` is the week's chip:
    a row whose net includes another says "(not played)", so a higher net
    beside the recommendation never reads as a better plan passed over."""
    net = (
        f"net not re-planned (built for {_built_for(plan)} this week)"
        if stale
        else f"{plan.objective:.1f} net"
    )
    return (
        f"- {plural(len(plan.transfers_in), 'transfer')}"
        f" | {hits_taken(plan)}"
        f" | {plan.xp_total:.1f} xP"
        f" | {net}"
        f"{chip_now(plan)}"
        f"{_not_played(plan, played)}"
    )


def _not_played(plan: Plan, played: str | None) -> str:
    if played is None or plan.path is None or plan.path.week1_chip in (NO_CHIP, played):
        return ""
    return " (not played)"


def built_for(chip: str | None) -> str:
    """The chip a window plan was solved for this week, as a phrase: ``a Free
    Hit``, ``no chip``, or ``a chip`` when the record never kept which (a
    snapshot from before ``week1_chip``). What a stale net and road say they
    assumed. Public because the detailed report and the weekplan say it of a
    snapshot's plan in the same words."""
    if chip is None:
        return "a chip"
    return "no chip" if chip == NO_CHIP else f"a {chip_label(chip)}"


def _built_for(plan: Plan) -> str:
    """:func:`built_for` of a plan's own week-1 chip."""
    return built_for(plan.path.week1_chip if plan.path is not None else NO_CHIP)


def _checks(checks: list[str]) -> str:
    """The week's checks as a section, one bullet each, printed as given: the
    caller words them, and each already starts "Check:"."""
    return "\n".join(["## Checks", "", *(f"- {check}" for check in checks)])


def hits_taken(plan: Plan) -> str:
    """``0 hits``, or ``0 hits now, 1 over the window``.

    The hit cell on a plan line, and the one place the two stretches of time a
    window's row is measured over are reconciled. ``xp_total`` and ``objective``
    are the whole window's and the objective has every gameweek's hits taken
    off it; ``hits`` is this gameweek's alone. Printed as one number beside the
    other two, a plan that pays four points in three weeks' time is a row whose
    net is four short of its total for no reason the reader can see — and the
    reader is being asked to make this week's transfer on the strength of it.

    So a path that pays hits puts both numbers on the line and says which week
    each of them belongs to. A path that pays none does not: the two would be
    the same number, and a row that prints it twice reads as a row with
    something to explain. A plan with no path at all is a single gameweek from
    end to end and prints exactly what it always printed.

    Public because the briefing prints the same cell to a different reader, and
    a number that means one thing in the report and another in the briefing is
    worse than a number nobody prints.
    """
    now = plural(plan.hits, "hit")
    if plan.path is None:
        return now
    later = sum(move.hits for move in plan.path.moves)
    return now if not later else f"{now} now, {plan.hits + later} over the window"


def carries_a_path(plan: Plan) -> bool:
    """Whether this plan has gameweeks after this one to speak for it.

    A path with no moves in it is a window that means to do nothing further,
    and everything that reads a path treats it as no path at all: there is no
    road to print, no notation to explain and nothing on the line to caption.
    Public, and one line, so that the two documents cannot come to disagree
    about what counts as a plan off the window.
    """
    return plan.path is not None and bool(plan.path.moves)


def _pick(plans: list[Plan], choice: Plan) -> int | None:
    """Which row holds the recommendation's fifteen, if any of them does.

    Identity first, because in a run with no manager the choice is one of
    these objects and two plans could in principle field the same fifteen by
    different routes. Then the squad, which finds the row a re-solved plan
    shares its moves with — the row :func:`_candidates` marks as the same
    moves before his changes.
    """
    for index, plan in enumerate(plans):
        if plan is choice:
            return index
    squad = sorted(choice.squad)
    for index, plan in enumerate(plans):
        if sorted(plan.squad) == squad:
            return index
    return None


def _road_ahead(
    moves: list["PlannedMove"],
    players: dict[int, Player],
    event: int | None = None,
    chip: str = NO_CHIP,
    stale: str | None = None,
    weeks: list[dict] | None = None,
    fixture: Callable[[int, int], str | None] | None = None,
) -> str:
    """The gameweeks after this one, as the window means to play them.

    A gameweek to a line, and only the gameweeks it means to move in: a plan
    that leaves a week alone has no move in it, which is what makes a path a
    list of intentions rather than a calendar. Each line says who goes, who
    comes, and what the move spends — the free transfers it uses and the hit
    it takes, because a plan that pays four points in three weeks' time is
    making an argument about this week's move that the reader is entitled to
    weigh.

    The section exists when there is a path with moves on it, and it closes
    with :data:`ADVISORY` whenever it shows them. Nothing here is ever entered:
    the week above it is the decision, and this is what the decision is for.

    ``chip`` is the chip this week (``event``) actually plays, and when there
    is one it opens the road — a week with only a chip in it is still a week
    of the road, so the section then appears even with no moves after it.
    ``stale`` is the phrase for the chip the plan was built for this week
    (:func:`_built_for`) when that is not the one played: the later weeks
    were planned around it, so they are not shown, and one sentence says why.

    ``weeks`` is the path's armbands as the record keeps them
    (:func:`~aigaffer.solver.multiweek.armbands_record`). With them the road
    is every later week of the window, moves or none, each with its captain
    and projected points (:func:`armband_tail`); without them — a path read
    before they were kept — it is the move weeks alone, as it always was.
    ``fixture`` gives a player's opponents in a gameweek for the triple-
    captain line, or None.
    """
    lines = ["## The road ahead", ""]
    if chip != NO_CHIP:
        lines.append(f"- GW{event}: {chip_label(chip)} (this week)")
    if (moves or weeks) and stale is not None:
        if chip != NO_CHIP:
            lines.append("")
        lines.append(NOT_REPLANNED.format(built_for=stale))
    elif weeks:
        by_week = {move.event: move for move in moves}
        lines += [
            f"- GW{week['gw']}: " + _week_road(
                by_week.get(week["gw"]), week, players, fixture
            )
            for week in weeks
        ]
        # A move the armbands missed (none should) keeps its old line.
        lines += [
            f"- GW{move.event}: {_planned(move, players)}"
            for move in moves
            if move.event not in {week["gw"] for week in weeks}
        ]
        lines += ["", ADVISORY]
    elif moves:
        lines += [f"- GW{move.event}: {_planned(move, players)}" for move in moves]
        lines += ["", ADVISORY]
    return "\n".join(lines)


def _fixture_of(cards: CardInputs | None) -> Callable[[int, int], str | None] | None:
    """A player's opponents in a gameweek off the card rows (``MUN(h)``), for
    the triple-captain line, or None with no rows; a man with no row has
    none."""
    if cards is None or not cards.rows:
        return None
    rows = cards.rows

    def fixture(pid: int, gw: int) -> str | None:
        row = rows.get(pid)
        games = row["f"].get(gw) if row is not None else None
        return games_text([tuple(game) for game in games]) if games else None

    return fixture


def _week_road(
    move: "PlannedMove | None",
    week: Mapping,
    players: dict[int, Player],
    fixture: Callable[[int, int], str | None] | None,
) -> str:
    """One later week with its armband: the moves (or ``no moves``), then
    :func:`armband_tail`, which carries the week's chip."""
    moved = ""
    if move is not None:
        moved = _planned(replace(move, chip=NO_CHIP), players)
    chip = move.chip if move is not None else NO_CHIP
    captain = week["captain"]
    return f"{moved or NO_MOVES} — " + armband_tail(
        week,
        chip,
        lambda pid: players[pid].web_name if pid in players else f"#{pid}",
        fixture(captain, week["gw"]) if fixture is not None else None,
    )


def armband_tail(
    week: Mapping,
    chip: str,
    name: Callable[[int], str | None],
    fixture: str | None = None,
) -> str:
    """``captain Haaland — ~58 pts``, or on a triple-captain week ``Triple
    Captain on Haaland, MUN(h) — ~72 pts (Salah 0.1 behind)``.

    ``week`` is one entry of :func:`~aigaffer.solver.multiweek.armbands_record`
    — the report rounds the live path through the same function, so both
    worlds read the same hundredths. The man named is the one the week's own
    lineup would captain. On a triple-captain week, if the window priced the
    week on another man, ``(priced on …)`` says who; otherwise a near-level
    vice is said (:func:`near_tie`). Another chip rides in front of the
    captain. The points are the week's projection, chip included.
    """
    def called(pid: int) -> str:
        return name(pid) or f"#{pid}"

    captain = called(week["captain"])
    if chip == TRIPLE_CAPTAIN:
        text = f"Triple Captain on {captain}" + (f", {fixture}" if fixture else "")
    else:
        text = (f"{chip_label(chip)} — " if chip != NO_CHIP else "") + f"captain {captain}"
    text += f" — ~{week['xp']:.0f} pts"
    if chip == TRIPLE_CAPTAIN:
        if week["solver_captain"] != week["captain"]:
            text += f" (priced on {called(week['solver_captain'])})"
        else:
            text += near_tie(called(week["vice"]), week["captain_xp"], week["vice_xp"])
    return text


def near_tie(vice: str, captain_xp: float, vice_xp: float) -> str:
    """`` (Salah 0.1 behind)``, `` (Salah level)``, `` (Salah 0.2 ahead)``, or
    nothing: a captain and vice inside :data:`NEAR_TIE` of each other, on the
    hundredths the record keeps."""
    gap = round(round(captain_xp, 2) - round(vice_xp, 2), 2)
    if abs(gap) >= NEAR_TIE:
        return ""
    if abs(gap) < LEVEL:
        return f" ({vice} level)"
    return f" ({vice} {abs(gap):.1f} {'behind' if gap > 0 else 'ahead'})"


def _planned(move: "PlannedMove", players: dict[int, Player]) -> str:
    """``out Gale (£4.0m), in Dodd (£4.5m) — 1 FT, no hit``, and the chip.

    The sales bullet is omitted when there are none, as the recommendation's
    is: a week the window only buys in is not a week to print an empty list
    for. In practice a squad is fifteen every gameweek and every move is a
    swap, so this is a defence against a solver that changed rather than a
    case anybody has seen.

    A chip the window means to play that gameweek rides on the end — and a
    gameweek that only plays a chip, moving nobody, is the chip alone: a bench
    boost or a wildcard the plan schedules three weeks out is a large part of
    the argument the road ahead is making for the opening move.
    """
    parts = []
    if move.transfers_out:
        parts.append("out " + _priced(move.transfers_out, players))
    if move.transfers_in:
        parts.append("in " + _priced(move.transfers_in, players))
    moved = ", ".join(parts) + f" — {_spent(move)}" if parts else ""
    chip = chip_label(move.chip) if move.chip != NO_CHIP else ""
    if moved and chip:
        return f"{moved} — {chip}"
    return moved or chip


def _spent(move: "PlannedMove") -> str:
    """``1 FT, no hit`` — what a future gameweek's moves cost it.

    The free transfers are the moves the hits did not pay for: the path model
    charges four points for every move beyond the bank, so what is left is
    what the bank covered. Both halves are printed because a reader deciding
    whether to trust a path wants to know whether it is spending points or
    only patience.
    """
    free = max(0, len(move.transfers_in) - move.hits)
    cost = f"-{move.hits * HIT_POINTS} pts in hits" if move.hits else "no hit"
    return f"{plural(free, 'FT')}, {cost}"


def _chip_panel(
    chips: ChipEvs, horizon: int, chip: str = NO_CHIP, wildcard: dict | None = None
) -> str:
    """The chip numbers, signed: a chip can be worth less than nothing.

    Three of the four are next gameweek's: the bench that would have scored,
    the captain counted once more, the eleven a free hit would field instead.
    The wildcard is not — it is the window's own comparison, wildcard now
    against the best plan without it (:func:`wildcard_ev`), because a wildcard
    is bought for the run of fixtures rather than for Saturday — so its row
    says which number it is. Four figures under one heading, one of them
    measuring something else, is how a chip gets played on a comparison nobody
    made. ``wildcard`` is the row's record (``WildcardNow.record()``).

    ``chip`` is the one the plan actually plays this week, if any. Its row is a
    price like the others until the plan plays it, so the panel says below the
    numbers that this one is planned — the reader is being asked to act on it,
    not only to weigh it.
    """
    panel = {
        "Bench boost": chips.bench_boost,
        "Triple captain": chips.triple_captain,
        "Free hit": chips.free_hit,
    }
    lines = ["## Chip EV", "", CHIP_UNITS, ""]
    lines += [f"- {label}: {points:+.1f}" for label, points in panel.items()]
    lines.append(f"- Wildcard: {wildcard_ev(chips.wildcard, wildcard)}")
    if chip != NO_CHIP:
        lines += ["", PLANNED_THIS_WEEK.format(chip=chip_label(chip))]
    return "\n".join(lines)


# Why the wildcard row has no number, in the owner's words, by
# :class:`~aigaffer.solver.plans.WildcardNow` status.
WILDCARD_UNAVAILABLE = {
    "not_held": "not held this gameweek",
    "locked": "this week's moves are already entered — ask the what-if",
    "no_window": "the window planner did not answer",
    "no_answer": "the window found no wildcard plan to compare",
    "unproven": "the solver did not prove it in time",
    "error": "it could not be priced this run",
}
# A figure from a solve that stopped on its time limit, worded as the
# what-if's "Solver unsure" line is: shown, and marked rough.
WILDCARD_ROUGH = " (rough — {which} stopped on the time limit)"
WILDCARD_ROUGH_SIDES = {
    (False, True): "the solve with it",
    (True, False): "the solve without it",
    (False, False): "both solves",
}
WILDCARD_UNAVAILABLE_DEFAULT = "it could not be priced this run"
UNAVAILABLE = "unavailable"
WILDCARD_SPAN = " over GW{first}–{last}"
WILDCARD_AGAINST_LATER = " vs the best plan, which plays it in GW{week}"
WILDCARD_AGAINST_HOLD = " vs the best plan without it"
# A record from before the wildcard was priced off the window: its number is
# one fifteen held all horizon against the plan, which is not like for like.
WILDCARD_OLD_MEASURE = " (older measure: one fifteen held all horizon — not like for like)"


def wildcard_ev(value: float | None, detail: dict | None, places: int = 1) -> str:
    """The wildcard row, in its own units.

    ``value`` is ``chip_evs.wildcard`` and ``detail`` the row's record
    (``WildcardNow.record()``, the decision record's ``wildcard_ev``):
    ``−4.2 over GW14–19 vs the best plan, which plays it in GW15``; the same
    with ``(rough — both solves stopped on the time limit)`` after it when a
    side was not proven; or ``unavailable (not held this gameweek)`` when there
    is no comparison. A record without ``detail`` predates the window basis
    and says so.

    Public because the manager's briefing, the week plan and the detailed
    report print the same row to other readers, and a number that means one
    thing in the report and another elsewhere is worse than a number nobody
    prints.
    """
    if not isinstance(detail, dict):
        if not isinstance(value, (int, float)):
            return UNAVAILABLE
        return f"{value:+.{places}f}{WILDCARD_OLD_MEASURE}"
    if not isinstance(value, (int, float)):
        reason = WILDCARD_UNAVAILABLE.get(detail.get("status"), WILDCARD_UNAVAILABLE_DEFAULT)
        return f"{UNAVAILABLE} ({reason})"
    events = detail.get("events") or []
    span = WILDCARD_SPAN.format(first=events[0], last=events[-1]) if events else ""
    later = detail.get("later_week")
    against = (
        WILDCARD_AGAINST_LATER.format(week=later) if later is not None else WILDCARD_AGAINST_HOLD
    )
    rough = ""
    if detail.get("status") == "unproven":
        sides = (bool(detail.get("on_proven")), bool(detail.get("off_proven")))
        rough = WILDCARD_ROUGH.format(
            which=WILDCARD_ROUGH_SIDES.get(sides, WILDCARD_ROUGH_SIDES[(False, False)])
        )
    return f"{value:+.{places}f}{span}{against}{rough}"


def horizon_of(projections: dict[int, PlayerProjection]) -> int:
    """How many gameweeks the projections cover, for the labels that say so."""
    return max((len(p.per_gw) for p in projections.values()), default=0)


def _watchlist(
    squad: list[int],
    players: dict[int, Player],
    clubs: dict[int, str],
    projections: dict[int, PlayerProjection],
) -> str:
    """The best projections we do not own — the shortlist for next week.

    Ranked and printed on the plain window sum, the number the transfer card
    shows for the same man: the one document would otherwise give a player one
    six-week figure on the card and another a few sections down. The decayed
    total is a solver's weighting, and appears only in the detailed report
    under its own caption. The team sheet's ``_ranked`` is unchanged.
    """
    owned = set(squad)
    field = [pid for pid in players if pid not in owned]

    def window(pid: int) -> float:
        projection = projections.get(pid)
        # Each week to 2dp first, as the card's rows store it, so the same man
        # cannot come out 0.1 apart between the card and this list.
        if projection is None:
            return 0.0
        return sum(round(points, 2) for points in projection.per_gw.values())

    lines = ["## Watchlist", ""]
    lines += [
        f"- {_described(pid, players, clubs)} — {window(pid):.1f} xP"
        for pid in sorted(field, key=lambda pid: (-window(pid), players[pid].web_name))[
            :WATCHLIST_SIZE
        ]
    ]
    return "\n".join(lines)


def _ranked(
    pids: list[int],
    players: dict[int, Player],
    projections: dict[int, PlayerProjection],
) -> list[int]:
    """Best projected first, ties broken by name so the order never wobbles."""
    return sorted(
        pids,
        key=lambda pid: (-projected_points(projections, pid), players[pid].web_name),
    )


def _armband(pid: int, lineup: Lineup, players: dict[int, Player]) -> str:
    marker = {lineup.captain: " (C)", lineup.vice: " (V)"}.get(pid, "")
    return f"{_who(pid, players)}{marker}"


def _listed(pids: list[int], players: dict[int, Player], clubs: dict[int, str]) -> str:
    return ", ".join(_described(pid, players, clubs) for pid in pids)


def _priced(pids: list[int], players: dict[int, Player]) -> str:
    """``Gale (£4.0m), Fenn (£4.5m)`` — a name and a price each.

    What a move three gameweeks out turns on, and no more than that: the
    position and the club are for the week being decided, where the reader is
    weighing one player against another. On a path they would be detail about
    a move that will be planned again before anybody makes it.
    """
    return ", ".join(
        f"{players[pid].web_name} ({price(players[pid].now_cost)})" for pid in pids
    )


def _described(pid: int, players: dict[int, Player], clubs: dict[int, str]) -> str:
    """``Reid (FWD, CRV, £9.5m)`` — who he is, in one parenthesis."""
    player = players[pid]
    position = POSITIONS[player.element_type]
    club = clubs[player.team]
    return f"{player.web_name} ({position}, {club}, {price(player.now_cost)})"


def price(now_cost: int) -> str:
    """Tenths of a million as a manager reads them: 55 is £5.5m."""
    return f"£{now_cost / 10:.1f}m"


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


CALENDAR_UNAVAILABLE = (
    "Chip calendar unavailable this run: chips are held against the"
    " old flat bars, and any chip with no later week is played inside the window."
)


def render_chip_calendar(
    calendar: "ChipCalendar | None",
    event: int,
    planned: dict[str, int] | None = None,
    choice: Plan | None = None,
) -> str | None:
    """The chip calendar as a section: each chip's window, the week it is saved
    for and what it is worth there, and the bar it must clear this gameweek.
    Shared by the gaffer's briefing and the owner's report, so the two read
    the same chips the same way. None when no chip is held, or none is playable
    within the window (an entryless calendar has nothing to say).

    ``planned`` is the week the plan under discussion plays each chip kind (see
    :func:`planned_chips`). "Saved for GW14" is the calendar's benchmark week
    beyond the window, and beside a plan that boosts in GW8 it reads as a
    contradiction, so a chip the plan plays says the week the plan plays it and
    keeps the benchmark as what it is. ``choice`` is the plan, for the fallback
    :func:`planned_week` takes when two sets of a kind are held and the first
    planned week is the other set's. None leaves the text as it always was."""
    if calendar is None or not calendar.entries:
        return None
    lines = ["## Chip calendar", ""]
    if calendar.fell_back:
        return "\n".join(lines + [CALENDAR_UNAVAILABLE])
    for entry in calendar.entries:
        chip = entry.held
        name = f"{chip_label(chip.chip)} (GW{chip.start_event}–{chip.stop_event})"
        bar = entry.bars.get(event)
        when = planned_week(chip, planned or {}, choice)
        if chip.chip == WILDCARD:
            text = (
                f"this week's bar {bar:.1f}, falling to 0 as GW{chip.stop_event} nears"
                if bar is not None
                else f"playable from GW{chip.start_event}"
            )
            if when is not None:
                text = ("played this week" if when == event else f"planned for GW{when}") + (
                    f"; {text}" if bar is not None else ""
                )
        elif when is not None:
            if when == event:
                text = f"played this week (bar {bar:.1f})" if bar is not None else "played this week"
                past = "its best week past the window would have been"
            else:
                there = entry.bars.get(when)
                text = f"planned for GW{when}" + (
                    f" (bar {there:.1f} there)" if there is not None else ""
                )
                past = "its best week past the window is"
            if entry.saved_for is not None:
                text += f"; {past} GW{entry.saved_for} ({entry.value:+.1f})"
        elif entry.saved_for is not None:
            text = f"saved for GW{entry.saved_for}, worth {entry.value:+.1f} there"
            if bar is not None:
                text += f"; this week's bar {bar:.1f}"
        elif bar is not None:
            text = (
                "no later week to save it for — play it inside the window"
                f" (bar {bar:.1f})"
            )
        else:
            text = f"playable from GW{chip.start_event}"
        lines.append(f"- {name}: {text}")
    stop = min(entry.held.stop_event for entry in calendar.entries)
    lines += [
        "",
        f"The first set expires after GW{stop}."
        if stop < 38
        else f"These chips expire after GW{stop}.",
    ]
    return "\n".join(lines)


_ABBREVIATIONS = {TRIPLE_CAPTAIN: "TC", BENCH_BOOST: "BB", FREE_HIT: "FH", WILDCARD: "WC"}
_LINE_ORDER = (TRIPLE_CAPTAIN, BENCH_BOOST, FREE_HIT, WILDCARD)


def planned_chips(choice: Plan, chip: str, event: int) -> dict[str, int]:
    """The gameweek the week's plan plays each chip kind in: ``chip`` (the
    week's own, the gaffer's if he decided) in ``event``, then the first week
    the chosen plan's path plays each other kind. Shared by the chip line and
    the calendar section, so the two never name different weeks."""
    weeks: dict[str, int] = {}
    if chip != NO_CHIP:
        weeks[chip] = event
    for move in choice.path.moves if choice.path is not None else []:
        if move.chip != NO_CHIP and move.chip not in weeks:
            weeks[move.chip] = move.event
    return weeks


def plan_weeks(
    choice: Plan, chip: str, event: int, executed: "Executed | None" = None
) -> tuple[dict[str, int], Plan | None]:
    """:func:`planned_chips` and the plan :func:`planned_week` may fall back
    on — or, for a plan whose path assumed a chip this week does not play
    (:func:`net_is_current`), the played chip alone and no plan at all: the
    later chip weeks of a schedule built around a chip nobody plays are not
    the plan, and naming them is how a chip came to look planned that was not.
    """
    if net_is_current(choice, chip, executed):
        return planned_chips(choice, chip, event), choice
    return ({chip: event} if chip != NO_CHIP else {}), None


def planned_week(
    held: "HeldChip", weeks: dict[str, int], choice: Plan | None
) -> int | None:
    """The week the plan plays this held chip: the week :func:`planned_chips`
    gives its kind if the chip's window allows it, else the first path move of
    that kind it does allow (a second set of the same kind), else None. One
    rule for the chip line and the calendar section, so they never differ."""
    week = weeks.get(held.chip)
    if week is not None and held.allows(week):
        return week
    for move in choice.path.moves if choice is not None and choice.path is not None else []:
        if move.chip == held.chip and held.allows(move.event):
            return move.event
    return None


def _tc_on(
    kind: str, week: int, choice: Plan | None, players: Mapping[int, Player] | None
) -> str:
    """`` Haaland`` after a later triple-captain week on the phone's chip line,
    or nothing: no names asked for, another chip, or no armband read."""
    if kind != TRIPLE_CAPTAIN or players is None or choice is None or choice.path is None:
        return ""
    worn = choice.path.weekly_armband.get(week)
    if worn is None or worn.captain not in players:
        return ""
    return f" {players[worn.captain].web_name}"


def chip_line(
    calendar: "ChipCalendar | None",
    choice: Plan,
    chip: str,
    event: int,
    *,
    executed: "Executed | None" = None,
    players: Mapping[int, Player] | None = None,
) -> str | None:
    """The chip calendar in one line a phone shows whole.

    This gameweek's chip is the one the week actually plays — the gaffer's, if
    he decided — shown as ``now``, so the line never contradicts the checklist
    above it. A chip the chosen plan's path plays later in the window shows
    that week; otherwise the week it is saved for; otherwise a dash. The last
    item names the nearest expiry. None when no chip is held.

    A plan whose path assumed a different chip this week (:func:`plan_weeks`,
    ``executed`` the owner's entered week) lends the line none of its later
    chip weeks: they were planned around a week nobody is playing.

    With ``players``, a triple captain the plan plays in a later week names
    the man the week's lineup would put it on — ``TC GW16 Haaland`` — when
    the path read that week's armband. That is all the phone gets of the
    road's armbands: one name, no points, no other week.
    """
    if calendar is None or not calendar.entries:
        return None
    if calendar.fell_back:
        return "Chips: calendar unavailable"
    weeks, choice = plan_weeks(choice, chip, event, executed)
    entries = sorted(
        calendar.entries,
        key=lambda entry: (entry.held.stop_event, _LINE_ORDER.index(entry.held.chip)),
    )
    parts = []
    for entry in entries:
        held = entry.held
        week = planned_week(held, weeks, choice)
        if held.chip == chip and held.allows(event):
            when = "now"
        elif week is not None:
            when = f"GW{week}" + _tc_on(held.chip, week, choice, players)
        elif entry.saved_for is not None and held.chip != WILDCARD:
            when = f"GW{entry.saved_for}"
        else:
            when = "—"
        parts.append(f"{_ABBREVIATIONS[held.chip]} {when}")
    parts.append(f"expire GW{min(entry.held.stop_event for entry in entries)}")
    return "Chips: " + " · ".join(parts)
