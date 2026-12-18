"""The week's position, written for the manager rather than for the owner.

The report (:mod:`aigaffer.report.render`) is read on a phone by someone who
already knows his own squad. This is read by a model that knows nothing at
all and is about to spend web searches on it, so the two documents pull in
opposite directions: the report leaves out what a manager can supply from
memory, and the briefing spells out everything and repeats itself where
repeating is cheaper than a wrong inference.

Three things follow from that.

* **Every player carries his id.** The agent's only way to name a player back
  to us is ``adjust_players``, which takes an integer, so a line that names a
  player without his id is a line he cannot act on. The one exception proves
  it: the path on the end of a plan line is a list of moves in gameweeks that
  have not happened, and there is nothing on it for him to act on at all.
* **Every plan carries the id it will be finalized by, and the caller sets
  it.** :func:`format_plans` is public and takes ``(id, plan)`` pairs because
  a re-solve mid-conversation produces a fresh shortlist that must be
  presented with *continuing* ids — plan 3 said once must never mean a
  different plan later. Deriving the id from a list position is exactly the
  bug that would cause.
* **Numbers are labelled where they are used.** Two projections appear on
  most lines — next gameweek alone, and the decayed horizon total the solver
  actually maximises — and a model that confuses them will argue for the
  wrong transfer with great confidence.
* **The one number he can change is shown to him.** ``adjust_players`` sets a
  player's expected minutes absolutely, so a briefing that hides what the
  model currently assumes is asking him to overwrite a number he cannot see.
  Pass ``xmins`` and every player he may adjust carries it.

Nothing here decides anything, and nothing here talks to an API. The house
formatting vocabulary — the price, the deadline, the plural — is imported
from the report renderer rather than written twice, so the two documents can
never come to disagree about what £4.0m or a naive deadline means.
"""

import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING

from aigaffer.chips import CHIP_ORDER, FREE_HIT, TRIPLE_CAPTAIN, held_by_rules, held_for
from aigaffer.config import EARLY_SEASON_GWS
from aigaffer.data.free_transfers import MAX_FREE_TRANSFERS, after_roll
from aigaffer.data.models import Event, Player
from aigaffer.data.schedule import games_text, opponents
from aigaffer.data.table import TeamRow, table_lines, table_record
from aigaffer.fielding import fielded_lineup
from aigaffer.model.xp import PlayerProjection, projected_events
from aigaffer.recent import dropped, recent, recent_text
from aigaffer.report.render import (
    NO_CHIP,
    POSITIONS,
    carries_a_path,
    chip_label,
    chip_now,
    deadline,
    hits_taken,
    horizon_of,
    plural,
    price,
    played_chip,
    plan_weeks,
    render_chip_calendar,
    wildcard_ev,
    working_from,
)
from aigaffer.solver.lineup import ChipEvs, Lineup
from aigaffer.solver.optimizer import (
    AVAILABLE,
    BENCH_BUY_CHARGE,
    DEFENDER,
    ENABLER_PRICE,
    FORWARD,
    GOALKEEPER,
    MIDFIELDER,
    Plan,
    projected_points,
    resolve,
)

if TYPE_CHECKING:  # the orchestrator imports the manager, so never the reverse
    from aigaffer.news_ledger import LedgerView
    from aigaffer.orchestrator import PipelineInputs, SolveResult
    from aigaffer.review import LastWeek
    from aigaffer.solver.multiweek import PlannedMove, WeekArmband

# What the API's one-letter status codes mean. Everything but "a" is shouted,
# because a squad list is fifteen lines long and the one that matters is the
# one the model must not skim past.
STATUS_FLAGS = {
    "a": "fit",
    "d": "DOUBTFUL",
    "i": "INJURED",
    "s": "SUSPENDED",
    "u": "UNAVAILABLE",
    "n": "INELIGIBLE",
}
FULLY_FIT = 100

# Twice the report's five: the report is a recommendation and this is research
# material, and the field is what tells the manager whether the solver's
# shortlist was drawn from a sane pool.
WATCHLIST_SIZE = 10

# The research list is thirty names of nothing but names, so it is wrapped
# rather than given thirty lines it would not earn.
RELEVANT_PER_LINE = 6

# The price watch's bar and its ceiling. Fifty thousand net transfers is
# where a price move starts becoming plausible within a day or two; ten
# lines is the most timing information can be worth before it becomes a
# second research list in a cached prompt.
NET_TRANSFERS_NOTEWORTHY = 50_000
PRICE_WATCH_LINES = 10
# FPL's own forecast of tonight's change, at the one level worth repeating:
# "expected". Of the player forecasts made at that level on 31 nights in
# November and December 2026, about nine in ten came true (148 of 164), and
# about one in five at the level below. Nights when a deadline fell before the
# change are left out of the nine in ten: they did worse, and no forecast is
# shown on them.
PRICE_CHANGE_EXPECTED = 5
# Prices change at midnight in the UK, so the next change is never further off
# than the night the clocks go back.
LONGEST_NIGHT = timedelta(hours=25)
FORECAST_NOTE = (
    "FPL's forecasts for tonight have come true about nine times in ten; they"
    " affect when to enter a move already decided, never whether to make it,"
    " and £0.1m is not worth acting before team news you are waiting on."
)

# The cards, loans and set pieces section. Its notes say what each kind of
# fact is *not* a reason for, because a new-looking fact beside a transfer
# worth half a point is exactly what could talk him into or out of it.
SIGNALS_HEADING = "## Cards, loans and set pieces"
SIGNALS_INTRO = (
    "FPL's own notes, as background: nothing here is by itself a reason for a"
    " transfer or a captain."
)
CARDS_NOTE = (
    "Cards: a risk costs him at most the ban on his line, and only if he is"
    " booked again. It is never by itself a reason to sell, avoid or bench him,"
    " or to change captain. The flag alone does not make him unavailable."
)
LOANS_NOTE = (
    "Loans: he cannot play in the gameweek named, and the xP may not allow for"
    " it."
)
SET_PIECES_NOTE = (
    "Set pieces: today's order, already in the xP through his past xG and xA."
    " It does not show whether the order has changed, so do not report a change"
    " from it."
)
SET_PIECES = (
    ("penalties", "penalties_order"),
    ("corners", "corners_and_indirect_freekicks_order"),
    ("direct free kicks", "direct_freekicks_order"),
)
CHOICES = {1: "1st", 2: "2nd"}
# FPL keeps a card risk's two numbers in prose. The prose itself is never
# printed: only these numbers are, and only when they are where they were.
CARD_NOTE = re.compile(
    r"currently has (\d{1,2}) Premier League yellow cards?"
    r" and will face a (\d{1,2})-match suspension"
)
# Five bookings bring a one-match ban only up to this gameweek. What FPL's flag
# does afterwards has not been seen, so from then on only a longer ban is told.
FIVE_BOOKINGS_UNTIL = 19

# Said when a part of the briefing that it can do without could not be written.
LEFT_OUT = "briefing: {part} left out ({reason})"

DATE_FORMAT = "%a %d %b %Y"

PICK_MARKER = "  <- solver pick"

# The news ledger's section and the search budget line. Constants because the
# prompt names the heading and the tests pin the wording.
KNOWN_HEADING = "## What we already know"
# The closing section: what the review of the week before took from it. Framed
# as background so a lesson from one week never outranks this week's facts.
LAST_WEEK_HEADING = "## Last week (GW{gw})"
LAST_WEEK_INTRO = (
    "What the review of GW{gw} took from it — background, not instructions;"
    " this week's facts come first."
)
KNOWN_INTRO = (
    "From earlier runs. Carry each fresh entry whose minutes differ from"
    " xMins into adjust_players as it stands — same category, tier and"
    " quote date, no search. Search only the re-checks."
)
KNOWN_LINE = (
    "- {who}: {category}, {minutes:.0f} mins, tier {tier},"
    " quoted {quoted} ({age} days ago): {state}"
)
KNOWN_FRESH = "fresh"
KNOWN_RECHECK = "re-check — {reason}"
# Beside today's date, because undated club queries brought back earlier
# seasons' press conferences. A briefing line and not a prompt one: the prompt
# is byte-stable and names no year.
SEASON_LINE = (
    "Season: {season} (put today's month and year in every search; without"
    " them, earlier seasons' pages can rank first)"
)
BUDGET_LINE = (
    "Search budget this run: {budget} searches across all turns (the per-turn"
    " allowance refreshing does not reset it) — spend them on the re-check"
    " entries, one search per club."
)

# What a chip he cannot play this gameweek is marked with, and the line that
# says what the mark means: spent, or the next set's. The panel has to
# distinguish "worth nothing" from "not yours to play". Every guard that names
# the mark quotes it from here, so the words he is told to look for are the
# words the panel prints.
NOT_HELD_MARK = " (not held this gameweek)"
NOT_HELD_GUARD = (
    f"A chip marked{NOT_HELD_MARK} is spent or belongs to the next set,"
    " whatever it is priced at above. Finalize with chip 'none' instead."
)

# What the chip panel says under a wildcard row the solver did not prove: the
# figure is shown, marked rough, and he must not argue a chip week out of it.
WILDCARD_ROUGH_GUARD = (
    "The wildcard row is an unproven estimate: a solve behind it stopped on its"
    " time limit, so the number is rough. On its own it is not grounds to"
    " overturn the chip week the plan in hand was built for."
)

# What the chip panel says when the owner has already entered a chip this
# gameweek with "Transfers made": it is played, a gameweek plays one, and the
# only finalize that is not refused is 'none' — the recorded chip stands.
CHIP_ALREADY_PLAYED = (
    "Already played this gameweek: {chip}, entered by the owner with this"
    " week's transfers. A gameweek plays one chip, so every chip above is"
    " marked; finalize with chip 'none' and the recorded {chip} stands."
)

# What the panel is measuring. The wildcard is the window's own comparison and
# the other three are one gameweek's, so the four numbers are not comparable
# and the line above them says so. All four chips are the manager's to finalize —
# the solver plans chip weeks now — and the only chip finalize_decision
# refuses is one the season's history says is already spent, which the guards
# below the panel spell out.
CHIP_UNITS = (
    "Points each chip would add next gameweek — except the wildcard. Its row is"
    " a window number: the best plan that plays the wildcard this week against"
    " the best plan that does not (which may play it later in the window — the"
    " row says which week), both over the whole window as the plans above are"
    " scored: decayed, captain counted, an eleven picked each week, later"
    " transfers, net of hits and of the chip calendar's price of each chip's"
    " week. Positive means the window would rather play it now. 'Rough' marks a"
    " figure a solve did not prove in time; 'unavailable' means there was no"
    " fair comparison to make this run. It is not comparable with the other"
    " three."
)
# What the two totals on a plan line are measured over, said once above the
# list. They are the window's — every gameweek in it, decayed, with the captain
# counted and with every gameweek's hits already taken off — while the
# transfers and the hit count beside them are the coming gameweek's alone. A
# model that reads the four numbers as one arithmetic finds a net that is four
# points short of its own total and argues its way to the wrong transfer.
# Printed only when the board came off the window, like the guard below it.
WINDOW_UNITS = (
    "The xP and the net on every line are the whole window: decayed, with the"
    " captain counted, and every gameweek's hits already taken off. The"
    " transfers and the hit count are this gameweek's unless the line says"
    " otherwise."
)


def _enabler_prices() -> str:
    """``GK/DEF over £4.5m, MID/FWD over £5.0m``, read off ENABLER_PRICE so the
    caption cannot disagree with the rule it explains."""
    names = {GOALKEEPER: "GK", DEFENDER: "DEF", MIDFIELDER: "MID", FORWARD: "FWD"}
    groups: dict[int, list[str]] = {}
    for position, price in ENABLER_PRICE.items():
        groups.setdefault(price, []).append(names[position])
    return ", ".join(
        f"{'/'.join(positions)} over £{price / 10:.1f}m" for price, positions in groups.items()
    )


# What a bench-buy mark on a plan line is, said once above the list and only
# when a plan on the board pays one: the solver has already taken the charge
# out of that plan's net, and he should know that before he argues with it.
BENCH_BUYS = (
    f"A bench buy is a signing above enabler price ({_enabler_prices()}) who sits"
    f" on the bench; each week he sits costs {BENCH_BUY_CHARGE} net,"
    " bench-boost and free-hit weeks excepted, so a plan that buys a man to sit"
    " has already paid for it in its net."
)
# What the keeps-mark on a plan line is, said once above the list, and only
# when some plan on the board carries a credit or pays a cost.
FT_CREDIT = (
    "Net also credits the free transfers a plan carries past the window beyond"
    " the one every plan keeps (worth less the more are banked), and charges"
    " {penalty} a transfer, so a move that buys little waits."
)
# What a path on a plan line is, said once above the list. He is choosing
# between openings on the strength of where they lead, so he has to know that
# the leading is the argument and the opening is the decision — and that asking
# for a re-solve plans the rest of it again with his own minutes in it. Printed
# only when something on the board actually carries a path: a paragraph
# explaining a notation nobody used is a paragraph of noise.
PATH_GUARD = (
    'A "path" is what the solver would go on to do in the gameweeks after this'
    " one if nothing changed — the reason an opening move is worth making."
    " Read it as an argument for the plan, not as a commitment: only the coming"
    " gameweek's transfers are ever entered, and the path is planned again from"
    " scratch every run. resolve re-plans it with your adjustments in it."
)
# A plan's net includes its own chip this week ("chip now" on its line), so a
# chip he declines is not a word in his rationale but a case he must make in
# chip_justification: the plan he finalized was costed on a week he is not
# playing, and it may come back re-solved without the chip for him to finalize.
PLANNED_GUARD = (
    "The solver plans chip weeks now, so all four chips can be finalized: a"
    ' plan whose line says "chip now" was built for playing that chip this'
    " week, and its net includes it; a chip on the path is planned for that"
    " later gameweek. Finalize the chip the plan in hand recommends; a chip"
    f" marked{NOT_HELD_MARK} above is refused whatever you argue. To decline"
    " it, or to play a different one, chip_justification must name the chip"
    " and the team news that makes its week a dud; you may then be shown the"
    " plan re-solved without it and asked to finalize that."
)

# The league table's heading and what it is for. Fixed text: nothing off the
# wire, so nothing in it can forge the document around it.
TABLE_HEADING = "## Table and form"
TABLE_INTRO = (
    "Fixture difficulty in every xP here already comes from the model's fitted"
    " team ratings. The table and form are here to"
    " sanity-check those ratings, not to add to them. There is no lever for"
    " team ratings: adjust_players is for a player's minutes, and the plans"
    " already price every fixture through the ratings."
)

# The longest a name, club or status out of the payload may be before it is
# cut short. Real ones are a dozen characters; the cap is not about tidiness
# but about a single field being unable to swamp the document it sits in.
MAX_FIELD = 60

# Below EARLY_SEASON_GWS finished gameweeks the season is "early". The per-90
# rates the projections rest on are then one or two matches of evidence, and
# even shrunk toward their positional priors (see :mod:`aigaffer.model.xp`)
# they are the shakiest they will be all year. The manager is warned once, and
# told to lean on his own team news rather than the numbers. The threshold
# itself lives in :mod:`aigaffer.config` — the fetch's missing-field tripwire
# reads the same judgement, and must not need this package to do it — and is
# re-exported here because this is where its warning lives.

# The warning itself. A constant with one integer filled in, so the line is
# deterministic and carries nothing off the wire that could forge the document
# around it. Marked plainly as "Early season" so a model skimming the situation
# block cannot mistake it for a per-player fact.
EARLY_SEASON_NOTE = (
    "Early season (only {played} played): the per-90 rates behind these"
    " projections are still stabilising, and are already shrunk toward"
    " positional averages — but they remain unreliable this early, especially"
    " for cheap or unproven players showing elite-looking numbers off one or"
    " two games. Weight your own team-news findings heavily, and be wary of"
    " taking multiple point-hits justified only by projection outliers rather"
    " than by news."
)


@dataclass(frozen=True)
class _Board:
    """The lookups every line needs, carried together rather than threaded.

    ``horizon`` is how many gameweeks the projections cover; it is read off
    them rather than passed in, because the number's only job is to label the
    column it came from. ``xmins`` is None when the caller did not supply the
    minutes, and then the minutes column does not exist at all — not a column
    of blanks, which would be a column of questions nobody asked.
    """

    players: dict[int, Player]
    clubs: dict[int, str]
    projections: dict[int, PlayerProjection]
    horizon: int
    xmins: dict[int, float] | None = None
    # Each club's opponents in each window gameweek, as the schedule lookup
    # returns them (names already made safe). None, or empty, when the fetch
    # carried no fixture list: then the briefing has no fixture segment and
    # no Fixtures section, rather than a table of blanks that would read as
    # "nobody plays" to a model that cannot tell the two apart.
    fixtures: dict[tuple[int, int], list[tuple[str, str]]] | None = None
    window: tuple[int, ...] = ()
    # Each player's last few played matches as (round, minutes), oldest first
    # (:func:`aigaffer.recent.recent`), for the players a history was fetched
    # for. A player with none has no entry, and his lines no segment.
    recent: dict[int, list[tuple[int, int]]] | None = None


def build_briefing(
    inputs: "PipelineInputs",
    solve: "SolveResult",
    projections: dict[int, PlayerProjection],
    free_transfers: int | None,
    today: date | None = None,
    xmins: dict[int, float] | None = None,
    *,
    ledger: "LedgerView | None" = None,
    budget: int | None = None,
    last_week: "LastWeek | None" = None,
    table: list[TeamRow] | None = None,
    earlier: str | None = None,
    now: datetime | None = None,
) -> str:
    """The whole briefing as one plain-text string. Pure, but for a journal
    line when an optional part of it could not be written (:func:`_optional`).

    ``free_transfers`` is an argument rather than read off ``inputs`` so that
    a caller who has already spent a move can say so. ``today`` is an argument
    for the same reason the deadline is printed at all: the manager's job
    includes deciding whether a piece of team news is stale, and he cannot do
    it without knowing what day it is. It defaults to today, which is what
    every real caller means.

    ``xmins`` is the expected minutes the projections were built on — the
    first half of what :func:`aigaffer.orchestrator.build_projections` returns.
    Supplied, it appears against every player the manager may adjust, because
    ``adjust_players`` sets that number absolutely and he cannot sensibly
    overwrite what he was never shown. Omitted, the briefing is byte for byte
    what it was without it.

    ``ledger`` is what earlier runs learned about players (the news ledger,
    already judged fresh or due a re-check). Supplied and non-empty for the
    players this briefing is about, it adds a "What we already know" section
    so the gaffer carries what is fresh and searches only the re-checks.
    ``budget`` is how many searches this run may spend; supplied, one line
    in the situation block says so. Both absent, the briefing is byte for
    byte what it was before the ledger existed.

    ``table`` is the run's league table and form
    (:func:`aigaffer.data.table.league_table`), with the fit's view of each
    club beside it. Supplied, a "Table and form" section follows the fixtures
    it is there to sanity-check; None — nothing played yet, or a table that
    could not be built — and there is no section at all.

    ``earlier`` is the section on the call made earlier this gameweek, written
    already (:func:`aigaffer.continuity.earlier_section`) and placed as it is
    before the candidates it is to be weighed against. None adds nothing.

    ``now`` is the run's clock, which tells a price change still to come from
    one that has just happened. It defaults to the real one, as ``today`` does.

    A draft — a run with no squad — is a different question and says so in
    its title: fifteen players from nothing, no bank to spend, no free
    transfers to weigh and no chips to price.
    """
    board = _Board(
        players=inputs.players,
        clubs={team.id: team.short_name for team in inputs.bootstrap.teams},
        projections=projections,
        horizon=horizon_of(projections),
        xmins=xmins,
        fixtures=_club_fixtures(inputs, projections),
        window=tuple(projected_events(projections)),
        recent={
            pid: matches
            for pid, history in inputs.histories.items()
            if (matches := recent(history))
        },
    )
    # A draft has no squad to list, so it lists the fifteen it just drafted.
    held = solve.choice.squad if inputs.squad is None else inputs.squad.player_ids
    numbered = initial_plan_ids(solve)
    pick = next((pid for pid, plan in numbered if plan is solve.choice), None)
    event = inputs.event.id

    sections = [
        _situation(
            inputs,
            board,
            held,
            free_transfers,
            today or date.today(),
            solve.draft_mode,
            budget,
        ),
        *_fixtures(held, solve, board, event),
        *_table(table, held, solve, board),
        _squad(held, board, event, solve.draft_mode, solve.lineup, pick),
        _team_sheet(solve.lineup, board, event, pick),
        *_free_hit_xi(inputs, numbered, solve.choice, solve.lineup, board, event),
        *_minutes_check(held, solve, board),
        *_optional(
            "cards, loans and set pieces",
            lambda: _signals(inputs, solve, board, event),
            [],
        ),
        *([] if not earlier else [earlier]),
        _candidates(numbered, board, pick),
        *_chips(inputs, solve, board, event),
        _watchlist(held, board, event),
        _relevant(solve, board),
    ]
    # The market on a quiet day — or a payload from before the fields were
    # read — adds nothing, and the briefing stays byte-for-byte what it was.
    forecasts = _optional(
        "price forecasts",
        lambda: _price_forecasts(inputs, solve, now or datetime.now(timezone.utc)),
        {},
    )
    watch = _price_watch(solve, board, forecasts)
    if watch is not None:
        sections.append(watch)
    # What earlier runs found, after the relevant list it is keyed to. None
    # for no ledger or nothing to say, so the briefing is unchanged.
    known = _known(
        ledger,
        sorted({*held, *relevant_players(solve)}),
        board,
        today or date.today(),
    )
    if known is not None:
        sections.append(known)
    # Last, after everything this week knows: background, and read as such.
    if last_week is not None and last_week.lessons:
        sections.append(
            "\n".join(
                [
                    LAST_WEEK_HEADING.format(gw=last_week.gw),
                    LAST_WEEK_INTRO.format(gw=last_week.gw),
                    *(f"- {lesson}" for lesson in last_week.lessons),
                ]
            )
        )
    return "\n\n".join(sections)


def format_plans(
    plans: list[tuple[int, Plan]],
    players: dict[int, Player],
    clubs: dict[int, str],
    projections: dict[int, PlayerProjection],
    recommended: int | None = None,
) -> str:
    """The candidate plans, one line each, numbered by the ids given.

    ``plans`` is ``(id, plan)`` pairs and the ids come from the caller: the
    agent finalizes on one of them, and the manager loop keeps a registry that
    goes on counting across re-solves. Nothing here may infer an id from a
    position in the list. The lines come back in the order given, which is the
    order the solver ranked them.

    ``clubs`` maps team id to short name — ``{t.id: t.short_name for t in
    bootstrap.teams}``. ``recommended`` is the id the solver itself would pick,
    flagged on its line; None flags nothing, which is what a re-solve wants
    when it is presenting alternatives rather than a recommendation.

    Each plan is measured against the one in the same set that moves fewest
    players — the roll, in any ordinary shortlist — because the number that
    decides a transfer is what it gains over doing nothing, and two totals
    that agree to within a point of each other are exactly the subtraction a
    model gets wrong once in a while. The baseline is named on every line
    rather than assumed to be plan 0, so a shortlist that reaches no roll at
    all still reads honestly.

    The hits are the coming gameweek's, and on a plan that pays more of them
    later the cell says so — :func:`~aigaffer.report.render.hits_taken` prints
    both numbers, because the totals beside them are the window's and have
    every gameweek's hits already inside them. The caption above the list
    (:data:`WINDOW_UNITS`) says the same thing once for the whole board.

    A plan off the multi-week planner carries the gameweeks after this one, and
    they ride the end of its line as a compact path. It is not a parameter: a
    plan either was planned over a window or was not, and a caller that had to
    remember to ask for the half of a plan that explains it is a caller that
    will one day forget. Plans without one — every plan off the single-week
    solver, and every plan minted before there was a window at all — print
    exactly what they printed before.
    """
    if not plans:
        return ""

    board = _Board(players, clubs, projections, horizon_of(projections))
    baseline_id, baseline = min(
        plans, key=lambda pair: (len(pair[1].transfers_in), pair[0])
    )

    lines = []
    for plan_id, plan in plans:
        against = (
            "baseline"
            if plan_id == baseline_id
            else f"{plan.objective - baseline.objective:+.1f} net vs plan {baseline_id}"
        )
        lines.append(
            f"plan {plan_id}: {_moves(plan, board)}"
            f" | {plan.xp_total:.1f} xP"
            f" | {hits_taken(plan)}"
            f" | {plan.objective:.1f} net"
            f" | {against}"
            f"{_bench_buys(plan, board)}"
            f"{_ft_kept(plan)}"
            f"{chip_now(plan)}"
            f"{_path(plan, board)}"
            f"{PICK_MARKER if plan_id == recommended else ''}"
        )
    return "\n".join(lines)


def initial_plan_ids(solve: "SolveResult") -> list[tuple[int, Plan]]:
    """The solver's shortlist, numbered from zero in the order it ranked them.

    The one place the opening ids are minted. :func:`build_briefing` presents
    these, the manager loop seeds its registry from them, and a re-solve goes
    on counting from ``len(...)`` — so if this convention lives in two places
    they will eventually disagree, and plan 1 will mean one thing in the
    briefing and another in the registry that validates ``finalize_decision``.
    It is a one-line function precisely so that nobody writes the line twice.
    """
    return list(enumerate(solve.plans))


def relevant_players(solve: "SolveResult") -> list[int]:
    """Everyone any plan holds, buys or sells — the research list, sorted.

    It is the whole of what the manager is asked to look up: about thirty
    players, against a board of six hundred. A player nobody could end up
    owning is a web search spent on nothing, and a transfer candidate from a
    plan the solver ranked third is still a player who might have been ruled
    out an hour ago.
    """
    pool: set[int] = set()
    for plan in solve.plans:
        pool.update(plan.squad, plan.transfers_in, plan.transfers_out)
    return sorted(pool)


def season_of(day: date) -> str:
    """``2025/26`` for any day of that season, which turns over on 1 July."""
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start}/{(start + 1) % 100:02d}"


def _situation(
    inputs: "PipelineInputs",
    board: _Board,
    held: list[int],
    free_transfers: int | None,
    today: date,
    drafting: bool,
    budget: int | None = None,
) -> str:
    """Which gameweek, which deadline, what money, and how to read the columns."""
    event = inputs.event
    draft_label = " (initial squad draft)" if drafting else ""
    value = price(sum(board.players[pid].now_cost for pid in held))

    if inputs.squad is None:
        money = (
            "No squad yet: this is fifteen players from nothing,"
            f" not a transfer decision. Drafted value: {value}"
        )
    else:
        if free_transfers is None:
            moves = "unknown"
        elif free_transfers >= MAX_FREE_TRANSFERS:
            moves = f"{free_transfers} (the most; a roll adds none)"
        else:
            # A chip the owner has already entered this week (a wildcard or
            # free hit) earns no transfer for the next, so a roll adds none.
            chip = inputs.executed.chip if inputs.executed is not None else NO_CHIP
            after = after_roll(free_transfers, chip)
            moves = (
                f"{free_transfers} ({after} next week if this one rolls)"
                if after != free_transfers
                else f"{free_transfers} (none added after this chip)"
            )
        money = (
            f"Bank: {price(inputs.squad.bank)}"
            f" | Free transfers: {moves}"
            f" | Squad value: {value}"
        )

    # The squad above is the one he entered, not the API's: say so, once.
    entered = (
        None
        if inputs.executed is None
        else working_from(inputs.executed, board.players)
    )

    # The minutes clause exists only when the minutes do: a briefing built
    # without them must read exactly as it read before they were an option.
    minutes = (
        ""
        if board.xmins is None
        else (
            ' "xMins" is the expected minutes the projection was built on, and'
            " the one number adjust_players overwrites, for the coming"
            " gameweek;"
        )
    )

    # And the played-minutes clause only when somebody has played minutes.
    played = (
        ' "last 5" is his minutes in his last five matches played, oldest'
        " first, to the gameweek named (fewer if he has played fewer); a blank"
        " gameweek has no entry, so a 0 is a match his club played without"
        " him. xMins is the mean of the matches in last 5 times FPL's chance"
        " of playing (lifted to a floor while he has played fewer than"
        " three), so a 0 there is already in it, not a cut you made;"
        if board.recent
        else ""
    )

    lines = [
        f"# AI Gaffer — manager briefing: GW{event.id}{draft_label}",
        "",
        f"Today: {today.strftime(DATE_FORMAT)}",
        SEASON_LINE.format(season=season_of(event.deadline_time.date())),
        f"Deadline: {deadline(event)}",
        money,
        *([] if entered is None else [entered]),
        *([] if budget is None else [BUDGET_LINE.format(budget=budget)]),
        f"Numbers:{minutes}{played}"
        f' "xP GW{event.id}" is next gameweek alone;'
        f' "xP{board.horizon}" is the decayed {board.horizon}-gameweek'
        " total the solver maximises.",
    ]
    # Only when the season is too young to trust its own rates, and then set off
    # as its own paragraph. Omitted, the block is byte for byte what it was.
    note = _early_season_note(inputs.bootstrap.events)
    if note:
        lines += ["", note]
    return "\n".join(lines)


def _known(
    view: "LedgerView | None",
    pids: list[int],
    board: _Board,
    today: date,
    intro: str = KNOWN_INTRO,
) -> str | None:
    """What earlier runs learned about the players this run is about, or None.

    One line a player, fresh or re-check with the rule that said so — the
    gaffer searches the second kind and carries the first. Omitted when
    there is nothing to say, so a run with an empty ledger reads exactly
    as it did before there was one.

    ``intro`` is what the section tells its reader to do with a fresh entry.
    The weekly gaffer carries entries into ``adjust_players``; the chip
    what-if's gaffer has no such tool, so it passes its own words.
    """
    if view is None:
        return None
    lines = []
    for pid in pids:
        judged = view.entries.get(pid)
        if judged is None or pid not in board.players:
            continue
        entry = judged.entry
        quoted = date.fromisoformat(entry.quote_date)
        lines.append(
            KNOWN_LINE.format(
                who=_described(pid, board),
                category=entry.category,
                minutes=entry.expected_minutes,
                tier=entry.tier,
                quoted=quoted.strftime("%a %d %b"),
                age=(today - quoted).days,
                state=KNOWN_FRESH
                if judged.fresh
                else KNOWN_RECHECK.format(reason=judged.reason),
            )
        )
    if not lines:
        return None
    return "\n".join([KNOWN_HEADING, "", intro, "", *lines])


def _early_season_note(events: list[Event]) -> str:
    """The advisory for a season too young to trust its own rates, or nothing.

    Counts the gameweeks actually finished — never the one ahead — and speaks
    up only below :data:`EARLY_SEASON_GWS` of them. Once the season is old
    enough it returns the empty string, and the briefing is byte for byte what
    it was before this existed.
    """
    played = sum(1 for event in events if event.finished)
    if played >= EARLY_SEASON_GWS:
        return ""
    return EARLY_SEASON_NOTE.format(played=plural(played, "gameweek"))


def _club_fixtures(
    inputs: "PipelineInputs", projections: dict[int, PlayerProjection]
) -> dict[tuple[int, int], list[tuple[str, str]]]:
    """The window's schedule with every club name made safe to print.

    The window is the projections' own, so the fixtures cover exactly the
    gameweeks the numbers do. The names pass through :func:`_safe` like every
    other club name in the briefing: they come off the API and sit on lines the
    manager reads as structure.
    """
    clubs = {team.id: team for team in inputs.bootstrap.teams}
    found = opponents(inputs.fixtures, clubs, set(projected_events(projections)))
    return {
        key: [(_safe(name), where) for name, where in games]
        for key, games in found.items()
    }


def _fixtures(
    held: list[int], solve: "SolveResult", board: _Board, event: int
) -> list[str]:
    """The ``## Fixtures`` section, as a one-item list (or none).

    The playbook asks the gaffer to judge by the fixture, and in the GW9 scout
    run he wrote that Haaland was away at Brighton when Man City were at home:
    the briefing held no fixtures, so he guessed. One line per club, covering
    the whole window, is the cheapest way to hand him the truth: the clubs are
    fewer than the players, and a player's own line carries only the coming
    gameweek. A club with no entry for a gameweek is a blank (``—``).

    Which clubs: every one the briefing mentions a player of
    (:func:`_mentioned`).
    """
    return _fixtures_for(_mentioned(held, solve, board), board)


def _mentioned(held: list[int], solve: "SolveResult", board: _Board) -> set[int]:
    """Every player the briefing names: the squad, the plans' squads and
    transfers, the paths' signings and the watchlist. Their clubs are the
    ones the Fixtures section lists and the table flags."""
    pids = {*held, *relevant_players(solve), *_watchlist_ids(held, board)}
    for plan in solve.plans:
        if plan.path is not None:
            for move in plan.path.moves:
                pids.update(move.transfers_in, move.transfers_out)
    return pids


def _table(
    table: list[TeamRow] | None, held: list[int], solve: "SolveResult", board: _Board
) -> list[str]:
    """The ``## Table and form`` section, as a one-item list (or none).

    The projections price every fixture through the fitted team ratings, and
    a gaffer who could not see the table could neither explain a fixture
    call nor tell when the ratings disagreed with it. The section is for
    that check and nothing more, and says so: there is no lever on a team's
    rating, and ``adjust_players`` moves minutes, not opinions of a club.
    """
    if not table:
        return []
    ours = {
        board.clubs[board.players[pid].team]
        for pid in _mentioned(held, solve, board)
        if pid in board.players and board.players[pid].team in board.clubs
    }
    return ["\n".join([TABLE_HEADING, "", TABLE_INTRO, "", *table_lines(table_record(table), ours)])]


def _fixtures_for(pids: Iterable[int], board: _Board) -> list[str]:
    """The ``## Fixtures`` section for the clubs of ``pids``, or none at all.

    Split from :func:`_fixtures` so the chip what-if's briefing
    (:mod:`aigaffer.manager.chip_opinion`) hands its gaffer the same table for
    the players it is about: a wildcard or a free hit is judged on fixtures
    more than any other call he makes.
    """
    if not board.fixtures or not board.window:
        return []
    clubs = sorted({board.players[pid].team for pid in pids if pid in board.players},
                   key=lambda team: (board.clubs[team], team))
    first, last = board.window[0], board.window[-1]
    lines = [
        f"## Fixtures (GW{first}–GW{last})",
        "",
        "Opponent and venue by gameweek, in order; (h) home, (a) away and in"
        " lower case, + joins a double, — is a blank. Take fixtures from here.",
        "",
    ]
    for team in clubs:
        cells = " ".join(
            games_text(board.fixtures.get((gw, team), [])) for gw in board.window
        )
        lines.append(f"{_safe(board.clubs[team])}: {cells}")
    return ["\n".join(lines)]


def _squad(
    held: list[int],
    board: _Board,
    event: int,
    drafting: bool,
    lineup: Lineup | None = None,
    pick: int | None = None,
) -> str:
    """The fifteen, a line each, by position and then by next gameweek.

    Every player carries a status, "fit" included: a blank would read as "not
    looked up" to a model whose whole job is deciding what still needs looking
    up. The transfer lines in the plans below do the opposite and stay silent
    when there is nothing to report, because there a status is news.

    Each line ends with his place in the Solver XI below — ``XI``,
    ``bench 2``, or out of that plan's team altogether. Without it the
    squad was a list by position, and the gaffer twice told the owner a
    centre-back "on your bench" who was in the eleven he finalized: the
    lineup was nowhere beside the names, so he inferred one. With no
    ``lineup`` — the chip what-if's squad, which has no Solver XI under it —
    the lines are untagged and the section reads as it always did.
    """
    heading = "## Drafted fifteen" if drafting else "## Current squad"
    if lineup is None:
        lines = [heading, ""]
        lines += [
            f"- {_player_line(pid, board, event)}"
            for pid in _by_position(held, board, event)
        ]
        return "\n".join(lines)
    whose = "the recommended plan" if pick is None else f"plan {pick}"
    lines = [
        heading,
        "",
        f"XI / bench on each line is the Solver XI below: {whose}'s lineup on"
        " the model's minutes, before any adjustment of yours.",
        "",
    ]
    lines += [
        f"- {_player_line(pid, board, event)} | {_place(pid, lineup, whose)}"
        for pid in _by_position(held, board, event)
    ]
    return "\n".join(lines)


def _place(pid: int, lineup: Lineup, whose: str) -> str:
    """``XI``, ``bench 2``, or ``out of plan 1's team``."""
    if pid in lineup.xi:
        return "XI"
    if pid in lineup.bench:
        return f"bench {lineup.bench.index(pid) + 1}"
    return f"out of {whose}'s team"


def _minutes_check(held: list[int], solve: "SolveResult", board: _Board) -> list[str]:
    """The players to ask about before anything else: listed fit by FPL, a
    regular until his last match, and 0 minutes in it
    (:func:`aigaffer.recent.dropped`).

    It is the case the five-match mean hides — four full games and a 0 come
    out as 72 minutes, which reads as a small doubt, when the 0 is news that
    a search can explain and a mean cannot. Squad players first, then anyone a
    plan would buy. Empty, and no section, when nobody qualifies.
    """
    if not board.recent:
        return []
    owned = set(held)
    buys = sorted(
        {pid for plan in solve.plans for pid in plan.transfers_in} - owned
    )
    lines = []
    for pid in [*sorted(owned), *buys]:
        matches = board.recent.get(pid)
        player = board.players.get(pid)
        if matches is None or player is None or not dropped(matches, player.status):
            continue
        before = " ".join(str(minutes) for _, minutes in matches[:-1])
        when = "before you start him" if pid in owned else "before any plan buys him"
        lines.append(
            f"- {_described(pid, board)}: FPL lists him fit, but he played 0"
            f" minutes in his last match (GW{matches[-1][0]}) after {before}."
            " Find out why (dropped, rested, a knock, a ban)"
            f" {when}, and say what you found."
        )
    if not lines:
        return []
    return ["\n".join(["## Minutes check", "", *lines])]


def _optional[T](part: str, write: Callable[[], T], without: T) -> T:
    """``write()``, or ``without`` and a journal line when it raises.

    For what is built on FPL's own signals. An exception here would reach the
    orchestrator's net, which answers it by deciding the week without the
    gaffer: far too much to pay for a line about corners.
    """
    try:
        return write()
    except Exception as error:
        print(LEFT_OUT.format(part=part, reason=type(error).__name__))
        return without


def _signals(
    inputs: "PipelineInputs", solve: "SolveResult", board: _Board, event: int
) -> list[str]:
    """FPL's warnings and set-piece order for the players in play, or nothing.

    The research list, and in a Free Hit week the team that takes the field,
    which is in no plan's standing squad. Players with a card or a loan week
    come first: those are what he might act on, and the rest is background.
    """
    pool = set(relevant_players(solve))
    for plan in solve.plans:
        if plan.path is not None:
            pool.update(plan.path.week1_freehit_squad or [])
    if inputs.executed is not None:
        pool.update(inputs.executed.freehit_squad or [])

    flagged, rest = [], []
    cards = loans = pieces = False
    for pid in sorted(pool & board.players.keys()):
        player = board.players[pid]
        card = _card_risks(player, event)
        loan = _loan_weeks(player, board, event)
        taker = _set_pieces(player)
        cards, loans, pieces = cards or bool(card), loans or bool(loan), pieces or bool(taker)
        facts = [*card, *loan, *([", ".join(taker)] if taker else [])]
        if facts:
            line = f"- {_named(pid, board)}: " + "; ".join(facts)
            (flagged if card or loan else rest).append(line)
    if not flagged and not rest:
        return []
    notes = [
        SIGNALS_INTRO,
        *([CARDS_NOTE] if cards else []),
        *([LOANS_NOTE] if loans else []),
        *([SET_PIECES_NOTE] if pieces else []),
    ]
    return ["\n".join([SIGNALS_HEADING, "", *notes, "", *flagged, *rest])]


def _card_risks(player: Player, event: int) -> list[str]:
    """``on 4 yellows, the next brings a 1-match ban``, or nothing."""
    facts = []
    for risk in player.scout_risks:
        if risk.property != "suspension_risk":
            continue
        note = CARD_NOTE.search(risk.notes)
        ban = int(note[2]) if note else None
        if event > FIVE_BOOKINGS_UNTIL and (ban is None or ban <= 1):
            continue
        facts.append(
            "FPL flags a suspension risk, a ban of unstated length"
            if note is None
            else f"on {int(note[1])} yellows, the next brings a {ban}-match ban"
        )
    return facts


def _loan_weeks(player: Player, board: _Board, event: int) -> list[str]:
    """The gameweeks in the window his loan terms keep him out of.

    FPL can take days to mark him ineligible for the coming one, and prices
    him to play until it does, so that line says what to do about it.
    """
    facts = []
    for risk in player.scout_risks:
        if risk.property != "loan_ineligible" or risk.gameweek not in {event, *board.window}:
            continue
        fact = f"cannot play in GW{risk.gameweek} (loan terms)"
        if risk.gameweek == event:
            fact += ": set his minutes to 0 if they are not already"
        facts.append(fact)
    return facts


def _set_pieces(player: Player) -> list[str]:
    """``penalties 1st``, for what he is first or second choice on."""
    return [
        f"{duty} {CHOICES[order]}"
        for duty, field in SET_PIECES
        if (order := getattr(player, field)) in CHOICES
    ]


def _team_sheet(lineup: Lineup, board: _Board, event: int, pick: int | None) -> str:
    """The eleven the solver's own choice would field, and its bench.

    The manager names a captain and a vice, and they have to come from the XI
    of the plan he finalizes — but this is one plan's XI, not every plan's, so
    the section says which plan it belongs to and what happens if he picks a
    different one. Told flatly that the captain must come from the eleven
    below, he would read it as a rule about all of them and name a captain
    the plan he chose does not own.

    It is ranked on next gameweek alone — the week the armband is worn — and
    the bench keeps the order it was given, because that order is a
    substitution list.
    """
    whose = "the recommended plan" if pick is None else f"plan {pick}"
    lines = [
        "## Solver XI",
        "",
        f"If you finalize {whose}, the XI below is the one that applies for"
        f" GW{event}, on the model's minutes. For any other plan the lineup is"
        " re-picked from that plan's squad, and your captain and vice must"
        " belong to it; a re-solve prints the lineup of its own pick."
        f" Who starts and who sits is a GW{event} question: judge it on"
        f" GW{event}'s xP and news alone. The window totals are for transfers.",
        "",
    ]
    return "\n".join([*lines, *_lineup_lines(lineup, board, event)])


def _lineup_lines(lineup: Lineup, board: _Board, event: int) -> list[str]:
    """An eleven by position (ranked on ``event``), its armbands, its bench."""
    rows: dict[int, list[str]] = defaultdict(list)
    for pid in _ranked(lineup.xi, board, event):
        rows[board.players[pid].element_type].append(_named(pid, board))
    return [
        *(
            f"- {label}: " + ", ".join(rows[position])
            for position, label in POSITIONS.items()
        ),
        f"- Captain: {_named(lineup.captain, board)}"
        f" | vice: {_named(lineup.vice, board)}",
        "- Bench: "
        + ", ".join(
            f"{order}. {_named(pid, board)}"
            for order, pid in enumerate(lineup.bench, start=1)
        ),
    ]


def _free_hit_xi(
    inputs: "PipelineInputs",
    numbered: list[tuple[int, Plan]],
    choice: Plan,
    lineup: Lineup,
    board: _Board,
    event: int,
) -> list[str]:
    """The team a free hit this week takes the field with, or nothing.

    Built by :func:`~aigaffer.fielding.fielded_lineup`, the function the run
    fields the week with and the checks read it by, so the eleven, captain
    and vice here are the ones his reasons will be held to. A free hit the
    owner has already entered is his team, whatever the plans say. Otherwise
    each briefed plan that plays a free hit this week gets its team — once
    for plans that share one — because the Solver XI above is the standing
    squad, which does not play that week.
    """
    executed = inputs.executed
    if executed is not None and executed.chip == FREE_HIT and executed.freehit_xi:
        team = fielded_lineup(
            FREE_HIT, choice, lineup, board.players, board.projections, event, executed,
        )
        return ["\n".join([
            f"## Free Hit XI (GW{event})",
            "",
            "You have entered a Free Hit this week: whichever plan you finalize,"
            " this is the team that takes the field, with these armbands.",
            "",
            *_lineup_lines(team, board, event),
        ])]
    teams: dict[tuple[int, ...], list[int]] = {}
    plans: dict[tuple[int, ...], Plan] = {}
    for plan_id, plan in numbered:
        path = plan.path
        if path is None or path.week1_chip != FREE_HIT or not path.week1_freehit_squad:
            continue
        key = tuple(sorted(path.week1_freehit_squad))
        teams.setdefault(key, []).append(plan_id)
        plans.setdefault(key, plan)
    if not teams:
        return []
    lines = [f"## Free Hit XI (GW{event})"]
    for key, ids in teams.items():
        team = fielded_lineup(
            FREE_HIT, plans[key], lineup, board.players, board.projections, event, executed
        )
        who = (
            f"Plan {ids[0]} plays"
            if len(ids) == 1
            else "Plans " + ", ".join(str(i) for i in ids[:-1]) + f" and {ids[-1]} play"
        )
        lines += [
            "",
            f"{who} the Free Hit this week. If you finalize "
            + ("it" if len(ids) == 1 else "one of them")
            + " with the chip, this is the team that takes the field, with these"
            " armbands — not the Solver XI above, which is the standing squad and"
            " plays only if the Free Hit is not played.",
            "",
            *_lineup_lines(team, board, event),
        ]
    return ["\n".join(lines)]


def resolved_lineup(
    lineup: Lineup, players: dict[int, Player], event: int, plan_id: int
) -> str:
    """The eleven and bench a re-solve's pick would field, for the tool result.

    A re-solve used to hand back plans and no lineup, so a gaffer who
    finalized one had never seen its eleven, and wrote "starts on your
    bench" about a player who started. This is the lineup the decision is
    then built with (the agent's ``_lineup``, on his minutes), names made
    safe as everywhere in the briefing.
    """

    def named(pid: int) -> str:
        player = players.get(pid)
        name = _safe(player.web_name) if player is not None else "player"
        return f"{name} (id {pid})"

    return (
        f"If you finalize plan {plan_id}, the GW{event} lineup on your minutes is"
        f" XI: {', '.join(named(pid) for pid in lineup.xi)}."
        " Bench: "
        + ", ".join(f"{order}. {named(pid)}" for order, pid in enumerate(lineup.bench, start=1))
        + ". Your captain and vice must come from this XI; any other plan's"
        " lineup is re-picked from its own squad."
    )


def _carries_ft(plan: Plan) -> bool:
    """Whether ``plan``'s net carries a free-transfer credit or a transfer
    cost — the two things the :data:`FT_CREDIT` caption explains. A plan off
    the one-week model has no path and so neither."""
    return plan.path is not None and (
        plan.path.ft_credit > 0 or plan.path.transfer_cost > 0
    )


def _candidates(plans: list[tuple[int, Plan]], board: _Board, pick: int | None) -> str:
    """The shortlist, numbered, with the boundary the manager may not cross.

    And, when the plans came off the window, what the numbers on each line are
    measured over and what the path on the end of it is. Told nothing, a model
    reading "GW4 +Pike -Byrne" beside a plan it is being asked to commit to
    would reasonably read it as part of the commitment — and reading "0 hits"
    beside a net that four points of them have already come out of would take
    the pair of them for an error.
    """
    lines = [
        "## Candidate plans",
        "",
        "Finalize on one of these ids and no other. Each has already been"
        " checked for budget, club quotas and the hit cap; a squad that is"
        " not on this list is not reachable.",
    ]
    if any(carries_a_path(plan) for _, plan in plans):
        lines += ["", WINDOW_UNITS, "", PATH_GUARD]
    if any(plan.bench_charge > 0 for _, plan in plans):
        lines += ["", BENCH_BUYS]
    if any(_carries_ft(plan) for _, plan in plans):
        lines += ["", FT_CREDIT.format(penalty=resolve(None).ft_use_penalty)]
    lines += [
        "",
        format_plans(plans, board.players, board.clubs, board.projections, pick),
    ]
    return "\n".join(lines)


def _not_held(inputs: "PipelineInputs", event: int) -> set[str]:
    """The chip kinds he cannot play this gameweek — spent, expired, or the
    next set's, held but not yet playable. Read through
    :func:`aigaffer.chips.held_by_rules`, the one helper the orchestrator's
    belt reads too, so the panel marks exactly the chips the belt refuses.
    Neither looks at the chip switch: off, the solver plans no chip, but a
    chip we hold is still his to play."""
    held = held_by_rules(inputs)
    return {chip for chip in CHIP_ORDER if held_for(held, chip, event) is None}


def _chips(
    inputs: "PipelineInputs", solve: "SolveResult", board: _Board, event: int
) -> list[str]:
    """The chip panel, and the chip calendar straight after it when there is
    one: built together, so the calendar follows the numbers it explains
    wherever the panel goes rather than wherever a list index once put it.
    No calendar — none held, chips off, the single-week planner, a draft —
    is the panel alone, and the briefing is what it was without one."""
    panel = _chip_panel(
        solve.chips, solve.draft_mode, _not_held(inputs, event), board.horizon,
        solve.wildcard.record() if solve.wildcard is not None else None,
    )
    executed = inputs.executed
    if executed is not None and executed.chip in CHIP_ORDER:
        panel += "\n\n" + CHIP_ALREADY_PLAYED.format(chip=chip_label(executed.chip))
    # The solver's own choice with no gaffer yet: its chip is the path's own,
    # so the plan is current by construction and this is planned_chips. It
    # goes through plan_weeks all the same, so no calendar anywhere can name
    # the later chip weeks of a plan built around a chip nobody plays.
    weeks, plan = plan_weeks(
        solve.choice, played_chip(solve.choice, None, executed), event, executed
    )
    calendar = render_chip_calendar(solve.calendar, event, weeks, plan)
    return [panel] if calendar is None else [panel, calendar]


def _chip_panel(
    chips: ChipEvs,
    drafting: bool,
    not_held: set[str],
    horizon: int,
    wildcard: dict | None = None,
) -> str:
    """The chip numbers, signed: a chip can be worth less than nothing.

    Three of the four are next gameweek's and the wildcard is the window's own
    comparison (``wildcard`` is its record, :func:`wildcard_ev` its words), so
    it is labelled rather than left to be read as the other three are — the
    manager is asked to argue from these numbers, and an argument from the
    wrong units is one the code cannot catch.

    All four are his to finalize now that the solver plans chip weeks, and
    the panel says so where he looks the numbers up: the guard beneath it
    tells him to play the chip the plan in hand was built for, because a rule
    he meets first as an error is a turn spent learning it.

    A chip not held this gameweek is priced anyway and then marked — except
    the wildcard, whose window comparison needs the chip in hand and so reads
    "unavailable (not held this gameweek)". The number is worth reading — it
    says what this week would have been worth with it — but the chip is not on
    the table, and the manager is told so in
    the one place he looks the chips up. The guardrail line is printed only
    when some chip is actually not held, because a warning about nothing is a
    line of noise in a document that is already long.
    """
    if drafting:
        return (
            "## Chip EV\n\nChips are not priced for a draft:"
            " a chip is played against a squad, and there is not one yet."
        )

    panel = {
        "bench_boost": ("Bench boost", f"{chips.bench_boost:+.1f}"),
        "triple_captain": ("Triple captain", f"{chips.triple_captain:+.1f}"),
        "free_hit": ("Free hit", f"{chips.free_hit:+.1f}"),
        "wildcard": ("Wildcard", wildcard_ev(chips.wildcard, wildcard)),
    }
    lines = ["## Chip EV", "", CHIP_UNITS, ""]
    lines += [
        f"- {label}: {points}{NOT_HELD_MARK if chip in not_held else ''}"
        for chip, (label, points) in panel.items()
    ]
    lines += ["", PLANNED_GUARD]
    if isinstance(wildcard, dict) and wildcard.get("status") == "unproven":
        lines += ["", WILDCARD_ROUGH_GUARD]
    if not_held:
        lines += ["", NOT_HELD_GUARD]
    return "\n".join(lines)


def _watchlist(held: list[int], board: _Board, event: int) -> str:
    """The best projections we do not hold.

    Not a shopping list — the manager may only finalize a plan the solver
    reached — but the answer to "is the shortlist above drawn from a sane
    field", which is a question worth him being able to ask.
    """
    shown = _watchlist_ids(held, board)
    # The count is what was listed, not what was asked for: a briefing that
    # announces ten and prints six has told the reader something untrue about
    # the size of the field, which is the one thing this section is for.
    lines = [
        "## Watchlist",
        "",
        f"The {plural(len(shown), 'best projection')} we do not hold."
        " Context only: a player here is buyable only if a plan above buys him.",
        "",
    ]
    lines += [f"- {_player_line(pid, board, event)}" for pid in shown]
    return "\n".join(lines)


def _watchlist_ids(held: list[int], board: _Board) -> list[int]:
    """The players the watchlist shows, best projection first, ties by name."""
    owned = set(held)
    field = [pid for pid in board.players if pid not in owned]
    ranked = sorted(
        field,
        key=lambda pid: (
            -projected_points(board.projections, pid),
            board.players[pid].web_name,
            pid,
        ),
    )
    return ranked[:WATCHLIST_SIZE]


def _relevant(solve: "SolveResult", board: _Board) -> str:
    """The research list, wrapped: names and ids and nothing else."""
    pids = relevant_players(solve)
    entries = []
    for pid in pids:
        extra = "".join(
            f", {part}" for part in (_minutes(pid, board), _played_text(pid, board)) if part
        )
        entries.append(_named(pid, board, extra=extra))
    lines = [
        "## Relevant players",
        "",
        f"Research these {len(pids)} and nobody else — they are the squad and"
        " every player any plan above would buy or sell. adjust_players takes"
        " the id.",
        "",
    ]
    lines += [
        ", ".join(entries[start : start + RELEVANT_PER_LINE])
        for start in range(0, len(entries), RELEVANT_PER_LINE)
    ]
    return "\n".join(lines)


def _price_forecasts(
    inputs: "PipelineInputs", solve: "SolveResult", now: datetime
) -> dict[int, str]:
    """What FPL expects of tonight's price change, for the moves in hand.

    Only a rise for a player some plan buys and a fall for one some plan
    sells: those say when to enter a move. A fall for a man nobody is selling
    could only suggest selling him. And only a change that comes before the
    deadline, because after it the move is made or it never will be.

    And only one that has not happened yet by the run's clock: for a moment
    after midnight FPL still serves the payload from before it. The dates
    cannot say so, since in summer the change and the evening before it fall
    on one UTC day. A clock with no timezone is UTC, as a naive deadline is.
    """
    when = inputs.bootstrap.next_price_change
    if when is None or when >= inputs.event.deadline_time:
        return {}
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    if not timedelta(0) < when - now <= LONGEST_NIGHT:
        return {}
    when = when.astimezone(timezone.utc)
    bought = {pid for plan in solve.plans for pid in plan.transfers_in}
    sold = {pid for plan in solve.plans for pid in plan.transfers_out}
    told = {}
    for pid in bought | sold:
        for tonight in inputs.players[pid].price_change_projections:
            if tonight.offset != 0:
                continue
            if tonight.likelihood >= PRICE_CHANGE_EXPECTED and pid in bought:
                move = "rise"
            elif tonight.likelihood <= -PRICE_CHANGE_EXPECTED and pid in sold:
                move = "fall"
            else:
                continue
            told[pid] = f"FPL expects a {move} at {when:%H:%M} UTC {when:%a %d %b}"
    return told


def _price_watch(
    solve: "SolveResult", board: _Board, forecasts: dict[int, str]
) -> str | None:
    """The market's movers among the relevant players, or None on a quiet day.

    Timing information, and only that: FPL prices move overnight on these
    volumes, so a buy the plan is already sure of may cost a tenth more at
    the deadline than tonight — worth a sentence in the rationale. It is
    never an argument for a transfer, and the preamble says so in the
    manager's hearing. Capped and thresholded because the briefing is a
    cached prompt and a quiet market should cost it nothing: a payload
    from before the fields were read produces no section at all.

    ``forecasts`` are FPL's own for tonight (:func:`_price_forecasts`). They
    earn a row whatever the volumes and come first, ahead of the cap.
    """
    rows = []
    for pid in relevant_players(solve):
        player = board.players[pid]
        net = player.transfers_in_event - player.transfers_out_event
        if (
            abs(net) < NET_TRANSFERS_NOTEWORTHY
            and player.cost_change_event == 0
            and pid not in forecasts
        ):
            continue
        rows.append((abs(net), net, pid, player.cost_change_event))
    if not rows:
        return None
    rows.sort(key=lambda row: (row[2] not in forecasts, -row[0], row[2]))
    lines = [
        "## Price watch",
        "",
        "The market, for timing only — prices move nightly on volumes like"
        " these, so a buy the plan is already sure of may be cheaper tonight"
        " than at the deadline. Never a reason to make a transfer.",
        *([FORECAST_NOTE] if forecasts else []),
        "",
    ]
    for _, net, pid, moved in rows[:PRICE_WATCH_LINES]:
        direction = "in" if net >= 0 else "out"
        line = f"- {_named(pid, board)}: net {abs(net):,} transfers {direction}"
        if moved:
            verb = "rose" if moved > 0 else "fell"
            line += f"; {verb} £{abs(moved) / 10:.1f}m this gameweek"
        if pid in forecasts:
            line += f"; {forecasts[pid]}"
        lines.append(line)
    return "\n".join(lines)


def _player_line(pid: int, board: _Board, event: int) -> str:
    """``Alvez (id 1, GKP, ASH, £5.5m) | v BHA(h) | xMins 89 | 4.0 xP GW2 | 20.0 xP6 | fit``.

    The coming fixture follows who he is, and the minutes follow the fixture:
    read left to right, the line says who, against whom, for how long, to what
    end, and whether any of it is in doubt. The fixture is the coming
    gameweek's alone (``v CRV(h)+crv(a)`` for a double, ``v —`` for a blank);
    the club table in the Fixtures section carries the rest of the window.
    Without a fixture list the segment is absent.
    """
    minutes = _minutes(pid, board)
    played = _played_text(pid, board)
    return (
        f"{_described(pid, board)}"
        f"{_coming(pid, board, event)}"
        f"{f' | {minutes}' if minutes else ''}"
        f"{f' | {played}' if played else ''}"
        f" | {_next_gw(pid, board, event):.1f} xP GW{event}"
        f" | {projected_points(board.projections, pid):.1f} xP{board.horizon}"
        f" | {_flag(board.players[pid])}"
    )


def _coming(pid: int, board: _Board, event: int) -> str:
    """`` | v BHA(h)``: his club's fixture in the coming gameweek, or nothing
    when the board has no fixture list."""
    if not board.fixtures:
        return ""
    games = board.fixtures.get((event, board.players[pid].team), [])
    return f" | v {games_text(games)}"


def _moves(plan: Plan, board: _Board) -> str:
    """What the plan does, in the fewest words that name every player involved.

    A plan that sells nobody and buys a full squad is a draft rather than a
    transfer — there is no fifteen to move from — and printing fifteen
    signings on one line would say nothing the drafted-fifteen section above
    has not already said better.
    """
    if not plan.transfers_in and not plan.transfers_out:
        return "roll — no transfers"
    if not plan.transfers_out:
        return f"draft — buys all {len(plan.transfers_in)} places"
    return (
        "out " + _listed(plan.transfers_out, board)
        + "; in " + _listed(plan.transfers_in, board)
    )


def _path(plan: Plan, board: _Board) -> str:
    """``| path: GW3 +Quinn -Fenn, GW4 +Pike -Byrne (1 hit)``, or nothing.

    Compact, and deliberately thinner than the transfer lists in front of it.
    Those are this week's decision and every player in them is one he may be
    about to research; a path is an argument for that decision, and thirty
    characters a player over four gameweeks would bury the numbers the choice
    is actually made on.

    No ids, for the same reason: the tools take an id in order to change what
    the *coming* gameweek assumes, and there is nothing on a path for him to
    act on. A gameweek the plan means to leave alone is not listed at all,
    which is what makes this a list of intentions.
    """
    if plan.path is None or not plan.path.moves:
        return ""
    worn = plan.path.weekly_armband
    return " | path: " + ", ".join(
        _planned(move, board, worn.get(move.event)) for move in plan.path.moves
    )


def _bench_buys(plan: Plan, board: _Board) -> str:
    """`` | bench buys: Raya 5 wks benched (-2.3)``, or nothing.

    The signings this plan's window sits, the weeks it sits them, and what
    that cost its net — said on the line, because a plan that buys a man for
    the bench is the plan a manager should look at twice.
    """
    if plan.path is None or not plan.path.benched_buys:
        return ""
    sat = ", ".join(
        f"{_safe(board.players[pid].web_name)} {plural(weeks, 'wk')}"
        for pid, weeks in sorted(plan.path.benched_buys.items())
    )
    return f" | bench buys: {sat} benched (-{plan.bench_charge:.1f})"


def _ft_kept(plan: Plan) -> str:
    """`` | keeps 3 FTs (+2.6)``, or nothing.

    The free transfers this plan carries past the window and the credit that
    put in its net — on the line, because a plan that banks transfers is
    leaving moves undone on purpose and he should see that it did.
    """
    if plan.path is None or plan.path.ft_credit <= 0:
        return ""
    return f" | keeps {plan.path.ft_kept} FTs (+{plan.path.ft_credit:.1f})"


def _planned(
    move: "PlannedMove", board: _Board, worn: "WeekArmband | None" = None
) -> str:
    """One future gameweek: who comes in, who goes, what it costs, and the chip.

    The hit rides on the line when there is one and stays off it when there is
    not. A plan whose line says "0 hits" and whose path pays four points in
    three weeks' time is a plan he should be able to see paying them. A chip the
    window means to play that week rides on it too — the whole point of showing
    the path is the argument it makes for the opening, and a planned wildcard or
    free hit three gameweeks out is a large part of that argument.

    A triple captain names its man when the path read that week's armband
    (``worn``): the one the week's lineup would captain, and the man the
    window priced the week on when that is someone else — so his reasons
    can name the right one. Other weeks' armbands stay off the line.
    """
    names = [f"+{_safe(board.players[pid].web_name)}" for pid in move.transfers_in]
    names += [f"-{_safe(board.players[pid].web_name)}" for pid in move.transfers_out]
    taken = f" ({plural(move.hits, 'hit')})" if move.hits else ""
    label = chip_label(move.chip)
    if move.chip == TRIPLE_CAPTAIN and worn is not None:
        label += f" on {_web_name(worn.captain, board)}"
        if worn.solver_captain != worn.captain:
            label += f" (priced on {_web_name(worn.solver_captain, board)})"
    chip = f" [{label}]" if move.chip != NO_CHIP else ""
    return f"GW{move.event} " + " ".join(names) + taken + chip


def _web_name(pid: int, board: _Board) -> str:
    player = board.players.get(pid)
    return _safe(player.web_name) if player is not None else f"player {pid}"


def _listed(pids: list[int], board: _Board) -> str:
    return ", ".join(_priced(pid, board) for pid in pids)


def _priced(pid: int, board: _Board) -> str:
    """``Reid (id 18, FWD, CRV, £9.5m, 39.0 xP6)`` — the descriptor and what he
    is worth, plus a flag if the API doubts him. The flag is silent when there
    is nothing to say: on a transfer line, unlike a squad line, a status is
    news or it is noise."""
    player = board.players[pid]
    worth = f"{projected_points(board.projections, pid):.1f} xP{board.horizon}"
    flag = _flag(player)
    concern = "" if flag == STATUS_FLAGS[AVAILABLE] else f", {flag}"
    return _described(pid, board, extra=f", {worth}{concern}")


def _described(pid: int, board: _Board, extra: str = "") -> str:
    """``Alvez (id 1, GKP, ASH, £5.5m)`` — who he is, in one parenthesis.

    The report's own descriptor with the id in front of it, because the id is
    how the manager names him back to us. ``extra`` adds fields inside the
    same parenthesis rather than a second one.
    """
    player = board.players[pid]
    position = POSITIONS[player.element_type]
    club = _safe(board.clubs[player.team])
    cost = price(player.now_cost)
    name = _safe(player.web_name)
    return f"{name} (id {pid}, {position}, {club}, {cost}{extra})"


def _named(pid: int, board: _Board, extra: str = "") -> str:
    """``Alvez (id 1)`` — where the line has already said the rest."""
    return f"{_safe(board.players[pid].web_name)} (id {pid}{extra})"


def _safe(text: str) -> str:
    """One line's worth of somebody else's string.

    Names, club abbreviations and status codes arrive from a public API and go
    straight into a document whose structure is carried by its line breaks:
    ``##`` opens a section, ``plan 3:`` opens a plan. A ``web_name`` holding a
    newline and a heading is therefore a name that can forge a section the
    solver never produced, or a plan worth nine hundred points that cannot be
    finalized because it does not exist — and the reader is a model that has
    been told to trust this document about what is reachable.

    So every such field is flattened to a single line before it is
    interpolated — ``str.split`` with no argument breaks on every kind of
    whitespace Python knows, the line and paragraph separators included — and
    capped, because a field cannot be allowed to bury the rest of the page
    either.

    The pipe goes with them. It is the column separator on every line in this
    document, so a name holding one forges columns rather than sections — a
    weaker lie, still a lie, and no player is legitimately called it. A slash
    stands in, which reads as somebody's punctuation rather than as ours.

    Structure comes from this module and from nowhere else.
    """
    return " ".join(text.replace("|", "/").split())[:MAX_FIELD]


def _minutes(pid: int, board: _Board) -> str:
    """``xMins 89`` — what the model expects of him, or nothing to say at all.

    Rounded to the minute: the column exists to be argued with, and nobody
    argues in tenths. A player the fetch never asked for a history has no
    entry and reads as zero, which is not a gap in the briefing but exactly
    what the projection did with him — and therefore the number most worth a
    search.
    """
    if board.xmins is None:
        return ""
    return f"xMins {round(board.xmins.get(pid, 0.0))}"


def _played_text(pid: int, board: _Board) -> str:
    """``last 5: 90 90 90 90 0 (to GW13)``: what he actually played, or
    nothing for a player with no played history on the board."""
    matches = (board.recent or {}).get(pid)
    return f"last {len(matches)}: {recent_text(matches)}" if matches else ""


def _flag(player: Player) -> str:
    """What the API says about his availability, in a word.

    A chance of playing is printed whenever it is short of certain, whatever
    the status letter says: the two fields disagree often enough on a
    Friday afternoon that reporting both is the only honest thing to do.
    """
    label = STATUS_FLAGS.get(player.status, _safe(player.status).upper())
    chance = player.chance_of_playing_next_round
    if chance is None or chance >= FULLY_FIT:
        return label
    return f"{label} ({chance}% chance)"


def _by_position(pids: list[int], board: _Board, event: int) -> list[int]:
    """Keepers, defenders, midfielders, forwards; best next gameweek first."""
    return sorted(
        pids,
        key=lambda pid: (
            board.players[pid].element_type,
            -_next_gw(pid, board, event),
            board.players[pid].web_name,
            pid,
        ),
    )


def _ranked(pids: list[int], board: _Board, event: int) -> list[int]:
    """Best next gameweek first, ties broken so the order never wobbles."""
    return sorted(
        pids,
        key=lambda pid: (
            -_next_gw(pid, board, event),
            board.players[pid].web_name,
            pid,
        ),
    )


def _next_gw(pid: int, board: _Board, event: int) -> float:
    """His projection for the gameweek in hand; a player without one is worth
    nothing, not a guess."""
    projection = board.projections.get(pid)
    return projection.per_gw.get(event, 0.0) if projection else 0.0
