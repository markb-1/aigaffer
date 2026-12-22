"""The week's run, from the API to the phone.

Every module in the project answers one question; this is the one that asks
them, in order, and writes down what came back. There is no cleverness here
by design — the decisions are all made elsewhere — but there are three
judgements it has to make on its own:

* **When to run.** A report is only worth reading at three moments: two days
  out, when there is still time to plan; eighteen hours out, when the Friday
  press conferences and the flags that follow them are in and there is still
  an evening and a morning to act; and three hours out, when the
  team news is in and the only question left is whether yesterday's plan
  survived it — which is the reminder, a short alert and not a report.
  :func:`decide_mode` turns the hours to the deadline into one of those or
  into nothing at all, so the cron job can fire as often as it likes and
  stand down quietly most of the time. A fourth moment hangs off the other
  end of the week: the evening after the round just played, when the
  results are in and the plans are freshest — the early scout, the same
  report as the scout, anchored on the round's last kickoff rather than the
  deadline ahead, and given way to the scout when the two would meet.
* **Whose history to fetch.** A season of history is one request per player,
  and six hundred requests is not a polite thing to do to a public API on
  every scheduled run. Only the squad and the players who could plausibly
  replace someone in it are asked for.
* **What to do when there is no squad.** Before the first deadline of a
  season there are no picks to fetch, and a manager who has just joined 404s
  on a gameweek he did not play. Either way the run degrades to drafting a
  fifteen from nothing, which is the same question with an empty squad and a
  full budget.

Nothing here raises on a failed Telegram send: by then the report is on disk
and in the store, and a message that did not arrive is not a reason to lose
it.

The run itself is three stages with a seam between them:
:func:`fetch_inputs`, which is where every request to the API happens;
:func:`build_projections`, which turns the histories it came back with into
expected minutes and expected points; and :func:`solve`, which turns those
into a shortlist, a recommendation and an eleven. The stages after the fetch
are pure functions of a :class:`PipelineInputs`, so they can be run again —
over the same fetch, with a different opinion about who is playing and for
how long — without asking the API anything twice. That is what the
``minute_overrides`` argument is for, and it is the hinge a manager reading
the team news hangs off.

A fourth stage hangs off it: :func:`_consult`, which puts the solved week to
the manager (:mod:`aigaffer.manager`) and takes back the week to actually
enter. It is optional in the strongest sense — no key, the kill switch, a
draft, a rate limit, a refusal, a conversation that reaches no decision, or a
chip we do not hold for the gameweek all end with the solver's own
recommendation and a line in the report saying so. The rule that makes the
rest of this module readable is that the decision it comes back with, whoever
made it, is the one that goes into the report, the store and the phone. There
is never a second opinion further down.

One judgement sits on top of that rule. A manager who was asked and did not
decide is a week the solver decided under his name, and while the window has
time left that week is not written down: :func:`run_pipeline` withholds it —
no diary, no run row, no phone digest — tells the phone once why, and leaves
the next tick to ask him again. Only at the floor (:data:`RETRY_FLOORS`), at
the retry limit, or on a run a person forced does the labelled week go out
and count, so that a week is never left without a report.

One more input can sit beside the fetch: what the owner told the inbox he
entered (:mod:`aigaffer.executed`). It is laid over the fetch as the
*effective* inputs, which every stage reads — except the purchase ledger,
which keeps the API's truth so it never records a purchase the game has not
seen. The solve holds the entered moves still in week 1, and every document
says what squad it is working from.
"""

import json
import os
from time import monotonic
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import httpx

from aigaffer import runhealth
from aigaffer.chips import (
    CHIP_ORDER,
    WILDCARD,
    HeldChip,
    held_by_rules,
    held_for,
    rule_gaps,
)
from aigaffer.config import (
    DEADLINE_ANCHOR_HOURS,
    EARLY_SCOUT_HOUR_UTC,
    EARLY_SEASON_GWS,
    MANAGER_RETRY_FLOOR_HOURS,
    MANAGER_RETRY_LIMIT,
    REMINDER_ANCHOR_HOURS,
    SCOUT_HORIZON_HOURS,
    SCOUT_SETTLE_HOURS,
    Config,
)
from aigaffer.data.fpl_api import FplClient
from aigaffer.data.free_transfers import compute_free_transfers
from aigaffer.data.owned_squad import owned_squad
from aigaffer.data.table import TeamRow, league_table, table_record
from aigaffer.data.models import (
    Bootstrap,
    EntrySummary,
    Event,
    Fixture,
    GwHistory,
    PastSeason,
    Player,
    Squad,
    Standing,
)
from aigaffer.continuity import (
    FACTS_SKIPPED,
    NOISE_POINTS,
    SOLVERS_PICK,
    Call,
    Continuity,
    earlier_section,
    fielded,
    read_earlier,
    read_rows,
    report_line,
    since,
)
from aigaffer.continuity import UNREADABLE as EARLIER_UNREADABLE
from aigaffer.detailed.render import render_detailed
from aigaffer.detailed.snapshot import (
    SOLVER,
    build_snapshot,
    load_snapshot,
    load_snapshots,
    player_rows,
    snapshot_path,
    write_snapshot,
)
from aigaffer.evallog import (
    build_eval,
    call_news,
    flips_eleven,
    minute_calls,
    model_minutes,
    write_eval,
)
from aigaffer.evallog import team as eval_team
from aigaffer.executed import Executed, apply_executed
from aigaffer.fielding import entered_free_hit as _entered_free_hit
from aigaffer.fielding import fielded_lineup as _fielded_lineup
from aigaffer.layout import (
    detailed_path,
    link_detailed,
    replace_section,
    verdict_path,
    write_verdict,
)
from aigaffer.ledger import Observation, observe, selling_price
from aigaffer.news_ledger import (
    SEARCH_BUDGET,
    WRITE_FAILED,
    LedgerView,
    evaluate_ledger,
    ledger_path,
    read_ledger,
    write_ledger,
)
from aigaffer.model.minutes import expected_minutes, season_prior
from aigaffer.model.strength import TeamStrengths, build_team_strengths
from aigaffer.model.xp import PlayerProjection, project_all, projected_events
from aigaffer import reminder_gate
from aigaffer.reminder_gate import Gate, Key, Rescore
from aigaffer.report.render import (
    action_block,
    advice_line,
    news_line,
    # ``agent.MANAGER``, reached without importing the manager package at
    # module scope; renamed because this module's own DECIDED is a log line.
    DECIDED as BY_MANAGER,
    DEADLINE_FORMAT,
    NO_CHIP,
    chip_label,
    deadline as deadline_text,
    formation,
    net_is_current,
    plan_weeks,
    played_chip,
    render_chip_calendar,
    render_digest,
    render_entered_reminder,
    render_reminder,
    render_reminder_digest,
    render_report,
    render_withheld,
)
from aigaffer.report.still_to_change import carried_team, still_to_change
from aigaffer.report.telegram import CLEAR_KEYBOARD, send_report
from aigaffer.report.transfer_card import CardInputs
from aigaffer.review import LastWeek, last_week as review_lessons
from aigaffer.solver import multiweek
from aigaffer.solver.calendar import (
    ChipCalendar,
    build_calendar,
    fallback_calendar,
    horizon_end,
)
from aigaffer.solver.lineup import (
    ChipEvs,
    Lineup,
    attacking_evs,
    chip_evs,
    pick_lineup,
)
from aigaffer.solver.multiweek import FREE_HIT, PlannedMove
from aigaffer.solver.optimizer import (
    AVAILABLE,
    CANDIDATES_PER_POSITION,
    GOALKEEPER,
    SQUAD_SIZE,
    Plan,
    Week1Lock,
    candidate_pool,
    optimize,
)
from aigaffer.solver.plans import (
    PROOF_MARGIN,
    PROOF_TIME_LIMIT,
    REPLAN_TIME_LIMIT,
    Proof,
    WildcardNow,
    recommend,
    solve_window,
    sweep_plans,
)
from aigaffer.store import Store

if TYPE_CHECKING:  # imported inside a function and nowhere else at module scope
    from aigaffer.bets import Bets
    from aigaffer.manager.agent import ManagerDecision

DEADLINE_MODE, SCOUT_MODE, REMINDER_MODE = "deadline", "scout", "reminder"
# The scout that runs the evening after the round just played. Its own mode,
# because the store counts reports by mode and a week gets one of each; its
# own name in the report header, because "GW4 early" says nothing.
EARLY_MODE = "early"
MODE_LABELS = {EARLY_MODE: "early look"}
# The windows hang off the anchors in :mod:`aigaffer.config`, opening at the
# anchor and staying open until the next report's territory begins, so the
# first tick to land inside one runs as close to the anchor as the schedule
# managed — and a late tick, however late, still runs the report rather than
# standing down. They used to be ninety-minute bands closing at the anchor,
# until GitHub dropped nine straight hours of cron across one and the week's
# full report silently never went: a dropped tick now costs lateness, never
# the report. What keeps a late-open window from sending twice is the store —
# ``has_run`` in ``__main__`` stands a tick down once its report exists.
DEADLINE_WINDOW = (REMINDER_ANCHOR_HOURS, DEADLINE_ANCHOR_HOURS)
REMINDER_WINDOW = (0, REMINDER_ANCHOR_HOURS)
SCOUT_WINDOW = (DEADLINE_ANCHOR_HOURS, SCOUT_HORIZON_HOURS)

NOT_CONFIGURED = "telegram not configured: the report was kept but not sent"
ALERT_NOT_CONFIGURED = "telegram not configured: the alert had nowhere to go"

# What a run says when the history filter takes everything it was given. The
# cut in :func:`_played` is made against a payload somebody else serves, so a
# renamed flag or an id that stops matching would leave every player projected
# off his priors and nothing anywhere to say the evidence had been thrown away
# rather than never served. It is only an anomaly if rows went in: an empty
# history in August is a season that has not started, and a warning for that
# would be a warning nobody reads by September.
HISTORY_FILTER_EMPTIED = (
    "aigaffer: history filter removed every played round ({players} players had"
    " rows); projections fall back to season priors"
)

# And when the price-move column reads as never having moved. The ledger's
# seed is ``now_cost - cost_change_start``, and the model defaults the field
# to 0 so hand-built fixtures need not mention it — which means a live payload
# that dropped or renamed the column would not fail parsing but quietly seed
# every player at today's price instead of the season opener's. Weeks into a
# season not one of six hundred prices standing still is not a market, it is
# a missing field, and the line below is the one place that says so.
COST_CHANGES_MISSING = (
    "aigaffer: cost_change_start is 0 on every element this deep into the"
    " season — the field looks absent from the payload, and the purchase"
    " ledger's seeds may be degraded to now_cost"
)

# The same watch over FPL's own signals, which are parsed to be missed quietly.
# Somebody always has each of them, so nobody having one is a renamed field.
# The exception is scout_risks late on: the last loan week on the books when
# this was written is this gameweek's, and after it nobody may be at risk.
SIGNALS_MISSING = (
    "aigaffer: FPL signals on no player, so missing from the briefing: {fields}"
)
SIGNALS_UNCHECKED = "aigaffer: FPL signals could not be checked ({reason})"
LAST_LOAN_WEEK = 35

# What the report says when a manager was asked for and never reached at all.
# The labelled fallbacks explain themselves in the Gaffer's view section, but a
# manager who could not even be imported leaves no decision to hang a section
# on, and the report would then be Phase 1's exactly: a fork whose install
# broke could run a season of solver-only weeks and never be told. The stdout
# line is not enough — nobody is watching it — so the one document that
# actually goes to the phone says it too.
MANAGER_UNAVAILABLE = (
    "Note: the manager is configured but was unavailable this run;"
    " this is the solver's pick."
)

# What a run says about the manager, once, on stdout. A schedule nobody is
# watching leaves the log as the only record of whether the week was decided
# by a manager who read the news or by a solver that could not.
DECIDED = "the gaffer decided"
STOOD_DOWN = "the gaffer stood down"
# Appended to the DECIDED line when he used more searches than the run's
# budget allows: the budget is advice in the briefing, and this is the log
# that says whether it was taken.
# Said when the line about the earlier call could not be written.
LINE_SKIPPED = "earlier call: the report's line was skipped ({reason})"
# Said when the ledger could not be judged at all; the run goes on without it.
LEDGER_UNREADABLE = "news ledger: could not be judged ({reason}) — running without it"
BUDGET_EXCEEDED = " — search budget exceeded ({spent}/{budget})"

# The latest a run's own solve may finish its proof (plans.Proof), counted from
# the top of the run. The first sweep's proof starts four to six minutes in, so
# on any ordinary week this never binds; it is the guard for the week the
# fetch or the sweep ran long, where a manager and a phone are still to come
# inside the forty minutes both schedulers give a tick. The gaffer's re-solves
# are bounded by his own budget instead (_consult).
PROOF_RUN_CUTOFF_SECONDS = 15 * 60
# And that the week was not written down over it: the next tick asks again.
WITHHELD = "the report was withheld for the next tick"
# And the early scout's own ending: written down, out of retries, and not
# sent, because the scout is hours away and will be asked properly.
SHELVED = "the early look was kept but not sent: the scout will be asked properly"
# The other scheduler pushed this report while this run was going: two
# schedulers, one store, and a manager run long enough for the second tick
# to start before the first has finished. Nothing is sent or saved.
OVERTAKEN = (
    "the other scheduler recorded this report while this run was going"
    " — standing down"
)
# Said when the detailed report could not be built or written; the run goes
# on without it, as it does without a ledger it could not write.
DETAILED_SKIPPED = "detailed: report skipped ({reason})"
# The two things kept for scoring the week later, and what the log says when
# one could not be: the model's minutes in the decision record, and the
# deadline run's evaluation record. The exception's class and no more.
MODEL_MINUTES_SKIPPED = "model minutes skipped: {reason}"
EVAL_SKIPPED = "eval log skipped: {reason}"
# A fact about the calls that could not be worked out; the record goes in
# without it.
CALL_FACT_SKIPPED = "eval log: {fact} left out ({reason})"
# The league table is context for the gaffer and the question handler, never
# the week: a table that will not build is a run without it, said once by the
# exception's class alone.
TABLE_SKIPPED = "table: league table skipped ({reason})"
# The transfer cards fall back to plain Out/In bullets when a man moved has no
# row; the phone shows nothing wrong, so the log says it happened.
CARDS_SKIPPED = "cards: a moved player has no projected row, so the recommendation printed bullets"
# Said when the "still to change" line could not be built for a reason
# nobody foresaw: the checklist goes out without it, as it did before it.
STILL_SKIPPED = "still to change: line skipped ({reason})"
# The reminder's re-scores (:mod:`aigaffer.reminder_gate`): a failed one is
# logged by its class alone and the text stays calm; the men the news check
# could not read are counted, so a gap in the deadline snapshot is seen.
RESCORE_SKIPPED = "reminder re-score skipped: {reason}"
NEWS_UNREAD = "reminder news: {count} of the plan's men not in the deadline snapshot"
# No re-score starts later than this into the reminder's run, with its longest
# limit still to run, so the render and the push keep their room inside the
# unit's forty minutes. Past it the size is unscored and the text calm.
RESCORE_BY_SECONDS = 30 * 60
# Said when the gaffer's reasons for the detailed report could not be added;
# the report already written keeps "unavailable" in his slots, and the run
# goes on. The reason is the writer's own (a stop reason, an error's class
# name) or an exception's class name, never an exception's words.
REASONS_SKIPPED = "detailed: reasons skipped ({reason})"
# Said when the README's standing line could not be fetched or written; the
# report is already saved and the run goes on, the reason an error's class name.
STANDING_SKIPPED = "readme: standing skipped ({reason})"
# The biggest bets (:mod:`aigaffer.bets`): what they cost the run, and what the
# log says when they, or the gaffer's lines on them, could not be had.
BETS_WEIGHED = "bets: {shown} shown, {left} left out, {seconds:.0f}s"
BETS_SKIPPED = "bets: skipped ({reason})"
BETS_LINES_SKIPPED = "bets: the gaffer's lines skipped ({reason})"

# The reason a manager whose own module would not import is withheld under.
# There is no decision to label and the class name already went to stdout;
# the phone needs a key for the failure, not a second copy of the traceback.
NOT_LOADED = "not loaded"

# Below these hours to the deadline a manager who did not decide no longer
# buys the report another tick: the window is closing, and the solver's week
# goes out and counts rather than no week at all. Each is the window's near
# edge plus the floor — the last hours in which a late report is still worth
# more than a labelled one. The reminder never asks him and has no floor.
# The early scout's floor is the scout's own opening: it is retried for as
# long as the clock would still choose it, and after that the scout is hours
# away and a labelled early scout would be a second text saying less. Which
# is also why, past the retry limit, an early scout is shelved rather than
# sent — see :func:`run_pipeline`.
RETRY_FLOORS = {
    DEADLINE_MODE: REMINDER_ANCHOR_HOURS + MANAGER_RETRY_FLOOR_HOURS,
    SCOUT_MODE: DEADLINE_ANCHOR_HOURS + MANAGER_RETRY_FLOOR_HOURS,
    EARLY_MODE: SCOUT_HORIZON_HOURS,
}

# And why a decision of his was not used: he played a chip we do not hold for
# this gameweek — spent, expired, or the next set's, which is in hand from the
# start of the season and playable only from its own start. It is the one
# refusal that happens outside his own loop.
CHIP_SPENT = "chip not held for this gameweek"

# The line a run prints when the chip calendar could not be built. The calendar
# is advice to the window's bars and never the week, so the run carries on, on
# the fallback bars; this is how the log says so. A class name follows it,
# never the exception's own words.
CALENDAR_FAILED = "chip calendar failed"

# The line a run prints when the bootstrap's chip rules leave out a chip we
# plan. Trusted either way — an unlisted chip is never planned — but a rename
# on FPL's side looks exactly like a dropped chip, so the log names both what
# went missing and what arrived unrecognised (see :func:`~aigaffer.chips.rule_gaps`).
CHIP_RULES_GAP = "chip rules:"

# A manager with no squad has the whole board and the opening budget: fifteen
# moves from nothing, £100.0m to make them with, and no hit for any of them.
DRAFT_BANK = 1000
DRAFT_TRANSFERS = SQUAD_SIZE
DRAFT_LABEL = "initial squad draft"

NO_CHIPS = ChipEvs(bench_boost=0.0, triple_captain=0.0, free_hit=0.0, wildcard=None)

# Which solver answered, for the record and for the report. It is read off the
# recommendation rather than off the configuration, because asking for the
# window and getting it are two different things: a plan that came off the
# window carries a path and a plan off the single-week solver does not.
MULTI, SINGLE = "multi", "single"

# What a minute override may say. It is an absolute expectation, not a nudge,
# and a match is ninety minutes long however confidently something outside
# this module believes otherwise.
NO_MINUTES, FULL_MATCH = 0.0, 90.0


class PipelineError(RuntimeError):
    """The run cannot produce a report: no gameweek ahead, or no legal squad."""


@dataclass
class PipelineInputs:
    """Everything the API had to say, and nothing derived from it.

    One fetch is a couple of hundred requests, so it is made once and kept:
    every stage after it reads this and only this. ``squad`` and
    ``free_transfers`` are None together, and only together — a manager with
    no squad has neither. ``histories`` covers the squad and the shortlist
    (see :func:`history_pool`) and nobody else; a player missing from it is a
    player nobody is thinking of buying.

    ``histories`` holds **played matches** only, and that is a promise every
    reader of it may rely on. The API adds a history row the moment a deadline
    goes — 0 minutes, 0 points, for a match that kicks off two days later —
    and a row for a match nobody has played is not a gameweek a player sat
    out. :func:`fetch_inputs` drops them on the way in (see :func:`_played`),
    fixture by fixture rather than round by round, so no stage after the fetch
    has to know the difference and no two of them can decide it differently.

    ``prior_minutes`` is what each player averaged a gameweek in his last
    Premier League season, and it comes off the same element-summary response
    the history does. A player with no Premier League behind him — a signing
    from abroad, a promoted club's player — has no entry at all rather than a
    zero, because nothing to read and a season of not playing are different
    facts and the minutes model treats them differently.

    ``chips_used`` is the season's chip history as the API serves it, and it
    is here because two different readers need it: the free-transfer sum,
    which is what a wildcard week means for the bank, and the manager, who
    must not be offered a chip that has already been spent. It is empty for a
    manager with no squad — nothing has been played by somebody who has not
    played — and defaults to empty because a fetch that never asked has
    nothing to say about it.

    ``executed`` is the owner's recorded week when these are the *effective*
    inputs (:func:`aigaffer.executed.apply_executed`) and None on the API's
    own: the fetch never sets it. The solve reads it to lock the recorded
    moves, and every renderer to say what it is working from.
    """

    bootstrap: Bootstrap
    fixtures: list[Fixture]
    event: Event
    squad: Squad | None
    free_transfers: int | None
    histories: dict[int, list[GwHistory]]
    players: dict[int, Player]
    chips_used: list[dict] = field(default_factory=list)
    prior_minutes: dict[int, float] = field(default_factory=dict)
    executed: Executed | None = None


@dataclass
class SolveResult:
    """The week's answer: what could be done, what to do, and who plays.

    ``draft_mode`` says which question was asked. A manager with no squad is
    not choosing between transfers — he is buying fifteen players — so the
    shortlist is one plan long, the chips are all worth nothing, and the
    report has to say so rather than read as this week's transfer advice.

    ``calendar`` is the chip calendar the window's bars were read off, carried
    so a reader of the solve — the record, the report, the gaffer's re-solves —
    sees the one it was judged against. None when no chip is held: the switch
    off, a draft, or a season whose chips are all gone.
    """

    plans: list[Plan]
    choice: Plan
    lineup: Lineup
    chips: ChipEvs
    draft_mode: bool
    calendar: ChipCalendar | None = None
    # The wildcard row in full — its figure is ``chips.wildcard`` — or None for
    # a draft and for results built by hand.
    wildcard: WildcardNow | None = None
    # The board the window's sweep solved on (plans.Sweep.board), for one more
    # question about the same window; None for a draft, a single-week answer
    # and results built by hand.
    board: dict | None = None
    # The longer solve spent on ``choice`` (plans.Proof), or None when no
    # deadline was given for one, or the window did not answer.
    proof: Proof | None = None


def decide_mode(
    now: datetime, deadline: datetime, last_kickoff: datetime | None = None
) -> str | None:
    """Which report ``now`` calls for, or None for none at all.

    Three windows, nearest the deadline first, and contiguous from sixty
    hours out to the deadline itself. The last three hours hold the reminder
    — the solver checking the full report against the morning's news. From
    eighteen hours out to those three hours is the full deadline report, aimed
    at the T-18h anchor and caught up late when the schedule failed it. Beyond
    that and up to two and a half days out is the scout report. Past sixty
    hours there is nothing worth saying yet — unless the round just played
    ended, and ``last_kickoff`` says when: from the evening of the day after
    it (:func:`early_anchor`) until the scout's window opens is the early
    scout. When that evening is already inside the scout's window there is
    no early scout; the scout is the report for it.

    ``last_kickoff`` has a second reading inside the scout window: the round
    it ends may still be in play when the window opens, and a scout then
    advises off minutes several matches short. So the scout is held, and
    this answers None, until :func:`scout_release` (that kickoff plus
    ``SCOUT_SETTLE_HOURS``). The hold reads nothing but the two times, so
    it is bounded, and a round that runs into the deadline window gets no
    scout at all, because the deadline window is asked first: the deadline
    report covers that week. Only ``auto`` asks this function, so a scout
    named on the command line or by the workflow's button is never held.
    No ``last_kickoff`` (none could be worked out) means no hold.

    This function answers for the clock alone — whether the report it names
    already ran is the store's question, asked in ``__main__``.

    The windows do not overlap as configured, but the constants are
    constants: should widening one ever make a moment ambiguous, the report
    nearest the deadline wins, because it is the one whose moment cannot be
    made up on a later tick. ``now`` and ``deadline`` must be timezone-aware;
    a naive ``last_kickoff`` is read as UTC, which is what the API serves.
    """
    hours = (deadline - now).total_seconds() / 3600
    for window, mode in (
        (REMINDER_WINDOW, REMINDER_MODE),
        (DEADLINE_WINDOW, DEADLINE_MODE),
        (SCOUT_WINDOW, SCOUT_MODE),
    ):
        if _within(hours, window):
            if mode == SCOUT_MODE and last_kickoff is not None and now < scout_release(last_kickoff):
                return None
            return mode
    if last_kickoff is not None and hours > SCOUT_HORIZON_HOURS:
        if now >= early_anchor(last_kickoff):
            return EARLY_MODE
    return None


def early_anchor(last_kickoff: datetime) -> datetime:
    """The evening of the day after ``last_kickoff``, in UTC."""
    if last_kickoff.tzinfo is None:
        last_kickoff = last_kickoff.replace(tzinfo=UTC)
    day_after = last_kickoff.astimezone(UTC) + timedelta(days=1)
    return day_after.replace(hour=EARLY_SCOUT_HOUR_UTC, minute=0, second=0, microsecond=0)


def scout_release(last_kickoff: datetime) -> datetime:
    """When a scout held for the round in play may run: ``last_kickoff``
    plus the settle time, in UTC (a naive kickoff is read as UTC)."""
    if last_kickoff.tzinfo is None:
        last_kickoff = last_kickoff.replace(tzinfo=UTC)
    return last_kickoff.astimezone(UTC) + timedelta(hours=SCOUT_SETTLE_HOURS)


def last_kickoff(fixtures: list[Fixture], current: int, before: datetime) -> datetime | None:
    """When the current round's last match kicked off, or None for a round
    with no scheduled matches. It is read twice: beyond the horizon as the
    early scout's anchor (:func:`early_anchor`), and inside the scout window
    as the end of the scout's hold (:func:`scout_release`).

    Only kickoffs before ``before`` — the next deadline — count: a postponed
    match keeps its round number and moves months away, and the round it
    belonged to still ended when the rest of it did. The API serves kickoffs
    as ISO strings with a ``Z``, which is what is parsed here.
    """
    kickoffs = [
        stamp
        for fixture in fixtures
        if fixture.event == current and fixture.kickoff_time
        for stamp in [datetime.fromisoformat(fixture.kickoff_time.replace("Z", "+00:00"))]
        if stamp < before
    ]
    return max(kickoffs, default=None)


@runhealth.counted
def run_pipeline(
    cfg: Config,
    client: FplClient,
    store: Store,
    mode: str,
    send: bool = True,
    save: bool = True,
    now: datetime | None = None,
    force: bool = False,
    overtaken: Callable[[int, str], bool] | None = None,
) -> str:
    """Run ``mode`` for the next gameweek and return the report.

    With ``save`` the report is written to ``state/reports/gw{n}-{mode}.md``,
    to ``GW{n}.md`` at the repo root — the copy the GitHub homepage shows,
    where the deadline run overwrites the scout's — and recorded in the
    store. A week with a squad also keeps its snapshot and the gameweek's
    detailed report beside them (:func:`_write_detailed`), a failure of which
    is a line on the log and never the run's. With ``send`` it goes to
    Telegram, if a token and a chat are configured. A dry run turns both off
    and leaves nothing behind, which is what makes it safe to point at the
    live API.

    Neither flag reaches the manager. Asking him is reading and thinking, not
    sending or saving, and a dry run that skipped it would print a report
    nobody could check against the one the schedule will produce.

    A manager who was configured and could not be reached at all adds one line
    to the report before either flag is read, so that the file, the store and
    the message all say the same thing about who decided this week.

    ``overtaken``, when given, is asked once the manager has spoken and before
    anything is sent or saved: whether the other scheduler has recorded this
    report meanwhile. A yes ends the run there — the report is returned, for
    a dry run to print, and nothing else happens.

    A manager who was asked and did not decide — that accident, or any of the
    labelled fallbacks — is not written down at all while the window has more
    than its floor left and the report has been held fewer than the limit's
    ticks: the report is returned and nothing else happens, except that the
    phone is told once, per reason, with the solver's checklist. ``save`` and
    ``send`` gate that alert and the record of it as they gate everything
    else, so a dry run stays silent and leaves nothing; ``force`` — a person
    at the keyboard, or the workflow's button — skips the waiting altogether
    and takes whatever answer the run got, which is what forcing has always
    meant here.

    The reminder is the exception to almost all of that, and it branches off
    at the top: no manager, no root file, a short alert instead of a report —
    see :func:`_run_reminder`, which owns what it does keep of the flow.

    Between the fetch and the projections the purchase ledger is brought up
    to date (:func:`aigaffer.ledger.observe`): the picks are already in hand,
    and what comes back — the true selling price of every man we hold — is
    threaded through the solve, the manager's re-solves and the report's SELL
    tags. ``save`` gates the ledger's writes exactly as it gates the report's
    — and a withheld tick, which saves nothing, persists none of them either:
    a dry run prices its sales in memory and persists none of it.

    After "Transfers made" the run works from the squad the owner entered
    (:func:`aigaffer.executed.apply_executed`): everything from the
    projections to the phone reads the effective inputs, and both of the
    ledger's calls read the API's own, so a move the game has not yet seen is
    never ledgered as a purchase. Everything else prices its sales off
    :func:`_selling_prices`, which adds what each signing he entered would
    sell for — the ledger cannot know him until the game does.
    """
    if mode == REMINDER_MODE:
        return _run_reminder(
            cfg, client, store, send=send, save=save, overtaken=overtaken
        )
    # The run's own clock, for the deadlines its longer solves must keep:
    # the proofs, and the re-plan after the decision (_replan).
    run_started = monotonic()

    # The week every run opens with (prepare_week): the API's inputs for the
    # ledger, the recorded week laid over them for everything else, the
    # sales priced, the strengths fitted once, the coming week projected and
    # the chip calendar drawn.
    week = prepare_week(cfg, client, store)
    inputs, ledger, effective, executed = (
        week.inputs, week.ledger, week.effective, week.executed
    )
    prices, strengths = week.prices, week.strengths
    xmins, projections, calendar = week.xmins, week.projections, week.calendar
    # The league table and form, once a run, beside the fit it shows the
    # gaffer: the briefing and the snapshot read this one table.
    table = _league_table(effective, strengths)
    # One clock for the run (news-ledger spec section 6): it judges the ledger,
    # stamps what this run writes into it, and dates the briefing — so a
    # run that spans midnight never refuses a quote the briefing allowed.
    clock = now or datetime.now(UTC)
    # The ledger is memory, not the week: an entry shape nobody foresaw must
    # not cost the hourly report, so any failure to judge it is a run without
    # it, said once on the log by the exception's class alone.
    try:
        news = evaluate_ledger(
            read_ledger(ledger_path(cfg.state_dir)),
            effective.bootstrap, effective.fixtures, effective.event, clock,
        )
    except Exception as error:
        print(LEDGER_UNREADABLE.format(reason=type(error).__name__))
        news = LedgerView({})
    solved = solve(
        effective, projections, cfg, prices, calendar,
        prove_by=run_started + PROOF_RUN_CUTOFF_SECONDS,
    )
    # In a week the owner has already played a chip in, the belt inside
    # _consult refuses any chip the gaffer finalizes — held_by_rules on the
    # effective chip history holds none for this gameweek — and passes his
    # ``none``, after which played_chip below makes the recorded chip the
    # week's.
    # What the last run of this gameweek told the owner, for the gaffer to keep
    # or to answer for changing. None, and no more said, when there was none or
    # it cannot be read.
    earlier = _continuity(
        cfg, store, effective, solved, projections, xmins, prices, news, clock
    )
    # The proofs of every solve the gaffer asks for, beside the first: the
    # decision's plan is proven by whichever of them produced it, if any.
    proofs: list[Proof] = []
    # And the solves themselves, for the biggest bets to find his plan's board.
    solves: list[SolveResult] = [solved]
    gaffer = _consult(
        cfg, effective, solved, projections, xmins, prices, strengths=strengths,
        mode=mode, today=clock.date(), now=clock, news=news,
        last_week=review_lessons(store, effective.event.id),
        table=table, continuity=earlier, proofs=proofs, solves=solves,
    )
    # A decision whose plan was built for a chip this week it does not play
    # is re-planned, once, if the conversation could not (C2/C7).
    gaffer = _replan(gaffer, solved, effective, projections, run_started)

    # From here down the week is his, if there was a him: the plan he chose and
    # the eleven that goes with it, in every place the solver's own would have
    # gone. A recommendation the report prints and a decision the store keeps
    # have to be the same recommendation.
    event = effective.event
    choice = solved.choice if gaffer is None else gaffer.plan
    lineup = solved.lineup if gaffer is None else gaffer.lineup
    # And costed on the projections the decision was made on: his, if he
    # re-solved on minutes of his own. A team sheet he picked printed beside
    # numbers he overruled is one report describing two different weeks.
    costed = projections if gaffer is None else (gaffer.projections or projections)
    # The chip this week plays, and the eleven that goes with it. On a free-hit
    # week that eleven is the temporary team the plan built, not the standing
    # squad, so the fielded lineup — and the armbands, and the record's captain
    # — come off it; ``choice`` still reports the standing squad, which reverts.
    # A chip the owner has already entered is the week's whoever planned what,
    # and a free hit he entered fields the team he built, with his armbands.
    chip = played_chip(choice, gaffer, executed)
    lineup = _fielded_lineup(
        chip, choice, lineup, effective.players, costed, event.id, executed
    )
    # C7: the net printed beside the plan is the net of the chip played. The
    # re-plan above makes it so or marks it, and every renderer gates on the
    # same predicate; this line is the trace when it did not.
    if not net_is_current(choice, chip, executed):
        print(NOT_CURRENT)
    checks = _checks(
        event.id, costed, choice, chip, executed, solved, gaffer, lineup,
        effective.players, calendar,
    )
    told = _biggest_bets(mode, gaffer, solves, choice, chip, effective, run_started)
    # The player rows, built once, here, on the projections the decision was
    # costed on, and handed to the report, the digest and the snapshot alike:
    # the card on the phone and the snapshot's Week plan then read numbers
    # rounded in one place. None on a draft or with no squad, which have no
    # transfer to explain. The builder is total, so it cannot fail the week.
    # The fielded eleven and bench are asked for too, so the lineup table on
    # the phone has a number beside every man: a free hit's temporary team
    # can hold players outside both the squad and the candidate pool.
    rows = None
    if not solved.draft_mode and effective.squad is not None:
        squad_ids = list(effective.squad.player_ids)
        rows = player_rows(
            bootstrap=effective.bootstrap,
            fixtures=effective.fixtures,
            projections=costed,
            xmins=_costed_minutes(xmins, gaffer),
            ids=set(inputs.histories)
            | set(
                candidate_pool(
                    effective.players,
                    costed,
                    squad_ids,
                    limit=multiweek.CANDIDATES_PER_POSITION,
                )
            )
            | set(squad_ids)
            | set(lineup.xi)
            | set(lineup.bench),
            selling_prices=prices,
            # The played histories, so each row keeps his last five matches'
            # minutes for the detailed report and the phone's lineup note.
            histories=effective.histories,
        )
    cards = (
        None
        if rows is None
        else CardInputs(
            rows, sorted(projected_events(costed)), squad_ids, effective.squad.bank
        )
    )
    if rows is not None and any(
        pid not in rows for pid in [*choice.transfers_out, *choice.transfers_in]
    ):
        print(CARDS_SKIPPED)
    said = _continuity_line(
        cfg, earlier, effective, choice, lineup, chip, gaffer, executed, clock
    )
    # What is still to change from the team he last entered, on the API's own
    # picks: his recorded moves made, the plan's still to make. One line for
    # the report, the digest, the snapshot and a withheld alert alike. A
    # draft has no squad and so no line.
    still = _still_line(
        inputs, lineup, chip,
        pending=(choice.transfers_out, choice.transfers_in), executed=executed,
    )
    report = render_report(
        _label(mode, drafting=solved.draft_mode),
        event,
        solved.plans,
        choice,
        lineup,
        solved.chips,
        effective.bootstrap,
        costed,
        gaffer,
        # Asked for, which is not the same as answered. The report needs both
        # halves to tell a window that fell over from a run that wanted the
        # single-week solver; a draft is neither, since the window is never
        # asked to buy fifteen players.
        engine_expected=cfg.planner != SINGLE and not solved.draft_mode,
        # The bank the action block names when the week rolls. None on a draft,
        # which has no action block to read it.
        free_transfers=effective.free_transfers,
        # What each sale actually raises, for the SELL tags that differ from
        # the listed price.
        selling_prices=prices,
        calendar=calendar,
        executed=executed,
        cards=cards,
        continuity=said,
        wildcard=solved.wildcard.record() if solved.wildcard is not None else None,
        still=still,
        checks=[check.text for check in checks],
        bets=None if told is None else told.section,
    )
    # Asked for, and not there at all. Not the same as the kill switch, no key
    # or a draft — those are choices, and the invariant is that they render
    # Phase 1's report byte for byte — and not the same as a labelled fallback
    # either, which prints a section of its own. This is the accident, and it
    # is said in the report itself so that the copy on the phone and the copy
    # in the diary both carry it.
    if gaffer is None and cfg.manager_enabled and not solved.draft_mode:
        report += f"\n{MANAGER_UNAVAILABLE}\n"
    report += _audit_line(ledger)

    # The solver's own answer, before the manager touched it, read the same
    # way the reminder will read its own solve at T-3h: the week-1 chip off
    # the path, and on a free-hit week the eleven that chip fields. The
    # reminder re-runs the solver and only the solver, so the one comparison
    # that can honestly mean "the news moved" is solver-then against
    # solver-now; diffed against the gaffer's verdict instead, every week he
    # overrode the solver would shout at T-3h about a disagreement that was
    # settled at T-18h. His verdict stays the operative plan everywhere it is
    # shown — this is only the yardstick the reminder measures the news with.
    solver_chip = played_chip(solved.choice, None, executed)
    solver_lineup = _fielded_lineup(
        solver_chip, solved.choice, solved.lineup, effective.players, projections,
        event.id, executed,
    )

    freehit_squad, freehit_xi = _freehit_team(chip, choice, executed)
    decision = {
        "mode": mode,
        "event": event.id,
        "initial_draft": solved.draft_mode,
        "free_transfers": effective.free_transfers,
        "transfers_in": choice.transfers_in,
        "transfers_out": choice.transfers_out,
        "hits": choice.hits,
        "captain": lineup.captain,
        "vice": lineup.vice,
        # The bench in substitution order: the reminder after "Transfers made"
        # diffs it against a fresh solve, so the record keeps what was entered.
        "bench": lineup.bench,
        # And the solver's own bench, before the manager touched it: the
        # reminder after "Transfers made" diffs solver-then against
        # solver-now, so a bench the gaffer reordered is not news at T-3h.
        # Top-level, never inside solver_actions, which stays five fields.
        "solver_bench": solver_lineup.bench,
        # The fifteen this run solved from. "Transfers made" composes a later
        # verdict onto the recorded position only when it was solved from that
        # position (aigaffer.recording.compose); None for a draft.
        "squad_before": (
            None if effective.squad is None else sorted(effective.squad.player_ids)
        ),
        # On a free-hit week, the temporary team the chip fields — top-level,
        # never inside solver_actions, which the reminder reads as five fields.
        "freehit_squad": freehit_squad,
        "freehit_xi": freehit_xi,
        # Which recorded verdicts this run solved on top of, or None: the
        # trail a later reader needs to see why a report rolled.
        "executed_from": None if executed is None else executed.verdicts,
        # The shape of the eleven, kept so the reminder can diff it: a plan
        # whose swaps and armbands held but whose eleven swapped a defender
        # for a forward is still a plan that changed on the sheet.
        "formation": formation(lineup, effective.players),
        "xp_total": choice.xp_total,
        "objective": choice.objective,
        # What the window charged for signings left on the bench, already out
        # of the objective — kept for the backtest that will tune it.
        "bench_charge": choice.bench_charge,
        # The window's free-transfer credit and transfer cost, both already in
        # the objective — kept beside the bench charge for the replay to tune.
        "ft_kept": choice.path.ft_kept if choice.path is not None else None,
        "ft_credit": choice.path.ft_credit if choice.path is not None else 0.0,
        "transfer_cost": choice.path.transfer_cost if choice.path is not None else 0.0,
        # The chip this week actually plays: the manager's if he decided, the
        # solver's own week-1 chip otherwise, "none" on the great many weeks
        # that play none. Recorded here so the diary reads the same as the phone.
        "chip": chip,
        "chip_evs": asdict(solved.chips),
        # What each chip in hand was being saved for, and the bars the window
        # was given — or None when no chip is held. Kept beside the panel so a
        # later reader can see why a chip went, or did not, in this week.
        "chip_calendar": calendar.record() if calendar is not None else None,
        "chip_baseline": _baseline_label(solved),
        "engine": _engine(choice),
        "solver_actions": plan_actions(
            solved.choice, solver_lineup, solver_chip, effective.players
        ),
    }
    # The rest of the window, when there was one: ids and gameweeks, which is
    # what a later run can compare its own plan against. Names would be the
    # report's job and would age worse than the ids do.
    if choice.path is not None:
        decision["path"] = [_planned(move) for move in choice.path.moves]
        # Every later week's armband and points (moves or none), as the
        # snapshot keeps them; no key on a path that read none.
        weeks = multiweek.armbands_record(choice.path)
        if weeks:
            decision["weeks"] = weeks
        # Whether the solve behind the plan going out proved it: the plan's
        # own word, so a plan the gaffer picked off the shortlist, or one put
        # together after him, says what is true of it and not of another.
        decision["proven"] = choice.path.proven
        # The chip the recommended plan's net includes this week — the week
        # the path above starts after. Equal to "chip" unless not re-planned.
        decision["week1_chip"] = choice.path.week1_chip
    # And the longer solve that proved (or tried to prove) it, when the plan
    # going out is the very plan that solve spoke for.
    proof = _proof_of(choice, [solved.proof, *proofs])
    if proof is not None:
        decision["proof"] = proof.record()
    if gaffer is not None and gaffer.replan is not None:
        decision["replan"] = gaffer.replan
    if gaffer is not None and gaffer.chip_rule is not None:
        decision["chip_rule"] = gaffer.chip_rule
    if checks:
        decision["checks"] = [check.record() for check in checks]
    if told is not None:
        decision["bets"] = told.record
    if gaffer is not None:
        # Both halves of the record go in, superseded entries and all: the ones
        # a re-solve spent, and the ones he only wrote down. This is what
        # happened, and the report is where it is read tidily.
        decision.update(
            decision_source=gaffer.source,
            rationale=gaffer.rationale,
            adjustments=gaffer.adjustments,
            unapplied=gaffer.unapplied,
            chip_justification=gaffer.chip_justification,
            searches=gaffer.searches,
        )
        # What the model made of the players he made calls on, under a key of
        # its own: the calls themselves are read in half a dozen places.
        before = _model_minutes(gaffer, xmins)
        if before:
            decision["model_minutes"] = before
        if gaffer.change_reason:
            decision["change_reason"] = gaffer.change_reason
    # Which run this one's call was compared with, for a later reader.
    if earlier is not None:
        decision["earlier"] = [earlier.earlier.mode, earlier.earlier.ts.isoformat()]
    # The wildcard row in full. Its presence is what tells a later reader that
    # chip_evs' wildcard (and free hit) are on the window basis of this
    # version, not the horizon-squad basis records before it carried.
    if solved.wildcard is not None:
        decision["wildcard_ev"] = solved.wildcard.record()

    # The expensive part is over; before the phone, the other scheduler's
    # word. The store in hand said nothing had run when this tick began, and
    # the minutes since are exactly when the peer's push lands. The question
    # is whether a report was recorded — a peer that only withheld is not an
    # answer, since this manager may have decided where that one did not —
    # so a manager failing on both hosts inside one window can still cost a
    # second withheld alert. That residual is small enough to keep.
    if overtaken is not None and overtaken(event.id, mode):
        print(OVERTAKEN)
        return report

    # A manager who was asked and did not decide is not a week to write down
    # while there is time to ask him again. Nothing is saved — not the diary,
    # not the store, not the homepage — so the next tick of either scheduler
    # runs the whole thing afresh, and only his answer or the floor ends the
    # waiting. The phone hears why, once per reason, with the solver's
    # checklist so the owner is never without a plan to act on meanwhile.
    # Past the floor the labelled report below goes out and counts, for every
    # report but one: late beats labelled, but labelled beats nothing. The
    # early scout is the one, and the block after this says why.
    undecided = _undecided(cfg, solved, gaffer)
    if (
        undecided is not None
        and not force
        and _worth_another_tick(mode, event, now)
        and store.withheld_count(event.id, mode) < MANAGER_RETRY_LIMIT
    ):
        print(WITHHELD)
        # The phone first and the record second: a record written before an
        # alert that never landed would keep every later tick quiet, and this
        # is the one message the whole arrangement exists to send. Nowhere to
        # send it counts as sent — an unconfigured phone stays unconfigured.
        first = not (save and store.withheld_before(event.id, mode, undecided))
        delivered = True
        if send and first:
            delivered = _deliver(
                cfg,
                render_withheld(
                    _label(mode, drafting=solved.draft_mode),
                    event, choice, lineup, effective.bootstrap, undecided,
                    until=event.deadline_time - timedelta(hours=RETRY_FLOORS[mode]),
                    attempts=MANAGER_RETRY_LIMIT,
                    free_transfers=effective.free_transfers,
                    selling_prices=prices,
                    standing=_standing(effective),
                    executed=executed,
                    rows=rows,
                    still=still,
                ),
                unconfigured=ALERT_NOT_CONFIGURED,
            )
        if save and delivered:
            store.record_withheld(event.id, mode, undecided)
        return report

    # An early scout the manager never decided, out of retries: written down
    # so the ticks stand down, and not sent. The scout is hours away and will
    # be asked properly; a labelled early scout on the phone would be a second
    # text saying less. A person who forced it gets it regardless — they
    # asked for whatever the run had.
    if undecided is not None and mode == EARLY_MODE and not force:
        print(SHELVED)
        send = False

    # Whether this run wrote its own snapshot, which is the one the gaffer's
    # reasons are added to after the phone; a snapshot on disk from an
    # earlier run of the mode is not this run's decision.
    detailed = False
    if save:
        # The real inputs, never the effective: the ledger keeps the API's truth.
        observe(store, inputs.squad, inputs.players, inputs.chips_used)
        _write_report(cfg, event.id, mode, report)
        # The README's standing line, a luxury like the rest: one request,
        # and a failure costs the line, never the report just saved.
        try:
            _write_standing(
                cfg.state_dir.parent,
                client.entry_summary(cfg.team_id),
                after=_last_finished(effective.bootstrap),
            )
        except Exception as error:
            print(STANDING_SKIPPED.format(reason=type(error).__name__))
        # The long read beside it: the run's snapshot, and the gameweek's
        # detailed report rendered from every snapshot the week has so far.
        # Not on a draft — fifteen bought from nothing has no squad to show
        # and no transfer to explain — and never at the week's expense: the
        # GW report above is the verdict, and a snapshot that will not build
        # costs this file and one line on the log, as the ledger's write does.
        # The rows it keeps were built above, before the report, because the
        # report's card reads them too; only the snapshot's own assembly is
        # fail-soft.
        if rows is not None:
            try:
                _write_detailed(
                    cfg, event, mode,
                    ({} if told is None else {"bets": told.for_him}) | _run_snapshot(
                        cfg, mode, clock, effective, solved, gaffer,
                        choice, costed, rows, calendar, chip, decision,
                        freehit_squad, freehit_xi,
                        # The gameweek report's own opening, from the same
                        # arguments render_report was given above, so the
                        # long read opens with what the phone was told.
                        action_block(
                            event, choice, lineup, effective.bootstrap, gaffer,
                            free_transfers=effective.free_transfers,
                            selling_prices=prices, executed=executed,
                            continuity=said, still=still,
                        ).text(),
                        table=table,
                    ),
                )
                detailed = True
            except Exception as error:  # the long read, not the week
                print(DETAILED_SKIPPED.format(reason=type(error).__name__))
        store.save_run(event.id, mode, report, decision)
        # What he learned this run, for the next one — only a week he
        # decided, and only when he recorded something (spec section 6). After
        # the save, so a crash between leaves a recorded run with no entries,
        # never entries from a run nobody recorded.
        if gaffer is not None and gaffer.source == BY_MANAGER and gaffer.record:
            try:
                write_ledger(
                    ledger_path(cfg.state_dir), news, gaffer.record,
                    gw=event.id, run=mode, now=clock, players=effective.players,
                )
            except Exception as error:  # the ledger is memory, not the week
                print(WRITE_FAILED.format(reason=type(error).__name__))
    if send:
        # The phone gets the digest — checklist, moves, the gaffer's opening
        # paragraph, a pointer at the rest. The full report just went to the
        # diary and the store, which is where the pointer sends the reader.
        digest = render_digest(
            _label(mode, drafting=solved.draft_mode),
            event, choice, lineup, effective.bootstrap, gaffer,
            free_transfers=effective.free_transfers,
            selling_prices=prices,
            standing=_standing(effective),
            calendar=calendar,
            executed=executed,
            cards=cards,
            continuity=said,
            still=still,
            bets=None if told is None else told.phone,
        )
        # The two lines the report carries that the renderer cannot know
        # about ride the digest too, under the same conditions: the accident
        # notice, because the phone must never read a broken fork as a
        # confident solver week, and the ledger's discrepancy note, which
        # fires at most once per gameweek and would otherwise live only in
        # a diary nobody reads on deadline day.
        if gaffer is None and cfg.manager_enabled and not solved.draft_mode:
            digest += f"\n{MANAGER_UNAVAILABLE}\n"
        digest += _audit_line(ledger)
        _deliver(cfg, digest)
    # What this run knew before the deadline, for scoring it afterwards: the
    # deadline run's alone, with the report it describes already saved and the
    # phone already served.
    logged = None
    if save and mode == DEADLINE_MODE and rows is not None:
        logged = _log_eval(
            cfg, clock, effective, executed, solved, gaffer, choice, chip, lineup,
            solver_chip, solver_lineup, projections, costed, xmins, rows, run_started,
            news,
        )
    # The gaffer's reasons for the long read, last of all: a short Opus
    # conversation that can take minutes, and the phone is the thing that
    # must not wait for it. The detailed report is already on disk with
    # "unavailable" in his slots; this rewrites it with his words, or leaves
    # it as it is. Only a week he decided has words of his to ask for.
    if detailed and gaffer is not None and gaffer.source == BY_MANAGER:
        reasons = _add_reasons(cfg, event, mode, gaffer)
        if told is not None and reasons is not None:
            _add_against(cfg, event, mode, told, reasons)
        # And the same record with what the reasons cost.
        if logged is not None:
            _relog_health(cfg, event, logged, gaffer, run_started)
    return report


def _run_reminder(
    cfg: Config,
    client: FplClient,
    store: Store,
    send: bool,
    save: bool,
    overtaken: Callable[[int, str], bool] | None = None,
) -> str:
    """Three hours out: solve again, diff against yesterday's solve, buzz once.

    The full report was decided earlier, with the manager in the loop; what
    is left to learn between then and the deadline is the team news, and what
    is left to do about it is small. So this run is the solver alone — the
    manager is structurally never consulted here, key or no key, because
    three hours is no time for a twenty-minute conversation and the verdict
    is already his — and its whole output is a short alert: the operative
    plan, and whether the news has moved under it.

    Whether to shout is :mod:`aigaffer.reminder_gate`'s call, never a diff's.
    Near-tied plans swap places on a breath of news or on a solve that stopped
    at its time limit, and a warning that cries wolf weekly is unread by
    October. So the stored plan's week-1 moves and chip are re-scored on
    today's board and the fresh solve must beat them by a material margin,
    with either the solver's own stored answer trailing as far (the news
    moved the solver, not just the gaffer's settled overrides) or real news
    about a man the plan plays or buys. Planned moves that no longer fit
    today's prices always shout. Real news (FPL status and chance of playing,
    deadline run against now) is listed either way. What the alert *shows*
    keeps its authority unchanged: the gaffer's stored verdict, labelled as
    the operative plan, with its own eleven, and on a loud week the fresh
    solve beside it as information in the saved alert only. The phone never
    shows a team it does not tell him to field.

    A record from before ``solver_actions`` was kept has no solver-then to
    compare, and unknowable is not changed: only news can unlock a shout over
    it. When there is no record at all — the T-18h tick was
    dropped wholesale — the fresh block goes out with a line saying there
    was nothing to check it against.

    Delivery comes before the save, which is the reverse of the full report,
    and on purpose: the reminder's whole value is the buzz. Saved first, a
    failed send would mark the reminder done and no tick would retry it;
    sent first, a send that lands and a save that then fails risks one
    duplicate buzz on the next tick, which is the cheaper failure by a
    distance. So nothing — not the history file, not the store row — is kept
    until the message went or there was nowhere to send it. The full report
    keeps save-first: its diary copy has value of its own, and a duplicate
    full report is expensive.

    The alert is written to ``state/reports/gw{n}-reminder.md`` and recorded
    in the store like any run — which is what keeps an hourly schedule
    from sending it three times — but it never touches the root ``GW{n}.md``:
    that file is the polished verdict, and a checklist overwriting it would
    demote the one document the homepage shows.

    A draft week is the one shape this alert serves badly — fifteen buys are
    not swaps, and the block would say "roll" about a squad that does not
    exist — but a draft is entered off the full report, and the reminder's
    armbands and deadline line still hold.

    The purchase ledger is maintained here too — the picks were fetched
    anyway, and a transfer made between the deadline run and this one should
    be sighted three hours out, not a week later. Its writes join the
    deliver-first dance above rather than riding ``save`` directly: the
    observation is computed in memory for the message — the solve needs the
    selling prices and the alert may need the reconciliation note — and
    persisted only after the buzz went. Persisted first, a failed send would
    leave the gameweek's snapshot written, the retrying tick would find it
    and reconcile nothing, and the discrepancy line would only ever have been
    in the buzz nobody got. The trade is the dance's usual one: a send that
    lands and a save that then dies re-observes on the next tick, which
    re-learns the same prices from the same picks.

    After "Transfers made" the yardstick is what he entered — hold, his
    armbands, his shape and bench — against a fresh solve on the squad he
    entered; the fresh side gains the bench, and a status change on the
    players he signed is news like any other. Only news about his squad can
    unlock a shout there (see :func:`_entered_gate`). Calm weeks still buzz, with
    the calm line, because silence would look like a dead VM. Both shapes are built apart
    (:func:`_against_the_full_report`, :func:`_against_the_entered_week`)
    and share everything after: the peer check, the buzz, then the save.
    """
    # The same week the full report opens with (prepare_week). A fresh
    # calendar for a fresh solve: the deadline run's was built on the board as
    # it stood at the full report, and the yardstick here is solver-then against
    # solver-now, each on its own day's calendar. The coming week's minutes
    # are the manager's to read, and the reminder never asks him, so they go
    # unread here; the lineup tables' rows are built on the model's own
    # (``week.xmins``), which they never print.
    run_started = monotonic()
    week = prepare_week(cfg, client, store)
    inputs, ledger, effective, executed = (
        week.inputs, week.ledger, week.effective, week.executed
    )
    prices, projections, calendar = week.prices, week.projections, week.calendar
    solved = solve(
        effective, projections, cfg, prices, calendar,
        prove_by=run_started + PROOF_RUN_CUTOFF_SECONDS,
    )
    event = effective.event

    if executed is None:
        report, buzz, decision = _against_the_full_report(
            effective, solved, projections, store, ledger, prices, week.xmins,
            api=inputs, state_dir=cfg.state_dir, run_started=run_started,
        )
    else:
        report, buzz, decision = _against_the_entered_week(
            effective, executed, solved, projections, store, ledger, prices, week.xmins,
            api=inputs, state_dir=cfg.state_dir, run_started=run_started,
        )
    # Last, so an ordinary week's record keeps the key order it always had.
    decision["chip_calendar"] = calendar.record() if calendar is not None else None

    # Deliver before saving — see the docstring: a buzz that failed must
    # leave has_run false so the next tick retries, and the history file
    # goes with the store row so nothing on disk claims a reminder happened
    # that nobody felt. Both shapes of the reminder share this tail.
    # The other scheduler's word first, as for every scheduled tick: the
    # solve is seconds, but the ticks are not, and a reminder felt twice is
    # the kind of text this run exists to keep short.
    if overtaken is not None and overtaken(event.id, REMINDER_MODE):
        print(OVERTAKEN)
        return report
    if send and not _deliver(cfg, buzz):
        return report
    if save:
        # The ledger's writes, now that the buzz went: the same observation
        # again, persisted this time. Written any earlier, the snapshot would
        # have marked the gameweek reconciled and a retried send would carry
        # no note (see the docstring). The real inputs, never the effective:
        # the ledger keeps the API's truth.
        observe(store, inputs.squad, inputs.players, inputs.chips_used)
        # Not _write_report: the history file goes, the root verdict stays.
        path = cfg.state_dir / "reports" / f"gw{event.id}-{REMINDER_MODE}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding="utf-8")
        store.save_run(event.id, REMINDER_MODE, report, decision)
    return report


def _against_the_full_report(
    effective: PipelineInputs,
    solved: SolveResult,
    projections: dict[int, PlayerProjection],
    store: Store,
    ledger: Observation,
    selling_prices: dict[int, int],
    xmins: dict[int, float],
    *,
    api: PipelineInputs | None = None,
    state_dir: Path | None = None,
    run_started: float | None = None,
) -> tuple[str, str, dict]:
    """The ordinary reminder: the operative plan, and whether it still stands.

    The full alert, the buzz and the decision record (bar its chip calendar,
    which the caller adds last), exactly as the reminder has always built
    them — nothing was recorded, so ``effective`` is the API's own inputs.
    ``api`` is them too, named for the "still to change" line, which reads the
    API's own picks on every path; None (a caller that predates it) is
    ``effective``.

    Whether it shouts is :func:`_full_report_gate`'s call. ``changes`` is the
    fresh plan against the verdict, the checklist he holds, so a formation or
    a bench is never measured against the solver's own day-old shape.
    ``state_dir`` is where the deadline run's snapshot is read from, for the
    news; ``run_started`` is the run's clock, for the re-scores' budget.
    """
    event = effective.event
    # The same reading of the solve the full report would make without a
    # manager: the week-1 chip off the path, and on a free-hit week the
    # temporary eleven that chip actually fields.
    chip = played_chip(solved.choice, None)
    lineup = _fielded_lineup(
        chip, solved.choice, solved.lineup, effective.players, projections, event.id
    )
    fresh = plan_actions(solved.choice, lineup, chip, effective.players)
    record = store.decision(event.id, DEADLINE_MODE)
    stored = _stored_actions(record)
    # Solver-then, when the record is new enough to carry it. None is a
    # legacy record, and unknowable is not changed.
    solver_then = None if record is None else record.get("solver_actions")
    changes = {} if stored is None else diff_actions(stored, fresh)
    # The eleven the deadline verdict planned, derived from its record: the
    # eleven every text over a stored plan shows.
    planned = _recorded_lineup(record, effective.players)
    gate = None if stored is None else _full_report_gate(
        effective, solved, projections, stored, solver_then, fresh, planned,
        selling_prices, state_dir, run_started,
    )
    # One set of rows for both texts, so the calm buzz stays the alert.
    rows = _lineup_rows(effective, projections, xmins, selling_prices, planned, lineup)
    # What he still has to change from the team he last entered, against the
    # operative plan: the verdict and its eleven, or the fresh solve when
    # there was no full report. One line for the alert and the buzz alike.
    operative, fielded = (fresh, lineup) if stored is None else (stored, planned)
    still = _still_line(
        effective if api is None else api, fielded, operative["chip"],
        pending=_pending(operative),
    )

    report = render_reminder(
        event, fresh, stored, changes, effective.bootstrap,
        selling_prices=selling_prices,
        standing=_standing(effective),
        free_transfers=effective.free_transfers,
        planned=planned,
        fresh_lineup=lineup,
        rows=rows,
        still=still,
        gate=gate,
    )
    # The buzz is the digest — one checklist, what moved, a pointer — and on
    # the calm weeks it is the alert itself, byte for byte. The audit line
    # rides both: the phone is where a bank discrepancy has to be seen.
    buzz = render_reminder_digest(
        event, fresh, stored, changes, effective.bootstrap,
        selling_prices=selling_prices,
        standing=_standing(effective),
        free_transfers=effective.free_transfers,
        planned=planned,
        fresh_lineup=lineup,
        rows=rows,
        still=still,
        gate=gate,
    )
    report += _audit_line(ledger)
    buzz += _audit_line(ledger)
    decision = {
        "mode": REMINDER_MODE,
        "event": event.id,
        "actions": fresh,
        "full_report_plan": stored,
        "full_report_solver_plan": solver_then,
        "changes": changes,
        "size": None if gate is None else gate.record(),
    }
    return report, buzz, decision


def _against_the_entered_week(
    effective: PipelineInputs,
    executed: Executed,
    solved: SolveResult,
    projections: dict[int, PlayerProjection],
    store: Store,
    ledger: Observation,
    selling_prices: dict[int, int],
    xmins: dict[int, float],
    *,
    api: PipelineInputs | None = None,
    state_dir: Path | None = None,
    run_started: float | None = None,
) -> tuple[str, str, dict]:
    """The reminder after "Transfers made": what he entered against a fresh look.

    The baseline is a hold with his armbands, and the shape and bench of the
    verdict he entered. The fresh side is a solver-only solve on the squad he
    entered — with the bench, so a reordered bench is news — and, on a free
    hit he entered, a fresh pick of eleven and armbands over the team he
    built, since that team is fixed now and only its use can move.

    What the alert *shows* as operative is the baseline; what it *measures*
    the news with is the solver's side of the verdict he entered
    (:func:`_entered_yardstick`), like against like as the ordinary reminder
    measures it, so an armband or bench the gaffer overruled at the full report is not
    news now. On a free hit he entered, the fresh solve's moves are dropped:
    they are moves to the standing squad, which he cannot touch this week.

    Whether it shouts is :func:`_entered_gate`'s call; ``changes`` is the
    fresh look against what he entered, the checklist he holds.
    """
    event = effective.event
    players = effective.players
    chip = played_chip(solved.choice, None, executed)
    if chip == FREE_HIT and executed.freehit_squad:
        positions = {pid: player.element_type for pid, player in players.items()}
        gw_xp = {
            pid: projection.per_gw.get(event.id, 0.0)
            for pid, projection in projections.items()
        }
        lineup = pick_lineup(
            executed.freehit_squad, positions, gw_xp,
            attacking_evs(projections, event.id),
        )
    else:
        lineup = _fielded_lineup(
            chip, solved.choice, solved.lineup, players, projections, event.id
        )
    fresh = plan_actions(solved.choice, lineup, chip, players, with_bench=True)
    if executed.chip == FREE_HIT:
        fresh["transfers"] = []
    # The verdict he entered, read back; a row that names none (it never
    # should) leaves its shape and bench unknowable rather than costing the
    # buzz.
    record = None
    if executed.verdicts:
        mode, ts = executed.verdicts[-1]
        record = store.decision_at(event.id, mode, ts)
    baseline = _entered_actions(executed, record)
    yardstick = _entered_yardstick(executed, record)
    changes = diff_actions(baseline, fresh)

    entered = _entered_lineup(executed, record, players)
    gate = _entered_gate(
        effective, executed, solved, projections, baseline, fresh, entered,
        state_dir, run_started,
    )
    # His entry against the team the API still shows: the moves he recorded
    # are applied in-slot, so the line is what is left to set. ``api`` is the
    # fetch before his week was laid over it; the effective squad's positions
    # are made up. With no ``api`` there is nothing honest to read: no line.
    still = (
        None
        if api is None
        else _still_line(api, entered, baseline["chip"], executed=executed)
    )
    shared = dict(
        selling_prices=selling_prices,
        standing=_standing(effective),
        free_transfers=effective.free_transfers,
        entered_lineup=entered,
        fresh_lineup=lineup,
        rows=_lineup_rows(effective, projections, xmins, selling_prices, entered, lineup),
        still=still,
        gate=gate,
    )
    report = render_entered_reminder(
        event, executed, baseline, fresh, changes, effective.bootstrap, **shared
    )
    buzz = render_entered_reminder(
        event, executed, baseline, fresh, changes, effective.bootstrap,
        digest=True, **shared,
    )
    report += _audit_line(ledger)
    buzz += _audit_line(ledger)
    decision = {
        "mode": REMINDER_MODE,
        "event": event.id,
        "actions": fresh,
        "full_report_plan": baseline,
        "full_report_solver_plan": yardstick,
        "changes": changes,
        "size": gate.record(),
        "executed_from": executed.verdicts,
    }
    return report, buzz, decision


def _full_report_gate(
    effective: PipelineInputs,
    solved: SolveResult,
    projections: dict[int, PlayerProjection],
    stored: dict,
    solver_then: dict | None,
    fresh: dict,
    planned: Lineup | None,
    selling_prices: dict[int, int] | None,
    state_dir: Path | None,
    run_started: float | None,
) -> Gate:
    """Whether the ordinary reminder shouts, and what it says (see
    :mod:`aigaffer.reminder_gate`).

    The news first, for every man the verdict fields, benches, buys or sells.
    Then whether the verdict's moves still fit today's prices, and whether
    its planned buys are still on today's board: a buy with news who has left
    it cannot be re-scored, and that is the shout. Either way no solve is
    spent. Otherwise the size test, on the fresh solve's own board.
    """
    players = effective.players
    then_rows = _deadline_rows(state_dir, effective.event.id)
    sales, buys = _pending(stored)
    items, missing = reminder_gate.news_items(
        reminder_gate.roles(planned, buys=buys, sales=sales), then_rows, players
    )
    fresh_key, verdict_key = reminder_gate.key_of(fresh), reminder_gate.key_of(stored)
    fresh_net, fresh_proven = _net_of(solved)
    short = None
    if stored["chip"] != FREE_HIT and effective.squad is not None:
        short = reminder_gate.afford(
            effective.squad.player_ids, effective.squad.bank, sales, buys,
            players, selling_prices,
        )
    if short is not None:
        gate = Gate(
            trigger=reminder_gate.UNAFFORDABLE, shout=True,
            bar=reminder_gate.bar_for(fresh_key[2], verdict_key[2]),
            fresh=fresh_net, fresh_proven=fresh_proven, afford=short,
            rises=[
                (pid, row["pr"], players[pid].now_cost)
                for pid in buys
                if (row := (then_rows or {}).get(pid)) and players[pid].now_cost > row["pr"]
            ],
        )
    elif blocked := _blocked(buys, items, solved.board):
        gate = Gate(
            trigger=reminder_gate.BLOCKED, shout=True,
            bar=reminder_gate.bar_for(fresh_key[2], verdict_key[2]),
            fresh=fresh_net, fresh_proven=fresh_proven, blocked=blocked,
        )
    else:
        gate = reminder_gate.size_up(
            fresh=fresh_net, fresh_proven=fresh_proven,
            fresh_key=fresh_key, verdict_key=verdict_key,
            solver_key=reminder_gate.key_of(solver_then),
            news_arm=reminder_gate.news_arm(items),
            rescore=_rescorer(solved.board),
            room=_room(run_started),
        )
    return _with_news(
        gate, items, missing, planned, players, projections, effective.event.id, stored["chip"]
    )


def _entered_gate(
    effective: PipelineInputs,
    executed: Executed,
    solved: SolveResult,
    projections: dict[int, PlayerProjection],
    baseline: dict,
    fresh: dict,
    entered: Lineup | None,
    state_dir: Path | None,
    run_started: float | None,
) -> Gate:
    """Whether the reminder after "Transfers made" shouts.

    His entry is a hold on the squad he entered, so his solver side scores
    the same as he does, and size alone would re-open the settled argument:
    a free transfer left over, on model minutes, can rate buying back a man
    the gaffer sold on his own call. So it shouts only on a material gain
    **and** news about his squad. A free hit he entered is calm: its team is
    fixed, and the news lines with the re-pick advice are what can still
    help.
    """
    players = effective.players
    items, missing = reminder_gate.news_items(
        reminder_gate.roles(entered), _deadline_rows(state_dir, effective.event.id),
        players, arrivals=executed.arrival_status,
    )
    fresh_net, fresh_proven = _net_of(solved)
    if executed.chip == FREE_HIT:
        gate = Gate(
            trigger=reminder_gate.CALM, shout=False, bar=reminder_gate.MATERIAL_GAIN,
            fresh=fresh_net, fresh_proven=fresh_proven,
        )
    else:
        gate = reminder_gate.size_up(
            fresh=fresh_net, fresh_proven=fresh_proven,
            fresh_key=reminder_gate.key_of(fresh),
            verdict_key=reminder_gate.key_of(baseline),
            solver_key=None,
            news_arm=bool(items),
            rescore=_rescorer(solved.board),
            room=_room(run_started),
        )
    return _with_news(
        gate, items, missing, entered, players, projections, effective.event.id, baseline["chip"]
    )


def _with_news(
    gate: Gate,
    items: list[reminder_gate.NewsItem],
    missing: list[int],
    lineup: Lineup | None,
    players: dict[int, Player],
    projections: dict[int, PlayerProjection],
    event_id: int,
    chip: str,
) -> Gate:
    """The gate with its news lines, the re-pick advice and the window."""
    if missing:
        print(NEWS_UNREAD.format(count=len(missing)))
    gate.news, gate.missing = items, missing
    gate.news_lines = [news_line(item, players) for item in items]
    gate.advice = _advice(items, lineup, players, projections, event_id, chip)
    gate.events = projected_events(projections)
    return gate


def _advice(
    items: list[reminder_gate.NewsItem],
    lineup: Lineup | None,
    players: dict[int, Player],
    projections: dict[int, PlayerProjection],
    event_id: int,
    chip: str,
) -> list[str]:
    """The plan's own re-pick for each doubtful starter or armband, in words.

    The same fifteen, with every other starter held, picked again on today's
    numbers by the picker the deadline run used: the moves and chip he is told
    to play, nothing foreign (:func:`aigaffer.reminder_gate.repick_advice`).
    ``chip`` is the plan's, so a Triple Captain week says the chip moves with
    the armband. Never raises: advice is a line, not the text it rides on.
    """
    if lineup is None or not any(item.doubtful for item in items):
        return []
    try:
        fifteen = [*lineup.xi, *lineup.bench]
        positions = {pid: players[pid].element_type for pid in fifteen}
        gw_xp = {
            pid: projections[pid].per_gw.get(event_id, 0.0) if pid in projections else 0.0
            for pid in fifteen
        }
        by_id = {item.pid: item for item in items}
        found = reminder_gate.repick_advice(
            items, lineup, positions, gw_xp, attacking_evs(projections, event_id)
        )
        return [
            advice_line(
                pid, replaced, armbands, players,
                out=by_id[pid].now_status in reminder_gate.OUT_STATUSES,
                vice_only=armbands is not None and armbands[0] == lineup.captain,
                chip=chip,
            )
            for pid, replaced, armbands in found
        ]
    except Exception as error:  # a line, never the text it rides on
        print(RESCORE_SKIPPED.format(reason=f"advice {type(error).__name__}"))
        return []


def _blocked(
    buys: list[int], items: list[reminder_gate.NewsItem], board: dict | None
) -> list[int]:
    """Planned buys with a news line who are off today's board, by id.

    The solver's pool takes only men listed available (see
    :func:`~aigaffer.solver.optimizer.candidate_pool`), so a buy flagged since
    the deadline is not on the board and a re-score pinned to him is
    infeasible. Off the board with no news is the pool's own churn, and the
    size test's unscored calm handles it.
    """
    flagged = {item.pid for item in items} & set(buys)
    if board is None or not flagged:
        return []
    try:
        # The window's own pool, built as the window builds it.
        on_board = set(
            candidate_pool(
                board["players"], board["projections"], board["current_squad"],
                limit=multiweek.CANDIDATES_PER_POSITION,
            )
        )
    except Exception as error:  # the check, never the reminder
        print(RESCORE_SKIPPED.format(reason=f"pool {type(error).__name__}"))
        return []
    return sorted(pid for pid in flagged if pid not in on_board)


def _deadline_rows(state_dir: Path | None, event_id: int) -> dict[int, dict] | None:
    """The deadline run's snapshot rows, for the news: None when there is no
    snapshot, or it cannot be read. Unknown is not news."""
    if state_dir is None:
        return None
    try:
        snapshot = load_snapshot(state_dir, event_id, DEADLINE_MODE)
    except Exception as error:  # a missing snapshot costs the news lines only
        print(RESCORE_SKIPPED.format(reason=f"snapshot {type(error).__name__}"))
        return None
    return None if snapshot is None else snapshot.get("players")


def _net_of(solved: SolveResult) -> tuple[float, bool | None]:
    """The fresh solve's window net, and whether its solve was proven (None
    for a plan with no window path)."""
    path = solved.choice.path
    return solved.choice.objective, None if path is None else bool(path.proven)


def _rescorer(board: dict | None) -> Callable[[Key, bool], Rescore | None]:
    """A week-1 decision re-solved on ``board``: the moves and chip pinned,
    weeks 2+ free, as :func:`_replan` re-plans around a decision taken.
    None when there is no board, the pin is infeasible, or the solve fails."""

    def rescore(key: Key, retry: bool) -> Rescore | None:
        if board is None:
            return None
        ins, outs, chip = key
        started = monotonic()
        try:
            answer = solve_window(
                board,
                pin_chip=(chip, True),
                moves=(sorted(ins), sorted(outs)),
                time_limit=PROOF_TIME_LIMIT if retry else REPLAN_TIME_LIMIT,
                label="reminder re-score",
            )
        except Exception as error:  # the re-score, never the reminder
            print(RESCORE_SKIPPED.format(reason=type(error).__name__))
            return None
        if answer is None:
            return None
        plan, path = answer
        return Rescore(net=plan.objective, proven=bool(path.proven), seconds=monotonic() - started)

    return rescore


def _room(run_started: float | None) -> Callable[[], bool]:
    """Whether a re-score at its longest limit, with the model build's margin
    on top (as the proof budgets it), still fits the run's budget."""
    if run_started is None:
        return lambda: True
    return lambda: (
        monotonic() + PROOF_TIME_LIMIT + PROOF_MARGIN <= run_started + RESCORE_BY_SECONDS
    )


def _still_line(
    inputs: PipelineInputs,
    lineup: Lineup | None,
    chip: str,
    *,
    pending: tuple[Iterable[int], Iterable[int]] = ((), ()),
    executed: Executed | None = None,
) -> str | None:
    """What is still to change from the team he last entered, or None. Never
    raises.

    ``inputs`` are the API's own, never the effective: the carried team is
    the picks as FPL served them (auto-subs undone) and the chip history as
    it stands, before any recorded week is laid over them. ``lineup`` and
    ``chip`` are the operative plan's; ``pending`` its moves still to make,
    as out and in ids; ``executed`` the week he recorded, whose moves are
    already made and whose chip, if any, is already played. No request: the
    picks and the chips were fetched by :func:`prepare_week`.
    """
    try:
        made = ((), ()) if executed is None else (
            executed.transfers_out, executed.transfers_in
        )
        return still_to_change(
            carried_team(inputs.squad, inputs.event.id, inputs.chips_used),
            lineup,
            chip,
            inputs.players,
            pending=pending,
            made=made,
            chip_entered=executed is not None and executed.chip == chip != NO_CHIP,
        )
    except Exception as error:  # a line, never the text it rides on
        print(STILL_SKIPPED.format(reason=type(error).__name__))
        return None


def _pending(actions: dict) -> tuple[list[int], list[int]]:
    """An actions dict's moves as out and in ids. Its ``[out, in]`` pairs are
    presentational, so only the two sets are read."""
    pairs = actions.get("transfers") or []
    return [out for out, _ in pairs], [bought for _, bought in pairs]


def _lineup_rows(
    effective: PipelineInputs,
    projections: dict[int, PlayerProjection],
    xmins: dict[int, float],
    prices: dict[int, int] | None,
    *lineups: Lineup | None,
) -> dict[int, dict]:
    """The player rows a reminder's lineup tables read, for every man on show.

    Every eleven and bench the text can print, planned or entered and fresh,
    so the full alert and its buzz are handed the same rows and the calm buzz
    stays the alert byte for byte. A lineup that cannot be rebuilt is None
    and adds nobody. :func:`player_rows` is total, so a man who has dropped
    out of the projections prints his name alone and costs nothing.

    The numbers are this run's fresh projections, the stored lineup's
    included: the honest figure at this moment, and the one the reminder's
    diff is read on. So a calm reminder's table can show a bench player
    out-projecting a starter, and figures that differ from the digest's
    (which read the gaffer's minutes) and from the Week plan's snapshot. That
    is expected, not a bug: the calm reminder compares formation, armbands,
    chip and transfers, never the eleven, and the gaffer's override at the
    full report is by design not news.
    """
    ids = {
        pid
        for lineup in lineups
        if lineup is not None
        for pid in [*lineup.xi, *lineup.bench]
    }
    return player_rows(
        bootstrap=effective.bootstrap,
        fixtures=effective.fixtures,
        projections=projections,
        xmins=xmins,
        ids=ids,
        selling_prices=prices,
    )


def _recorded_lineup(
    record: dict | None, players: dict[int, Player]
) -> Lineup | None:
    """The eleven a deadline verdict planned, rebuilt from its decision record.

    Records gain nothing for this: the lineup is derived. The standing fifteen
    after the verdict is ``squad_before`` less ``transfers_out`` plus
    ``transfers_in``; the bench is the record's own, in substitution order; the
    eleven is what is left, sorted by id, since the record keeps no order for
    it. On a free-hit week the record carries the temporary fifteen
    (``freehit_squad``), and that is what is fielded — the standing squad
    reverts and is not the team the owner takes to the deadline. The eleven is
    still the fifteen less the record's bench, never ``freehit_xi``: that is
    the MILP's one-week eleven, whose bench can differ from the picker's by a
    player.

    Used by the T-3h reminder, whose calm text shows the plan he was already
    told rather than a fresh pick. It never raises: a record written before a
    key existed, or one that does not add up (an eleven that is not eleven, a
    bench that is not four, an armband outside the eleven, a player the board
    no longer lists) returns None, and the text leaves the block out rather
    than showing a lineup nobody can field.
    """
    if not record:
        return None
    # A free hit with no temporary team on record: the standing squad is not
    # what he fields, and a block headed "free hit team" over it would lie.
    if record.get("chip") == FREE_HIT and not (
        record.get("freehit_xi") and record.get("freehit_squad")
    ):
        return None
    bench = record.get("bench")
    captain, vice = record.get("captain"), record.get("vice")
    try:
        if record.get("freehit_xi") and record.get("freehit_squad"):
            # The temporary fifteen less the record's own bench. The record's
            # freehit_xi is the MILP's one-week eleven, but its bench and
            # armbands come from the lineup picker over the same fifteen, and
            # the two can differ by a player: one source keeps them whole.
            xi = sorted(set(record["freehit_squad"]) - set(bench))
        else:
            squad = (
                set(record["squad_before"])
                - set(record["transfers_out"])
                | set(record["transfers_in"])
            )
            xi = sorted(squad - set(bench))
        bench = list(bench)
    except (KeyError, TypeError):
        return None
    return _checked_lineup(xi, bench, captain, vice, players)


def _entered_lineup(
    executed: Executed, record: dict | None, players: dict[int, Player]
) -> Lineup | None:
    """The eleven he entered, for the reminder after "Transfers made".

    The fifteen is the recorded free-hit squad on a free hit, else the squad
    after his moves; the bench comes from the verdict he entered (``record``),
    since that is the order he was told; the eleven is the fifteen less that
    bench, free hit or not (the row's ``freehit_xi`` is not used) — and the
    armbands are his. Anything missing or inconsistent returns None, and the
    text leaves the block out: never a reason to cost the buzz.
    """
    bench = None if record is None else record.get("bench")
    if not bench:
        return None
    free_hit = executed.chip == FREE_HIT
    if free_hit and not executed.freehit_squad:
        return None  # a free hit with no team on record: nothing true to show
    fifteen = executed.freehit_squad if free_hit else executed.squad_after
    if not fifteen:
        return None
    # Always the fifteen less the verdict's own bench, free hit or not: the
    # row's freehit_xi is only copied from the record and is the MILP's
    # eleven, which can differ from the bench the picker chose by a player.
    xi = sorted(set(fifteen) - set(bench))
    return _checked_lineup(xi, list(bench), executed.captain, executed.vice, players)


def _checked_lineup(
    xi: list[int],
    bench: list[int],
    captain: int | None,
    vice: int | None,
    players: dict[int, Player],
) -> Lineup | None:
    """A lineup, or None when it could not be fielded as it stands: not
    eleven distinct players and four on the bench, an armband off the eleven,
    or a name the board does not list (the sheet needs their positions)."""
    everyone = [*xi, *bench]
    if (
        len(xi) != 11
        or len(bench) != 4
        or len(set(everyone)) != 15
        or captain not in xi
        or vice not in xi
        or not all(pid in players for pid in everyone)
    ):
        return None
    return Lineup(xi=xi, captain=captain, vice=vice, bench=bench)


def _entered_actions(executed: Executed, record: dict | None) -> dict:
    """What he entered, in the actions shape: a hold — the moves are made —
    with his armbands, his chip, and the recorded verdict's shape and bench.
    A record that has gone missing leaves those two unknowable, and the diff
    skips what it cannot know."""
    return {
        "transfers": [],
        "captain": executed.captain,
        "vice": executed.vice,
        "chip": executed.chip,
        "formation": None if record is None else record.get("formation"),
        "bench": None if record is None else record.get("bench"),
    }


def _entered_yardstick(executed: Executed, record: dict | None) -> dict:
    """The verdict he entered, solver-side: what the reminder diffs against.

    A hold, with the chip, armbands, shape and bench the *solver* gave that
    verdict before the gaffer touched it (``solver_actions`` and
    ``solver_bench``) — the fresh side is a solver alone, and only solver
    against solver can mean the news moved: a solver chip the gaffer
    overruled at the full report is not news now. A record without them (gone, or
    written before they were kept) leaves them None, and the diff skips
    what it cannot know.

    The one exception is a chip he entered. It is played, and the fresh
    side reports it whatever the solver now wants (:func:`played_chip`), so
    it cannot move; measured against a solver "none" it would cry "Chip
    changed" all week. Entered against entered, it never does.
    """
    solver = {} if record is None else record.get("solver_actions") or {}
    return {
        "transfers": [],
        "captain": solver.get("captain"),
        "vice": solver.get("vice"),
        "chip": executed.chip if executed.chip != NO_CHIP else solver.get("chip"),
        "formation": solver.get("formation"),
        "bench": None if record is None else record.get("solver_bench"),
    }


def _selling_prices(
    ledger: Observation, executed: Executed | None, effective: PipelineInputs
) -> dict[int, int]:
    """What each man in the effective squad sells for, for every reader but
    the ledger.

    The ledger reads the real picks, so before the deadline a signing the
    owner entered is not in it, and every consumer would fall back to his
    listed price — a riser sold for the whole of his rise, which the game
    never pays. Laid over the ledger's answer here, once, at the half-the-
    rise price his recorded purchase earns (:func:`aigaffer.ledger.selling_price`,
    which "Transfers made" prices a resale with too). The ledger's own dict
    is never touched, and with nothing recorded it comes back as it is.
    """
    if executed is None:
        return ledger.selling_prices
    return {
        **ledger.selling_prices,
        **{
            pid: selling_price(executed.buy_prices[pid], effective.players[pid].now_cost)
            for pid in executed.transfers_in
            if pid in executed.buy_prices and pid in effective.players
        },
    }


def _audit_line(ledger: Observation) -> str:
    """The reconciliation note as the report carries it, or nothing.

    One line, appended after everything else the same way the
    manager-unavailable notice is: the ledger fires it at most once per
    gameweek (see :func:`aigaffer.ledger.observe`), and whichever run is
    first past the roll — scout, deadline or reminder — is the report that
    says it.
    """
    return f"\n{ledger.note}\n" if ledger.note else ""


def plan_actions(
    choice: Plan,
    lineup: Lineup,
    chip: str,
    players: dict[int, Player],
    *,
    with_bench: bool = False,
) -> dict:
    """A decided week reduced to the actions a person enters.

    The shape both sides of the reminder's comparison speak: ``transfers`` as
    ``[out, in]`` pairs for the checklist to print as swap lines, the
    armbands, the chip (``"none"`` for most weeks) and the formation. The
    pairing is presentational — both id lists arrive sorted, so which sale
    lines up with which signing means nothing, and the FPL app takes sells
    and buys as two separate lists anyway; :func:`diff_actions` reads them as
    two sets for exactly that reason. Ids and one string, no names — names
    are the renderer's job and would age worse than ids do. This is also the
    shape the deadline record keeps under ``solver_actions`` and the
    reminder's own decision record keeps under ``actions``.

    ``with_bench`` adds the bench in substitution order, for the reminder
    after "Transfers made" alone; every other caller's shape is unchanged.
    """
    actions = {
        "transfers": [
            [out, bought]
            for out, bought in zip(choice.transfers_out, choice.transfers_in)
        ],
        "captain": lineup.captain,
        "vice": lineup.vice,
        "chip": chip,
        "formation": formation(lineup, players),
    }
    if with_bench:
        # Only the reminder after "Transfers made" asks for it: a bench he
        # entered is part of what he entered, while an ordinary week's
        # records never kept one and must diff as they always have.
        actions["bench"] = lineup.bench
    return actions


def _stored_actions(record: dict | None) -> dict | None:
    """The full report's decision record, reduced to the same actions shape.

    None in, None out: a record that does not exist is a comparison that
    cannot be made, and the reminder says so rather than inventing one. The
    reads are forgiving — ``get`` with the field absent meaning absent —
    because the record was written by whatever version of the pipeline ran a
    day ago, and a field this branch added (``formation``) is missing from
    every record before it. :func:`diff_actions` treats a missing field as
    unknowable rather than changed.

    ``chip`` is the one field a missing value maps to ``"none"`` for instead
    of to unknowable, and the asymmetry is deliberate. A chip-less record
    predates this branch by whole phases — written before the pipeline
    recorded chips at all, which is also before it could play one — so
    "none" is that record's truth, not a guess. A wrong "none" could only
    ever shout on a chip week against a record that cannot exist in
    practice, where a missing formation or solver plan belongs to weeks that
    really were played and decided; those are unknowable, this is known.
    """
    if record is None:
        return None
    return {
        "transfers": [
            [out, bought]
            for out, bought in zip(
                record.get("transfers_out") or [], record.get("transfers_in") or []
            )
        ],
        "captain": record.get("captain"),
        "vice": record.get("vice"),
        "chip": record.get("chip") or NO_CHIP,
        "formation": record.get("formation"),
    }


def diff_actions(stored: dict, fresh: dict) -> dict:
    """What the fresh plan would change from a stored one, machine-readably.

    The reminder hands this the operative plan (the gaffer's verdict, or what
    he entered) and its own fresh solve, so the lines it prints measure from
    the checklist he holds. It no longer decides whether the reminder shouts:
    a near tie differs on every field and is not news. That is
    :mod:`aigaffer.reminder_gate`'s call, and this diff is printed only when
    the gate says so.

    Sells and buys are compared as two independent sets, never as pairs: the
    ``[out, in]`` pairing in the actions dict is presentational (both lists
    arrive sorted, so the pairs say nothing about which sale funds which
    signing), and read as pairs a plan that swapped one sale would come back
    as two dropped and two added moves naming a sale that never changed.
    The keys are ``sells_added``/``sells_dropped`` and
    ``buys_added``/``buys_dropped`` — added is what the fresh solve wants
    and the stored one did not, dropped the other way about — each a sorted
    list of player ids, which is also how the FPL app takes them. The scalar
    fields — ``captain``, ``vice``, ``chip``, ``formation`` — come back as
    ``[before, after]`` pairs, and a field that is None on either side is
    skipped: an old record that never kept the formation is a record with
    less in it, not a plan that changed shape. ``bench`` is compared too,
    and like the formation only when both sides kept it — which only the
    reminder after "Transfers made" does.

    Decided here, once: the reminder's message and its decision record both
    read this dict, so they cannot disagree about what differs.
    """
    diff: dict = {}
    for side, place in (("sells", 0), ("buys", 1)):
        then = {pair[place] for pair in stored["transfers"]}
        now = {pair[place] for pair in fresh["transfers"]}
        if added := sorted(now - then):
            diff[f"{side}_added"] = added
        if dropped := sorted(then - now):
            diff[f"{side}_dropped"] = dropped
    for field_name in ("captain", "vice", "chip", "formation", "bench"):
        before, after = stored.get(field_name), fresh.get(field_name)
        if before is not None and after is not None and before != after:
            diff[field_name] = [before, after]
    return diff


@dataclass
class PreparedWeek:
    """The week every run starts from, before anything is decided about it.

    ``inputs`` are the API's truth and are read by the ledger alone — both of
    its calls — so it never records a virtual purchase or a virtual squad.
    ``effective`` is that truth with the owner's recorded week laid over it
    (:func:`aigaffer.executed.apply_executed`): the same object as ``inputs``
    when nothing is recorded, and what everything else reads — projections,
    calendar, solve, gaffer, briefing and every renderer. ``executed`` is the
    row that was laid over, or None.

    ``prices`` is what each man in the effective squad sells for
    (:func:`_selling_prices`). ``strengths`` is the run's one fit of the team
    strengths, read by every projection the run makes. ``xmins`` and
    ``projections`` are the coming week's, on whatever minute overrides the
    caller handed in; ``calendar`` is built on the model's own minutes and is
    None when no chip is held or the single-week planner is answering.
    """

    inputs: PipelineInputs
    ledger: Observation
    effective: PipelineInputs
    executed: Executed | None
    prices: dict[int, int] | None
    strengths: TeamStrengths | None
    xmins: dict[int, float]
    projections: dict[int, PlayerProjection]
    calendar: ChipCalendar | None


def prepare_week(
    cfg: Config,
    client: FplClient,
    store: Store,
    *,
    executed_for: Callable[[int], Executed | None] | None = None,
    minute_overrides: dict[int, float] | None = None,
) -> PreparedWeek:
    """Fetch, price, overlay and project the coming week: every run's opening.

    One function for the three things that open with it — the full report
    (:func:`run_pipeline`), the T-3h reminder (:func:`_run_reminder`) and the
    chip what-if (:mod:`aigaffer.whatif_handler`) — so a what-if can never be
    a question about a different week from the report beside it.

    The ledger is observed without persisting: a run persists it later, after
    whatever it delivers (see each caller), and a what-if never does.

    ``executed_for`` reads the owner's recorded week by gameweek, and is
    called exactly once — memoised here, then handed to the fetch, whose
    history pool needs the row before this function has seen the gameweek.
    Left None it is ``store.executed``. A what-if passes a reader over the row
    it read under the state lock, so the fetch and the overlay see one row.

    ``minute_overrides`` reach the coming week's projections and nothing
    else: the calendar builds projections of its own on the model's minutes
    (:func:`_calendar`), because his minutes are for Saturday and the
    calendar prices weeks months out. None — every scheduled run — is the
    model's minutes, as before.
    """
    read = executed_for if executed_for is not None else store.executed
    rows: dict[int, Executed | None] = {}

    def once(gw: int) -> Executed | None:
        if gw not in rows:
            rows[gw] = read(gw)
        return rows[gw]

    inputs = fetch_inputs(cfg, client, executed_for=once)
    # Priced now, persisted by the caller: the ledger's one reconciliation
    # line per gameweek fires on the first run to see the squad, and a run
    # that withheld or failed to send would have spent it on nothing.
    ledger = observe(
        store, inputs.squad, inputs.players, inputs.chips_used, persist=False
    )
    effective, executed = apply_executed(inputs, once(inputs.event.id))
    prices = _selling_prices(ledger, executed, effective)
    # One fit of the team strengths a run, read by every projection the run
    # makes: the week's, the calendar's and each of the gaffer's re-solves.
    strengths = _strengths(effective, cfg)
    xmins, projections = build_projections(
        effective, cfg, minute_overrides, strengths=strengths
    )
    # The chip calendar, once a run and before the solve it shapes; a
    # re-solve on the gaffer's minutes is judged against this same one.
    calendar = _calendar(effective, cfg, projections, prices, strengths=strengths)
    return PreparedWeek(
        inputs=inputs,
        ledger=ledger,
        effective=effective,
        executed=executed,
        prices=prices,
        strengths=strengths,
        xmins=xmins,
        projections=projections,
        calendar=calendar,
    )


def fetch_inputs(
    cfg: Config,
    client: FplClient,
    store: Store | None = None,
    *,
    executed_for: Callable[[int], Executed | None] | None = None,
) -> PipelineInputs:
    """Ask the API everything the run needs, once.

    This is the only stage that talks to the network, so everything after it
    can be re-run for free. The histories are the expensive part — a request
    per player — and the bootstrap and the picks are asked for first because
    they are what decides whose history is worth asking for.

    The histories are also cut down to the matches that have been played
    before they are handed on: what the API serves includes fixtures that have
    only been *entered*, and reading those as a season is the whole of the
    bug :func:`_played` exists to fix. That is why the fixtures are asked for
    ahead of the histories rather than after them — they are what the cut is
    made against.

    The owner's recorded week (:mod:`aigaffer.executed`) is read for one
    thing here, its signings joining the history pool, and through
    ``executed_for`` when it is given — a reader keyed by gameweek, which is
    how :func:`prepare_week` reads the row once a run, and how a what-if
    hands in the row it read under the state lock — else through ``store``.
    The backtest and most tests pass neither.
    """
    bootstrap = client.bootstrap()
    event = bootstrap.next_event()
    if event is None:
        raise PipelineError("the API has no gameweek ahead")
    _warn_if_cost_changes_missing(bootstrap)
    _warn_if_chip_rules_gap(bootstrap)
    _warn_if_signals_missing(bootstrap)

    players = {player.id: player for player in bootstrap.elements}
    squad = _current_squad(client, cfg.team_id, bootstrap)
    # Asked for once and read twice: the free-transfer sum spends it here and
    # the manager's chip panel spends it later, and the entry endpoints do not
    # answer at all for a manager who has no squad.
    chips_used = [] if squad is None else client.chips_used(cfg.team_id)
    # In the week after a free hit the current picks are the chip's one-week
    # team; the squad the coming deadline starts from is the one that reverts.
    squad = owned_squad(client, cfg.team_id, squad, chips_used)
    free_transfers = _free_transfers(client, cfg.team_id, squad, event, chips_used)

    # The fixtures come before the histories now, because the histories are cut
    # against them: a history row names the match it belongs to, and only
    # /fixtures/ says whether that match has been played.
    fixtures = client.fixtures()
    held = [] if squad is None else squad.player_ids
    # A signing the owner has recorded for this gameweek is in the squad later
    # stages solve from, and outside the API's picks: without his history he
    # projects at zero and the solve's first instinct is to sell him. So is a
    # recorded free-hit team, whose eleven is fielded this week.
    reader = executed_for if executed_for is not None else (
        store.executed if store is not None else None
    )
    if reader is not None:
        row = reader(event.id)
        if row is not None:
            held = [*held, *row.transfers_in, *(row.freehit_squad or [])]
    summaries = {pid: _summary(client, pid) for pid in history_pool(players, held)}
    fetched = {pid: history for pid, (history, _) in summaries.items()}
    histories = _played(fetched, bootstrap, fixtures)
    _warn_if_emptied(fetched, histories)
    priors = {
        pid: prior
        for pid, (_, past) in summaries.items()
        if (prior := season_prior(past)) is not None
    }

    return PipelineInputs(
        bootstrap=bootstrap,
        fixtures=fixtures,
        event=event,
        squad=squad,
        free_transfers=free_transfers,
        histories=histories,
        players=players,
        chips_used=chips_used,
        prior_minutes=priors,
    )


class _Unfitted(Enum):
    """What ``build_projections`` is handed when nobody fitted the team
    strengths for it: fit them here. Not None, because None is an answer — the
    switch off, or a fit that failed and said so — and a caller who already
    has it must not pay for a second fit, or print a second failure line, to
    be told it again. A one-member enum rather than a bare ``object()`` so the
    hint can name it: ``TeamStrengths | None | _Unfitted`` says all three
    things a caller may pass, where ``object`` in the union would swallow the
    other two."""

    UNFITTED = "unfitted"


_UNFITTED = _Unfitted.UNFITTED


def _league_table(
    inputs: PipelineInputs, strengths: TeamStrengths | None
) -> list[TeamRow] | None:
    """The league table and form, with the run's fit beside each club, or
    None: nothing played yet, or a table that would not build — which says so
    once, by the exception's class alone, and costs the run nothing else."""
    try:
        return league_table(inputs.bootstrap, inputs.fixtures, strengths)
    except Exception as error:  # context for the gaffer, never the week
        print(TABLE_SKIPPED.format(reason=type(error).__name__))
        return None


def _strengths(inputs: PipelineInputs, cfg: Config) -> TeamStrengths | None:
    """The fitted team strengths, when the switch is on: the vendored seasons
    plus whatever this one has finished, refit on every run so the ratings
    sharpen weekly for free. A failed fit already said so on stdout and hands
    back None, which is the editorial columns.

    Fitted once a run and handed to every projection the run makes — the
    week's, the calendar's, each re-solve's — so all of them price fixtures
    the same way. It is cheap (a few hundredths of a second on the live
    board), but one fit a run is also one answer a run.
    """
    if not cfg.strength_enabled:
        return None
    return build_team_strengths(
        inputs.bootstrap, inputs.fixtures, datetime.now(UTC).date()
    )


def build_projections(
    inputs: PipelineInputs,
    cfg: Config,
    minute_overrides: dict[int, float] | None = None,
    *,
    horizon: int | None = None,
    strengths: TeamStrengths | None | _Unfitted = _UNFITTED,
) -> tuple[dict[int, float], dict[int, PlayerProjection]]:
    """Expected minutes, and the expected points that follow from them.

    ``minute_overrides`` replaces what the minutes model made of a player's
    history with what the caller knows about him — the manager who has read
    that he trained alone on Friday — as expected minutes for the coming
    gameweek, not as a multiplier, and clamped to a match. For the coming
    gameweek only: the weeks after it in the window are projected on the
    model's own minutes, because Friday's team news is about Saturday and the
    multi-week planner reads every week it is given
    (:func:`aigaffer.model.xp.project_all` has the whole argument). Everyone
    else is projected exactly as he would have been.

    The minutes handed back are the coming gameweek's — the model's, with
    the overrides on top — because that is the one week anybody reads them
    for: the briefing's xMins column is the number ``adjust_players``
    overwrites, and it is the coming week's number that he overwrites. The
    weeks after it are on the model's minutes, which are the same numbers
    with no override in them.

    Each player's prior goes in beside his history: last season is what holds
    a returning player up when this one is a gameweek or two old, and a player
    with no Premier League behind him has no entry, which is the None the
    model falls back from.

    A player nobody fetched a history for has no entry here at all, which
    projects him at zero: not a player the solver will buy, which is the
    point of leaving him out.

    ``horizon`` is how many gameweeks to project, from the coming one, when
    the caller needs other than ``cfg.horizon``: the chip calendar, which
    looks past the window to the expiry of the chips it plans. ``strengths``
    is the run's fit (:func:`_strengths`), passed by a caller that already
    has it — None included, which means the editorial columns — and fitted
    here only when nobody passed one.
    """
    xmins = {
        pid: expected_minutes(
            history, inputs.players[pid], inputs.prior_minutes.get(pid)
        )
        for pid, history in inputs.histories.items()
    }
    overrides = {
        pid: min(FULL_MATCH, max(NO_MINUTES, float(minutes)))
        for pid, minutes in (minute_overrides or {}).items()
    }

    if strengths is _UNFITTED:
        strengths = _strengths(inputs, cfg)
    projections = project_all(
        inputs.bootstrap,
        inputs.fixtures,
        xmins,
        inputs.event.id,
        horizon or cfg.horizon,
        cfg.decay,
        strengths=strengths,
        overrides=overrides,
    )
    return {**xmins, **overrides}, projections


def solve(
    inputs: PipelineInputs,
    projections: dict[int, PlayerProjection],
    cfg: Config,
    selling_prices: dict[int, int] | None = None,
    calendar: ChipCalendar | None = None,
    prove_by: float | None = None,
) -> SolveResult:
    """The shortlist, the plan to recommend, the eleven and the chip panel.

    Pure, and cheap enough to run more than once: given other projections it
    answers the same question about a different week, which is how an opinion
    about the team news becomes a different recommendation. That is also why
    the window the planner plans over is read off ``projections`` rather than
    computed from ``cfg``: whatever gameweeks the caller has numbers for are
    the gameweeks there is anything to plan with, and the two can then never
    come to disagree.

    ``cfg`` is read for the two things the shortlist is drawn up by and the
    projection is not: which planner to ask, and what a gameweek further out is
    worth against this one. It is also where the chip switch is read: whether
    the window may schedule a chip at all, and which are still in hand.

    ``selling_prices`` is the purchase ledger's answer for the squad we hold
    (:func:`aigaffer.ledger.observe`) and goes wherever a sale is priced: the
    shortlist's engines and the chip panel's rebuild boards. None — what a
    caller without a ledger passes, tests included — sells everyone at his
    listed price, which is the pre-ledger behaviour to the byte.

    ``calendar`` is the run's chip calendar (:func:`_calendar`), built once
    outside this function because it is not a function of these projections:
    a re-solve on the gaffer's minutes is judged against the same bars as the
    solve before it. Its bars are what each held chip must beat in each week
    of the window. None — no chip held, or a caller with no calendar — leaves
    the window its fallback bars.

    ``prove_by`` is the :func:`time.monotonic` deadline for the proof of the
    recommendation (:class:`~aigaffer.solver.plans.Proof`); None asks for none.
    """
    held = _held(cfg, inputs)
    bars = calendar.bars if calendar is not None else None
    plans, choice, wildcard, board, proof = _plans(
        inputs.players,
        projections,
        inputs.squad,
        inputs.free_transfers,
        cfg,
        held,
        bars,
        selling_prices,
        _week1_lock(inputs),
        prove_by=prove_by,
    )
    positions = {pid: player.element_type for pid, player in inputs.players.items()}
    gw_xp = {
        pid: projection.per_gw[inputs.event.id]
        for pid, projection in projections.items()
    }
    # The armband is chosen on the ceiling — goals and assists — not the total,
    # so a nailed defender's floor or a cheap player's kind fixture cannot win
    # it. Read off the projections the lineup is picked from, so the two agree.
    attacking = attacking_evs(projections, inputs.event.id)
    lineup = pick_lineup(choice.squad, positions, gw_xp, attacking)

    # A draft has no chips to weigh: they are played against a squad, and
    # there is not one yet.
    chips = NO_CHIPS
    if inputs.squad is not None:
        baseline = _chip_baseline(plans, choice)
        chips = chip_evs(
            baseline,
            pick_lineup(baseline.squad, positions, gw_xp, attacking),
            gw_xp,
            inputs.players,
            projections,
            inputs.squad.bank,
            inputs.event.id,
            selling_prices=selling_prices,
            wildcard=wildcard.value if wildcard is not None else None,
        )

    return SolveResult(
        plans=plans,
        choice=choice,
        lineup=lineup,
        chips=chips,
        draft_mode=inputs.squad is None,
        calendar=calendar,
        wildcard=wildcard,
        board=board,
        proof=proof,
    )


def _consult(
    cfg: Config,
    inputs: PipelineInputs,
    solved: SolveResult,
    projections: dict[int, PlayerProjection],
    xmins: dict[int, float],
    selling_prices: dict[int, int] | None = None,
    *,
    strengths: TeamStrengths | None | _Unfitted = _UNFITTED,
    mode: str | None = None,
    today: date | None = None,
    now: datetime | None = None,
    news: LedgerView | None = None,
    last_week: LastWeek | None = None,
    table: list[TeamRow] | None = None,
    continuity: Continuity | None = None,
    proofs: list[Proof] | None = None,
    solves: list[SolveResult] | None = None,
) -> "ManagerDecision | None":
    """Put the week to the manager, and come back with the week to enter.

    None means there was no manager to ask: no key, the kill switch, or a
    draft — fifteen players from nothing is not a week to read the news about,
    since there is no team to change, no chip to play and no transfer to be
    talked out of. Then the pipeline is exactly the one Phase 1 shipped.

    Anything else is a decision, his or the solver's wearing his label, and
    every path through here produces one. The manager's own loop never raises
    given a solve the solver produced; the net around it is for everything
    outside the loop — building a client, building a briefing, an import of a
    dependency that is not installed — because none of that is worth the
    week's report either.

    The manager package is imported here and nowhere else. It reads this
    module's types to do its job, so the dependency runs one way at module
    scope and is closed inside a function, which also keeps the Anthropic SDK
    off the import path of every run that never asks for a manager.

    ``solved.calendar`` and ``strengths`` are the run's own, and his re-solves
    reuse both rather than make their own: the calendar is built on the model's
    minutes, not his — his are for the coming gameweek and must not reach a
    week months out — and a re-solve judged against bars of its own would be
    a different question, not the same one on better news.

    ``mode`` picks the run's search budget (:data:`SEARCH_BUDGET`) — stated in
    the briefing and checked against his spend on the log; None states none.
    ``today`` is the run's one clock's date, for the briefing and for the
    manager's own checks on the quotes he records, and ``now`` is the clock
    itself, for the briefing's price forecasts. ``news`` is the evaluated
    news ledger the briefing lays out under "What we already know".
    ``continuity`` is the call made earlier this gameweek: its section goes in
    the briefing and the loop holds him to it. None is neither.

    Each re-solve proves its recommendation as the first solve did, but only
    when the proof can finish inside his budget: a re-solve he asks for late
    is the sweep alone, so the proof can never lengthen his worst case. The
    proofs go into ``proofs``, when given, for the record to find the one
    behind the plan he finalizes, and the re-solves into ``solves``.
    """
    if solved.draft_mode or not cfg.manager_enabled:
        return None

    # The imports come in two groups, and the split is not cosmetic. This one
    # is everything a decision needs in order to exist and be vetted, and it
    # is also the one that cannot be recovered from: without the manager's own
    # types there is nothing to build a labelled fallback out of, so the run
    # reads as a run with no manager and says why on the log. Not ImportError
    # alone — a half-installed dependency raises whatever it likes on the way
    # up, and none of it is worth the week's report.
    try:
        # Not used by name any more (build_client imports it again), and kept
        # for what this group is for: an SDK that will not import is a run
        # with no manager, said on the log, not a labelled fallback.
        import anthropic  # noqa: F401

        from aigaffer.manager.agent import (
            FALLBACK,
            MANAGER,
            NO_VIEW,
            TIME_BUDGET_SECONDS,
            ManagerDecision,
            rule_fallback_chip,
            run_manager,
        )
        from aigaffer.manager.tools import NO_CHIP
    except Exception as error:  # a broken install, and still not a lost week
        print(f"{STOOD_DOWN}: {type(error).__name__}")
        return None

    def solver_view(reason: str, searches: int = 0) -> ManagerDecision:
        """The solver's own week, labelled with why it is being read instead,
        with the chip the chip rule binds on it, if any (the agent's own
        fallback plays the same: :func:`~aigaffer.manager.agent.rule_fallback_chip`)."""
        chip = rule_fallback_chip(solved, inputs)
        return ManagerDecision(
            plan=solved.choice,
            lineup=solved.lineup,
            captain=solved.lineup.captain,
            vice=solved.lineup.vice,
            chip=chip,
            chip_rule=None if chip == NO_CHIP else {
                "chip": chip, "status": "fallback", "refused": False, "news": [],
                "proven": solved.choice.path.proven if solved.choice.path is not None else None,
            },
            chip_justification="",
            rationale=NO_VIEW,
            adjustments=[],
            searches=searches,
            source=f"{FALLBACK}: {reason}",
            board=solved.board,
        )

    def resolver(
        overrides: dict[int, float],
    ) -> tuple[SolveResult, dict[int, PlayerProjection]]:
        """His minutes, projected and solved again — the whole point of the
        seam. The projections that come back are the ones the solve was run
        on, because the eleven he ends up with is picked from them. The
        ledger's selling prices ride along: a re-solve on fresh minutes is
        still spending the same money. So do the run's calendar and its fit
        of the team strengths: never recomputed here, so his minutes move
        the week and never the bars it is judged against."""
        _, adjusted = build_projections(
            inputs, cfg, overrides, strengths=strengths
        )
        again = solve(
            inputs, adjusted, cfg, selling_prices, solved.calendar,
            prove_by=budget_end,
        )
        if proofs is not None and again.proof is not None:
            proofs.append(again.proof)
        if solves is not None:
            solves.append(again)
        return again, adjusted

    budget = SEARCH_BUDGET.get(mode) if mode is not None else None
    try:
        # The second group: what asking him needs, imported where it is used,
        # because a failure from here on is a fallback like any other and the
        # net below is what says so in the report.
        from aigaffer.manager.briefing import build_briefing
        from aigaffer.manager.client import build_client

        # The end of his budget, as the re-solves' proofs must keep it: read
        # here, a moment before his own clock starts, so it is the earlier.
        budget_end = monotonic() + TIME_BUDGET_SECONDS
        decision = run_manager(
            # Bounded against the clock; the reasons are in client.py.
            build_client(cfg),
            cfg,
            inputs,
            solved,
            projections,
            build_briefing(
                inputs, solved, projections, inputs.free_transfers,
                today=today, xmins=xmins, ledger=news, budget=budget,
                last_week=last_week, table=table,
                earlier=None if continuity is None else continuity.section,
                now=now,
            ),
            resolver,
            today=today,
            continuity=continuity,
            # One window solve with the week-1 chip pinned to his, spent at
            # most once on a decision that overrules the chip its plan was
            # built for (the agent's _replanned).
            replanner=lambda board, pin: solve_window(
                board, pin_chip=pin, time_limit=REPLAN_TIME_LIMIT, label="re-plan"
            ),
            # What the chip rule reads for news against a chip it binds: the
            # model's own minutes and the ledger as this run judged it.
            minutes=xmins,
            ledger={} if news is None else dict(news.entries),
        )
    except Exception as error:  # the gaffer is a luxury; the report is not
        decision = solver_view(f"unexpected {type(error).__name__}")

    # The briefing tells him which chips he cannot play; this is the belt under
    # that brace, for a chip not held for this gameweek — spent, expired, or
    # the next set's, in hand but not yet playable — and it is checked here
    # rather than in the loop because the loop has no business knowing what
    # our chip history looks like. A week built on a chip we cannot play is
    # not a week anybody can enter, so the whole decision goes back to the
    # solver rather than just the chip. Held by the rules, not by the switch:
    # chips off means planned by nobody, not unplayable, and a chip he holds
    # stays his to play.
    held = held_by_rules(inputs)
    if (
        decision.chip != NO_CHIP
        and held_for(held, decision.chip, inputs.event.id) is None
    ):
        decision = solver_view(CHIP_SPENT, decision.searches)

    # One line a run, on stdout, for the log nobody is watching live: either
    # the manager decided and what it cost, or he did not and why. The reason
    # is a class name or a phrase of ours, never an exception's own words.
    if decision.source == MANAGER:
        searches = decision.searches
        spent = "1 search" if searches == 1 else f"{searches} searches"
        over = (
            BUDGET_EXCEEDED.format(spent=searches, budget=budget)
            if budget is not None and searches > budget
            else ""
        )
        print(f"{DECIDED}: {spent}{over}")
    else:
        print(f"{STOOD_DOWN}: {decision.source.partition(': ')[2]}")
    return decision


def _continuity(
    cfg: Config,
    store: Store,
    inputs: PipelineInputs,
    solved: SolveResult,
    projections: dict[int, PlayerProjection],
    xmins: dict[int, float],
    selling_prices: dict[int, int] | None,
    news: LedgerView,
    clock: datetime,
) -> Continuity | None:
    """The call made earlier this gameweek and all that is known about it, or
    None. Never raises.

    It runs before the gaffer is asked and outside his own net, so nothing in
    it may escape: a record that cannot be used is a run with no earlier call,
    which is every run as it was before this existed. What has changed since
    has a net of its own inside that one, because a bad snapshot costs only
    the facts and never the call.

    A call solved from a squad he does not hold is no call either: the test
    :func:`aigaffer.recording._base` puts to a verdict before recording it. An
    early look at a free hit's temporary team would otherwise be shown to the
    gaffer as his own, and the rule would hold him to its chip. The exception
    is a call he has entered, which is *why* the squad has moved on from it.
    """
    if solved.draft_mode or inputs.squad is None:
        return None
    event = inputs.event.id
    earlier = read_earlier(store, event)
    if earlier is None:
        return None
    try:
        executed = inputs.executed
        stamps = [] if executed is None else [
            datetime.fromisoformat(ts) for _, ts in executed.verdicts
        ]
        entered = earlier.ts in stamps
        if not entered and earlier.squad_before != set(inputs.squad.player_ids):
            return None
        facts: dict[int, list[tuple[str, str]]] | None = None
        used: dict[int, float] = {}
        try:
            then = read_rows(cfg.state_dir, event, earlier)
            now = player_rows(
                bootstrap=inputs.bootstrap,
                fixtures=inputs.fixtures,
                projections=projections,
                xmins=xmins,
                ids=then,
                selling_prices=selling_prices,
            )
            facts = since(then, now)
            used = {pid: float(row["xm"]) for pid, row in then.items()}
        except Exception as error:  # the facts, not the call
            facts, used = None, {}
            print(FACTS_SKIPPED.format(reason=type(error).__name__))
        used.update(earlier.minutes)

        def name(pid: int) -> str:
            player = inputs.players.get(pid)
            return player.web_name if player is not None else f"player {pid}"

        panel = asdict(solved.chips) if solved.chips is not None else {}
        # The wildcard's guard reads the raw window figure, which survives an
        # unproven solve, so the guard does not open merely because the panel
        # could not show a number (Earlier.chip_evs holds the raw one too).
        if solved.wildcard is not None:
            panel[WILDCARD] = solved.wildcard.raw
        before, after = earlier.chip_evs.get(earlier.chip), panel.get(earlier.chip)
        return Continuity(
            earlier=earlier,
            since=facts,
            used=used,
            known={pid: judged.entry for pid, judged in news.entries.items()},
            chip_kept=held_for(held_by_rules(inputs), earlier.chip, event) is not None,
            chip_moved=(
                before is None or after is None or abs(after - before) >= NOISE_POINTS
            ),
            section=earlier_section(
                earlier,
                facts,
                declined_binds=_rule_binds(earlier.declined, inputs, solved),
                now=clock,
                name=name,
                plan_id=next(
                    (
                        number
                        for number, plan in enumerate(solved.plans)
                        if fielded(plan, earlier.chip) == earlier.squad
                    ),
                    None,
                ),
                entered=entered,
                relevant=set().union(*(
                    {*plan.squad, *plan.transfers_out} for plan in solved.plans
                )) | earlier.squad,
            ),
        )
    except Exception as error:  # memory, not the week
        print(EARLIER_UNREADABLE.format(reason=type(error).__name__))
        return None


def _rule_binds(kind: str | None, inputs: PipelineInputs, solved: SolveResult) -> bool:
    """Whether the chip rule binds ``kind`` on this run's calendar: the
    earlier call declined it, and declining it again now takes news. The
    manager package is imported here, inside the function, as everywhere in
    this module. Never raises: unknown is no."""
    if kind is None:
        return False
    try:
        from aigaffer.manager.chip_rule import binds

        return binds(kind, held=held_by_rules(inputs), calendar=solved.calendar, event=inputs.event.id)
    except Exception:  # a line of the briefing, not the week
        return False


def _continuity_line(
    cfg: Config,
    context: Continuity | None,
    inputs: PipelineInputs,
    choice: Plan,
    lineup: Lineup,
    chip: str,
    gaffer: "ManagerDecision | None",
    executed: Executed | None,
    clock: datetime,
) -> str | None:
    """The line that opens "Do this", or None. Never raises.

    Read off the decision as it will be entered, with the chip already
    settled and the eleven that plays it, so it cannot say anything the
    checklist under it does not. The words after "because" are the gaffer's on
    a week he decided; on a week he was asked and did not, they say whose pick
    it is; with no manager configured there is nothing to add.
    """
    if context is None:
        return None
    try:
        temporary, _ = _freehit_team(chip, choice, executed)
        if gaffer is not None and gaffer.source == BY_MANAGER:
            reason = gaffer.change_reason
        else:
            reason = SOLVERS_PICK if cfg.manager_enabled else None

        def name(pid: int) -> str:
            player = inputs.players.get(pid)
            return player.web_name if player is not None else f"player {pid}"

        return report_line(
            context.earlier,
            Call(
                frozenset(temporary or choice.squad), chip, lineup.captain, lineup.vice
            ),
            transfers_out=choice.transfers_out,
            transfers_in=choice.transfers_in,
            name=name,
            reason=reason,
            now=clock,
        )
    except Exception as error:  # a line, not the report
        print(LINE_SKIPPED.format(reason=type(error).__name__))
        return None


def _undecided(
    cfg: Config, solved: SolveResult, gaffer: "ManagerDecision | None"
) -> str | None:
    """Why a manager who was asked did not decide — or None, because nobody
    asked him, or because he did.

    The reason is the one the report prints: a class name or a phrase of
    ours, never an exception's own words. It is also the key the phone is
    told the failure under, once, so two ticks that failed the same way are
    one alert and a tick that failed a new way is another.
    """
    if solved.draft_mode or not cfg.manager_enabled:
        return None
    if gaffer is None:
        return NOT_LOADED
    if gaffer.source == BY_MANAGER:
        return None
    return gaffer.source.partition(": ")[2] or gaffer.source


def _worth_another_tick(mode: str, event: Event, now: datetime | None) -> bool:
    """Whether ``mode``'s window has more than its floor left — enough for a
    later tick to ask the manager again and still land in time.

    The wall clock unless one is handed in, and read here, after the manager
    has had his turn: a run that spent twenty minutes on him is twenty
    minutes nearer the floor, which is the right side to err on. A naive
    clock is UTC, as a naive deadline is. A mode with no floor is never worth
    waiting on; the reminder never asks him.
    """
    floor = RETRY_FLOORS.get(mode)
    if floor is None:
        return False
    deadline = event.deadline_time
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    return (deadline - now).total_seconds() / 3600 > floor


def _within(hours: float, window: tuple[float, float]) -> bool:
    """Is ``hours`` inside ``window``, open at the near end and closed at the
    far one? A deadline that has just gone is not a deadline to report on."""
    low, high = window
    return low < hours <= high


def _current_squad(
    client: FplClient, team_id: int, bootstrap: Bootstrap
) -> Squad | None:
    """The current gameweek's picks, or None if there is no such thing yet.

    The fifteen we hold, except in the week after a free hit, when they are
    the chip's temporary team: :func:`fetch_inputs` hands them, with the chip
    history, to :func:`~aigaffer.data.owned_squad.owned_squad` for that.

    Pre-season there is no current gameweek to ask about, and a manager who
    joined mid-season 404s on a gameweek he did not play. Both mean there is
    nothing to transfer from.
    """
    current = bootstrap.current_event()
    if current is None:
        return None
    try:
        return client.picks(team_id, current.id)
    except httpx.HTTPStatusError:
        return None


def _standing(inputs: PipelineInputs) -> Standing | None:
    """Where the season stands, for the phone's opening line — or None for a
    manager with no squad, who stands nowhere yet."""
    return None if inputs.squad is None else inputs.squad.standing


def _free_transfers(
    client: FplClient,
    team_id: int,
    squad: Squad | None,
    event: Event,
    chips_used: list[dict],
) -> int | None:
    """Free transfers for ``event``, or None when there is no squad: nothing
    has been earned or spent by a manager who has not played yet.

    ``chips_used`` is handed in rather than fetched: the caller needs the same
    list for the manager's chip panel, and one season of chip history is worth
    one request.
    """
    if squad is None:
        return None
    return compute_free_transfers(client.transfers(team_id), chips_used, event.id)


def _summary(
    client: FplClient, pid: int
) -> tuple[list[GwHistory], list[PastSeason]]:
    """One player's season so far and the seasons behind it, or neither.

    Two hundred requests go out on a run and the API is somebody else's; one
    of them refusing after its retries is not a reason to lose the week's
    report. The minutes model already has a way to guess without a history —
    it is what a new signing gets — so the player is projected from his
    starts rather than dropped. Both halves go together because they come off
    one response: a player we could not fetch has no last season either, and
    pretending otherwise would be inventing one.
    """
    try:
        return client.element_summary(pid)
    except httpx.HTTPStatusError:
        return [], []


def _played(
    histories: dict[int, list[GwHistory]],
    bootstrap: Bootstrap,
    fixtures: list[Fixture],
) -> dict[int, list[GwHistory]]:
    """The histories with the matches nobody has played taken out.

    A history row appears the moment the deadline goes, not the moment the
    match does: for the hours or days between the two it says 0 minutes and 0
    points about a fixture that has not kicked off. Checked live on
    2026-08-21, five hours after GW1's deadline: Haaland's entire history was
    one round-1 row of 0 minutes for a match on the Sunday, while a player
    whose match had been played that evening had his real 67 minutes in the
    same round.

    Nothing downstream can tell those two rows apart — a 0 is a 0 — and the
    minutes model averages them as gameweeks the player sat out, so a fit
    starter is marked down or written off for a match nobody has played.

    The cut is made per **fixture**, which is the grain the question is
    actually asked at. A row carries the id of the match it belongs to, and
    :attr:`~aigaffer.data.models.Fixture.played` says whether that match has
    happened; a gameweek that runs from Saturday to Monday is then half
    evidence and half phantom rather than all one or the other. The rule this
    replaces was the event's own ``finished`` flag, which only goes up once
    every match in the round has been played and so threw Saturday's real
    minutes away with Monday's zeroes. A double gameweek is two rows in the
    same round, judged one at a time.

    A row with no fixture id at all falls back on that older rule — its round
    is in the finished-events set, or it goes. Payloads that predate the field
    and any surprise from upstream then land on the conservative side rather
    than being kept on a ``fixture`` of 0 that matches nothing, and the same
    goes for a row naming a fixture the payload does not carry. Conservative
    in the direction the model can recover from: the minutes it does not have
    it falls back on ``starts`` and last season for.
    """
    finished = {event.id for event in bootstrap.events if event.finished}
    played = {fixture.id for fixture in fixtures if fixture.played}

    def happened(entry: GwHistory) -> bool:
        if not entry.fixture:
            return entry.round in finished
        return entry.fixture in played

    return {
        pid: [entry for entry in history if happened(entry)]
        for pid, history in histories.items()
    }


def _warn_if_emptied(
    fetched: dict[int, list[GwHistory]], histories: dict[int, list[GwHistory]]
) -> None:
    """Say so, once, if the filter took every row the API served.

    The two ways that can happen are worlds apart and look identical from
    downstream. Either the season has genuinely not started — nothing to keep,
    and the fallbacks are exactly what should happen — or the cut has stopped
    working: a flag renamed, a fixture id that no longer matches, a payload
    shape that moved. In the second case the whole run's recommendation rests
    on priors, every player equally, and nothing in the report would look
    wrong.

    So the line is printed only when rows went in and none came out, which is
    the shape the second case has and the first never does. It is a warning
    and not an error: priors are a worse week than evidence, and no week at
    all is worse than both.
    """
    with_rows = sum(1 for history in fetched.values() if history)
    if with_rows and not any(histories.values()):
        print(HISTORY_FILTER_EMPTIED.format(players=with_rows))


def _warn_if_cost_changes_missing(bootstrap: Bootstrap) -> None:
    """Say so, once, if no price on the board claims to have moved all season.

    In August that is simply true — prices have not moved yet, and the ledger's
    seed of ``now_cost - 0`` is exact. Weeks in, it is the signature of a
    payload regression: the model defaults ``cost_change_start`` to 0, so a
    dropped or renamed column parses cleanly and degrades the seed to today's
    price without a word. "Weeks in" is the same
    :data:`~aigaffer.config.EARLY_SEASON_GWS` the briefing's early-season
    warning stands down by, because the two are one judgement about when a
    season's evidence should exist — read from config, not from the manager
    package, whose broken install must only ever cost the manager.
    """
    played = sum(1 for event in bootstrap.events if event.finished)
    if played < EARLY_SEASON_GWS:
        return
    if all(player.cost_change_start == 0 for player in bootstrap.elements):
        print(COST_CHANGES_MISSING)


def _warn_if_signals_missing(bootstrap: Bootstrap) -> None:
    """Say so, once, if a signal the briefing reads is on nobody at all.

    Held back early in the season like :func:`_warn_if_cost_changes_missing`,
    when nobody is a booking from a ban and the price forecasts are still
    being calibrated. It never raises: it runs where an exception would cost
    the run, over fields a run can do without.
    """
    try:
        if sum(1 for event in bootstrap.events if event.finished) < EARLY_SEASON_GWS:
            return
        coming = bootstrap.next_event()
        fields = ["penalties_order", "price_change_projections"]
        if coming is None or coming.id <= LAST_LOAN_WEEK:
            fields.append("scout_risks")
        missing = [
            field
            for field in fields
            if not any(getattr(player, field) for player in bootstrap.elements)
        ]
        if bootstrap.next_price_change is None:
            missing.append("price_change_deadlines")
        if missing:
            print(SIGNALS_MISSING.format(fields=", ".join(missing)))
    except Exception as error:
        print(SIGNALS_UNCHECKED.format(reason=type(error).__name__))


def _warn_if_chip_rules_gap(bootstrap: Bootstrap) -> None:
    """Say so, once a run, if the chip rules leave out a chip we plan.

    The same kind of payload watch as :func:`_warn_if_cost_changes_missing`:
    the rules are believed — a chip they do not list is not planned — but a
    renamed chip would otherwise leave the plan without a word, and the fix
    is one line in :data:`~aigaffer.chips.CHIP_API_NAMES` once somebody
    notices. This is how they notice.
    """
    missing, unknown = rule_gaps(bootstrap.chips)
    if not missing:
        return
    seen = ", ".join(unknown) if unknown else "none"
    line = f"{CHIP_RULES_GAP} {', '.join(missing)} not offered (unknown chips: {seen})"
    # None of ours mapped at all, so chip_windows has fallen back to a whole
    # season per chip: the chips are still planned, and "not offered" alone
    # would say the opposite.
    if set(missing) == set(CHIP_ORDER):
        line += " — whole-season fallback in force"
    print(line)


def history_pool(players: dict[int, Player], held: list[int]) -> list[int]:
    """Whose history to fetch: the squad, and the best of each position.

    The solver cuts its own field by projected points, which is the thing
    this data is needed to compute, so the cut here is by points scored so
    far — a season's form is a decent proxy for the shortlist, and it needs
    nothing but the bootstrap. The two cuts are the same width, and anyone
    left out of this one projects at zero, so he is never the player the
    solver buys.

    Between seasons every total is zero and the cut has nothing to rank on;
    price breaks that tie, because a £14.5m striker is who the market expects
    to score and an id is nobody in particular.

    Public because :mod:`aigaffer.backtest` scores this same population: the
    players the pipeline would actually consider are the ones whose ranking
    is worth grading.
    """
    pool = {pid for pid in held if pid in players}

    by_position: dict[int, list[Player]] = defaultdict(list)
    for player in players.values():
        if player.status == AVAILABLE:
            by_position[player.element_type].append(player)
    for candidates in by_position.values():
        candidates.sort(
            key=lambda candidate: (
                -candidate.total_points,
                -candidate.now_cost,
                candidate.id,
            )
        )
        pool.update(candidate.id for candidate in candidates[:CANDIDATES_PER_POSITION])

    return sorted(pool)


def _held(cfg: Config, inputs: PipelineInputs) -> tuple[HeldChip, ...]:
    """The chips in hand this run, each with the window it must be played in.

    Empty when the switch is off — chips advisory only, Phase 2.5 to the byte —
    and empty for a draft, because a chip is played against a squad and there
    is not one yet. Otherwise every chip the bootstrap's rules hand out that the
    season's history has not spent and whose window has not closed: the first
    set's and, from the start of the season, the second's, which the window
    may not play before GW20 (:mod:`aigaffer.chips` has the rules). A chip not
    held is simply absent from the decision space, which is where the "not held
    for this gameweek" belt in :func:`_consult` gets its half of the guarantee.
    The solver and the calendar ask this; the belt asks
    :func:`~aigaffer.chips.held_by_rules`, the same derivation without the
    switch, because chips off means planned by nobody, not unplayable.
    """
    if not cfg.chips or inputs.squad is None:
        return ()
    return held_by_rules(inputs)


def _calendar(
    inputs: PipelineInputs,
    cfg: Config,
    projections: dict[int, PlayerProjection],
    selling_prices: dict[int, int] | None,
    strengths: TeamStrengths | None | _Unfitted = _UNFITTED,
) -> ChipCalendar | None:
    """The chip calendar for this run, or None when no chip is held or the
    single-week planner is answering.

    The single-week solver plans no chip and reads no bar, so a calendar for
    it would be a horizon's worth of sub-solves nobody consults: it gets
    None, the same as holding nothing, and the report and the record say no
    calendar was drawn rather than show bars no engine was held to.

    Built once, here, from projections of its own: base minutes (the gaffer's
    are for the coming gameweek and must not reach GW17) and a horizon running
    to the furthest expiry the window can reach. The resolver closes over the
    result, so a re-solve on his minutes is judged against the same calendar.
    A failure costs the calendar, never the week: one line on stdout and the
    fallback bars, which still play a chip with no later week inside the
    window.

    ``strengths`` is the run's fit, handed on so the calendar never refits;
    the window is the one ``projections`` covers, which is the one the solve
    plans over.
    """
    if cfg.planner == SINGLE:
        return None
    held = _held(cfg, inputs)
    if not held:
        return None
    window = projected_events(projections)
    try:
        end = horizon_end(held, window)
        xmins, base = build_projections(
            inputs, cfg, horizon=end - inputs.event.id + 1, strengths=strengths
        )
        return build_calendar(
            held, window, inputs.players, base, xmins,
            inputs.squad.player_ids, inputs.squad.bank, selling_prices,
        )
    except Exception as error:  # the calendar is advice to the bars, not the week
        print(f"{CALENDAR_FAILED}: {type(error).__name__}")
        return fallback_calendar(held, window)


def _freehit_team(
    chip: str, choice: Plan, executed: Executed | None = None
) -> tuple[list[int] | None, list[int] | None]:
    """The temporary fifteen and eleven a free-hit week fields, or two Nones.

    Kept on the decision record as top-level keys, beside the standing
    squad's moves rather than among them: "Transfers made" on a free-hit
    verdict records the team the owner built, and ``solver_actions`` must
    stay the five-field shape the reminder diffs. A free hit he has entered
    is his team, and wins over whatever the path built.
    """
    if chip != FREE_HIT:
        return None, None
    if executed is not None and executed.chip == FREE_HIT and executed.freehit_squad:
        return executed.freehit_squad, executed.freehit_xi
    if choice.path is None or not choice.path.week1_freehit_squad:
        return None, None
    return choice.path.week1_freehit_squad, choice.path.week1_freehit_xi


def _week1_lock(inputs: PipelineInputs) -> Week1Lock | None:
    """The owner's recorded moves as the solve's week-1 lock, or None.

    Read off the effective inputs, so the gaffer's re-solves — which reuse
    the same inputs — are held to the same lock as the first solve.
    """
    executed = inputs.executed
    if executed is None:
        return None
    return Week1Lock(
        keep=frozenset(executed.transfers_in),
        shun=frozenset(executed.transfers_out),
        hold=executed.chip == FREE_HIT,
        free=executed.chip == WILDCARD,
    )


def _plans(
    players: dict[int, Player],
    xp: dict[int, PlayerProjection],
    squad: Squad | None,
    free_transfers: int | None,
    cfg: Config,
    held_chips: tuple[HeldChip, ...] = (),
    bars: dict[str, dict[int, float]] | None = None,
    selling_prices: dict[int, int] | None = None,
    lock: Week1Lock | None = None,
    prove_by: float | None = None,
) -> tuple[list[Plan], Plan, WildcardNow | None, dict | None, Proof | None]:
    """The shortlist, the plan to recommend from it, the wildcard row priced
    off the same sweep (None for a draft), and the board the window solved on
    (None for a draft or a single-week answer), and the proof of the
    recommendation when ``prove_by`` asked for one (None otherwise).

    ``free_transfers`` is None exactly when ``squad`` is, and then there is no
    shortlist to draw up: one draft is the whole answer, and it is its own
    recommendation. A draft is also the one week the window is never asked
    about — fifteen signings will not fit under a gameweek's transfer ceiling
    — which is why the drafting branch below does not pass one, and is also
    the one week ``held_chips`` is always empty for, and the one week
    ``selling_prices`` has nobody to price: a draft only buys. ``bars`` are
    the calendar's, keyed by held chip and gameweek, and ride with the chips
    they price.
    """
    if squad is None:
        draft = optimize(
            players,
            xp,
            [],
            DRAFT_BANK,
            DRAFT_TRANSFERS,
            forced_transfers=DRAFT_TRANSFERS,
        )
        if draft is None:
            raise PipelineError("no legal fifteen fits the opening budget")
        return [draft], draft, None, None, None

    sweep = sweep_plans(
        players,
        xp,
        squad.player_ids,
        squad.bank,
        free_transfers,
        projections_events=projected_events(xp),
        decay=cfg.decay,
        planner=cfg.planner,
        held_chips=held_chips,
        bars=bars,
        selling_prices=selling_prices,
        lock=lock,
        price_wildcard=True,
        prove_by=prove_by,
    )
    plans = sweep.plans
    if not plans:
        raise PipelineError("no legal squad is reachable from the current one")
    return plans, recommend(plans), sweep.wildcard, sweep.board, sweep.proof


def _proof_of(choice: Plan, proofs: list[Proof | None]) -> Proof | None:
    """The proof that speaks for ``choice`` itself, or None. Identity, not
    equality: the same fifteen on another path is another plan."""
    return next(
        (proof for proof in proofs if proof is not None and proof.plan is choice), None
    )


def _engine(choice: Plan) -> str:
    """Which solver the week's recommendation came off.

    The plan itself is the evidence: the window hangs a path on what it
    returns and the single-week solver has nothing to hang. So a run that
    asked for the window and fell back on the other engine is recorded as what
    happened rather than as what was configured, and a decision record can be
    read a season later without the environment it was produced in.

    A draft is the single-week solver too, and honestly so: fifteen signings
    are not a window's question.
    """
    return MULTI if choice.path is not None else SINGLE


def _planned(move: PlannedMove) -> dict:
    """One future gameweek of the path, as the record keeps it.

    Player ids and nothing else. A name is what the report is for, and a name
    in the record would be the one field that stops meaning what it said when
    the API renames somebody. ``in`` and ``out`` rather than the field's own
    names, because this is read beside ``transfers_in`` and ``transfers_out``
    — the moves that were actually made — and the two must not look alike.
    """
    return {
        "event": move.event,
        "in": move.transfers_in,
        "out": move.transfers_out,
        "hits": move.hits,
        # The chip the window plans that week ("none" on nearly all of them):
        # what the Chip forecast reads to say which week a chip is planned for.
        "chip": move.chip,
    }


# The re-plan after the decision (``_replan``) must finish well inside the
# run's forty minutes, with the rendering and the push after it: it starts
# only with REPLAN_BY_SECONDS of the run not yet gone, less the solve itself.
REPLAN_BY_SECONDS = 30 * 60
REPLAN_SKIPPED = "re-plan skipped: {reason}"
NOT_CURRENT = "replan: the printed plan's week-1 chip differs from the chip played"
CHECKS_SKIPPED = "checks skipped: {reason}"


REPLAN_NOT_HIS = "re-plan: the pinned answer is not the gaffer's opening; not adopted"
# The paragraph a week opens on when the re-plan he refused is sent after all:
# his words argued for moves that are not the ones sent, and the phone opens
# on the first paragraph.
OFFERED_HEADING = "WHAT WAS SENT"
OFFERED_HIS = "WHAT I WROTE"


def _replan(
    gaffer: "ManagerDecision | None",
    solved: SolveResult,
    inputs: PipelineInputs,
    projections: dict[int, PlayerProjection],
    run_started: float,
) -> "ManagerDecision | None":
    """The decision, re-planned when its plan assumes a chip this week it
    does not play and the conversation spent no re-plan that settled it.

    That is two decisions in practice. A labelled fallback, which leaves the
    chip to the owner (``none``) on the solver's own pick — the chip rule did
    not bind it — so the solver is asked its week again with no chip this
    week, and that answer — moves, path, net and eleven — is the fallback's,
    since there is no gaffer whose moves it could overrule. And a gaffer's
    decision the conversation could not settle (too late to re-plan, a re-plan
    he refused, one that failed): his moves stand, and the window is re-planned
    around exactly them (``solve_window(moves=...)``), the answer checked to be
    his opening (:func:`~aigaffer.manager.agent.same_opening`) before it is
    adopted. If that cannot run or answer, the re-plan he was offered, when
    there was one, is the week sent — a complete plan without the chip, said so
    in the paragraph the report opens on. Only with neither — no board, no
    time, no answer, a failure, and nothing offered — is the decision marked
    not re-planned, and the report prints neither its net nor its road. One
    window solve here at most, never after :data:`REPLAN_BY_SECONDS` of the
    run, and never raising.
    """
    if gaffer is None or gaffer.replan_spent:
        return gaffer
    plan, chip = gaffer.plan, gaffer.chip
    if net_is_current(plan, chip, inputs.executed):
        return gaffer
    from aigaffer.manager.agent import REPLANNED, NOT_REPLANNED, same_opening
    from aigaffer.manager.briefing import initial_plan_ids

    fallback = gaffer.source != BY_MANAGER
    board = gaffer.board if gaffer.board is not None else solved.board
    record = {
        "status": NOT_REPLANNED, "where": "after", "pin": [chip, True],
        "offered": None, "adopted": None, "proven": None, "objective": None,
        "reason": None,
    }
    # What the conversation knew, kept: the plan it offered him, by id.
    if gaffer.replan:
        record["offered"] = gaffer.replan.get("offered")
    done = replace(gaffer, replan_spent=True, replan_offer=None)
    # An adopted plan is filed under an id of its own beside the plans the
    # decision was chosen from, so the snapshot finds it by identity rather
    # than by squad — which would find the plan it replaces.
    registry = dict(gaffer.registry or initial_plan_ids(solved))

    def unsettled(reason: str) -> "ManagerDecision":
        """No pinned answer: the plan he was offered, if any; else stale."""
        offer = gaffer.replan_offer
        if fallback or offer is None:
            record["reason"] = reason
            return replace(done, replan=record)
        return _send_offer(done, offer, inputs, projections, record, registry, reason)

    if board is None:
        return unsettled("no window board to re-plan on")
    if monotonic() + REPLAN_TIME_LIMIT > run_started + REPLAN_BY_SECONDS:
        print(REPLAN_SKIPPED.format(reason="out of run time"))
        return unsettled("out of run time")
    moves = None if fallback else (list(plan.transfers_in), list(plan.transfers_out))
    try:
        answer = solve_window(
            board, pin_chip=(chip, True), time_limit=REPLAN_TIME_LIMIT, label="re-plan",
            **({} if moves is None else {"moves": moves}),
        )
    except Exception as error:  # the re-plan, not the week
        print(REPLAN_SKIPPED.format(reason=type(error).__name__))
        return unsettled(f"the re-plan failed ({type(error).__name__})")
    if answer is None:
        return unsettled("the re-plan reached no plan")
    fresh = answer[0]
    filed = max(registry, default=-1) + 1
    if fallback:
        record.update(
            proven=fresh.path.proven if fresh.path is not None else None,
            objective=fresh.objective,
        )
        lineup = _solver_lineup(inputs, gaffer.projections or projections, fresh)
        record.update(status=REPLANNED, adopted="fallback", offered=filed)
        return replace(
            done, plan=fresh, lineup=lineup, captain=lineup.captain,
            vice=lineup.vice, replan=record, registry={**registry, filed: fresh},
        )
    if not same_opening(fresh, plan, chip):
        print(REPLAN_NOT_HIS)
        return unsettled("the re-planned opening is not the gaffer's")
    record.update(
        status=REPLANNED, adopted="pinned", offered=filed,
        proven=fresh.path.proven if fresh.path is not None else None,
        objective=fresh.objective,
    )
    return replace(done, plan=fresh, replan=record, registry={**registry, filed: fresh})


def _send_offer(
    done: "ManagerDecision",
    offer: Plan,
    inputs: PipelineInputs,
    projections: dict[int, PlayerProjection],
    record: dict,
    registry: dict[int, Plan],
    reason: str,
) -> "ManagerDecision":
    """The re-planned plan he was offered, sent because the window could not
    be re-planned around his own moves: its moves and eleven, his armbands
    where both are in it, and a first paragraph that says so — his words,
    which argued for other moves, kept under it."""
    from aigaffer.manager.agent import REPLANNED

    lineup = _solver_lineup(inputs, done.projections or projections, offer)
    if done.captain in lineup.xi and done.vice in lineup.xi and done.captain != done.vice:
        lineup = replace(lineup, captain=done.captain, vice=done.vice)
    filed = next((pid for pid, plan in registry.items() if plan is offer), None)
    if filed is None:
        filed = max(registry, default=-1) + 1
        registry = {**registry, filed: offer}
    record.update(
        status=REPLANNED, adopted="offered", offered=filed, reason=reason,
        proven=offer.path.proven if offer.path is not None else None,
        objective=offer.objective,
    )
    said = chip_label(done.plan.path.week1_chip) if done.plan.path is not None else "chip"
    if done.chip == NO_CHIP:
        sent = f"the solver's re-planned week is sent instead: its moves, with the {said} left out."
    else:
        sent = f"the solver's re-planned week with the {chip_label(done.chip)} is sent instead."
    opening = (
        f"I declined the {said} and kept my own moves, but the window could not be"
        f" re-planned around them in time without the {said} this week, so {sent}"
    )
    rationale = f"{OFFERED_HEADING}\n{opening}"
    if done.rationale.strip():
        rationale += f"\n\n{OFFERED_HIS}\n{done.rationale.strip()}"
    return replace(
        done, plan=offer, lineup=lineup, captain=lineup.captain, vice=lineup.vice,
        replan=record, registry=registry, rationale=rationale,
    )


def _solver_lineup(
    inputs: PipelineInputs, projections: dict[int, PlayerProjection], plan: Plan
) -> Lineup:
    """The eleven, bench and armbands the solver picks for ``plan``, exactly
    as :func:`solve` picks its own choice's."""
    positions = {pid: player.element_type for pid, player in inputs.players.items()}
    gw_xp = {
        pid: projection.per_gw.get(inputs.event.id, 0.0)
        for pid, projection in projections.items()
    }
    attacking = attacking_evs(projections, inputs.event.id)
    return pick_lineup(plan.squad, positions, gw_xp, attacking)


def _checks(
    event: int,
    projections: dict[int, PlayerProjection],
    choice: Plan,
    chip: str,
    executed: Executed | None,
    solved: SolveResult,
    gaffer: "ManagerDecision | None",
    lineup: Lineup,
    players: dict[int, Player],
    calendar: ChipCalendar | None,
) -> list:
    """The plan-sanity checks (:mod:`aigaffer.checks`) on the week about to
    be sent. The gaffer's reasons are only checked when there are some of his
    to check — a fallback's words are ours. Never raises: a check that cannot
    run is a line on the log and no check."""
    if solved.draft_mode:
        return []
    try:
        from aigaffer.checks import run_checks

        decided = gaffer is not None and gaffer.source == BY_MANAGER
        replan = gaffer.replan if gaffer is not None else None
        # His reasons are checked only against a week they argued for: not
        # the chip rule's, and not a re-plan he refused that was sent anyway.
        rule = gaffer.chip_rule if gaffer is not None else None
        his_words = decided and not (
            (rule is not None and rule.get("status") == "played")
            or (replan is not None and replan.get("adopted") == "offered")
        )
        found = run_checks(
            event=event,
            window_end=max(projected_events(projections), default=event),
            choice=choice,
            chip=chip,
            executed=executed,
            solver_choice=solved.choice,
            solver_chip=played_chip(solved.choice, None, executed),
            calendar=calendar,
            chips=solved.chips,
            wildcard_raw=solved.wildcard.raw if solved.wildcard is not None else None,
            rationale=gaffer.rationale if his_words else "",
            chip_justification=gaffer.chip_justification if his_words else "",
            lineup=lineup,
            names={pid: player.web_name for pid, player in players.items()},
            squad=[*choice.squad, *lineup.xi, *lineup.bench],
            fallback_replanned=(
                gaffer is not None
                and not decided
                and replan is not None
                and replan.get("adopted") == "fallback"
            ),
        )
        return [check for check in found if his_words or check.id != "C6"]
    except Exception as error:  # a warning, never the week
        print(CHECKS_SKIPPED.format(reason=type(error).__name__))
        return []


class Told(NamedTuple):
    """The biggest bets, made ready before anything is sent: the report's
    section, the phone's lines, the record, and the record with the words the
    gaffer is shown for each (``says``)."""

    bets: "Bets"
    names: dict[int, str]
    section: str | None
    phone: list[str]
    record: dict
    for_him: dict


def _biggest_bets(
    mode: str,
    gaffer: "ManagerDecision | None",
    solves: list[SolveResult],
    choice: Plan,
    chip: str,
    inputs: PipelineInputs,
    run_started: float,
) -> Told | None:
    """The decided plan's biggest bets (:mod:`aigaffer.bets`), or None.

    Only for a scout or deadline report the gaffer decided, on a plan whose net
    is this week's. ``solves`` is the first solve and each of his re-solves, in
    order: a plan in none of them is a re-plan, which after a re-solve may be from
    an earlier board and is priced again. Never raises, and builds every word
    here, so that a failure costs the section and nothing after it.

    Imported here because the module reads the what-if's margins, and the
    what-if imports this one.
    """
    if mode not in (SCOUT_MODE, DEADLINE_MODE) or gaffer is None or gaffer.source != BY_MANAGER:
        return None
    if choice.path is None or not net_is_current(choice, chip, inputs.executed):
        return None
    try:
        from aigaffer.bets import RUN_CUTOFF_SECONDS, find_bets, says

        home = next((s for s in solves if any(plan is choice for plan in s.plans)), None)
        board = gaffer.board
        if board is None:
            board = (home or solves[0]).board
        if board is None:
            return None
        final = next((s for s in solves if s.board is board), None)
        first = solves[0]
        found = find_bets(
            choice, board, chip=chip,
            priced_here=len(solves) == 1 if home is None else home.board is board,
            wildcard=None if final is None else final.wildcard,
            entered=inputs.executed is not None and inputs.executed.chip == chip,
            end_by=run_started + RUN_CUTOFF_SECONDS,
            panel=first.wildcard if final is not first and gaffer.adjustments else None,
        )
        if found is None:
            return None
        print(BETS_WEIGHED.format(
            shown=len(found.bets), left=len(found.left_out), seconds=found.seconds
        ))
        names = {pid: player.web_name for pid, player in inputs.players.items()}
        record = json.loads(json.dumps(found.record()))
        for_him = {**record, "bets": [
            {**kept, "says": says(bet, names), "men": [*bet.keep, *bet.buy]}
            for kept, bet in zip(record["bets"], found.bets)
        ]}
        return Told(found, names, found.section(names), found.phone(names), record, for_him)
    except Exception as error:  # the bets, not the week
        print(BETS_SKIPPED.format(reason=type(error).__name__))
        return None


def _add_against(
    cfg: Config, event: Event, mode: str, told: Told, reasons: dict
) -> None:
    """Put the gaffer's line against each bet into the week's report, which
    was saved with the numbers before the phone. Only that section changes,
    and each file is swapped whole: a failure leaves the numbers as they were."""
    try:
        against = {item["id"]: item["against"] for item in reasons.get("bets") or []}
        if not against or told.section is None:
            return
        fresh = told.bets.section(told.names, against)
        for path in (
            verdict_path(cfg.state_dir.parent, event.id),
            cfg.state_dir / "reports" / f"gw{event.id}-{mode}.md",
        ):
            if not replace_section(path, told.section, fresh):
                print(BETS_LINES_SKIPPED.format(reason=f"no section in {path.name}"))
    except Exception as error:  # his lines, not the numbers
        print(BETS_LINES_SKIPPED.format(reason=type(error).__name__))


def _chip_baseline(plans: list[Plan], choice: Plan) -> Plan:
    """The plan the chip numbers are measured against.

    The squad and the bank handed to :func:`chip_evs` have to describe the
    same moment, so the chips are priced off the plan that spends nothing —
    rolling the transfer — against the money we actually have. If the solver
    could not reach that plan, the recommendation stands in and the decision
    record says which it was.
    """
    return next((plan for plan in plans if not plan.transfers_in), choice)


def _baseline_label(solved: SolveResult) -> str | None:
    """Which plan the chips were priced against, for the record.

    A draft priced no chips, so it has no baseline to name.
    """
    if solved.draft_mode:
        return None
    baseline = _chip_baseline(solved.plans, solved.choice)
    return "roll" if not baseline.transfers_in else "recommended"


def _label(mode: str, drafting: bool) -> str:
    """The mode as the report header says it. A draft is not the week's
    transfer decision and must not be read as one; the early run goes by a
    name with no "scout" in it, so that it is never taken for the scout."""
    name = MODE_LABELS.get(mode, mode)
    return f"{name} — {DRAFT_LABEL}" if drafting else name


def _run_snapshot(
    cfg: Config,
    mode: str,
    clock: datetime,
    effective: PipelineInputs,
    solved: SolveResult,
    gaffer: "ManagerDecision | None",
    choice: Plan,
    costed: dict[int, PlayerProjection],
    rows: dict[int, dict],
    calendar: ChipCalendar | None,
    chip: str,
    decision: dict,
    freehit_squad: list[int] | None,
    freehit_xi: list[int] | None,
    do_this: str | None = None,
    table: list[TeamRow] | None = None,
) -> dict:
    """The run as :func:`~aigaffer.detailed.snapshot.build_snapshot` keeps it.

    Everything here is something the run already holds; the work is choosing
    the right copy of each, which is always the one the decision was made on:

    - ``costed``, the gaffer's projections when he re-solved, and the minutes
      that go with them (:func:`_costed_minutes`), so the xP and the xMins
      beside a player are the ones the plan was chosen on;
    - ``do_this``, the gameweek report's action block as text, built by the
      caller from the arguments the report was rendered with;
    - the plans he could have finalized, under the ids he saw them by — his
      registry, or the solver's shortlist numbered the way the briefing
      numbers it (:func:`~aigaffer.manager.briefing.initial_plan_ids`) when
      there was no gaffer, or a fallback that carries no registry of its own;
    - the projected set, which is ``rows``: built once by the caller from
      everyone a history was fetched for, the window's own candidate cut on
      the same projections, and the squad, and shared with the report and the
      digest. A player outside it was never really projected, and storing him
      would store a confident-looking zero.

    """
    event = effective.event
    squad_ids = list(effective.squad.player_ids)
    plans = _plans_weighed(solved, gaffer)
    freehit = (
        (freehit_squad, freehit_xi)
        if freehit_squad is not None and freehit_xi is not None
        else None
    )
    return build_snapshot(
        event=event,
        mode=mode,
        ts=_stamp(clock),
        projections=costed,
        players=rows,
        squad_ids=squad_ids,
        plans=plans,
        chosen_id=_chosen_id(plans, choice),
        decision=decision,
        chip_evs=asdict(solved.chips),
        wildcard_ev=solved.wildcard.record() if solved.wildcard is not None else None,
        calendar_lines=_calendar_lines(
            calendar, choice, chip, event.id, effective.executed
        ),
        # The chosen plan's net and path assume a chip not played, and were
        # not re-planned: the detailed report prints neither.
        stale=not net_is_current(choice, chip, effective.executed),
        freehit=freehit,
        bank=effective.squad.bank,
        # How many ids the briefing printed: every id at or above it is a
        # re-solve's, which is how the snapshot marks a plan "resolved".
        shortlist=len(solved.plans),
        decay=cfg.decay,
        do_this=do_this,
        table=None if table is None else table_record(table),
    )


def _plans_weighed(
    solved: SolveResult, gaffer: "ManagerDecision | None"
) -> dict[int, Plan]:
    """Every plan the week was chosen from, under the ids he saw them by.

    The briefing module is imported here rather than at module scope, for the
    reason :func:`_consult` gives: the manager package is reached from inside
    a function or not at all. It imports nothing of the SDK's, so a run with
    the manager switched off pays nothing for it.
    """
    from aigaffer.manager.briefing import initial_plan_ids

    if gaffer is not None and gaffer.registry:
        return gaffer.registry
    return dict(initial_plan_ids(solved))


def _chosen_id(plans: dict[int, Plan], choice: Plan) -> int:
    """The id ``choice`` goes by in ``plans``.

    By identity first: the gaffer finalizes a plan out of the registry, so the
    object he chose is the object filed under his id, and two plans with one
    squad (a roll and a hold the window priced apart) are told apart only that
    way. By squad second, for a choice that is a copy of a registry plan
    rather than the plan itself. Neither is a ValueError, which the caller's
    net turns into a skipped report rather than a snapshot pointing at the
    wrong plan.
    """
    for pid, plan in plans.items():
        if plan is choice:
            return pid
    for pid, plan in plans.items():
        if sorted(plan.squad) == sorted(choice.squad):
            return pid
    raise ValueError(f"the chosen plan is not among the plans {sorted(plans)}")


def _costed_minutes(
    xmins: dict[int, float], gaffer: "ManagerDecision | None"
) -> dict[int, float]:
    """The coming week's minutes the decision was costed on.

    The run's own unless he re-solved; then his applied adjustments on top,
    clamped to a match the way :func:`build_projections` clamps them, which
    is exactly what the re-solve's projections were built on. What he only
    wrote down after his last re-solve (``unapplied``) reached nothing and is
    left out, as it is everywhere else.
    """
    if gaffer is None or gaffer.projections is None:
        return xmins
    spent = {
        adjustment["player_id"]: min(
            FULL_MATCH, max(NO_MINUTES, float(adjustment["expected_minutes"]))
        )
        for adjustment in gaffer.adjustments
    }
    return {**xmins, **spent}


def _model_minutes(
    gaffer: "ManagerDecision", xmins: dict[int, float]
) -> dict[str, float | None] | None:
    """The model's own minutes for the players he made calls on. Never raises:
    the record this goes into is made before the phone is sent anything."""
    try:
        return model_minutes(xmins, gaffer.adjustments, gaffer.unapplied)
    except Exception as error:  # a number for later, not the week
        print(MODEL_MINUTES_SKIPPED.format(reason=type(error).__name__))
        return None


def _log_eval(
    cfg: Config,
    clock: datetime,
    effective: PipelineInputs,
    executed: Executed | None,
    solved: SolveResult,
    gaffer: "ManagerDecision | None",
    choice: Plan,
    chip: str,
    lineup: Lineup,
    solver_chip: str,
    solver_lineup: Lineup,
    projections: dict[int, PlayerProjection],
    costed: dict[int, PlayerProjection],
    xmins: dict[int, float],
    rows: dict[int, dict],
    run_started: float,
    news: LedgerView,
) -> dict | None:
    """Write the gameweek's evaluation record (:mod:`aigaffer.evallog`) and
    return it, or None when there is none. Never raises.

    ``clock`` was read once everything had been fetched, so a clock before the
    deadline is every fact here from before it; one that is not writes nothing,
    which is a forced run of a week the API has yet to move on from.

    ``projections`` and ``xmins`` are the model's own and ``costed`` what the
    decision was made on. ``solver_chip`` and ``solver_lineup`` are the first
    solve's week, as the record's ``solver_actions`` has it. ``news`` is the
    ledger as the run found it.
    """
    event = effective.event
    try:
        if clock >= event.deadline_time:
            return None
        plans = _plans_weighed(solved, gaffer)
        record = build_eval(
            event=event,
            clock=clock,
            stamp=_stamp(clock),
            source=gaffer.source if gaffer is not None else SOLVER,
            chosen=_plan_id(plans, choice),
            calls=(
                {}
                if gaffer is None
                else _with_facts(
                    minute_calls(
                        event.id, xmins, projections, gaffer.record, gaffer.adjustments
                    ),
                    effective, executed, gaffer, choice, chip, projections, costed, news,
                )
            ),
            pool=rows,
            players=effective.players,
            costed=costed,
            plans=plans,
            planner={
                "plan": _plan_id(plans, solved.choice),
                **eval_team(
                    solved.choice.transfers_in, solved.choice.transfers_out,
                    solver_chip, solver_lineup,
                    _freehit_team(solver_chip, solved.choice, executed)[0],
                ),
            },
            decided=eval_team(
                choice.transfers_in, choice.transfers_out, chip, lineup,
                _freehit_team(chip, choice, executed)[0],
            ),
            health=_health(gaffer, run_started),
            top_after_calls=(
                None
                if gaffer is None or gaffer.solver_top is None
                else _plan_id(plans, gaffer.solver_top)
            ),
        )
        write_eval(cfg.state_dir, event.id, record)
        return record
    except Exception as error:  # the record of the week, not the week
        print(EVAL_SKIPPED.format(reason=type(error).__name__))
        return None


def _with_facts(
    calls: dict[str, dict],
    effective: PipelineInputs,
    executed: Executed | None,
    gaffer: "ManagerDecision",
    choice: Plan,
    chip: str,
    projections: dict[int, PlayerProjection],
    costed: dict[int, PlayerProjection],
    news: LedgerView,
) -> dict[str, dict]:
    """``calls`` with the news behind each and whether undoing it would change
    the eleven. Either that fails is left out of every call, and the rest of
    the record stands."""
    try:
        found = call_news(
            gaffer.record, effective.players,
            {pid: judged.entry for pid, judged in news.entries.items()},
        )
        unknown = dict.fromkeys(("category", "tier", "quote_date", "chance", "carried"))
        calls = {pid: {**call, **found.get(pid, unknown)} for pid, call in calls.items()}
    except Exception as error:  # a fact for later, not the record
        print(CALL_FACT_SKIPPED.format(fact="the news behind the calls", reason=type(error).__name__))
    try:
        # A free hit he has entered is an eleven he picked himself: none of
        # these calls could have changed it.
        entered = chip == FREE_HIT and executed is not None and executed.freehit_xi
        flips = {} if entered else flips_eleven(
            effective.event.id, _freehit_team(chip, choice, executed)[0] or choice.squad,
            effective.players, costed, projections, gaffer.adjustments,
        )
        calls = {pid: {**call, "flips_eleven": flips.get(pid)} for pid, call in calls.items()}
    except Exception as error:  # as above
        print(CALL_FACT_SKIPPED.format(fact="the eleven without each call", reason=type(error).__name__))
    return calls


def _relog_health(
    cfg: Config,
    event: Event,
    record: dict,
    gaffer: "ManagerDecision | None",
    run_started: float,
) -> None:
    """Write ``record`` again with the run's health as it now stands and not
    one other thing: this can land after the deadline, and nothing learned
    since may find its way in. Never raises; the first write stands."""
    try:
        write_eval(
            cfg.state_dir, event.id, {**record, "health": _health(gaffer, run_started)}
        )
    except Exception as error:  # as above
        print(EVAL_SKIPPED.format(reason=type(error).__name__))


def _health(gaffer: "ManagerDecision | None", run_started: float) -> dict:
    """What the run has spent so far (:mod:`aigaffer.runhealth`), with the
    searches he ran and the seconds gone."""
    return {
        **(runhealth.record() or {}),
        "searches": gaffer.searches if gaffer is not None else 0,
        "run_seconds": round(monotonic() - run_started),
    }


def _plan_id(plans: dict[int, Plan], plan: Plan) -> int | None:
    """:func:`_chosen_id`, with None for a plan that is not among them."""
    try:
        return _chosen_id(plans, plan)
    except ValueError:
        return None


def _calendar_lines(
    calendar: ChipCalendar | None,
    choice: Plan,
    chip: str,
    event_id: int,
    executed: Executed | None = None,
) -> list[str]:
    """The chip calendar's lines as the GW report prints them, without the
    heading or the bullets: the detailed report lays them out itself, and
    two renderings of one calendar must never name different weeks. A plan
    not re-planned after its chip was overruled names no week off its path
    (:func:`~aigaffer.report.render.plan_weeks`)."""
    weeks, fallback = plan_weeks(choice, chip, event_id, executed)
    section = render_chip_calendar(calendar, event_id, weeks, fallback)
    if section is None:
        return []
    return [
        line.removeprefix("- ")
        for line in section.splitlines()[1:]
        if line.strip()
    ]


def _stamp(clock: datetime) -> str:
    """The run's clock in the deadline's format, so the detailed report's
    header reads its two times the same way. A naive clock is UTC, as a
    naive deadline is."""
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=UTC)
    return clock.astimezone(UTC).strftime(DEADLINE_FORMAT)


def _write_detailed(cfg: Config, event: Event, mode: str, snapshot: dict) -> None:
    """Keep the run's snapshot, and the gameweek's detailed report built on it.

    Written with no ``reasons``: the gaffer's words are asked for after the
    phone has gone (:func:`_add_reasons`) and written over this.

    The snapshot goes to ``state/detailed/gw{n}-{mode}.json``, marked
    ``reran`` when that mode had already written one this gameweek — a forced
    rerun overwrites its own file, and "What changed" says it was a second
    look rather than show two runs of one mode with nothing between them. The
    report is rendered from every snapshot the gameweek has, so the history
    is the files' and not this run's memory of it, and it is written to
    ``Gameweek reports/GW{n}/GW{n} Detailed Report.md`` under the root
    :func:`_write_report` uses (:mod:`aigaffer.layout`), which in a test is
    the tmp directory the test owns. Atomically, through a temp file renamed
    over the old one: the question handler reads it while a tick may be
    writing.

    The snapshot also keeps ``deadline``, the very text the report's header
    is rendered with: the question handler (:mod:`aigaffer.ask`) renders the
    report again from the snapshots alone, with no bootstrap to read the
    deadline from, and the two renderings must not disagree about when the
    week closes. It is set here beside ``reran``, not in ``build_snapshot``,
    because both are facts about the file being written rather than the run.
    ``deadline_at`` is the same deadline as an ISO time, for the reply's
    timing line to tell a question sent before the deadline from one sent
    after it; a snapshot from before it was kept has none.
    """
    snapshot = {
        **snapshot,
        "reran": snapshot_path(cfg.state_dir, event.id, mode).exists(),
        "deadline": deadline_text(event),
        "deadline_at": event.deadline_time.isoformat(),
    }
    write_snapshot(cfg.state_dir, event.id, mode, snapshot)
    _render_detailed_report(cfg, event)


def _render_detailed_report(cfg: Config, event: Event) -> None:
    """Render the gameweek's detailed report from its snapshots on disk and
    write it over the old one, atomically: the question handler reads it
    while a tick may be writing. Then the week's verdict links to it, which
    a week's first run, its verdict written moments before, needs."""
    text = render_detailed(load_snapshots(cfg.state_dir, event.id), deadline_text(event))
    root = cfg.state_dir.parent
    path = detailed_path(root, event.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    link_detailed(root, event.id)


def _add_reasons(
    cfg: Config, event: Event, mode: str, gaffer: "ManagerDecision"
) -> dict | None:
    """Ask the gaffer for his reasons and write them into this run's snapshot
    and the gameweek's detailed report; the reasons, or None without any.

    After the phone, so a slow conversation — two requests of up to three
    minutes each — never holds up the owner's message. The snapshot is read
    back from disk, the one :func:`_write_detailed` wrote moments ago, so the
    words are written onto exactly the file the report is rendered from, and
    both are rewritten through the same atomic writers.

    Never at the run's expense: the writer missing twice, the API down, the
    module not importing, a file that will not read — each costs the reasons
    and one line on the log, and the report already written stands with
    "unavailable" in his slots. ``gaffer`` is the decision the run already
    checked was his; it is passed so the caller's condition and this
    function's subject are one object.

    The writer is imported here, as the manager is in :func:`_consult`, so a
    run that never asks for reasons never imports the SDK.
    """
    try:
        from aigaffer.manager.detailed_writer import ReasonsUnavailable, write_reasons
    except Exception as error:  # a broken install costs the prose, not the week
        print(REASONS_SKIPPED.format(reason=type(error).__name__))
        return None
    reasons = None
    try:
        snapshot = next(s for s in load_snapshots(cfg.state_dir, event.id) if s["mode"] == mode)
        reasons = snapshot["reasons"] = write_reasons(cfg, snapshot)
        write_snapshot(cfg.state_dir, event.id, mode, snapshot)
        _render_detailed_report(cfg, event)
    except ReasonsUnavailable as error:
        print(REASONS_SKIPPED.format(reason=error))
    except Exception as error:  # the gaffer's words are a luxury here too
        print(REASONS_SKIPPED.format(reason=type(error).__name__))
    return reasons


def _write_report(cfg: Config, event_id: int, mode: str, report: str) -> None:
    """Keep the report as files: the repo is the managerial diary.

    Two copies. ``state/reports/gw{n}-{mode}.md`` is the history, one file per
    run, never overwritten by the other mode. ``GW{n}.md`` is the polished
    verdict, written at the root beside README.md so the GitHub homepage's
    file listing shows it: the early scout puts it there the evening after
    the round, the scout rewrites it midweek and the deadline run overwrites
    it with the operative plan, which the shared filename does on its own —
    latest wins. (A shelved early scout writes it too, labelled as the
    solver's; the diary is honest about a week nobody was told.) The root is
    the directory holding
    ``state_dir`` rather than the working directory by name: in CI those are
    the same place, since the run starts at the checkout root with
    ``state_dir="state"``, and in a test they are the tmp_path the test owns,
    which is what keeps a test run from leaving verdicts in the real repo.

    The root holds one week: the first verdict of a new week moves the last
    one into ``Gameweek reports/GW{n}/`` beside its detailed report, once
    the new file is written (:func:`aigaffer.layout.write_verdict`). The
    README's marked line points at the root file, which is always the
    current week's.
    """
    path = cfg.state_dir / "reports" / f"gw{event_id}-{mode}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    write_verdict(cfg.state_dir.parent, event_id, report)
    _point_readme(cfg.state_dir.parent, event_id)


# GitHub's tab row (README / LICENSE / …) is a fixed set and GW{n}.md can
# never join it, so the README itself carries one marked line the run
# rewrites — the verdict, one click from the homepage. The marker is the
# whole contract: a README without it (a fork that deleted the line, a
# test that never wrote one) is left byte-for-byte alone.
LATEST_MARKER = "<!-- latest-verdict -->"


def _point_readme(root: Path, event_id: int) -> None:
    """Rewrite the README's marked line to point at ``GW{event_id}.md``."""
    readme = root / "README.md"
    if not readme.exists():
        return
    lines = readme.read_text(encoding="utf-8").splitlines(keepends=True)
    for i, line in enumerate(lines):
        if LATEST_MARKER in line:
            ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            lines[i] = (
                f"📋 **Latest verdict: [GW{event_id}](GW{event_id}.md)**"
                f" {LATEST_MARKER}{ending}"
            )
            readme.write_text("".join(lines), encoding="utf-8")
            return


# The README's second marked line: points and ranks, under the verdict
# pointer and on the same terms — the marker is the contract, and a README
# without it is left alone. Ranks settle after each matchday and no
# scheduled run lands mid-round, so rewriting it on every saved report run
# changes it about once a week.
STANDING_MARKER = "<!-- season-standing -->"


def _last_finished(bootstrap: Bootstrap) -> int | None:
    """The latest gameweek whose matches are all played, None for none yet.

    ``finished`` and not ``review_target``'s ``data_checked``: the entry's
    points and ranks settle when the matches end, and the data check can come
    hours later, so waiting for it could print "After GW8" over GW9's figures.
    """
    return max((e.id for e in bootstrap.events if e.finished), default=None)


def _write_standing(root: Path, summary: EntrySummary, after: int | None) -> None:
    """Rewrite the README's standing line from ``summary``, "after GW{after}".

    ``after`` is the latest finished gameweek (:func:`_last_finished`), not the
    entry's ``current_event``, which flips at the deadline while the figures
    are still the previous round's. With no finished gameweek there is
    nothing to be "after" and the line is left as it was.

    Parts the API did not give are dropped rather than printed as "None"; with
    no points and no ranks at all the line is left as it was, since an empty
    claim would be worse than a stale one.
    """
    readme = root / "README.md"
    if not readme.exists():
        return
    parts = []
    if summary.total_points is not None:
        parts.append(f"{summary.total_points:,} pts")
    if summary.overall_rank is not None:
        parts.append(f"world rank {summary.overall_rank:,}")
    if summary.region_rank is not None:
        parts.append(f"{summary.region} rank {summary.region_rank:,}")
    if not parts or after is None:
        return
    lines = readme.read_text(encoding="utf-8").splitlines(keepends=True)
    for i, line in enumerate(lines):
        if STANDING_MARKER in line:
            ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            lines[i] = f"🏆 **After GW{after}:** {' · '.join(parts)} {STANDING_MARKER}{ending}"
            readme.write_text("".join(lines), encoding="utf-8")
            return


def _deliver(cfg: Config, report: str, unconfigured: str = NOT_CONFIGURED) -> bool:
    """Send the report on, if there is anywhere to send it.

    Half-configured — a token in the secrets and no chat id, or the other way
    about — looks exactly like a working bot until the phone stays quiet, so
    a run that meant to deliver and could not says so.

    The bot token is part of the URL, so it is inside any ``httpx`` error
    this can raise — which makes the exception text unprintable in a log
    anyone can read. The class name says what went wrong without saying it
    with the token attached, and the run survives either way.

    Returns whether the report is as delivered as it will ever be: True when
    the message went, and True too when there was nowhere to send it — an
    unconfigured phone stays unconfigured on the next tick, so waiting for
    one would be waiting forever — False only when a configured send failed
    and a retry might land. The full report ignores the answer, its save
    having deliberately come first; the reminder's save hangs off it.
    """
    if not (cfg.telegram_token and cfg.telegram_chat_id):
        print(unconfigured)
        return True
    try:
        send_report(
            cfg.telegram_token, cfg.telegram_chat_id, report, reply_markup=CLEAR_KEYBOARD
        )
    except Exception as error:  # any failure, and none of them worth the run
        print(f"telegram send failed: {type(error).__name__}")
        return False
    return True
