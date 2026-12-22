"""The conversation with the manager, and the week it either produces or does not.

This is the only module in the project that talks to Anthropic, and the client
is handed to it rather than built here, so every test in the suite runs the
whole loop against a scripted one and none of them can reach the network.

The loop is manual — the SDK's tool runner would drive it in fewer lines — for
three reasons that all come down to the same thing. Every tool call has to be
checked before it takes effect, an illegal one has to go back as a correction
the model can act on rather than as an exception, and the run has to end with a
team sheet whatever the API does. The runner is beta, does not resume a paused
turn, and would put the guardrails inside the tool functions where a raised
exception ends the conversation instead of continuing it.

What the manager may do is deliberately narrow. He may change what the model
believes about a player's minutes, ask for the solver's answer again with those
beliefs in it, and choose one of the plans the solver has actually reached. He
may not name a squad. Everything he chooses from is minted here — the plan-id
registry seeds from the ids the briefing printed and goes on counting across
re-solves — and ``finalize_decision`` is validated against that registry and
against nothing else. The conversation is full of text that looks like plans:
the briefing quotes a public API, a tool result quotes a solver run, and a web
page quotes whoever wrote it. None of it is a plan. The registry is.

And the whole thing is optional. Every failure — a refusal, a rate limit, a
connection that dies, twelve turns or twelve minutes that reach no decision —
degrades to the solver's own recommendation with the reason recorded in
``source``, because a deadline is never silently missed and a manager who
cannot be reached is not a reason to miss one.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from time import monotonic
from typing import TYPE_CHECKING, Any

import anthropic

from aigaffer.chips import BENCH_BOOST, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD, held_by_rules
from aigaffer.config import Config
from aigaffer.continuity import Call, Continuity, clean_reason, differences, fielded
from aigaffer.executed import NO_CHIP as NOTHING_ENTERED
from aigaffer.fielding import fielded_lineup
from aigaffer.manager.briefing import _safe, format_plans, initial_plan_ids, resolved_lineup
from aigaffer.manager.chip_rule import binds, bound_chip, news_behind, relevant_players
from aigaffer.manager.keep_call import check_call
from aigaffer.manager.search_health import call_pending, examine
from aigaffer.manager.tools import (
    CHIP_FIELD_DROPPED,
    MARKUP,
    MAX_SEARCHES,
    MIN_JUSTIFICATION,
    NO_CHIP,
    SYSTEM_PROMPT,
    TOOLS,
    Finalized,
    ToolError,
    names_chip,
    validate_adjustments,
    validate_finalize,
)
from aigaffer.model.xp import PlayerProjection
from aigaffer.news_ledger import Judged
from aigaffer.report.render import chip_label
from aigaffer.runhealth import note_response, note_search_lines
from aigaffer.solver.lineup import Lineup, attacking_evs, pick_lineup
from aigaffer.solver.multiweek import PlannedPath
from aigaffer.solver.optimizer import Plan
from aigaffer.solver.plans import REPLAN_TIME_LIMIT

if TYPE_CHECKING:  # the orchestrator imports the manager, so never the reverse
    from aigaffer.orchestrator import PipelineInputs, SolveResult

# Twelve assistant turns is a long conversation for a decision with this much
# already worked out for it, and the twelfth is spent asking for the decision
# rather than hoping for it.
MAX_TURNS = 12

# A turn the server pauses is resumed, and three times is generous: a fourth
# pause on the same turn is a turn that is not coming back.
MAX_RESUMPTIONS = 3

# And the same conversation against the clock, because a cap on turns is not a
# cap on minutes. Twelve unstreamed turns of an agent that searches the web
# between them can run long, and the run they are inside has a deadline of its
# own: the report is due before the gameweek's, and the workflow gives the whole
# job forty minutes. Twelve minutes leaves room for the turn already in flight —
# the client the orchestrator builds bounds that one at five minutes and one
# retry — and for the solver's own week to be rendered and sent after it.
#
# A resolve is a sweep of the window — up to eight windowed solves at
# :data:`~aigaffer.solver.plans.SWEEP_TIME_LIMIT` seconds each, six minutes at
# the outside and about four on a hard board — and it is run inside the budget,
# so a gaffer who re-solves once has that much less of it for his research.
#
# The budget is checked before a request and never during one, so the whole of
# the last turn falls outside it. A hung request is ten minutes; a resolve that
# turn asks for once the budget has gone is refused (see ``_resolve``), since
# the loop gives the week back at its next check and nothing could read it. So
# the manager takes twenty-two minutes at the outside — twelve, then a hung
# last turn of ten, which is longer than a resolve begun just inside the
# budget — and with the first sweep before him and the rendering after, the
# whole job stays near thirty of the forty.
#
# A worse report on time beats a better one that missed, every week.
TIME_BUDGET_SECONDS = 720
OUT_OF_TIME = "out of time"
RESOLVE_OUT_OF_TIME = (
    "Out of time: there is no time left to re-solve. Finalize one of the plans"
    " already on the board."
)

# Non-streaming, because the loop reads whole messages and shows nobody a
# partial one. What that costs is a request the client has to wait out in
# silence: a turn at this effort can run its searches on the server before a
# single token comes back, and it is minutes rather than seconds. The orchestrator's
# five-minute timeout is what makes it safe, and the two-minute one this was
# first written with is what made it fail every time. Effort is the depth
# control on this model; thinking is adaptive by default and an explicit
# configuration risks a 400, so the parameter is not sent at all.
#
# Medium is Opus 5.5's own default and is set explicitly anyway, so that a
# change of default on the platform's side is never a change of behaviour on
# ours.
MAX_TOKENS = 16000
EFFORT = {"effort": "medium"}

MANAGER = "manager"
FALLBACK = "solver-fallback"

# How often a decision that changes the earlier call may be sent back for want
# of a reason or of new evidence, and how much of the budget has to be left to
# send one back at all. Unlike an illegal plan or captain, this is a decision
# that could be entered as it stands, so it is never worth the week: past
# either limit, and on the last turn, it is accepted as it is.
MAX_CONTINUITY_REFUSALS = 2
INSIST_FLOOR_SECONDS = 240
CHANGE_ACCEPTED = "earlier call changed without new evidence: accepted ({refusals} refusals)"
CHANGE_UNCHECKED = "earlier call: the change could not be checked ({reason}) — accepted"
HELD = "the decision sent back for its reason stands: {reason}"

# The refresh clause first, because the live GW3 scout showed what happens
# without it: the gaffer ended a turn exactly as the prompt tells it to —
# to refresh a spent search allowance — and this message's bare demand
# talked it into finalizing instead, after which it wrote "my allowance
# ran out and it did not refresh" into the rationale, wrongly. The demand
# stays: a model that merely talks, twice running, is still told outright to decide.
NUDGE = (
    "That is not a decision yet. If you ended your turn to refresh your"
    " search allowance, it is fresh now — continue the research you paused"
    " for. Otherwise finish the job: call finalize_decision with the plan id"
    " you have settled on, your captain and vice from that plan's eleven, a"
    " chip (or 'none'), and the rationale."
)

# The decision, asked for in words, because Opus 5.5 answers a forced
# ``tool_choice`` ("tool" or "any") with an HTTP 400 and so the request never
# carries one. This is what stands in for it on the three turns that used to be
# forced: a second consecutive stall, the turn after one cut off at max_tokens,
# and the last turn. It is strict about the shape of the turn — one call, no
# searches, no other tool, no prose-only reply — because those are the ways an
# unforced model can still avoid deciding, and ``finalize_decision`` is a
# strict tool, so a call that does come is well-formed.
#
# It is appended to the conversation and stays there. Opus 5.5 binds its
# thinking blocks to the history they were produced in, so an earlier message
# is never edited or removed; the instruction is one more user turn at the end,
# and "one turn's worth of insistence, not a mode" is now a matter of not
# appending it again rather than of leaving a parameter off.
FINALIZE_NOW = (
    "Decide now. This turn must be exactly one finalize_decision call and"
    " nothing else: no searches, no other tools, and no reply that is only"
    " text. Give the plan id you have settled on (or the solver's pick, if you"
    " have settled on none), your captain and vice from that plan's eleven, a"
    " chip (or 'none'), and the rationale."
)

# What he is told when his searches did not all come back, inside the result of
# the tool he called beside them. The search tool runs on the server and a
# refused search reads to him like a broken tool: the GW12 scout wrote that it
# "stopped working", carried on, and never used the next turn's allowance.
#
# The allowance is called fresh only where the docs say it is, which is after
# searches run from code. The retry is his to make because the searches are run
# on the server and the loop has nothing it could send again.
#
# Each is said once a conversation: a second cap of eight is already past the
# run's budget of fifteen. And neither is said once the clock is half gone, or
# on the last two turns, because a worse-researched week on time beats a better
# one that ran out of time and gave the week back to the solver.
SPENT_NOTE = (
    f"Search allowance: you used all {MAX_SEARCHES} of this turn's searches, so"
    " any further one was refused. That is the cap, not a broken tool."
)
FRESH_NOTE = (
    " The allowance is fresh now: if a player you would buy, captain or start"
    " is still unchecked, search for him before you finalize, within the run's"
    " search budget. If a search still fails, say so and decide."
)
NOT_FRESH_NOTE = (
    " A further search may be refused: decide on what you have, and say who"
    " went unchecked."
)
RETRY_NOTE = (
    "Some searches failed on the server's side. Try those once more; if they"
    " fail again, go on without them and say so."
)
NOTES_UNTIL_SECONDS = TIME_BUDGET_SECONDS / 2

# What the report says when there was no managerial view to print. The reason
# lives in ``source``; this is the sentence beside it, and it never carries the
# text of an exception — a bot token or an API key can be inside one.
NO_VIEW = (
    "No managerial view this week: the solver's own recommendation stands,"
    " unadjusted."
)

# What Task 5 builds as a closure over build_projections and solve: expected
# minutes in, a fresh shortlist and fresh projections out.
Resolver = Callable[
    [dict[int, float]], tuple["SolveResult", dict[int, PlayerProjection]]
]

# One more window solve on a board with the week-1 chip pinned: what the
# orchestrator builds over plans.solve_window. (board, (chip, True)) in, the
# plan and its path out, or None for no answer.
Replanner = Callable[[dict, tuple[str, bool]], "tuple[Plan, PlannedPath] | None"]

# A plan whose net and path assume a chip this week that is not the chip he
# finalized is re-planned once, in the conversation when there is time: one
# window solve with the week-1 chip pinned to his. The two outcomes the record
# keeps, and the lines the log keeps.
REPLANNED = "replanned"
NOT_REPLANNED = "not_replanned"
REPLAN_FAILED = "re-plan failed: {reason}"
DECLINE_UNARGUED = "chip declined without news: decline unargued, accepted ({chips})"
# A decision finalized over a mismatch the conversation could not settle: its
# moves stand, and the orchestrator re-plans the window around them
# (orchestrator._replan). Never recorded: _replan always resolves it.
PENDING_PIN = "pending_pin"

# The chip rule (aigaffer.manager.chip_rule): a chip the solver plays this
# week, with nothing later on the calendar worth saving it for, is played
# unless there is concrete team news against it. The reason the report
# prints after "because", the log lines, and what the chip turns on, in the
# words the refusal uses.
RULE_REASON = "the chip rule plays it: no team news against it"
RULE_PLAYED = "chip rule: the {chip} is played (no team news against it)"
RULE_UNCHECKED = "chip rule: not checked ({reason})"
RULE_NEWS_UNREAD = "chip rule: news not read ({reason}); the rule plays the chip"
RULE_BUILD_FAILED = "chip rule: the chip's plan not built ({reason}); the solver's week"
RULE_FALLBACK = "chip rule: the solver's week plays the {chip}"
_TURNS_ON = {
    FREE_HIT: "the free hit's eleven or your current eleven",
    TRIPLE_CAPTAIN: "the captain",
    BENCH_BOOST: "the fifteen it fields",
    WILDCARD: "your squad or the one it would rebuild into",
}


@dataclass
class ManagerDecision:
    """The week's decision and where it came from.

    ``lineup`` is picked from the chosen plan's squad on the projections in
    force when it was chosen — the adjusted ones, if he re-solved — with the
    captain and vice overwritten by his, which is why they are also carried
    beside it: the two must never be read apart.

    ``source`` is ``"manager"`` or ``"solver-fallback: <reason>"``, and it is
    printed in the report, because "the solver picked this" and "the manager
    picked this" are different claims and the owner is entitled to know which
    he is reading.

    ``projections`` is what the decision was costed on — the ones in force
    when he finalized, which are the re-solve's if he re-solved. The report is
    written on them, so that the eleven it prints and the numbers beside it
    describe the same week. None on a fallback: that is the solver's own week
    and the pipeline already holds the projections it was solved on.

    ``adjustments`` and ``unapplied`` are the two halves of the record he kept,
    and the line between them is the last ``resolve``. Only what that re-solve
    was run on reached the projections this decision is costed against;
    anything he wrote down after it — or never re-solved on at all — changed
    nothing, and saying otherwise would be a report claiming a minutes model it
    did not use. Both halves are kept because both happened: one is what he
    did, the other is what he only said.

    ``record`` is every ``adjust_players`` call he made, in order, applied or
    not, with the news fields the three-key halves above leave out. The news
    ledger's write reads it; the decision record and the report never do.

    ``registry`` is every plan he could have finalized, under the id he saw it
    by: the briefing's shortlist and every re-solve after it, as it stood when
    he decided. The detailed report lists them as the options weighed, and
    an id at or above the shortlist's length is a re-solve's. On a fallback it
    is the shortlist alone — the week is the solver's, chosen from the plans
    the briefing printed, and a re-solve's plans are not what it rests on.
    """

    plan: Plan
    lineup: Lineup
    captain: int
    vice: int
    chip: str
    chip_justification: str
    rationale: str
    adjustments: list[dict]
    searches: int
    source: str
    projections: dict[int, PlayerProjection] | None = None
    unapplied: list[dict] = field(default_factory=list)
    # Every adjust_players record he made, in order, applied or not, with
    # the news fields (news-ledger spec §6). The ledger's write reads it;
    # the decision record and the report never do.
    record: list[dict] = field(default_factory=list)
    registry: dict[int, Plan] = field(default_factory=dict)
    # Why it is not the earlier call, as the report prints it after "because".
    # None for a week that keeps it, has none, or is the solver's.
    change_reason: str | None = None
    # The re-plan of a plan whose week-1 chip he overruled, when there was
    # one (see _Conversation._replanned): status, pin, the id offered, how it
    # was adopted, and whether the solve proved. None when no chip was
    # overruled, or the conversation left the re-plan to the orchestrator.
    replan: dict | None = None
    # Whether this run's one re-plan solve has been spent, so the orchestrator
    # never spends a second.
    replan_spent: bool = False
    # The board the projections in force were solved on (plans.Sweep.board):
    # the orchestrator's re-plan asks it when the conversation could not.
    board: dict | None = None
    # The plan his last re-solve ranked first, for the evaluation log alone;
    # None when he never re-solved.
    solver_top: Plan | None = None
    # The chip rule's part in this decision, when it had one: the chip it
    # bound, whether it played it ("played"), let a decline through on news
    # ("declined_with_news", with the news), or the solver's week played it
    # with nobody to decide ("fallback"); whether a refusal went back, and
    # whether the chip's solve proved. None when the rule did not bind.
    chip_rule: dict | None = None
    # The re-planned plan offered to him and refused, carried for the
    # orchestrator: if the window cannot be re-planned around his own moves,
    # this complete plan without the chip is sent rather than a stale one.
    replan_offer: Plan | None = None


def run_manager(
    client: anthropic.Anthropic,
    cfg: Config,
    inputs: "PipelineInputs",
    solve0: "SolveResult",
    projections0: dict[int, PlayerProjection],
    briefing: str,
    resolver: Resolver,
    *,
    today: date | None = None,
    continuity: Continuity | None = None,
    replanner: Replanner | None = None,
    minutes: Mapping[int, float] | None = None,
    ledger: Mapping[int, Judged] | None = None,
) -> ManagerDecision:
    """Put the week to the manager and come back with a decision, always.

    ``client`` is injected rather than built, and nothing here touches it but
    ``messages.create``: the suite runs the whole loop against a scripted stand-in
    and no test can reach the network by accident.

    ``solve0`` and ``projections0`` are the run as the solver left it: the
    plans the briefing numbered, and the projections it numbered them on. They
    are also the fallback — every failure below returns the solver's own
    recommendation built from them.

    Given a ``solve0`` the solver produced, this never raises. The exception
    chain names the failures the SDK actually has, and the bare ``except`` under
    it is not a lapse: an unexpected error in this module is a bug in this
    module, and losing the week's report to it would be a second, worse one.

    Setting the conversation up is inside the try for the same reason. It reads
    the fetch — clubs off the bootstrap, positions off the board — and a fetch
    that came back malformed would otherwise raise past every handler here and
    take the report with it, which is exactly the failure this is for.

    ``today`` is the briefing's own date, so that a quote the briefing allows
    is never refused; it defaults to the current UTC date.

    ``continuity`` is the call made earlier this gameweek, which a decision is
    held to unless something is new (:mod:`aigaffer.manager.keep_call`). None,
    the default, holds it to nothing.

    ``replanner`` is one window solve with the week-1 chip pinned, spent at
    most once a conversation on a decision that overrules the chip its plan
    was built for (:meth:`_Conversation._replanned`). None leaves any such
    decision to the orchestrator's own re-plan.

    ``minutes`` are the model's own expected minutes and ``ledger`` the news
    ledger as this run judged it: what the chip rule reads for news against a
    chip it binds (:mod:`aigaffer.manager.chip_rule`). None is none.
    """
    conversation = None
    try:
        conversation = _Conversation(
            client,
            cfg,
            inputs,
            solve0,
            projections0,
            briefing,
            resolver,
            today or datetime.now(UTC).date(),
            continuity,
            replanner,
            minutes,
            ledger,
        )
        return conversation.run()
    except (
        anthropic.RateLimitError,  # too many requests, or too many tokens
        anthropic.APIStatusError,  # a 4xx or 5xx: bad request, overloaded, refused
        anthropic.APIConnectionError,  # the network, or a request that timed out
        anthropic.AnthropicError,  # anything else the SDK raises on its own
    ) as error:
        return _abandoned(solve0, conversation, type(error).__name__, inputs)
    except Exception as error:  # ours, then — and still not the run's problem
        return _abandoned(solve0, conversation, f"unexpected {type(error).__name__}", inputs)


def _abandoned(
    solve0: "SolveResult",
    conversation: "_Conversation | None",
    reason: str,
    inputs: "PipelineInputs | None" = None,
) -> ManagerDecision:
    """The solver's own week, with the reason it is being read instead.

    ``conversation`` is None when there was never one: the failure happened
    while the loop was being built, and then not even a search count survives
    it. Everything this returns comes from ``solve0``, which is the one thing
    that cannot have been the problem — it was in hand before the manager was
    asked anything.

    The adjustments go with the manager. They were never applied to the plan
    this returns, and listing them under it would be a report claiming a
    minutes model it did not use. The projections go with them, and for the
    same reason: this is the solver's own week, and the caller is holding the
    projections it was solved on. The searches stay: they happened, and they
    were paid for.

    Unless he had decided. A decision sent back only for changing the earlier
    call was legal and complete, and whatever stopped the conversation after
    that is no reason to lose it: it stands, and it is his.

    The chip is the chip rule's (:func:`rule_fallback_chip`): the solver's own
    week-1 chip when nothing later on the calendar is worth saving it for —
    nobody is here to bring news against it — and none otherwise, left to the
    owner as it always was. ``inputs`` is what that reads; None is no chip.
    """
    if conversation is not None and conversation.held is not None:
        print(HELD.format(reason=reason))
        return replace(
            conversation.held,
            searches=conversation.searches,
            record=[dict(r) for r in conversation.record],
        )
    lineup = solve0.lineup
    chip = rule_fallback_chip(solve0, inputs)
    return ManagerDecision(
        plan=solve0.choice,
        lineup=lineup,
        captain=lineup.captain,
        vice=lineup.vice,
        chip=chip,
        chip_justification="",
        rationale=NO_VIEW,
        adjustments=[],
        searches=conversation.searches if conversation is not None else 0,
        source=f"{FALLBACK}: {reason}",
        # The shortlist, minted afresh rather than read off the conversation:
        # there may never have been one, and a re-solve's plans are not what
        # this week was chosen from.
        registry=dict(initial_plan_ids(solve0)),
        chip_rule=None if chip == NO_CHIP else {
            "chip": chip, "status": "fallback", "refused": False, "news": [],
            "proven": _proven(solve0.choice),
        },
    )


def rule_fallback_chip(solve0: "SolveResult", inputs: "PipelineInputs | None") -> str:
    """The chip the solver's own week plays when nobody decided it.

    Its week-1 chip, when the chip rule binds it — held, and nothing later on
    the calendar worth saving it for — and none otherwise. None too once the
    owner has entered a chip (the week's is his), and whenever anything here
    cannot be read: a fallback never plays a chip on a guess. Never raises.
    """
    try:
        path = solve0.choice.path
        if inputs is None or path is None or path.week1_chip == NO_CHIP:
            return NO_CHIP
        executed = getattr(inputs, "executed", None)
        if executed is not None and executed.chip != NOTHING_ENTERED:
            return NO_CHIP
        kind = path.week1_chip
        if not binds(kind, held=held_by_rules(inputs), calendar=solve0.calendar, event=inputs.event.id):
            return NO_CHIP
        print(RULE_FALLBACK.format(chip=_said(kind)))
        return kind
    except Exception as error:  # the solver's week, chip or none, is never lost to this
        print(RULE_UNCHECKED.format(reason=type(error).__name__))
        return NO_CHIP


def _proven(plan: Plan) -> bool | None:
    return plan.path.proven if plan.path is not None else None


class _Conversation:
    """One run of the loop, and the state that accumulates across its turns.

    The state is the point: the plan-id registry, the minute adjustments, the
    projections currently in force and the count of searches spent all outlive
    a single turn, and all of them are read by the fallback if the next request
    is the one that fails.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        cfg: Config,
        inputs: "PipelineInputs",
        solve0: "SolveResult",
        projections: dict[int, PlayerProjection],
        briefing: str,
        resolver: Resolver,
        today: date,
        continuity: Continuity | None = None,
        replanner: Replanner | None = None,
        minutes: Mapping[int, float] | None = None,
        ledger: Mapping[int, Judged] | None = None,
    ) -> None:
        self.today = today
        self.replanner = replanner
        # What the chip rule reads for news: the model's minutes, the ledger,
        # and whether its one refusal has gone back. ``rule_news`` is the news
        # that let this finalize's decline through, for the record.
        self.minutes: Mapping[int, float] = minutes or {}
        self.ledger: Mapping[int, Judged] = ledger or {}
        self.rule_refused = False
        self.rule_news: dict | None = None
        # The re-planned plan he was offered, once he has been.
        self.offer_plan: Plan | None = None
        # The board of the projections in force: the briefing's solve's, then
        # each re-solve's. A re-plan is asked on it, so its plan is costed on
        # the numbers the decision is.
        self.board: dict | None = solve0.board
        # Each solve's own pick, by solve index: a plan finalized off a solve
        # whose pick played a chip this week declines that chip too.
        self.choices: dict[int, Plan] = {0: solve0.choice}
        # The one re-plan a conversation may spend, the record of it, and the
        # id of the plan it offered.
        self.replan_spent = False
        self.replan: dict | None = None
        self.offered: int | None = None
        # The argument for declining the plan's chip, once made, carried to a
        # later finalize that has none; and whether a missing one has already
        # been sent back (once only).
        self.declined_why = ""
        self.decline_refused = False
        self.continuity = continuity
        # A legal decision sent back for changing the earlier call, the latest
        # of them, and how many there have been.
        self.held: ManagerDecision | None = None
        self.refusals = 0
        self.client = client
        self.cfg = cfg
        self.inputs = inputs
        self.solve0 = solve0
        self.projections = projections
        self.resolver = resolver

        # The ids the briefing printed, minted in the one place that mints them.
        self.registry: dict[int, Plan] = dict(initial_plan_ids(solve0))
        # Which solve each plan came from, the briefing's being the first: two
        # plans' nets are comparable only inside one.
        self.solve_of: dict[int, int] = dict.fromkeys(self.registry, 0)
        # The briefing is the longest thing in the conversation and never
        # changes once written, so it is cached with the system prompt: the
        # loop is up to a dozen turns and every one of them resends it.
        self.messages: list[dict] = [{"role": "user", "content": [_cached(briefing)]}]
        self.adjustments: dict[int, float] = {}
        # What the last re-solve was actually run on, as it stood then. The
        # accumulated adjustments above go on changing after it; this does not,
        # which is what makes it the answer to "which of these took effect?".
        self.spent: dict[int, float] = {}
        self.record: list[dict] = []
        self.searches = 0
        # What this turn's searches said about themselves, reset every turn,
        # and which notes have been given, which is not.
        self.turn = 0
        self.spent_caps: list[bool] = []
        self.transient = False
        self.noted: set[str] = set()
        # The server-side container his searches ran in, once there has been
        # one. The web_search tool this loop declares filters its results by
        # running code on Anthropic's servers, so a turn that searches comes
        # back with ``server_tool_use``/``code_execution_tool_result`` blocks in
        # it and a container id beside them — and a request that replays those
        # blocks without the id is rejected outright: *"container_id is required
        # when there are pending tool uses generated by code execution with
        # tools"*. That 400 is what stopped every live conversation dead on its
        # second request, because the first request never has one to send.
        #
        # It is carried rather than renewed: the container is good for an hour
        # against a budget of twelve minutes, so no run this loop can have
        # outlives it.
        self.container: str | None = None
        # When the clock started. Here rather than in :meth:`run`, because a
        # conversation is built to be run at once and the one thing the budget
        # must not depend on is how many places read it.
        self.started = monotonic()

        self.clubs = {team.id: team.short_name for team in inputs.bootstrap.teams}
        self.positions = {pid: p.element_type for pid, p in inputs.players.items()}

    def run(self) -> ManagerDecision:
        """Turn after turn until he decides, or until we stop asking.

        Two things stop us asking: :data:`MAX_TURNS`, and the clock. The clock
        is read before every request — the turns here and the resumptions in
        :meth:`_ask` — because a budget that is already spent buys nothing by
        being spent again. A request already in flight is left to come back:
        its answer is paid for either way, and the client's own timeout is what
        bounds it.
        """
        nudged = False

        for turn in range(1, MAX_TURNS + 1):
            self.turn = turn
            self.spent_caps = []
            self.transient = False
            if self._expired():
                return self.fallback(OUT_OF_TIME)
            if turn == MAX_TURNS:
                self._ask_for_decision()
            response = self._ask()
            # Asking is one turn's worth of insistence, not a mode: a turn cut
            # off mid-sentence should not cost him the rest of his research.
            # The words stay in the history, but nothing repeats them.
            if response is None:
                # Either the pauses ran out or the clock did, and the two are
                # different weeks to explain: one is a turn that would not come
                # back, the other is a turn there was no longer time for.
                return self.fallback(OUT_OF_TIME if self._expired() else "pause_turn")

            # Before the content, always: on a refusal there may be nothing in
            # it, and reading it first is how that becomes a crash.
            stop = getattr(response, "stop_reason", None)
            if stop == "refusal":
                return self.fallback("refusal")
            if stop == "max_tokens":
                # A turn cut off mid-sentence is a turn that never happened: its
                # half-written tool call cannot be answered, so it is dropped
                # rather than sent back, and the next turn asks for the decision.
                # Its searches go uncounted, as they always have, but a search
                # that failed in it still reaches the journal.
                self._observe(response)
                self._ask_for_decision()
                continue

            decision, results = self._act(response)
            if decision is not None:
                return decision
            if results:
                self._append(response)
                self._annotate(results)
                self.messages.append({"role": "user", "content": results})
                # Real work buys back the right to pause: the prompt tells him
                # a turn boundary refreshes his search allowance, so a bare
                # turn-end between productive turns is sometimes the correct
                # move, and only *consecutive* stalling earns the escalation.
                nudged = False
                continue

            # He talked instead of deciding. Once is worth a word; after that
            # the decision is asked for outright, in place of the word and not
            # on top of it, and is asked for again after every further stall.
            self._append(response)
            if nudged:
                self._ask_for_decision()
            else:
                # A block list rather than a bare string, like every other
                # message this loop writes: the request marks the last block of
                # the last message, and a string has no blocks to mark.
                self.messages.append({"role": "user", "content": [_text(NUDGE)]})
            nudged = True

        return self.fallback(f"no decision in {MAX_TURNS} turns")

    def _ask_for_decision(self) -> None:
        """Put :data:`FINALIZE_NOW` at the end of the conversation, once.

        Append-only on purpose: Opus 5.5 binds its thinking blocks to the
        conversation they were written in, so nothing already answered is ever
        edited or removed. Three shapes of end need three shapes of append:

        * It ends on a user message, which is the usual case: tool results, the
          nudge, or the briefing itself. Nobody has answered that message yet,
          so no thinking block follows it, and the instruction goes after its
          last block as one more text block. A second user message instead
          would be two user turns running, which the API is not promised to
          accept. The message is replaced by a copy with the longer list rather
          than extended in place, because the request already sent holds the
          same dict and must not be edited behind its back.
        * It ends on tool results *and* a server tool call is still waiting for
          its own result, because he called it in the same breath as one of
          ours. Then the message may hold nothing but tool results — a text
          block after them is a 400, and a 400 is the solver's week — so the
          instruction goes inside the last result's content. Only then: a
          result's text weighs less than the user's own words, and this is the
          line that gets a decision out of the last turn.
        * It ends on an assistant turn, as it does after a second stall: then
          the instruction is a user message of its own.

        The message edited is always one nobody has answered, so no thinking
        block that survives was written after it.

        And if the conversation already ends in the instruction, nothing is
        done: a run of truncated turns is each of them dropped, so each would
        otherwise add another copy. That is what keeps asking "one turn's
        worth of insistence, not a mode".
        """
        block = _text(FINALIZE_NOW)
        last = self.messages[-1] if self.messages else None
        if last is not None and last["role"] == "user":
            content = last["content"]
            if content and content[-1] == block:
                return
            tail = content[-1] if content else None
            if self._must_stay_results(tail):
                if not tail["content"].endswith(FINALIZE_NOW):
                    inside = {**tail, "content": f"{tail['content']}\n\n{FINALIZE_NOW}"}
                    self.messages[-1] = {"role": "user", "content": [*content[:-1], inside]}
                return
            self.messages[-1] = {"role": "user", "content": [*content, block]}
        else:
            self.messages.append({"role": "user", "content": [block]})

    def _must_stay_results(self, tail: Any) -> bool:
        """Is ``tail`` a tool result that a text block may not follow?

        Never raises: whatever it cannot tell is a no, and the decision is
        asked for as it always was.
        """
        try:
            return (
                isinstance(tail, dict)
                and tail.get("type") == "tool_result"
                and isinstance(tail.get("content"), str)
                and call_pending(self.messages)
            )
        except Exception:  # the ask matters more than where it goes
            return False

    def fallback(self, reason: str) -> ManagerDecision:
        """Give the week back to the solver, from inside the loop."""
        return _abandoned(self.solve0, self, reason, self.inputs)

    def _ask(self) -> Any:
        """One assistant turn, resumed as often as the server pauses it.

        A pause is not a failure and not a fresh start: the server has stopped
        part-way through a turn it means to finish, and the way to finish it is
        to put what it has already produced into the conversation and ask
        again. Sending the same request again instead would only buy the same
        pause, at the price of running its searches twice.

        So the paused content is appended — searches counted, because they were
        run and paid for — and the next request continues from it. This is the
        one place a request may end on an assistant turn, and the only one: for
        a paused turn the API reads that as the continuation it is, rather than
        as the prefill this model refuses.

        None if it is still paused after :data:`MAX_RESUMPTIONS`, or if the
        time budget goes while it is paused: a turn that will not come back is
        not a turn to keep paying for, and neither is one there is no longer
        time to finish. The caller reads the clock again to tell them apart.
        """
        for attempt in range(MAX_RESUMPTIONS + 1):
            if attempt and self._expired():
                return None
            response = self.client.messages.create(**self._request())
            note_response("decision", response)
            # Before the stop reason is read, and on every answer: a paused turn
            # opens the container just as a finished one does, and the request
            # that resumes it is already replaying the blocks that need it.
            self._note_container(response)
            if getattr(response, "stop_reason", None) != "pause_turn":
                return response
            self._count(response)
            self._append(response)
        return None

    def _expired(self) -> bool:
        """Has the conversation outrun :data:`TIME_BUDGET_SECONDS`?"""
        return monotonic() - self.started > TIME_BUDGET_SECONDS

    def _request(self) -> dict:
        """The request, byte-stable where it can be: the system block never
        moves, so the prefix caches, and the messages are copied so that a
        request already sent cannot be edited by the turn after it.

        Three cache breakpoints, of the four the API allows. Two never move —
        the system prompt and the briefing, which is the whole of what cannot
        change once the conversation has started. The third rides the end of
        the messages, and it is the one that matters by the twelfth turn: the
        conversation is resent in full every time, so the prefix that grows is
        the expensive one, and a marker only on the fixed head of it leaves
        every turn's searches and tool results to be paid for again on the next.

        It moves rather than multiplies. The marker is put on the copy this
        request sends and never on ``self.messages``, so nothing accumulates,
        nothing already sent is edited afterwards, and the count stays at three.

        ``container`` goes on every request after a turn has opened one, and it
        is not optional then: see :meth:`_note_container` for what the
        conversation is carrying by that point and why the API refuses to take
        it without being told which container it belongs to.

        There is no ``tool_choice``, on any request: Opus 5.5 rejects a forced
        one, and the decision is asked for in words instead (see
        :data:`FINALIZE_NOW`).
        """
        messages = list(self.messages)
        if messages:
            messages[-1] = _rolling(messages[-1])
        request = {
            "model": self.cfg.manager_model,
            "max_tokens": MAX_TOKENS,
            "output_config": EFFORT,
            "system": [_cached(SYSTEM_PROMPT)],
            "tools": TOOLS,
            "messages": messages,
        }
        if self.container is not None:
            request["container"] = self.container
        return request

    def _act(self, response: Any) -> tuple[ManagerDecision | None, list[dict]]:
        """Carry out every tool call in one assistant turn.

        All of them, and their results go back in one user message: results
        split across two messages teach the model not to ask for two things at
        once, and a call left unanswered is a request the API will reject.

        A legal ``finalize_decision`` ends the conversation where it stands.
        Anything after it in the same turn is a tool call whose result nobody
        will ever read, and running it would let a re-solve rewrite the
        projections the decision was just built on.
        """
        self._count(response)

        results: list[dict] = []
        for block in getattr(response, "content", None) or []:
            if getattr(block, "type", None) != "tool_use":
                continue

            name = getattr(block, "name", "")
            block_id = getattr(block, "id", "")
            given = getattr(block, "input", None)
            args = given if isinstance(given, dict) else {}
            try:
                if name == "finalize_decision":
                    return self._decide(args), results
                results.append(_result(block_id, self._tool(name, args)))
            except ToolError as error:
                results.append(_result(block_id, str(error), failed=True))
        return None, results

    def _tool(self, name: str, args: dict) -> str:
        if name == "adjust_players":
            return self._adjust(args)
        if name == "resolve":
            return self._resolve()
        raise ToolError(
            f"There is no tool called '{name}'. The tools are adjust_players,"
            " resolve, web_search and finalize_decision."
        )

    def _adjust(self, args: dict) -> str:
        """Record what he now believes about somebody's minutes.

        Nothing is projected here — the adjustments accumulate and are spent by
        the next ``resolve`` — and the result names players by id and by nothing
        else. Every other field we hold about a player came off a public API,
        and this document's structure is its own.
        """
        records = validate_adjustments(
            args, self.inputs.players, today=self.today, event=self.inputs.event.id
        )
        self.record.extend(records)
        for record in records:
            self.adjustments[record["player_id"]] = record["expected_minutes"]

        return "\n".join(
            [
                "Recorded: " + _minutes(records) + ".",
                "In force for the next resolve: " + _in_force(self.adjustments) + ".",
                "Nothing has changed yet — call resolve to re-project and"
                " re-solve with these.",
            ]
        )

    def _resolve(self) -> str:
        """Ask the solver the week's question again, with his minutes in it.

        The fresh plans are numbered from where the registry has got to and
        added to it, so an id means one plan for the whole conversation. The
        lines are rendered by the briefing's own formatter: it is the one place
        that knows how a plan reads, and the one place that sanitizes the names
        it reads them with.

        Not once the budget has gone. The loop reads the clock before the next
        request and gives the week back to the solver when it has run out, so a
        re-solve started now has no turn left to be read in: it is a sweep of
        the window — minutes, at the sweep's limits — spent on nothing, at the
        tail of a deadline run. Refused, the turn ends exactly as it would
        have, minus the sweep; a plan already on the board can still be
        finalized beside it, and only a plan the re-solve would have made — a
        number he never saw — cannot.
        """
        if self._expired():
            raise ToolError(RESOLVE_OUT_OF_TIME)
        overrides = dict(self.adjustments)
        try:
            solved, projections = self.resolver(overrides)
        except Exception as error:  # the solver's bad week, not the manager's
            raise ToolError(
                f"The re-solve failed ({type(error).__name__}) and nothing"
                " changed. The plans you have already been shown are still on"
                " the board — finalize one of those, or adjust and try again."
            ) from error

        if not solved.plans:
            raise ToolError(
                "The re-solve reached no legal squad at all, so nothing changed."
                " The plans you have already been shown are still on the board."
            )

        self.projections = projections
        # Spent, now that it has worked: these minutes are in the projections
        # every plan below is costed on, and a decision taken from here is
        # taken on them. A re-solve that raised or reached nothing gets no
        # further than the guards above and spends nothing.
        self.spent = overrides
        first = len(self.registry)
        fresh = [(first + offset, plan) for offset, plan in enumerate(solved.plans)]
        self.registry.update(fresh)
        index = max(self.solve_of.values(), default=0) + 1
        self.solve_of.update(dict.fromkeys(dict(fresh), index))
        self.choices[index] = solved.choice
        self.board = solved.board
        pick = next((pid for pid, plan in fresh if plan is solved.choice), None)
        # The pick's eleven and bench, on the projections now in force: the
        # very lineup _decide would build if he finalized it.
        lineup = (
            []
            if pick is None
            else [
                resolved_lineup(
                    self._lineup(solved.choice),
                    self.inputs.players,
                    self.inputs.event.id,
                    pick,
                )
            ]
        )

        return "\n\n".join(
            [
                _resolved(self.adjustments),
                format_plans(
                    fresh, self.inputs.players, self.clubs, projections, pick
                ),
                *lineup,
                f"{_earlier(first)} still on the board and can still be"
                " finalized, but the numbers on them were computed before these"
                " adjustments.",
            ]
        )

    def _decide(self, args: dict) -> ManagerDecision:
        """His decision, if it is a legal one; otherwise the correction.

        The armbands are checked against the same eleven the decision is built
        with — :func:`pick_lineup` on the chosen plan's squad, on the
        projections now in force — so a captain who passes the check is a
        captain who is in the team we enter.

        Then, in this order: a chip the chip rule binds is declined only on
        news (:meth:`_ruled`, which may return the rule's own week instead), a
        chip he overrules has to be argued (:meth:`_declined`), the earlier
        call is held (:meth:`_kept`), and a plan whose net assumed a chip he is
        not playing is re-planned (:meth:`_replanned`) — last, so the one
        re-plan solve is spent only on a decision that would otherwise be
        entered.
        """
        final = validate_finalize(
            args, self.registry, lambda plan: self._lineup(plan).xi
        )
        ruled = self._ruled(final)
        if ruled is not None:
            return ruled
        justification = self._declined(final)
        lineup = self._lineup(final.plan)
        applied, unapplied = self._split()
        decision = ManagerDecision(
            plan=final.plan,
            lineup=replace(lineup, captain=final.captain, vice=final.vice),
            captain=final.captain,
            vice=final.vice,
            chip=final.chip,
            chip_justification=justification,
            rationale=final.rationale,
            adjustments=applied,
            unapplied=unapplied,
            record=[dict(r) for r in self.record],
            searches=self.searches,
            source=MANAGER,
            # The ones in force: the re-solve's if he re-solved, the
            # briefing's if he did not. The lineup above was picked from them
            # and the report is written on them.
            projections=self.projections,
            # A copy: the ids he chose among, frozen at the moment he chose.
            registry=dict(self.registry),
            replan_spent=self.replan_spent,
            board=self.board,
            solver_top=self._solver_top(),
            chip_rule=self.rule_news,
        )
        decision = replace(decision, change_reason=self._kept(args, final, decision))
        return self._replanned(final, decision)

    # --- the chip rule ---------------------------------------------------------

    def _ruled(self, final: Finalized) -> ManagerDecision | None:
        """The rule's week, the refusal that comes first, or None to go on.

        When this finalize declines a chip the rule binds (held, nothing later
        on the calendar worth saving it for: :func:`chip_rule.bound_chip`), the
        decline stands only on concrete news about the players the chip turns
        on (:func:`chip_rule.news_behind`). Without it the finalize goes back
        once, the rule's week held meanwhile so a conversation that dies sends
        it; finalized again without news, or with no room to ask, the rule's
        week is the decision. With news it goes on as any decline does, and
        the news rides on the record.

        Whether the rule binds is the one thing that fails open: unknown is
        not bound. Once it binds, a failure to read the news plays the chip,
        as the rule says. The refusal is raised outside every net here.
        """
        self.rule_news = None
        try:
            kind = bound_chip(
                self._overruled(final),
                held=held_by_rules(self.inputs),
                calendar=self.solve0.calendar,
                event=self.inputs.event.id,
            )
        except Exception as error:  # unknown is not bound
            print(RULE_UNCHECKED.format(reason=type(error).__name__))
            return None
        if kind is None:
            return None
        try:
            chip_plan, _ = self._chip_plan(final, kind)
            news = news_behind(
                relevant=self._turns_on(kind, final, chip_plan),
                record=self.record,
                ledger=self.ledger,
                minutes=self.minutes,
            )
        except Exception as error:  # bound, and the news unread: the rule plays it
            print(RULE_NEWS_UNREAD.format(reason=type(error).__name__))
            return self._rule_week(final, kind, refused=self.rule_refused)
        if news:
            self.rule_news = {
                "chip": kind, "status": "declined_with_news", "refused": self.rule_refused,
                "news": [item.record() for item in news], "proven": _proven(chip_plan),
            }
            return None
        if not self.rule_refused and self._may_insist():
            self.rule_refused = True
            self.held = self._rule_week(final, kind, refused=True)
            raise ToolError(self._rule_refusal(final, kind))
        print(RULE_PLAYED.format(chip=_said(kind)))
        return self._rule_week(final, kind, refused=self.rule_refused)

    def _chip_plan(self, final: Finalized, kind: str) -> tuple[Plan, int | None]:
        """The plan that plays ``kind`` this week, and its id: the finalized
        plan when it was built for it, else the pick of its solve. Raises
        when neither is."""
        if _week1(final.plan) == kind:
            return final.plan, final.plan_id
        solve = self.solve_of.get(final.plan_id)
        pick = self.choices.get(solve) if solve is not None else None
        if pick is None or _week1(pick) != kind:
            raise LookupError("no plan plays the chip")
        pid = next(
            (p for p, plan in sorted(self.registry.items()) if plan is pick and self.solve_of.get(p) == solve),
            None,
        )
        return pick, pid

    def _turns_on(self, kind: str, final: Finalized, chip_plan: Plan) -> frozenset[int]:
        """The players whose news bears on ``kind`` (:func:`chip_rule.relevant_players`)."""
        standing = list(self.inputs.squad.player_ids) if self.inputs.squad is not None else []
        path = chip_plan.path
        return relevant_players(
            kind,
            chip_plan_squad=chip_plan.squad,
            freehit_xi=(path.week1_freehit_xi or []) if path is not None else [],
            current_xi=self._eleven(standing).xi if standing else [],
            standing=standing,
            captains={self._lineup(chip_plan).captain, final.captain},
        )

    def _rule_week(self, final: Finalized, kind: str, *, refused: bool) -> ManagerDecision:
        """The decision the rule sends: the plan that plays ``kind``, played,
        with the solver's armbands, and his words kept under the rule's.

        Built with every field :meth:`_decide` sets, so a held one survives
        :func:`_abandoned` whole. If even this cannot be built, the solver's
        own week with the rule's fallback chip. Never raises."""
        try:
            chip_plan, _ = self._chip_plan(final, kind)
            lineup = self._lineup(chip_plan)
            applied, unapplied = self._split()
            return ManagerDecision(
                plan=chip_plan,
                lineup=lineup,
                captain=lineup.captain,
                vice=lineup.vice,
                chip=kind,
                chip_justification=rule_justification(kind),
                rationale=rule_rationale(kind, final.rationale),
                adjustments=applied,
                unapplied=unapplied,
                record=[dict(r) for r in self.record],
                searches=self.searches,
                source=MANAGER,
                projections=self.projections,
                registry=dict(self.registry),
                change_reason=RULE_REASON,
                replan_spent=self.replan_spent,
                board=self.board,
                solver_top=self._solver_top(),
                chip_rule={
                    "chip": kind, "status": "played", "refused": refused, "news": [],
                    "proven": _proven(chip_plan),
                },
            )
        except Exception as error:  # the solver's week, never none at all
            print(RULE_BUILD_FAILED.format(reason=type(error).__name__))
            return replace(
                _abandoned(self.solve0, None, "chip rule", self.inputs),
                searches=self.searches,
                record=[dict(r) for r in self.record],
            )

    def _rule_refusal(self, final: Finalized, kind: str) -> str:
        """What the one refusal says: the rule, why it binds, what would
        unlock a decline, and what happens if he declines again."""
        label = chip_label(kind)
        last = max((e.held.stop_event for e in self.solve0.calendar.entries
                    if e.held.chip == kind and e.held.allows(self.inputs.event.id)), default=None)
        through = f" through GW{last}" if last is not None else ""
        _, pid = self._chip_plan(final, kind)
        take = f"plan {pid}" if pid is not None else "the solver's plan"
        return (
            f"Not sent. The chip rule: the solver plays the {label} this week, and the chip"
            f" calendar has no later week worth saving it for (bar 0{through}). Declining it"
            f" takes concrete team news on {_TURNS_ON.get(kind, 'the players it turns on')}:"
            " a minutes change recorded with adjust_players, or a fresh injury, ban or doubt"
            " in the news ledger. There is none this run. Finalize"
            f" {take} with chip '{kind}'. If there is team news you have not yet recorded,"
            " record it with adjust_players and finalize in the same turn. Finalized again"
            f" without news, the rule plays the {label}."
        )

    def _eleven(self, squad: list[int]) -> Lineup:
        """The eleven ``squad`` fields this week, on the projections in force."""
        event = self.inputs.event.id
        gw_xp = {pid: p.per_gw.get(event, 0.0) for pid, p in self.projections.items()}
        return pick_lineup(squad, self.positions, gw_xp, attacking_evs(self.projections, event))

    def _rule_waives(self, final: Finalized) -> bool:
        """Whether playing ``final.chip`` is the chip rule's own outcome, which
        no earlier call is held against: the chip the plan or its solve's pick
        plays this week, bound by the rule. A free hit or a wildcard changes
        the fielded team whatever; a triple captain or a bench boost is waived
        only when the chip is all that differs from the earlier call."""
        try:
            kind = final.chip
            if kind == NO_CHIP or self._entered() != NOTHING_ENTERED or self.continuity is None:
                return False
            pick = self.choices.get(self.solve_of.get(final.plan_id, -1))
            if kind not in {_week1(final.plan), *([_week1(pick)] if pick is not None else [])}:
                return False
            if not binds(kind, held=held_by_rules(self.inputs), calendar=self.solve0.calendar,
                         event=self.inputs.event.id):
                return False
            if kind in (FREE_HIT, WILDCARD):
                return True
            call = Call(fielded(final.plan, kind), kind, final.captain, final.vice)
            return differences(self.continuity.earlier, call) - {"vice"} == {"chip"}
        except Exception as error:  # the check as it always was
            print(RULE_UNCHECKED.format(reason=type(error).__name__))
            return False

    def _entered(self) -> str:
        executed = self.inputs.executed
        return executed.chip if executed is not None else NOTHING_ENTERED

    def _overruled(self, final: Finalized) -> list[str]:
        """The chips this finalize declines: the plan's own week-1 chip, and
        the week-1 chip of the pick of the solve the plan came from — choosing
        another plan off that board declines the pick's chip as surely as
        finalizing 'none' on it. None once the owner has entered a chip: the
        week's is his."""
        if self._entered() != NOTHING_ENTERED:
            return []
        pick = self.choices.get(self.solve_of.get(final.plan_id, -1))
        chips = {_week1(final.plan), *([_week1(pick)] if pick is not None else [])}
        return sorted(chip for chip in chips if chip not in (NO_CHIP, final.chip))

    def _declined(self, final: Finalized) -> str:
        """The chip_justification this decision keeps — and, when it declines
        a chip the solver planned for this week, the check that it says why.

        A decline is argued in chip_justification, naming the chip and the
        news (the playbook's rule). Missing, it is sent back once, while there
        is room to ask again; a second miss, or one with no room left, is
        accepted and logged, because a decision that could be entered is
        never worth the week. An argument made once is carried to a later
        finalize — the re-planned plan he takes after it — that has none."""
        declined = self._overruled(final)
        if final.chip != NO_CHIP:
            text = final.chip_justification
        elif declined:
            text = final.offered_justification
        else:
            if final.offered_justification.strip():
                print(CHIP_FIELD_DROPPED)
            return ""
        if not declined:
            return text
        if not text.strip() and self.declined_why:
            text = self.declined_why
        problem = _decline_problem(text, declined, final.chip)
        if problem is None:
            self.declined_why = text
            return text
        if not self.decline_refused and self._may_insist():
            self.decline_refused = True
            raise ToolError(problem)
        print(DECLINE_UNARGUED.format(chips=", ".join(declined)))
        return "" if MARKUP.search(text) else text

    def _room_to_replan(self) -> bool:
        """Time for one window solve and a turn to read its answer in."""
        return (
            monotonic() - self.started
            < TIME_BUDGET_SECONDS - INSIST_FLOOR_SECONDS - REPLAN_TIME_LIMIT
        )

    def _replanned(self, final: Finalized, decision: ManagerDecision) -> ManagerDecision:
        """The decision, with a plan whose net and path assume the chip he
        finalized — or the correction that shows him that plan first.

        A plan off the window carries the chip it was built for this week
        (``path.week1_chip``); its net counts that chip and its later weeks
        plan around it. Finalized with another chip, both describe a week
        nobody is playing. So the window is asked once more, the week-1 chip
        pinned to his (``("none", True)`` for no chip), on the board of the
        projections in force:

        - the same opening — the same transfers, and the same fifteen fielded
          this week — is adopted at once: the instruction is unchanged and
          only the numbers behind it are now his week's;
        - a different opening is put to him under a new id, his decision held
          meanwhile, because the moves he would send are his to choose;
        - no answer, a failure, or no time to put it to him leaves his plan
          as he finalized it, marked not re-planned, and the report then
          prints neither its net nor its road.

        Once a conversation: finalized again over the same mismatch, it is
        accepted as not re-planned and the window is not asked twice. A
        decision that leaves no time for the solve is left unmarked, for the
        orchestrator's own re-plan to try.
        """
        plan, chip = final.plan, decision.chip
        consistent = (
            plan.path is None
            or self._entered() != NOTHING_ENTERED
            or plan.path.week1_chip == chip
        )
        if consistent:
            if self.replan is None:
                return decision
            adopted = "taken" if final.plan_id == self.offered else "other"
            record = {**self.replan, "status": REPLANNED, "adopted": adopted, "reason": None}
            return replace(decision, replan=record, replan_spent=True)
        if self.replan_spent:
            return self._pending(decision, "finalized again over the chip after the re-plan")
        if self.replanner is None or self.board is None or not self._room_to_replan():
            return decision

        pin = (chip, True)
        self.replan_spent = True
        self.replan = {
            "status": NOT_REPLANNED, "where": "conversation", "pin": list(pin),
            "offered": None, "adopted": None, "proven": None, "objective": None,
            "reason": None,
        }
        try:
            answer = self.replanner(self.board, pin)
        except Exception as error:  # the re-plan, not the week
            print(REPLAN_FAILED.format(reason=type(error).__name__))
            return self._pending(decision, f"the re-plan failed ({type(error).__name__})")
        if answer is None:
            return self._pending(decision, "the re-plan reached no plan")

        fresh = answer[0]
        self.replan.update(
            proven=fresh.path.proven if fresh.path is not None else None,
            objective=fresh.objective,
        )
        if same_opening(fresh, plan, chip):
            # Filed like an offer, under an id of its own in the latest solve,
            # so everything that finds the chosen plan by identity — the
            # snapshot's options, its road ahead — finds this one.
            filed = self._file(fresh)
            record = {**self.replan, "status": REPLANNED, "adopted": "same_moves", "offered": filed}
            self.replan = record
            return replace(
                decision, plan=fresh, replan=record, replan_spent=True,
                registry=dict(self.registry),
            )
        offered = self._file(fresh)
        self.offered = offered
        self.offer_plan = fresh
        self.replan["offered"] = offered
        if not self._may_insist():
            return self._pending(decision, "no time to offer the re-planned plan")
        self.held = self._pending(decision, "the conversation ended after the re-plan was offered")
        raise ToolError(self._offer(final, chip, offered, fresh))

    def _pending(self, decision: ManagerDecision, reason: str) -> ManagerDecision:
        """His decision, mismatched and not yet re-planned, handed to the
        orchestrator to re-plan around his own moves (orchestrator._replan):
        the run's re-plan is not spent, and the plan offered him, if any, rides
        along as the complete week to send if that cannot run."""
        record = {
            "status": NOT_REPLANNED, "where": "conversation", "pin": None, "offered": None,
            "adopted": None, "proven": None, "objective": None,
            **(self.replan or {}),
        }
        record.update(status=PENDING_PIN, adopted=None, reason=reason)
        return replace(
            decision,
            replan=record,
            replan_spent=False,
            replan_offer=self.offer_plan,
            registry=dict(self.registry),
        )

    def _file(self, fresh: Plan) -> int:
        """Register a re-planned plan under the next id. Solved on the board in
        force, so it belongs with the latest solve: its net compares with that
        solve's plans, and the earlier call's plan there is the one that keeps
        it."""
        pid = len(self.registry)
        self.registry[pid] = fresh
        self.solve_of[pid] = max(self.solve_of.values(), default=0)
        return pid

    def _offer(self, final: Finalized, chip: str, offered: int, fresh: Plan) -> str:
        """The re-planned plan put to him: why, its line and its eleven, and
        what each finalize from here does."""
        built = _week1(final.plan)
        was = f"the {_said(built)} this week" if built != NO_CHIP else "no chip this week"
        played = "no chip" if chip == NO_CHIP else f"the {_said(chip)}"
        now = (
            f"without the {_said(built)} this week"
            if chip == NO_CHIP
            else f"with the {_said(chip)} this week"
        )
        rough = (
            " It is rough: the solver stopped on its time limit before proving it."
            if fresh.path is not None and not fresh.path.proven
            else ""
        )
        event = self.inputs.event.id
        parts = [
            f"Not sent yet. You finalized {played} on plan {final.plan_id}, which"
            f" was built for {was}: its net and its road ahead assume a week you"
            " are not playing. The solver re-planned the window"
            f" {now}, as plan {offered}.{rough}",
            format_plans(
                [(offered, fresh)], self.inputs.players, self.clubs, self.projections, offered
            ),
            resolved_lineup(self._lineup(fresh), self.inputs.players, event, offered),
        ]
        if chip == FREE_HIT and fresh.path is not None and fresh.path.week1_freehit_squad:
            # The team the run would field with the chip, and its armbands:
            # the one function the run and the checks use, so the captain and
            # vice he names can be the ones the sheet has.
            team = fielded_lineup(
                FREE_HIT, fresh, self._lineup(fresh), self.inputs.players,
                self.projections, event, self.inputs.executed,
            )

            def called(pid: int) -> str:
                player = self.inputs.players.get(pid)
                return _safe(player.web_name) if player is not None else f"player {pid}"

            parts.append(
                "The free hit's eleven this week: "
                + ", ".join(called(pid) for pid in team.xi)
                + f"; captain {called(team.captain)}, vice {called(team.vice)}."
            )
        if self.continuity is not None and fielded(fresh, chip) != self.continuity.earlier.squad:
            parts.append(
                f"Plan {offered} changes the call made earlier this gameweek: if you"
                " take it, give change_reason in the same finalize (and"
                " change_player_id for the news behind it)."
            )
        parts.append(
            f"Finalize plan {offered} with chip '{chip}' to send it. If you finalize"
            f" plan {final.plan_id} again, your moves stand and the window is"
            " re-planned around them."
        )
        return "\n\n".join(parts)

    def _kept(self, args: dict, final: Finalized, decision: ManagerDecision) -> str | None:
        """The reason this decision changes the earlier call, if it does; or
        the correction that asks for one, with the decision kept meanwhile.

        A week the owner has entered a free hit in has nothing left to change,
        and a chip he has entered is the week's whatever is finalized."""
        if self.continuity is None:
            return None
        if self._rule_waives(final):
            return clean_reason(args.get("change_reason")) or RULE_REASON
        executed = self.inputs.executed
        chip = executed.chip if executed is not None else NOTHING_ENTERED
        if chip == FREE_HIT:
            return None
        if chip == NOTHING_ENTERED:
            chip = final.chip
        event = self.inputs.event.id
        try:
            return check_call(
                self.continuity,
                Call(fielded(final.plan, chip), chip, final.captain, final.vice),
                plan_id=final.plan_id,
                registry=self.registry,
                solve_of=self.solve_of,
                xi=decision.lineup.xi,
                gw_xp={pid: p.per_gw.get(event, 0.0) for pid, p in self.projections.items()},
                record=self.record,
                reason=args.get("change_reason"),
                player_id=args.get("change_player_id"),
            )
        except ToolError:
            if self._may_insist():
                self.refusals += 1
                self.held = decision
                raise
            print(CHANGE_ACCEPTED.format(refusals=self.refusals))
        except Exception as error:  # a bug in the check is not worth his week
            print(CHANGE_UNCHECKED.format(reason=type(error).__name__))
        return clean_reason(args.get("change_reason"))

    def _may_insist(self) -> bool:
        """Is there room to send a legal decision back and still get another?"""
        return (
            self.refusals < MAX_CONTINUITY_REFUSALS
            and self.turn < MAX_TURNS
            and monotonic() - self.started < TIME_BUDGET_SECONDS - INSIST_FLOOR_SECONDS
        )

    def _split(self) -> tuple[list[dict], list[dict]]:
        """His record, cut into what took effect and what did not.

        An adjustment does nothing on its own — it is spent by the next
        ``resolve`` — so the only ones the decision is costed on are the ones
        the *last* re-solve was run on. Everything else is a note: minutes he
        wrote down after that re-solve, minutes a failed re-solve never
        reached, minutes he superseded before one, and every minute at all if
        he finalized without ever asking the solver again.

        An entry counts as applied when the re-solve was run with that player
        at that number. Both halves keep the order he made them in, and
        together they are the whole record.
        """
        applied: list[dict] = []
        unapplied: list[dict] = []
        for record in self.record:
            spent = self.spent.get(record["player_id"])
            side = applied if spent == record["expected_minutes"] else unapplied
            # The halves keep the three keys the decision record and the
            # report have always read; the news fields ride on ``record``.
            side.append(_brief(record))
        return applied, unapplied

    def _solver_top(self) -> Plan | None:
        last = max(self.choices)
        return self.choices[last] if last else None

    def _lineup(self, plan: Plan) -> Lineup:
        """The eleven ``plan`` fields next gameweek, on the projections in force.

        The armband is chosen on the same ceiling — goals and assists — the
        solver uses, read off the projections now in force so a re-solve on the
        manager's own minutes moves the captain the same way it moves the team.
        """
        event = self.inputs.event.id
        gw_xp = {
            pid: projection.per_gw.get(event, 0.0)
            for pid, projection in self.projections.items()
        }
        return pick_lineup(
            plan.squad, self.positions, gw_xp, attacking_evs(self.projections, event)
        )

    def _count(self, response: Any) -> None:
        """Note the searches in one turn. The server ran them and billed them;
        counting the results rather than the requests counts the ones that came
        back, which is what the report means by a search."""
        for block in getattr(response, "content", None) or []:
            if getattr(block, "type", None) == "web_search_tool_result":
                self.searches += 1
        self._observe(response)

    def _observe(self, response: Any) -> None:
        """Put one response's search errors in the journal, a line each.

        Codes and counts and nothing else: see :mod:`.search_health` for what
        is never printed. Whatever goes wrong in here stays here, because an
        exception would reach :func:`run_manager` and cost the whole decision.
        """
        try:
            health = examine(response, MAX_SEARCHES)
            for line in health.lines:
                print(line)
            if health.spent:
                self.spent_caps.append(health.fresh_next)
            self.transient = self.transient or health.transient
            # Last: the two lines above are what he is told, and this is a count.
            note_search_lines(health.lines)
        except Exception as error:  # a log line is not worth the week
            print(f"search note: tally skipped: {type(error).__name__}")

    def _annotate(self, results: list[dict]) -> None:
        """Tell him what became of this turn's searches, if it needs saying.

        Inside the last result's content and never as a block of its own: while
        a search is pending, a message with anything but tool results in it is
        a request the API refuses.
        """
        if not (self.spent_caps or self.transient):
            return
        if self.turn >= MAX_TURNS - 1:
            return
        if monotonic() - self.started > NOTES_UNTIL_SECONDS:
            return
        notes = []
        if self.spent_caps and "spent" not in self.noted:
            self.noted.add("spent")
            notes.append(
                SPENT_NOTE + (FRESH_NOTE if all(self.spent_caps) else NOT_FRESH_NOTE)
            )
        if self.transient and "transient" not in self.noted:
            self.noted.add("transient")
            notes.append(RETRY_NOTE)
        if notes:
            last = results[-1]
            results[-1] = {**last, "content": "\n\n".join([last["content"], *notes])}

    def _note_container(self, response: Any) -> None:
        """Keep the container his searches ran in, if this turn opened one.

        The web search tool filters its own results by running code on the
        server, so a turn that searches is a turn that used a code-execution
        container: its content carries ``server_tool_use`` and
        ``code_execution_tool_result`` blocks, and the message carries the id of
        the container that produced them. :meth:`_append` puts those blocks back
        into the conversation, as it must — a turn is replayed whole or not at
        all — and from then on every request is replaying work that belongs to a
        container. The API will not take one without being told which:

            container_id is required when there are pending tool uses
            generated by code execution with tools

        Which is a 400 in a third of a second, and it is what the live manager
        hit on the second request of every conversation he ever had.

        The latest id wins, and a turn that opened no container leaves the last
        one standing: a conversation only ever has the one, and forgetting it
        because he happened not to search this turn would break the turn after.
        """
        container = getattr(response, "container", None)
        identifier = getattr(container, "id", None)
        if isinstance(identifier, str) and identifier:
            self.container = identifier

    def _append(self, response: Any) -> None:
        """Put his turn into the record, unless he said nothing at all: an empty
        content block is a message the API will not accept back."""
        content = getattr(response, "content", None)
        if content:
            self.messages.append({"role": "assistant", "content": content})


def _rolling(message: dict) -> dict:
    """``message`` with the moving cache marker on its last block.

    A copy, always: the marker belongs to one request and the next one puts it
    somewhere else, so writing it into the conversation would leave a trail of
    breakpoints behind and edit requests that have already gone.

    The last block of an assistant turn is the SDK's own object rather than a
    dict of ours, and that is the one case this leaves alone — a resumed pause
    is the only request that ends on one, it is a request in the middle of a
    turn, and rewriting somebody else's model to save a cache read is not a
    trade worth making. Marking the briefing block twice is not a case at all:
    it already carries the marker, and setting it again sets the same value.
    """
    content = message.get("content")
    if not isinstance(content, list) or not content:
        return message
    last = content[-1]
    if not isinstance(last, dict):
        return message
    marked = list(content)
    marked[-1] = {**last, "cache_control": {"type": "ephemeral"}}
    return {**message, "content": marked}


def _text(body: str) -> dict:
    """A plain text block: what this loop writes instead of a bare string."""
    return {"type": "text", "text": body}


def _cached(text: str) -> dict:
    """A text block the server is asked to cache the prefix up to.

    Caching is a prefix match, so the two blocks this marks — the system
    prompt and the briefing, in that order — are exactly the part of the
    request that cannot change once the conversation has started. The third
    breakpoint, on the growing end of the conversation, is placed per request
    by :func:`_rolling` and never written into the conversation itself.
    """
    return {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}


def _result(tool_use_id: str, content: str, failed: bool = False) -> dict:
    """One tool result. ``is_error`` is present only when it is true, which is
    how the API reads it and how a reader of the log reads it too."""
    result = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if failed:
        result["is_error"] = True
    return result


def _brief(record: dict) -> dict:
    """The three keys of a record that the decision's halves keep."""
    return {
        "player_id": record["player_id"],
        "expected_minutes": record["expected_minutes"],
        "reason": record["reason"],
    }


def _minutes(records: list[dict]) -> str:
    """``id 7 at 0 minutes; id 4 at 60 minutes`` — what this call just set."""
    return "; ".join(
        f"id {record['player_id']} at {record['expected_minutes']:.0f} minutes"
        for record in records
    )


def _in_force(adjustments: dict[int, float]) -> str:
    """Every adjustment made so far, in id order. Callers check first that there
    is at least one: "in force: nothing" is a sentence about nothing."""
    return "; ".join(
        f"id {pid} at {minutes:.0f} minutes"
        for pid, minutes in sorted(adjustments.items())
    )


def _resolved(adjustments: dict[int, float]) -> str:
    """What the re-solve was run on.

    A re-solve with nothing adjusted returns the plans the briefing already
    showed, under new ids — legal, occasionally sensible, and baffling unless
    the result says plainly that nothing was changed.
    """
    if not adjustments:
        return (
            "Re-solved with no adjustments in force, so the plans below are"
            " costed on the same projections as the briefing's."
        )
    return (
        f"Re-solved with your adjustments in force: {_in_force(adjustments)}."
        " The plans below are costed on the adjusted projections."
    )


def _earlier(first: int) -> str:
    """How to name the plans that were on the board before this re-solve."""
    if first == 1:
        return "Plan 0 is"
    return f"Plans numbered 0-{first - 1} are"


def _week1(plan: Plan) -> str:
    """The chip a plan plays this week: its path's, none without a path."""
    return plan.path.week1_chip if plan.path is not None else NO_CHIP


def _said(chip: str) -> str:
    return chip.replace("_", " ")


RULE_HEADING = "WHAT THE RULE DID"
HIS_HEADING = "WHAT I WROTE BEFORE THE RULE"


def rule_justification(kind: str) -> str:
    """The chip line's argument when the rule plays the chip."""
    return (
        f"The chip rule plays it: the chip calendar has no later week worth saving the"
        f" {chip_label(kind)} for, and there was no team news against it."
    )


def rule_rationale(kind: str, his: str) -> str:
    """The rationale of the rule's week: what the rule did first — the
    paragraph the phone opens on — and his own words after it, kept, under a
    heading that says they argued for a week that is not being sent."""
    label = chip_label(kind)
    paragraph = (
        f"The chip rule plays the {label} this week. I would have held the {label} back,"
        " but I had no team news against it — no minutes changed and no injury, ban or"
        " doubt on the players it turns on — and the chip calendar has no later week"
        " worth saving it for."
    )
    text = f"{RULE_HEADING}\n{paragraph}"
    if his.strip():
        text += f"\n\n{HIS_HEADING}\n{his.strip()}"
    return text


def same_opening(fresh: Plan, plan: Plan, chip: str) -> bool:
    """Whether ``fresh`` sends exactly what ``plan`` sends with ``chip``
    played: the same transfers, and the same fifteen fielded this week — a
    free hit's temporary team included, which the transfers alone never
    show."""
    return (
        set(fresh.transfers_in) == set(plan.transfers_in)
        and set(fresh.transfers_out) == set(plan.transfers_out)
        and fielded(fresh, chip) == fielded(plan, chip)
    )


def _decline_problem(text: str, declined: list[str], chip: str) -> str | None:
    """What is wrong with the argument for declining ``declined``, or None.

    The same crude tests the argument for playing a chip gets: long enough to
    be one, plain prose, and about the chip — here each chip declined, by any
    of its names."""
    named = all(names_chip(text, kind) for kind in declined)
    if (
        not MARKUP.search(text)
        and len(text.strip()) >= MIN_JUSTIFICATION
        and named
    ):
        return None
    chips = " and the ".join(_said(kind) for kind in declined)
    keep = declined[0]
    return (
        f"The solver planned the {chips} for this week, and declining it takes"
        " team news: say in chip_justification which chip you decline and the"
        " news that makes its week a dud, in plain prose"
        f" ({MIN_JUSTIFICATION} characters at least). Or finalize the plan with"
        f" chip '{keep}'."
    )
