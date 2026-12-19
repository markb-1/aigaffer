"""``python -m aigaffer`` — the one way to run the bot.

``auto`` is what the schedule calls: it looks at the deadline, works out
which report the hour calls for and runs it, or says nothing and exits
cleanly, which is what it does most of the time. ``early``, ``scout``,
``deadline`` and ``reminder`` run a report by name for someone at a keyboard, and
unlike ``auto`` they explain themselves when they decide not to.

A gameweek gets one of each report. The store is what remembers that, so an
hourly schedule inside a late-open window does not send the same thing twice;
``--force`` is how a person overrules it — the store's memory, and the waiting
a run does for a manager who did not decide (:mod:`aigaffer.orchestrator`).
``--dry-run`` prints the report and writes nothing anywhere, which is what
makes it safe against the live API.

``backtest`` is the odd one out: it grades the model against a gameweek that
has already been played instead of advising on one to come, so it wants no
team, no store and no schedule — only a gameweek and the API.
``backtest --strength`` grades the team-strength fit instead, on every match
of the last vendored season and this one, across the grid of decay and
anchor settings (:func:`aigaffer.backtest.strength_eval`): a minute or two,
the API asked twice.

``review`` looks back on a finished gameweek (:mod:`aigaffer.review`); ``auto``
runs it on its own once a week is final.

``replay`` is the other look back, and the slowest command here: it plays
real managers' squads through each way of valuing the bench and the free
transfers over a finished range of gameweeks (:mod:`aigaffer.replay`), and
prints the gate that says whether a candidate ships. Like ``backtest`` it
wants only the API — and the team id, if set, to replay this squad too. Its
rows name other managers, so they go to the git-ignored ``state/replay/``
and never to stdout.

``inbox`` is the VM's other timer, once a minute: it reads what the owner has
texted the bot and answers (:mod:`aigaffer.inbox`). It wants no schedule and no
report; it does want the team and the store, because "Transfers made" is
written down. ``inbox --simulate TEXT`` routes one made-up text instead and
prints what would happen, reading and sending nothing; ``--ask`` lets it ask
the gaffer, with a cap and a thread of its own, in memory.

Failure is loud here and nowhere else. A run on a schedule has no one
watching it, so a run that dies says so on stdout for the log, always. The
phone hears about it — when there is one configured and this was not a dry
run — only when the failure cost something: a person at the keyboard asked
for a run and did not get it, a scheduled tick owed a report and could not
send it, or the primary has been unable to read FPL for hours. A tick that
owed nothing and met a bad minute at FPL has lost nothing, and a phone that
buzzes for those is a phone that gets ignored on the week it matters
(:func:`_schedule_alert`, :func:`_run_alert`). What it says is plain words,
never the exception's own: ``httpx`` names the URL it was calling in every
message it raises, and for the Telegram leg of a run that URL has the bot
token in it.
"""

import argparse
import json
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import NamedTuple

import httpx

from aigaffer.ask import make_ask, make_simulated_ask
from aigaffer.backtest import (
    backtest_gw,
    finished_gameweeks,
    render_strength,
    season_of,
    strength_eval,
)
from aigaffer.chip_forecast import chip_forecast
from aigaffer.config import REMINDER_ANCHOR_HOURS, SCOUT_HORIZON_HOURS, Config
from aigaffer.detailed.snapshot import SNAPSHOT_DIR
from aigaffer.data.fpl_api import BASE_URL, FplClient
from aigaffer.data.models import Bootstrap, Event
from aigaffer.inbox import inbox_dir, run_inbox, simulate
from aigaffer.message_log import MessageLog
from aigaffer.model.strength import live_results, load_results
from aigaffer.orchestrator import (
    DEADLINE_MODE,
    EARLY_MODE,
    REMINDER_MODE,
    SCOUT_MODE,
    PipelineError,
    decide_mode,
    last_kickoff,
    run_pipeline,
    scout_release,
)
from aigaffer.peer import checkout_behind, claim_run, peer_has_run, peer_running, release_run
from aigaffer.recording import transfers_made
from aigaffer.replay import (
    BASELINE,
    DEEP_PAGES,
    POLICIES,
    TOP_PAGES,
    gate,
    render_summary,
    replay,
)
from aigaffer.report.telegram import CLEAR_KEYBOARD, send_report
from aigaffer.review import REVIEW_MODE, ReviewUnavailable, review_target, review_tick, run_review
from aigaffer.scorecard import BOOK_IN_REPO, scorecard_tick
from aigaffer.statesync import STATE_LOCK, GitStateSync
from aigaffer.store import DB_NAME, EXECUTED_DIR, Store
from aigaffer.weekplan import week_plan
from aigaffer.whatif_handler import chip_whatif
from aigaffer.whatif_log import LOG_FILE, WhatIfLog

AUTO = "auto"
BACKTEST = "backtest"
INBOX = "inbox"
REVIEW = "review"
REPLAY = "replay"
COMMANDS = (AUTO, "early", "scout", "deadline", "reminder", BACKTEST, INBOX, REVIEW, REPLAY)

NEEDS_MANAGER = "aigaffer: the review needs the manager (ANTHROPIC_API_KEY, AIGAFFER_MANAGER not 0)"
SCHEDULE_STAGE = "reading the schedule"
BACKTEST_STAGE = "the backtest"
REPLAY_STAGE = "the replay"

# Where the replay's rows go, under the state directory: git-ignored, because
# every row names a real manager's entry.
REPLAY_DIR = "replay"

# The manager switch, and what a run says when it was thrown on and there is
# nothing to reach the manager with. The name is Config's; it is read here too
# because only the command line knows what was asked for, as against what the
# configuration could deliver.
MANAGER_ENV = "AIGAFFER_MANAGER"
MANAGER_OFF = "0"
NO_MANAGER = (
    "the manager was asked for but ANTHROPIC_API_KEY is not set —"
    " running the solver alone"
)


class _OneBootstrap:
    """The client, asking the API for the bootstrap once per tick.

    The schedule's question and the review's both start from it, and the
    review must not cost the hour a second copy of the game. The report
    gets the client itself: its run fetches a bootstrap of its own, fresh,
    as it always has.
    """

    def __init__(self, client: FplClient) -> None:
        self._client = client
        self._bootstrap: Bootstrap | None = None

    def bootstrap(self) -> Bootstrap:
        if self._bootstrap is None:
            self._bootstrap = self._client.bootstrap()
        return self._bootstrap

    @property
    def fetched(self) -> Bootstrap | None:
        """The bootstrap if this tick has read it, without asking again."""
        return self._bootstrap

    def __getattr__(self, name: str):
        return getattr(self._client, name)


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the process exit code."""
    args = _parse_args(argv)
    client = FplClient()
    if args.command == BACKTEST:
        try:
            if args.strength:
                return _strength(client)
            return _backtest(client, args.gw)
        except httpx.HTTPError as error:
            return _failed(error, stage=BACKTEST_STAGE)
    if args.command == INBOX:
        if args.simulate is not None:
            return _simulate(args.simulate, args.ask)
        return _inbox(client)
    if args.command == REVIEW:
        return _review(args, client)
    if args.command == REPLAY:
        return _replay(args, client)

    cfg = Config.from_env()
    _manager_notice(cfg)
    store = Store(cfg.state_dir / DB_NAME)
    alert_to = None if args.dry_run else cfg

    ticking = _OneBootstrap(client)
    try:
        mode, event_id = _mode(args, ticking, store)
    except httpx.HTTPError as error:
        return _failed(
            error,
            stage=SCHEDULE_STAGE,
            alert_to=alert_to,
            message=lambda: _schedule_alert(args, cfg, store, ticking, error),
        )
    if args.command == AUTO and not args.dry_run:
        # The schedule answered, so any run of failed reads is over.
        (cfg.state_dir / MISSES).unlink(missing_ok=True)

    # The schedulers' claim on a run in progress (aigaffer.peer): only a
    # scheduled tick with a report to run takes part — a forced, dry or named
    # run is a person at the keyboard, who gets what they asked for. The
    # backup stands down before paying for anything when the primary is mid
    # run, or has just recorded this very report; the primary claims the run
    # and releases it however the run ends. Each step fails open.
    repo = cfg.state_dir.parent
    claim = None
    role = _scheduler_role() if (
        args.command == AUTO and not args.force and not args.dry_run and mode is not None
    ) else None
    if role == BACKUP:
        if peer_running(repo, event_id, datetime.now(UTC)) is not None:
            return 0
        if peer_has_run(repo, event_id, mode):
            print(f"aigaffer: the peer scheduler has recorded GW{event_id} {mode} — standing down")
            return 0
    elif role == PRIMARY:
        claim = claim_run(repo, event_id, mode, os.environ[TICK_LABEL], datetime.now(UTC))
    try:
        return _run(args, cfg, client, ticking, store, mode, event_id, alert_to)
    finally:
        if claim is not None:
            release_run(repo, claim)


def _run(args, cfg, client, ticking, store, mode, event_id, alert_to) -> int:
    """The tick, once the schedulers have had their say: the review on the
    quiet ticks, then the report."""
    # The week just finished, looked back on (aigaffer.review) — on the ticks
    # with time to spare: one that stands down, or the early scout's, which
    # then reads the lessons. A scout, deadline or reminder tick keeps its hour
    # for its report; every window has quiet ticks after it. Never on a dry
    # run, which writes nothing anywhere, and never fatal.
    if args.command == AUTO and not args.dry_run and mode in (None, EARLY_MODE):
        review_tick(
            cfg,
            ticking,
            store,
            overtaken=None if args.force else partial(peer_has_run, cfg.state_dir.parent),
        )
    if mode is None:
        # How the advice has done (aigaffer.scorecard), and only here, with no
        # report to hold up: it asks the API for a week at a time.
        if args.command == AUTO and not args.dry_run:
            scorecard_tick(
                cfg,
                ticking,
                store,
                behind=None
                if args.force
                else partial(checkout_behind, cfg.state_dir.parent, BOOK_IN_REPO),
            )
        return 0

    # The schedule's ticks ask the other scheduler before the phone: the
    # store in hand said nothing had run, but a manager run is minutes long
    # and the peer may have pushed this very report meanwhile. A named mode
    # or a forced run is a person at the keyboard, who gets what they asked
    # for. The repository is the state directory's parent — where the diary
    # and the homepage verdict live too — which with the default state
    # directory is the working directory both runners start in.
    overtaken = None
    if args.command == AUTO and not args.force:
        overtaken = partial(peer_has_run, cfg.state_dir.parent)

    try:
        report = run_pipeline(
            cfg,
            client,
            store,
            mode,
            send=not args.dry_run,
            save=not args.dry_run,
            force=args.force,
            overtaken=overtaken,
        )
    except (PipelineError, httpx.HTTPError) as error:
        return _failed(
            error,
            stage=f"the {mode} run",
            alert_to=alert_to,
            message=lambda: _run_alert(args, cfg, ticking, error, event_id, mode),
        )

    if args.dry_run:
        print(report)
    return 0


# Which scheduler this tick is, read off the environment each one already has.
# The primary's ticks carry a label (scripts/run-tick.sh exports the box's
# .env, which sets it); GitHub sets GITHUB_ACTIONS on every job, which makes it
# the backup whatever else is set. A person's shell is neither.
TICK_LABEL = "AIGAFFER_TICK_LABEL"
PRIMARY = "primary"
BACKUP = "backup"


def _scheduler_role() -> str | None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return BACKUP
    if os.environ.get(TICK_LABEL):
        return PRIMARY
    return None


def _manager_notice(cfg: Config) -> None:
    """Say so when the manager was asked for and cannot run.

    ``AIGAFFER_MANAGER`` is an opt-out, so a run that sets it to anything but
    ``0`` has asked for the manager, and :class:`Config` turns him off anyway
    when there is no key to reach him with. That combination is what a missing
    repository secret looks like from the outside, and without a line here it
    looks like nothing at all: the report comes out, a little worse, and says
    nothing about what it did not do.

    Not an alert. The run is going to succeed, and a phone that buzzes for a
    successful run is a phone that gets ignored on the week it matters.
    """
    asked = os.environ.get(MANAGER_ENV)
    if asked is not None and asked != MANAGER_OFF and not cfg.manager_enabled:
        print(f"aigaffer: {NO_MANAGER}")


def _failed(
    error: Exception,
    stage: str,
    alert_to: Config | None = None,
    message: Callable[[], str | None] | None = None,
) -> int:
    """Report a run that did not happen, and return its exit code.

    A :class:`PipelineError` is ours: it was raised about our own data, in
    words written to be read, so it is printed as it stands. Anything from
    ``httpx`` is not — its message carries the URL, and a bot token with it —
    so only the class name gets out, which says as much as a log needs.

    The phone is ``alert_to``'s, and ``message`` says what to tell it, or
    None for nothing: it is asked only when there is a phone to tell, since
    deciding can mean asking the peer's store. What it decides is recorded
    (:attr:`Alert.sent`) only once the text has gone, so a send that fails
    leaves the next tick to try. Deciding must not take the run down either:
    if it raises, the log gets the class name and the phone a plain line
    that says the run failed — a duplicate is better than a silence.
    """
    detail = str(error) if isinstance(error, PipelineError) else type(error).__name__
    print(f"aigaffer: {stage} failed: {detail}")
    if (
        alert_to is not None
        and alert_to.telegram_token
        and alert_to.telegram_chat_id
        and message is not None
    ):
        try:
            alert = message()
        except Exception as deciding:  # anything at all: the phone still hears
            print(f"aigaffer: deciding what to tell the phone failed: {type(deciding).__name__}")
            alert = Alert(UNSURE_ALERT.format(now=f"{datetime.now(UTC):%H:%M}"))
        if alert is None:
            print(NOT_TOLD)
        elif _alert(alert_to, alert.text):
            alert.sent()
    return 1


def _nothing() -> None:
    pass


class Alert(NamedTuple):
    """A text for the phone, and what to note once it has gone."""

    text: str
    sent: Callable[[], None] = _nothing


# What the log says when a failure stays off the phone.
NOT_TOLD = "aigaffer: the phone is not told: no report was due, or it has been told already"

# The plain words. A report that was due and did not go; a run a person asked
# for that did not finish; and FPL unreadable for hours with nothing known due.
DUE_ALERT = "{cause} at {now} UTC; the GW{gw} {report} is due and I'll try again next hour."
FINAL_ALERT = (
    "{cause} at {now} UTC; the GW{gw} {report} hasn't gone yet and the deadline is at"
    " {deadline} UTC."
)
ASKED_ALERT = "{cause} at {now} UTC, so the {run} you asked for did not finish."
UNSURE_ALERT = (
    "A run failed at {now} UTC and I couldn't tell whether a report was due;"
    " I'll try again next hour."
)
STUCK_ALERT = (
    "Couldn't reach FPL's website since {since} UTC; nothing is due yet that I know of,"
    " and I'll keep trying every hour."
)
FPL_HOST = httpx.URL(BASE_URL).host
REPORT_NAMES = {
    EARLY_MODE: "early look",
    SCOUT_MODE: "scout report",
    DEADLINE_MODE: "deadline report",
    REMINDER_MODE: "reminder",
}

# The primary's run of failed schedule reads (:func:`_missed`): in the state
# directory, and git-ignored, because it is one scheduler's trouble and the
# other's rebase conflict if it were committed.
MISSES = "schedule-misses.json"
# How long FPL may stay unreadable, with nothing known to be due, before the
# primary says so: four hourly ticks in a row. Long past a bad minute, and
# short of any window: the scout's opens sixty hours out and runs for days.
MISS_ALERT_HOURS = 3.0
# A failed read this long after the last one is the start of a new run of
# them: the reads between worked, or the box was off.
MISS_GAP_HOURS = 2.0

# The due reports this scheduler has told the phone about (:func:`_due_report_alert`):
# beside the count and git-ignored for the same reason.
TOLD = "alerts-told.json"
# The final hours before a deadline, in which a report still unsent gets one
# more text: the reminder's window, the last the report can be made up in.
FINAL_HOURS = REMINDER_ANCHOR_HOURS
# Weeks of told reports kept, counting back from the newest.
TOLD_WEEKS = 2


# GitHub's name for a run somebody started with the workflow's button.
EVENT_NAME = "GITHUB_EVENT_NAME"
DISPATCH = "workflow_dispatch"


def _scheduled(args: argparse.Namespace) -> bool:
    """Is this tick the schedule's, rather than a person's? A person names a
    mode, forces, or presses the workflow's button — even for ``auto``."""
    return (
        args.command == AUTO
        and not args.force
        and os.environ.get(EVENT_NAME) != DISPATCH
    )


def _schedule_alert(
    args: argparse.Namespace,
    cfg: Config,
    store: Store,
    ticking: "_OneBootstrap",
    error: Exception,
) -> Alert | None:
    """What the phone hears about a schedule that could not be read.

    A person who asked for a run hears that it did not finish. A scheduled
    tick cannot ask FPL what is due, so it asks the last schedule it knows
    (:func:`_due`): when that says a report is owed this tick, and the peer
    has not sent it, the phone is told. When it says nothing is owed, or
    there is no schedule to ask, the tick has lost nothing and the phone is
    not told — unless this is the primary and FPL has now failed every tick
    for :data:`MISS_ALERT_HOURS`, once (:func:`_missed`). Without that an
    outage that began before the week's first report would be silent all
    the way to the deadline, since no snapshot of the week would exist to
    say the deadline was coming. The backup keeps no count: its checkout is
    new every run, and the primary's count is the one that persists.
    """
    now = datetime.now(UTC)
    if not _scheduled(args):
        return Alert(
            ASKED_ALERT.format(cause=_cause(error), now=f"{now:%H:%M}", run=f"{args.command} run")
        )
    role = _scheduler_role()
    since = _missed(cfg.state_dir, now) if role == PRIMARY else None
    due = _due(store, ticking, cfg.state_dir, now)
    if due is not None:
        gw, mode, deadline = due
        return _due_report_alert(cfg, role, error, now, gw, mode, deadline)
    if since is not None:
        return Alert(
            STUCK_ALERT.format(since=f"{since:%H:%M}"), partial(_missed_told, cfg.state_dir)
        )
    return None


def _run_alert(
    args: argparse.Namespace,
    cfg: Config,
    ticking: "_OneBootstrap",
    error: Exception,
    event_id: int | None,
    mode: str,
) -> Alert | None:
    """What the phone hears about a report run that failed.

    A scheduled tick only runs a report that is due, so its failure is
    worth telling — except on the backup when the primary has recorded the
    report meanwhile, which means the phone has it already, and except when
    this scheduler has told the phone about this report already
    (:func:`_due_report_alert`).
    """
    now = datetime.now(UTC)
    if not _scheduled(args):
        run = f"{mode} run" if event_id is None else f"GW{event_id} {mode} run"
        return Alert(ASKED_ALERT.format(cause=_cause(error), now=f"{now:%H:%M}", run=run))
    bootstrap = ticking.fetched
    event = bootstrap.next_event() if bootstrap is not None else None
    deadline = event.deadline_time if event is not None and event.id == event_id else None
    return _due_report_alert(cfg, _scheduler_role(), error, now, event_id, mode, deadline)


def _final(deadline: datetime | None, now: datetime) -> bool:
    """Is ``now`` inside the final hours before ``deadline``?"""
    return deadline is not None and deadline - now <= timedelta(hours=FINAL_HOURS)


def _due_report_alert(
    cfg: Config,
    role: str | None,
    error: Exception,
    now: datetime,
    gw: int | None,
    mode: str,
    deadline: datetime | None,
) -> Alert | None:
    """The alert for a due report that did not go, or None when this
    scheduler has told the phone about it already.

    A failure that lasts is a failure every tick, and the phone needs to
    hear about the report, not the tick: so each scheduler texts once about
    each due report (gameweek and mode), and once more if it is still unsent
    inside the final :data:`FINAL_HOURS` — at most two texts a report. The
    record is a git-ignored file in the state directory, kept for the
    newest :data:`TOLD_WEEKS` gameweeks and written only once the text has
    gone (:func:`_record_told`); one that will not read is an empty record,
    and one that will not write still lets the text go, since a duplicate
    is better than a silence.

    The backup cannot keep a record: its checkout is new every run and only
    the committed state survives it. So it goes by the clock alone and texts
    only on the one hourly tick that lands in the first hour of the final
    hours — once a report, and the text that matters most if the primary
    is down. A tick GitHub drops there is a text the backup does not send.
    The clock is asked before the peer's store, which costs a fetch.
    """
    text = partial(_due_alert, error, now, gw, mode, deadline)
    if role == BACKUP:
        first_final_hour = _final(deadline, now) and deadline - now > timedelta(
            hours=FINAL_HOURS - 1
        )
        if not first_final_hour or peer_has_run(cfg.state_dir.parent, gw, mode):
            return None
        return Alert(text())
    key = f"{gw}:{mode}:final" if _final(deadline, now) else f"{gw}:{mode}"
    if key in _told(cfg.state_dir):
        return None
    return Alert(text(), partial(_record_told, cfg.state_dir, key))


def _told(state_dir: Path) -> list[str]:
    """The due reports this scheduler has told the phone about, as
    ``gw:mode`` and ``gw:mode:final``; none when the record will not read."""
    try:
        return [str(item) for item in json.loads((state_dir / TOLD).read_text())]
    except (OSError, ValueError, TypeError):
        return []


def _record_told(state_dir: Path, key: str) -> None:
    """Note that ``key``'s text has gone, keeping the newest weeks only."""
    told = [*_told(state_dir), key]
    weeks = {item: item.split(":")[0] for item in told}
    kept = sorted({int(week) for week in weeks.values() if week.isdigit()})[-TOLD_WEEKS:]
    told = [item for item, week in weeks.items() if week.isdigit() and int(week) in kept]
    try:
        (state_dir / TOLD).write_text(json.dumps(told))
    except OSError:
        pass


def _due_alert(
    error: Exception, now: datetime, gw: int | None, mode: str, deadline: datetime | None
) -> str:
    """The due report's alert: try again next hour, or, inside the final
    hours, that it has not gone and when the deadline is."""
    fields = {
        "cause": _cause(error),
        "now": f"{now:%H:%M}",
        "gw": gw,
        "report": REPORT_NAMES.get(mode, mode),
    }
    if _final(deadline, now):
        return FINAL_ALERT.format(**fields, deadline=f"{deadline.astimezone(UTC):%H:%M}")
    return DUE_ALERT.format(**fields)


def _cause(error: Exception) -> str:
    """What went wrong, in words: ours as written, FPL's or another
    service's by who it was, and never the exception's own message."""
    if isinstance(error, PipelineError):
        return f"The run stopped ({error})"
    try:
        host = error.request.url.host  # type: ignore[attr-defined]
    except (AttributeError, RuntimeError):  # httpx raises when no request is set
        host = ""
    if host == FPL_HOST:
        return "Couldn't reach FPL's website"
    return "Couldn't reach a service the run needs"


def _due(
    store: Store, ticking: "_OneBootstrap", state_dir: Path, now: datetime
) -> tuple[int, str, datetime] | None:
    """The report this tick owes, by the best schedule known without FPL:
    the gameweek, the mode and its deadline, or None for nothing owed.

    The best schedule is this tick's bootstrap when it got that far (a later
    request failed), else the newest committed snapshot's deadline
    (:func:`_known_deadline`). The clock alone names the mode, as
    :func:`aigaffer.orchestrator.decide_mode` does with no round end: so no
    early look, which needs the fixtures and has days to spare, and no
    scout hold, which needs them too and cannot apply once a snapshot of the
    week exists — the early look that wrote it ran after the round ended.
    The reminder's hour owes the deadline report while that has not run, as
    :func:`_mode` decides; a report the store has is owed by nobody.
    """
    bootstrap = ticking.fetched
    if bootstrap is not None:
        event = bootstrap.next_event()
        known = (event.id, event.deadline_time) if event is not None else None
    else:
        known = _known_deadline(state_dir, now)
    if known is None:
        return None
    gw, deadline = known
    mode = decide_mode(now, deadline)
    if mode is None:
        return None
    if mode == REMINDER_MODE and not store.has_run(gw, DEADLINE_MODE):
        mode = DEADLINE_MODE
    if store.has_run(gw, mode):
        return None
    return gw, mode, deadline


def _known_deadline(state_dir: Path, now: datetime) -> tuple[int, datetime] | None:
    """The newest gameweek's deadline as its snapshots recorded it, if it is
    still ahead: committed, so both schedulers read the same one. None when
    there is no snapshot, the newest week's deadline has passed, or the file
    will not read — no schedule to ask, which is no report known due."""
    weeks: dict[int, Path] = {}
    for path in (state_dir / SNAPSHOT_DIR).glob("gw*-*.json"):
        number = path.name[2:].split("-", 1)[0]
        if number.isdigit():
            weeks.setdefault(int(number), path)
    if not weeks:
        return None
    gw = max(weeks)
    try:
        deadline = datetime.fromisoformat(json.loads(weeks[gw].read_text())["deadline_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)
    return (gw, deadline) if deadline > now else None


def _missed(state_dir: Path, now: datetime) -> datetime | None:
    """Note one more failed schedule read; return when the run of them began
    if it is old enough to tell the phone and the phone has not been told.

    The record is ``since`` (the run's first failure), ``last`` (its latest)
    and ``told``, which only :func:`_missed_told` sets, once the text has
    gone. A failure more than :data:`MISS_GAP_HOURS` after the last starts a
    new run; a record that will not read starts one too, and a time stored
    without a zone is UTC. A record that cannot be written loses the count,
    and with it only this alert.
    """
    record = _misses(state_dir)
    if record is None:
        since, last, told = now, now, False
    else:
        since, last, told = record
    if now - last > timedelta(hours=MISS_GAP_HOURS):
        since, told = now, False
    _write_misses(state_dir, since, now, told)
    return since if not told and now - since >= timedelta(hours=MISS_ALERT_HOURS) else None


def _missed_told(state_dir: Path) -> None:
    """Note that the phone has heard about this run of failed reads."""
    record = _misses(state_dir)
    if record is not None:
        since, last, _ = record
        _write_misses(state_dir, since, last, True)


def _misses(state_dir: Path) -> tuple[datetime, datetime, bool] | None:
    try:
        record = json.loads((state_dir / MISSES).read_text())
        return _aware(record["since"]), _aware(record["last"]), bool(record["told"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_misses(state_dir: Path, since: datetime, last: datetime, told: bool) -> None:
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / MISSES).write_text(
            json.dumps({"since": since.isoformat(), "last": last.isoformat(), "told": told})
        )
    except OSError:
        pass


def _aware(text: str) -> datetime:
    """An ISO time, read as UTC when it carries no zone."""
    moment = datetime.fromisoformat(text)
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _alert(cfg: Config, message: str) -> bool:
    """Best effort: tell the phone that was expecting a report, and say
    whether the text went.

    Nothing here may raise. The exit code is already 1 and the reason is
    already on stdout; an alert that cannot be delivered is not a second
    failure to handle, and it certainly must not print what it tried.
    """
    if not (cfg.telegram_token and cfg.telegram_chat_id):
        return False
    try:
        send_report(
            cfg.telegram_token, cfg.telegram_chat_id, message, reply_markup=CLEAR_KEYBOARD
        )
    except Exception as sending:  # any failure; the alert is the last resort
        print(f"aigaffer: the alert failed too: {type(sending).__name__}")
        return False
    return True


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m aigaffer",
        description=(
            "Report on the next Fantasy Premier League gameweek, "
            "or grade the model against a finished one."
        ),
    )
    parser.add_argument(
        "command",
        choices=COMMANDS,
        help="auto runs whichever report the deadline calls for, if any",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="run even if this gameweek has already had this report",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the report instead of saving or sending it",
    )
    parser.add_argument(
        "--gw",
        type=int,
        help="the finished gameweek to backtest or review (default: the most recent)",
    )
    parser.add_argument(
        "--strength",
        action="store_true",
        help="backtest: grade the team-strength fit across its decay settings",
    )
    parser.add_argument(
        "--from",
        dest="from_gw",
        type=int,
        default=2,
        help="replay: the first gameweek to replay (default: 2)",
    )
    parser.add_argument(
        "--to",
        dest="to_gw",
        type=int,
        help="replay: the last gameweek to replay (default: the latest finished)",
    )
    parser.add_argument(
        "--managers",
        type=_managers,
        default=(100, 50),
        help="replay: squads to sample from the top and deep in the league, as TOP,DEEP",
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="replay: the sampling seed (default: 1)"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="replay: solver processes to run at once",
    )
    parser.add_argument(
        "--simulate",
        metavar="TEXT",
        help="inbox: route TEXT as if the owner had sent it and print the route,"
        " sending and recording nothing",
    )
    parser.add_argument(
        "--ask",
        action="store_true",
        help="inbox --simulate: really ask the gaffer (a cap and thread of its own)",
    )
    args = parser.parse_args(argv)
    if args.simulate is not None and args.command != INBOX:
        parser.error("--simulate is for the inbox")
    if args.strength and args.command != BACKTEST:
        parser.error("--strength is for the backtest")
    if args.ask and args.simulate is None:
        parser.error("--ask needs --simulate")
    return args


def _managers(text: str) -> tuple[int, int]:
    """``--managers``: "TOP,DEEP", two counts."""
    try:
        top, deep = (int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected TOP,DEEP, e.g. 100,50") from None
    return top, deep


def _replay(args: argparse.Namespace, client: FplClient) -> int:
    """``replay``: play sampled squads through every policy over a finished
    range and print the gate.

    The range must be finished, and start no earlier than GW2 — the starts are
    the picks for the week before it. The team id, when set, is replayed in
    the top group beside the sample. The rows are written as JSON lines to
    ``state/replay/<timestamp>.jsonl`` and stdout gets the summary, which
    holds counts and means and no entry id. An HTTP failure is reported by
    its class alone, as everywhere here.

    Two mistakes in the asking are answered in a line rather than a
    traceback. ``--managers`` draws one squad from each of that many distinct
    pages, so it can ask for no more squads than its band has pages — 200 at
    the top, 18000 deep — and is refused, before anything is fetched, when it
    does. A team id that is not a number is not an entry anybody can replay:
    the run goes ahead on the sample alone and says so on stderr, without
    repeating what was set.
    """
    top, deep = args.managers
    top_most = TOP_PAGES[1] - TOP_PAGES[0] + 1
    deep_most = DEEP_PAGES[1] - DEEP_PAGES[0] + 1
    if not (0 <= top <= top_most and 0 <= deep <= deep_most):
        print(
            f"aigaffer: --managers draws one squad a page, so at most {top_most}"
            f" from the top and {deep_most} from deep"
        )
        return 1
    own = _own_entry()
    ticking = _OneBootstrap(client)
    try:
        finished = finished_gameweeks(ticking.bootstrap())
        last = args.to_gw if args.to_gw is not None else (finished[-1] if finished else None)
        if last is None:
            print("aigaffer: no gameweek has finished yet")
            return 1
        if last not in finished:
            print(f"aigaffer: GW{last} has not finished")
            return 1
        if not 2 <= args.from_gw <= last:
            print(f"aigaffer: the replay runs from GW2 at the earliest, to GW{last}")
            return 1
        rows, meta = replay(
            ticking, args.from_gw, last, top, deep, args.seed, args.jobs, own
        )
    except httpx.HTTPError as error:
        return _failed(error, stage=REPLAY_STAGE)

    directory = Path(os.environ.get("AIGAFFER_STATE_DIR", "state")) / REPLAY_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    # Every policy played is named to the gate, so one whose every run failed
    # is judged incomplete rather than left out of the verdicts.
    candidates = [name for name in POLICIES if name != BASELINE]
    print(render_summary(gate(rows, candidates=candidates), meta))
    print(f"aigaffer: {len(rows)} rows written to {path}")
    return 0


def _own_entry() -> int | None:
    """The replay's own entry from ``FPL_TEAM_ID``: None when it is unset, and
    None with a note on stderr when it is not a number. The note does not say
    what the variable held — whatever it was, it is somebody's setting."""
    text = os.environ.get("FPL_TEAM_ID")
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        print(
            "aigaffer: FPL_TEAM_ID is not a number, so the replay runs without your squad",
            file=sys.stderr,
        )
        return None


def _review(args: argparse.Namespace, client: FplClient) -> int:
    """``review``: look back on a finished week by hand — the latest final
    one, or ``--gw``. ``--force`` writes it again over the old section;
    ``--dry-run`` prints it and writes nothing."""
    cfg = Config.from_env()
    if not cfg.manager_enabled:
        print(NEEDS_MANAGER)
        return 1
    store = Store(cfg.state_dir / DB_NAME)
    try:
        bootstrap = client.bootstrap()
        gw = args.gw if args.gw is not None else review_target(bootstrap)
        if gw is None:
            print("aigaffer: no finished gameweek to review yet")
            return 0
        if store.has_run(gw, REVIEW_MODE) and not args.force and not args.dry_run:
            print(f"aigaffer: GW{gw} review has run already — use --force")
            return 0
        section = run_review(cfg, client, store, bootstrap, gw, dry_run=args.dry_run)
    except Exception as error:  # by hand or not, a failed review says so and exits 1
        print(f"aigaffer: review failed ({error if isinstance(error, ReviewUnavailable) else type(error).__name__})")
        return 1
    if args.dry_run:
        print(section)
    return 0


def _backtest(client: FplClient, gw: int | None) -> int:
    """Print how well the model ranked one finished gameweek.

    A gameweek still being played has no scores to grade against, and before
    the first deadline of a season there is nothing to grade at all. Both say
    so and stop, because a person asked and is owed an answer.
    """
    bootstrap = client.bootstrap()
    finished = finished_gameweeks(bootstrap)
    if not finished:
        print("aigaffer: no gameweek has finished yet")
        return 1

    gameweek = finished[-1] if gw is None else gw
    if gameweek not in finished:
        print(f"aigaffer: GW{gameweek} has not finished")
        return 1

    print(backtest_gw(client, bootstrap, client.fixtures(), gameweek))
    return 0


def _strength(client: FplClient) -> int:
    """Print how each decay setting would have forecast the matches.

    The vendored seasons and this one's finished fixtures, joined through the
    club codes; this season's teams are the bootstrap's twenty, as the live
    fit's are, so a promoted side that has not played yet is still rated.
    """
    bootstrap = client.bootstrap()
    live = live_results(bootstrap, client.fixtures())
    codes = {team.code for team in bootstrap.teams if team.code}
    teams = {season_of(live[0].date): codes} if live and codes else None
    print(render_strength(strength_eval(load_results() + live, teams)))
    return 0


def _inbox(client: FplClient) -> int:
    """Read what the owner texted and answer it — the VM's minute timer.

    The handler for "Transfers made" is bound here, with the clone that holds
    the state (the state directory's parent, as for the peer check), the one
    path its commits may touch — the recorded weeks' text files, never the
    database — and the lock it shares with the hourly tick, so
    :mod:`aigaffer.inbox` knows nothing of git or of the store. The chip
    what-if is bound beside it with the inbox directory, where its marker and
    its log live, and the same lock, which it takes only to copy the store.
    Questions go to the gaffer (:mod:`aigaffer.ask`) when the manager is on.
    The chip forecast needs only the configuration and the client: it reads
    the store without the lock, a few rows and nothing written. The week plan
    needs neither client nor gaffer: the configuration and the lock it reads
    the saved snapshots under.
    """
    cfg = Config.from_env()
    directory = inbox_dir()
    recordings = f"{cfg.state_dir.name}/{EXECUTED_DIR}/"
    handler = partial(
        transfers_made,
        cfg,
        client,
        GitStateSync(cfg.state_dir.parent, (recordings,)),
        directory / STATE_LOCK,
        log=WhatIfLog(directory / LOG_FILE),
    )
    whatif = partial(chip_whatif, cfg, client, directory, directory / STATE_LOCK)
    forecast = partial(chip_forecast, cfg, client)
    # The week plan reads the saved snapshots under the lock and makes no
    # request, so it needs no client; it replies for itself, five texts.
    plan = partial(week_plan, cfg, directory / STATE_LOCK)
    # The gaffer answers questions only where there is a manager to answer
    # them; without one a question gets the help, as before. The client is
    # built on the first question, so a box that is never asked builds none.
    ask = make_ask(cfg, directory) if cfg.manager_enabled else None
    # The owner's texts are logged in the inbox directory, and refused if it
    # resolves inside this repository or the clone the tick commits from.
    log = MessageLog(directory, checkouts=(cfg.state_dir.absolute().parent,))
    return run_inbox(
        cfg.telegram_token, cfg.telegram_chat_id, directory, handler, whatif,
        forecast, ask=ask, week_plan=plan, log=log,
    )


def _simulate(text: str, live: bool) -> int:
    """Route one made-up text through the inbox's own routing and print what
    would happen (:func:`aigaffer.inbox.simulate`). The gaffer is wired as the
    inbox would wire him; ``live`` asks him for real, with a cap and a thread
    kept in memory, so the owner's thirty and his thread are never touched.
    """
    cfg = Config.from_env()
    gaffer = make_simulated_ask(cfg, inbox_dir()) if live and cfg.manager_enabled else None
    return simulate(text, ask_wired=cfg.manager_enabled, ask=gaffer)


def _mode(
    args: argparse.Namespace, client: FplClient, store: Store
) -> tuple[str | None, int | None]:
    """The mode to run and the gameweek it is for, or ``(None, ...)`` to
    stand down.

    Deciding costs a bootstrap fetch — for the deadline ``auto`` reads and
    the gameweek the store is asked about — so a mode named on the command
    line with ``--force`` skips the question entirely and gets on with it.
    That is also the one path where the gameweek is not known yet, which is
    why it comes back alongside the mode: a failure alert says which week it
    was about when anything has bothered to ask.
    """
    if args.command != AUTO and args.force:
        return args.command, None

    bootstrap = client.bootstrap()
    event = bootstrap.next_event()
    if event is None:
        _explain(args.command, "the API has no gameweek ahead")
        return None, None

    mode = args.command
    if mode == AUTO:
        now = datetime.now(UTC)
        # The round's end is a second request, and it is asked for by two
        # readers on two separate gates. Beyond the horizon it anchors the
        # early scout, and is only worth asking while that has not gone: four
        # days of hourly ticks sit there after it has, and none of them needs
        # the fixtures to know. Inside the scout window it is the end of the
        # scout's hold, asked while the scout has not run, and it fails open.
        # Everywhere else the clock has its answer from the deadline alone.
        clock = decide_mode(now, event.deadline_time)
        ended = None
        if clock is None and not store.has_run(event.id, EARLY_MODE):
            ended = _round_end(client, bootstrap, event, now)
        elif clock == SCOUT_MODE and not store.has_run(event.id, SCOUT_MODE):
            ended = _scout_hold_end(client, bootstrap, event, now)
        chosen = decide_mode(now, event.deadline_time, last_kickoff=ended)
        if chosen is None:
            return None, event.id
        mode = chosen
        # The reminder checks the full report against the morning's news —
        # but when every tick since T-18h was dropped there is no full report
        # to check, and a solver-only alert is a poor substitute for the one
        # report the week is actually about. So the reminder's hour runs the
        # missing report instead, and the reminder gets a later tick — when
        # one lands in time; a promotion in the final hour may be the week's
        # last word, and a manager run started there can even finalize past
        # the deadline. Late beats never, and that close to it nothing beats
        # the full verdict. Auto's business only: a person naming the
        # reminder gets the reminder.
        if mode == REMINDER_MODE and not store.has_run(event.id, DEADLINE_MODE):
            mode = DEADLINE_MODE

    if store.has_run(event.id, mode) and not args.force:
        _explain(args.command, f"GW{event.id} {mode} has run already — use --force")
        return None, event.id
    return mode, event.id


def _round_end(
    client: FplClient, bootstrap: Bootstrap, event: Event, now: datetime
) -> datetime | None:
    """When the round just played had its last kickoff — the early scout's
    anchor — or None when the clock could not want it anyway.

    The fixtures are a second request, and most ticks have no use for them.
    This reader, the early scout's, only makes it beyond the horizon; inside
    the scout window :func:`_scout_hold_end` makes it for the scout's hold,
    on its own gate. No current round (the season's first week) is no round
    end. A failed request raises here, as it always has, and ``main`` alerts.
    """
    if (event.deadline_time - now).total_seconds() / 3600 <= SCOUT_HORIZON_HOURS:
        return None
    current = bootstrap.current_event()
    if current is None:
        return None
    return last_kickoff(client.fixtures(), current=current.id, before=event.deadline_time)


def _scout_hold_end(
    client: FplClient, bootstrap: Bootstrap, event: Event, now: datetime
) -> datetime | None:
    """The current round's last kickoff, for the scout's hold, or None for
    no hold.

    Asked inside the scout window while the scout has not run. It fails
    open: a request that fails, a kickoff that will not parse, anything at
    all, is one line on the log and no hold, so the scout runs as it always
    did. A week without a scout is the failure this must never cause. No
    current round (the season's first week) is no hold and no request.

    On the tick that releases the hold it also says when a match that has
    kicked off still reads not played, a delayed kickoff or an abandonment,
    because the scout's minutes will be missing it. That line never changes
    the answer.
    """
    current = bootstrap.current_event()
    if current is None:
        return None
    try:
        fixtures = client.fixtures()
        ended = last_kickoff(fixtures, current=current.id, before=event.deadline_time)
        if ended is not None and now >= scout_release(ended):
            unplayed = sum(
                1
                for fixture in fixtures
                if fixture.event == current.id
                and fixture.kickoff_time
                and not fixture.played
                and datetime.fromisoformat(fixture.kickoff_time.replace("Z", "+00:00")) <= now
            )
            if unplayed:
                print(SCOUT_UNPLAYED.format(n=unplayed, gw=current.id, **_plural(unplayed)))
        return ended
    except Exception as error:  # fail open: anything here means no hold
        print(SCOUT_NOT_HELD.format(reason=type(error).__name__))
        return None


SCOUT_NOT_HELD = "aigaffer: could not read the round's end ({reason}): the scout is not held"
SCOUT_UNPLAYED = (
    "aigaffer: {n} {match} of GW{gw} that {has} kicked off {is_} not played yet:"
    " the scout runs without {its} minutes"
)


def _plural(n: int) -> dict[str, str]:
    if n == 1:
        return {"match": "match", "has": "has", "is_": "is", "its": "its"}
    return {"match": "matches", "has": "have", "is_": "are", "its": "their"}


def _explain(command: str, reason: str) -> None:
    """Say why nothing happened — unless nothing happening is the normal
    course of events, which for a job that runs every hour it is."""
    if command != AUTO:
        print(f"aigaffer: {reason}")


if __name__ == "__main__":
    raise SystemExit(main())
