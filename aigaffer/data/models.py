"""Pydantic models for the slice of the FPL API this bot uses.

Only the fields we actually consume are declared; the live payloads carry
many more and pydantic ignores them by default, so new upstream fields
never break parsing. Prices (``now_cost``, ``bank``) are integers in tenths
of a million, exactly as the API serves them.
"""

import math
from datetime import datetime
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
    model_validator,
)


def _or_none(value: Any, parse: ValidatorFunctionWrapHandler) -> Any:
    """``value`` parsed, or None when it is not what the field holds."""
    try:
        return parse(value)
    except ValidationError:
        return None


def _entries_of(model: type[BaseModel]) -> BeforeValidator:
    """A list field that keeps the entries ``model`` can read and drops the
    rest; anything that is not a list is an empty one."""

    def readable(value: Any) -> list[BaseModel]:
        kept = []
        for entry in value if isinstance(value, list) else []:
            try:
                kept.append(model.model_validate(entry))
            except ValidationError:
                continue
        return kept

    return BeforeValidator(readable)


# FPL's signals for the briefing are read leniently: they are facts a run can
# do without, so a missing, null or changed one is no signal rather than a
# bootstrap that will not parse and a week with no report.
MaybeInt = Annotated[int | None, WrapValidator(_or_none)]


class ScoutRisk(BaseModel):
    """One of FPL's own warnings about a player: ``suspension_risk`` (one
    booking from a ban, the numbers only in ``notes``) or ``loan_ineligible``
    (cannot play in ``gameweek``). Checked live on 2026-12-16."""

    property: str
    notes: Annotated[str, BeforeValidator(lambda v: v if isinstance(v, str) else "")] = ""
    gameweek: MaybeInt = None


class PriceProjection(BaseModel):
    """FPL's forecast for one of the next three nightly price changes:
    ``offset`` 0 is tonight's. ``likelihood`` runs from -5 (a fall expected)
    to 5 (a rise expected)."""

    offset: int
    likelihood: int


class Player(BaseModel):
    """A bootstrap ``element``. ``element_type``: 1 GK, 2 DEF, 3 MID, 4 FWD.

    Every rate the model wants is taken here as a season total over season
    ``minutes``, never as one of the API's own per-90 columns: the model has
    one small-sample rule for turning a total into a rate (see
    :func:`aigaffer.model.xp._per_90`) and a column that arrived already
    divided has escaped it. The API serves the expected-goals family as
    strings; pydantic coerces them.

    ``cost_change_start`` is how far ``now_cost`` has moved since the season
    opened, in the same tenths — positive for a riser, negative for a faller.
    Verified against the live bootstrap on 2026-08-24: an integer on every
    element, alongside ``cost_change_event`` and the ``*_fall`` variants this
    model does not need. It exists for one reader, the purchase ledger's seed
    (:mod:`aigaffer.ledger`): ``now_cost - cost_change_start`` is what a
    player cost when the season opened, which is what a squad held since GW1
    paid for him. The default of 0 says the price has not moved, which is
    true of a test fixture that never mentions prices moving and lets every
    hand-built payload predate the field without lying about it.
    """

    id: int
    web_name: str
    team: int
    element_type: int
    # FPL's permanent identifiers: ``code`` follows the player across
    # seasons where ``id`` resets every July, and ``team_code`` follows the
    # club the same way. They exist for one reader — the prior-season file
    # (aigaffer/model/priors.py) joins on ``code`` and halves its trust
    # when ``team_code`` says the player moved in the summer. Zero means
    # the bootstrap never said: no last season, which is true of every
    # hand-built test player.
    code: int = 0
    team_code: int = 0
    now_cost: int
    cost_change_start: int = 0
    status: str
    # The market's pulse, for the briefing's price watch: how many managers
    # moved this player in and out this gameweek, and how far his price
    # has moved across the gameweek so far (cumulative tenths, signed —
    # the API resets it at rollover, so it is not last night's move
    # alone). Signal for timing a decided
    # transfer, never for making one. Zero defaults keep every payload
    # from before the fields were read exactly as quiet as it was.
    transfers_in_event: int = 0
    transfers_out_event: int = 0
    cost_change_event: int = 0
    # FPL's forecast of the nightly price changes, for the same price watch.
    price_change_projections: Annotated[
        list[PriceProjection], _entries_of(PriceProjection)
    ] = []
    # FPL's own warnings and the set-piece order at his club (1 is first
    # choice), for the briefing's cards, loans and set pieces. The API's
    # ``yellow_cards`` is left alone on purpose: a match that ends in a red
    # records no yellow, so it can run one short of the count a ban is judged
    # on, which is the one in the risk's note.
    scout_risks: Annotated[list[ScoutRisk], _entries_of(ScoutRisk)] = []
    penalties_order: MaybeInt = None
    corners_and_indirect_freekicks_order: MaybeInt = None
    direct_freekicks_order: MaybeInt = None
    chance_of_playing_next_round: int | None = None
    # FPL's own words about him and when it last changed them, for one reader:
    # the news ledger's snapshot (aigaffer/news_ledger.py), which compares them
    # with what was true when an entry was written — a changed flag is news.
    # Kept as the API's strings, so the comparison is a string comparison; the
    # defaults keep every hand-built player as quiet as he was.
    news: str = ""
    news_added: str | None = None
    minutes: int
    starts: int
    total_points: int
    bonus: int
    saves: int
    expected_goals: float = 0.0
    expected_assists: float = 0.0
    defensive_contribution: float = 0.0
    # FPL's own forecast for the coming gameweek, and the share of managers
    # who own him, for one reader: the evaluation log (aigaffer/evallog.py).
    # Nothing that decides reads either, so nothing about them may stop the
    # bootstrap loading: whatever is not a finite number is None.
    ep_next: float | None = None
    selected_by_percent: float | None = None

    @field_validator("ep_next", "selected_by_percent", mode="before")
    @classmethod
    def _number_or_none(cls, value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None


class Team(BaseModel):
    """The four positional strength columns are 0 out of season, so the
    coarser ``strength_overall_*`` pair is kept as a fallback for the xP
    model."""

    id: int
    name: str
    short_name: str
    # The permanent club id — Player.code's convention for teams. It joins
    # the live season to the vendored results across the July id reset.
    # Zero means a hand-built team with no history, and no fit reads it.
    code: int = 0
    strength_attack_home: int
    strength_attack_away: int
    strength_defence_home: int
    strength_defence_away: int
    strength_overall_home: int
    strength_overall_away: int


class Event(BaseModel):
    """A gameweek.

    The last three fields are the gameweek review's (:mod:`aigaffer.review`).
    ``data_checked`` goes up after ``finished``, once FPL has confirmed the
    bonus and the automatic substitutions — the moment a week's points stop
    moving. ``average_entry_score`` and ``highest_score`` are the game's own
    yardsticks for that week; the highest is null until the week is played.
    Each has a default, so every hand-built event reads as it did.
    """

    id: int
    deadline_time: datetime
    is_next: bool
    is_current: bool
    finished: bool
    data_checked: bool = False
    average_entry_score: int = 0
    highest_score: int | None = None


class Fixture(BaseModel):
    """``event`` is None for a fixture that has not been scheduled yet.

    Both played-flags are declared because the API raises them hours apart and
    only the later one is called ``finished``. ``finished_provisional`` goes up
    at full time; ``finished`` waits for the round's data check, which is when
    the bonus points are confirmed. Checked live on 2026-08-22: a match that
    kicked off at 19:00 the previous evening still read ``finished: false``
    seventeen hours later, with ``finished_provisional: true``, ``minutes: 90``
    and its history rows already served. Both default to False, so a payload
    that carries neither describes a match nobody has played.
    """

    id: int
    event: int | None
    team_h: int
    team_a: int
    # The result, for the team-strength fit that reads finished fixtures
    # as this season's evidence (aigaffer/model/strength.py). None until
    # the API fills them in; kickoff_time is kept as the ISO string the
    # API serves and parsed only by the one reader that decays on it.
    kickoff_time: str | None = None
    team_h_score: int | None = None
    team_a_score: int | None = None
    finished: bool = False
    finished_provisional: bool = False

    @property
    def played(self) -> bool:
        """Has this match actually been played? Full time is enough — the
        minutes are final by then, and waiting for the data check is waiting a
        day for a number that will not change."""
        return self.finished or self.finished_provisional


class ChipRule(BaseModel):
    """One chip the rules hand out: its API name and the gameweeks it may be
    played in (inclusive). The bootstrap carries one per chip per half."""

    name: str
    start_event: int
    stop_event: int


def _next_price_change(payload: dict) -> datetime | None:
    """The first of the payload's price-change times, or None.

    Only the first is read, so a bad one can never promote tomorrow's into
    tonight's place. A time with no timezone is refused: it cannot be compared
    with a deadline that has one.
    """
    found: Any = payload
    for key in ("game_config", "settings", "price_change_deadlines"):
        found = found.get(key) if isinstance(found, dict) else None
    if not isinstance(found, list) or not found or not isinstance(found[0], str):
        return None
    try:
        when = datetime.fromisoformat(found[0])
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


class Bootstrap(BaseModel):
    """``next_price_change`` is when prices next move, lifted out of the
    payload's ``game_config``; None when it does not say."""

    events: list[Event]
    teams: list[Team]
    elements: list[Player]
    chips: list[ChipRule] = []
    next_price_change: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def _lift_the_price_change(cls, payload: Any) -> Any:
        if not isinstance(payload, dict) or "game_config" not in payload:
            return payload
        return {**payload, "next_price_change": _next_price_change(payload)}

    def next_event(self) -> Event | None:
        return next((e for e in self.events if e.is_next), None)

    def current_event(self) -> Event | None:
        return next((e for e in self.events if e.is_current), None)


class Pick(BaseModel):
    element: int
    position: int
    is_captain: bool
    is_vice_captain: bool


class EntrySummary(BaseModel):
    """The season's standing as the README shows it, off ``/entry/{id}/``.

    One request carries all of it: ``summary_overall_points`` and
    ``summary_overall_rank`` are the tally and the world rank, and
    ``player_region_name`` names the manager's country. The gameweek the
    figures are "after" is deliberately not read here: ``current_event``
    flips at the deadline while the summary figures stay the previous
    round's until matches are played, so the label comes from the bootstrap's
    latest finished gameweek instead. The country rank is
    ``entry_rank`` in the system league (``league_type == "s"``) *named* the
    region: the other system leagues ("Overall", "Gameweek 1", a club) and any
    private league that shares the country's name are not it, and matching on
    the region's name rather than a literal "Ireland" is what lets a fork in
    another country get its own. Verified against the live endpoint on
    2026-10-30.

    Everything is optional: before the first deadline there are no points or
    ranks, a region may have no league, and a null must cost the README a
    figure, never the run.
    """

    total_points: int | None = None
    overall_rank: int | None = None
    region: str | None = None
    region_rank: int | None = None


class Standing(BaseModel):
    """Where the manager stands after the last gameweek played.

    All four figures come off the picks endpoint's ``entry_history`` block —
    the one the squad's ``bank`` is already read from — so the standing costs
    no request of its own. ``total_points`` is the season's tally and
    ``overall_rank`` the place it buys among every manager in the game;
    ``value`` and ``bank`` are in tenths of a million, as the API serves them,
    and ``value`` is the team's worth *with* the bank counted — a GW1 squad
    reads 1000 with 5 in the bank, which is the £100.0m budget and not
    £100.5m of it. Verified against the live endpoint on 2026-09-16: every
    field is an integer on a played gameweek.

    The points and the rank are optional because a played gameweek is not
    the only kind the picks are asked for: between a deadline and the first
    kick-off the round is current and unranked, and a null there must cost
    the phone one figure, never the run. The value and the bank are money,
    and money is always there.
    """

    total_points: int | None = None
    overall_rank: int | None = None
    value: int
    bank: int


class Squad(BaseModel):
    """A manager's picks for one gameweek. ``bank`` is in tenths of a million.

    ``standing`` is the same block's account of the season so far, kept for
    the phone's opening line. It is None for a squad built by hand rather
    than read from the API, which has no season behind it to stand in.

    ``automatic_subs`` are the same response's ``(element_in, element_out)``
    pairs. The picks of a played gameweek are served *after* its auto-subs
    (the sub-in in the eleven, the sub-out in his bench slot), while the
    team that carries into the next gameweek is the one entered; the pairs
    are what undo it (:func:`aigaffer.report.still_to_change.carried_team`).
    Verified against the live endpoint on 2026-12-06. Empty for a squad
    built by hand, and for a gameweek no one was subbed in.

    ``active_chip`` is the chip the gameweek was played on, by the API's name
    for it, or None. Served with the picks, so it cannot disagree with them,
    as the chip history, a request of its own, could.
    """

    picks: list[Pick]
    bank: int
    event: int
    standing: Standing | None = None
    automatic_subs: list[tuple[int, int]] = []
    active_chip: str | None = None

    @property
    def player_ids(self) -> list[int]:
        return [p.element for p in self.picks]


class LiveStats(BaseModel):
    """One player's week, from ``/event/{n}/live/``: the two numbers the
    review reads off each element's ``stats``."""

    minutes: int = 0
    total_points: int = 0


class EntryPick(Pick):
    """A pick as a played week serves it: ``multiplier`` is the final one —
    0 on the bench, 2 for the armband that counted, 3 for a triple captain —
    with the automatic substitutions already applied."""

    multiplier: int


class EntryWeek(BaseModel):
    """One manager's played gameweek, read off the picks endpoint whole.

    :meth:`~aigaffer.data.fpl_api.FplClient.picks` keeps the squad and the
    standing; this keeps what the review needs instead. ``automatic_subs`` is
    narration — the positions and multipliers already have them applied —
    as ``(element_in, element_out)`` pairs. ``points`` is gross of
    ``event_transfers_cost``, which is how the game shows a week.
    """

    picks: list[EntryPick]
    active_chip: str | None = None
    automatic_subs: list[tuple[int, int]] = []
    points: int
    event_transfers_cost: int = 0
    points_on_bench: int = 0
    overall_rank: int | None = None


class HistoryRow(BaseModel):
    """One gameweek of the manager's season, from ``/entry/{id}/history/``."""

    event: int
    points: int
    overall_rank: int | None = None


class GwHistory(BaseModel):
    """One gameweek of a player's season history.

    ``fixture`` is the match the row belongs to, and it is what lets a reader
    tell a gameweek that has been played from one that has only been entered
    (:func:`aigaffer.orchestrator._played`). A double gameweek is two rows with
    the same ``round`` and different fixtures, and one of them can be played
    while the other has not kicked off. It defaults to 0 — no fixture — so that
    a payload without it is judged on its round instead of silently kept.

    ``value`` is his price that gameweek, in tenths, when the payload carries it.
    """

    round: int
    minutes: int
    total_points: int
    fixture: int = 0
    value: int | None = None


class PastSeason(BaseModel):
    """One completed season of a player's record, from ``history_past``.

    The rows come oldest first, one a season, and only for seasons he was in
    the Premier League — a player signed from abroad and a promoted club's
    player have none at all, which is why the absence is meaningful and not a
    zero.

    ``minutes`` is the season total and the only number read: it is what says
    what his role was, and per gameweek it is a better floor under a thin
    August than any guess (see :func:`aigaffer.model.minutes.season_prior`).
    ``starts`` is in the payload and deliberately not declared — it was not
    recorded before 2022/23 and comes back as 0 for those seasons, so a reader
    could not tell a season nobody started from a season nobody counted.
    Checked live on 2026-08-22: a keeper's 2021/22 row carries 2160 minutes
    and ``starts: 0``.
    """

    season_name: str
    minutes: int
