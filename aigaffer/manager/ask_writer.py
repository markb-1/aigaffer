"""The gaffer, answering the owner's question about a plan he has made.

"Why Cucurella?", "Should Saka not be captain?" — a text from the owner, routed
here by the inbox (:func:`aigaffer.inbox.route`) through the handler in
:mod:`aigaffer.ask`, which owns the order, the cap and the thread. This module
is only the conversation: the gameweek's detailed report goes in, rendered in
memory from its snapshots, with the earlier questions this gameweek and the
new one; one short plain-text answer comes out through the ``answer`` tool.
Any text that is not a command reaches him, so a "thanks a lot" or an "I made
the transfers" is told briefly that it is not a question, and pointed at the
commands.

**Explain-only.** The plan is final and the conversation cannot touch it:
the only tools are two lookups into the snapshot — ``player`` for one man's
fixtures and numbers, ``plan`` for one of the plans he weighed — and the
answer. No web search, so a question that turns on fresh news (a knock, a
press conference) is told so rather than guessed at; no re-solve, no
finalize, nothing that writes. A fair point from the owner is conceded in
words, with what would change the gaffer's mind, and the plan still stands.

**What an answer must be,** checked here rather than hoped for in the prompt:
plain text (Telegram shows it as typed, so a table or a heading arrives as
pipes and hashes), asked for under 120 words and turned away at 150 (the
gaffer lands either side of a target, and an answer of 124 words is still a
short text), and naming its gameweek as ``GW{n}`` —
between a deadline and the next early run the newest snapshot is the finished
gameweek's, and an answer that does not say which week it means can be read
as being about the wrong one. An answer that fails gets one more go inside the
conversation, with the error in words; a second failure is
:class:`AskUnavailable`.

**Six turns, tools included** (:data:`MAX_TURNS`). Each request is a turn,
whether it answers or looks someone up, so a gaffer who looks players up for
ever is stopped at six; the last turn is told it is the last, and asked for
the answer. The handler meters the same six across its one retry, so a
question costs six requests at the outside, whatever happens.

The model's rules are the manager's, as the review writer
(:mod:`aigaffer.manager.review_writer`) keeps them: no ``tool_choice``, no
thinking parameter, history append-only, every ``tool_use`` answered with its
own ``tool_result`` in one user message, a turn cut off at ``max_tokens``
dropped as if it never happened with its ask joined to the still-open user
message (never two user turns in a row), and the system prompt and the report
cached (:func:`~aigaffer.manager.agent._cached`) with the growing end marked
per request (:func:`~aigaffer.manager.agent._rolling`). The report is the same
block for every question until the next run rewrites it, so a second question
within the cache's few minutes reads it from the cache.
"""

import json
import re
import unicodedata
from datetime import UTC, datetime
from typing import Any

import anthropic

from aigaffer.config import Config
from aigaffer.continuity import WHY_CHARS, flat, why
from aigaffer.data.table import table_lines
from aigaffer.detailed.render import moves, name
from aigaffer.inbox import normalise
from aigaffer.manager.agent import EFFORT, FALLBACK, MAX_RESUMPTIONS, MAX_TOKENS, _cached, _result, _rolling, _text
from aigaffer.manager.facts import ASK_FACTS
from aigaffer.manager.tools import MARKUP, ToolError
from aigaffer.recent import dropped, dropped_text
from aigaffer.recording import MODE_NAMES
from aigaffer.report.render import price

PLAYER = "player"
PLAN = "plan"
ANSWER = "answer"

MAX_TURNS = 6
# The answer tool may be wrong once; the second wrong answer ends it.
ANSWER_TRIES = 2
# "Under 120 words" is what the gaffer is asked for: the target.
ANSWER_WORDS = 120
# What is turned away: 150 words or more. The gaffer lands either side of the
# target, and live (6 Nov) drafts of 120, 121 and 124 words were refused and
# the owner told to ask again, so the limit sits well clear of the target.
WORD_LIMIT = 150

NOT_PROJECTED = "not projected this week"
# A snapshot written before the rows kept their recent minutes: true, and not
# "I can't see minutes", which the gaffer would pass on as "check FPL".
NOT_KEPT = "not kept for this run"
BY_MODEL = (
    "the model: the mean of his recent_minutes times FPL's chance of"
    " playing (a floor lifts it while he has played fewer than three), so"
    " a 0 there is already in it; no cut or call for news"
)
BY_GAFFER = "the gaffer, on news: listed under Minutes he overruled"

SYSTEM_PROMPT = (
    "You are the gaffer of a Fantasy Premier League team, answering the"
    " owner's question about this gameweek's plan. The plan is made and it"
    " stands: explain it as it was decided, and never change it, reopen it or"
    " offer another — he sets the team himself if he disagrees. Use only the"
    " detailed report, the earlier questions and your two lookups: player"
    " gives one player's fixtures and numbers by name or id, and plan gives"
    " one of the plans you weighed by its id. Quote the fixtures and the"
    " numbers that decided it — opponents, points, minutes, prices. The numbers"
    " are yours: never hide behind \"the projection\" or \"the model\". The"
    " report's Last 5 column and the player lookup's recent_minutes are each"
    " player's minutes in his last five matches, from FPL, as of the run that"
    " wrote the report: a 0 is a match his club played without him, and a"
    " blank gameweek has no entry. You do know who played and for how long, so"
    " quote them; never tell him to check FPL for minutes you have. A"
    " player's expected minutes are the model's unless the report lists them"
    " under Minutes he overruled, and the model's number is the mean of his"
    " last five matches times FPL's chance of playing, so a 0 in them is"
    " already in it: never call it a cut or a call of yours. If the"
    " owner makes a fair point, say so plainly and say what would change your"
    " mind. You have no news beyond what the report says and cannot search:"
    " when the answer turns on fresh news — an injury, a press conference, a"
    " team sheet — say that you would need fresh news to be sure. When the"
    " briefing carries a Table and form block, it is the league table, each"
    " club's last five and the model's ratings beside the season's goals: use"
    " it for where a team stands or how it is playing, and never say you lack"
    " the table when it is there. "
    + ASK_FACTS
    + " When he asks which of his own players to"
    " start or bench, judge on the coming gameweek only: the window totals"
    " are for transfers. When he asks why the advice changed, explain it from"
    " the Earlier call block: what the run before told him, why, and what this"
    " run changed. Not every"
    " text is a question: if his is not one — thanks, or news such as \"I made"
    " the transfers\" — say briefly that it is not a question for you, and"
    " still name the gameweek; you cannot record transfers or play chips, so"
    " point him at the commands he can text: Transfers made only if he entered"
    " this week's recommendation exactly, Wildcard? or Free hit? to see what a"
    " chip would do. Name the"
    " gameweek you are talking about, as the report does (\"For GW8's plan:"
    " …\" in gameweek 8), since the newest report can be the week just played."
    f" Answer in under {ANSWER_WORDS} words of plain text: no markdown,"
    " headings, bullets, bold or tables."
    f" Give the answer by calling {ANSWER}."
)

TOOLS = [
    {
        "name": PLAYER,
        "description": (
            "One player's row from this week's projections: club, position,"
            " price, status and news, expected minutes, each window gameweek's"
            " fixtures (h home, a away; a blank has none, a double two) and"
            " xP, the window total, his minutes in each of his last five matches"
            " (with a flag when he is listed fit but played 0 in the last after"
            " playing regularly), and his place in the squad. By his name as"
            " FPL spells it (a unique start of it will do) or his id. Several"
            " names that fit come back as a list to choose from by id; a player"
            f" outside the projected pool is \"{NOT_PROJECTED}\"."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name_or_id": {"type": "string", "description": "A name, or an id as digits."},
            },
            "required": ["name_or_id"],
        },
    },
    {
        "name": PLAN,
        "description": (
            "One of the plans weighed this week, by the id \"The options weighed\""
            " gives it: its moves, hits, xP and net over the window, its path"
            " through the window, and whether it is the chosen one."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
        },
    },
    {
        "name": ANSWER,
        "description": (
            f"Your answer to the owner: plain text, under {ANSWER_WORDS} words,"
            " naming the gameweek as GW and its number."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
]

ASK = f"Call {ANSWER} now with your answer to his question — no more lookups."
LAST_TURN = f"That was your last lookup. Call {ANSWER} now with your answer to his question."

# Markdown that would arrive in Telegram as its raw characters: a heading or a
# table row at the start of a line, a bullet or numbered item ("- ", "* ",
# "\u2022 ", "1. "), bold, code, an HTML comment.
_MARKDOWN = re.compile(r"(?m)^\s*(?:#|\||[-*\u2022]\s|\d+\.\s)|\*\*|__|`|<!--")


class AskUnavailable(Exception):
    """No valid answer within the turns, or the API could not be reached. The
    message is ours — a stop reason, an error's class name, or which rule an
    answer broke — never the API's or the gaffer's own words, so it is safe
    for the log."""


class InvalidAnswer(ToolError):
    """An answer the checks turned away: the message is for the gaffer, the
    ``rule`` (``"no gameweek"``, ``"markdown"``, ``"160 words"``, ``"empty"``)
    for the log."""

    def __init__(self, message: str, rule: str) -> None:
        super().__init__(message)
        self.rule = rule


# --- the lookups -----------------------------------------------------------------


def _fold(text: str) -> str:
    """A name as the owner might type it: the inbox's normalising, with the
    accents taken off, so "Gyokeres" finds "Gyökeres". A letter that is not
    an accented one (the "Ø" of "Ødegaard") is left as it is."""
    decomposed = unicodedata.normalize("NFKD", normalise(text))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def find_player(snapshot: dict, name_or_id: Any) -> dict | str:
    """The player the owner means, his row; several who fit, by name; or
    :data:`NOT_PROJECTED`.

    An id (a number, or digits) is that player or no one. A name is matched
    on its folded ``web_name``: an exact match first — "Wood" is Wood though
    "Woodman" starts the same — then a start of exactly one name ("Cucu").
    Two or more that fit, exact or by their start, come back as a list with
    their clubs and ids, for the gaffer to choose from or ask about; one is
    never picked silently, which is how "Gabriel" stays a question rather
    than becomes the wrong Arsenal player. A typo that starts no name
    ("Palmerr") is no one: a guess would be an answer about someone else.
    """
    players = snapshot["players"]
    if isinstance(name_or_id, bool):
        return NOT_PROJECTED
    if isinstance(name_or_id, int) or (isinstance(name_or_id, str) and name_or_id.strip().isdigit()):
        pid = int(name_or_id)
        return _row(snapshot, pid) if pid in players else NOT_PROJECTED
    wanted = _fold(name_or_id) if isinstance(name_or_id, str) else ""
    if not wanted:
        return NOT_PROJECTED
    exact = [pid for pid, row in players.items() if _fold(row["n"]) == wanted]
    fits = exact or [pid for pid, row in players.items() if _fold(row["n"]).startswith(wanted)]
    if not fits:
        return NOT_PROJECTED
    if len(fits) == 1:
        return _row(snapshot, fits[0])
    return {"matches": [f"{players[pid]['n']} ({players[pid]['c']}, id {pid})" for pid in sorted(fits)]}


def _row(snapshot: dict, pid: int) -> dict:
    """A snapshot row in words a reader needs no key for: the gameweeks by
    their names, a fixture as the report writes it, prices in millions."""
    row = snapshot["players"][pid]
    return {
        "id": pid,
        "name": row["n"],
        "position": row["p"],
        "club": row["c"],
        "club_name": row["cf"],
        "price": price(row["pr"]),
        "selling_price": None if row.get("sp") is None else price(row["sp"]),
        "status": row["st"],
        "news": row["nw"],
        "expected_minutes": row["xm"],
        "expected_minutes_by": _minutes_by(snapshot, pid),
        "fixtures": {
            f"GW{gw}": "+".join(f"{opp}({side})" for opp, side in games) or "blank"
            for gw, games in sorted(row["f"].items())
        },
        "xp": {f"GW{gw}": x for gw, x in sorted(row["x"].items())},
        "window_xp": row["t"],
        **_minutes(row),
        "role": _role(snapshot, pid),
    }


def _minutes_by(snapshot: dict, pid: int) -> str:
    """Whose expected minutes these are. The model's own number already
    averages his last five matches — four 90s and a 0 come out at 72 — so
    without this the gaffer called a 72 his cut for the 0; only a number he
    set and re-solved on (the decision's adjustments) is his."""
    applied = (snapshot.get("decision") or {}).get("adjustments") or []
    if any(record.get("player_id") == pid for record in applied):
        return BY_GAFFER
    return BY_MODEL


def _minutes(row: dict) -> dict:
    """His last five matches as the row kept them, oldest first, and the flag
    when he is listed fit but sat out the last after playing regularly; for a
    row written before the minutes were kept, :data:`NOT_KEPT`."""
    if "rm" not in row:
        return {"recent_minutes": NOT_KEPT}
    matches = row["rm"] or []
    out: dict[str, Any] = {"recent_minutes": [{"gw": gw, "minutes": minutes} for gw, minutes in matches]}
    if dropped(matches, row.get("st", "")):
        out["minutes_flag"] = dropped_text(row["n"], matches)
    return out


def _role(snapshot: dict, pid: int) -> str:
    """His place in the team that plays: the armbands first, then the XI,
    the bench, or none of it."""
    if pid == snapshot.get("captain"):
        return "captain"
    if pid == snapshot.get("vice"):
        return "vice-captain"
    if pid in snapshot.get("xi", []):
        return "XI"
    if pid in snapshot.get("bench", []):
        return "bench"
    return "not in the squad"


def plan_detail(snapshot: dict, plan_id: Any) -> dict:
    """One plan of the registry, with names for ids, or a ToolError naming
    the ids there are."""
    plans = snapshot["plans"]
    if isinstance(plan_id, bool) or not isinstance(plan_id, int) or plan_id not in plans:
        raise ToolError(f"There is no plan {plan_id!r}; the plans weighed are {sorted(plans)}.")
    plan = plans[plan_id]
    detail = {
        "id": plan_id,
        "chosen": plan_id == snapshot["chosen"],
        "in": [name(snapshot, p) for p in plan["in"]],
        "out": [name(snapshot, p) for p in plan["out"]],
        "hits": plan["hits"],
        "xp": plan["xp"],
        "net": plan["net"],
        "path": [
            {
                "gw": move["gw"],
                "in": [name(snapshot, p) for p in move["in"]],
                "out": [name(snapshot, p) for p in move["out"]],
                "chip": move.get("chip"),
            }
            for move in plan.get("path", [])
        ],
        "free_transfers_kept": plan.get("ft_kept"),
        "from_a_resolve": plan.get("resolved", False),
    }
    # Each later week's armband, as the road ahead names it: the man the
    # week's lineup would captain, the week's projected points, and the man
    # the window priced the week on when that is someone else. Later weeks
    # only — the week being decided has the plan's own captain — and no key
    # at all on a snapshot from before they were kept.
    weeks = [w for w in plan.get("weeks") or [] if w["gw"] != snapshot.get("gw")]
    if weeks:
        detail["weeks"] = [
            {
                "gw": week["gw"],
                "captain": name(snapshot, week["captain"]),
                "vice": name(snapshot, week["vice"]),
                "xp": week["xp"],
                **(
                    {"priced_on": name(snapshot, week["solver_captain"])}
                    if week["solver_captain"] != week["captain"]
                    else {}
                ),
            }
            for week in weeks
        ]
    return detail


# --- the answer ------------------------------------------------------------------


def validate_answer(text: Any, gw: int, max_words: int = WORD_LIMIT) -> str:
    """The answer, flattened to one line, or an InvalidAnswer that says what
    to fix.

    ``max_words`` is the exclusive limit: the handler lowers it by the words
    of the "plan changed" prefix it will add afterwards, so the answer that
    goes out is still under :data:`WORD_LIMIT`. An answer over it is asked
    for at the target, :data:`ANSWER_WORDS`, not at the limit: told "keep it
    under 120", the gaffer trimmed one word a try and ran out of tries.
    """
    if not isinstance(text, str) or not text.strip():
        raise InvalidAnswer("The answer must be a few plain sentences.", "empty")
    if _MARKDOWN.search(text) or MARKUP.search(text):
        raise InvalidAnswer(
            "Write plain text: no tables, headings, lists, bold or code — Telegram shows them raw.", "markdown"
        )
    flat = " ".join(text.split())
    words = len(flat.split())
    if words >= max_words:
        raise InvalidAnswer(
            f"That is {words} words, and the most is {max_words - 1}. Rewrite it under {ANSWER_WORDS}"
            " words: drop a whole point, not a word or two.",
            f"{words} words",
        )
    if not re.search(rf"\bGW{gw}\b", flat, re.IGNORECASE):
        raise InvalidAnswer(
            f"Name the gameweek: say GW{gw} in the answer, e.g. \"For GW{gw}'s plan: …\".", "no gameweek"
        )
    return flat


# --- the briefing ----------------------------------------------------------------


EARLIER_HEADING = "## Earlier call this gameweek"


def earlier_block(previous: dict | None, snapshot: dict) -> list[str]:
    """What the run before this one told the owner, or nothing.

    Nothing when there was none, when it was an early run the gaffer never
    decided (shelved, so never sent), and when its snapshot is any shape but
    the one a run writes: a question is answered without it.
    """
    try:
        if previous is None or previous["gw"] != snapshot["gw"]:
            return []
        decision = previous["decision"]
        source = str(decision.get("source") or "")
        if previous["mode"] == "early" and source.startswith(FALLBACK):
            return []
        out, came = moves(previous)
        sold = ", ".join(name(previous, pid) for pid in out)
        bought = ", ".join(name(previous, pid) for pid in came)
        chip = decision.get("chip") or "none"
        run = MODE_NAMES.get(previous["mode"], previous["mode"])
        lines = [
            "",
            f"{EARLIER_HEADING} (GW{previous['gw']})",
            "",
            f"The {run} run ({previous['ts']}) told him: "
            + (f"sell {sold}; buy {bought}" if out or came else "roll")
            + f"; captain {name(previous, previous.get('captain'))}, vice"
            f" {name(previous, previous.get('vice'))}; chip {chip}.",
        ]
        reason = flat(decision.get("change_reason") or why(decision.get("rationale")), WHY_CHARS)
        if reason:
            lines.append(f"Why, then: {reason}")
        now = snapshot["decision"].get("change_reason")
        lines.append(
            "What differs now is under What changed above."
            + (f" Why it changed: {flat(now, WHY_CHARS)}" if now else "")
        )
        return lines
    except Exception:  # context for an answer, never the answer
        return []


def ask_briefing(snapshot: dict, report_md: str, previous: dict | None = None) -> str:
    """The cached block: which week, then the report as the owner can read it,
    then the league table when the run kept one.

    The table rides here rather than behind a lookup: every lookup is one of
    the six turns, a question about two clubs would spend two of them before
    the gaffer could reason at all, and a block in the cache costs no turn and
    cannot be forgotten. It is the lines the weekly gaffer reads
    (:func:`~aigaffer.data.table.table_lines`), with no club flagged — the
    squad is in the report already.

    ``previous`` is the gameweek's run before this one, if it had one, for a
    question about why the advice changed (:func:`earlier_block`).
    """
    lines = [
        f"# This week's plan: GW{snapshot['gw']}",
        "",
        f"The owner is asking about GW{snapshot['gw']}'s plan, from the"
        f" {snapshot['mode']} run. Here is the detailed report he can read:",
        "",
        report_md,
        *earlier_block(previous, snapshot),
    ]
    table = snapshot.get("table")
    if table:
        lines += ["", f"## Table and form (GW{snapshot['gw']})", "", *table_lines(table)]
    return "\n".join(lines)


def question_block(
    snapshot: dict, thread: list[dict], question: str, sent_at: datetime | None = None,
) -> str:
    """The earlier questions this gameweek, oldest first, then when this one
    was sent against the deadline (:func:`timing_line`), then the question.

    When the plan the last answer was given on is not the plan now — a run
    since has changed the moves — the gaffer is told, so he does not defend
    a plan that is no longer his.
    """
    lines = []
    if thread:
        lines.append("Earlier questions this gameweek, oldest first:")
        for entry in thread:
            lines += [f"Q: {entry.get('q', '')}", f"A: {entry.get('a', '')}"]
        lines.append("")
        if _changed(snapshot, thread):
            lines += [
                "The plan has changed since those answers: a later run chose"
                " different moves. Answer on the plan in the report.",
                "",
            ]
    timing = timing_line(snapshot, sent_at)
    if timing:
        lines.append(timing)
    lines.append(f"His question now: {question}")
    return "\n".join(lines)


SENT_FORMAT = "%a %d %b %H:%M UTC"


def timing_line(snapshot: dict, sent_at: datetime | None) -> str:
    """When he asked, against the gameweek's deadline, and how far the
    report's minutes reach.

    "Didn't play last week" sent on a Friday means the gameweek just done; on
    a Sunday it can mean the one under way, which no snapshot has yet. The
    run is named by the snapshot's own mode and time — the newest can be any
    run, a deadline run that failed leaves the scout's — and the last
    gameweek the minutes reach is the highest round any row kept, not the
    gameweek before this one. A snapshot with no ``deadline_at`` (written
    before it was kept), a time that will not parse, or no sent time gives
    the plain line; anything else wrong gives no line. Never raises: it is
    context for an answer, never the answer.
    """
    try:
        gw = snapshot["gw"]
        run = f"{MODE_NAMES.get(snapshot['mode'], snapshot['mode'])} run ({snapshot['ts']})"
    except Exception:
        return ""
    plain = f"The report is GW{gw}'s, from its {run}; its minutes stop there."
    try:
        if sent_at is None or not snapshot.get("deadline_at"):
            return plain
        deadline_at = _utc(datetime.fromisoformat(snapshot["deadline_at"]))
        sent = _utc(sent_at)
        last = _last_round(snapshot)
        reach = "" if last is None else f" and run to GW{last}"
        said = f"Timing: he sent this on {sent.strftime(SENT_FORMAT)}"
        deadline = f"the GW{gw} deadline ({snapshot.get('deadline') or deadline_at.strftime(SENT_FORMAT)})"
        if sent < deadline_at:
            line = (
                f"{said}, before {deadline}, so GW{gw} has not started."
                f" The report's minutes come from its {run}{reach}."
            )
            if last is not None:
                line += (
                    f" Read 'this week', 'last week' or 'didn't play' as GW{last}"
                    " unless he names a gameweek."
                )
            return line
        return (
            f"{said}, after {deadline}: GW{gw}'s matches are under way or done."
            f" The report's minutes come from its {run}{reach}, so they include"
            " no match played since."
        )
    except Exception:
        return plain


def _utc(moment: datetime) -> datetime:
    """A time in UTC; a naive one is taken to be UTC already."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _last_round(snapshot: dict) -> int | None:
    """The highest round any row's recent minutes reach, or None when no row
    kept them. A row whose ``rm`` will not read is skipped."""
    rounds = []
    for row in (snapshot.get("players") or {}).values():
        try:
            rounds += [int(pair[0]) for pair in row.get("rm") or []]
        except Exception:
            continue
    return max(rounds) if rounds else None


def plan_moves(snapshot: dict) -> dict:
    """The chosen plan's moves as the thread keeps them."""
    out, came = moves(snapshot)
    return {"out": out, "in": came}


def _changed(snapshot: dict, thread: list[dict]) -> bool:
    """Whether the last answer was given on other moves than the chosen
    plan's now. A thread line with no moves on it says nothing."""
    if not thread:
        return False
    before = thread[-1].get("plan_moves")
    return before is not None and before != plan_moves(snapshot)


# --- the conversation ------------------------------------------------------------


def answer(
    cfg: Config, snapshot: dict, report_md: str, thread: list[dict], question: str, client: Any,
    max_words: int = WORD_LIMIT, previous: dict | None = None, sent_at: datetime | None = None,
) -> str:
    """The gaffer's answer to ``question``, or AskUnavailable.

    ``thread`` is the earlier exchanges this gameweek, already capped by the
    handler; ``client`` is the handler's, built lazily there.
    ``max_words`` is the answer's exclusive word limit, lower than :data:`WORD_LIMIT` when the
    handler will add a prefix. ``previous`` is the run before this one.
    ``sent_at`` is when he sent it, for the timing line (:func:`timing_line`);
    without it the line is the plain one.
    """
    conversation = _Conversation(
        client, cfg, snapshot, report_md, thread, question, max_words, previous, sent_at
    )
    try:
        return conversation.run()
    except anthropic.AnthropicError as error:
        raise AskUnavailable(type(error).__name__) from error


class _Conversation:
    """The review writer's loop with two lookups beside the answer, inside six
    requests."""

    def __init__(
        self, client: Any, cfg: Config, snapshot: dict, report_md: str,
        thread: list[dict], question: str, max_words: int = WORD_LIMIT,
        previous: dict | None = None, sent_at: datetime | None = None,
    ) -> None:
        self.max_words = max_words
        self.client = client
        self.cfg = cfg
        self.snapshot = snapshot
        self.messages: list[dict] = [{
            "role": "user",
            "content": [
                _cached(ask_briefing(snapshot, report_md, previous)),
                _text(question_block(snapshot, thread, question, sent_at)),
            ],
        }]
        self.requests = 0
        self.wrong = 0
        # The rule the last refused draft broke, for the log.
        self.broken = ""

    def run(self) -> str:
        reason = "no answer"
        while self.requests < MAX_TURNS:
            response = self._ask()
            stop = getattr(response, "stop_reason", None)
            if stop == "refusal":
                raise AskUnavailable("refusal")
            if stop == "max_tokens":
                # Cut off mid-sentence: never happened. The ask joins the
                # still-open user message, so no two user turns run together.
                reason = "max_tokens"
                self._join_ask()
                continue
            self._append(response)
            text, results = self._act(response)
            if text is not None:
                return text
            if self.wrong >= ANSWER_TRIES:
                raise AskUnavailable(f"invalid answer: {self.broken}")
            if not results:
                reason = "no tool call"
                self._join_ask()
                continue
            # Every tool_use needs its own tool_result, in one user message,
            # or the API answers 400. The last request is told it is the last.
            reason = "turns"
            if self.requests == MAX_TURNS - 1:
                results = [*results, _text(LAST_TURN)]
            self.messages.append({"role": "user", "content": results})
        raise AskUnavailable(reason)

    def _act(self, response: Any) -> tuple[str | None, list[dict]]:
        """Every tool call in the turn, in order; the first valid answer wins."""
        results: list[dict] = []
        for block in getattr(response, "content", None) or []:
            if getattr(block, "type", None) != "tool_use":
                continue
            name = getattr(block, "name", "")
            given = getattr(block, "input", None)
            given = given if isinstance(given, dict) else {}
            block_id = getattr(block, "id", "")
            try:
                if name == ANSWER:
                    try:
                        return validate_answer(given.get("text"), self.snapshot["gw"], self.max_words), results
                    # validate_answer raises only InvalidAnswer; a plain ToolError would
                    # not count as a wrong draft and only MAX_TURNS would stop it.
                    except InvalidAnswer as error:
                        self.wrong += 1
                        self.broken = error.rule
                        raise
                if name == PLAYER:
                    found = find_player(self.snapshot, given.get("name_or_id"))
                    content = found if isinstance(found, str) else json.dumps(found, ensure_ascii=False)
                elif name == PLAN:
                    content = json.dumps(plan_detail(self.snapshot, given.get("id")), ensure_ascii=False)
                else:
                    raise ToolError(f"There is no tool called '{name}'. Use {PLAYER}, {PLAN} or {ANSWER}.")
                results.append(_result(block_id, content))
            except ToolError as error:
                results.append(_result(block_id, str(error), failed=True))
        return None, results

    def _join_ask(self) -> None:
        last = self.messages[-1]
        block = _text(ASK)
        if last["role"] == "user" and last["content"][-1] != block:
            self.messages[-1] = {"role": "user", "content": [*last["content"], block]}
        elif last["role"] != "user":
            self.messages.append({"role": "user", "content": [block]})

    def _ask(self) -> Any:
        """One assistant turn, resumed as often as the server pauses it; every
        request, a resumption too, is one of the six."""
        for _ in range(MAX_RESUMPTIONS + 1):
            if self.requests >= MAX_TURNS:
                raise AskUnavailable("turns")
            self.requests += 1
            response = self.client.messages.create(**self._request())
            if getattr(response, "stop_reason", None) != "pause_turn":
                return response
            self._append(response)
        raise AskUnavailable("pause_turn")

    def _request(self) -> dict:
        messages = list(self.messages)
        messages[-1] = _rolling(messages[-1])
        return {
            "model": self.cfg.manager_model,
            "max_tokens": MAX_TOKENS,
            "output_config": EFFORT,
            "system": [_cached(SYSTEM_PROMPT)],
            "tools": TOOLS,
            "messages": messages,
        }

    def _append(self, response: Any) -> None:
        content = getattr(response, "content", None)
        if content:
            self.messages.append({"role": "assistant", "content": content})
