"""The detailed report, as markdown: a pure function from run snapshots.

``Gameweek reports/GW{n}/GW{n} Detailed Report.md`` is the owner-facing long
form of a run:
the plan, the transfers side by side with their fixtures, the squad, the
armbands, what was passed over and what was weighed, and a history of what
changed between the week's runs. It reads only the snapshots
(:mod:`aigaffer.detailed.snapshot`), never the network or the solver, so it can
be re-rendered from the committed files alone and tested on hand-built dicts.

The last snapshot in the list is the current one; earlier ones are the week's
previous runs, oldest first, and feed "What changed".

Fixture cells read ``LEE(h) 4.12``: the opponent, where, and the player's xP
for that gameweek. A double joins its cells with ``+`` and one xP for the
gameweek (``LEE(h)+wol(a) 7.30``); a blank is ``— 0.00``. The away opponent is
lower case, as in FPL's own convention, so home and away read apart at a
glance without the bracket.

The prose slots (why this transfer, why this captain, why this chip) belong to
the gaffer, and a later phase stores them in the snapshot's ``reasons``. Until
then, and on any run that lacks them, a slot says honestly what it is: the
solver's pick when no gaffer ran, "reason unavailable" when one did and left
no words.
"""

from aigaffer.chips import TRIPLE_CAPTAIN
from aigaffer.data.schedule import games_text
from aigaffer.detailed.snapshot import SOLVER
from aigaffer.recent import dropped, dropped_text, minutes_text
from aigaffer.report.render import (
    ADVISORY,
    HIT_POINTS,
    NO_CHIP,
    NO_MOVES,
    NOT_APPLIED,
    NOT_REPLANNED,
    OVERRULED,
    armband_tail,
    built_for,
    chip_label,
    noted,
    plural,
    price,
    searches_line,
    settled,
    source_line,
    wildcard_ev,
)
from aigaffer.report.transfer_card import pair_moves

NO_GAFFER = "Solver's pick — no gaffer this run"
REASON_UNAVAILABLE = "Reason unavailable this run"

NO_CHANGE = "No change to the plan"
FIRST_LOOK = "First look"

# Said once under each table of players: the Weighted column is the one the
# planner decides on, and it is smaller than the sum of the cells beside it.
WEIGHTED_CAPTION = (
    "Weighted counts later gameweeks for less, as the planner does;"
    " it is the total decisions are made on."
)

# Said beside WEIGHTED_CAPTION when the tables carry the Last 5 column.
LAST5_CAPTION = (
    "Last 5 is his minutes in his last five matches played, oldest first, as of"
    " this run; a blank gameweek has no entry, so a 0 is a match his club played"
    " without him. The model's expected minutes are the mean of these matches"
    " times FPL's chance of playing, so a 0 here is already in them."
)
MINUTES_CHECK = "Minutes check:"
NO_MINUTES = "—"

# The three labels the manager is asked to write his rationale under
# (aigaffer.manager.tools). A line that is one of them, alone, is printed bold
# on a line of its own; nothing else about his text is reshaped.
RATIONALE_LABELS = ("WHAT I DID", "WHAT I LEARNED", "WHY THIS PLAN")

_ATTACKERS = ("MID", "FWD")
_POSITION_ORDER = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
RIVALS = 2
RIVALS_LABEL = "Rivals (by total xP over the window)"


def render_detailed(snapshots: list[dict], deadline_text: str) -> str:
    """The whole report for the current (last) snapshot, with the history of
    the earlier ones in "What changed"."""
    cur = snapshots[-1]
    lines = [
        f"# GW{cur['gw']} Detailed Report",
        "",
        f"Deadline: {deadline_text} · Last updated: {cur['mode']} run {cur['ts']}",
        "",
        # The gameweek report's own opening: banner, working-from, checklist.
        # A snapshot from before it was kept has none and prints nothing.
        *([cur["do_this"], ""] if cur.get("do_this") else []),
        "## What changed",
        "",
        *_history(snapshots),
        "",
        "## The plan",
        "",
        *_plan_section(cur),
        "",
        "## Transfers",
        "",
        *_transfers(cur),
        "",
        *_squad(cur),
        "",
        "## Captain and vice",
        "",
        *_armbands(cur),
        "",
        "## Transfers skipped",
        "",
        *_skipped(cur),
        "",
        "## The options weighed",
        "",
        *_options(cur),
        "",
        "## The road ahead",
        "",
        *_road_ahead(cur),
        "",
        "## Chips",
        "",
        *_chips(cur),
    ]
    return "\n".join(lines) + "\n"


# --- What changed -----------------------------------------------------------


def what_changed(prev: dict | None, cur: dict) -> list[str]:
    """What differs from ``prev`` to ``cur``, one line each, old → new.

    No ``prev`` is the first look; no difference says so, rather than leaving
    the owner to wonder whether the section is empty because nothing changed or
    because it is broken.
    """
    if prev is None:
        return [FIRST_LOOK]
    lines = []
    old_moves, new_moves = moves(prev), moves(cur)
    if old_moves != new_moves:
        lines.append(f"Transfers: {_moves_text(cur)} (was: {_moves_text(prev)})")
    for label, key in (("Captain", "captain"), ("Vice", "vice")):
        if prev.get(key) != cur.get(key):
            lines.append(f"{label}: {name(cur, cur.get(key))} (was: {name(prev, prev.get(key))})")
    if chip(prev) != chip(cur):
        lines.append(f"Chip: {chip(cur)} (was: {chip(prev)})")
    if prev.get("bench") != cur.get("bench"):
        lines.append(f"Bench: {_names(cur, cur['bench'])} (was: {_names(prev, prev['bench'])})")
    for adjustment in cur["decision"].get("adjustments", []):
        pid = adjustment["player_id"]
        old = prev["players"].get(pid, {}).get("xm")
        new = cur["players"].get(pid, {}).get("xm")
        if old != new:
            shown = "not projected" if new is None else _minutes(new)
            was = "not projected" if old is None else _minutes(old)
            lines.append(f"{name(cur, pid)}: xMins {was} → {shown}")
    for pid in cur["squad"]:
        before, after = prev["players"].get(pid), cur["players"].get(pid)
        if before is None or after is None:
            continue
        if before["nw"] != after["nw"]:
            now = f"news '{_clean(after['nw'])}'" if after["nw"] else "news cleared"
            was = f"'{_clean(before['nw'])}'" if before["nw"] else "none"
            lines.append(f"{after['n']}: {now} (was {was})")
        elif before["st"] != after["st"]:
            lines.append(f"{after['n']}: status {after['st']} (was {before['st']})")
    return lines or [NO_CHANGE]


def _history(snapshots: list[dict]) -> list[str]:
    """One entry per snapshot, newest first, each headed by its run."""
    out = []
    for index in range(len(snapshots) - 1, -1, -1):
        snapshot = snapshots[index]
        again = " (re-run)" if snapshot.get("reran") else ""
        out.append(f"**{snapshot['mode']} — {snapshot['ts']}{again}**")
        out.append("")
        prev = snapshots[index - 1] if index else None
        out.extend(f"- {line}" for line in what_changed(prev, snapshot))
        out.append("")
    return out[:-1]


def _pairs(snapshot: dict) -> list[tuple[int, int]]:
    """The chosen plan's transfers as ``(out, in)`` pairs.

    The plan keeps its ``out`` and ``in`` as sorted id lists, not matched
    pairs, so zipping them would pair strangers. The pairing is the one rule
    the card and the checklist share (``pair_moves`` in
    :mod:`aigaffer.report.transfer_card`): like for like by position, within a position by id. A player
    the snapshot does not hold has the position ``"?"``, so he is still paired
    rather than lost.
    """
    plan = snapshot["plans"][snapshot["chosen"]]
    players = snapshot["players"]
    return pair_moves(
        plan["out"], plan["in"], lambda pid: players[pid]["p"] if pid in players else "?"
    )


def moves(snapshot: dict) -> tuple[list[int], list[int]]:
    plan = snapshot["plans"][snapshot["chosen"]]
    return sorted(plan["out"]), sorted(plan["in"])


def _moves_text(snapshot: dict) -> str:
    plan = snapshot["plans"][snapshot["chosen"]]
    if not plan["in"]:
        return "none"
    return ", ".join(f"{name(snapshot, out)} → {name(snapshot, ins)}" for out, ins in _pairs(snapshot))


def chip(snapshot: dict) -> str:
    return snapshot["decision"].get("chip") or "none"


def _minutes(value: float) -> str:
    return f"{value:g}"


# --- Sections ---------------------------------------------------------------


def stale(plan: dict) -> bool:
    """Whether this plan's net and path were solved for a different chip this
    week from the one played, and nobody re-planned it. Only the chosen plan
    is ever marked; a snapshot from before the mark reads as current."""
    return bool(plan.get("stale"))


def _not_replanned(plan: dict) -> str:
    """What a stale plan says in its net's place: the chip it was built for,
    or "a chip" on a record that never kept which."""
    return f"net not re-planned (built for {built_for(plan.get('week1_chip'))} this week)"


def _plan_section(cur: dict) -> list[str]:
    plan = cur["plans"][cur["chosen"]]
    decision = cur["decision"]
    net = (
        _not_replanned(plan)
        if stale(plan)
        else f"net {plan['net']:.2f} (after hits and charges, plus the credit for"
        " free transfers kept)"
    )
    out = [
        _prose(decision.get("rationale")) or _fallback(cur),
        "",
        f"Expected points over the window: {plan['xp']:.2f} xP;"
        f" {net}; {plural(plan['hits'], 'hit')}; bank {price(cur['bank'])}.",
    ]
    return out + _solver_note(cur) + _minutes_notes(cur) + _provenance(cur) + _checks(cur)


def _solver_note(cur: dict) -> list[str]:
    """Whether the solver proved the plan or stopped on its time limit, which
    is what "rough" means anywhere in this report. Nothing on a snapshot from
    before it was kept, or a plan off the single-week solver (no window, no
    time limit to stop on)."""
    decision = cur["decision"]
    if "proven" not in decision:
        return []
    proof = decision.get("proof") or {}
    if decision["proven"]:
        seconds = proof.get("seconds") if proof.get("status") == "proven" else None
        detail = "" if seconds is None else f" (confirmation solve: {seconds:.0f} s)"
        return ["", f"Solver: proven the best plan from its opening moves{detail}."]
    limit = proof.get("limit") if proof.get("status") in ("unproven", "worse") else None
    detail = "" if not limit else f", even at {limit} s"
    return ["", f"Solver: rough — the solve stopped on its time limit{detail}."]


def _checks(cur: dict) -> list[str]:
    """The week's checks, a bullet each, after the rest of the plan. Each is
    ``{"id", "text"}`` and the text already starts "Check:". A snapshot with
    none — every one written before they were kept — prints nothing."""
    checks = cur["decision"].get("checks") or []
    if not checks:
        return []
    return ["", *(f"- {_clean(check['text'])}" for check in checks)]


def _minutes_notes(cur: dict) -> list[str]:
    """The minutes the gaffer overruled, and those he only noted.

    The same two lists, in the same words, as the gameweek report's "The
    Gaffer's view": the last number he set for each player (``settled``), then
    the players whose latest number never reached a re-solve, under the
    heading that says so. A snapshot from before the unapplied list was kept
    prints only the first; one with neither prints nothing.
    """
    decision = cur["decision"]
    applied = settled(decision.get("adjustments") or [])
    # A player re-solved on and then adjusted once more is listed once, above.
    unspent = noted(decision.get("unapplied") or [], applied)
    out: list[str] = []
    if applied:
        out += ["", OVERRULED, ""]
        out += [
            f"- Set {name(cur, record['player_id'])}"
            f" to {record['expected_minutes']:.0f} mins — {_clean(record['reason'])}"
            for record in applied
        ]
    if unspent:
        out += ["", NOT_APPLIED, ""]
        out += [
            f"- {name(cur, record['player_id'])}"
            f" at {record['expected_minutes']:.0f} mins — {_clean(record['reason'])}"
            for record in unspent
        ]
    return out


def _provenance(cur: dict) -> list[str]:
    """``8 web searches. Decided by the gaffer.`` — whose pick this is.

    Said only when a gaffer ran: a solver-only run has nothing to attribute, and
    a snapshot from before the count was kept cannot say it."""
    decision = cur["decision"]
    source = decision.get("source") or SOLVER
    if source == SOLVER or decision.get("searches") is None:
        return []
    return ["", f"{searches_line(decision['searches'])}. {source_line(source)}"]


def _road_ahead(cur: dict) -> list[str]:
    """The chosen plan's later gameweeks, as the gameweek report prints them.

    One line per move, ``GW10: out Thomas (£4.0m), in Konsa (£4.7m) — 1 FT, no
    hit``, with the chip appended when the move plays one, and closed with the
    same advisory. A player on the path with no row is named by his id and
    given no price; a move without ``hits`` (a snapshot from before they were
    kept) leaves the spend clause off rather than guess it.

    The chip played this week opens the road, ``GW8: Free Hit (this week)``,
    read off the decision as every snapshot keeps it. A chosen plan marked
    stale shows none of its later weeks: they were planned around a chip this
    week that is not the one played, and one sentence says so instead.
    """
    chosen = cur["plans"][cur["chosen"]]
    path = chosen.get("path") or []
    weeks = chosen.get("weeks") or []
    played = chip(cur)
    now = [f"- GW{cur['gw']}: {chip_label(played)} (this week)"] if played != NO_CHIP else []
    if not path and not weeks:
        return [*now, *([""] if now else []), "No moves planned after this week."]
    if stale(chosen):
        sentence = NOT_REPLANNED.format(built_for=built_for(chosen.get("week1_chip")))
        return [*now, *([""] if now else []), sentence]
    if weeks:
        by_week = {move["gw"]: move for move in path}
        road = [f"- GW{week['gw']}: {_week_road(cur, by_week.get(week['gw']), week)}" for week in weeks]
        shown = {week["gw"] for week in weeks}
        road += [f"- GW{move['gw']}: {planned(cur, move)}" for move in path if move["gw"] not in shown]
    else:
        road = [f"- GW{move['gw']}: {planned(cur, move)}" for move in path]
    return [*now, *road, "", ADVISORY]


def _week_road(cur: dict, move: dict | None, week: dict) -> str:
    """One later week with its armband, as the gameweek report words it:
    the moves (or ``no moves``), then :func:`armband_tail` with the week's chip
    and, on a triple-captain week, the captain's opponents off his row."""
    moved = planned(cur, {**move, "chip": NO_CHIP}) if move is not None else ""
    played = (move.get("chip") or NO_CHIP) if move is not None else NO_CHIP
    return f"{moved or NO_MOVES} — " + armband_tail(
        week, played, lambda pid: name(cur, pid), _games(cur, week["captain"], week["gw"])
    )


def _games(cur: dict, pid: int, gw: int) -> str | None:
    """A man's opponents in ``gw`` off his row (``LEE(h)``), or None."""
    row = cur["players"].get(pid)
    games = row["f"].get(gw) if row is not None else None
    return games_text([tuple(game) for game in games]) if games else None


def tc_on(cur: dict, move: dict) -> str:
    """`` — Triple Captain on Haaland`` for a path move that plays the triple
    captain, when the snapshot kept that week's armband; nothing otherwise.
    The phone's week plan carries this and no other armband."""
    if move.get("chip") != TRIPLE_CAPTAIN:
        return ""
    week = next((w for w in cur["plans"][cur["chosen"]].get("weeks") or [] if w["gw"] == move["gw"]), None)
    if week is None:
        return ""
    return f" on {name(cur, week['captain'])}"


def planned(cur: dict, move: dict) -> str:
    parts = []
    if move["out"]:
        parts.append("out " + priced(cur, move["out"]))
    if move["in"]:
        parts.append("in " + priced(cur, move["in"]))
    moved = ", ".join(parts)
    if moved and "hits" in move:
        hits = move["hits"]
        free = max(0, len(move["in"]) - hits)
        cost = f"-{hits * HIT_POINTS} pts in hits" if hits else "no hit"
        moved += f" — {plural(free, 'FT')}, {cost}"
    played = chip_label(move["chip"]) if move.get("chip") not in (None, NO_CHIP) else ""
    if moved and played:
        return f"{moved} — {played}"
    return moved or played


def priced(cur: dict, pids: list[int]) -> str:
    return ", ".join(
        f"{row['n']} ({price(row['pr'])})" if (row := cur["players"].get(pid)) else name(cur, pid)
        for pid in pids
    )


def _table_head(cur: dict, recent: bool = False) -> list[str]:
    """The header and separator of a player table, one column a gameweek,
    and a ``Last 5`` column after Price when ``recent`` (:func:`_recent`)."""
    events = cur["events"]
    last5 = "Last 5 | " if recent else ""
    return [
        f"| | Player | Price | {last5}" + " | ".join(f"GW{gw}" for gw in events) + " | Total | Weighted |",
        "|---|---|---|" + ("---|" if recent else "") + "---|" * len(events) + "---|---|",
    ]


def _caption(recent: bool) -> str:
    return f"{WEIGHTED_CAPTION} {LAST5_CAPTION}" if recent else WEIGHTED_CAPTION


def _fielded(cur: dict) -> tuple[list[int], list[int]]:
    """The fifteen the squad table shows, as (XI, bench in sub order): the
    free hit's own on a free-hit week, the chosen plan's otherwise."""
    free_hit = cur.get("freehit")
    if free_hit:
        return list(free_hit["xi"]), [p for p in free_hit["squad"] if p not in free_hit["xi"]]
    return list(cur["xi"]), list(cur["bench"])


def _recent(cur: dict) -> bool:
    """Whether this snapshot's tables carry the Last 5 column.

    Decided once per snapshot, on the men its tables show (the fielded
    fifteen and the chosen plan's moves): a snapshot written before ``rm`` was
    kept has it on no row and renders exactly as it always did, and a week
    mixing old and new runs takes the current one's word, since the tables
    are only ever the current snapshot's.
    """
    xi, bench = _fielded(cur)
    plan = cur["plans"][cur["chosen"]]
    players = cur["players"]
    return any(
        "rm" in players.get(pid, {}) for pid in [*xi, *bench, *plan["in"], *plan["out"]]
    )


def _minutes_check(cur: dict) -> list[str]:
    """A bullet for each fielded man or incoming transfer listed fit who
    played 0 in his last match after playing regularly
    (:func:`aigaffer.recent.dropped`), headed ``Minutes check:``; nothing
    when there is nobody. A 5-match mean hides that 0, and the cause —
    dropped, rested, a knock nobody reported, a ban — is worth one search
    before he is started or bought."""
    xi, bench = _fielded(cur)
    incoming = cur["plans"][cur["chosen"]]["in"]
    players = cur["players"]
    # The men we keep in the table's order, then the men we buy.
    held = [(pid, "starting") for pid in [*_lineup(cur, xi), *bench] if pid not in incoming]
    out = []
    for pid, action in [*held, *((pid, "buying") for pid in incoming)]:
        row = players.get(pid)
        if row is not None and dropped(row.get("rm") or [], row["st"]):
            out.append(f"- {dropped_text(row['n'], row['rm'])} — check why before {action} him.")
    return [MINUTES_CHECK, *out] if out else []


def _transfers(cur: dict) -> list[str]:
    """Each move gets a table of its own.

    Markdown only reads rows as a table when a header and separator lead them,
    so a second pair's rows after a paragraph would show as raw pipes.
    """
    plan = cur["plans"][cur["chosen"]]
    if not plan["in"]:
        return ["No transfers this week."]
    reasons = {
        (item.get("out"), item.get("in")): item.get("reason")
        for item in _reasons(cur).get("transfers") or []
    }
    recent = _recent(cur)
    out: list[str] = []
    pairs = _pairs(cur)
    for gone, came in pairs:
        gap = cur["players"][came]["t"] - cur["players"][gone]["t"]
        plain_gap = window(cur, came) - window(cur, gone)
        out += [
            f"### {name(cur, gone)} → {name(cur, came)}",
            "",
            *_table_head(cur, recent),
            _player_row(cur, gone, "Out", recent),
            _player_row(cur, came, "In", recent),
            "",
            _caption(recent),
            "",
            f"{name(cur, came)} over {name(cur, gone)}: {gap:+.2f} weighted"
            f" ({plain_gap:+.2f} plain) over the window. "
            + _clean(reasons.get((gone, came)) or _fallback(cur)),
            "",
        ]
    if len(pairs) < max(len(plan["in"]), len(plan["out"])):
        # A legal plan swaps like for like, so this should never print; if it
        # does, say so rather than show fewer moves than were made.
        out += ["Note: a move could not be paired by position and is not shown.", ""]
    return out[:-1]


def _squad(cur: dict) -> list[str]:
    free_hit = cur.get("freehit")
    if free_hit:
        out = [
            "## Your free-hit team",
            "",
            f"Standing squad: {_names(cur, cur['squad'])}",
            "",
        ]
    else:
        out = ["## Your squad", ""]
    xi, bench = _fielded(cur)
    recent = _recent(cur)
    out += _table_head(cur, recent)
    # The XI by position, then the bench in the order the subs come on.
    out += [_player_row(cur, pid, "XI", recent) for pid in _lineup(cur, xi)]
    out += [_player_row(cur, pid, f"Bench {i}", recent) for i, pid in enumerate(bench, 1)]
    check = _minutes_check(cur)
    return [*out, "", *([*check, ""] if check else []), _caption(recent)]


def _lineup(cur: dict, xi: list[int]) -> list[int]:
    """The XI by position (goalkeeper to forward), the strongest weighted
    total first within one, as the squad table prints it."""
    return sorted(
        xi, key=lambda p: (_POSITION_ORDER.get(cur["players"][p]["p"], 9), -cur["players"][p]["t"], p)
    )


def captain_rivals(cur: dict) -> list[int]:
    """The men the armband could have gone to instead: the XI's other
    attackers, strongest plain window total first, at most :data:`RIVALS`.

    The vice is left out. He has his own line just above, total and all, and
    listing him again spends one of the two places on a man the reader has
    already been shown, where the next attacker is the comparison they have
    not.

    Public because the gaffer's writer is briefed on the same list the report
    prints, so a captain reason that weighs Saka against Haaland is weighing
    him against the man the reader sees beside him.
    """
    taken = {cur["captain"], cur.get("vice")}
    return sorted(
        (p for p in cur["xi"] if p not in taken and cur["players"][p]["p"] in _ATTACKERS),
        key=lambda p: (-window(cur, p), p),
    )[:RIVALS]


def _armbands(cur: dict) -> list[str]:
    reasons = _reasons(cur)
    captain, vice = cur["captain"], cur["vice"]
    totals = {pid: window(cur, pid) for pid in cur["xi"]}
    rivals = captain_rivals(cur)
    out = []
    # The writer gives one reason for the armbands, about the captain; the vice
    # is shown without one.
    for label, pid, key in (("Captain", captain, "captain"), ("Vice", vice, None)):
        if pid is None:
            continue
        line = f"- **{label}: {name(cur, pid)}** ({totals.get(pid, window(cur, pid)):.2f} over the window)"
        if key:
            line += f" — {_clean(reasons.get(key)) or _fallback(cur)}"
        out.append(line)
    if rivals:
        # Named for what they are ranked on: the plain sum over the window,
        # not the weighted total the planner decides transfers on.
        out.append(f"- {RIVALS_LABEL}: " + ", ".join(f"{name(cur, p)} ({totals[p]:.2f})" for p in rivals))
    return out or ["No armbands recorded."]


def _skipped(cur: dict) -> list[str]:
    rows = cur.get("skipped") or []
    if not rows:
        return ["Nothing to report."]
    notes = {
        item.get("id"): _clean(item.get("reason")) for item in _reasons(cur).get("skipped") or []
    }
    out = ["| Player | Instead of | Gap (weighted) | Price | Why not | Note |", "|---|---|---|---|---|---|"]
    for item in rows:
        out.append(
            f"| {name(cur, item['id'])} | {name(cur, item['replaces'])}"
            f" | {item['gap']:+.2f} | {item['price_diff'] / 10:+.1f}m | {item['tag']}"
            f" | {notes.get(item['id']) or ''} |"
        )
    return out


def _options(cur: dict) -> list[str]:
    out = ["| Plan | In | Out | Hits | xP | Net | |", "|---|---|---|---|---|---|---|"]
    for pid, plan in sorted(cur["plans"].items()):
        marks = []
        if pid == cur["chosen"]:
            marks.append("chosen")
        if plan.get("resolved"):
            marks.append("re-solved")
        # A stale plan's net was solved for a week nobody is playing.
        net = "not re-planned" if stale(plan) else f"{plan['net']:.2f}"
        out.append(
            f"| {pid} | {_names(cur, plan['in'])} | {_names(cur, plan['out'])}"
            f" | {plan['hits']} | {plan['xp']:.2f} | {net} | {', '.join(marks)} |"
        )
    return [*out, "", _prose(_reasons(cur).get("plan")) or _fallback(cur)]


def _chips(cur: dict) -> list[str]:
    decision = cur["decision"]
    played = chip(cur)
    out = [f"Chip played: {chip_label(played)}." if played != "none" else "No chip this week."]
    if played != "none":
        # A paragraph of its own, so the words keep their lines (see _prose).
        out += [
            "",
            _prose(_reasons(cur).get("chips") or decision.get("chip_justification"))
            or _fallback(cur),
        ]
    out += ["", "Points each chip would add this week:"]
    for kind, value in cur["chip_evs"].items():
        # The wildcard is the window's own comparison, and says so, as the
        # gameweek report's chip panel does (render.wildcard_ev).
        out.append(f"- {chip_label(kind)}: {chip_row(kind, value, cur.get('wildcard_ev'))}")
    if cur.get("calendar"):
        out += ["", "Calendar:"]
        out += [f"- {line}" for line in cur["calendar"]]
    return out


def chip_row(kind: str, value: object, wildcard: dict | None) -> str:
    """One chip's number for a record reader: the wildcard in its own units
    (:func:`~aigaffer.report.render.wildcard_ev`), the others to two places,
    and "unavailable" for a value the record holds none of."""
    if kind == "wildcard":
        return wildcard_ev(value, wildcard, places=2)
    return f"{value:+.2f}" if isinstance(value, (int, float)) else "unavailable"


# --- Cells and names --------------------------------------------------------


def _cell(row: dict, gw: int) -> str:
    """One gameweek's cell: ``LEE(h) 4.12``, a double joined with ``+``, a
    blank ``— 0.00``. Away opponents in lower case."""
    games = row["f"].get(gw) or []
    xp = row["x"].get(gw, 0.0)
    if not games:
        return f"— {xp:.2f}"
    text = "+".join(f"{opp if where == 'h' else opp.lower()}({where})" for opp, where in games)
    return f"{text} {xp:.2f}"


def _player_row(cur: dict, pid: int, tag: str, recent: bool = False) -> str:
    """One man's row; with ``recent``, his last five matches' minutes after
    the price (``90 90 90 90 0``), or a dash for a row that kept none."""
    row = cur["players"][pid]
    cells = " | ".join(_cell(row, gw) for gw in cur["events"])
    total = sum(row["x"].values())
    last5 = f" | {minutes_text(row['rm']) if row.get('rm') else NO_MINUTES}" if recent else ""
    return (
        f"| {tag} | {row['n']} ({row['p']}, {row['c']}) | {price(row['pr'])}{last5}"
        f" | {cells} | {total:.2f} | {row['t']:.2f} |"
    )


def window(cur: dict, pid: int) -> float:
    return round(sum(cur["players"][pid]["x"].values()), 2)


def name(snapshot: dict, pid: int | None) -> str:
    if pid is None:
        return "none"
    row = snapshot["players"].get(pid)
    return row["n"] if row else f"#{pid}"


def _names(snapshot: dict, pids: list[int]) -> str:
    return ", ".join(name(snapshot, p) for p in pids) or "none"


def _clean(text: str | None) -> str:
    """Free text made safe for a table cell or a one-line bullet: newlines
    become spaces and a pipe is escaped, since the gaffer's words and the API's
    news are not ours to keep from breaking the table around them. A slot that
    is a paragraph of its own takes :func:`_prose` instead, which keeps lines."""
    return (text or "").replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _prose(text: str | None) -> str:
    """The gaffer's words as a block of markdown of their own, lines kept.

    For the slots that are paragraphs and not table cells: the rationale, the
    reason under the options, the reason for a chip. His rationale is written
    under three labels with bullets beneath them, and :func:`_clean` — right
    for a cell, where a newline would end the row — flattened the GW8 one into
    a single paragraph nobody could read. Here the line breaks stay, a ``- ``
    bullet stays a bullet, and each of the :data:`RATIONALE_LABELS` on a line
    of its own becomes a bold line with a blank either side: without the
    blanks a markdown reader runs a label into the text under it, and a label
    straight after a bullet into that bullet.

    The text is otherwise his, and is kept from faking our structure the way
    the gameweek report's "The Gaffer's view" keeps it (``_prose`` in
    :mod:`aigaffer.report.render`): a hash opening a line is escaped, so it
    cannot open a section of ours. This document has tables beside its prose,
    so every pipe is escaped too — a pipe at a line's start is a table row,
    and one mid-line can be the header of one — and so is a line of only
    dashes or equals signs, which would turn the sentence above it into a
    heading. On GitHub each escape renders as the character it escapes.

    Runs of blank lines collapse to one, and blanks at either end are
    dropped, so the block sits in the slot the caller gives it.
    """
    out: list[str] = []
    for line in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        label = line.strip().rstrip(":").strip()
        if label in RATIONALE_LABELS:
            out += ["", f"**{label}**", ""]
        else:
            out.append(_unforged(line))
    block: list[str] = []
    for line in out:
        if line.strip() or (block and block[-1].strip()):
            block.append(line if line.strip() else "")
    while block and not block[-1].strip():
        block.pop()
    return "\n".join(block)


def _unforged(line: str) -> str:
    """One line of his, unable to open a heading or a table of ours."""
    line = line.replace("|", "\\|")
    body = line.lstrip()
    indent = line[: len(line) - len(body)]
    if body.startswith("#") or (body and set(body.rstrip()) in ({"-"}, {"="})):
        return f"{indent}\\{body}"
    return line


def _reasons(cur: dict) -> dict:
    """The gaffer's per-slot words, ``{}`` where the run kept none."""
    return cur.get("reasons") or {}


def _fallback(cur: dict) -> str:
    """What a prose slot says with no words to put in it."""
    source = cur["decision"].get("source") or ""
    return REASON_UNAVAILABLE if source.startswith("manager") else NO_GAFFER
