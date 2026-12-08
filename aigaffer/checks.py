"""Checks on a finished decision: things worth a second look, printed beside it.

Run once the decision is final and any re-plan is done. Each check reads the
plan that is being reported, the chip being played and the gaffer's own words,
and says ``Check: …`` when something does not add up:

* **C1** — a chip that expires inside the window and has no week planned for
  it, when the calendar saw no better week or the solver's own plan had one.
* **C2** — the plan's net was built around a chip this week that is not being
  played, and nobody re-planned it. With no gaffer decision, a line also says
  when the week was re-planned without the solver's chip.
* **C6** — the gaffer's reasons against the decision: a chip he never mentions,
  a chip week the plan does not have, a captain or a starter the lineup does
  not field.

The lines are printed and recorded, never sent back to the gaffer, so they can
neither loop nor block a run. Each check is wrapped on its own: one that fails
is skipped with a log line and the rest still run.
"""

import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aigaffer.chips import BENCH_BOOST, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD
from aigaffer.report.render import NO_CHIP, chip_label, net_is_current, plan_weeks, planned_week
from aigaffer.solver.calendar import CalendarEntry, ChipCalendar
from aigaffer.solver.lineup import ChipEvs, Lineup
from aigaffer.solver.optimizer import Plan

if TYPE_CHECKING:
    from aigaffer.executed import Executed

# Below this a chip left unplanned is not worth a line: there is nothing in it.
WORTH_A_LINE = 0.5
# The most role lines C6 prints, so a long rationale cannot bury the report.
MAX_ROLE_LINES = 3

# Every way a person writes each chip, after _spoken: full names may take an
# ending ("wildcarding"), abbreviations must stand alone.
_CHIP_WORDS = {
    BENCH_BOOST: (r"\bbench boost", r"\bbb\b"),
    TRIPLE_CAPTAIN: (r"\btriple captain", r"\btc\b"),
    FREE_HIT: (r"\bfree hit", r"\bfh\b"),
    WILDCARD: (r"\bwild ?card", r"\bwc\b"),
}
# A sentence with any of these is a condition or a comparison, not a claim.
_HEDGES = re.compile(
    r"\b(if|unless|should|would|could|might|may|whether|instead|rather|over|not"
    r"|considered|alternative)\b|n['’]t",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])(?:\s+|$)|\n")
_GAMEWEEK = re.compile(r"\bGW\s?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Check:
    """One line under the decision: which check said it, and what it said."""

    id: str
    text: str

    def record(self) -> dict:
        return {"id": self.id, "text": self.text}


def run_checks(
    *,
    event: int,
    window_end: int,
    choice: Plan,
    chip: str,
    executed: "Executed | None",
    solver_choice: Plan,
    solver_chip: str,
    calendar: ChipCalendar | None,
    chips: ChipEvs,
    wildcard_raw: float | None,
    rationale: str,
    chip_justification: str,
    lineup: Lineup,
    names: dict[int, str],
    squad: Iterable[int],
    fallback_replanned: bool = False,
) -> list[Check]:
    """Every check's lines, in the order C2, C1, C6, then the fallback line.

    ``choice`` is the plan reported and ``chip`` the chip played; ``lineup`` is
    the team fielded (the free-hit eleven on a free-hit week) and ``squad`` the
    ids whose names C6 may read. Never raises: a check that fails is skipped.
    """
    text = f"{rationale}\n{chip_justification}"
    runs: list[tuple[str, Callable[[], list[str]]]] = [
        ("C2", lambda: _c2(choice=choice, chip=chip, executed=executed)),
        ("C1", lambda: _c1(
            event=event, window_end=window_end, choice=choice, chip=chip,
            executed=executed, solver_choice=solver_choice, solver_chip=solver_chip,
            calendar=calendar, chips=chips, wildcard_raw=wildcard_raw,
        )),
        ("C6", lambda: _c6(
            text=text, event=event, choice=choice, chip=chip, executed=executed,
            solver_chip=solver_chip, lineup=lineup, names=names, squad=list(squad),
        )),
        ("C2", lambda: _fallback(solver_chip=solver_chip, replanned=fallback_replanned)),
    ]
    found: list[Check] = []
    for check_id, check in runs:
        try:
            found.extend(Check(check_id, line) for line in check())
        except Exception as error:  # a check is advice; it never stops a run
            print(f"checks: {check_id} skipped: {type(error).__name__}")
    return found


# C1


def _c1(
    *,
    event: int,
    window_end: int,
    choice: Plan,
    chip: str,
    executed: "Executed | None",
    solver_choice: Plan,
    solver_chip: str,
    calendar: ChipCalendar | None,
    chips: ChipEvs,
    wildcard_raw: float | None,
) -> list[str]:
    """A chip that expires inside the window with no week planned for it.

    Said only when the calendar priced no window week above nothing for it, or
    the solver's own plan had a week: otherwise the calendar's "saved for" line
    already says where it is going.
    """
    if calendar is None or calendar.fell_back:
        return []
    window = range(event, window_end + 1)
    weeks, fallback = plan_weeks(choice, chip, event, executed)
    solver_weeks, solver_fallback = plan_weeks(solver_choice, solver_chip, event, executed)
    # A plan not re-planned after its chip was overruled names no later week
    # for any chip (plan_weeks), and C2 already says so: only the chip it was
    # built for, which nothing now plays, is still worth a line of its own.
    stale_for = (
        None if net_is_current(choice, chip, executed) else choice.path.week1_chip
    )
    lines = []
    for entry in calendar.entries:
        held = entry.held
        if held.stop_event > window_end or not any(held.allows(w) for w in window):
            continue
        if stale_for is not None and held.chip != stale_for:
            continue
        if planned_week(held, weeks, fallback) is not None:
            continue
        solver_had = planned_week(held, solver_weeks, solver_fallback)
        if not (_no_bar(entry, window) or solver_had is not None):
            continue
        if _too_small(entry, chips, wildcard_raw):
            continue
        had = f" (the solver had GW{solver_had})" if solver_had is not None else ""
        lines.append(
            f"Check: the {chip_label(held.chip)} expires after GW{held.stop_event}"
            f" and no week is planned for it{had}."
        )
    return lines


def _no_bar(entry: CalendarEntry, window: range) -> bool:
    """Whether every window week the chip may be played in has a bar of 0. A
    week with no bar is not a bar of 0."""
    weeks = [w for w in window if entry.held.allows(w)]
    return all(entry.bars.get(w) == 0 for w in weeks)


def _too_small(entry: CalendarEntry, chips: ChipEvs, wildcard_raw: float | None) -> bool:
    """Whether the chip is worth too little for a line: the better of this
    week's value and the calendar's. A wildcard nobody could price is never too
    small."""
    if entry.held.chip == WILDCARD:
        return wildcard_raw is not None and wildcard_raw < WORTH_A_LINE
    value = getattr(chips, entry.held.chip)
    if entry.value is not None:
        value = max(value, entry.value)
    return value < WORTH_A_LINE


# C2


def _c2(*, choice: Plan, chip: str, executed: "Executed | None") -> list[str]:
    """The plan's net and path assumed a chip this week that is not played."""
    if net_is_current(choice, chip, executed):
        return []
    assumed = chip_label(choice.path.week1_chip)
    return [
        f"Check: the plan was built for a {assumed} this week, which isn't being played,"
        " and was not re-planned; its net and road ahead are not shown."
    ]


def _fallback(*, solver_chip: str, replanned: bool) -> list[str]:
    """With no gaffer, the solver's chip this week was left to the owner."""
    if not replanned:
        return []
    return [
        f"Check: the solver's plan played the {chip_label(solver_chip)} this week;"
        " with no gaffer decision the chip is left to you, so the week was re-planned"
        " without it."
    ]


# C6


def _c6(
    *,
    text: str,
    event: int,
    choice: Plan,
    chip: str,
    executed: "Executed | None",
    solver_chip: str,
    lineup: Lineup,
    names: dict[int, str],
    squad: list[int],
) -> list[str]:
    """The gaffer's reasons against the decision he made."""
    claims = [s for s in _sentences(text) if not _HEDGES.search(s)]
    lines = []
    if solver_chip != NO_CHIP and solver_chip not in _chips_named(text):
        lines.append(
            f"Check: the gaffer's reasons never mention the solver's {chip_label(solver_chip)} this week."
        )
    weeks = plan_weeks(choice, chip, event, executed)[0]
    for sentence in claims:
        line = _chip_week(sentence, event, weeks)
        if line is not None:
            lines.append(line)
    players = _unique_names(names, squad + lineup.xi + lineup.bench)
    roles: list[str] = []
    for sentence in claims:
        roles.extend(_roles(sentence, lineup, players, names))
    lines.extend(_unique(roles)[:MAX_ROLE_LINES])
    return _unique(lines)


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def _spoken(text: str) -> str:
    """Text as a chip match reads it: lower case, one kind of gap."""
    return " ".join(text.replace("_", " ").replace("-", " ").lower().split())


def _chips_named(text: str) -> set[str]:
    spoken = _spoken(text)
    return {
        kind
        for kind, patterns in _CHIP_WORDS.items()
        if any(re.search(pattern, spoken) for pattern in patterns)
    }


def _chip_week(sentence: str, event: int, weeks: dict[str, int]) -> str | None:
    """A sentence putting one chip in one week the plan does not play it in.
    A week already gone is history, not a plan.

    Naming a chip and a week in one sentence is not enough: "the Free Hit is
    still available until GW19" or "the solver had the Free Hit in for this
    week, so its plan from GW16 on will be redone" put the chip in no week.
    The chip has to sit beside the week, either "Free Hit in GW16" (also
    "for" or "on", with "chip" or "the" allowed between) or "a GW16 Free Hit"."""
    kinds = _chips_named(sentence)
    said = {int(gw) for gw in _GAMEWEEK.findall(sentence)}
    if len(kinds) != 1 or len(said) != 1:
        return None
    (kind,), (week,) = kinds, said
    if week < event or week not in _weeks_beside(_spoken(sentence), kind):
        return None
    planned = weeks.get(kind)
    if planned == week:
        return None
    label = chip_label(kind)
    if planned is None:
        return f"Check: the reasons put the {label} in GW{week}; the plan has no week for it."
    return f"Check: the reasons put the {label} in GW{week}; the plan has it in GW{planned}."


def _weeks_beside(spoken: str, kind: str) -> set[int]:
    """Every week the spoken sentence sets right beside a name for the chip."""
    weeks = set()
    for chip in _CHIP_WORDS[kind]:
        for form in (
            rf"{chip}(?:\s+chip)?\s+(?:in|for|on)\s+(?:the\s+)?gw\s?(\d+)",
            rf"gw\s?(\d+)(?:['’]s)?\s+{chip}",
        ):
            weeks.update(int(gw) for gw in re.findall(form, spoken))
    return weeks


def _unique_names(names: dict[int, str], squad: list[int]) -> dict[str, int]:
    """Each squad web_name the reasons may name, to its player; a name two
    squad players share names neither."""
    ids = sorted({pid for pid in squad if names.get(pid)})
    count = Counter(names[pid] for pid in ids)
    return {names[pid]: pid for pid in ids if count[names[pid]] == 1}


def _roles(sentence: str, lineup: Lineup, players: dict[str, int], names: dict[int, str]) -> list[str]:
    """Every role the sentence gives a squad player that the lineup does not."""
    lines = []
    for name, pid in players.items():
        for role in _roles_given(sentence, name):
            line = _contradiction(role, name, pid, lineup, names)
            if line is not None:
                lines.append(line)
    return lines


def _roles_given(sentence: str, name: str) -> list[str]:
    """The roles ``sentence`` gives the player called ``name``: captain, vice,
    start or bench. The name is matched whole and case-sensitive; the words
    around it in any case. "Triple captain NAME" is a chip, not an armband."""
    who = rf"(?<!\w){re.escape(name)}(?!\w)"
    roles = []
    for match in re.finditer(
        rf"{who}\s+(?i:is|as)\s+(?i:(?:the|my)\s+)?(?i:(vice[- ]captain|captain|vice))(?!\w)", sentence
    ):
        roles.append("captain" if match.group(1).lower() == "captain" else "vice")
    for match in re.finditer(rf"(?<![\w-])(?i:(triple[- ]|vice[- ])?captain)\s+{who}", sentence):
        before = (match.group(1) or "").lower()
        if not before.startswith("triple"):
            roles.append("vice" if before else "captain")
    if re.search(rf"(?<![\w-])(?i:start|starts|starting)\s+{who}|{who}\s+(?i:starts)(?!\w)", sentence):
        roles.append("start")
    if re.search(rf"(?<![\w-])(?i:bench|benching)\s+{who}|{who}\s+(?i:on\s+the\s+bench)(?!\w)", sentence):
        roles.append("bench")
    return roles


def _contradiction(role: str, name: str, pid: int, lineup: Lineup, names: dict[int, str]) -> str | None:
    if role in ("captain", "vice"):
        actual = lineup.captain if role == "captain" else lineup.vice
        if pid == actual:
            return None
        return f"Check: the reasons name {name} as {role}; the {role} is {names.get(actual, f'player {actual}')}."
    if role == "start":
        if pid in lineup.xi:
            return None
        where = "is on the bench" if pid in lineup.bench else "is not in the eleven"
        return f"Check: the reasons start {name}, who {where}."
    if pid in lineup.bench:
        return None
    where = "starts" if pid in lineup.xi else "is not on the bench"
    return f"Check: the reasons bench {name}, who {where}."


def _unique(lines: list[str]) -> list[str]:
    return list(dict.fromkeys(lines))
