"""The scorecard as it is read: a page, its charts, and a block of the README.

Everything here is drawn from the scorecard's own file (:mod:`aigaffer.scorecard`)
and nothing else, so the same weeks are the same bytes on either scheduler and a
page that failed to draw is drawn by the next quiet tick.

Written for someone who has never seen the code and knows no statistics: what is
happening first, in three lines, then the decisions, then the detail. "The team"
is the one that was entered, which is not always the one advised.
"""

from math import ceil, floor, log10, sqrt
from pathlib import Path
from xml.sax.saxutils import escape

from aigaffer.chips import BENCH_BOOST, FREE_HIT, TRIPLE_CAPTAIN, WILDCARD
from aigaffer.scorecard import (
    BETTER,
    LEANING_BETTER,
    LEANING_WORSE,
    MEASURES,
    MIN_WEEKS,
    MOVED_MINUTES,
    NO_DIFFERENCE,
    REASONS,
    TOO_EARLY,
    WORSE,
    Standing,
    standing,
    write_if_changed,
)
from aigaffer.solver.optimizer import WINDOW

PAGE_DIR = "scorecard"
PAGE = "README.md"
START, END = "<!-- scorecard:start -->", "<!-- scorecard:end -->"

# Each measure as (what is judged, what it is set against, how "better" is put,
# how "worse" is).
WORDS = {
    "points": ("The team", "the average manager", "", ""),
    "transfers": (
        "Transfers", "making none",
        "its transfers beat making none", "its transfers did worse than making none",
    ),
    "captain_premium": (
        "Captain", "the priciest attacker in the squad",
        "its captains beat the priciest attacker", "its captains did worse than the priciest attacker",
    ),
    "captain_planner": (
        "Captain", "the planner's captain",
        "its captains beat the planner's", "its captains did worse than the planner's",
    ),
    "gaffer_planner": (
        "The gaffer's changes", "the planner left alone",
        "the gaffer's changes beat the planner left alone",
        "the gaffer's changes did worse than the planner left alone",
    ),
    "eleven": (
        "The eleven", "its projected points",
        "the eleven scores more than it is projected to",
        "the eleven scores less than it is projected to",
    ),
    "minutes_ninety": (
        "Minutes calls", "saying 90 for everyone",
        "the gaffer's minutes calls are nearer than saying 90 for everyone",
        "the gaffer's minutes calls are further out than saying 90 for everyone",
    ),
    "minutes_model": (
        "Minutes calls", "the model's own minutes",
        "the gaffer's minutes calls are nearer than the model's",
        "the gaffer's minutes calls are further out than the model's",
    ),
}
# The table at the top; the others are under "More detail".
DECISIONS = ("transfers", "captain_premium", "captain_planner", "gaffer_planner")

PLAIN = {
    BETTER: "**Yes, better**",
    WORSE: "**Yes, worse**",
    LEANING_BETTER: "Leaning better",
    LEANING_WORSE: "Leaning worse",
    NO_DIFFERENCE: "Not proven either way",
    TOO_EARLY: "Too early",
}
CHIPS = {
    BENCH_BOOST: ("Bench Boost", "the same team without the chip"),
    TRIPLE_CAPTAIN: ("Triple Captain", "the same team without the chip"),
    FREE_HIT: ("Free Hit", "the usual squad that week"),
    WILDCARD: ("Wildcard", ""),
}
DIFFERENCES = {
    "squad": "Different players",
    "eleven": "A different eleven",
    "captain": "A different captain",
    "vice": "A different vice-captain",
    "bench": "The bench in another order",
}

# The chance that at least one of the eight comparisons is called proven by luck
# alone, looked at every week from the eighth: simulated, 40,000 seasons of
# weeks with no real difference, the eight taken as unrelated.
FALSE_FLAG = {24: 31, 38: 39}

# A range from fewer weeks than this is so wide that it would flatten the rest.
CHART_WEEKS = 5
MINUTES_WEEKS = 3


# --- numbers and words ---------------------------------------------------------


def _signed(value: float, places: int = 0) -> str:
    text = f"{abs(value):,.{places}f}"
    if float(text.replace(",", "")) == 0:
        return text
    return ("+" if value > 0 else "−") + text


def _whole(value: float) -> str:
    """A total of points: whole when it is one."""
    return _signed(value, 0 if float(value).is_integer() else 1)


def _count(n: float, noun: str) -> str:
    return f"{n:,} {noun}" if n == 1 else f"{n:,} {noun}s"


def _list(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _weeks_named(gws: list[int]) -> str:
    """``gws``, in order, with three or more in a row named by their ends."""
    runs: list[list[int]] = []
    for gw in gws:
        if runs and gw == runs[-1][-1] + 1:
            runs[-1].append(gw)
        else:
            runs.append([gw])
    names = []
    for run in runs:
        names += (
            [f"GW{run[0]} to GW{run[-1]}"] if len(run) > 2 else [f"GW{gw}" for gw in run]
        )
    return _list(names)


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


class _Season:
    """The book's weeks, and the sums every part of the page takes from them."""

    def __init__(self, book: dict) -> None:
        self.all = {int(gw): week for gw, week in sorted(book["weeks"].items(), key=lambda w: int(w[0]))}
        # A week with no team entered is not one of the team's weeks.
        self.weeks = {gw: week for gw, week in self.all.items() if "points" in week["diff"]}
        # A hole is a week still being asked about: the last week scored is
        # known, and every one before it was final too.
        self.unscored = [gw for gw in range(1, max(self.all, default=0)) if gw not in self.all]

    def values(self, measure: str) -> list[float]:
        return [w["diff"][measure] for w in self.weeks.values() if measure in w["diff"]]

    def standing(self, measure: str) -> Standing | None:
        return standing(self.values(measure))

    def total(self, key: str) -> int:
        return sum(week[key] for week in self.weeks.values())

    @property
    def last(self) -> int:
        return max(self.weeks)

    def kept(self, key: str) -> dict[int, dict]:
        return {gw: week[key] for gw, week in self.weeks.items() if week.get(key)}


# --- the sentences -------------------------------------------------------------


def _doing(season: _Season) -> str:
    team, average = season.total("net"), season.total("average")
    ahead = team - average
    if ahead == 0:
        gap = "**level with**"
    else:
        gap = f"**{_count(abs(ahead), 'point')} {'ahead' if ahead > 0 else 'behind'}**"
        gap += " of" if ahead > 0 else ""
    return (
        f"After GW{season.last}, the team is {gap} the average manager"
        f" ({team:,} to {average:,})."
    )


NONE_PROVEN = "None of the bot's decisions is proven good or bad yet."


def _proven(season: _Season) -> str:
    found = []
    for measure in MEASURES[1:]:
        stands = season.standing(measure)
        if stands is None or stands.verdict not in (BETTER, WORSE):
            continue
        _, _, better, worse = WORDS[measure]
        words = better if stands.verdict == BETTER else worse
        # The minutes section counts by the call and this by the week, and two
        # figures for one thing are a puzzle: no figure here.
        by = "" if measure.startswith("minutes") else f", by {abs(stands.mean):.1f} points a week"
        found.append(words + by)
    words = "; ".join(found) + "." if found else NONE_PROVEN
    team = season.standing("points")
    # Said apart: the team is not only the bot's doing.
    if team.verdict == BETTER:
        return f"The team's lead over the average manager looks like more than luck. {_capital(words)}"
    if team.verdict == WORSE:
        return f"The team's gap to the average manager looks like more than bad luck. {_capital(words)}"
    return words


def _capital(words: str) -> str:
    return words[0].upper() + words[1:]


def _watch(season: _Season) -> str:
    """The decision nearest to an answer: the one whose average is the largest
    part of what luck alone could make it."""
    nearest = []
    for measure in DECISIONS:
        stands = season.standing(measure)
        if stands is None or stands.weeks < CHART_WEEKS or stands.verdict in (BETTER, WORSE):
            continue
        half = stands.high - stands.mean
        nearest.append((abs(stands.mean) / half if half else 0.0, measure, stands))
    if not nearest:
        return f"It takes {MIN_WEEKS} weeks before a decision can be judged at all."
    _, measure, stands = max(nearest, key=lambda found: found[0])
    what, against, *_ = WORDS[measure]
    short = f" It needs at least {MIN_WEEKS} weeks." if stands.weeks < MIN_WEEKS else ""
    return (
        f"{what} against {against} is the closest to an answer:"
        f" {_whole(stands.total)} over {stands.weeks} weeks, which could still be luck.{short}"
    )


def _unscored(season: _Season) -> str:
    if not season.unscored:
        return ""
    return (
        f"{_weeks_named(season.unscored)}: not scored yet, because the numbers couldn't be"
        " fetched or didn't add up. The totals here leave"
        f" {'it' if len(season.unscored) == 1 else 'them'} out."
    )


def _decision_rows(season: _Season, measures: tuple[str, ...], full: bool) -> list[list[str]]:
    rows = []
    for measure in measures:
        what, against, *_ = WORDS[measure]
        stands = season.standing(measure)
        if stands is None:
            rows.append([what, against, "no weeks yet", *["–"] * (2 if full else 1), "Too early"])
            continue
        ranged = (
            "–"
            if stands.low is None
            else f"{_signed(stands.mean, 1)} ({_signed(stands.low, 1)} to {_signed(stands.high, 1)})"
        )
        rows.append([
            what,
            against,
            _whole(stands.total),
            *([ranged] if full else []),
            f"{stands.differed} of {stands.weeks}",
            PLAIN[stands.verdict],
        ])
    return rows


def _picture(name: str, alt: str, where: str = "") -> str:
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="{where}{name}-dark.svg">\n'
        f'  <img alt="{escape(alt, {chr(34): "&quot;"})}" src="{where}{name}-light.svg">\n'
        "</picture>"
    )


# --- the README's block --------------------------------------------------------


def block(book: dict, state: str) -> str:
    """What the README says, between its markers. ``state`` is the state
    directory as the README links to it."""
    season = _Season(book)
    where = f"{state}/{PAGE_DIR}/"
    if not season.weeks:
        return ""
    parts = [
        "## How is it doing?",
        f"{_doing(season)} {_sentence(_proven(season))}",
        _picture("points", _points_alt(season), where),
        _table(
            ["", "Compared with", "Points so far", "Weeks the score differed", "Proven?"],
            _decision_rows(season, ("points", *DECISIONS), full=False),
        ),
        "The **planner** is the maths that picks the plan. The **gaffer** is the Claude agent"
        " that reads the news and may change it. \"The team\" is the one entered, which isn't"
        " always the one advised.",
        _unscored(season),
        f"[The full scorecard]({where}{PAGE}) has the ranges, the chips, the projections and"
        " every week.",
    ]
    return "\n\n".join(part for part in parts if part)


def _sentence(words: str) -> str:
    return words if NONE_PROVEN in words else "Proven so far: " + words


# --- the page ------------------------------------------------------------------


def full_page(book: dict) -> str:
    """The whole page, as Markdown."""
    season = _Season(book)
    if not season.weeks:
        return "# How is it doing?\n\nNo week has been scored yet.\n"
    drawn = {name.rsplit("-", 1)[0] for name in charts(book)}
    parts = [
        "# How is it doing?",
        "\n".join([
            f"- **The team:** {_doing(season)}",
            f"- **Proven so far:** {_proven(season)}",
            f"- **What to watch:** {_watch(season)}",
        ]),
        _unscored(season),
        _picture("points", _points_alt(season)),
        *_advice(season),
        *_decisions(season, "decisions" in drawn),
        *_chips(season),
        "## More detail",
        *_projections(season, "eleven" in drawn),
        *_minutes(season, "minutes" in drawn),
        *_every_week(season),
        "### How it is worked out",
        "Each finished week's scores are set once, when its points are final. Both sides of every"
        " comparison start from the same squad and get the game's automatic substitutions."
        " Everything set against the result was saved before the deadline. A week that can't"
        " be compared fairly is left out and listed above, never guessed.",
        "This page only looks back. Nothing on it is fed into the next decision.",
    ]
    return "\n\n".join(part for part in parts if part) + "\n"


def _advice(season: _Season) -> list[str]:
    known = {gw: w for gw, w in season.weeks.items() if w["advised"] is not None}
    parts = ["## Was it the team as advised?"]
    differed = [
        f"- {words}: {_weeks_named(gws)}"
        for kind, words in DIFFERENCES.items()
        if (gws := [gw for gw, week in season.weeks.items() if kind in (week["differs"] or ())])
    ]
    unknown = [gw for gw, week in season.weeks.items() if week["differs"] is None]
    parts.append(
        ("Not always. This is where it differed:" if differed else "Yes, every week on record.")
        + (f" The records can't say for {_weeks_named(unknown)}." if unknown else "")
    )
    if differed:
        parts.append("\n".join(differed))
    if known:
        fielded = sum(week["net"] for week in known.values())
        advised = sum(week["advised"] for week in known.values())
        average = sum(week["average"] for week in known.values())
        gap = advised - fielded
        verdict = (
            "the same" if gap == 0 else f"{abs(gap):,} {'more' if gap > 0 else 'fewer'}"
        )
        since = min(known)
        whole = len(known) == sum(gw >= since for gw in season.weeks)
        over = f"Since GW{since}" + ("" if whole else f", in the {len(known)} weeks that can be compared")
        parts.append(
            f"{over}, the team has scored {fielded:,} points ({_signed(fielded - average)} against"
            f" the average). The advised team would have scored {advised:,}"
            f" ({_signed(advised - average)}): {verdict}."
        )
    parts.append("The decisions below are the bot's advice, whatever was entered.")
    return parts


def _decisions(season: _Season, drawn: bool) -> list[str]:
    moved = [w for w in season.weeks.values() if "transfers" in w["diff"]]
    with_transfer = sum(bool(week["moves"]) for week in moved)
    parts = [
        "## Are its decisions any good?",
        "Each decision is scored against a simple alternative. Above zero means the bot's choice"
        " did better.",
        _table(
            ["Decision", "Compared with", "Total so far", "A week (likely range)",
             "Weeks the score differed", "Proven?"],
            _decision_rows(season, ("points", *DECISIONS), full=True),
        ),
    ]
    if drawn:
        parts.append(_picture("decisions", _decisions_alt(season)))
    parts += [
        "**The likely range** is where the true weekly difference probably sits: if it includes"
        " zero, this could be luck. A decision is called proven only when the whole range is on"
        f" one side of zero and there are at least {MIN_WEEKS} weeks. (It is a 99% range."
        " \"Leaning\" means that a 95% range would leave zero out and this one doesn't.)",
        f"**A \"yes\" can still be wrong.** This page checks {len(MEASURES)} comparisons every week,"
        " so luck gets many chances. If nothing here made any real difference, there would still"
        f" be about a {FALSE_FLAG[24]}% chance of at least one false \"yes\" by GW24, and"
        f" {FALSE_FLAG[38]}% by GW38. The true chance is lower, because some comparisons overlap.",
        "**The planner** is the maths that picks a plan. **The gaffer** is the Claude agent that"
        " reads the news and may change it.",
    ]
    if moved:
        parts.append(
            f"**About transfers:** {with_transfer} of the {len(moved)} weeks had a transfer."
            " Two things pull this number in opposite directions. One week undersells a transfer,"
            " since a player is bought for several. But making none would have kept a free"
            f" transfer, which the bot itself values at {min(WINDOW.ft_values):g} to"
            f" {max(WINDOW.ft_values):g} points, and that isn't taken off."
        )
    return parts


def _chips(season: _Season) -> list[str]:
    played = season.kept("chip")
    if not played:
        return []
    rows = []
    for gw, chip in played.items():
        name, against = CHIPS.get(chip["name"], (chip["name"], ""))
        if chip["gain"] is not None:
            rows.append([name, f"GW{gw}", _signed(chip["gain"]), against])
        else:
            why = (
                "one week can't judge it" if chip["name"] == WILDCARD else "the records can't say"
            )
            rows.append([name, f"GW{gw}", "–", why])
    return [
        "## Chips",
        "What each chip the bot advised added that week. Each is played once or twice a season,"
        " so there is no verdict.",
        _table(["Chip", "Week", "Points added", "Compared with"], rows),
    ]


def _ranged(stands: Standing) -> str:
    if stands.low is None:
        return ""
    return f", likely range {_signed(stands.low, 1)} to {_signed(stands.high, 1)}"


def _projections(season: _Season, drawn: bool) -> list[str]:
    elevens, pools = season.kept("eleven"), season.kept("pool")
    parts = ["### Projected points"]
    stands = season.standing("eleven")
    if stands is not None:
        n = len(elevens)
        projected = sum(week["projected"] for week in elevens.values())
        got = sum(week["scored"] for week in elevens.values())
        subs = sum(week["subs"] for week in elevens.values())
        parts.append(
            f"Over {_count(n, 'week')} the advised elevens were projected {projected:,.0f} points"
            f" and scored {got:,}: {_signed(stands.mean, 1)} a week{_ranged(stands)}."
            f" {PLAIN[stands.verdict].replace('*', '')}. With automatic substitutes they scored"
            f" {subs:,} ({_signed((subs - projected) / n, 1)} a week). No captain is counted."
        )
        if drawn:
            parts.append(_picture("eleven", "The advised eleven, projected and scored, by week"))
    if pools:
        def average(key: str) -> float:
            return sum(pool[key] for pool in pools.values()) / len(pools)

        parts.append(
            f"Across every player projected, not just the eleven, the projections are"
            f" {abs(average('bias')):.2f} points a player too"
            f" {'low' if average('bias') >= 0 else 'high'} on average. **How well they rank the"
            " players** (1 is perfect, 0 is no better than chance):"
            f" {average('order'):.2f} for everyone, but {average('order_played'):.2f} among those"
            " who played. Much of the first number is knowing who won't play."
        )
        fpl = [pool["fpl"] for pool in pools.values() if pool["fpl"]]
        if fpl:
            ours = sum(week["ours"] for week in fpl) / len(fpl)
            theirs = sum(week["order"] for week in fpl) / len(fpl)
            parts.append(
                f"FPL's own forecast ranks the same players at {theirs:.2f}, and the bot's at"
                f" {ours:.2f}, over {_count(len(fpl), 'week')}."
            )
    return parts if len(parts) > 1 else [*parts, "No projections saved yet."]


def _minutes(season: _Season, drawn: bool) -> list[str]:
    calls = season.kept("calls")
    parts = ["### Minutes calls"]
    if not calls:
        return [*parts, "None scored yet."]
    n = sum(week["n"] for week in calls.values())
    miss = sum(week["miss"] for week in calls.values()) / n
    ninety = sum(week["ninety"] for week in calls.values()) / n
    parts.append(
        "The gaffer can say how long a player will be on the pitch."
        f" Over {_count(n, 'call')}, the gaffer was out by {miss:.1f} minutes on average;"
        f" saying 90 every time would have been out by {ninety:.1f}."
    )
    with_model = [week for week in calls.values() if week["model_n"]]
    if not with_model:
        parts.append(
            "The model's own minutes for the same players were first saved in GW16, so that"
            " comparison starts there."
        )
    else:
        count = sum(week["model_n"] for week in with_model)
        own = sum(week["own"] for week in with_model) / count
        model = sum(week["model"] for week in with_model) / count
        parts.append(
            f"On the {_count(count, 'call')} where the model's own minutes were saved, the gaffer"
            f" was out by {own:.1f} and the model by {model:.1f}."
        )
    parts += _split_calls(season)
    if drawn:
        parts.append(_picture("minutes", "How far out the minutes calls were, by week"))
    return parts


def _split_calls(season: _Season) -> list[str]:
    """The calls that changed the model's number apart from those that agreed
    with it. No verdict: it is a closer look at a comparison already made."""
    split = [week["split"] for week in season.kept("calls").values() if week.get("split")]
    if not split:
        return []
    keys = ("n", "own", "model", "own_sq", "model_sq")
    moved, agreed = (
        {key: sum(week[half][key] for week in split) for key in keys} for half in ("moved", "agreed")
    )

    def cells(words: str, half: dict) -> list[str]:
        n = half["n"]
        if not n:
            return [words, "0", *["–"] * 4]
        return [
            words, str(n), f"{half['own'] / n:.1f}", f"{half['model'] / n:.1f}",
            f"{sqrt(half['own_sq'] / n):.1f}", f"{sqrt(half['model_sq'] / n):.1f}",
        ]

    early = (
        f"It is too early to read much into this: {_count(len(split), 'week')} so far, and"
        f" nothing on this page is called proven before {MIN_WEEKS}. "
        if len(split) < MIN_WEEKS
        else ""
    )
    return [
        "**When the gaffer changed the model's number.** Some calls only agree with the model,"
        " so the ones that changed it are shown apart. This starts in GW16, the first week the"
        " model's own minutes were saved.",
        _table(
            ["What the gaffer did", "Calls", "Gaffer out by", "Model out by",
             "Gaffer, big misses count more", "Model, big misses count more"],
            [
                cells(f"Changed it by {MOVED_MINUTES:g} minutes or more", moved),
                cells("Left it about the same", agreed),
                cells("All of them", {key: moved[key] + agreed[key] for key in keys}),
            ],
        ),
        "All in minutes, and lower is better. **Big misses count more** in the last two columns:"
        " a player expected to start who never comes on hurts a team more than several taken off"
        " a little early. (It is the root mean square.)",
        f"{early}The split gets no verdict of its own.",
    ]


def _every_week(season: _Season) -> list[str]:
    def cell(week: dict, measure: str) -> str:
        return _whole(week["diff"][measure]) if measure in week["diff"] else "–"

    rows = [
        [
            f"GW{gw}", str(week["net"]), str(week["average"]),
            "–" if week["advised"] is None else str(week["advised"]),
            *(cell(week, measure) for measure in DECISIONS),
        ]
        for gw, week in season.weeks.items()
    ]
    detail = [
        [
            f"GW{gw}",
            "–" if not week["eleven"] else f"{week['eleven']['projected']:.0f}",
            "–" if not week["eleven"] else str(week["eleven"]["scored"]),
            "–" if not week["calls"] else str(week["calls"]["n"]),
            "–" if not week["calls"] else f"{week['calls']['miss'] / week['calls']['n']:.0f}",
        ]
        for gw, week in season.weeks.items()
        if week["eleven"] or week["calls"]
    ]
    parts = [
        "### Every week",
        _table(
            ["Week", "Team", "Average", "Advised team", "Transfers", "Captain v priciest",
             "Captain v planner", "Gaffer v planner"],
            rows,
        ),
    ]
    if detail:
        parts.append(
            _table(
                ["Week", "Eleven projected", "Eleven scored", "Minutes calls", "Out by, on average"],
                detail,
            )
        )
    gaps = []
    for measure in MEASURES:
        by_reason: dict[str, list[int]] = {}
        for gw, week in season.all.items():
            if (reason := week["missing"].get(measure)) is not None:
                by_reason.setdefault(reason, []).append(gw)
        if by_reason:
            what, against, *_ = WORDS[measure]
            why = "; ".join(
                f"{_weeks_named(gws)} ({REASONS.get(reason, 'not recorded')})"
                for reason, gws in by_reason.items()
            )
            gaps.append(f"- {what} against {against}: {why}.")
    if gaps:
        parts += ["**Weeks left out, and why**", "\n".join(gaps)]
    return parts


def _points_alt(season: _Season) -> str:
    ahead = season.total("net") - season.total("average")
    where = "ahead of" if ahead > 0 else "behind" if ahead < 0 else "level with"
    by = f"{_count(abs(ahead), 'point')} " if ahead else ""
    return f"Running total: after GW{season.last} the team is {by}{where} the average manager"


def _decisions_alt(season: _Season) -> str:
    return "Each decision's weekly difference with its likely range: " + "; ".join(
        f"{WORDS[m][0]} against {WORDS[m][1]} {_signed(s.mean, 1)}" for m, s in _ranges(season)
    )


# --- the charts ----------------------------------------------------------------

# One figure's inks on each of GitHub's two backgrounds; blue and orange are
# the first two of a palette checked for colour blindness on both.
THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "second": "#666666", "grid": "#e7e7e7",
        "axis": "#c2c2c2", "blue": "#257de0", "orange": "#f47230",
    },
    "dark": {
        "surface": "#0d1117", "ink": "#efefef", "second": "#9c9c9c", "grid": "#303030",
        "axis": "#474747", "blue": "#338ced", "orange": "#e76624",
    },
}
WIDTH = 720
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


class _Figure:
    """An SVG under construction, in one theme."""

    def __init__(self, theme: dict, height: int, title: str) -> None:
        self.theme, self.height, self.title = theme, height, title
        self.parts: list[str] = []
        self.text(16, 28, title, size=16, weight=600)

    def line(self, x1, y1, x2, y2, ink="grid", width=1.0, dash="", cap="butt") -> None:
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"'
            f' stroke="{self.theme[ink]}" stroke-width="{width}" stroke-linecap="{cap}"'
            + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"
        )

    def path(self, points: list[tuple[float, float]], ink: str) -> None:
        at = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(
            f'<polyline points="{at}" fill="none" stroke="{self.theme[ink]}" stroke-width="2"'
            ' stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def dot(self, x, y, ink: str, r=4.5) -> None:
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.theme[ink]}"'
            f' stroke="{self.theme["surface"]}" stroke-width="2"/>'
        )

    def text(self, x, y, words, ink="ink", size=13, anchor="start", weight=400) -> None:
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{self.theme[ink]}" font-size="{size}"'
            f' font-weight="{weight}" text-anchor="{anchor}">{escape(words)}</text>'
        )

    def svg(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.height}"'
            f' width="{WIDTH}" height="{self.height}" role="img" font-family="{FONT}">\n'
            f"<title>{escape(self.title)}</title>\n"
            f'<rect width="{WIDTH}" height="{self.height}" fill="{self.theme["surface"]}"/>\n'
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def charts(book: dict) -> dict[str, str]:
    """Every chart there are weeks enough for, by file name."""
    season = _Season(book)
    drawn = {}
    for name, draw in (
        ("points", _draw_points),
        ("decisions", _draw_decisions),
        ("eleven", _draw_eleven),
        ("minutes", _draw_minutes),
    ):
        for theme, inks in THEMES.items():
            figure = draw(season, inks)
            if figure is not None:
                drawn[f"{name}-{theme}.svg"] = figure.svg()
    return drawn


def _ticks(low: float, high: float, about: int = 5) -> list[float]:
    """Round numbers from at or below ``low`` to at or above ``high``."""
    if low == high:
        high = low + 1
    raw = (high - low) / about
    size = 10 ** floor(log10(raw))
    step = next(size * m for m in (1, 2, 5, 10) if size * m >= raw)
    return [step * i for i in range(floor(low / step), ceil(high / step) + 1)]


def _plain(tick: float, signed: bool) -> str:
    places = 0 if float(tick).is_integer() else 1
    return _signed(tick, places) if signed else f"{tick:.{places}f}"


class _Plane:
    """Gameweeks across, values up, on a figure with its grid drawn."""

    def __init__(self, figure: _Figure, gws: list[int], ticks: list[float], top: int, signed=False):
        self.left, self.right, self.top, self.bottom = 60, WIDTH - 90, top, figure.height - 44
        self.gws, self.low, self.high = gws, ticks[0], ticks[-1]
        for tick in ticks:
            y = self.y(tick)
            figure.line(self.left, y, self.right, y)
            figure.text(self.left - 10, y + 4.5, _plain(tick, signed), "second", anchor="end")
        every = ceil(len(range(gws[0], gws[-1] + 1)) / 13)
        for gw in range(gws[0], gws[-1] + 1, every):
            figure.text(self.x(gw), self.bottom + 20, f"GW{gw}", "second", 12, "middle")

    def x(self, gw: int) -> float:
        span = self.gws[-1] - self.gws[0]
        inset = 14
        if not span:
            return (self.left + self.right) / 2
        return self.left + inset + (self.right - self.left - 2 * inset) * (gw - self.gws[0]) / span

    def y(self, value: float) -> float:
        return self.bottom - (self.bottom - self.top) * (value - self.low) / (self.high - self.low)


def _draw_points(season: _Season, theme: dict) -> _Figure | None:
    if not season.weeks:
        return None
    figure = _Figure(theme, 300, "The team's points ahead of the average manager, added up")
    running, total = {}, 0
    for gw, week in season.weeks.items():
        total += week["diff"]["points"]
        running[gw] = total
    plane = _Plane(
        figure, list(running), _ticks(min(0, *running.values()), max(0, *running.values())),
        top=52, signed=True,
    )
    zero = plane.y(0)
    figure.line(plane.left, zero, plane.right, zero, "second", 1.5, "5 4")
    figure.path([(plane.x(gw), plane.y(v)) for gw, v in running.items()], "blue")
    end = plane.y(total)
    figure.dot(plane.x(season.last), end, "blue", 5)
    # The two labels in the margin, kept a line apart.
    label = end if abs(end - zero) >= 20 else zero - 20 if total >= 0 else zero + 20
    figure.text(plane.right + 8, label + 5, f"{_signed(total)}", size=16, weight=600)
    figure.text(plane.right + 8, zero + 4.5, "average", "second")
    return figure


def _ranges(season: _Season) -> list[tuple[str, Standing]]:
    found = [(measure, season.standing(measure)) for measure in DECISIONS]
    return [(m, stands) for m, stands in found if stands is not None and stands.weeks >= CHART_WEEKS]


def _draw_decisions(season: _Season, theme: dict) -> _Figure | None:
    rows = _ranges(season)
    if not rows:
        return None
    top, pitch = 84, 50
    bottom = top + pitch * len(rows)
    figure = _Figure(theme, bottom + 44, "Each decision: points a week, with the likely range")
    ticks = _ticks(min(0, *(s.low for _, s in rows)), max(0, *(s.high for _, s in rows)))
    left, right = 262, WIDTH - 120

    def x(value: float) -> float:
        return left + (right - left) * (value - ticks[0]) / (ticks[-1] - ticks[0])

    for tick in ticks:
        figure.line(x(tick), top - 6, x(tick), bottom)
        figure.text(x(tick), bottom + 20, _plain(tick, True), "second", 12, "middle")
    figure.line(x(0), top - 6, x(0), bottom, "second", 1.5, "5 4")
    figure.text(x(0), top - 16, "0 = no difference", "second", 12, "middle")
    figure.text(WIDTH - 104, top - 16, "Likely range", "second", 12)
    for i, (measure, stands) in enumerate(rows):
        y = top + pitch * i + pitch / 2
        what, against, *_ = WORDS[measure]
        figure.text(16, y - 2, what, weight=600)
        figure.text(16, y + 15, f"v {against}", "second", 12)
        figure.line(x(stands.low), y, x(stands.high), y, "blue", 2, cap="round")
        figure.dot(x(stands.mean), y, "blue", 6)
        figure.text(
            WIDTH - 104, y + 4.5, f"{_signed(stands.low, 1)} to {_signed(stands.high, 1)}"
        )
    return figure


def _draw_pair(
    theme: dict, title: str, names: tuple[str, str], pairs: dict[int, tuple[float, float]],
    from_zero: bool,
) -> _Figure:
    """Two lines over the weeks, the first blue and the second orange, broken
    where a week is missing."""
    figure = _Figure(theme, 320, title)
    values = [value for pair in pairs.values() for value in pair]
    ticks = _ticks(0 if from_zero else min(values), max(values))
    plane = _Plane(figure, list(pairs), ticks, top=80)
    at = 16.0
    for name, ink in zip(names, ("blue", "orange"), strict=True):
        figure.line(at, 52, at + 20, 52, ink, 2, cap="round")
        figure.dot(at + 10, 52, ink)
        figure.text(at + 28, 56.5, name)
        at += 28 + 7.5 * len(name) + 24
    for i, ink in ((1, "orange"), (0, "blue")):
        run: list[tuple[float, float]] = []
        for gw in [*range(min(pairs), max(pairs) + 1), None]:
            if gw in pairs:
                run.append((plane.x(gw), plane.y(pairs[gw][i])))
                continue
            if len(run) > 1:
                figure.path(run, ink)
            run = []
        for gw, pair in pairs.items():
            figure.dot(plane.x(gw), plane.y(pair[i]), ink)
    # The last week's two numbers, in the margin and kept a line apart.
    ends = sorted(set(pairs[max(pairs)]), reverse=True)
    heights = [plane.y(value) for value in ends]
    if len(ends) == 2 and (close := 18 - (heights[1] - heights[0])) > 0:
        heights = [heights[0] - close / 2, heights[1] + close / 2]
    for value, y in zip(ends, heights, strict=True):
        figure.text(plane.right + 8, y + 4.5, f"{value:.0f}", weight=600)
    return figure


def _draw_eleven(season: _Season, theme: dict) -> _Figure | None:
    weeks = season.kept("eleven")
    if len(weeks) < 2:
        return None
    return _draw_pair(
        theme, "The advised eleven: what it scored and what was projected",
        ("Scored", "Projected"),
        {gw: (week["scored"], week["projected"]) for gw, week in weeks.items()},
        from_zero=False,
    )


def _draw_minutes(season: _Season, theme: dict) -> _Figure | None:
    weeks = {gw: week for gw, week in season.kept("calls").items() if week["model_n"]}
    if len(weeks) < MINUTES_WEEKS:
        return None
    return _draw_pair(
        theme, "Minutes calls: how far out, on average (lower is better)",
        ("The gaffer", "The model"),
        {
            gw: (week["own"] / week["model_n"], week["model"] / week["model_n"])
            for gw, week in weeks.items()
        },
        from_zero=True,
    )


# --- onto the disk -------------------------------------------------------------


def publish(state_dir: Path, book: dict) -> None:
    """The page, its charts and the README's block, each written only if it
    changed. The charts go first, so no page is ever ahead of its pictures."""
    directory = state_dir / PAGE_DIR
    for name, svg in charts(book).items():
        write_if_changed(directory / name, svg)
    write_if_changed(directory / PAGE, full_page(book))
    _into_readme(state_dir.parent / "README.md", block(book, state_dir.name))


def _into_readme(readme: Path, words: str) -> None:
    """``words`` between the README's markers. One without the pair, in order
    and once each, is somebody's own and is left alone."""
    if not readme.exists() or not words:
        return
    text = readme.read_bytes().decode("utf-8")
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        return
    before, rest = text.split(START)
    after = rest.split(END)[1]
    ending = "\r\n" if "\r\n" in text else "\n"
    inside = f"\n{words}\n".replace("\n", ending)
    write_if_changed(readme, f"{before}{START}{inside}{END}{after}")
