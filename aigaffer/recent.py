"""What each player actually played lately, and the one case worth a flag.

The minutes model already reads a player's last few matches — it is where
"xMins 72" comes from — but the number it hands on is a mean, and a mean of
90, 90, 90, 90 and 0 reads as a starter with a small doubt. The 0 is the news:
a player FPL still lists as fit, with no injury note, who did not get on the
pitch in his club's last match. Dropped, rested, a knock nobody reported, a
ban served: all of them are worth one search before he is started, and none of
them is visible in 72. So this module keeps the matches themselves, for the
gaffer's briefing, the detailed report, the phone's lineup and the replies.

It changes nothing anybody projects. It reads only the **played** histories
(:attr:`aigaffer.orchestrator.PipelineInputs.histories`, cut by
:func:`aigaffer.orchestrator._played`): the API serves a 0-minute row for every
match the moment its deadline goes, and a flag fed those rows would fire on
every fit player between Friday's deadline and Sunday's kickoff. A blank
gameweek has no row at all, so it is never a 0; a double gameweek is two rows,
two matches; a player new to his club has rows only from when he joined.

The window is the minutes model's own (:data:`FORM_GAMEWEEKS` matches), so the
numbers printed beside "xMins" are visibly the numbers it was averaged from.

Pure: no I/O. Pairs come in as tuples from a history or as two-item lists from
a snapshot's JSON, and are read the same either way.
"""

from collections.abc import Sequence

from aigaffer.data.models import GwHistory
from aigaffer.model.minutes import FORM_GAMEWEEKS

# The matches kept and shown: the same ones the minutes model averages.
RECENT_MATCHES = FORM_GAMEWEEKS

# How many minutes a match he had to be averaging before the 0 for it to be
# news. Checked on the live pool on 2026-12-06: of 160 fit candidates, 34 had
# played 0 in their last match, 26 of them players who never play (backup
# keepers at 0 0 0 0 0, cameo strikers at 5 0 5 11 0); with this bar the six
# left were each a real "why did he not play?" — a ban served, a centre-back
# left out after four full games. Half a match is the line between a player
# with a role and one without.
REGULAR_MINUTES = 45

# FPL's "available" status: listed fit, no flag of any kind.
AVAILABLE = "a"

Recent = Sequence[Sequence[int]]


def recent(history: list[GwHistory]) -> list[tuple[int, int]]:
    """His last :data:`RECENT_MATCHES` played matches as ``(round, minutes)``,
    oldest first, in the order the API serves them (kickoff order)."""
    return [(entry.round, entry.minutes) for entry in history[-RECENT_MATCHES:]]


def dropped(matches: Recent, status: str) -> bool:
    """Listed fit, but 0 minutes in his last match after playing regularly.

    Regularly is an average of at least :data:`REGULAR_MINUTES` over the
    matches before the last one in the window; a single match has nothing
    before it and is never flagged. A status other than fit already says there
    is a doubt, and the briefing prints it.
    """
    if status != AVAILABLE or len(matches) < 2 or matches[-1][1] != 0:
        return False
    before = [minutes for _, minutes in matches[:-1]]
    return sum(before) >= REGULAR_MINUTES * len(before)


def recent_text(matches: Recent) -> str:
    """``90 90 90 90 0 (to GW13)``: each match's minutes, oldest first, and
    the gameweek of the last one. Empty when there are none — a failed fetch
    and a season not started look the same, so nothing is claimed for either."""
    if not matches:
        return ""
    return " ".join(str(minutes) for _, minutes in matches) + f" (to GW{matches[-1][0]})"


def minutes_text(matches: Recent) -> str:
    """``90 90 90 90 0``: the minutes alone, for a table column."""
    return " ".join(str(minutes) for _, minutes in matches)


def dropped_text(name: str, matches: Recent) -> str:
    """``Pellow: listed fit, 0 mins in his last match (GW13) after 90 90 90 90``."""
    before = " ".join(str(minutes) for _, minutes in matches[:-1])
    return f"{name}: listed fit, 0 mins in his last match (GW{matches[-1][0]}) after {before}"


def dropped_note(matches: Recent) -> str:
    """``0' GW13``: the phone lineup's note, as short as a table cell can be."""
    return f"0' GW{matches[-1][0]}"
