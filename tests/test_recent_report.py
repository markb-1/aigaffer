"""Recent minutes on the phone: the digest's lineup notes a fit regular who
played 0 in his last match, and the note keeps the table its width.

The board is test_render's invented one (Alvez, Hume, Lang and the rest), and
the rows are hand-built in the snapshot's shape.
"""

from aigaffer.recent import dropped_note
from aigaffer.report.lineup_table import lineup_table
from aigaffer.report.render import render_digest
from aigaffer.report.transfer_card import CardInputs
from tests.test_render import BOOTSTRAP, EVENT, LINEUP, ROLL, SQUAD


def _row(rm=None, st="a"):
    row = {"n": "x", "p": "MID", "c": "ASH", "cf": "Ash", "pr": 50, "sp": None,
           "st": st, "f": {EVENT.id: [["BRW", "h"]]}, "x": {EVENT.id: 4.0}}
    if rm is not None:
        row["rm"] = rm
    return row


REGULAR_THEN_NONE = [[9, 90], [10, 90], [11, 90], [12, 90], [13, 0]]


def _digest(rows):
    cards = CardInputs(rows, [EVENT.id], SQUAD, 80)
    return render_digest("deadline", EVENT, ROLL, LINEUP, BOOTSTRAP, free_transfers=1, cards=cards)


def _rows():
    """Every man on the sheet played his last two matches."""
    return {pid: _row([[12, 90], [13, 90]]) for pid in [*LINEUP.xi, *LINEUP.bench]}


def test_a_fit_starter_who_played_none_last_time_is_noted():
    # Hume (8) is the captain; Lang (12) is on the bench, flagged too.
    text = _digest(_rows() | {8: _row(REGULAR_THEN_NONE), 12: _row(REGULAR_THEN_NONE)})
    lines = text.splitlines()

    assert any(line.startswith("MID Hume C") and line.endswith(" 0' GW13") for line in lines)
    assert any(line.startswith("B2  Lang") and line.endswith(" 0' GW13") for line in lines)
    assert sum("0' GW" in line for line in lines) == 2


def test_no_flag_no_note():
    # A doubtful player's 0 is explained already; the rest played.
    flagged_but_doubtful = _rows() | {8: _row(REGULAR_THEN_NONE, st="d")}
    unflagged = _digest(flagged_but_doubtful)

    assert "0' GW" not in unflagged
    assert unflagged == _digest(_rows())


def test_rows_without_minutes_are_unchanged():
    # A run's rows from before rm was kept: the same text as ever.
    plain = {pid: {k: v for k, v in row.items() if k != "rm"} for pid, row in _rows().items()}

    assert _digest(plain) == _digest(_rows())
    assert "0' GW" not in _digest(plain)


def test_the_widest_flagged_row_is_no_wider_than_the_what_ifs():
    # The table's widest ordinary row is 29 (test_lineup_table: a 13-letter
    # name with an armband, a single fixture, "12.0"). The what-if already
    # prints notes such as "60 mins" in the same column, one space after: 37.
    # The minutes note is no longer than that at any gameweek, so a flagged
    # row is never wider than a row the phone already shows.
    names = {1: "Ashworth-Kyle", 2: "Vellacott"}
    rows = {
        1: {"f": {38: [("BRE", "h")]}, "x": {38: 4.0}},
        2: {"f": {38: [("BRE", "h")]}, "x": {38: 12.0}},
    }

    def widest(note):
        lines = lineup_table(
            [("FWD", [1, 2])], [], captain=1, vice=2, name=names.__getitem__,
            rows=rows, gw=38, notes={1: note},
        )
        return max(len(line) for line in lines)

    flagged = widest(dropped_note([[37, 90], [38, 0]]))
    assert flagged == widest("60 mins") == 37
