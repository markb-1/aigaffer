"""The scorecard committed in this repository is the one the code draws.

The tick writes the weeks, the page, the charts and the README's block together,
so a week added by either scheduler passes here as it stands. What fails is a
page that its own weeks would not draw: one edited by hand, or left behind by a
change to its wording. Draw it again with :func:`aigaffer.scorecard_page.publish`.

Nothing here names a week or a number: those move every gameweek.
"""

import shutil
from pathlib import Path

import pytest

from aigaffer import scorecard as sc
from aigaffer.evallog import EVAL_DIR
from aigaffer.scorecard_page import PAGE_DIR, publish

REPO = Path(__file__).parent.parent


def weeks(root: Path) -> dict:
    """``root``'s book. One being built again from nothing has no page to check."""
    book = sc.read_book(root / "state" / EVAL_DIR / sc.BOOK)
    if not book["weeks"]:
        pytest.skip("no weeks to draw: the file is being built again")
    return book


def copied(root: Path, to: Path) -> Path:
    """What the scorecard keeps in ``root``, in a directory of its own."""
    weeks(root)
    (to / "state" / EVAL_DIR).mkdir(parents=True)
    shutil.copy(root / "README.md", to / "README.md")
    shutil.copy(root / "state" / EVAL_DIR / sc.BOOK, to / "state" / EVAL_DIR / sc.BOOK)
    shutil.copytree(root / "state" / PAGE_DIR, to / "state" / PAGE_DIR)
    return to


def stale(root: Path, scratch: Path) -> list[str]:
    """The files in ``root`` that its weeks, drawn afresh, would change."""
    path, book = root / "state" / EVAL_DIR / sc.BOOK, weeks(root)
    found = [] if path.read_text(encoding="utf-8") == sc._book_text(book) else [sc.BOOK]
    shutil.copy(root / "README.md", scratch / "README.md")
    publish(scratch / "state", book)
    drawn = [scratch / "README.md", *sorted((scratch / "state" / PAGE_DIR).iterdir())]
    for file in drawn:
        name = file.relative_to(scratch)
        if not (root / name).exists() or (root / name).read_bytes() != file.read_bytes():
            found.append(name.as_posix())
    return found


def test_the_committed_scorecard_is_what_its_weeks_draw(tmp_path):
    assert stale(REPO, tmp_path) == []


def another_week(root: Path) -> dict:
    """``root``'s weeks and the next one, as a tick would leave the book."""
    book = weeks(root)
    last = max(book["weeks"], key=int)
    book["weeks"][str(int(last) + 1)] = book["weeks"][last]
    return book


def test_the_next_week_passes_as_the_tick_leaves_it(tmp_path):
    root, scratch = copied(REPO, tmp_path / "next"), tmp_path / "scratch"
    scratch.mkdir()
    book = another_week(root)
    sc.write_if_changed(root / "state" / EVAL_DIR / sc.BOOK, sc._book_text(book))
    publish(root / "state", book)
    assert stale(root, scratch) == []


def test_a_page_its_weeks_would_not_draw_is_caught(tmp_path):
    root, scratch = copied(REPO, tmp_path / "behind"), tmp_path / "scratch"
    scratch.mkdir()
    sc.write_if_changed(root / "state" / EVAL_DIR / sc.BOOK, sc._book_text(another_week(root)))
    found = stale(root, scratch)
    assert "state/scorecard/README.md" in found and "state/scorecard/points-dark.svg" in found
