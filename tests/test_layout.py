"""Where a gameweek's files live (aigaffer/layout.py).

The current week's verdict is the one report at the repo root; every other
week sits in ``Gameweek reports/GW{n}/`` with its detailed report beside it.
These tests pin the moves, the finding and the verdict's link to its long
read, on a tmp directory standing in for the repo root.
"""

from pathlib import Path
from urllib.parse import unquote

from aigaffer.layout import (
    ARCHIVE,
    DETAILED_MARKER,
    detailed_path,
    link_detailed,
    replace_section,
    verdict_path,
    week_dir,
    write_verdict,
)
from aigaffer.review import append_review


def root_verdicts(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("GW*.md"))


def link_target(verdict: Path) -> Path | None:
    """The file the verdict's detailed-report link resolves to, or None."""
    for line in verdict.read_text(encoding="utf-8").splitlines():
        if DETAILED_MARKER in line:
            href = line.split("](", 1)[1].split(")", 1)[0]
            return (verdict.parent / unquote(href)).resolve()
    return None


def test_the_week_folder_and_the_detailed_report_have_the_owners_names(tmp_path):
    assert ARCHIVE == "Gameweek reports"
    assert week_dir(tmp_path, 17) == tmp_path / "Gameweek reports" / "GW17"
    assert detailed_path(tmp_path, 17) == (
        tmp_path / "Gameweek reports" / "GW17" / "GW17 Detailed Report.md"
    )


def test_a_new_weeks_first_verdict_moves_the_old_one_into_its_folder(tmp_path):
    write_verdict(tmp_path, 16, "# GW16\n\nhold\n")
    write_verdict(tmp_path, 17, "# GW17\n\nroll\n")

    assert root_verdicts(tmp_path) == ["GW17.md"]
    assert (tmp_path / "GW17.md").read_text(encoding="utf-8") == "# GW17\n\nroll\n"
    moved = week_dir(tmp_path, 16) / "GW16.md"
    assert moved.read_text(encoding="utf-8") == "# GW16\n\nhold\n"


def test_every_earlier_week_left_at_the_root_is_moved(tmp_path):
    # A week whose first run never came (or a hand-copied file) must not
    # leave the root holding two verdicts for good.
    (tmp_path / "GW14.md").write_text("# GW14\n", encoding="utf-8")
    (tmp_path / "GW15.md").write_text("# GW15\n", encoding="utf-8")

    write_verdict(tmp_path, 16, "# GW16\n")

    assert root_verdicts(tmp_path) == ["GW16.md"]
    assert (week_dir(tmp_path, 14) / "GW14.md").exists()
    assert (week_dir(tmp_path, 15) / "GW15.md").exists()


def test_a_rerun_of_the_same_week_moves_nothing(tmp_path):
    write_verdict(tmp_path, 16, "# GW16 early\n")
    write_verdict(tmp_path, 16, "# GW16 deadline\n")

    assert root_verdicts(tmp_path) == ["GW16.md"]
    assert (tmp_path / "GW16.md").read_text(encoding="utf-8") == "# GW16 deadline\n"
    assert not (tmp_path / ARCHIVE).exists()


def test_a_week_already_in_its_folder_is_rewritten_there(tmp_path):
    # A forced run of a week that has moved on: its file is the folder's, and
    # the current week keeps the root.
    write_verdict(tmp_path, 16, "# GW16\n")
    write_verdict(tmp_path, 17, "# GW17\n")

    write_verdict(tmp_path, 16, "# GW16 again\n")

    assert root_verdicts(tmp_path) == ["GW17.md"]
    assert (week_dir(tmp_path, 16) / "GW16.md").read_text(encoding="utf-8") == "# GW16 again\n"


def test_a_verdict_is_found_wherever_it_lives(tmp_path):
    write_verdict(tmp_path, 16, "# GW16\n")
    assert verdict_path(tmp_path, 16) == tmp_path / "GW16.md"

    write_verdict(tmp_path, 17, "# GW17\n")
    assert verdict_path(tmp_path, 16) == week_dir(tmp_path, 16) / "GW16.md"
    assert verdict_path(tmp_path, 17) == tmp_path / "GW17.md"


def test_a_week_with_no_verdict_belongs_in_its_folder_once_a_later_week_has_the_root(tmp_path):
    (tmp_path / "GW17.md").write_text("# GW17\n", encoding="utf-8")

    assert verdict_path(tmp_path, 16) == week_dir(tmp_path, 16) / "GW16.md"
    assert verdict_path(tmp_path, 18) == tmp_path / "GW18.md"


def test_a_late_review_finds_the_moved_verdict(tmp_path):
    # The Looking back section lands once the week's points are final, which
    # can be after the next week's first run moved the file.
    write_verdict(tmp_path, 16, "# GW16\n")
    write_verdict(tmp_path, 17, "# GW17\n")

    append_review(tmp_path, 16, "<!-- looking-back gw16 -->\nsection\n")

    assert root_verdicts(tmp_path) == ["GW17.md"]
    assert (week_dir(tmp_path, 16) / "GW16.md").read_text(encoding="utf-8") == (
        "# GW16\n\n\n<!-- looking-back gw16 -->\nsection\n"
    )
    assert not list((week_dir(tmp_path, 16)).glob(".*.tmp"))


def test_a_review_before_the_move_travels_with_the_file(tmp_path):
    write_verdict(tmp_path, 16, "# GW16\n")
    append_review(tmp_path, 16, "<!-- looking-back gw16 -->\nsection\n")
    write_verdict(tmp_path, 17, "# GW17\n")

    assert "looking-back gw16" in (week_dir(tmp_path, 16) / "GW16.md").read_text(encoding="utf-8")


def test_the_root_verdict_links_to_its_detailed_report(tmp_path):
    detailed = detailed_path(tmp_path, 17)
    detailed.parent.mkdir(parents=True)
    detailed.write_text("# GW17 Detailed Report\n", encoding="utf-8")

    write_verdict(tmp_path, 17, "# AI Gaffer — GW17 scout\n\n## Do this\n\nhold\n")

    text = (tmp_path / "GW17.md").read_text(encoding="utf-8")
    assert text.startswith("# AI Gaffer — GW17 scout\n\n")
    assert text.endswith("\n\n## Do this\n\nhold\n")
    assert "Gameweek%20reports/GW17/GW17%20Detailed%20Report.md" in text
    assert link_target(tmp_path / "GW17.md") == detailed.resolve()


def test_the_link_still_resolves_after_the_move(tmp_path):
    detailed = detailed_path(tmp_path, 16)
    detailed.parent.mkdir(parents=True)
    detailed.write_text("# GW16 Detailed Report\n", encoding="utf-8")
    write_verdict(tmp_path, 16, "# GW16\n\nhold\n")

    write_verdict(tmp_path, 17, "# GW17\n\nroll\n")

    moved = week_dir(tmp_path, 16) / "GW16.md"
    assert link_target(moved) == detailed.resolve()
    assert moved.read_text(encoding="utf-8").count(DETAILED_MARKER) == 1


def test_no_detailed_report_means_no_link(tmp_path):
    write_verdict(tmp_path, 16, "# GW16\n\nhold\n")

    assert (tmp_path / "GW16.md").read_text(encoding="utf-8") == "# GW16\n\nhold\n"


def test_linking_is_idempotent_and_leaves_the_review_alone(tmp_path):
    detailed = detailed_path(tmp_path, 16)
    detailed.parent.mkdir(parents=True)
    detailed.write_text("# GW16 Detailed Report\n", encoding="utf-8")
    write_verdict(tmp_path, 16, "# GW16\n\nhold\n")
    append_review(tmp_path, 16, "<!-- looking-back gw16 -->\nsection\n")
    once = (tmp_path / "GW16.md").read_text(encoding="utf-8")

    link_detailed(tmp_path, 16)

    assert (tmp_path / "GW16.md").read_text(encoding="utf-8") == once
    assert once.endswith("<!-- looking-back gw16 -->\nsection\n")


def test_linking_a_week_with_no_verdict_writes_nothing(tmp_path):
    detailed = detailed_path(tmp_path, 16)
    detailed.parent.mkdir(parents=True)
    detailed.write_text("# GW16 Detailed Report\n", encoding="utf-8")

    link_detailed(tmp_path, 16)

    assert root_verdicts(tmp_path) == []
    assert sorted(p.name for p in week_dir(tmp_path, 16).iterdir()) == ["GW16 Detailed Report.md"]


def test_a_section_is_swapped_and_every_other_line_kept(tmp_path):
    write_verdict(tmp_path, 17, "# GW17\n\n## Bets\n\n- one\n\nroll\n")
    detailed_path(tmp_path, 17).parent.mkdir(parents=True)
    detailed_path(tmp_path, 17).write_text("long read\n", encoding="utf-8")
    link_detailed(tmp_path, 17)
    path = verdict_path(tmp_path, 17)
    before = path.read_text(encoding="utf-8")

    assert replace_section(path, "## Bets\n\n- one", "## Bets\n\n- one, and why not") is True

    assert path.read_text(encoding="utf-8") == before.replace("- one", "- one, and why not")
    assert link_target(path) == detailed_path(tmp_path, 17).resolve()


def test_a_section_that_is_not_there_once_is_left_alone(tmp_path):
    path = write_verdict(tmp_path, 17, "twice\ntwice\n")

    assert replace_section(path, "twice", "x") is False
    assert replace_section(path, "never", "x") is False
    assert path.read_text(encoding="utf-8") == "twice\ntwice\n"
