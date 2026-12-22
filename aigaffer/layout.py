"""Where a gameweek's report files live in the repo.

The current week's verdict, ``GW{n}.md``, is the only report at the repo
root, beside README.md, where the GitHub homepage's file listing shows it.
Every other week lives in a folder of its own::

    GW17.md
    Gameweek reports/
      GW17/GW17 Detailed Report.md
      GW16/GW16.md
      GW16/GW16 Detailed Report.md

The current week's detailed report is in its folder from the start; its
verdict joins it when the next week's first verdict is written
(:func:`write_verdict`), in the same run and only after the new file is on
disk, so the root is never without one. Anything that writes to a week's
verdict later, the Looking back review above all, asks :func:`verdict_path`
where it is now.

Each verdict carries one marked line linking it to its detailed report, put
in once that report exists (:func:`link_detailed`). The link is relative,
so it is rewritten when the file moves.

Every rewrite goes through a leading-dot temp file beside the target and
``os.replace``, so a crash mid-write leaves the old file whole and nothing
the tick's ``git add`` picks up (.gitignore keeps ``.*.tmp`` out).

The root is the directory holding ``state_dir``: in CI and on the box that
is the checkout, and in a test it is the tmp directory the test owns.
"""

import contextlib
import os
import re
from pathlib import Path
from urllib.parse import quote

ARCHIVE = "Gameweek reports"

DETAILED_MARKER = "<!-- detailed-report -->"

_VERDICT = re.compile(r"GW(\d+)\.md")


def week_dir(root: Path, gw: int) -> Path:
    """``Gameweek reports/GW{gw}/``: the week's folder."""
    return root / ARCHIVE / f"GW{gw}"


def detailed_path(root: Path, gw: int) -> Path:
    """The week's detailed report, which lives in its folder from the start."""
    return week_dir(root, gw) / f"GW{gw} Detailed Report.md"


def _root_weeks(root: Path) -> list[int]:
    """The gameweeks whose verdicts are at the root."""
    found = (_VERDICT.fullmatch(path.name) for path in root.glob("GW*.md"))
    return sorted(int(match.group(1)) for match in found if match)


def verdict_path(root: Path, gw: int) -> Path:
    """Where ``GW{gw}.md`` is, or belongs if it does not exist yet.

    At the root while it is there, then in its folder. A week with no
    verdict anywhere (a review of a week no report was written for) belongs
    at the root unless a later week already holds it, in which case it goes
    straight into its folder.
    """
    at_root = root / f"GW{gw}.md"
    archived = week_dir(root, gw) / f"GW{gw}.md"
    if at_root.exists():
        return at_root
    if archived.exists():
        return archived
    if any(other > gw for other in _root_weeks(root)):
        return archived
    return at_root


def write_verdict(root: Path, gw: int, report: str) -> Path:
    """Write ``report`` as the week's verdict and keep the root to one week.

    Written where :func:`verdict_path` says it lives, linked to its detailed
    report if that exists. When that is the root, every earlier week still
    there is then moved into its folder. A rerun of the same week moves
    nothing; a forced run of a week that has already moved on rewrites its
    folder's copy and leaves the root alone. Returns the path written.
    """
    path = verdict_path(root, gw)
    path.parent.mkdir(parents=True, exist_ok=True)
    _replace(path, _with_link(report, root, gw, path))
    if path.parent == root:
        for earlier in _root_weeks(root):
            if earlier < gw:
                _move_into_folder(root, earlier)
    return path


def link_detailed(root: Path, gw: int) -> None:
    """Make the week's verdict link to its detailed report, if both exist.

    Idempotent: a verdict already carrying the right line is left byte for
    byte as it was.
    """
    path = verdict_path(root, gw)
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        text = handle.read()
    linked = _with_link(text, root, gw, path)
    if linked != text:
        _replace(path, linked)


def replace_section(path: Path, old: str, new: str) -> bool:
    """Swap ``old`` for ``new`` in the report at ``path``, atomically and
    touching nothing else; False, and the file as it was, unless ``old`` is
    there exactly once."""
    with path.open(encoding="utf-8", newline="") as handle:
        text = handle.read()
    if text.count(old) != 1:
        return False
    _replace(path, text.replace(old, new))
    return True


def _move_into_folder(root: Path, gw: int) -> None:
    source = root / f"GW{gw}.md"
    target = week_dir(root, gw) / f"GW{gw}.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, target)
    link_detailed(root, gw)


def _link_line(root: Path, gw: int, verdict: Path) -> str:
    detailed = detailed_path(root, gw)
    href = quote(Path(os.path.relpath(detailed, verdict.parent)).as_posix())
    return f"📖 Detailed report: [GW{gw} Detailed Report]({href}) {DETAILED_MARKER}"


def _with_link(text: str, root: Path, gw: int, verdict: Path) -> str:
    """``text`` with its link line, placed under the title, for a verdict
    at ``verdict``; unchanged when the week has no detailed report yet."""
    if not detailed_path(root, gw).exists():
        return text
    line = _link_line(root, gw, verdict)
    lines = text.splitlines(keepends=True)
    for i, old in enumerate(lines):
        if DETAILED_MARKER in old:
            ending = old[len(old.rstrip("\r\n")):]
            lines[i] = line + ending
            return "".join(lines)
    if not lines:
        return line + "\n"
    title = lines[0]
    ending = title[len(title.rstrip("\r\n")):] or "\n"
    head = title if title.endswith(("\n", "\r")) else title + ending
    return head + ending + line + ending + "".join(lines[1:])


def _replace(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        # Cleaning up must never mask the error that brought us here.
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise
