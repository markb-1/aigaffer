"""Tests for the box's two tick scripts and the inbox's systemd units.

``sh -n`` for both scripts; a scratch repository for what ``run-tick.sh``
does with the inbox's leftovers — pushing a commit the inbox could not,
pulling past a row it never committed — with a stub interpreter standing in
for the gaffer, so the tick's git dance runs for real and nothing else does;
both scripts' stand-downs and their answers to a box without ``flock(1)``,
under a PATH of our own making; and, where util-linux ``flock(1)`` is
installed (the VM and the ubuntu CI runner, not a Mac), the lock the tick
and the inbox share.
"""

import os
import re
import shutil
import stat
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aigaffer.statesync import state_lock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
DEPLOY = ROOT / "deploy"


@pytest.mark.parametrize("name", ["run-tick.sh", "inbox-tick.sh"])
def test_the_tick_scripts_parse(name):
    subprocess.run(["sh", "-n", str(SCRIPTS / name)], check=True)


def test_the_inbox_tick_is_executable():
    assert os.stat(SCRIPTS / "inbox-tick.sh").st_mode & stat.S_IXUSR


def test_the_inbox_timer_fires_every_minute_on_the_minute():
    timer = (DEPLOY / "aigaffer-inbox.timer").read_text()

    assert "OnCalendar=*-*-* *:*:00" in timer
    assert "AccuracySec=1s" in timer


def test_the_inbox_service_runs_the_inbox_tick_with_room_to_wait():
    service = (DEPLOY / "aigaffer-inbox.service").read_text()

    assert "ExecStart=/path/to/aigaffer/scripts/inbox-tick.sh" in service
    timeout = int(re.search(r"^TimeoutStartSec=(\d+)$", service, re.M).group(1))
    assert timeout >= 15 * 60


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def box(tmp_path):
    """A bare remote on main and a clone set up as the VM's: the real
    run-tick.sh, a .env, and a stub .venv/bin/python that runs nothing."""
    remote = tmp_path / "remote.git"
    git("init", "-q", "--bare", str(remote), cwd=tmp_path)
    git("symbolic-ref", "HEAD", "refs/heads/main", cwd=remote)
    clone = tmp_path / "box"
    git("init", "-q", str(clone), cwd=tmp_path)
    git("config", "user.name", "Test", cwd=clone)
    git("config", "user.email", "test@example.invalid", cwd=clone)
    (clone / "scripts").mkdir()
    shutil.copy(SCRIPTS / "run-tick.sh", clone / "scripts" / "run-tick.sh")
    (clone / "state").mkdir()
    (clone / "state" / "aigaffer.db").write_text("v1")
    (clone / "README.md").write_text("# box\n")
    (clone / ".gitignore").write_text(".env\n.venv/\n")
    git("add", ".", cwd=clone)
    git("commit", "-q", "-m", "seed", cwd=clone)
    git("remote", "add", "origin", str(remote), cwd=clone)
    git("push", "-q", "origin", "HEAD:main", cwd=clone)
    git("fetch", "-q", "origin", cwd=clone)
    (clone / ".env").write_text("TELEGRAM_BOT_TOKEN=test\n")
    python = clone / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    return clone, remote


def tick(
    clone: Path, tmp_path: Path, *, path: str | None = None, check: bool = True
) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "AIGAFFER_INBOX_DIR": str(tmp_path / "inbox"),
    }
    if path is not None:
        env["PATH"] = path
    return subprocess.run(
        ["sh", str(clone / "scripts" / "run-tick.sh")],
        cwd=clone, env=env, check=check, capture_output=True, text=True,
    )


def path_without_flock(tmp_path: Path) -> str:
    """A PATH holding only the tools the two scripts use, flock left out.

    A Mac has no flock(1) at all and the VM always has one, so the only way
    to test the no-flock branches the same everywhere is to hand the
    scripts a PATH of our own making: one directory of symlinks to the real
    git, grep and friends."""
    bin_dir = tmp_path / "bin-without-flock"
    bin_dir.mkdir()
    for tool in ("sh", "git", "dirname", "grep", "mkdir", "ls", "date", "cat"):
        real = shutil.which(tool)
        assert real is not None, tool
        (bin_dir / tool).symlink_to(real)
    assert shutil.which("flock", path=str(bin_dir)) is None
    return str(bin_dir)


def test_a_commit_the_inbox_could_not_push_goes_with_the_next_tick(box, tmp_path):
    clone, remote = box
    (clone / "state" / "aigaffer.db").write_text("recorded")
    git("commit", "-qam", "chore: record transfers made (inbox)", cwd=clone)

    tick(clone, tmp_path)

    assert git("log", "-1", "--format=%s", "main", cwd=remote).strip() == (
        "chore: record transfers made (inbox)"
    )


def test_a_recording_the_inbox_never_committed_goes_with_the_next_tick(box, tmp_path):
    # The inbox wrote the row and died before its commit: the tick's
    # ``git add state/`` covers state/executed/, so the row still reaches main.
    clone, remote = box
    (clone / "state" / "executed").mkdir()
    (clone / "state" / "executed" / "gw2.json").write_text('{"gw": 2}\n')

    tick(clone, tmp_path)

    files = git("ls-tree", "-r", "--name-only", "main", cwd=remote).split()
    assert "state/executed/gw2.json" in files


def test_the_tick_commits_the_detailed_reports(box, tmp_path):
    # The run writes "GW{n} Detailed Report.md" into its week's folder under
    # "Gameweek reports/", names with spaces in them, and the tick commits it
    # with the state like the root GW{n}.md. The stub interpreter writes
    # nothing, so the file stands in for the one the run would have left.
    clone, remote = box
    week = clone / "Gameweek reports" / "GW2"
    week.mkdir(parents=True)
    (week / "GW2 Detailed Report.md").write_text("# GW2 Detailed Report\n")

    tick(clone, tmp_path)

    files = git("ls-tree", "-r", "--name-only", "main", cwd=remote).splitlines()
    assert "Gameweek reports/GW2/GW2 Detailed Report.md" in files


def stub_run(clone: Path, body: str) -> None:
    """Make the box's stub interpreter run ``body`` as the tick's gaffer, in
    the checkout, and commit the stub so the tick's pull leaves it alone."""
    python = clone / ".venv" / "bin" / "python"
    python.write_text("#!/bin/sh\nset -e\n" + body + "\n")
    python.chmod(0o755)


def seed_verdict(clone: Path, gw: int, text: str) -> None:
    (clone / f"GW{gw}.md").write_text(text)
    git("add", f"GW{gw}.md", cwd=clone)
    git("commit", "-qm", f"GW{gw}", cwd=clone)
    git("push", "-q", "origin", "HEAD:main", cwd=clone)


NEW_WEEK = (
    'mkdir -p "Gameweek reports/GW2"\n'
    'mv GW2.md "Gameweek reports/GW2/GW2.md"\n'
    'printf "# GW3\\n" > GW3.md\n'
    'printf "# GW3 Detailed Report\\n" > "Gameweek reports/GW3 tmp"\n'
    'mkdir -p "Gameweek reports/GW3"\n'
    'mv "Gameweek reports/GW3 tmp" "Gameweek reports/GW3/GW3 Detailed Report.md"\n'
)


def test_the_tick_commits_a_new_weeks_move_as_a_rename(box, tmp_path):
    # GW3's first run writes GW3.md and moves GW2.md into its folder: the
    # tick must stage the deletion at the root as well as the new files, or
    # main would keep last week's verdict at the root beside this week's.
    clone, remote = box
    seed_verdict(clone, 2, "# GW2\n")
    stub_run(clone, NEW_WEEK)

    tick(clone, tmp_path)

    files = git("ls-tree", "-r", "--name-only", "main", cwd=remote).splitlines()
    assert "GW2.md" not in files
    assert "GW3.md" in files
    assert "Gameweek reports/GW2/GW2.md" in files
    assert "Gameweek reports/GW3/GW3 Detailed Report.md" in files
    status = git("show", "--name-status", "-M", "--format=", "main", cwd=remote)
    assert "R100\tGW2.md\tGameweek reports/GW2/GW2.md" in status
    assert git("status", "--porcelain", cwd=clone).strip() == ""


def test_a_backup_commit_to_the_moved_verdict_rebases_onto_the_move(box, tmp_path):
    # The other scheduler appends GW2's Looking back to the root GW2.md and
    # pushes while this tick is moving that file: the tick's rebase must carry
    # its rename over the edit, and the edit must land in the moved file.
    clone, remote = box
    seed_verdict(clone, 2, "# GW2\n\nhold the transfer\n")
    peer = tmp_path / "peer"
    git("clone", "-q", str(remote), str(peer), cwd=tmp_path)
    git("config", "user.name", "Peer", cwd=peer)
    git("config", "user.email", "peer@example.invalid", cwd=peer)
    stub_run(
        clone,
        f'( cd "{peer}" && printf "\\n\\n<!-- looking-back gw2 -->\\nreview\\n" >> GW2.md'
        ' && git commit -qam review && git push -q origin HEAD:main )\n' + NEW_WEEK,
    )

    tick(clone, tmp_path)

    files = git("ls-tree", "-r", "--name-only", "main", cwd=remote).splitlines()
    assert "GW2.md" not in files and "GW3.md" in files
    moved = git("show", "main:Gameweek reports/GW2/GW2.md", cwd=remote)
    assert moved == "# GW2\n\nhold the transfer\n\n\n<!-- looking-back gw2 -->\nreview\n"


def test_a_tick_on_a_box_with_no_reports_yet_still_commits(box, tmp_path):
    # No GW*.md and no "Gameweek reports/" anywhere: git add fails on a
    # pathspec that matches nothing, so the tick must not ask it to.
    clone, remote = box
    (clone / "state" / "aigaffer.db").write_text("v2")

    tick(clone, tmp_path)

    assert git("show", "main:state/aigaffer.db", cwd=remote) == "v2"


def test_a_detailed_write_interrupted_mid_way_is_never_committed(tmp_path, monkeypatch):
    # Both detailed writers go through a temp file renamed into place, and
    # the tick adds state/ and "Gameweek reports": a crash between
    # the write and the rename must leave nothing the next commit picks up.
    # Each writer is crashed at its rename, so the names checked are the
    # ones it really leaves behind, and git itself is asked about them
    # against this repository's .gitignore. The finished files must still
    # be committed, so they are checked not to be ignored.
    from types import SimpleNamespace

    from aigaffer import orchestrator
    from aigaffer.detailed.snapshot import write_snapshot
    from tests.fixtures import config

    real = os.replace

    def crash(source, target):
        raise OSError("killed mid-write")

    # Each crash in a checkout of its own: the report writer writes a
    # snapshot first, and that write would rename away the first's leftover.
    first, second = tmp_path / "snapshot", tmp_path / "report"
    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError):
        write_snapshot(first / "state", 2, "scout", {"gw": 2})

    # The report writer: its snapshot lands, and its own rename is the crash.
    monkeypatch.setattr(
        os, "replace",
        lambda source, target: crash(source, target)
        if str(target).endswith(".md") else real(source, target),
    )
    monkeypatch.setattr(orchestrator, "load_snapshots", lambda *_: [{}])
    monkeypatch.setattr(orchestrator, "render_detailed", lambda *_: "# GW2 Detailed Report\n")
    monkeypatch.setattr(orchestrator, "deadline_text", lambda _: "")
    with pytest.raises(OSError):
        orchestrator._write_detailed(
            config(state_dir=second / "state"), SimpleNamespace(id=2, deadline_time=datetime(2025, 8, 22, 17, 30, tzinfo=UTC)), "scout", {"gw": 2}
        )
    monkeypatch.setattr(os, "replace", real)

    left = sorted(
        path.relative_to(root).as_posix()
        for root in (first, second)
        for path in root.rglob("*.tmp")
    )
    assert left == [
        "Gameweek reports/GW2/.GW2 Detailed Report.md.tmp",
        "state/detailed/.gw2-scout.json.tmp",
    ]

    def ignored(path: str) -> bool:
        check = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", path], cwd=ROOT
        )
        return check.returncode == 0

    for path in left:
        assert ignored(path), path
    for path in (
        "Gameweek reports/GW2/GW2 Detailed Report.md",
        "Gameweek reports/GW2/GW2.md",
        "GW2.md",
        "state/detailed/gw2-scout.json",
    ):
        assert not ignored(path), path


def test_the_workflow_commits_the_reports_and_their_moves_when_there_are_any():
    # The GitHub Actions twin of the tick's commit step: pathspecs with -A,
    # so a verdict moved into its week's folder stages as a rename, and each
    # guarded, because the step runs even after a run that died before
    # writing anything and git add fails on a pathspec that matches nothing.
    workflow = (ROOT / ".github" / "workflows" / "gaffer.yml").read_text()

    assert "for spec in 'GW*.md' 'Gameweek reports'; do" in workflow
    assert 'git ls-files --cached --others --exclude-standard -- "$spec"' in workflow
    assert 'git add -A -- "$spec"' in workflow
    assert "LATEST.md" not in workflow
    assert "[ -d reports ]" not in workflow


def test_a_moved_verdicts_interrupted_rewrite_is_never_committed():
    # A review appended to a verdict in its week's folder, or a link added to
    # it, goes through a leading-dot temp file there too.
    def ignored(path: str) -> bool:
        check = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", path], cwd=ROOT
        )
        return check.returncode == 0

    assert ignored("Gameweek reports/GW2/.GW2.md.tmp")
    assert ignored(".GW2.md.tmp")


def test_a_tick_with_nothing_to_send_pushes_nothing(box, tmp_path):
    clone, remote = box

    tick(clone, tmp_path)

    assert git("rev-list", "--count", "main", cwd=remote).strip() == "1"


@pytest.mark.skipif(
    shutil.which("flock") is None,
    reason="util-linux flock(1) is the VM's; macOS has none",
)
def test_the_inbox_waits_while_a_tick_holds_the_state_lock(tmp_path):
    lock = tmp_path / "state.lock"
    holder = subprocess.Popen(["flock", str(lock), "sleep", "2"])
    time.sleep(0.5)  # let the shell's flock take it first
    started = time.monotonic()
    with state_lock(lock):
        waited = time.monotonic() - started
    holder.wait()

    assert waited >= 1.0


def test_a_tick_without_flock_warns_and_still_runs(box, tmp_path):
    # No flock means no state lock — but a tick that stood down would stop
    # the reports, the worse failure, so it says so on stderr and runs.
    clone, remote = box
    (clone / "state" / "executed").mkdir()
    (clone / "state" / "executed" / "gw2.json").write_text('{"gw": 2}\n')

    result = tick(clone, tmp_path, path=path_without_flock(tmp_path))

    assert "flock" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert git("rev-list", "--count", "main", cwd=remote).strip() == "2"


def test_a_crashed_inbox_left_uncommitted_cannot_wedge_the_tick(box, tmp_path):
    # An inbox that died between writing state/executed/gw2.json and
    # committing it leaves a dirty tracked file; once the remote moves on, a
    # plain ``git pull --rebase`` refuses ("cannot pull with rebase: You have
    # unstaged changes") and, under set -e, every tick after it dies there.
    # --autostash on the first pull carries the row across the rebase.
    clone, remote = box
    (clone / "state" / "executed").mkdir()
    row = clone / "state" / "executed" / "gw2.json"
    row.write_text('{"gw": 2}\n')
    git("add", ".", cwd=clone)
    git("commit", "-qm", "chore: record transfers made (inbox)", cwd=clone)
    git("push", "-q", "origin", "HEAD:main", cwd=clone)
    row.write_text('{"gw": 2, "verdicts": 2}\n')  # the crashed inbox's write
    elsewhere = tmp_path / "elsewhere"
    git("clone", "-q", str(remote), str(elsewhere), cwd=tmp_path)
    (elsewhere / "GW2.md").write_text("report\n")
    git("add", "GW2.md", cwd=elsewhere)
    git(
        "-c", "user.name=Other", "-c", "user.email=other@example.invalid",
        "commit", "-qm", "chore: gaffer run (github)", cwd=elsewhere,
    )
    git("push", "-q", "origin", "HEAD:main", cwd=elsewhere)

    tick(clone, tmp_path)

    assert git("show", "main:state/executed/gw2.json", cwd=remote) == (
        '{"gw": 2, "verdicts": 2}\n'
    )
    assert git("show", "main:GW2.md", cwd=remote) == "report\n"


@pytest.fixture
def inbox_box(tmp_path):
    """The real inbox-tick.sh in a checkout of its own, with a stub
    interpreter that leaves a mark when the inbox would have run."""
    clone = tmp_path / "box"
    (clone / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPTS / "inbox-tick.sh", clone / "scripts" / "inbox-tick.sh")
    python = clone / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\necho ran > "$AIGAFFER_INBOX_DIR/ran"\n')
    python.chmod(0o755)
    return clone


def inbox_tick(clone: Path, tmp_path: Path, *, path: str | None = None):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "AIGAFFER_INBOX_DIR": str(tmp_path / "inbox"),
    }
    if path is not None:
        env["PATH"] = path
    return subprocess.run(
        ["sh", str(clone / "scripts" / "inbox-tick.sh")],
        cwd=clone, env=env, capture_output=True, text=True,
    )


def test_the_inbox_without_flock_fails_loudly_and_reads_nothing(inbox_box, tmp_path):
    # Unlike the tick, the inbox has no reason to run unlocked: a minute's
    # inbox overlapping the last could answer one message twice. exit 1 puts
    # it in systemctl's failed units, where a silent exit 0 would not.
    (inbox_box / ".env").write_text("TELEGRAM_BOT_TOKEN=test\n")

    result = inbox_tick(inbox_box, tmp_path, path=path_without_flock(tmp_path))

    assert result.returncode == 1
    assert "flock" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert not (tmp_path / "inbox" / "ran").exists()


@pytest.mark.parametrize("env_file", [None, "TELEGRAM_BOT_TOKEN=FILL_ME\n"])
def test_the_inbox_stands_down_without_secrets_and_says_so(
    inbox_box, tmp_path, env_file
):
    if env_file is not None:
        (inbox_box / ".env").write_text(env_file)

    result = inbox_tick(inbox_box, tmp_path)

    assert result.returncode == 0
    assert ".env" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert not (tmp_path / "inbox" / "ran").exists()


def failing_python(clone: Path, writes: str | None) -> None:
    """The stub interpreter: write ``writes`` into the store (or nothing), then fail."""
    body = "#!/bin/sh\n"
    if writes is not None:
        body += f"printf '{writes}' > state/aigaffer.db\n"
    body += "exit 1\n"
    python = clone / ".venv" / "bin" / "python"
    python.write_text(body)
    python.chmod(0o755)


def test_a_failing_run_still_commits_what_it_wrote_and_exits_non_zero(box, tmp_path):
    clone, remote = box
    failing_python(clone, "reviewed")

    result = tick(clone, tmp_path, check=False)

    assert result.returncode == 1
    blob = git("show", "main:state/aigaffer.db", cwd=remote)
    assert blob == "reviewed"


def test_a_failing_run_that_wrote_nothing_still_exits_non_zero(box, tmp_path):
    clone, remote = box
    failing_python(clone, None)

    result = tick(clone, tmp_path, check=False)

    assert result.returncode == 1
    assert git("rev-list", "--count", "main", cwd=remote).strip() == "1"
