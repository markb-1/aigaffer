"""The other scheduler's store, read from the branch the two of them share.

Two schedulers tick the same store — a VM at :35, GitHub's cron at :50 — and
the store travels between them as a commit on main. Each tick reads its copy
before it starts and stands down when the report exists; but a manager run is
minutes long, and a tick that starts inside those minutes reads a store that
does not know yet. So the question is asked a second time, right before the
phone: fetch main, read the store as it stands there, and answer from that.

The fetch is the only network the check needs, and the read is ``git show``
of one blob into a temporary file — nothing is merged, and the working tree
is exactly as it was. A check that cannot be made fails open: a report that
goes out twice is a nuisance, a report silenced by a flaky fetch is the
failure the whole arrangement exists to prevent.
"""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from aigaffer.store import DB_NAME, Store

REMOTE = "origin"
# The branch both schedulers commit to. The workflow's commit step pushes to
# whatever ref it ran on, so a dispatch from another branch would be asking
# about the wrong one — a dispatch never asks, and the schedule runs on main.
BRANCH = "main"
# Where the committed store lives in the repository: Config's default state
# directory, and the file name every host keeps it under.
STORE = f"state/{DB_NAME}"
TIMEOUT_SECONDS = 60

UNANSWERED = "the peer scheduler could not be asked ({reason}) — carrying on"


def peer_has_run(repo: Path, gw: int, mode: str) -> bool:
    """Whether ``gw``'s ``mode`` report is recorded in the store on the
    shared branch — the peer scheduler's word, as of right now."""
    try:
        _git(repo, "fetch", "-q", REMOTE, BRANCH)
    except (subprocess.SubprocessError, OSError) as error:
        print(UNANSWERED.format(reason=_reason(error)))
        return False
    try:
        blob = _git(repo, "show", f"FETCH_HEAD:{STORE}")
    except subprocess.SubprocessError:
        # No store on the branch yet: nothing has run, which is an answer.
        return False
    # Whatever is on the branch under the store's name — a truncated push, a
    # file that is not SQLite — the question must not take the run down with
    # it, not here, after the manager has been paid for.
    path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as copy:
            copy.write(blob)
            path = Path(copy.name)
        return Store(path).has_run(gw, mode)
    except (OSError, sqlite3.Error) as error:
        print(UNANSWERED.format(reason=_reason(error)))
        return False
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


# The question below is asked by a tick that has a minute in all, and a fetch
# left running would still be there when the runner's own git starts.
BEHIND_TIMEOUT_SECONDS = 10


def checkout_behind(repo: Path, path: str) -> bool:
    """Whether the peer has pushed a ``path`` this checkout does not have.

    What :func:`peer_has_run` cannot say of a file that is written again and
    again: that it is there is no news, only that it has moved on. The
    comparison is of commits — a change not committed, or not pushed, is this
    checkout's own. Fails open, like every question here.
    """
    try:
        _git(repo, "fetch", "-q", REMOTE, BRANCH, timeout=BEHIND_TIMEOUT_SECONDS)
        theirs = _blob(repo, "FETCH_HEAD", path)
        if theirs is None or theirs == _blob(repo, "HEAD", path):
            return False
        try:
            base = _git(repo, "merge-base", "HEAD", "FETCH_HEAD").decode().strip()
        except subprocess.CalledProcessError:
            return True  # a shallow clone: the two differ, and no telling how
        return theirs != _blob(repo, base, path)
    except (subprocess.SubprocessError, OSError) as error:
        print(UNANSWERED.format(reason=_reason(error)))
        return False


def _blob(repo: Path, commit: str, path: str) -> str | None:
    """The id of ``path``'s contents at ``commit``; None for not there."""
    listed = _git(repo, "ls-tree", commit, "--", path).decode().split()
    return listed[2] if listed else None


def _git(
    repo: Path, *args: str, input: bytes | None = None, timeout: float = TIMEOUT_SECONDS
) -> bytes:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        timeout=timeout,
        input=input,
        # Never a prompt: a tick with nobody at the keyboard waits out the
        # timeout on one, and a claim is never worth that.
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    return done.stdout


def _reason(error: Exception) -> str:
    if isinstance(error, subprocess.CalledProcessError):
        return f"git {_step(error.cmd[3:])} exited {error.returncode}"
    return type(error).__name__


def _step(args: list[str]) -> str:
    """The git subcommand in ``args``, past any ``-c name=value`` pairs."""
    rest = list(args)
    while len(rest) >= 2 and rest[0] == "-c":
        rest = rest[2:]
    return rest[0] if rest else "?"


# --- the primary's claim on the run it is in the middle of -----------------
#
# The question above is answered only once a report is recorded, and a
# deadline run is a quarter of an hour long: the backup's tick, fifteen
# minutes behind the primary's, starts while the primary is still thinking,
# finds nothing recorded, and pays for a second manager. So the primary says
# so the moment it starts. The claim is one commit on a ref of its own — not a
# branch, not a tag, so no workflow fires on it and nothing that pushes main
# ever sees it — whose message is a line of JSON: which week, which report,
# whose tick, when it started, and whether it is still running.
#
# One writer: the primary, whose ticks hold the state lock end to end, so a
# forced push is safe. The backup only reads. A claim expires on its age
# alone, and the age outlives the unit that wrote it — systemd kills the
# primary's tick at forty minutes — so a stale claim belongs to a dead run
# and can never silence the backup past it. Everything here fails open.

CLAIM_REF = "refs/gaffer/claim"
CLAIM_TTL = timedelta(minutes=45)
# A claim stamped further ahead of our clock than this is not skew but a
# claim we cannot make sense of, and one we cannot make sense of is no claim.
CLAIM_SKEW = timedelta(minutes=5)
CLAIM_VERSION = 1
RUNNING = "running"
FINISHED = "finished"
# Who the claim's commits are by. Nothing reads it; a fresh clone with no
# identity of its own must still be able to write one.
CLAIM_AUTHOR = ("-c", "user.name=aigaffer-bot", "-c", "user.email=bot@aigaffer.local")

NOT_CLAIMED = "the run could not be claimed ({reason}) — carrying on"
NOT_RELEASED = "the run's claim could not be released ({reason}) — it expires on its own"
CLAIM_UNREAD = "the peer's claim could not be read ({reason}) — carrying on"
PEER_RUNNING = (
    "the peer scheduler is running GW{gw} {mode} (claimed {age} min ago by {host})"
    " — standing down"
)


@dataclass(frozen=True)
class Claim:
    """One scheduler's word that it is running ``gw``'s ``mode`` report."""

    gw: int
    mode: str
    host: str
    started_at: datetime
    state: str

    def message(self) -> str:
        return json.dumps(
            {
                "v": CLAIM_VERSION,
                "state": self.state,
                "gw": self.gw,
                "mode": self.mode,
                "host": self.host,
                "started_at": self.started_at.isoformat(),
            }
        )

    @classmethod
    def parse(cls, text: str) -> "Claim":
        """The claim in a ref's message; ValueError for anything else."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError("not JSON") from error
        if not isinstance(data, dict) or data.get("v") != CLAIM_VERSION:
            raise ValueError("not a claim")
        gw, mode, host, state = (data.get(key) for key in ("gw", "mode", "host", "state"))
        if not isinstance(gw, int) or isinstance(gw, bool):
            raise ValueError("no gameweek")
        if not all(isinstance(value, str) for value in (mode, host, state)):
            raise ValueError("a field is missing")
        if state not in (RUNNING, FINISHED):
            raise ValueError("an unknown state")
        started = datetime.fromisoformat(str(data.get("started_at")))
        if started.tzinfo is None:
            raise ValueError("a time with no zone")
        return cls(gw=gw, mode=mode, host=host, started_at=started, state=state)


def claim_run(repo: Path, gw: int, mode: str, host: str, now: datetime) -> Claim | None:
    """Claim ``gw``'s ``mode`` as running, from ``now``; the claim written, or
    None when it could not be — which is one line on stderr and never the run's
    business: the backup then decides as it did before claims existed."""
    claim = Claim(gw=gw, mode=mode, host=host, started_at=now, state=RUNNING)
    try:
        _push_claim(repo, claim)
    except (subprocess.SubprocessError, OSError) as error:
        print(NOT_CLAIMED.format(reason=_reason(error)), file=sys.stderr)
        return None
    return claim


def release_run(repo: Path, claim: Claim) -> None:
    """Mark ``claim`` finished, so the backup is free at once rather than when
    it expires. Never raises; a release that fails leaves the claim to age."""
    try:
        _push_claim(repo, replace(claim, state=FINISHED))
    except (subprocess.SubprocessError, OSError) as error:
        print(NOT_RELEASED.format(reason=_reason(error)), file=sys.stderr)


def peer_running(repo: Path, gw: int, now: datetime) -> Claim | None:
    """The peer's fresh claim on ``gw``, or None — for no claim, a stale or
    finished one, one for another week, and every claim that cannot be read.

    Fresh is running and younger than :data:`CLAIM_TTL`. A claim for another
    gameweek is the clock's edge case, not this week's run, and the backup
    keeps the week it was asked about."""
    try:
        _git(repo, "fetch", "-q", REMOTE, CLAIM_REF)
        text = _git(repo, "log", "-1", "--format=%B", "FETCH_HEAD").decode()
    except (subprocess.SubprocessError, OSError) as error:
        print(CLAIM_UNREAD.format(reason=_reason(error)))
        return None
    try:
        claim = Claim.parse(text.strip())
    except ValueError as error:
        print(CLAIM_UNREAD.format(reason=str(error)))
        return None
    age = now - claim.started_at
    if age < -CLAIM_SKEW:
        print(CLAIM_UNREAD.format(reason="stamped in the future"))
        return None
    if claim.state != RUNNING or claim.gw != gw or age >= CLAIM_TTL:
        return None
    print(
        PEER_RUNNING.format(
            gw=claim.gw, mode=claim.mode, host=claim.host,
            age=max(0, int(age.total_seconds() // 60)),
        )
    )
    return claim


def _push_claim(repo: Path, claim: Claim) -> None:
    # Plumbing only: the empty tree written (a fresh clone has never needed
    # one), a commit on it, and a forced push of that commit to the claim's
    # ref. HEAD, the index and the working tree are never touched, and
    # nothing here can reach main.
    tree = _git(repo, "mktree", input=b"").decode().strip()
    sha = _git(repo, *CLAIM_AUTHOR, "commit-tree", tree, "-m", claim.message()).decode().strip()
    _git(repo, "push", "-q", "-f", REMOTE, f"{sha}:{CLAIM_REF}")
