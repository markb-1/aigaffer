"""The primary's word that it is mid-run, for the backup to read before it starts.

The store says when a report has been recorded, but a deadline run is a
quarter of an hour long and the backup ticks fifteen minutes behind the
primary: it starts while the primary is still thinking, sees nothing recorded,
and pays for a second manager. So the primary claims the run on a ref of its
own the moment it starts, and the backup stands down on a fresh claim. A claim
expires on age alone, so a primary that died mid-run can never silence the
backup for longer than its own unit could have lived, and everything that
cannot be read fails open.

Every test here works against local bare repositories. None of them may reach
the real remote.
"""

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from aigaffer import __main__ as cli
from aigaffer import peer
from aigaffer.peer import (
    CLAIM_REF,
    CLAIM_TTL,
    FINISHED,
    RUNNING,
    Claim,
    claim_run,
    peer_running,
    release_run,
)
from tests.test_orchestrator import (
    bootstrap_due_in,
    chips_off_from_the_environment,  # noqa: F401 — autouse: chips off, as there
    decided,
    pipeline_routes,
    serve,
    store,  # noqa: F401 — the CLI's configured environment, a fixture
    stub_gaffer,
)
from tests.test_peer import git

NOW = datetime(2026, 12, 11, 19, 36, tzinfo=UTC)


@pytest.fixture
def hub(tmp_path) -> Path:
    """A bare hub with one commit on main, as GitHub would be."""
    hub = tmp_path / "hub.git"
    git("init", "-q", "--bare", "-b", "main", str(hub), cwd=tmp_path)
    seed = tmp_path / "seed"
    git("clone", "-q", str(hub), str(seed), cwd=tmp_path)
    (seed / "README.md").write_text("gaffer\n")
    git("add", "README.md", cwd=seed)
    git("commit", "-q", "-m", "init", cwd=seed)
    git("push", "-q", "origin", "HEAD:main", cwd=seed)
    return hub


def clone(hub: Path, name: str, *, depth: int | None = None) -> Path:
    where = hub.parent / name
    extra = ["--depth", str(depth)] if depth else []
    git("clone", "-q", *extra, f"file://{hub}", str(where), cwd=hub.parent)
    return where


def remote_message(hub: Path) -> dict:
    done = subprocess.run(
        ["git", "-C", str(hub), "log", "-1", "--format=%B", CLAIM_REF],
        check=True, capture_output=True, text=True,
    )
    return json.loads(done.stdout)


def push_raw(hub: Path, message: str) -> None:
    """Put anything at all on the claim ref, as a broken writer might."""
    writer = clone(hub, f"raw-{abs(hash(message)) % 10**6}")
    tree = subprocess.run(
        ["git", "-C", str(writer), "mktree"], input=b"", check=True, capture_output=True
    ).stdout.decode().strip()
    sha = subprocess.run(
        ["git", "-C", str(writer), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "commit-tree", tree, "-m", message],
        check=True, capture_output=True,
    ).stdout.decode().strip()
    git("push", "-q", "-f", "origin", f"{sha}:{CLAIM_REF}", cwd=writer)


def head_state(repo: Path) -> tuple[str, str]:
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                            check=True, capture_output=True, text=True).stdout
    return head, status


# --- writing the claim -----------------------------------------------------


def test_a_claim_lands_on_its_own_ref_from_a_fresh_clone(hub):
    # A fresh clone is the VM's state: it has never written an empty tree.
    vm = clone(hub, "vm")
    before = head_state(vm)
    main_before = subprocess.run(["git", "-C", str(hub), "rev-parse", "main"],
                                 check=True, capture_output=True, text=True).stdout

    written = claim_run(vm, 15, "deadline", "vm", NOW)

    assert written == Claim(gw=15, mode="deadline", host="vm", started_at=NOW, state=RUNNING)
    assert remote_message(hub) == {
        "v": 1, "state": "running", "gw": 15, "mode": "deadline", "host": "vm",
        "started_at": NOW.isoformat(),
    }
    assert head_state(vm) == before, "HEAD, index and working tree untouched"
    assert subprocess.run(["git", "-C", str(hub), "rev-parse", "main"],
                          check=True, capture_output=True, text=True).stdout == main_before


def test_a_release_overwrites_the_claim_as_finished(hub):
    vm = clone(hub, "vm")
    written = claim_run(vm, 15, "deadline", "vm", NOW)

    release_run(vm, written)

    assert remote_message(hub)["state"] == FINISHED
    assert remote_message(hub)["started_at"] == NOW.isoformat()


def test_a_second_claim_replaces_the_first(hub):
    vm = clone(hub, "vm")
    claim_run(vm, 15, "scout", "vm", NOW)
    claim_run(vm, 15, "deadline", "vm", NOW + timedelta(hours=1))

    assert remote_message(hub)["mode"] == "deadline"


def test_a_claim_that_cannot_be_pushed_never_raises(tmp_path, capsys):
    lone = tmp_path / "lone"
    git("init", "-q", "-b", "main", str(lone), cwd=tmp_path)

    assert claim_run(lone, 15, "deadline", "vm", NOW) is None
    release_run(lone, Claim(15, "deadline", "vm", NOW, RUNNING))
    assert "claim" in capsys.readouterr().err


def test_no_git_at_all_never_raises(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))

    assert claim_run(tmp_path, 15, "deadline", "vm", NOW) is None
    assert peer_running(tmp_path, 15, NOW) is None


# --- reading it -------------------------------------------------------------


def test_a_fresh_running_claim_is_the_peer_running(hub, capsys):
    claim_run(clone(hub, "vm"), 15, "deadline", "vm", NOW)
    # GitHub's checkout: one commit deep, no claim ref of its own.
    backup = clone(hub, "backup", depth=1)

    found = peer_running(backup, 15, NOW + timedelta(minutes=16))

    assert found is not None and (found.gw, found.mode, found.host) == (15, "deadline", "vm")
    assert "running GW15 deadline (claimed 16 min ago by vm)" in capsys.readouterr().out


def test_a_claim_expires_on_age_alone(hub):
    claim_run(clone(hub, "vm"), 15, "deadline", "vm", NOW)
    backup = clone(hub, "backup")

    assert peer_running(backup, 15, NOW + CLAIM_TTL - timedelta(seconds=1)) is not None
    assert peer_running(backup, 15, NOW + CLAIM_TTL) is None


def test_the_ttl_outlives_the_unit_that_wrote_it():
    # systemd kills the primary's unit at TimeoutStartSec=2400; a claim any
    # older than that belongs to a dead run, and one younger may be alive.
    assert CLAIM_TTL > timedelta(seconds=2400)
    assert CLAIM_TTL <= timedelta(minutes=45)


def test_a_finished_claim_is_no_peer_running(hub):
    vm = clone(hub, "vm")
    release_run(vm, claim_run(vm, 15, "deadline", "vm", NOW))

    assert peer_running(clone(hub, "backup"), 15, NOW + timedelta(minutes=5)) is None


def test_a_claim_for_another_gameweek_is_no_peer_running(hub):
    claim_run(clone(hub, "vm"), 14, "deadline", "vm", NOW)

    assert peer_running(clone(hub, "backup"), 15, NOW + timedelta(minutes=5)) is None


def test_a_claim_from_the_future_is_unreadable(hub, capsys):
    claim_run(clone(hub, "vm"), 15, "deadline", "vm", NOW + timedelta(minutes=10))

    assert peer_running(clone(hub, "backup"), 15, NOW) is None
    assert "claim" in capsys.readouterr().out


def test_small_clock_skew_still_reads_as_fresh(hub):
    claim_run(clone(hub, "vm"), 15, "deadline", "vm", NOW + timedelta(minutes=2))

    assert peer_running(clone(hub, "backup"), 15, NOW) is not None


@pytest.mark.parametrize(
    "message",
    [
        "not json at all",
        "[1, 2, 3]",
        json.dumps({"v": 2, "state": "running", "gw": 15, "mode": "deadline",
                    "host": "vm", "started_at": NOW.isoformat()}),
        json.dumps({"v": 1, "state": "running", "gw": 15, "mode": "deadline", "host": "vm"}),
        json.dumps({"v": 1, "state": "running", "gw": "15", "mode": "deadline",
                    "host": "vm", "started_at": NOW.isoformat()}),
        json.dumps({"v": 1, "state": "running", "gw": 15, "mode": "deadline",
                    "host": "vm", "started_at": "yesterday"}),
        json.dumps({"v": 1, "state": "paused", "gw": 15, "mode": "deadline",
                    "host": "vm", "started_at": NOW.isoformat()}),
        json.dumps({"v": 1, "state": "running", "gw": 15, "mode": "deadline",
                    "host": "vm", "started_at": "2026-12-11T19:36:00"}),
    ],
)
def test_a_corrupt_claim_fails_open(hub, message, capsys):
    push_raw(hub, message)

    assert peer_running(clone(hub, "backup"), 15, NOW + timedelta(minutes=1)) is None
    assert "claim" in capsys.readouterr().out


def test_no_claim_ref_yet_fails_open(hub, capsys):
    assert peer_running(clone(hub, "backup"), 15, NOW) is None
    assert "claim" in capsys.readouterr().out


def test_no_remote_fails_open(tmp_path, capsys):
    lone = tmp_path / "lone"
    git("init", "-q", "-b", "main", str(lone), cwd=tmp_path)

    assert peer_running(lone, 15, NOW) is None
    assert "claim" in capsys.readouterr().out


# --- through the command line ----------------------------------------------


@pytest.fixture
def tick(monkeypatch):
    """A due deadline tick with a manager, and a record of the claim calls."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    serve(monkeypatch, pipeline_routes(bootstrap=bootstrap_due_in(12)))
    gaffer = stub_gaffer(monkeypatch, decided)
    calls: list = []
    monkeypatch.setattr(cli, "peer_has_run", lambda *a: calls.append(("has_run", *a[1:])) or False)

    def fake_claim(repo, gw, mode, host, now):
        calls.append(("claim", gw, mode, host))
        return Claim(gw, mode, host, now, RUNNING)

    monkeypatch.setattr(cli, "claim_run", fake_claim)
    monkeypatch.setattr(cli, "release_run", lambda repo, c: calls.append(("release", c.gw, c.mode)))
    monkeypatch.setattr(
        cli, "peer_running",
        lambda repo, gw, now: calls.append(("peer_running", gw)) or None,
    )
    return calls, gaffer


def test_the_suite_never_carries_a_scheduler_role():
    # CI runs under GITHUB_ACTIONS=true; without the conftest fixture every
    # CLI test there would take the backup's role and fetch the real claim.
    import os

    assert "GITHUB_ACTIONS" not in os.environ
    assert "AIGAFFER_TICK_LABEL" not in os.environ


def test_the_primary_claims_before_the_run_and_releases_after(monkeypatch, tick, store):
    calls, gaffer = tick
    monkeypatch.setenv("AIGAFFER_TICK_LABEL", "vm")

    assert cli.main(["auto"]) == 0

    claims = [c for c in calls if c[0] in ("claim", "release")]
    assert claims == [("claim", 2, "deadline", "vm"), ("release", 2, "deadline")]
    assert not any(c[0] == "peer_running" for c in calls), "the primary never reads a claim"
    assert store.has_run(2, "deadline") is True


def test_the_primary_releases_even_when_the_run_fails(monkeypatch, tick, store):
    calls, _ = tick
    monkeypatch.setenv("AIGAFFER_TICK_LABEL", "vm")

    def boom(*args, **kwargs):
        raise RuntimeError("the run fell over")

    monkeypatch.setattr(cli, "run_pipeline", boom)

    with pytest.raises(RuntimeError):
        cli.main(["auto"])

    assert ("release", 2, "deadline") in calls


def test_a_claim_that_failed_is_not_released(monkeypatch, tick, store):
    calls, _ = tick
    monkeypatch.setenv("AIGAFFER_TICK_LABEL", "vm")
    monkeypatch.setattr(cli, "claim_run", lambda *a: calls.append(("claim",)) or None)

    assert cli.main(["auto"]) == 0

    assert not any(c[0] == "release" for c in calls)
    assert store.has_run(2, "deadline") is True, "a failed claim never stops the primary"


def test_the_backup_stands_down_on_a_fresh_claim(monkeypatch, tick, store):
    calls, gaffer = tick
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(
        cli, "peer_running",
        lambda repo, gw, now: Claim(gw, "deadline", "vm", now - timedelta(minutes=16), RUNNING),
    )

    assert cli.main(["auto"]) == 0

    assert gaffer.consults == [], "no manager paid for"
    assert store.has_run(2, "deadline") is False
    assert not any(c[0] in ("claim", "release") for c in calls), "the backup never writes"


def test_the_backup_stands_down_when_the_peer_just_recorded_it(monkeypatch, tick, store):
    calls, gaffer = tick
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(cli, "peer_has_run", lambda repo, gw, mode: (gw, mode) == (2, "deadline"))

    assert cli.main(["auto"]) == 0

    assert gaffer.consults == []
    assert store.has_run(2, "deadline") is False


def test_the_backup_runs_when_there_is_no_fresh_claim(monkeypatch, tick, store):
    calls, gaffer = tick
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    # A label in the backup's environment does not make it a primary.
    monkeypatch.setenv("AIGAFFER_TICK_LABEL", "vm")

    assert cli.main(["auto"]) == 0

    assert ("peer_running", 2) in calls
    assert not any(c[0] in ("claim", "release") for c in calls)
    assert len(gaffer.consults) == 1
    assert store.has_run(2, "deadline") is True


def test_a_person_at_the_keyboard_neither_claims_nor_reads(monkeypatch, tick, store):
    calls, _ = tick

    assert cli.main(["auto"]) == 0

    assert not any(c[0] in ("claim", "release", "peer_running") for c in calls)


@pytest.mark.parametrize("argv", [["auto", "--force"], ["auto", "--dry-run"], ["deadline"]])
@pytest.mark.parametrize("role", [("AIGAFFER_TICK_LABEL", "vm"), ("GITHUB_ACTIONS", "true")])
def test_forced_dry_or_named_runs_never_touch_the_claim(monkeypatch, tick, store, argv, role):
    calls, _ = tick
    monkeypatch.setenv(*role)

    assert cli.main(argv) == 0

    assert not any(c[0] in ("claim", "release", "peer_running") for c in calls)


def test_a_tick_that_stands_down_never_claims(monkeypatch, store):
    # Far from the deadline: nothing to run, nothing to claim.
    serve(monkeypatch, pipeline_routes(bootstrap=bootstrap_due_in(200)))
    monkeypatch.setenv("AIGAFFER_TICK_LABEL", "vm")
    monkeypatch.setattr(cli, "claim_run", lambda *a: pytest.fail("claimed"))
    monkeypatch.setattr(cli, "review_tick", lambda *a, **k: None)

    assert cli.main(["auto"]) == 0


def test_the_claim_carries_nothing_private():
    message = json.loads(Claim(15, "deadline", "vm", NOW, RUNNING).message())

    assert set(message) == {"v", "state", "gw", "mode", "host", "started_at"}
    assert peer.CLAIM_REF.startswith("refs/") and not peer.CLAIM_REF.startswith(
        ("refs/heads/", "refs/tags/")
    ), "a branch or a tag would fire the test workflow on every claim"


def test_a_failed_step_is_named_by_its_subcommand():
    failed = subprocess.CalledProcessError(
        128, ["git", "-C", "/repo", "-c", "user.name=x", "-c", "user.email=y", "commit-tree", "t"]
    )

    assert peer._reason(failed) == "git commit-tree exited 128"
    assert peer._reason(subprocess.CalledProcessError(1, ["git", "-C", "/r", "fetch"])) == (
        "git fetch exited 1"
    )
