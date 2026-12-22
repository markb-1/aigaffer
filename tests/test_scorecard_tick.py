"""The scorecard's tick: which weeks it asks about, what it leaves on disk, and
that a slow, broken or wrong answer costs a week's score and nothing else."""

import json
import sqlite3
import subprocess
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from aigaffer import __main__ as cli
from aigaffer import scorecard as sc
from aigaffer import scorecard_page
from aigaffer.data.models import Bootstrap, Fixture, GwHistory, HistoryRow, LiveStats
from aigaffer.detailed.snapshot import snapshot_path
from aigaffer.peer import checkout_behind
from aigaffer.scorecard import scorecard_tick
from aigaffer.store import Store
from tests.fixtures import config
from tests.test_orchestrator import (
    bootstrap_due_in,
    chips_off_from_the_environment,  # noqa: F401 — autouse: chips off, as there
    pipeline_routes,
    serve,
    store,  # noqa: F401 — the CLI's configured environment, a fixture
)
from tests.test_review_cli import final
from tests.test_scorecard import POSITIONS, PRICES, SQUAD, entry, record

TEAM = 987654
FIRST = datetime(2025, 8, 15, 17, 30, tzinfo=UTC)


def deadline(gw: int) -> datetime:
    return FIRST + timedelta(weeks=gw - 1)


def board(finals: int, weeks: int = 12) -> Bootstrap:
    """``finals`` gameweeks whose points are final, of ``weeks``."""
    return Bootstrap.model_validate({
        "events": [
            {"id": gw, "deadline_time": deadline(gw).isoformat(), "is_next": gw == finals + 1,
             "is_current": gw == finals, "finished": gw <= finals, "data_checked": gw <= finals,
             "average_entry_score": 20}
            for gw in range(1, weeks + 1)
        ],
        "teams": [
            {"id": 1, "name": "Home", "short_name": "HOM", **dict.fromkeys(
                (f"strength_{k}_{v}" for k in ("attack", "defence", "overall") for v in ("home", "away")), 0)},
        ],
        "elements": [
            {"id": pid, "web_name": f"P{pid}", "team": 1, "element_type": position, "now_cost": 50,
             "status": "a", "minutes": 0, "starts": 0, "total_points": 0, "bonus": 0, "saves": 0}
            for pid, position in POSITIONS.items()
        ],
    })


class Api:
    """The FPL API as the tick asks it, every question noted."""

    def __init__(self, finals=3, entered=1):
        self.finals, self.entered = finals, entered
        self.asked: list[tuple] = []
        self.broken: dict[tuple, object] = {}

    def _answer(self, *question):
        self.asked.append(question)
        fault = self.broken.get(question) or self.broken.get(question[0])
        if isinstance(fault, Exception):
            raise fault
        if fault is not None:
            fault()

    def bootstrap(self):
        self._answer("bootstrap")
        return board(self.finals)

    def fixtures(self):
        self._answer("fixtures")
        return [Fixture(id=gw, event=gw, team_h=1, team_a=2) for gw in range(1, 13)]

    def season_history(self, team):
        assert team == TEAM
        self._answer("history")
        return [HistoryRow(event=gw, points=24) for gw in range(self.entered, self.finals + 1)]

    def live(self, gw):
        self._answer("live", gw)
        # Player 10 starts and has no armband: the team's points are 24 and gw.
        return {pid: LiveStats(minutes=90, total_points=2 + gw * (pid == 10)) for pid in POSITIONS}

    def entry_week(self, team, gw):
        assert team == TEAM
        self._answer("entry", gw)
        return entry(points=24 + gw)

    def element_history(self, pid):
        self._answer("prices", pid)
        return [GwHistory(round=gw, minutes=90, total_points=2, value=PRICES[pid]) for gw in range(1, 13)]


def down() -> httpx.HTTPError:
    return httpx.ConnectError(f"https://example.test/entry/{TEAM}/ is down")


@pytest.fixture
def world(tmp_path):
    """A repository root with a README, a store and a settled configuration."""

    class World:
        root = tmp_path
        cfg = config(team_id=TEAM, state_dir=tmp_path / "state")
        store = Store(tmp_path / "state" / "aigaffer.db")
        path = tmp_path / "state" / "eval" / "scorecard.json"

        def advise(self, gw, when=None, **changes):
            """A deadline verdict for ``gw``, saved three hours before it."""
            with sqlite3.connect(self.store.db_path) as db:
                db.execute(
                    "INSERT INTO runs (ts, gw, mode, report_md, decision_json) VALUES (?, ?, 'deadline', '', ?)",
                    ((when or deadline(gw) - timedelta(hours=3)).isoformat(), gw,
                     json.dumps(record(event=gw, **changes))),
                )

        def tick(self, api, **kwargs):
            scorecard_tick(self.cfg, api, self.store, **kwargs)

        @property
        def book(self):
            return json.loads(self.path.read_text(encoding="utf-8"))

        @property
        def tries(self):
            return sc.read_tries(self.path.with_name(sc.TRIES))

        def files(self):
            return {p.relative_to(self.root).as_posix(): p.read_bytes()
                    for p in self.root.rglob("*") if p.is_file() and p.suffix != ".db"}

    (tmp_path / "README.md").write_text(
        f"# top\n\n{scorecard_page.START}\n{scorecard_page.END}\n\nrest\n", encoding="utf-8"
    )
    made = World()
    for gw in (1, 2, 3):
        made.advise(gw)
    return made


# --- filling ----------------------------------------------------------------


def test_every_final_week_is_scored_and_the_page_drawn(world):
    world.tick(Api())
    assert set(world.book["weeks"]) == {"1", "2", "3"}
    assert world.book["weeks"]["2"]["diff"]["points"] == 24 + 2 - 20
    assert world.book["weeks"]["2"]["diff"]["captain_premium"] == 0
    assert (world.root / "state" / "scorecard" / "README.md").exists()
    assert "state/scorecard/README.md" in (world.root / "README.md").read_text(encoding="utf-8")


def test_a_scored_week_is_never_asked_about_again(world):
    world.tick(Api())
    before = world.files()
    api = Api()
    world.tick(api)
    assert api.asked == [("bootstrap",)]
    assert world.files() == before


def called(world, gw):
    world.advise(gw, when=deadline(gw) - timedelta(hours=2), model_minutes={"12": 70.0},
                 adjustments=[{"player_id": 12, "expected_minutes": 80.0, "reason": "r"}])


def as_older_code_left(world, gw):
    """``gw`` in the book with the model's minutes and no split of the calls."""
    book = world.book
    del book["weeks"][str(gw)]["calls"]["split"]
    world.path.write_text(sc._book_text(book), encoding="utf-8")


def test_a_week_scored_before_the_calls_were_split_is_scored_once_more(world):
    called(world, 2)
    world.tick(Api())
    whole = world.book
    as_older_code_left(world, 2)
    api = Api()
    world.tick(api)
    assert world.book == whole
    assert {q[1] for q in api.asked if q[0] in ("live", "entry")} == {2}
    again = Api()
    world.tick(again)
    assert again.asked == [("bootstrap",)]


def test_scoring_a_week_again_changes_nothing_but_the_split(world):
    called(world, 2)
    world.tick(Api())
    whole = world.book
    as_older_code_left(world, 2)
    # Another captain and another average since: the row must not hear of it.
    world.advise(2, when=deadline(2) - timedelta(hours=1), captain=13, vice=12, model_minutes={"12": 70.0},
                 adjustments=[{"player_id": 12, "expected_minutes": 80.0, "reason": "r"}])
    api = Api()
    api.live = lambda gw: {pid: LiveStats(minutes=90, total_points=2 + gw * (pid == 10) + (pid == 2)) for pid in POSITIONS}
    world.tick(api)
    assert world.book == whole


@pytest.mark.parametrize("minutes, model", [(80.0, None), (50.0, {"12": 70.0})], ids=["none", "of-other-calls"])
def test_a_split_that_is_not_of_the_calls_scored_is_none_and_not_asked_for_again(world, minutes, model):
    called(world, 2)
    world.tick(Api())
    as_older_code_left(world, 2)
    before = world.book["weeks"]["2"]
    changes = {} if model is None else {"model_minutes": model}
    world.advise(2, when=deadline(2) - timedelta(hours=1),
                 adjustments=[{"player_id": 12, "expected_minutes": minutes, "reason": "r"}], **changes)
    world.tick(Api())
    after = world.book["weeks"]["2"]
    assert after["calls"].pop("split") is None and after == before
    again = Api()
    world.tick(again)
    assert again.asked == [("bootstrap",)]


def test_a_damaged_row_does_not_stop_the_weeks_after_it(world):
    world.tick(Api(finals=2))
    book = world.book
    book["weeks"]["1"]["calls"] = {"n": 1}
    world.path.write_text(sc._book_text(book), encoding="utf-8")
    world.tick(Api(finals=3))
    assert "3" in world.book["weeks"]


def test_a_week_that_cannot_be_scored_again_stays_as_it_was(world):
    called(world, 2)
    world.tick(Api())
    as_older_code_left(world, 2)
    before = world.book
    api = Api()
    api.broken["live"] = down()
    world.tick(api)
    assert world.book == before


def test_the_next_final_week_costs_its_own_requests(world):
    world.tick(Api(finals=2))
    api = Api(finals=3)
    world.tick(api)
    assert {q[1] for q in api.asked if q[0] in ("live", "entry")} == {3}


def test_weeks_before_the_team_was_entered_are_a_fact_not_a_failure(world):
    world.tick(Api(entered=3))
    assert world.book["weeks"]["1"]["missing"] == dict.fromkeys(sc.MEASURES, "no_entry")
    assert "points" in world.book["weeks"]["3"]["diff"]


def test_a_final_week_the_history_does_not_show_yet_waits(world):
    api = Api()
    api.season_history = lambda team: [HistoryRow(event=1, points=1), HistoryRow(event=2, points=1)]
    world.tick(api)
    assert set(world.book["weeks"]) == {"1", "2"}


def test_a_verdict_saved_after_the_deadline_is_not_the_one_scored(world):
    world.advise(2, when=deadline(2) + timedelta(minutes=1), captain=13, vice=12)
    world.tick(Api())
    assert world.book["weeks"]["2"]["differs"] == []


# --- when the API fails -----------------------------------------------------


def test_the_first_error_ends_the_tick_and_the_week_is_left_to_ask_again(world, capsys):
    api = Api()
    api.broken[("live", 2)] = down()
    world.tick(api)
    # Newest first: 3 was scored, 2 failed, 1 was not asked about.
    assert set(world.book["weeks"]) == {"3"}
    assert world.tries == {"2": 1}
    assert ("live", 1) not in api.asked
    out = capsys.readouterr().out
    assert "ConnectError" in out and str(TEAM) not in out

    world.tick(Api())
    assert set(world.book["weeks"]) == {"1", "2", "3"} and world.tries == {}


def test_one_price_that_fails_leaves_no_permanent_gap(world):
    api = Api()
    api.broken[("prices", 9)] = down()
    world.tick(api)
    assert not world.path.exists() or world.book["weeks"] == {}
    world.tick(Api())
    assert "captain_premium" in world.book["weeks"]["3"]["diff"]


def test_a_week_that_keeps_failing_is_left_until_another_is_scored(world):
    world.tick(Api(finals=2))
    broken = Api(finals=3)
    broken.broken[("entry", 3)] = down()
    for _ in range(sc.MAX_TRIES):
        world.tick(broken)
    broken.asked.clear()
    world.tick(broken)
    assert broken.asked == [("bootstrap",)]

    world.advise(4)
    later = Api(finals=4)
    world.tick(later)
    assert set(world.book["weeks"]) == {"1", "2", "3", "4"}


def test_a_failing_week_does_not_stand_in_front_of_the_others(world):
    api = Api()
    api.broken[("entry", 3)] = down()
    world.tick(api)
    world.tick(api)
    assert set(world.book["weeks"]) == {"1", "2"}


def test_nothing_shared_means_nothing_tried(world):
    api = Api()
    api.broken["fixtures"] = down()
    world.tick(api)
    assert not world.path.exists() and world.tries == {}


def committed(world):
    """The world's root as a clean checkout, with this repository's ignores."""
    (world.root / ".gitignore").write_text(Path(".gitignore").read_text(encoding="utf-8"), encoding="utf-8")
    git("init", "-q", cwd=world.root)
    git("add", ".", cwd=world.root)
    git("commit", "-qm", "start", cwd=world.root)


def dirt(world) -> str:
    return subprocess.run(["git", "status", "--porcelain"], cwd=world.root, capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("already", [0, 2], ids=["first-fill", "one-week-due"])
def test_a_tick_that_could_score_nothing_leaves_nothing_to_commit(world, already):
    if already:
        world.tick(Api(finals=already))
    committed(world)
    api = Api()
    api.broken["live"] = down()
    world.tick(api)
    assert world.tries == {"3": 1}
    assert dirt(world) == ""


@pytest.mark.parametrize("text", ["{half", "[]", '{"3": "x", "a": 1}'])
def test_a_count_of_failures_that_cannot_be_read_is_none(world, text):
    world.path.parent.mkdir(parents=True)
    world.path.with_name(sc.TRIES).write_text(text, encoding="utf-8")
    world.tick(Api())
    assert set(world.book["weeks"]) == {"1", "2", "3"}


# --- answers that are not errors and not answers either ---------------------


def test_points_that_do_not_add_up_to_the_teams_own_are_asked_for_again(world, capsys):
    api = Api()
    real = api.live
    api.live = lambda gw: {} if gw == 3 else real(gw)
    world.tick(api)
    assert not world.path.exists() and world.tries == {"3": 1}
    assert "Unusable" in capsys.readouterr().out
    world.tick(Api())
    assert set(world.book["weeks"]) == {"1", "2", "3"}


@pytest.mark.parametrize("chip", [None, "3xc", "bboost"])
def test_the_teams_points_are_checked_by_the_games_own_rules(chip):
    # 12 (captain) and 14 miss; 6 and 7 come on, 6 for 5 points. The vice, 13,
    # wears the armband. With a bench boost nobody needs to come on.
    actual = {pid: (90, 2) for pid in POSITIONS} | {12: (0, 0), 14: (0, 0), 6: (90, 5)}
    expected = {None: 8 * 2 + 2 + 5 + 2 + 2, "3xc": 8 * 2 + 2 + 5 + 2 + 4, "bboost": 12 * 2 + 5 + 2}[chip]
    # The API serves the subs made, and the armband where it was entered.
    subbed = dict(xi=[1, 3, 4, 5, 8, 9, 10, 11, 6, 13, 7], bench=[2, 12, 14, 15], subs=[(6, 12), (7, 14)])
    given = entry(points=0, chip=chip, **({} if chip == "bboost" else subbed))
    assert sc.fielded_points(given, POSITIONS, actual) == expected


def test_no_fixtures_is_an_answer_to_ask_for_again(world):
    api = Api()
    api.fixtures = lambda: []
    world.tick(api)
    assert not world.path.exists()


def test_fixtures_without_the_weeks_own_are_too(world):
    api = Api()
    api.fixtures = lambda: [Fixture(id=1, event=12, team_h=1, team_a=2)]
    world.tick(api)
    assert not world.path.exists() and world.tries == {"3": 1}


def test_an_empty_price_history_is_not_a_price_nobody_knows(world):
    api = Api()
    real = api.element_history
    api.element_history = lambda pid: [] if pid == 9 else real(pid)
    world.tick(api)
    assert not world.path.exists() and world.tries == {"3": 1}


@pytest.mark.parametrize("text", ["{}", "[]", "5", "{half", '{"players": {"1": {}}, "plans": {}}', '{"fpl": 3}'])
def test_a_malformed_record_of_the_runs_is_as_good_as_none(world, text):
    world.tick(Api())
    without = world.book
    world.path.unlink()
    (world.root / "state" / "eval" / "gw3.json").write_text(text, encoding="utf-8")
    snapshot = snapshot_path(world.root / "state", 3, "deadline")
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(text, encoding="utf-8")
    world.tick(Api())
    assert world.book == without


# --- when it is slow --------------------------------------------------------


def test_a_request_that_hangs_does_not_hold_the_tick(world, capsys):
    release = threading.Event()
    api = Api()
    api.broken[("live", 3)] = release.wait
    started = time.monotonic()
    world.tick(api, seconds=0.4)
    took = time.monotonic() - started
    release.set()
    assert took < 2
    assert not world.path.exists() and world.tries == {"3": 1}
    assert "TimeUp" in capsys.readouterr().out


def test_a_bootstrap_that_hangs_does_not_either(world):
    release = threading.Event()
    api = Api()
    api.broken["bootstrap"] = release.wait
    started = time.monotonic()
    world.tick(api, seconds=0.3)
    release.set()
    assert time.monotonic() - started < 2


def test_a_slow_api_fills_the_weeks_over_several_ticks(world):
    class Slow(Api):
        def _answer(self, *question):
            super()._answer(*question)
            if question[0] == "entry":
                time.sleep(0.25)

    world.tick(Slow(), seconds=0.4)
    some = set(world.book["weeks"])
    assert "3" in some and len(some) < 3
    assert world.tries == {}, "running out of time is not the week's fault"
    for _ in range(3):
        world.tick(Slow(), seconds=0.4)
    assert set(world.book["weeks"]) == {"1", "2", "3"}


# --- when something here is wrong -------------------------------------------


def test_a_week_that_cannot_be_scored_costs_itself_alone(world, monkeypatch, capsys):
    real = sc.score_week

    def wrong_once(week):
        if week.gw == 2:
            raise KeyError("secret words")
        return real(week)

    monkeypatch.setattr(sc, "score_week", wrong_once)
    world.tick(Api())
    assert set(world.book["weeks"]) == {"1", "3"} and world.tries == {"2": 1}
    out = capsys.readouterr().out
    assert "KeyError" in out and "secret words" not in out


def test_a_page_that_failed_is_drawn_by_the_next_quiet_tick(world, monkeypatch, capsys):
    real = scorecard_page.publish

    def boom(*args):
        raise RuntimeError("secret words")

    monkeypatch.setattr(scorecard_page, "publish", boom)
    world.tick(Api())
    assert len(world.book["weeks"]) == 3
    assert "scorecard: the page was not drawn (RuntimeError)" in capsys.readouterr().out
    monkeypatch.setattr(scorecard_page, "publish", real)
    api = Api()
    world.tick(api)
    assert api.asked == [("bootstrap",)]
    assert (world.root / "state" / "scorecard" / "README.md").exists()


@pytest.mark.parametrize("text", ["{half a fi", "[]", '{"v": 1}', '{"v": 1, "weeks": {"3": {"diff": {"points": 4}, "missing": {}}}}', '{"v": 0, "weeks": {"1": {}}}', '{"v": 1, "weeks": {"3": 5}}'])
def test_a_file_that_cannot_be_used_is_built_again(world, text):
    world.path.parent.mkdir(parents=True)
    world.path.write_text(text, encoding="utf-8")
    world.tick(Api())
    assert set(world.book["weeks"]) == {"1", "2", "3"} and world.book["v"] == sc.VERSION


def test_nothing_it_writes_names_the_team(world):
    world.tick(Api())
    assert all(str(TEAM).encode() not in body for body in world.files().values())


def test_an_interrupted_write_leaves_the_last_good_file(world, monkeypatch):
    world.tick(Api(finals=2))
    before = world.files()

    def stopped(*args):
        raise OSError("stopped")

    monkeypatch.setattr(sc.os, "replace", stopped)
    world.tick(Api(finals=3))
    after = world.files()
    left = [name for name in after if name.endswith(".tmp")]
    assert {name: body for name, body in after.items() if name not in left} == before
    for name in left:
        assert subprocess.run(["git", "check-ignore", "--no-index", "-q", name]).returncode == 0, name


# --- the other scheduler ----------------------------------------------------


def test_a_checkout_the_peer_has_moved_past_stands_down(world, capsys):
    api = Api()
    world.tick(api, behind=lambda: True)
    assert api.asked == [("bootstrap",)] and not world.path.exists()
    assert "scorecard: the peer scheduler has scored since" in capsys.readouterr().out


def test_the_peer_is_asked_again_before_anything_is_written(world, capsys):
    answers = iter([False, True])
    world.tick(Api(), behind=lambda: next(answers))
    assert not world.path.exists() and not (world.root / "state" / "scorecard").exists()
    assert "the peer scheduler has scored since" in capsys.readouterr().out


def test_the_second_question_has_time_of_its_own(world):
    release, asked = threading.Event(), []
    api = Api()
    api.broken[("live", 2)] = release.wait
    world.tick(api, behind=lambda: asked.append(1) or False, seconds=0.5)
    release.set()
    assert len(asked) == 2 and set(world.book["weeks"]) == {"3"}


def test_a_tick_that_scored_nothing_has_nothing_to_ask_about(world):
    asked = []
    api = Api()
    api.broken["live"] = down()
    world.tick(api, behind=lambda: asked.append(1) or False)
    assert len(asked) == 1


def test_the_peer_is_not_asked_when_no_week_is_due(world):
    world.tick(Api())
    world.tick(Api(), behind=lambda: pytest.fail("nothing is due"))


def test_the_same_weeks_come_to_the_same_bytes(world, tmp_path_factory):
    world.tick(Api())
    first = world.files()
    for path in list(world.root.rglob("*")):
        if path.is_file() and path.suffix != ".db" and path.name != "README.md":
            path.unlink()
    world.tick(Api(finals=1))
    world.tick(Api(finals=3))
    assert world.files() == first


def git(*args, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


def test_behind_is_a_difference_between_the_branch_and_the_checkout(tmp_path):
    git("init", "-q", "--bare", "-b", "main", "hub.git", cwd=tmp_path)
    for name in ("vm", "backup"):
        git("clone", "-q", "hub.git", name, cwd=tmp_path)
    vm, backup = tmp_path / "vm", tmp_path / "backup"
    git("checkout", "-q", "-B", "main", cwd=vm)
    (vm / "other.txt").write_text("x")
    git("add", ".", cwd=vm)
    git("commit", "-qm", "start", cwd=vm)
    git("push", "-q", "origin", "main", cwd=vm)
    git("pull", "-q", "origin", "main", cwd=backup)
    git("checkout", "-q", "-B", "main", cwd=backup)
    assert checkout_behind(backup, "state/eval/scorecard.json") is False

    (vm / "state" / "eval").mkdir(parents=True)
    (vm / "state" / "eval" / "scorecard.json").write_text("{}")
    git("add", ".", cwd=vm)
    git("commit", "-qm", "scored", cwd=vm)
    git("push", "-q", "origin", "main", cwd=vm)
    assert checkout_behind(backup, "state/eval/scorecard.json") is True
    assert checkout_behind(vm, "state/eval/scorecard.json") is False
    # Nor is a commit of this checkout's that has not been pushed.
    (vm / "state" / "eval" / "scorecard.json").write_text("{2}")
    git("commit", "-qam", "scored again", cwd=vm)
    assert checkout_behind(vm, "state/eval/scorecard.json") is False
    # Not committed yet is this checkout's own work, not the peer's.
    git("pull", "-q", "origin", "main", cwd=backup)
    (backup / "state" / "eval" / "scorecard.json").write_text("{1}")
    assert checkout_behind(backup, "state/eval/scorecard.json") is False


def test_the_fetch_is_cut_short_well_inside_the_ticks_time(monkeypatch, tmp_path):
    allowed = []

    def slow(args, **kwargs):
        allowed.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", slow)
    assert checkout_behind(tmp_path, "x") is False
    assert allowed == [10]
    assert allowed[0] < sc.CHECK_SECONDS < sc.BUDGET_SECONDS


def test_a_peer_that_cannot_be_asked_is_not_ahead(tmp_path, capsys):
    assert checkout_behind(tmp_path, "state/eval/scorecard.json") is False
    assert "could not be asked" in capsys.readouterr().out


# --- the schedule -----------------------------------------------------------


@pytest.fixture
def order(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "review_tick", lambda *a, **k: seen.append("review"))
    monkeypatch.setattr(cli, "scorecard_tick", lambda *a, **k: seen.append("scorecard"))
    monkeypatch.setattr(cli, "run_pipeline", lambda *a, **k: seen.append("report") or "report")
    return seen


def quiet(monkeypatch, store):
    serve(monkeypatch, pipeline_routes(bootstrap=final(bootstrap_due_in(100))))
    store.save_run(2, "early", "md", {})


def test_a_quiet_tick_reviews_and_then_scores(monkeypatch, store, order):  # noqa: F811
    quiet(monkeypatch, store)
    assert cli.main(["auto"]) == 0
    assert order == ["review", "scorecard"]


@pytest.mark.parametrize("mode", ["early", "scout", "deadline", "reminder"])
def test_a_tick_with_a_report_to_send_never_scores(monkeypatch, store, order, mode):  # noqa: F811
    monkeypatch.setattr(cli, "_mode", lambda args, client, st: (mode, 2))
    serve(monkeypatch, pipeline_routes(bootstrap=final(bootstrap_due_in(100))))
    assert cli.main(["auto"]) == 0
    assert "scorecard" not in order and "report" in order


def test_a_dry_tick_or_a_named_run_never_scores(monkeypatch, store, order):  # noqa: F811
    quiet(monkeypatch, store)
    assert cli.main(["auto", "--dry-run"]) == 0
    assert cli.main(["scout"]) == 0
    assert "scorecard" not in order


def test_a_scorecard_that_fails_outright_leaves_the_ticks_exit_code(monkeypatch, store, capsys):  # noqa: F811
    quiet(monkeypatch, store)
    monkeypatch.setattr(cli, "review_tick", lambda *a, **k: None)
    monkeypatch.setattr(sc, "read_book", lambda path: 1 / 0)
    assert cli.main(["auto"]) == 0
    assert "ZeroDivisionError" in capsys.readouterr().out
