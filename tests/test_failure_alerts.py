"""When a run that failed tells the phone, and in what words.

A scheduled tick that fails has nobody watching, so a failure that costs a
report must reach the phone. But most ticks owe nothing, and a tick that
owed nothing and could not read FPL has lost nothing: buzzing for it teaches
the owner to ignore the buzz. So a scheduled failure alerts only when a
report was due and did not go, or when FPL has stayed unreadable for hours
on the primary — and about a due report, once, and once more in the final
hours if it still has not gone. A person at the keyboard (a named mode, ``--force``) still
hears about every failure. Whatever it says, it says in plain words, with no
exception names, no URL and no token.
"""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from aigaffer import __main__ as cli
from tests.fixtures import PIPELINE_BOOTSTRAP_JSON, pipeline_routes
from tests.test_orchestrator import (  # noqa: F401  (fixtures used by name)
    TOKEN,
    bootstrap_due_in,
    chips_off_from_the_environment,
    serve,
    store,
    telegram,
)

SCHEDULE_DOWN = {"/api/bootstrap-static/": 503}


def as_backup(monkeypatch, peer_has: bool = False) -> list:
    """Run as GitHub's backup; the peer's store answers ``peer_has``."""
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    asked: list = []

    def peer_has_run(repo, gw, mode):
        asked.append((gw, mode))
        return peer_has

    monkeypatch.setattr(cli, "peer_has_run", peer_has_run)
    monkeypatch.setattr(cli, "peer_running", lambda *args: None)
    return asked


def as_primary(monkeypatch) -> None:
    monkeypatch.setenv("AIGAFFER_TICK_LABEL", "vm")
    monkeypatch.setattr(cli, "claim_run", lambda *args: None)
    monkeypatch.setattr(cli, "peer_has_run", lambda *args: False)


def snapshot(store, gw: int, mode: str, deadline: datetime) -> None:
    """A committed snapshot of ``gw``'s ``mode`` run, which knows the deadline."""
    path = store.db_path.parent / "detailed" / f"gw{gw}-{mode}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"gw": gw, "mode": mode, "deadline_at": deadline.isoformat()}))


def hours(n: float) -> datetime:
    return datetime.now(UTC) + timedelta(hours=n)


def assert_plain(text: str) -> None:
    for word in ("HTTPStatusError", "ConnectError", "Error", "http", "premierleague", TOKEN):
        assert word not in text


# --- a scheduled tick whose schedule read failed ---------------------------


def test_the_backup_says_nothing_when_fpl_fails_and_nothing_is_due(
    monkeypatch, capsys, store
):
    # The run that started this: the backup's tick, a few hours after a
    # deadline, got a 503 reading the schedule. The week just closed was
    # done and the next one's reports were days off. Nothing was lost.
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    snapshot(store, 16, "deadline", hours(-3.7))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1

    assert posted == []
    out = capsys.readouterr().out
    assert "aigaffer: reading the schedule failed: HTTPStatusError" in out
    assert cli.NOT_TOLD in out


def test_a_tick_that_has_never_seen_a_schedule_says_nothing(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []


def test_a_known_deadline_report_that_cannot_run_tells_the_phone(monkeypatch, store):
    # The scout's snapshot knows this week's deadline, ten hours off: the
    # deadline report is owed this tick, and FPL will not answer.
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    snapshot(store, 2, "scout", hours(10))
    store.save_run(2, "scout", "the scout", {})
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1

    [message] = [post["text"] for post in posted]
    assert message.startswith("Couldn't reach FPL's website at ")
    assert message.endswith(
        " UTC; the GW2 deadline report is due and I'll try again next hour."
    )
    assert_plain(message)


def test_the_backup_stays_quiet_when_the_primary_has_sent_the_due_report(
    monkeypatch, store
):
    # In the backup's one hour of telling, so only the peer's word keeps it quiet.
    posted = telegram(monkeypatch)
    asked = as_backup(monkeypatch, peer_has=True)
    snapshot(store, 2, "scout", hours(2.5))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []
    assert asked == [(2, "deadline")]


def test_a_report_already_sent_is_not_due(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    snapshot(store, 2, "scout", hours(10))
    store.save_run(2, "deadline", "the deadline report", {})
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []


def test_a_reminder_hour_with_no_deadline_report_is_owed_the_deadline_report(
    monkeypatch, store
):
    # As auto itself would run it: the reminder's hour catches the missing
    # full report up first. In the final hours the alert says the report
    # has not gone, and when the deadline is.
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    deadline = hours(0.5)
    snapshot(store, 2, "scout", deadline)
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1

    [message] = [post["text"] for post in posted]
    assert message.endswith(
        f"; the GW2 deadline report hasn't gone yet and the deadline is at {deadline:%H:%M} UTC."
    )


def test_the_scout_window_owes_the_scout(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    snapshot(store, 2, "early", hours(40))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    [message] = [post["text"] for post in posted]
    assert "the GW2 scout report is due" in message


def test_the_newest_week_is_the_one_that_counts(monkeypatch, store):
    # Last week's snapshots are still there; this week's early look knows
    # the next deadline is three days off, which owes nothing yet.
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    snapshot(store, 9, "deadline", hours(-90))
    snapshot(store, 10, "early", hours(72))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []


def test_a_snapshot_that_will_not_parse_counts_as_no_schedule(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    path = store.db_path.parent / "detailed" / "gw2-scout.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []


def test_a_fixtures_failure_after_the_bootstrap_judges_by_its_deadline(
    monkeypatch, store
):
    # Four days out the clock asks the fixtures for the early look's anchor;
    # the bootstrap was read, so its deadline is the best word there is, and
    # four days out owes nothing the clock alone can name.
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    serve(
        monkeypatch,
        pipeline_routes(bootstrap=bootstrap_due_in(96)),
        statuses={"/api/fixtures/": 503},
    )

    assert cli.main(["auto"]) == 1
    assert posted == []


# --- the primary's long outage -------------------------------------------------


def misses(store) -> dict | None:
    path = store.db_path.parent / cli.MISSES
    return json.loads(path.read_text()) if path.exists() else None


def missed_since(store, since: datetime, last: datetime, told: bool = False) -> None:
    path = store.db_path.parent / cli.MISSES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"since": since.isoformat(), "last": last.isoformat(), "told": told})
    )


def test_the_primarys_first_failed_read_is_noted_and_not_texted(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1

    assert posted == []
    assert misses(store)["told"] is False


def test_fpl_unreadable_for_hours_tells_the_phone_once(monkeypatch, store):
    # Nothing is known to be due, but three hours of failed reads is no bad
    # minute any more, and an outage that lasts into a window would be
    # silent all the way through it. The primary says so, once.
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    since = hours(-3.1)
    missed_since(store, since, hours(-1))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert cli.main(["auto"]) == 1

    [message] = [post["text"] for post in posted]
    assert message == (
        f"Couldn't reach FPL's website since {since:%H:%M} UTC; nothing is due yet"
        " that I know of, and I'll keep trying every hour."
    )
    assert misses(store)["told"] is True


def test_a_gap_between_failures_starts_a_new_count(monkeypatch, store):
    # The record is days old: the ticks between read the schedule (or never
    # ran), so this is the first failure of a new run of them.
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    missed_since(store, hours(-80), hours(-50))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []


def test_a_schedule_read_that_works_clears_the_count(monkeypatch, store):
    as_primary(monkeypatch)
    missed_since(store, hours(-2), hours(-1))
    serve(monkeypatch, pipeline_routes(bootstrap=bootstrap_due_in(100)))

    assert cli.main(["auto"]) == 0
    assert misses(store) is None


def test_the_backup_keeps_no_count(monkeypatch, store):
    # Its checkout is new every run; a count there would never get past one.
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    missed_since(store, hours(-5), hours(-1))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []


def test_the_count_is_never_committed():
    # run-tick.sh adds state/ to every commit; one scheduler's outage must
    # not become a file the other has to rebase over.
    ignored = (cli.Path(__file__).parents[1] / ".gitignore").read_text().splitlines()
    assert f"state/{cli.MISSES}" in ignored


# --- a report that was due, and failed while running ---------------------------


def test_a_due_report_that_fails_twice_is_told_once_in_plain_words(
    monkeypatch, capsys, store
):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    serve(
        monkeypatch,
        pipeline_routes(bootstrap=bootstrap_due_in(17)),
        statuses={"/api/fixtures/": 500},
    )

    assert cli.main(["auto"]) == 1
    assert cli.main(["auto"]) == 1

    [post] = posted
    assert post["text"].startswith("Couldn't reach FPL's website at ")
    assert post["text"].endswith(
        " UTC; the GW2 deadline report is due and I'll try again next hour."
    )
    assert_plain(post["text"])
    assert post["reply_markup"] == {"remove_keyboard": True}
    out = capsys.readouterr().out
    assert TOKEN not in out
    assert out.count(cli.NOT_TOLD) == 1


def test_the_backup_is_quiet_about_a_report_the_primary_sent_meanwhile(
    monkeypatch, store
):
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    serve(
        monkeypatch,
        pipeline_routes(bootstrap=bootstrap_due_in(17)),
        statuses={"/api/fixtures/": 500},
    )
    # Not recorded when the backup started; recorded by the time it failed.
    asked: list = []

    def peer_has_run(repo, gw, mode):
        asked.append((gw, mode))
        return len(asked) > 1

    monkeypatch.setattr(cli, "peer_has_run", peer_has_run)

    assert cli.main(["auto"]) == 1
    assert posted == []
    assert asked[-1] == (2, "deadline")


def test_the_primarys_due_report_failure_is_texted(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    serve(
        monkeypatch,
        pipeline_routes(bootstrap=bootstrap_due_in(17)),
        statuses={"/api/fixtures/": 500},
    )

    assert cli.main(["auto"]) == 1
    [message] = [post["text"] for post in posted]
    assert "the GW2 deadline report is due" in message


# --- once a report, and once more in the final hours -----------------------


def told(store) -> list | None:
    path = store.db_path.parent / cli.TOLD
    return json.loads(path.read_text()) if path.exists() else None


def tell(store, keys: list[str]) -> None:
    path = store.db_path.parent / cli.TOLD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(keys))


def test_an_outage_through_a_window_is_one_text_not_one_an_hour(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    snapshot(store, 2, "scout", hours(10))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    for _ in range(4):
        assert cli.main(["auto"]) == 1

    assert len(posted) == 1
    assert told(store) == ["2:deadline"]


def test_a_report_still_unsent_in_the_final_hours_gets_one_more_text(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    tell(store, ["2:deadline"])
    deadline = hours(2.5)
    snapshot(store, 2, "scout", deadline)
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert cli.main(["auto"]) == 1

    [message] = [post["text"] for post in posted]
    assert message.endswith(
        f"; the GW2 deadline report hasn't gone yet and the deadline is at {deadline:%H:%M} UTC."
    )
    assert told(store) == ["2:deadline", "2:deadline:final"]


def test_a_failed_run_and_a_failed_read_of_one_report_are_one_text(monkeypatch, store):
    # Told once is told once, whichever stage failed: the run died at T-17h,
    # and the next tick could not even read the schedule.
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    serve(
        monkeypatch,
        pipeline_routes(bootstrap=bootstrap_due_in(17)),
        statuses={"/api/fixtures/": 500},
    )
    assert cli.main(["auto"]) == 1
    snapshot(store, 2, "scout", hours(16))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)
    assert cli.main(["auto"]) == 1

    assert len(posted) == 1


def test_another_report_is_another_text(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    tell(store, ["2:scout"])
    snapshot(store, 2, "scout", hours(10))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert len(posted) == 1


def test_the_record_keeps_the_newest_weeks_only(monkeypatch, store):
    telegram(monkeypatch)
    as_primary(monkeypatch)
    tell(store, ["7:deadline", "8:scout", "9:deadline:final"])
    snapshot(store, 10, "scout", hours(10))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert told(store) == ["9:deadline:final", "10:deadline"]


def test_a_record_that_will_not_read_still_lets_the_text_go(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    path = store.db_path.parent / cli.TOLD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    snapshot(store, 2, "scout", hours(10))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert len(posted) == 1


@pytest.mark.parametrize(
    ("hours_left", "texts"),
    [(10, 0), (3.5, 0), (2.5, 1), (1.5, 0), (0.5, 0)],
)
def test_the_backup_texts_only_in_the_first_of_the_final_hours(
    monkeypatch, store, hours_left, texts
):
    # It keeps no record — its checkout is new every run — so the clock is
    # its memory: one hourly tick lands in that hour, once a report.
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    snapshot(store, 2, "scout", hours(hours_left))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert len(posted) == texts
    assert told(store) is None


def test_the_record_is_never_committed():
    ignored = (cli.Path(__file__).parents[1] / ".gitignore").read_text().splitlines()
    assert f"state/{cli.TOLD}" in ignored


# --- told means sent ------------------------------------------------------------


def flaky_phone(monkeypatch, fails: int) -> list[str]:
    """A phone whose first ``fails`` sends raise; returns the texts that went."""
    went: list[str] = []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    left = [fails]

    def send(token, chat_id, text, **kwargs):
        if left[0] > 0:
            left[0] -= 1
            raise httpx.ConnectError("no network")
        went.append(text)

    monkeypatch.setattr(cli, "send_report", send)
    return went


def test_a_due_report_text_that_failed_to_send_is_sent_by_the_next_tick(
    monkeypatch, capsys, store
):
    # The box lost its network: FPL and Telegram failed on the same tick. The
    # report's one text did not go, so it is not yet told.
    went = flaky_phone(monkeypatch, fails=1)
    as_primary(monkeypatch)
    snapshot(store, 2, "scout", hours(10))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert told(store) is None
    assert "the alert failed too: ConnectError" in capsys.readouterr().out

    assert cli.main(["auto"]) == 1
    assert len(went) == 1
    assert "the GW2 deadline report is due" in went[0]
    assert told(store) == ["2:deadline"]


def test_a_long_outage_text_that_failed_to_send_is_sent_by_the_next_tick(
    monkeypatch, store
):
    went = flaky_phone(monkeypatch, fails=1)
    as_primary(monkeypatch)
    missed_since(store, hours(-3.1), hours(-1))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert misses(store)["told"] is False
    assert cli.main(["auto"]) == 1
    assert cli.main(["auto"]) == 1

    assert len(went) == 1
    assert went[0].startswith("Couldn't reach FPL's website since ")
    assert misses(store)["told"] is True


def test_a_count_stored_without_a_zone_is_read_as_utc(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    naive = lambda n: (datetime.now(UTC) + timedelta(hours=n)).replace(tzinfo=None)  # noqa: E731
    path = store.db_path.parent / cli.MISSES
    path.write_text(
        json.dumps(
            {"since": naive(-3.1).isoformat(), "last": naive(-1).isoformat(), "told": False}
        )
    )
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    [post] = posted
    assert post["text"].startswith("Couldn't reach FPL's website since ")


def test_deciding_the_alert_that_raises_still_tells_the_phone_plainly(
    monkeypatch, capsys, store
):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)

    def broken(*args):
        raise sqlite3.OperationalError("database is locked at /some/path")

    monkeypatch.setattr(cli, "_due", broken)
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1

    [post] = posted
    assert post["text"].startswith("A run failed at ")
    assert post["text"].endswith(
        " UTC and I couldn't tell whether a report was due; I'll try again next hour."
    )
    out = capsys.readouterr().out
    assert "deciding what to tell the phone failed: OperationalError" in out
    assert "/some/path" not in out


def test_the_backup_asks_the_clock_before_the_peer(monkeypatch, store):
    # The peer's store costs a fetch, and the clock says no 23 hours in 24.
    posted = telegram(monkeypatch)
    asked = as_backup(monkeypatch)
    snapshot(store, 2, "scout", hours(10))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []
    assert asked == []


# --- a person at the keyboard ----------------------------------------------------


def test_a_forced_run_that_fails_still_tells_the_phone(monkeypatch, store):
    posted = telegram(monkeypatch)
    serve(monkeypatch, pipeline_routes(), statuses={"/api/fixtures/": 500})

    assert cli.main(["deadline", "--force"]) == 1

    [message] = [post["text"] for post in posted]
    assert message.startswith("Couldn't reach FPL's website at ")
    assert message.endswith(" UTC, so the deadline run you asked for did not finish.")
    assert_plain(message)


def test_a_named_run_whose_schedule_read_fails_still_tells_the_phone(monkeypatch, store):
    posted = telegram(monkeypatch)
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["scout"]) == 1

    [message] = [post["text"] for post in posted]
    assert message.endswith(" UTC, so the scout run you asked for did not finish.")


def test_the_workflow_button_is_a_person_even_for_auto(monkeypatch, store):
    # Somebody pressed "Run workflow" with auto and no force: still a
    # person's run, who hears that it did not finish, whatever the clock says.
    posted = telegram(monkeypatch)
    asked = as_backup(monkeypatch)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    snapshot(store, 16, "deadline", hours(-3.7))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1

    [message] = [post["text"] for post in posted]
    assert message.endswith(" UTC, so the auto run you asked for did not finish.")
    assert asked == []


def test_the_schedules_own_event_is_still_the_schedule(monkeypatch, store):
    posted = telegram(monkeypatch)
    as_backup(monkeypatch)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    snapshot(store, 16, "deadline", hours(-3.7))
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto"]) == 1
    assert posted == []


def test_a_pipeline_error_is_told_in_its_own_words(monkeypatch, store):
    # Ours, written to be read: what stopped the run is worth the phone.
    posted = telegram(monkeypatch)
    over = {
        **PIPELINE_BOOTSTRAP_JSON,
        "events": [
            {**event, "is_next": False, "is_current": False}
            for event in PIPELINE_BOOTSTRAP_JSON["events"]
        ],
    }
    serve(monkeypatch, pipeline_routes(bootstrap=over))

    assert cli.main(["deadline", "--force"]) == 1

    [message] = [post["text"] for post in posted]
    assert message.startswith("The run stopped (the API has no gameweek ahead) at ")
    assert message.endswith(" UTC, so the deadline run you asked for did not finish.")


def test_a_dry_run_that_fails_keeps_it_off_the_phone_and_counts_nothing(
    monkeypatch, store
):
    posted = telegram(monkeypatch)
    as_primary(monkeypatch)
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)

    assert cli.main(["auto", "--dry-run"]) == 1
    assert posted == []
    assert misses(store) is None


@pytest.mark.parametrize("command", [["auto"], ["deadline", "--force"]])
def test_no_phone_configured_is_no_alert_and_no_crash(monkeypatch, store, command):
    serve(monkeypatch, {}, statuses=SCHEDULE_DOWN)
    assert cli.main(command) == 1
