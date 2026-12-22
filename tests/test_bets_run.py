"""The biggest bets through a whole run (tests/test_orchestrator.py's universe).

The bets themselves are tests/test_bets.py's. Here: where they show, that they
change nothing else, and that whatever goes wrong with them costs only them.
"""

import re
from contextlib import suppress
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from aigaffer import bets, layout, orchestrator
from aigaffer.detailed.snapshot import load_snapshots
from aigaffer.layout import DETAILED_MARKER
from aigaffer.manager import detailed_writer
from aigaffer.solver.plans import REPLAN_TIME_LIMIT
from tests.test_manager_agent import FakeClient, reply, use
from tests.test_orchestrator import (
    GRANT,
    decided,
    gaffer_run,
    unavailable,
)

SECTION = re.compile(r"## Biggest bets\n.*?" + re.escape(bets.LATER_WEEKS) + r"\n\n", re.S)


def his_buy(consult):
    """His week on a plan that buys somebody."""
    return decided(consult, plan=next(p for p in consult.solve0.plans if p.transfers_in))


@pytest.fixture
def phone(monkeypatch):
    sent = []
    monkeypatch.setattr(orchestrator, "_deliver", lambda cfg, text, *a, **k: sent.append(text) or True)
    return sent


def verdict(root):
    return (root / "GW2.md").read_text(encoding="utf-8")


def settled(value):
    """A record without its stopwatches."""
    if isinstance(value, dict):
        return {k: settled(v) for k, v in value.items() if k not in ("seconds", "ts")}
    return [settled(v) for v in value] if isinstance(value, list) else value


def one_run(monkeypatch, root, phone, decide=his_buy, mode="scout"):
    root.mkdir()
    phone.clear()
    report, store, gaffer = gaffer_run(monkeypatch, root, decide, mode=mode)
    [snapshot] = [s for s in load_snapshots(root / "state", 2) if s["mode"] == mode]
    return report, list(phone), store.decision(2, mode), snapshot, verdict(root)


# --- where they show, and nothing else moves ---------------------------------------


@pytest.mark.parametrize("mode", ["scout", "deadline"])
def test_everything_else_is_what_it_is_without_them(monkeypatch, tmp_path, phone, mode):
    report, sent, record, snapshot, saved = one_run(monkeypatch, tmp_path / "with", phone, mode=mode)
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, "_biggest_bets", lambda *args: None)
        plain = one_run(patch, tmp_path / "without", phone, mode=mode)
    with monkeypatch.context() as patch:
        def crash(*args, **kwargs):
            raise RuntimeError("cbc")
        patch.setattr(bets, "find_bets", crash)
        crashed = one_run(patch, tmp_path / "crashed", phone, mode=mode)

    assert "## Biggest bets" in report and record["bets"]["bets"]
    assert SECTION.sub("", report) == plain[0] == crashed[0]
    assert SECTION.sub("", saved) == plain[4] == crashed[4]
    [text], [plain_text], [crashed_text] = sent, plain[1], crashed[1]
    lines = [line for line in text.splitlines() if not line.startswith("Close call: ")]
    assert "\n".join(lines).replace("\n\n\n", "\n\n") + "\n" == plain_text == crashed_text
    assert settled({k: v for k, v in record.items() if k != "bets"}) == settled(plain[2]) == settled(crashed[2])
    assert settled({k: v for k, v in snapshot.items() if k != "bets"}) == settled(plain[3]) == settled(crashed[3])


def test_the_section_follows_the_gaffers_view_and_the_phone_has_the_close_calls(monkeypatch, tmp_path, phone):
    def close(choice, board, **kwargs):
        [pid, *_] = choice.transfers_in
        bet = bets.Bet("buy", pid, bets.CLOSE, 1.2, 50.0, 48.8, True, 5, counted=20.0, buy=[pid])
        return bets.Bets(list(board["events"]), 50.0, bets=[bet])

    monkeypatch.setattr(bets, "find_bets", close)
    report, [text], *_ = one_run(monkeypatch, tmp_path / "run", phone)

    headings = [line for line in report.splitlines() if line.startswith("## ")]
    assert headings[headings.index("## The Gaffer's view") + 1] == "## Biggest bets"
    [line] = [line for line in text.splitlines() if line.startswith("Close call: ")]
    assert line.endswith(", worth about 1 point.")
    phone_lines = text.splitlines()
    assert phone_lines[-3:] == [line, "", "Full report: GW2.md in the repo."]
    assert phone_lines.index("## The Gaffer's view") < phone_lines.index(line)
    assert "## Biggest bets" not in text


@pytest.mark.parametrize("case", ["early", "fallback"])
def test_no_solve_is_spent_on_a_week_that_does_not_show_them(monkeypatch, tmp_path, phone, case):
    asked = []
    monkeypatch.setattr(bets, "find_bets", lambda *args, **kwargs: asked.append(args))
    decide, mode = (unavailable, "scout") if case == "fallback" else (his_buy, "early")
    report, _, record, snapshot, _ = one_run(monkeypatch, tmp_path / "run", phone, decide, mode)

    assert asked == []
    assert "bets" not in record and "bets" not in snapshot and "Biggest bets" not in report


def weigh(monkeypatch, *, chip, planned, executed=None, board="board"):
    """``_biggest_bets`` on a stand-in week: what it asked, if it did."""
    asked = []
    monkeypatch.setattr(bets, "find_bets", lambda *args, **kwargs: asked.append(kwargs))
    choice = SimpleNamespace(path=SimpleNamespace(week1_chip=planned))
    solve = SimpleNamespace(plans=[choice], board=board, wildcard=None)
    gaffer = SimpleNamespace(source="manager", board=board, adjustments=[])
    inputs = SimpleNamespace(executed=executed, players={})
    assert orchestrator._biggest_bets("scout", gaffer, [solve], choice, chip, inputs, 0.0) is None
    return asked


def test_a_plan_whose_net_is_for_another_chip_is_not_weighed(monkeypatch):
    assert weigh(monkeypatch, chip="none", planned="free_hit") == []
    assert len(weigh(monkeypatch, chip="free_hit", planned="free_hit")) == 1


def test_a_chip_the_owner_has_entered_is_passed_as_entered(monkeypatch):
    [entered] = weigh(monkeypatch, chip="wildcard", planned="none", executed=SimpleNamespace(chip="wildcard"))
    [planned] = weigh(monkeypatch, chip="wildcard", planned="wildcard", executed=SimpleNamespace(chip="none"))

    assert entered["entered"] is True and planned["entered"] is False


def test_with_no_board_nothing_is_asked_and_nothing_is_logged(monkeypatch, capsys):
    assert weigh(monkeypatch, chip="none", planned="none", board=None) == []
    assert capsys.readouterr().out == ""


# --- which board, which chip number ------------------------------------------------


def asked_with(monkeypatch, root, phone, decide):
    seen = []

    def spy(choice, board, **kwargs):
        seen.append((choice, board, kwargs))

    monkeypatch.setattr(bets, "find_bets", spy)
    one_run(monkeypatch, root, phone, decide)
    [asked] = seen
    return asked


def test_a_plan_from_before_his_minutes_is_not_priced_here(monkeypatch, tmp_path, phone):
    def earlier(consult):
        again, _ = consult.resolver({GRANT: 10.0})
        return replace(his_buy(consult), board=again.board)

    _, board, kwargs = asked_with(monkeypatch, tmp_path / "run", phone, earlier)

    assert kwargs["priced_here"] is False
    assert board["projections"][GRANT].per_gw != {}


def test_a_plan_from_his_resolve_reads_that_solves_wildcard_row(monkeypatch, tmp_path, phone):
    solves = []

    def resolved(consult):
        again, projections = consult.resolver({GRANT: 10.0})
        solves.extend([consult.solve0, again])
        plan = next(p for p in again.plans if p.transfers_in)
        return replace(decided(consult, plan=plan), board=again.board, projections=projections)

    _, board, kwargs = asked_with(monkeypatch, tmp_path / "run", phone, resolved)

    first, again = solves
    assert board is again.board and kwargs["priced_here"] is True
    assert kwargs["wildcard"] is again.wildcard and kwargs["panel"] is first.wildcard


@pytest.mark.parametrize("resolves", [0, 1])
def test_a_re_plan_is_priced_here_only_when_there_is_one_board_it_can_be_from(monkeypatch, tmp_path, phone, resolves):
    # A re-plan is in no solve's list. After a re-solve it may be from before.
    def re_planned(consult):
        board = consult.solve0.board
        for _ in range(resolves):
            board = consult.resolver({GRANT: 10.0})[0].board
        decision = his_buy(consult)
        copy = replace(decision.plan)
        return replace(decision, plan=copy, board=board, registry={0: copy})

    _, _, kwargs = asked_with(monkeypatch, tmp_path / "run", phone, re_planned)

    assert kwargs["priced_here"] is (resolves == 0)


def test_a_resolve_with_no_minutes_changed_explains_nothing(monkeypatch, tmp_path, phone):
    def resolved(consult):
        again, projections = consult.resolver({})
        plan = next(p for p in again.plans if p.transfers_in)
        return replace(decided(consult, plan=plan), board=again.board, projections=projections, adjustments=[])

    _, _, kwargs = asked_with(monkeypatch, tmp_path / "run", phone, resolved)

    assert kwargs["priced_here"] is True and kwargs["panel"] is None


def test_with_no_resolve_his_minutes_explain_nothing(monkeypatch, tmp_path, phone):
    _, _, kwargs = asked_with(monkeypatch, tmp_path / "run", phone, his_buy)

    assert kwargs["priced_here"] is True and kwargs["panel"] is None


# --- the clock and the other scheduler ----------------------------------------------


def test_the_bets_end_by_minute_twenty_of_the_run(monkeypatch, tmp_path, phone):
    before = orchestrator.monotonic()
    _, _, kwargs = asked_with(monkeypatch, tmp_path / "run", phone, his_buy)
    after = orchestrator.monotonic()

    assert before + 1200 <= kwargs["end_by"] <= after + 1200


def test_minute_twenty_is_counted_from_the_start_of_a_long_run(monkeypatch, tmp_path, phone):
    late = [0.0]
    real = orchestrator.monotonic
    monkeypatch.setattr(orchestrator, "monotonic", lambda: real() + late[0])

    def slow(consult):
        late[0] = 17 * 60.0
        return his_buy(consult)

    before = real()
    _, _, kwargs = asked_with(monkeypatch, tmp_path / "run", phone, slow)

    assert before + 1200 <= kwargs["end_by"] <= real() + 1200, "three minutes left, not twenty"


def test_the_caps_leave_the_run_inside_its_limits():
    assert bets.TOTAL_SECONDS == 300 and bets.SOLVE_SECONDS == 90 <= REPLAN_TIME_LIMIT
    assert bets.RUN_CUTOFF_SECONDS < orchestrator.REPLAN_BY_SECONDS
    # The longest run on record was under 15 minutes. The unit and the workflow
    # both stop a run at 40, and the claim outlives that.
    from aigaffer.peer import CLAIM_TTL

    assert 15 * 60 + bets.TOTAL_SECONDS <= 40 * 60 / 2
    assert CLAIM_TTL > timedelta(minutes=40)


def test_the_overtaken_check_comes_after_the_added_minutes_and_still_wins(monkeypatch, tmp_path, phone):
    order = []
    real = bets.find_bets
    monkeypatch.setattr(bets, "find_bets", lambda *a, **k: order.append("bets") or real(*a, **k))

    def overtaken(gw, mode):
        order.append("asked")
        return True

    report, store, _ = gaffer_run(monkeypatch, tmp_path, his_buy, overtaken=overtaken)

    assert order == ["bets", "asked"]
    assert phone == [] and store.last_runs() == [] and not (tmp_path / "GW2.md").exists()
    assert "## Biggest bets" in report


# --- his lines, after the phone ------------------------------------------------------


@pytest.fixture
def his_lines(monkeypatch):
    """The writer's answer: every reason unwritable but the bets', by stub."""
    said = {}

    def write(cfg, snapshot, client=None):
        said["snapshot"] = snapshot
        lines = [{"id": bet["id"], "against": "Two hard away games."} for bet in snapshot["bets"]["bets"]]
        return {"transfers": [], "captain": "", "chips": "", "plan": "", "skipped": [], "bets": lines}

    monkeypatch.setattr(detailed_writer, "write_reasons", write)
    return said


def test_his_line_goes_in_after_the_phone_and_nothing_else_moves(monkeypatch, tmp_path, phone, his_lines):
    seen = {}
    real = orchestrator._add_against

    def watch(cfg, *args):
        seen["before"] = verdict(cfg.state_dir.parent)
        seen["sent"] = list(phone)
        return real(cfg, *args)

    monkeypatch.setattr(orchestrator, "_add_against", watch)
    report, [text], record, snapshot, saved = one_run(monkeypatch, tmp_path / "run", phone)

    assert seen["sent"] == [text] and "Two hard away games" not in text
    assert "Two hard away games" not in seen["before"] and "## Biggest bets" in seen["before"]
    assert " Against: Two hard away games." in saved
    assert saved.replace(" Against: Two hard away games.", "") == seen["before"]
    assert sum(DETAILED_MARKER in line for line in saved.splitlines()) == 1
    diary = (tmp_path / "run" / "state" / "reports" / "gw2-scout.md").read_text(encoding="utf-8")
    assert diary.replace(" Against: Two hard away games.", "") == report
    assert snapshot["reasons"]["bets"][0]["against"] == "Two hard away games."
    assert his_lines["snapshot"]["bets"]["bets"][0]["says"].startswith("**")


def test_dying_while_his_line_goes_in_leaves_the_numbers(monkeypatch, tmp_path, phone, his_lines):
    kept = {}
    real_add, real_swap = orchestrator._add_against, layout.os.replace

    class Killed(BaseException):
        pass

    def killed(source, target):
        raise Killed

    def add(cfg, *args):
        kept["before"] = verdict(cfg.state_dir.parent)
        layout.os.replace = killed
        try:
            return real_add(cfg, *args)
        finally:
            layout.os.replace = real_swap

    monkeypatch.setattr(orchestrator, "_add_against", add)
    with suppress(Killed):
        gaffer_run(monkeypatch, tmp_path, his_buy)

    assert "## Biggest bets" in kept["before"]
    assert verdict(tmp_path) == kept["before"]
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


@pytest.mark.parametrize("trouble", ["disk", "no section"])
def test_trouble_with_his_line_costs_only_the_line(monkeypatch, tmp_path, phone, his_lines, trouble, capsys):
    def swap(path, old, new):
        if trouble == "disk":
            raise OSError("full")
        return False

    monkeypatch.setattr(orchestrator, "replace_section", swap)
    report, _, record, snapshot, saved = one_run(monkeypatch, tmp_path / "run", phone)

    assert "## Biggest bets" in saved and "Two hard away games" not in saved
    assert record["bets"]["bets"] and snapshot["reasons"]["bets"]
    assert "bets: the gaffer's lines skipped" in capsys.readouterr().out


def test_a_writer_that_never_answers_leaves_the_numbers(monkeypatch, tmp_path, phone):
    monkeypatch.setattr(detailed_writer, "build_review_client", lambda cfg: FakeClient([
        reply(use(detailed_writer.ANSWER, {}, "tu_1")), reply(use(detailed_writer.ANSWER, {}, "tu_2")),
    ]))
    report, _, _, snapshot, saved = one_run(monkeypatch, tmp_path / "run", phone)

    assert "reasons" not in snapshot and SECTION.search(report).group() in saved


def test_a_dry_run_shows_them_and_writes_nothing(monkeypatch, tmp_path, phone):
    report, store, _ = gaffer_run(monkeypatch, tmp_path, his_buy, send=False, save=False)

    assert "## Biggest bets" in report
    assert not (tmp_path / "GW2.md").exists() and store.last_runs() == []
