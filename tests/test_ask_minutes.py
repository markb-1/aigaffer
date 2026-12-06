"""The Ask and recent minutes: the prompt says the gaffer has them, the player
lookup carries them, and each question says when it was sent against the
gameweek's deadline.

Every player here is invented. The board is the detailed writer's shape (GW8,
a window of 8 and 9) with its nine players renamed, so no real name or any of
the owner's data reaches a test. A new snapshot carries ``rm`` on its rows and
``deadline_at`` beside ``deadline``; an old one has neither.
"""

from datetime import UTC, datetime, timedelta, timezone

from aigaffer.config import Config
from aigaffer.manager.ask_writer import (
    ANSWER,
    PLAYER,
    SYSTEM_PROMPT,
    TOOLS,
    answer,
    find_player,
    question_block,
)
from tests.test_detailed_writer import PLAYERS as WRITER_PLAYERS
from tests.test_detailed_writer import snap
from tests.test_manager_agent import FakeClient, reply, use

CFG = Config(team_id=42, anthropic_api_key="sk-test", manager_model="claude-opus-5-5")

INVENTED = {
    1: "Pellow", 2: "Tarrant", 3: "Okonjo", 4: "Brisby", 5: "Venmore",
    6: "Haldane", 7: "Corvell", 8: "Mistry", 9: "Quayle",
}
DEADLINE = "Sat 17 Oct 2026 10:00 UTC"
DEADLINE_AT = "2026-10-17T10:00:00+00:00"
GOOD = "For GW8's plan: Corvell has a double in GW9, and Brisby blanks. That is the move."
QUESTION = "Why Corvell?"


def players(rm: dict[int, list] | None = None) -> dict:
    """The writer's players with invented names; ``rm`` added where given."""
    out = {}
    for pid, row in WRITER_PLAYERS.items():
        row = {**row, "n": INVENTED[pid]}
        if rm is not None and pid in rm:
            row["rm"] = rm[pid]
        out[pid] = row
    return out


# Pellow: four full games, then 0 while listed fit — the flag.
# Corvell: a regular who played the last match.
# Quayle: never plays; his 0 is no news.
RM = {
    1: [[3, 90], [4, 90], [5, 90], [6, 90], [7, 0]],
    7: [[3, 90], [4, 85], [5, 90], [6, 90], [7, 90]],
    9: [[4, 0], [5, 0], [6, 12], [7, 0]],
}


RUN = {"mode": "scout", "ts": "Thu 15 Oct 2026 22:35 UTC", "deadline": DEADLINE}


def new_board(**over) -> dict:
    return snap(**{"players": players(RM), **RUN, "deadline_at": DEADLINE_AT, **over})


def old_board(**over) -> dict:
    board = snap(**{"players": players(), **RUN, **over})
    assert "deadline_at" not in board
    assert all("rm" not in row for row in board["players"].values())
    return board


# --- the prompt ------------------------------------------------------------------


def test_the_prompt_says_the_gaffer_has_the_minutes():
    prompt = SYSTEM_PROMPT
    assert "Last 5 column" in prompt
    assert "recent_minutes" in prompt
    assert "last five matches" in prompt
    assert "a 0 is a match his club played without him" in prompt
    assert "a blank gameweek has no entry" in prompt
    assert "You do know who played and for how long" in prompt
    assert "never tell him to check FPL for minutes you have" in prompt.replace("Never", "never")
    lowered = prompt.lower()
    for wrong in ("don't know who played", "doesn't get", "check the fpl page", "no minutes"):
        assert wrong not in lowered


def test_the_player_tool_says_it_carries_recent_minutes():
    (tool,) = [t for t in TOOLS if t["name"] == PLAYER]
    assert "last five matches" in tool["description"]


# --- the lookup -----------------------------------------------------------------


def test_the_lookup_carries_recent_minutes_and_the_flag():
    board = new_board()
    pellow = find_player(board, "Pellow")
    assert pellow["recent_minutes"] == [
        {"gw": 3, "minutes": 90}, {"gw": 4, "minutes": 90}, {"gw": 5, "minutes": 90},
        {"gw": 6, "minutes": 90}, {"gw": 7, "minutes": 0},
    ]
    assert pellow["minutes_flag"] == "Pellow: listed fit, 0 mins in his last match (GW7) after 90 90 90 90"


def test_the_lookup_has_no_flag_for_a_regular_who_played_or_one_who_never_plays():
    board = new_board()
    corvell = find_player(board, "Corvell")
    assert corvell["recent_minutes"][-1] == {"gw": 7, "minutes": 90}
    assert "minutes_flag" not in corvell
    quayle = find_player(board, "Quayle")
    assert [m["minutes"] for m in quayle["recent_minutes"]] == [0, 0, 12, 0]
    assert "minutes_flag" not in quayle


def test_the_lookup_has_no_flag_when_fpl_already_flags_him():
    board = new_board()
    board["players"][1] = {**board["players"][1], "st": "d"}
    assert "minutes_flag" not in find_player(board, "Pellow")


def test_a_row_with_an_empty_rm_has_an_empty_list():
    board = new_board()
    board["players"][2] = {**board["players"][2], "rm": []}
    tarrant = find_player(board, "Tarrant")
    assert tarrant["recent_minutes"] == []
    assert "minutes_flag" not in tarrant


def test_an_old_snapshot_says_the_minutes_were_not_kept():
    pellow = find_player(old_board(), "Pellow")
    assert pellow["recent_minutes"] == "not kept for this run"
    assert "minutes_flag" not in pellow


# --- the timing line -------------------------------------------------------------


def block(board: dict, sent_at) -> str:
    return question_block(board, [], QUESTION, sent_at)


def test_a_question_before_the_deadline_reads_this_week_as_the_last_round():
    text = block(new_board(), datetime(2026, 10, 16, 18, 2, tzinfo=UTC))
    assert (
        "Timing: he sent this on Fri 16 Oct 18:02 UTC, before the GW8 deadline"
        f" ({DEADLINE}), so GW8 has not started. The report's minutes come from its"
        " scout run (Thu 15 Oct 2026 22:35 UTC) and run to GW7. Read 'this week',"
        " 'last week' or 'didn't play' as GW7 unless he names a gameweek."
    ) in text
    # Outside the cached report, just before the question.
    lines = text.splitlines()
    assert lines[-1] == f"His question now: {QUESTION}"
    assert lines[-2].startswith("Timing: ")


def test_a_question_after_the_deadline_says_the_minutes_include_nothing_since():
    text = block(new_board(), datetime(2026, 10, 18, 15, 0, tzinfo=UTC))
    assert (
        "Timing: he sent this on Sun 18 Oct 15:00 UTC, after the GW8 deadline"
        f" ({DEADLINE}): GW8's matches are under way or done. The report's minutes"
        " come from its scout run (Thu 15 Oct 2026 22:35 UTC) and run to GW7, so"
        " they include no match played since."
    ) in text


def test_the_deadline_itself_counts_as_after():
    text = block(new_board(), datetime(2026, 10, 17, 10, 0, tzinfo=UTC))
    assert "after the GW8 deadline" in text


def test_the_timing_is_compared_in_utc():
    # 11:30 in UTC+2 is 09:30 UTC: before a 10:00 UTC deadline.
    sent = datetime(2026, 10, 17, 11, 30, tzinfo=timezone(timedelta(hours=2)))
    text = block(new_board(), sent)
    assert "on Sat 17 Oct 09:30 UTC, before the GW8 deadline" in text
    # A naive time is taken as UTC.
    assert "before the GW8 deadline" in block(new_board(), datetime(2026, 10, 17, 9, 59))
    assert "after the GW8 deadline" in block(new_board(), datetime(2026, 10, 17, 10, 1))


def test_the_run_is_named_by_the_snapshots_own_mode():
    board = new_board(mode="early")
    text = block(board, datetime(2026, 10, 16, 18, 2, tzinfo=UTC))
    assert "come from its early look run (Thu 15 Oct 2026 22:35 UTC)" in text


def test_without_any_rm_the_last_round_is_left_out():
    board = new_board(players=players())
    before = block(board, datetime(2026, 10, 16, 18, 2, tzinfo=UTC))
    assert "Timing: he sent this on Fri 16 Oct 18:02 UTC, before the GW8 deadline" in before
    assert "run to GW" not in before and "as GW" not in before
    assert "come from its scout run (Thu 15 Oct 2026 22:35 UTC)." in before
    after = block(board, datetime(2026, 10, 18, 15, 0, tzinfo=UTC))
    assert "run to GW" not in after
    assert "come from its scout run (Thu 15 Oct 2026 22:35 UTC), so they include no match played since." in after


FALLBACK = "The report is GW8's, from its scout run (Thu 15 Oct 2026 22:35 UTC); its minutes stop there."


def test_an_old_snapshot_or_no_sent_time_takes_the_plain_line():
    assert FALLBACK in block(old_board(), datetime(2026, 10, 16, 18, 2, tzinfo=UTC))
    assert FALLBACK in block(new_board(), None)
    assert FALLBACK in question_block(new_board(), [], QUESTION)
    assert "Timing:" not in block(new_board(), None)


def test_bad_data_falls_back_and_never_raises():
    assert FALLBACK in block(new_board(deadline_at="not a time"), datetime(2026, 10, 16, tzinfo=UTC))
    assert FALLBACK in block(new_board(deadline_at=None), datetime(2026, 10, 16, tzinfo=UTC))
    broken = new_board()
    broken["players"][1] = {**broken["players"][1], "rm": "garbage"}
    assert "Timing:" in block(broken, datetime(2026, 10, 16, tzinfo=UTC))
    # A snapshot missing what the line is built from still gives the question.
    bare = {"gw": 8, "players": {}}
    assert block(bare, datetime(2026, 10, 16, tzinfo=UTC)).endswith(f"His question now: {QUESTION}")


# --- the conversation -------------------------------------------------------------


def answered():
    return reply(use(ANSWER, {"text": GOOD}, "tu_a"))


def test_an_old_snapshot_is_still_answered_and_its_lookup_says_not_kept():
    client = FakeClient([reply(use(PLAYER, {"name_or_id": "Pellow"}, "tu_1")), answered()])
    assert answer(CFG, old_board(), "report", [], QUESTION, client) == GOOD
    first = client.requests[0]["messages"][0]["content"][1]["text"]
    assert FALLBACK in first
    looked_up = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert '"recent_minutes": "not kept for this run"' in looked_up


def test_a_new_snapshots_question_carries_the_timing_line():
    client = FakeClient([answered()])
    sent = datetime(2026, 10, 16, 18, 2, tzinfo=UTC)
    assert answer(CFG, new_board(), "report", [], QUESTION, client, sent_at=sent) == GOOD
    content = client.requests[0]["messages"][0]["content"]
    # The timing rides with the question, not in the cached report block.
    assert "Timing:" not in content[0]["text"]
    assert "Timing: he sent this on Fri 16 Oct 18:02 UTC, before the GW8 deadline" in content[1]["text"]


def test_the_handler_passes_the_questions_sent_time(tmp_path):
    from tests.test_ask import ask, setup

    cfg, inbox = setup(tmp_path, new_board())
    client = FakeClient([answered()])
    result, _ = ask(cfg, inbox, client, question=QUESTION, sent=datetime(2026, 10, 18, 15, 0, tzinfo=UTC))
    assert result == GOOD
    question = client.requests[0]["messages"][0]["content"][1]["text"]
    assert "Timing: he sent this on Sun 18 Oct 15:00 UTC, after the GW8 deadline" in question


# --- whose expected minutes ---------------------------------------------------------


def test_the_prompt_says_the_models_minutes_already_average_the_last_five():
    text = " ".join(SYSTEM_PROMPT.split())
    assert (
        "the model's number is the mean of his last five matches times FPL's"
        " chance of playing, so a 0 in them is already in it"
    ) in text
    assert "never call it a cut or a call of yours" in text
    assert "already averages" not in text


def test_the_lookup_says_whose_expected_minutes_they_are():
    board = new_board()
    board["decision"]["adjustments"] = [
        {"player_id": 7, "expected_minutes": 85.0, "reason": "news"}
    ]

    assert find_player(board, "Pellow")["expected_minutes_by"] == (
        "the model: the mean of his recent_minutes times FPL's chance of"
        " playing (a floor lifts it while he has played fewer than three), so"
        " a 0 there is already in it; no cut or call for news"
    )
    assert find_player(board, "Corvell")["expected_minutes_by"] == (
        "the gaffer, on news: listed under Minutes he overruled"
    )
