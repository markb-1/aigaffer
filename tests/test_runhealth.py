"""The run's counters: what they add up, and that they can never cost a run."""

import json

import pytest

from aigaffer import runhealth
from aigaffer.solver import plans as plans_module
from tests.test_manager_agent import (
    Block,
    Response,
    converse,
    finalize,
    reply,
    text,
    use,
)


def usage(**fields):
    return Block(**fields)


def spent(response: Response, **fields) -> Response:
    response.usage = usage(**fields)
    return response


def counted(work):
    """``work`` inside a counted run; the record as the run ended with it."""

    @runhealth.counted
    def run():
        work()
        return runhealth.record()

    return run()


EMPTY = {
    "tokens": {},
    "search_errors": {},
    "solves": {"n": 0, "seconds": 0.0, "unproven": 0, "no_plan": 0},
}


def test_tokens_add_up_over_paused_cut_off_and_normal_turns():
    finish = use("finalize_decision", finalize())

    def conversation():
        converse([
            spent(reply(text(), stop="pause_turn"), input_tokens=100, output_tokens=10,
                  cache_creation_input_tokens=7, cache_read_input_tokens=1000),
            spent(reply(text(), stop="max_tokens"), input_tokens=200, output_tokens=20,
                  cache_creation_input_tokens=None, cache_read_input_tokens=2000),
            spent(reply(finish), input_tokens=300, output_tokens=30),
        ])

    assert counted(conversation)["tokens"] == {
        "decision": {"requests": 3, "in": 600, "cache_write": 7, "cache_read": 3000, "out": 60}
    }


def test_a_response_with_no_usage_counts_as_a_request_alone():
    record = counted(lambda: converse([reply(use("finalize_decision", finalize()))]))
    assert record["tokens"]["decision"] == {
        "requests": 1, "in": 0, "cache_write": 0, "cache_read": 0, "out": 0,
    }


def failed_search(code: str) -> Block:
    return Block(
        type="web_search_tool_result", tool_use_id="s",
        content=Block(type="web_search_tool_result_error", error_code=code),
    )


def failed_code(code: str) -> Block:
    return Block(
        type="code_execution_tool_result", tool_use_id="c",
        content=Block(type="code_execution_tool_result_error", error_code=code),
    )


def test_search_errors_are_counted_by_what_the_journal_calls_them():
    turn = reply(
        failed_search("unavailable"), failed_search("unavailable"),
        failed_search("max_uses_exceeded"), failed_code("unavailable"),
        use("finalize_decision", finalize()),
    )
    assert counted(lambda: converse([turn]))["search_errors"] == {
        "unavailable": 2, "max_uses_exceeded": 1, "code_execution unavailable": 1,
    }


def test_solves_are_the_ones_the_log_prints(monkeypatch):
    class Path:
        def __init__(self, proven):
            self.proven = proven

    answers = [("plan", Path(True)), ("plan", Path(False)), None]
    monkeypatch.setattr(plans_module, "optimize_path", lambda **_: answers.pop(0))
    clock = iter([0.0, 1.5, 10.0, 12.0, 20.0, 20.25])
    monkeypatch.setattr(plans_module, "monotonic", lambda: next(clock))

    def three():
        for _ in range(3):
            plans_module._logged_path(0)

    assert counted(three)["solves"] == {"n": 3, "seconds": 3.8, "unproven": 1, "no_plan": 1}


def test_each_run_starts_from_zero_and_nothing_is_counted_outside_one():
    assert counted(lambda: runhealth.note_solve(1.0, "proven"))["solves"]["n"] == 1
    runhealth.note_solve(1.0, "proven")
    assert runhealth.record() is None
    assert counted(lambda: None) == EMPTY


def test_the_counter_is_dropped_when_the_run_raises():
    @runhealth.counted
    def run():
        raise KeyError("the run's own")

    with pytest.raises(KeyError):
        run()
    assert runhealth.record() is None


def test_a_counter_that_will_not_start_leaves_the_run_alone(monkeypatch):
    def boom():
        raise RuntimeError("no counter")

    monkeypatch.setattr(runhealth, "RunHealth", boom)
    assert counted(lambda: runhealth.note_solve(1.0, "proven")) is None


def test_notes_swallow_whatever_they_are_given():
    class Landmine:
        @property
        def usage(self):
            raise RuntimeError("boom")

    def rubbish():
        runhealth.note_response("decision", Landmine())
        runhealth.note_response("decision", Block(usage=Block(input_tokens="many")))
        runhealth.note_search_lines(None)
        runhealth.note_solve("long", None)

    json.dumps(counted(rubbish), allow_nan=False)


def test_a_reset_that_fails_does_not_end_a_finished_run(monkeypatch):
    class Stuck:
        def set(self, value):
            return "token"

        def get(self):
            return None

        def reset(self, token):
            raise ValueError("another context")

    monkeypatch.setattr(runhealth, "_CURRENT", Stuck())
    assert runhealth.counted(lambda: "the report")() == "the report"


def test_a_count_that_fails_leaves_the_conversations_search_note_alone(monkeypatch):
    from aigaffer.manager import agent
    from tests.test_manager_agent import adjust

    def boom(lines):
        raise RuntimeError("the count")

    monkeypatch.setattr(agent, "note_search_lines", boom)
    client, _ = converse([
        reply(failed_search("unavailable"), use("adjust_players", adjust())),
        reply(use("finalize_decision", finalize())),
    ])
    told = client.requests[1]["messages"][-1]["content"][-1]["content"]
    assert agent.RETRY_NOTE in told
