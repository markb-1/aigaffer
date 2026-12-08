"""The chip rule in the conversation: a bound chip is declined only on news.

The board is the re-plan tests' (tests/test_manager_replan.py): the solver's
choice is a roll built for a free hit this week (``FH_ROLL``). Here the chip
calendar says nothing later is worth saving the free hit for — every later
bar 0, no week beyond the window saved for — which is the shape of the run
this rule was written after.
"""

from dataclasses import replace
from datetime import UTC, datetime

import anthropic
import httpx
import pytest

from aigaffer.chips import FREE_HIT, HeldChip
from aigaffer.continuity import Continuity, Earlier
from aigaffer.manager import agent
from aigaffer.manager.agent import PENDING_PIN, RULE_REASON, run_manager
from aigaffer.news_ledger import Entry, Judged
from aigaffer.solver.calendar import CalendarEntry, ChipCalendar
from tests import test_manager_agent as loop
from tests import test_manager_replan as rp
from tests.test_manager_agent import SQUAD, adjust, only_result, use
from tests.test_manager_replan import (
    DECLINE_FH, FH_BOARD, FH_ROLL, NO_FH, PLAIN_SWAP, FakeReplanner, done, run,
)

EVENT = loop.EVENT_ID
FH_HELD = HeldChip(FREE_HIT, 1, 38)
WEEKS = range(EVENT, EVENT + 4)


def calendar(bars=None, saved_for=None):
    bars = {w: 0.0 for w in WEEKS} if bars is None else bars
    return ChipCalendar((CalendarEntry(FH_HELD, saved_for, None, bars),), 0.97, {}, 38)


BOUND = replace(FH_BOARD, calendar=calendar())
FREE = replace(FH_BOARD, calendar=calendar({w: (3.0 if w == EVENT + 2 else 0.0) for w in WEEKS}))
# The model's minutes: everyone a starter.
MINUTES = dict.fromkeys(range(1, 19), 85.0)


@pytest.fixture(autouse=True)
def bound_board(monkeypatch):
    monkeypatch.setattr(loop, "SOLVE0", BOUND)


def go(script, replanner=None, **kwargs):
    kwargs.setdefault("minutes", MINUTES)
    return run(script, replanner or FakeReplanner(answer=NO_FH), **kwargs)


# --- the exact run shape ---------------------------------------------------------


def test_declined_twice_with_no_news_the_rule_plays_the_free_hit(capsys):
    replanner = FakeReplanner(answer=NO_FH)
    client, decision = go(
        [done(plan_id=0, justification=DECLINE_FH), done(plan_id=0, justification=DECLINE_FH)],
        replanner,
    )

    refusal = only_result(client.requests[1])
    assert refusal["is_error"] is True
    assert "chip rule" in refusal["content"]
    assert "Finalize plan 0 with chip 'free_hit'" in refusal["content"]
    assert "not yet recorded" in refusal["content"]

    assert len(client.requests) == 2
    assert decision.source == "manager"
    assert decision.plan is FH_ROLL and decision.chip == FREE_HIT
    assert decision.chip_rule["status"] == "played"
    assert decision.chip_rule["refused"] is True
    assert decision.rationale.startswith("WHAT THE RULE DID\nThe chip rule plays the Free Hit")
    assert "I would have held the Free Hit back" in decision.rationale
    assert loop.RATIONALE.strip() in decision.rationale
    assert decision.change_reason == RULE_REASON
    assert replanner.calls == []
    assert "chip rule: the free hit is played" in capsys.readouterr().out


def test_the_rule_refusal_comes_before_the_unargued_decline():
    client, decision = go([done(plan_id=0), done(plan_id=0)])

    assert "chip rule" in only_result(client.requests[1])["content"]
    assert decision.chip == FREE_HIT


def test_choosing_another_plan_off_the_free_hit_board_is_ruled_too():
    client, decision = go([done(plan_id=1, justification=DECLINE_FH)] * 2)

    assert decision.plan is FH_ROLL and decision.chip == FREE_HIT


def test_taking_the_chip_after_the_refusal_is_his_decision():
    fh_case = "Free hit now. " + loop.GOOD_CHIP.replace("Triple captain", "Free hit")
    client, decision = go(
        [done(plan_id=0, justification=DECLINE_FH),
         done(plan_id=0, chip=FREE_HIT, justification=fh_case)]
    )

    assert decision.chip == FREE_HIT and decision.plan is FH_ROLL
    assert decision.chip_rule is None
    assert decision.chip_justification == fh_case


def test_a_death_after_the_refusal_sends_the_rules_week():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client, decision = go(
        [done(plan_id=0, justification=DECLINE_FH), anthropic.APIConnectionError(request=request)]
    )

    assert decision.source == "manager"
    assert decision.chip == FREE_HIT and decision.plan is FH_ROLL
    assert decision.chip_rule["refused"] is True


def test_with_no_room_to_ask_the_rule_plays_at_once(monkeypatch):
    monkeypatch.setattr(agent._Conversation, "_may_insist", lambda self: False)
    client, decision = go([done(plan_id=0, justification=DECLINE_FH)])

    assert len(client.requests) == 1
    assert decision.chip == FREE_HIT
    assert decision.chip_rule["refused"] is False


# --- news unlocks a decline ------------------------------------------------------


def test_a_real_minutes_change_on_a_free_hit_starter_lets_the_decline_through():
    replanner = FakeReplanner(answer=NO_FH)
    client, decision = go(
        [
            [use("adjust_players", adjust(18, 0.0, "hamstring", category="injured"))],
            done(plan_id=0, justification=DECLINE_FH),
            done(plan_id=0, justification=DECLINE_FH),
        ],
        replanner,
    )

    # Accepted, re-planned (R offered), refused again: his moves go to the
    # pinned re-plan with R riding along.
    assert decision.chip == "none"
    assert decision.chip_rule["status"] == "declined_with_news"
    assert decision.chip_rule["news"] == [
        {"player_id": 18, "category": "injured", "from": 85.0, "to": 0.0}
    ]
    assert decision.replan["status"] == PENDING_PIN
    assert decision.replan_offer is NO_FH
    assert len(replanner.calls) == 1


def test_taking_the_re_plan_after_a_news_backed_decline_sends_it():
    client, decision = go(
        [
            [use("adjust_players", adjust(18, 0.0, "hamstring", category="injured"))],
            done(plan_id=0, justification=DECLINE_FH),
            done(plan_id=2, justification=DECLINE_FH),
        ]
    )

    assert decision.plan is NO_FH and decision.replan["adopted"] == "taken"


def test_a_token_tweak_does_not_unlock_it():
    client, decision = go(
        [
            [use("adjust_players", adjust(18, 80.0, "a knock", category="doubt"))],
            done(plan_id=0, justification=DECLINE_FH),
            done(plan_id=0, justification=DECLINE_FH),
        ]
    )

    assert decision.chip == FREE_HIT


def test_news_on_a_man_the_chip_does_not_turn_on_does_not_unlock_it():
    # 16 is in no eleven: not the free hit's, not the current one.
    client, decision = go(
        [
            [use("adjust_players", adjust(16, 0.0, "hamstring", category="injured"))],
            done(plan_id=0, justification=DECLINE_FH),
            done(plan_id=0, justification=DECLINE_FH),
        ]
    )

    assert decision.chip == FREE_HIT


def test_a_fresh_ledger_doubt_on_a_current_starter_unlocks_it():
    entry = Entry(
        player_id=3, gw=EVENT, category="doubt", expected_minutes=30.0, tier=1,
        quote_date="2026-08-20", source=None, note="", return_gw=None,
        checked_at="2026-08-20T10:00:00+00:00", run="early", fpl={},
    )
    client, decision = go(
        [done(plan_id=0, justification=DECLINE_FH)], FakeReplanner(answer=None),
        ledger={3: Judged(entry, True, None)},
    )

    assert decision.chip == "none"
    assert decision.chip_rule["status"] == "declined_with_news"


# --- where the rule does not bind -----------------------------------------------


def test_with_a_later_week_worth_saving_it_for_the_decline_stands(monkeypatch):
    monkeypatch.setattr(loop, "SOLVE0", FREE)
    client, decision = go([done(plan_id=0, justification=DECLINE_FH)], FakeReplanner(answer=None))

    assert decision.chip == "none"
    assert decision.chip_rule is None


def test_a_rule_that_cannot_be_checked_does_not_bind(monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise RuntimeError("bad calendar")

    monkeypatch.setattr(agent, "bound_chip", broken)
    client, decision = go([done(plan_id=0, justification=DECLINE_FH)], FakeReplanner(answer=None))

    assert decision.chip == "none"
    assert "chip rule: not checked (RuntimeError)" in capsys.readouterr().out


def test_news_that_cannot_be_read_plays_the_bound_chip(monkeypatch, capsys):
    def broken(**kwargs):
        raise RuntimeError("bad ledger")

    monkeypatch.setattr(agent, "news_behind", broken)
    client, decision = go([done(plan_id=0, justification=DECLINE_FH)])

    assert len(client.requests) == 1
    assert decision.chip == FREE_HIT and decision.plan is FH_ROLL
    assert "news not read (RuntimeError)" in capsys.readouterr().out


# --- the fallbacks ---------------------------------------------------------------


def test_a_fallback_plays_the_bound_chip():
    fallback = agent._abandoned(BOUND, None, "out of time", loop.INPUTS)

    assert fallback.plan is FH_ROLL and fallback.chip == FREE_HIT
    assert fallback.chip_rule["status"] == "fallback"


def test_a_fallback_with_a_later_week_worth_saving_it_for_leaves_it():
    assert agent._abandoned(FREE, None, "out of time", loop.INPUTS).chip == "none"


def test_a_fallback_with_no_inputs_plays_nothing():
    assert agent._abandoned(BOUND, None, "setup").chip == "none"


def test_an_api_error_before_any_finalize_is_the_solvers_week_with_its_chip():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client, decision = go([anthropic.APIConnectionError(request=request)])

    assert decision.source.startswith("solver-fallback")
    assert decision.chip == FREE_HIT


def test_a_conversation_that_cannot_be_built_still_gets_the_rule(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("setup")

    monkeypatch.setattr(agent, "_Conversation", broken)
    decision = run_manager(
        loop.FakeClient([]), loop.CFG, loop.INPUTS, BOUND, loop.XP, loop.BRIEFING, loop.FakeResolver()
    )

    assert decision.chip == FREE_HIT


# --- the earlier call -------------------------------------------------------------


def earlier_roll() -> Continuity:
    earlier = Earlier(
        mode="early", ts=datetime(2026, 8, 20, 18, 39, tzinfo=UTC), squad=frozenset(SQUAD),
        squad_before=frozenset(SQUAD), transfers_in=(), transfers_out=(), captain=8, vice=13,
        chip="none", reason="", by_gaffer=True, declined=FREE_HIT,
    )
    return Continuity(
        earlier=earlier, since={}, used=dict.fromkeys(range(1, 19), 85.0), known={}, chip_moved=False,
    )


def test_playing_the_bound_chip_over_an_earlier_roll_needs_no_reason():
    fh_case = "Free hit now. " + loop.GOOD_CHIP.replace("Triple captain", "Free hit")
    client, decision = go(
        [done(plan_id=0, chip=FREE_HIT, justification=fh_case)], continuity=earlier_roll()
    )

    assert len(client.requests) == 1
    assert decision.chip == FREE_HIT
    assert decision.change_reason == RULE_REASON


def test_the_rules_week_is_never_refused_for_changing_the_earlier_call():
    client, decision = go(
        [done(plan_id=0, justification=DECLINE_FH)] * 2, continuity=earlier_roll()
    )

    assert len(client.requests) == 2
    assert decision.chip == FREE_HIT
    assert decision.change_reason == RULE_REASON


def test_a_bound_triple_captain_on_another_captain_is_still_held_to_the_earlier_call(monkeypatch):
    # The waiver covers the chip, not an armband moved with it.
    tc = HeldChip("triple_captain", 1, 38)
    tc_path = replace(FH_ROLL.path, week1_chip="triple_captain", week1_freehit_squad=[], week1_freehit_xi=[])
    tc_roll = replace(FH_ROLL, path=tc_path)
    board = replace(
        FH_BOARD, plans=[tc_roll, PLAIN_SWAP], choice=tc_roll,
        calendar=ChipCalendar((CalendarEntry(tc, None, None, {w: 0.0 for w in WEEKS}),), 0.97, {}, 38),
    )
    monkeypatch.setattr(loop, "SOLVE0", board)
    tc_case = loop.GOOD_CHIP
    again = done(plan_id=0, chip="triple_captain", captain=9, vice=13, justification=tc_case,
                 why="nine has the better fixture this week")
    client, decision = go(
        [
            done(plan_id=0, chip="triple_captain", captain=9, vice=13, justification=tc_case),
            again, again,
        ],
        continuity=earlier_roll(),
    )

    refusal = only_result(client.requests[1])
    assert refusal["is_error"] is True and "change_reason" in refusal["content"]
    assert decision.change_reason == "nine has the better fixture this week"


def test_board_fixture_sanity():
    assert rp.FH_ROLL.path.week1_chip == FREE_HIT


def test_a_doubt_walked_back_does_not_unlock_the_decline():
    client, decision = go(
        [
            [use("adjust_players", adjust(18, 40.0, "a knock", category="doubt"))],
            [use("adjust_players", adjust(18, 85.0, "trained fully", category="doubt"))],
            done(plan_id=0, justification=DECLINE_FH),
            done(plan_id=0, justification=DECLINE_FH),
        ]
    )

    assert "chip rule" in only_result(client.requests[3])["content"]
    assert decision.chip == FREE_HIT
