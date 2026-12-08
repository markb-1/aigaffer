"""The gaffer overrules the chip a plan was built for: justified, then re-planned.

The universe is the loop's (tests/test_manager_agent.py). The solver's choice
here is a roll built for a free hit this week (``FH_ROLL``): its net counts the
free hit and its path plans none later. Declining it is the GW15 shape. The
re-planner stands in for one window solve with the chip pinned
(:func:`aigaffer.solver.plans.solve_window`), and its answer ``NO_FH`` buys two
players and plays the free hit later — the plan the gaffer should be shown
before anything is sent.
"""

from dataclasses import dataclass, field, replace

import anthropic
import httpx
import pytest

from aigaffer.manager import agent
from aigaffer.manager.agent import PENDING_PIN, REPLANNED
from aigaffer.solver.multiweek import PlannedMove, PlannedPath
from tests import test_manager_agent as loop
from tests.test_manager_agent import (
    FRESH_HIT, GOOD_CHIP, ROLL, SOLVE0, SQUAD, SWAP, FakeResolver, converse, finalize, only_result,
    reply, use,
)

LATER = loop.EVENT_ID + 3
BOARD0 = {"board": 0}
BOARD1 = {"board": 1}

FH_PATH = PlannedPath(
    moves=[PlannedMove(event=loop.EVENT_ID + 1, transfers_in=[], transfers_out=[], hits=0, chip="triple_captain")],
    objective=268.4,
    weekly_xp={},
    week1_chip="free_hit",
    week1_freehit_squad=[pid for pid in SQUAD if pid != 15] + [18],
    week1_freehit_xi=[1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 18],
)
FH_ROLL = replace(ROLL, objective=268.4, path=FH_PATH)
# The shortlist's other plan: no chip this week, the free hit later.
PLAIN_SWAP = replace(
    SWAP,
    path=PlannedPath(
        moves=[PlannedMove(event=LATER, transfers_in=[], transfers_out=[], hits=0, chip="free_hit")],
        objective=248.0, weekly_xp={}, week1_chip="none",
    ),
)
NO_FH = replace(
    FRESH_HIT,
    objective=266.9,
    path=PlannedPath(
        moves=[PlannedMove(event=LATER, transfers_in=[], transfers_out=[], hits=0, chip="free_hit")],
        objective=266.9, weekly_xp={}, week1_chip="none", proven=True,
    ),
)
# The same opening as FH_ROLL, re-planned: rolls, free hit later.
SAME_ROLL = replace(NO_FH, squad=ROLL.squad, xi=ROLL.xi, transfers_in=[], transfers_out=[], hits=0, objective=265.8)

FH_BOARD = replace(SOLVE0, plans=[FH_ROLL, PLAIN_SWAP], choice=FH_ROLL, board=BOARD0)

DECLINE_FH = (
    "Declining the free hit this week: Hume and Moss both start and the club"
    " confirmed nobody new is injured, so the one-week team the free hit would"
    " field gains little over ours, and the plan keeps it for a later week."
)


@dataclass
class FakeReplanner:
    answer: object = None
    error: Exception | None = None
    calls: list = field(default_factory=list)

    def __call__(self, board, pin):
        self.calls.append((board, pin))
        if self.error is not None:
            raise self.error
        return None if self.answer is None else (self.answer, self.answer.path)


@pytest.fixture(autouse=True)
def fh_board(monkeypatch):
    monkeypatch.setattr(loop, "SOLVE0", FH_BOARD)


def run(script, replanner=None, resolver=None, **kwargs):
    return converse(
        [turn if isinstance(turn, (loop.Response, Exception)) else reply(*turn) for turn in script],
        resolver,
        replanner=replanner,
        **kwargs,
    )


def done(**kwargs):
    return [use("finalize_decision", finalize(**kwargs))]


# --- the decline has to be argued ---------------------------------------------


def test_declining_the_plans_chip_without_news_is_sent_back_once():
    replanner = FakeReplanner(answer=SAME_ROLL)
    client, decision = run(
        [done(plan_id=0), done(plan_id=0, justification=DECLINE_FH)], replanner
    )

    refusal = only_result(client.requests[1])
    assert refusal["is_error"] is True
    assert "free hit" in refusal["content"].lower()
    assert "news" in refusal["content"]
    assert decision.chip_justification == DECLINE_FH


def test_a_second_miss_is_accepted_rather_than_sent_back_again(capsys):
    replanner = FakeReplanner(answer=SAME_ROLL)
    client, decision = run([done(plan_id=0), done(plan_id=0)], replanner)

    assert len(client.requests) == 2
    assert decision.source == "manager"
    assert "decline unargued" in capsys.readouterr().out


def test_the_abbreviation_names_the_chip():
    replanner = FakeReplanner(answer=SAME_ROLL)
    case = DECLINE_FH.replace("the free hit", "the FH")
    client, decision = run([done(plan_id=0, justification=case)], replanner)

    assert len(client.requests) == 1
    assert decision.chip_justification == case


def test_choosing_another_plan_still_declines_the_solvers_chip():
    # Plan 1 plays nothing this week, but it comes from the solve whose choice
    # plays the free hit now: that is a decline too, and it is argued.
    client, decision = run(
        [done(plan_id=1), done(plan_id=1, justification=DECLINE_FH)], FakeReplanner()
    )

    assert only_result(client.requests[1])["is_error"] is True
    assert decision.plan is PLAIN_SWAP
    # Its own net is current, so nothing is re-planned.
    assert decision.replan is None


def test_with_no_chip_anywhere_nothing_changes(monkeypatch):
    monkeypatch.setattr(loop, "SOLVE0", replace(FH_BOARD, plans=[PLAIN_SWAP], choice=PLAIN_SWAP))
    replanner = FakeReplanner()
    client, decision = run([done(plan_id=0)], replanner)

    assert len(client.requests) == 1
    assert replanner.calls == []
    assert decision.replan is None and decision.replan_spent is False


# --- the re-plan ----------------------------------------------------------------


def test_a_declined_free_hit_is_re_planned_and_shown_before_it_is_sent():
    replanner = FakeReplanner(answer=NO_FH)
    client, decision = run(
        [
            done(plan_id=0, justification=DECLINE_FH),
            done(plan_id=2, captain=8, vice=13),
        ],
        replanner,
    )

    assert replanner.calls == [(BOARD0, ("none", True))]
    offer = only_result(client.requests[1])
    assert offer["is_error"] is True
    assert "plan 2" in offer["content"]
    assert "Quinn" in offer["content"] and "Reid" in offer["content"]
    assert "re-planned around them" in offer["content"]
    assert decision.plan is NO_FH
    assert decision.chip == "none"
    # The argument for declining it is kept from the finalize that made it.
    assert decision.chip_justification == DECLINE_FH
    assert decision.replan["status"] == REPLANNED
    assert decision.replan["adopted"] == "taken"
    assert decision.replan["offered"] == 2
    assert decision.replan["pin"] == ["none", True]
    assert decision.replan_spent is True


def test_the_same_opening_is_adopted_without_another_turn():
    replanner = FakeReplanner(answer=SAME_ROLL)
    client, decision = run([done(plan_id=0, justification=DECLINE_FH)], replanner)

    assert len(client.requests) == 1
    assert decision.plan is SAME_ROLL
    assert decision.replan["status"] == REPLANNED
    assert decision.replan["adopted"] == "same_moves"
    # Filed under an id of its own, so the snapshot finds it by identity.
    assert decision.registry[decision.replan["offered"]] is SAME_ROLL


def test_a_free_hit_played_on_a_plan_without_one_is_never_adopted_silently(monkeypatch):
    # The re-plan with the free hit pinned on moves nobody in the standing
    # squad — the same transfers — but fields a team the gaffer never saw.
    plain_roll = replace(PLAIN_SWAP, squad=ROLL.squad, xi=ROLL.xi, transfers_in=[], transfers_out=[])
    monkeypatch.setattr(loop, "SOLVE0", replace(FH_BOARD, plans=[plain_roll], choice=plain_roll))
    fh_now = replace(FH_ROLL, objective=270.0)
    replanner = FakeReplanner(answer=fh_now)
    fh_case = "Free hit now. " + GOOD_CHIP.replace("Triple captain", "Free hit")
    client, decision = run(
        [
            done(plan_id=0, chip="free_hit", justification=fh_case),
            done(plan_id=1, chip="free_hit", justification=fh_case),
        ],
        replanner,
    )

    assert replanner.calls == [(BOARD0, ("free_hit", True))]
    offer = only_result(client.requests[1])["content"]
    assert "Reid" in offer, "the free hit's eleven is shown"
    # With the armbands the run would field, so his reasons can match them.
    assert "; captain " in offer and ", vice " in offer
    assert decision.plan is fh_now


def test_declining_the_plan_again_hands_his_moves_to_the_pinned_re_plan():
    replanner = FakeReplanner(answer=NO_FH)
    client, decision = run(
        [
            done(plan_id=0, justification=DECLINE_FH),
            done(plan_id=0, justification=DECLINE_FH),
        ],
        replanner,
    )

    # Never solved twice in the conversation: his moves go to the
    # orchestrator's pinned re-plan, the refused offer riding along.
    assert len(replanner.calls) == 1
    assert decision.plan is FH_ROLL and decision.chip == "none"
    assert decision.replan["status"] == PENDING_PIN
    assert decision.replan_spent is False
    assert decision.replan_offer is NO_FH


def test_a_different_chip_is_pinned_on():
    replanner = FakeReplanner(answer=None)
    client, decision = run(
        [done(plan_id=0, chip="triple_captain", justification=GOOD_CHIP + " " + DECLINE_FH)],
        replanner,
    )

    assert replanner.calls == [(BOARD0, ("triple_captain", True))]
    assert decision.replan["status"] == PENDING_PIN
    assert decision.replan_offer is None and decision.replan_spent is False


def test_a_re_plan_that_fails_leaves_the_decision_to_the_pinned_re_plan(capsys):
    replanner = FakeReplanner(error=RuntimeError("cbc"))
    client, decision = run([done(plan_id=0, justification=DECLINE_FH)], replanner)

    assert decision.source == "manager"
    assert decision.replan["status"] == PENDING_PIN
    assert decision.replan_spent is False and decision.replan_offer is None
    assert "RuntimeError" in capsys.readouterr().out
    assert "cbc" not in decision.replan["reason"]


def test_without_a_re_planner_the_decision_waits_for_the_orchestrator():
    client, decision = run([done(plan_id=0, justification=DECLINE_FH)], None)

    assert decision.replan is None and decision.replan_spent is False
    assert decision.board == BOARD0


def test_no_time_for_a_solve_leaves_it_to_the_orchestrator(monkeypatch):
    clock = iter([0.0] + [agent.TIME_BUDGET_SECONDS - 60.0] * 50)
    monkeypatch.setattr(agent, "monotonic", lambda: next(clock))
    replanner = FakeReplanner(answer=NO_FH)
    client, decision = run([done(plan_id=0, justification=DECLINE_FH)], replanner)

    assert replanner.calls == []
    assert decision.replan is None and decision.replan_spent is False


def test_the_board_follows_the_resolve():
    resolver = FakeResolver(solved=replace(loop.SOLVE1, board=BOARD1))
    replanner = FakeReplanner(answer=SAME_ROLL)
    client, decision = run(
        [[use("resolve", {})], done(plan_id=0, justification=DECLINE_FH)], replanner, resolver
    )

    assert replanner.calls[0][0] == BOARD1
    assert decision.board == BOARD1


def test_a_conversation_that_dies_after_the_offer_keeps_his_decision():
    replanner = FakeReplanner(answer=NO_FH)
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client, decision = run(
        [done(plan_id=0, justification=DECLINE_FH), anthropic.APIConnectionError(request=request)],
        replanner,
    )

    assert decision.source == "manager"
    assert decision.plan is FH_ROLL
    assert decision.replan["status"] == PENDING_PIN
    assert decision.replan_spent is False
    assert decision.replan_offer is NO_FH


def test_an_unproven_re_plan_is_offered_as_rough():
    rough = replace(NO_FH, path=replace(NO_FH.path, proven=False))
    client, _ = run(
        [done(plan_id=0, justification=DECLINE_FH), done(plan_id=2)], FakeReplanner(answer=rough)
    )

    assert "rough" in only_result(client.requests[1])["content"]


def test_a_re_plan_that_changes_the_earlier_call_asks_for_its_reason_once():
    # The GW15 shape with a roll already told to the owner: the re-plan buys
    # two, which changes that call, so the offer asks for change_reason and the
    # finalize that gives it is accepted.
    from datetime import UTC, datetime

    from aigaffer.continuity import Continuity, Earlier

    earlier = Earlier(
        mode="early", ts=datetime(2026, 8, 20, 18, 39, tzinfo=UTC), squad=frozenset(SQUAD),
        squad_before=frozenset(SQUAD), transfers_in=(), transfers_out=(), captain=8, vice=13,
        chip="none", reason="", by_gaffer=True,
    )
    context = Continuity(
        earlier=earlier, since={}, used=dict.fromkeys(range(1, 19), 80.0), known={}, chip_moved=False,
    )
    replanner = FakeReplanner(answer=NO_FH)
    client, decision = run(
        [
            done(plan_id=0, justification=DECLINE_FH),
            done(plan_id=2, why="without the free hit two moves beat the roll"),
        ],
        replanner,
        continuity=context,
    )

    assert "change_reason" in only_result(client.requests[1])["content"]
    assert decision.plan is NO_FH
    assert decision.replan["status"] == REPLANNED
    assert decision.change_reason
