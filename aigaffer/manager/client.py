"""The Anthropic client every conversation with the gaffer is built with.

One place, because two conversations now use it — the hourly manager
(:func:`aigaffer.orchestrator._consult`) and the chip what-if's opinion
(:mod:`aigaffer.manager.chip_opinion`) — and a client built against the
clock in one and the SDK's defaults in the other would be two different
bets on how long a turn may take.

The SDK is imported inside the function and nowhere at module scope, so a run
that never asks the gaffer anything never imports it.
"""

from typing import TYPE_CHECKING

from aigaffer.config import Config

if TYPE_CHECKING:
    import anthropic

# Bounded, because the SDK is not by default: ten minutes a request and two
# retries is half an hour of one turn, inside a job that is given forty for
# the whole run.
#
# Five minutes, not the two this was first written with. Two was chosen
# against a turn that hangs and never against a turn that works: a turn of
# this model at medium effort, running its web searches on the server before
# a single token comes back, takes minutes on purpose. Live it never once
# finished — two attempts of two minutes each, no searches, no turns, and the
# fallback every time, which is a manager who can never be reached wearing the
# clothes of a manager who was unlucky.
#
# One retry stays, and the worst case adds up rather than overlaps: the loop's
# own budget (:data:`~aigaffer.manager.agent.TIME_BUDGET_SECONDS`, twelve
# minutes) is checked before a request, and a hung last request burns ten
# more. A resolve that request asks for once the budget has gone is refused,
# because nothing is left to read it. Twenty-two minutes inside the manager,
# against a job that is given forty, which leaves the solver's own sweep before
# him and the week's rendering and sending after: the thing that must not be
# missed.
CLIENT_TIMEOUT_SECONDS = 300.0
CLIENT_RETRIES = 1


def build_client(cfg: Config) -> "anthropic.Anthropic":
    """The client, with the key from ``cfg`` and the clock above."""
    import anthropic

    return anthropic.Anthropic(
        api_key=cfg.anthropic_api_key,
        timeout=CLIENT_TIMEOUT_SECONDS,
        max_retries=CLIENT_RETRIES,
    )


# The gameweek review's client: one short request with no searches, so three
# minutes is generous, and no retry — a review that fails tries again on the
# next tick, and a retry here is minutes the tick never needed to spend.
REVIEW_TIMEOUT_SECONDS = 180.0


def build_review_client(cfg: Config) -> "anthropic.Anthropic":
    """The client for :mod:`aigaffer.manager.review_writer`."""
    import anthropic

    return anthropic.Anthropic(
        api_key=cfg.anthropic_api_key,
        timeout=REVIEW_TIMEOUT_SECONDS,
        max_retries=0,
    )
