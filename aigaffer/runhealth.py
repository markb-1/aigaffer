"""What one run spent: tokens, failed searches and solver time, counted.

The counts are kept for the evaluation log (:mod:`aigaffer.evallog`) and read
by nothing that decides anything. They are taken where the work happens — the
model's requests, the search journal, the window's solves — and those places
are several calls below the run, so the counter is the context's rather than
an argument every signature between them would have to carry. A fallback or a
re-solve loses no counts that way either.

A run counts only inside :func:`counted`; anywhere else (the inbox, a what-if,
a replay) every note is a no-op. And no note ever raises: a count is not worth
a decision, so whatever goes wrong in one is the count's loss alone.
"""

from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

# The journal's prefix on a search that failed (manager/search_health.py).
# What follows it is the key: a code, or a kind of code run and its code.
SEARCH_ERROR = "search error: "

# Our name for each count, and the API's.
USAGE = {
    "in": "input_tokens",
    "cache_write": "cache_creation_input_tokens",
    "cache_read": "cache_read_input_tokens",
    "out": "output_tokens",
}


@dataclass
class RunHealth:
    """One run's counts, as they stand."""

    tokens: dict[str, Counter] = field(default_factory=dict)
    search_errors: Counter = field(default_factory=Counter)
    solves: int = 0
    seconds: float = 0.0
    unproven: int = 0
    no_plan: int = 0


_CURRENT: ContextVar[RunHealth | None] = ContextVar("aigaffer_run_health", default=None)


def counted(run: Callable) -> Callable:
    """Count what ``run`` spends, from zero, and stop counting when it ends.

    The run is called whatever becomes of the counter: one that will not start
    is a run with nothing counted.
    """

    @wraps(run)
    def counting(*args, **kwargs):
        try:
            token = _CURRENT.set(RunHealth())
        except Exception:  # a run uncounted, not a run lost
            token = None
        try:
            return run(*args, **kwargs)
        finally:
            if token is not None:
                with suppress(Exception):  # the run is over, and it stands
                    _CURRENT.reset(token)

    return counting


def note_response(part: str, response: Any) -> None:
    """One answered request of ``part`` of the run ("decision", "reasons")."""
    try:
        health = _CURRENT.get()
        if health is None:
            return
        counts = health.tokens.setdefault(part, Counter())
        counts["requests"] += 1
        usage = getattr(response, "usage", None)
        for ours, theirs in USAGE.items():
            spent = getattr(usage, theirs, None)
            if isinstance(spent, int):
                counts[ours] += spent
    except Exception:  # a count is not worth the week
        pass


def note_search_lines(lines: Iterable[str]) -> None:
    """The journal's lines on one response's searches: the errors, by code."""
    try:
        health = _CURRENT.get()
        if health is None:
            return
        for line in lines:
            if line.startswith(SEARCH_ERROR):
                health.search_errors[line.removeprefix(SEARCH_ERROR)] += 1
    except Exception:  # as above
        pass


def note_solve(seconds: float, state: str) -> None:
    """One window solve, in the words the solver's own log line uses for it."""
    try:
        health = _CURRENT.get()
        if health is None:
            return
        health.seconds += seconds
        health.solves += 1
        health.unproven += state == "unproven"
        health.no_plan += state == "no plan"
    except Exception:  # as above
        pass


def record() -> dict | None:
    """The counts so far, JSON-ready; None when nothing is being counted."""
    health = _CURRENT.get()
    if health is None:
        return None
    return {
        "tokens": {
            part: {"requests": counts["requests"], **{name: counts[name] for name in USAGE}}
            for part, counts in health.tokens.items()
        },
        "search_errors": dict(health.search_errors),
        "solves": {
            "n": health.solves,
            "seconds": round(health.seconds, 1),
            "unproven": health.unproven,
            "no_plan": health.no_plan,
        },
    }
