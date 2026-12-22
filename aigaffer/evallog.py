"""The evaluation log: what a deadline run knew, kept so it can be scored later.

A week can be scored long after it was played, but only against what was known
before it: the minutes the model would have used, FPL's own forecast, the plan
the planner liked before the gaffer read the news. None of that can be had
again once the deadline has gone, so the deadline run writes it down, once, in
``state/eval/gw{n}.json``, and nothing rewrites it with hindsight.

It sits beside the run's snapshot (:mod:`aigaffer.detailed.snapshot`) and
keeps only what that does not. The snapshot has each player's minutes and xP
as the decision was costed on them, and each plan's moves and net; an
adjustment changes one player's coming week and nothing else, so the model's
own numbers differ from the snapshot's only for the players in ``calls``.
``snapshot`` is the run's stamp, the same one the snapshot carries as ``ts``:
the two belong together when those agree and not otherwise.

Public FPL data and the bot's own numbers, by player id. No words: not the
gaffer's reasons, and nothing the owner said.
"""

import json
import os
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from aigaffer.data.models import Event, Player
from aigaffer.fielding import fielded_lineup
from aigaffer.model.xp import PlayerProjection
from aigaffer.news_ledger import Entry
from aigaffer.solver.lineup import Lineup, attacking_evs, pick_lineup
from aigaffer.solver.multiweek import FREE_HIT
from aigaffer.solver.optimizer import Plan

VERSION = 1
EVAL_DIR = "eval"

# One file a gameweek, committed with the rest of ``state/``. A real week is
# about five thousand bytes; this is what keeps a strange one from being more.
MAX_BYTES = 30_000


class TooLarge(ValueError):
    """The record is over :data:`MAX_BYTES` with everything spare cut."""


def model_minutes(
    xmins: dict[int, float], applied: Iterable[dict], unapplied: Iterable[dict]
) -> dict[str, float | None]:
    """The model's own minutes for everyone the gaffer made a call on, before
    any of his calls. None for a player the model had no history for."""
    called = {entry["player_id"] for entry in [*applied, *unapplied]}
    return {str(pid): _rounded(xmins.get(pid), 1) for pid in sorted(called)}


def minute_calls(
    gw: int,
    xmins: dict[int, float],
    projections: dict[int, PlayerProjection],
    record: Iterable[dict],
    applied: Iterable[dict],
) -> dict[str, dict]:
    """Each player's minutes as the model had them and as the gaffer called them.

    ``record`` is every call in the order he made it, so ``called`` is his last
    word. ``applied`` are the calls the decision was costed on, and ``used`` is
    that number: the two differ when he called again after his last re-solve,
    and ``used`` is None when he never re-solved on the player at all.
    ``projections`` are the model's own, before any call.
    """
    used = {entry["player_id"]: entry["expected_minutes"] for entry in applied}
    called = {**used, **{entry["player_id"]: entry["expected_minutes"] for entry in record}}
    return {
        str(pid): {
            "model": _rounded(xmins.get(pid), 1),
            "called": _rounded(minutes, 1),
            "used": _rounded(used.get(pid), 1),
            "xp_model": (
                _rounded(projections[pid].per_gw.get(gw), 2) if pid in projections else None
            ),
        }
        for pid, minutes in sorted(called.items())
    }


def call_news(
    record: Iterable[dict], players: dict[int, Player], earlier: dict[int, Entry]
) -> dict[str, dict]:
    """What was behind each player's last call: the kind of news, how good its
    source, the day it was said, and FPL's own chance of him playing.

    ``chance`` is as FPL gives it, and is None for a player it has never
    flagged, which is most of them: that is no doubt about him, not a gap.

    ``earlier`` is the news ledger as the run found it. ``carried`` is that the
    call only repeats it: the same minutes on the same quote. None
    anywhere else is not known, which for ``carried`` includes a ledger with
    nothing in it, since one that could not be read looks the same.
    """
    kept = {}
    for call in record:
        pid, quoted = call["player_id"], call.get("quote_date")
        player, before = players.get(pid), earlier.get(pid)
        carried = None
        if quoted is not None and earlier:
            carried = before is not None and (before.expected_minutes, before.quote_date) == (
                call["expected_minutes"], quoted,
            )
        kept[str(pid)] = {
            "category": call.get("category"),
            "tier": call.get("tier"),
            "quote_date": quoted,
            "chance": None if player is None else player.chance_of_playing_next_round,
            "carried": carried,
        }
    return kept


def flips_eleven(
    gw: int,
    fifteen: Iterable[int],
    players: dict[int, Player],
    costed: dict[int, PlayerProjection],
    model: dict[int, PlayerProjection],
    applied: Iterable[dict],
) -> dict[str, bool]:
    """For each call the decision was costed on: with that call alone undone,
    would the eleven picked from this same ``fifteen`` have been another?

    It says nothing about the plan. A call that got a man sold is False here,
    because he is not in the fifteen to be picked or left out.
    """
    squad = list(fifteen)
    positions = {pid: players[pid].element_type for pid in squad}

    def eleven(projections: dict[int, PlayerProjection]) -> set[int]:
        points = {
            pid: projections[pid].per_gw.get(gw, 0.0) for pid in squad if pid in projections
        }
        return set(pick_lineup(squad, positions, points).xi)

    picked = eleven(costed)
    flips = {}
    for pid in {entry["player_id"] for entry in applied}:
        undone = {other: xp for other, xp in costed.items() if other != pid}
        if pid in model:
            undone[pid] = model[pid]
        flips[str(pid)] = pid in squad and eleven(undone) != picked
    return flips


def lined_up(chip: str | None, lineup: Lineup, freehit: Iterable[int] | None) -> dict:
    """A team sheet: the chip, the armbands, the bench in substitution order,
    and on a free hit the temporary fifteen they all belong to."""
    sheet = {
        "chip": chip,
        "captain": lineup.captain,
        "vice": lineup.vice,
        "bench": list(lineup.bench),
    }
    if freehit:
        sheet["fh"] = sorted(freehit)
    return sheet


def team(
    transfers_in: Iterable[int],
    transfers_out: Iterable[int],
    chip: str | None,
    lineup: Lineup,
    freehit: Iterable[int] | None,
) -> dict:
    """A week in full: its moves and its team sheet, readable without a plan."""
    return {
        "in": list(transfers_in),
        "out": list(transfers_out),
        **lined_up(chip, lineup, freehit),
    }


def build_eval(
    *,
    event: Event,
    clock: datetime,
    stamp: str,
    source: str,
    chosen: int | None,
    calls: dict[str, dict],
    pool: Iterable[int],
    players: dict[int, Player],
    costed: dict[int, PlayerProjection],
    plans: dict[int, Plan],
    planner: dict,
    decided: dict,
    health: dict,
    top_after_calls: int | None = None,
) -> dict:
    """The run, as one JSON-ready dict.

    ``plans`` are the candidates under the ids the snapshot files them by, each
    lined up here as the solver would on ``costed``, the projections the
    decision was made on. That is the plan's team sheet and not the gaffer's:
    he may overrule its armbands or decline its chip, so what was actually sent
    is ``decided``. ``planner`` is what the solver chose on the model's own
    minutes, before he was asked, and ``top_after_calls`` the plan it ranked
    first when he last re-solved, None when he never did.

    ``pool`` is the snapshot's players, ``clock`` the run's and ``stamp`` the
    same time as the snapshot writes it. A record over :data:`MAX_BYTES` keeps
    the chosen plan and the plans that hold, and says ``trimmed``.
    """
    record = {
        "v": VERSION,
        "gw": event.id,
        "ts": clock.isoformat(),
        "deadline_at": event.deadline_time.isoformat(),
        "snapshot": stamp,
        "source": source,
        "chosen": chosen,
        "calls": calls,
        "fpl": {
            str(pid): [players[pid].ep_next, players[pid].selected_by_percent]
            for pid in sorted(set(pool))
            if pid in players
        },
        "plans": {
            str(pid): _plan_sheet(plan, players, costed, event.id)
            for pid, plan in sorted(plans.items())
        },
        "planner": planner,
        "top_after_calls": top_after_calls,
        "decided": decided,
        "health": health,
    }
    if len(_encoded(record)) > MAX_BYTES:
        record["plans"] = {
            str(pid): record["plans"][str(pid)]
            for pid, plan in sorted(plans.items())
            if pid == chosen or not plan.transfers_in
        }
        record["trimmed"] = True
    return record


def _plan_sheet(
    plan: Plan,
    players: dict[int, Player],
    costed: dict[int, PlayerProjection],
    gw: int,
) -> dict:
    path = plan.path
    chip = path.week1_chip if path is not None else None
    standing = pick_lineup(
        plan.squad,
        {pid: player.element_type for pid, player in players.items()},
        {pid: projection.per_gw.get(gw, 0.0) for pid, projection in costed.items()},
        attacking_evs(costed, gw),
    )
    return lined_up(
        chip,
        fielded_lineup(chip, plan, standing, players, costed, gw),
        path.week1_freehit_squad if chip == FREE_HIT else None,
    )


def eval_path(state_dir: Path, gw: int) -> Path:
    """Where gameweek ``gw``'s record is kept."""
    return state_dir / EVAL_DIR / f"gw{gw}.json"


def write_eval(state_dir: Path, gw: int, record: dict) -> Path:
    """Write ``record`` as gameweek ``gw``'s, atomically, on one line.

    Raises :class:`TooLarge` before touching the disk, so an oversized second
    write leaves the first one standing, and ValueError for a number JSON has
    no word for. The caller's net is what keeps either from mattering.
    """
    text = _encoded(record)
    if len(text) > MAX_BYTES:
        raise TooLarge(f"{len(text)} bytes")
    path = eval_path(state_dir, gw)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(text)
    os.replace(temporary, path)
    return path


def _encoded(record: dict) -> bytes:
    line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (line + "\n").encode("utf-8")


def _rounded(value: float | None, places: int) -> float | None:
    return None if value is None else round(float(value), places)
