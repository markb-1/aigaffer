"""What is still to change from the team FPL will carry over. Pure; no I/O.

If nothing is changed before a deadline, FPL plays the last entered team
again: the same eleven, the same bench order, the same armbands. A week the
plan rolls reads as "nothing to do" when the checklist opens on "No
transfers — roll.", and the armband and bench left from last week then go
in unchanged. This module says, in one line for the phone, what differs
between the plan and that carried team.

Only public data is read: the current gameweek's picks, which every run
already fetches. Before a deadline, edits the owner has made for the coming
gameweek are invisible (that needs an authenticated endpoint, which this
project never calls). So the line is against the last entered team, says
so, and is phrased as target states ("captain X", "start Y", "bench order
...") that cost nothing to read twice: a change already made is a no-op,
never a wrong instruction.

The carried team is rebuilt from the served picks with any automatic
substitutions undone. The picks endpoint serves a played gameweek *after*
its auto-subs, with the sub-in in the eleven and the sub-out on the bench in
his slot, while the next gameweek carries the team as entered. The served
eleven is re-sorted by position type, so the undo works on the eleven as a
set and on the bench by slot, never on eleven-slot numbers.

Transfers are applied the way FPL applies them: the player in takes the
player out's slot, starter for starter and bench slot for bench slot. Where
that slot depends on how the owner pairs moves in the app (two moves in one
position, one sale starting and one benched), the line does not guess.

Every doubt drops the line: the checklist is then exactly the one it was
before this module existed.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from aigaffer.chips import BENCH_BOOST, CHIP_API_NAMES, FREE_HIT, WILDCARD
from aigaffer.data.models import Player, Squad
from aigaffer.solver.lineup import Lineup

GOALKEEPER = 1
XI_SIZE = 11
SQUAD_SIZE = 15
SKIP = " (skip any you've already done)"
NEW_FIFTEEN = (
    "Still to change: a whole new fifteen ({chip}) — enter it,"
    " then set the XI, bench and armbands as planned."
)
AMBIGUOUS = "set the XI and bench as planned"


@dataclass(frozen=True)
class Carried:
    """The team FPL plays if nothing changes: the last entered one.

    ``bench`` is in substitution order with the keeper first, as
    :class:`~aigaffer.solver.lineup.Lineup` keeps it. An armband that cannot
    be read off the picks is None, and the line then prints both as targets.
    """

    gw: int
    xi: frozenset[int]
    bench: tuple[int, ...]
    captain: int | None
    vice: int | None


def carried_team(
    squad: Squad | None, event_id: int, chips_used: Iterable[dict]
) -> Carried | None:
    """The entered team behind ``squad``, or None when it can't be known.

    ``event_id`` is the gameweek being planned. The picks must be the one
    before it, the team that carries into it. ``chips_used`` is the season's
    chip history: in the gameweek after a free hit the served picks are the
    temporary team, and ``squad`` is the one that reverts
    (:func:`~aigaffer.data.owned_squad.owned_squad`), stamped with the free
    hit's gameweek; the team entered behind it is not claimed, so that week
    has no carried team. Malformed picks, or an auto-sub that doesn't
    sit the way FPL serves one, are None too.
    """
    if squad is None or squad.event != event_id - 1:
        return None
    if any(
        chip.get("name") == CHIP_API_NAMES[FREE_HIT] and chip.get("event") == squad.event
        for chip in chips_used
    ):
        return None
    by_slot = {pick.position: pick for pick in squad.picks}
    elements = {pick.element for pick in squad.picks}
    if (
        len(squad.picks) != SQUAD_SIZE
        or sorted(by_slot) != list(range(1, SQUAD_SIZE + 1))
        or len(elements) != SQUAD_SIZE
    ):
        return None
    xi = {by_slot[slot].element for slot in range(1, XI_SIZE + 1)}
    bench = [by_slot[slot].element for slot in range(XI_SIZE + 1, SQUAD_SIZE + 1)]
    for sub_in, sub_out in reversed(squad.automatic_subs):
        # As served: the sub-in plays in the eleven, the sub-out sits in the
        # bench slot the sub-in was entered in. Anything else is not an
        # auto-sub this module understands.
        if sub_in not in xi or sub_out not in bench:
            return None
        bench[bench.index(sub_out)] = sub_in
        xi = (xi - {sub_in}) | {sub_out}
    captains = [p.element for p in squad.picks if p.is_captain]
    vices = [p.element for p in squad.picks if p.is_vice_captain]

    def armband(holders: list[int]) -> int | None:
        return holders[0] if len(holders) == 1 and holders[0] in xi else None

    return Carried(
        gw=squad.event,
        xi=frozenset(xi),
        bench=tuple(bench),
        captain=armband(captains),
        vice=armband(vices),
    )


class _Unknowable(Exception):
    """A move or a team the line cannot place with certainty."""


def still_to_change(
    carried: Carried | None,
    lineup: Lineup | None,
    chip: str,
    players: dict[int, Player],
    *,
    pending: tuple[Iterable[int], Iterable[int]] = ((), ()),
    made: tuple[Iterable[int], Iterable[int]] = ((), ()),
    chip_entered: bool = False,
) -> str | None:
    """The line, or None when there is nothing it can honestly say.

    ``lineup`` is the operative plan's fielded team and ``chip`` its chip.
    ``pending`` is the plan's moves still to make, as ``(out, in)`` id sets,
    and ``made`` the moves already entered with "Transfers made". Both are
    applied in-slot, ``made`` first. Pairs are never taken from the caller,
    since its pairings are presentational; they are redone here by position.
    ``chip_entered`` says the chip was already played: an entered free hit
    has no line, since its team is not in the picks.
    """
    if carried is None:
        return None
    if chip == FREE_HIT and chip_entered:
        return None
    if chip in (WILDCARD, FREE_HIT) and not chip_entered:
        return NEW_FIFTEEN.format(chip=chip.replace("_", " ").title())
    if lineup is None:
        return None
    try:
        return _line(carried, lineup, chip, players, pending, made)
    except _Unknowable:
        return None


def _line(
    carried: Carried,
    lineup: Lineup,
    chip: str,
    players: dict[int, Player],
    pending: tuple[Iterable[int], Iterable[int]],
    made: tuple[Iterable[int], Iterable[int]],
) -> str | None:
    xi, bench = set(carried.xi), list(carried.bench)
    sold: set[int] = set()
    ambiguous_xi = ambiguous_order = False
    pending_out, pending_in = (set(ids) for ids in pending)
    for outs, ins in (made, (pending_out, pending_in)):
        xi, bench, split, unordered = _apply(xi, bench, set(outs), set(ins), players)
        ambiguous_xi |= split
        ambiguous_order |= unordered
        sold |= set(outs)

    planned = set(lineup.xi) | set(lineup.bench)
    if (
        len(lineup.xi) != XI_SIZE
        or len(lineup.bench) != SQUAD_SIZE - XI_SIZE
        or len(planned) != SQUAD_SIZE
        or planned != xi | set(bench)
        or not all(pid in players for pid in planned)
    ):
        raise _Unknowable
    for team_xi, team_bench in ((lineup.xi, lineup.bench), (xi, bench)):
        keepers = [pid for pid in team_xi if players[pid].element_type == GOALKEEPER]
        if len(keepers) != 1 or players[team_bench[0]].element_type != GOALKEEPER:
            raise _Unknowable

    def name(pid: int) -> str:
        return players[pid].web_name

    def names(pids: Iterable[int]) -> str:
        return ", ".join(name(pid) for pid in pids)

    items: list[str] = []
    if (
        carried.captain is None
        or carried.vice is None
        or carried.captain in sold
        or carried.vice in sold
    ):
        # A sold or unreadable armband: what FPL defaults it to is not
        # something to predict, so both are said as targets.
        items += [f"captain {name(lineup.captain)}", f"vice {name(lineup.vice)}"]
    else:
        if carried.captain != lineup.captain:
            items.append(f"captain {name(carried.captain)} → {name(lineup.captain)}")
        if carried.vice != lineup.vice:
            items.append(f"vice {name(carried.vice)} → {name(lineup.vice)}")

    # On a bench boost all fifteen score: the eleven and the bench order
    # change nothing.
    if chip != BENCH_BOOST:
        if ambiguous_xi:
            items.append(AMBIGUOUS)
        else:
            order = {pid: i for i, pid in enumerate(lineup.xi)}
            start = sorted(
                (set(lineup.xi) - xi) | (pending_in & set(lineup.xi)),
                key=lambda pid: (players[pid].element_type, order[pid]),
            )
            drop = [pid for pid in lineup.bench if pid in xi]
            moved = []
            if start:
                moved.append(f"start {names(start)}")
            if drop:
                moved.append(f"bench {names(drop)}")
            if moved:
                items.append(", ".join(moved))
            outfield = list(lineup.bench[1:])
            if (
                outfield != bench[1:]
                or ambiguous_order
                or pending_in & set(outfield)
            ):
                items.append(f"bench order {names(outfield)}")

    if not items:
        if pending_out:
            return (
                f"After the transfers below, your GW{carried.gw} team as entered"
                " matches the plan — just confirm."
            )
        return f"Your GW{carried.gw} team as entered matches the plan — just confirm."
    after = " after the transfers" if pending_out else ""
    return f"Still to change from your GW{carried.gw} team{after}: " + " · ".join(items) + SKIP


def _apply(
    xi: set[int],
    bench: list[int],
    outs: set[int],
    ins: set[int],
    players: dict[int, Player],
) -> tuple[set[int], list[int], bool, bool]:
    """``outs`` replaced by ``ins``, each signing in a sold player's slot.

    Returns the new eleven and bench, whether the eleven is ambiguous (two
    or more moves in one position whose sales straddle the eleven and the
    bench, so the owner's pairing in the app decides who starts), and
    whether the bench order is (two or more such sales from the bench). An
    ambiguous assignment is still made, in id order, so the fifteen is right
    either way; the flags tell the caller not to read the slots.
    """
    squad = xi | set(bench)
    if not outs <= squad or ins & squad or len(outs) != len(ins):
        raise _Unknowable
    if not all(pid in players for pid in outs | ins):
        raise _Unknowable
    gone: dict[int, list[int]] = defaultdict(list)
    came: dict[int, list[int]] = defaultdict(list)
    for pid in sorted(outs):
        gone[players[pid].element_type].append(pid)
    for pid in sorted(ins):
        came[players[pid].element_type].append(pid)
    if {k: len(v) for k, v in gone.items()} != {k: len(v) for k, v in came.items()}:
        raise _Unknowable
    xi, bench = set(xi), list(bench)
    split = unordered = False
    for position, sales in gone.items():
        benched = [pid for pid in sales if pid in bench]
        if len(sales) > 1 and 0 < len(benched) < len(sales):
            split = True
        if len(benched) > 1:
            unordered = True
        for sale, signing in zip(sales, came[position], strict=True):
            if sale in xi:
                xi = (xi - {sale}) | {signing}
            else:
                bench[bench.index(sale)] = signing
    return xi, bench, split, unordered
