"""The team a week actually takes to the deadline.

Almost always the standing squad's eleven, already decided; on a free-hit
week the temporary team instead — the one the owner entered, if he has, or
the plan's own free-hit fifteen lined up by the week's rule. One function, so
that the run that fields the team, the checks that read it and the gaffer's
briefing that shows it to him can never field three different elevens.
"""

from aigaffer.chips import FREE_HIT
from aigaffer.data.models import Player
from aigaffer.executed import Executed
from aigaffer.model.xp import PlayerProjection
from aigaffer.solver.lineup import Lineup, attacking_evs, pick_lineup
from aigaffer.solver.optimizer import GOALKEEPER, Plan


def fielded_lineup(
    chip: str,
    choice: Plan,
    lineup: Lineup,
    players: dict[int, Player],
    projections: dict[int, PlayerProjection],
    event_id: int,
    executed: Executed | None = None,
) -> Lineup:
    """The eleven actually taken to the deadline.

    Almost always the one already decided — the standing squad's best eleven,
    whoever picked it. A free-hit week is the exception the whole of Task 3
    exists for: the plan fields a temporary fifteen the standing squad is not,
    priced by the solver and surfaced on the path, and it is that team's eleven
    (and armbands) that plays this week. The standing squad reverts and is left
    to ``choice`` and the record; here it is the team on the sheet that changes.

    A free hit the owner has already entered fields the team he entered
    (:func:`entered_free_hit`) — a forced-hold solve has no free-hit squad of
    its own.

    A free hit with no temporary squad behind it — a chip a manager finalized
    that the solver never built a free-hit team for, entered or not — leaves
    the standing eleven standing, because there is no other to field.
    """
    if (
        chip == FREE_HIT
        and executed is not None
        and executed.chip == FREE_HIT
        and executed.freehit_xi
    ):
        return entered_free_hit(executed, players, projections, event_id)
    if chip != FREE_HIT or choice.path is None or not choice.path.week1_freehit_squad:
        return lineup
    positions = {pid: player.element_type for pid, player in players.items()}
    gw_xp = {
        pid: projection.per_gw.get(event_id, 0.0)
        for pid, projection in projections.items()
    }
    attacking = attacking_evs(projections, event_id)
    return pick_lineup(
        choice.path.week1_freehit_squad, positions, gw_xp, attacking
    )


def entered_free_hit(
    executed: Executed,
    players: dict[int, Player],
    projections: dict[int, PlayerProjection],
    event_id: int,
) -> Lineup:
    """The free-hit team the owner entered: his eleven, his armbands.

    Not re-picked. He built this team in the app off a verdict and said so;
    a report that fielded a different eleven over it would be telling him to
    change a chip week he has already played. The four left over are the
    bench, keeper first and then by this week's projection, which is the
    order the app would auto-sub them in.
    """
    xi = list(executed.freehit_xi or [])
    chosen = set(xi)

    def points(pid: int) -> float:
        projection = projections.get(pid)
        return 0.0 if projection is None else projection.per_gw.get(event_id, 0.0)

    def keeper(pid: int) -> bool:
        player = players.get(pid)
        return player is not None and player.element_type == GOALKEEPER

    bench = sorted(
        (pid for pid in executed.freehit_squad or [] if pid not in chosen),
        key=lambda pid: (not keeper(pid), -points(pid), pid),
    )
    return Lineup(xi=xi, captain=executed.captain, vice=executed.vice, bench=bench)
