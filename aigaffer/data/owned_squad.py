"""The squad a manager owns, which a free-hit week's picks are not.

Every run reads the squad off the current gameweek's picks. Between a free
hit's deadline and the next one, the current gameweek *is* the free-hit week,
and its picks are the chip's one-week team. FPL hands back the squad of the
last gameweek before the chip at the next deadline, bank and all, so that is
the fifteen the coming week is planned from. Planning from the temporary team
is a report that sells players he does not own and buys ones he does.
"""

from collections.abc import Iterable

from aigaffer.chips import CHIP_API_NAMES, FREE_HIT
from aigaffer.data.fpl_api import FplClient
from aigaffer.data.models import Squad


def owned_squad(
    client: FplClient, team_id: int, squad: Squad | None, chips_used: Iterable[dict]
) -> Squad | None:
    """``squad`` — the current gameweek's picks — or, when that gameweek was a
    free hit, the squad that comes back from it.

    The squad that comes back is the picks of the last gameweek before the
    chip that was not a free hit itself: the walk back steps over a second
    free hit, since one from each chip set can be played in consecutive
    weeks. No free hit, no squad, nothing asked: the served squad as it came,
    and no request beyond the ones the caller already made.

    The week was a free hit if either the chip history or the picks
    themselves say so. They are separate requests, and a history that lagged
    the picks would otherwise pass the temporary team off as the owned one.

    What the returned squad keeps from each week:

    - ``picks`` (so ``player_ids``), ``bank`` and ``automatic_subs`` are the
      reverted week's. The subs travel with the picks they were applied to
      (see :class:`~aigaffer.data.models.Squad`); the free-hit week's subs
      were the temporary team's and mean nothing to the owned one.
    - ``event`` stays the free-hit week. It says which gameweek's picks the
      API is serving, and the consumers that care read it that way: the
      ledger (:func:`aigaffer.ledger.observe`) sits a free-hit week out and
      prices the squad from its rows, which still hold the owned fifteen's buy
      prices; :func:`~aigaffer.report.still_to_change.carried_team` has no
      entered team for it. Stamped with the earlier week, the ledger would
      reconcile a gameweek long gone.
    - ``active_chip`` goes with ``event``: the free-hit week's.
    - ``standing`` is the free-hit week's points and rank — the season so
      far, which counts the free hit — with the reverted week's bank and
      value, the money of the squad he actually owns.

    The bank is the pre-chip bank by FPL's rule (a free hit's sales and
    signings are undone whole). On the one live free hit checked, 2026-12-15,
    the free-hit week and the week before served the same bank, so the API
    could not tell the two readings apart there.

    A reverted week the API will not serve raises, rather than falling back to
    the temporary team: that fallback is the bug this exists to fix, and a
    run that fails is tried again on the next tick.
    """
    if squad is None:
        return None
    free_hits = {
        chip.get("event")
        for chip in chips_used
        if chip.get("name") == CHIP_API_NAMES[FREE_HIT]
    }
    if squad.active_chip == CHIP_API_NAMES[FREE_HIT]:
        free_hits.add(squad.event)
    if squad.event not in free_hits:
        return squad
    week = squad.event - 1
    while week in free_hits:
        week -= 1
    reverted = client.picks(team_id, week)
    standing = squad.standing
    if standing is not None:
        money = {"bank": reverted.bank}
        if reverted.standing is not None:
            money["value"] = reverted.standing.value
        standing = standing.model_copy(update=money)
    return Squad(
        picks=reverted.picks,
        bank=reverted.bank,
        event=squad.event,
        standing=standing,
        automatic_subs=reverted.automatic_subs,
        active_chip=squad.active_chip,
    )
