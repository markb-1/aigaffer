"""A gameweek's points for a team, by the game's own rules.

The automatic substitutions and the armband, as FPL applies them once a week is
over. Two readers: the replay, which plays policies through finished weeks, and
the scorecard (:mod:`aigaffer.scorecard`), which scores the teams a week was not
played with. Pure, and a leaf: no requests, no solver.
"""

from collections import defaultdict

from aigaffer.solver.lineup import XI_RANGES, Lineup

# What a player did in a gameweek: (minutes, points), summed over a double.
Actual = dict[int, tuple[int, int]]


def autosub_points(
    lineup: Lineup, positions: dict[int, int], actual: Actual
) -> int:
    """The gameweek's points for ``lineup``, with the game's automatic
    substitutions and its armband rule, before any hits.

    ``positions`` maps a player to his element type; ``actual`` maps him to
    ``(minutes, points)`` for the gameweek, summed over a double. A player
    with no entry at all — his team blanked — played no minutes.

    The substitutions follow the game's sequential procedure, because the
    order matters: a bench player can come on only for a starter still on the
    pitch, and only if the eleven stays a legal shape.

    1. **The keeper.** If the starting keeper played no minutes and the
       substitute keeper (``bench[0]``) did, he comes on.
    2. **The outfield,** in bench order. Each bench outfielder who played
       takes the place of the first starter, in XI order (by id), who did not
       play and has not already been replaced — provided the swap leaves the
       eleven within the formation bounds. A starter who did not play still
       counts towards the shape until he is replaced, and a replaced one is
       off the pitch for every later check. If no starter can be swapped for
       him, he stays on the bench and the next one is tried.
    3. **The armband.** The captain's points count twice if he played;
       otherwise the vice-captain's do if he played; otherwise nobody's.

    The keeper is never swapped for an outfielder, or an outfielder for him:
    the formation bounds hold exactly one keeper, so the shape check refuses
    it without a special case.
    """

    return points_of(eleven_after_subs(lineup, positions, actual), actual) + armband_points(
        lineup.captain, lineup.vice, actual
    )


def points_of(players: list[int], actual: Actual) -> int:
    """Their points added up, no armband and no substitutions."""
    return sum(actual.get(player, (0, 0))[1] for player in players)


def armband_points(captain: int, vice: int, actual: Actual) -> int:
    """What the armband adds, once: the captain's points if he played, else the
    vice-captain's if he did, else nothing."""
    for wearer in (captain, vice):
        minutes, points = actual.get(wearer, (0, 0))
        if minutes > 0:
            return points
    return 0


def eleven_after_subs(
    lineup: Lineup, positions: dict[int, int], actual: Actual
) -> list[int]:
    """The eleven who count once the automatic substitutions are made, sorted:
    steps 1 and 2 of :func:`autosub_points`, which has the rules."""

    def minutes(player: int) -> int:
        return actual.get(player, (0, 0))[0]

    def legal(eleven: list[int]) -> bool:
        counts = defaultdict(int)
        for player in eleven:
            counts[positions[player]] += 1
        return all(low <= counts[pos] <= high for pos, (low, high) in XI_RANGES.items())

    eleven = sorted(lineup.xi)
    # A starter once replaced is out of the reckoning for the rest of the
    # procedure; the ones still waiting are those who missed and are on.
    waiting = [p for p in eleven if minutes(p) == 0]

    keeper_sub = lineup.bench[0]
    for starter in waiting:
        swapped = [keeper_sub if p == starter else p for p in eleven]
        if minutes(keeper_sub) > 0 and legal(swapped):
            eleven = swapped
            waiting.remove(starter)
            break

    for sub in lineup.bench[1:]:
        if minutes(sub) == 0:
            continue
        for starter in waiting:
            swapped = [sub if p == starter else p for p in eleven]
            if legal(swapped):
                eleven = swapped
                waiting.remove(starter)
                break

    return sorted(eleven)
