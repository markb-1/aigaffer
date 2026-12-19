import copy

import httpx
import pytest

from aigaffer.data.models import EntryWeek, Fixture, HistoryRow, LiveStats, Player, Team

from aigaffer.data.fpl_api import (
    RETRY_BACKOFF,
    USER_AGENT,
    FplClient,
    default_http_client,
)
from tests.fixtures import (
    BOOTSTRAP_JSON,
    ELEMENT_SUMMARY_JSON,
    ENTRY_JSON,
    FIXTURES_JSON,
    HISTORY_JSON,
    PICKS_JSON,
    TRANSFERS_JSON,
    fake_fpl_transport,
)


def make_client(routes):
    transport = fake_fpl_transport(routes)
    return FplClient(http=httpx.Client(transport=transport))


def test_bootstrap_parses_events():
    c = make_client({"/api/bootstrap-static/": BOOTSTRAP_JSON})
    bs = c.bootstrap()
    assert [e.id for e in bs.events] == [1, 2]
    assert bs.next_event().id == 2
    assert bs.current_event().id == 1
    assert bs.current_event().finished is True
    assert bs.next_event().deadline_time.isoformat() == "2025-08-22T17:30:00+00:00"


def test_bootstrap_parses_teams():
    c = make_client({"/api/bootstrap-static/": BOOTSTRAP_JSON})
    ashford = c.bootstrap().teams[0]
    assert (ashford.id, ashford.name, ashford.short_name) == (1, "Ashford", "ASH")
    assert ashford.strength_attack_home == 1300
    assert ashford.strength_attack_away == 1250
    assert ashford.strength_defence_home == 1280
    assert ashford.strength_defence_away == 1240


def test_bootstrap_parses_players():
    c = make_client({"/api/bootstrap-static/": BOOTSTRAP_JSON})
    players = {p.id: p for p in c.bootstrap().elements}
    assert len(players) == 8
    assert {p.element_type for p in players.values()} == {1, 2, 3, 4}

    keeper = players[1]
    assert keeper.web_name == "Alvez"
    assert keeper.team == 1
    assert keeper.now_cost == 55
    assert keeper.status == "a"
    assert keeper.chance_of_playing_next_round is None
    assert (keeper.minutes, keeper.starts, keeper.total_points) == (900, 10, 45)
    assert (keeper.bonus, keeper.saves) == (5, 30)

    mid = players[5]
    assert mid.expected_goals == pytest.approx(5.81)
    assert mid.expected_assists == pytest.approx(4.22)
    assert mid.defensive_contribution == pytest.approx(8.0)

    doubtful = players[4]
    assert doubtful.status == "d"
    assert doubtful.chance_of_playing_next_round == 75


def test_bootstrap_ignores_unknown_keys():
    payload = copy.deepcopy(BOOTSTRAP_JSON)
    payload["brand_new_top_level_key"] = {"anything": 1}
    payload["elements"][0]["brand_new_element_key"] = "ignore me"
    c = make_client({"/api/bootstrap-static/": payload})
    assert c.bootstrap().elements[0].web_name == "Alvez"


def test_decimal_stats_sent_as_strings_are_coerced():
    # FPL serves the expected-goals family as strings, which is how the
    # fixtures carry them; the rest are numbers today but must not be relied
    # on to stay that way. Either arrives as a float on the model.
    payload = copy.deepcopy(BOOTSTRAP_JSON)
    element = next(e for e in payload["elements"] if e["id"] == 5)
    assert isinstance(element["expected_goals"], str)
    element["expected_assists"] = 4.22  # a number where a string was
    element["defensive_contribution"] = "8"  # and a string where a number was
    c = make_client({"/api/bootstrap-static/": payload})
    mid = next(p for p in c.bootstrap().elements if p.id == 5)
    assert mid.expected_goals == pytest.approx(5.81)
    assert mid.expected_assists == pytest.approx(4.22)
    assert mid.defensive_contribution == pytest.approx(8.0)


def test_missing_optional_stats_default_to_zero():
    payload = copy.deepcopy(BOOTSTRAP_JSON)
    element = next(e for e in payload["elements"] if e["id"] == 1)
    for key in ("expected_goals", "expected_assists", "defensive_contribution"):
        del element[key]
    c = make_client({"/api/bootstrap-static/": payload})
    keeper = next(p for p in c.bootstrap().elements if p.id == 1)
    assert keeper.expected_goals == 0.0
    assert keeper.expected_assists == 0.0
    assert keeper.defensive_contribution == 0.0


def test_event_helpers_return_none_when_unflagged():
    payload = copy.deepcopy(BOOTSTRAP_JSON)
    for event in payload["events"]:
        event["is_next"] = False
        event["is_current"] = False
    c = make_client({"/api/bootstrap-static/": payload})
    bs = c.bootstrap()
    assert bs.next_event() is None
    assert bs.current_event() is None


def test_fixtures_parses_including_unscheduled():
    c = make_client({"/api/fixtures/": FIXTURES_JSON})
    fixtures = c.fixtures()
    assert [(f.id, f.event, f.team_h, f.team_a) for f in fixtures] == [
        (1, 1, 1, 3),
        (2, 2, 1, 2),
        (3, 2, 2, 3),
        (4, None, 3, 1),
    ]


def test_fixtures_carry_whether_the_match_has_been_played():
    # Both flags, because the API sets them hours apart: ``finished_provisional``
    # goes up at full time and ``finished`` only once the round's data is
    # checked. Fixture 1 is the played one in this universe.
    c = make_client({"/api/fixtures/": FIXTURES_JSON})
    fixtures = {f.id: f for f in c.fixtures()}
    assert fixtures[1].finished is True
    assert fixtures[1].played is True
    assert fixtures[2].finished is False
    assert fixtures[2].played is False


def test_a_fixture_finished_only_provisionally_counts_as_played():
    # The live shape on 2026-08-22: a match kicked off the previous evening,
    # ninety minutes on the clock and its minutes already in element-summary,
    # still ``finished: false`` seventeen hours later.
    c = make_client(
        {
            "/api/fixtures/": [
                {
                    "id": 1,
                    "event": 1,
                    "team_h": 1,
                    "team_a": 3,
                    "finished": False,
                    "finished_provisional": True,
                    "started": True,
                    "minutes": 90,
                }
            ]
        }
    )
    assert c.fixtures()[0].played is True


def test_a_fixture_payload_with_neither_flag_has_not_been_played():
    # Both default to False: an older payload, or a field the API renames, must
    # never read as a match that has happened.
    c = make_client({"/api/fixtures/": [{"id": 1, "event": 1, "team_h": 1, "team_a": 3}]})
    assert c.fixtures()[0].played is False


def test_picks_maps_bank():
    c = make_client({"/api/entry/99/event/1/picks/": PICKS_JSON})
    squad = c.picks(99, 1)
    assert squad.bank == PICKS_JSON["entry_history"]["bank"]
    assert squad.event == 1
    assert len(squad.player_ids) == len(PICKS_JSON["picks"])
    assert squad.player_ids == [1, 3, 4, 5, 6, 7, 2, 8]


def test_picks_carries_the_standing():
    # The standing rides the same entry_history block the bank is read from:
    # the season's points, the overall rank they buy, and the squad's value.
    c = make_client({"/api/entry/99/event/1/picks/": PICKS_JSON})
    standing = c.picks(99, 1).standing
    assert standing is not None
    assert standing.total_points == 57
    assert standing.overall_rank == 1234567
    assert standing.value == 1004
    assert standing.bank == 13


def test_a_gameweek_not_yet_ranked_still_has_a_standing():
    # Between a deadline and the first kick-off the API has points to show
    # but no rank to put them at, and the run must not fall over on a line.
    unranked = {**PICKS_JSON, "entry_history": {
        **PICKS_JSON["entry_history"], "overall_rank": None, "total_points": None,
    }}
    c = make_client({"/api/entry/99/event/1/picks/": unranked})
    standing = c.picks(99, 1).standing
    assert standing is not None
    assert standing.overall_rank is None
    assert standing.total_points is None
    assert standing.bank == 13


def test_picks_parses_captaincy():
    c = make_client({"/api/entry/99/event/1/picks/": PICKS_JSON})
    picks = {p.element: p for p in c.picks(99, 1).picks}
    assert picks[5].is_captain is True
    assert picks[5].is_vice_captain is False
    assert picks[5].position == 4
    assert picks[7].is_vice_captain is True
    assert picks[1].is_captain is False


def test_picks_keep_the_automatic_subs_as_in_out_pairs():
    # The served picks of a played gameweek are post-auto-sub; the pairs are
    # what lets the entered team be rebuilt. Same response, no new request.
    subbed = {**PICKS_JSON, "automatic_subs": [
        {"entry": 99, "element_in": 8, "element_out": 4, "event": 1},
    ]}
    c = make_client({"/api/entry/99/event/1/picks/": subbed})
    assert c.picks(99, 1).automatic_subs == [(8, 4)]


def test_picks_without_automatic_subs_have_none():
    bare = {key: value for key, value in PICKS_JSON.items() if key != "automatic_subs"}
    c = make_client({"/api/entry/99/event/1/picks/": bare})
    assert c.picks(99, 1).automatic_subs == []
    assert make_client({"/api/entry/99/event/1/picks/": PICKS_JSON}).picks(
        99, 1
    ).automatic_subs == []


def test_transfers_returns_raw_dicts():
    c = make_client({"/api/entry/99/transfers/": TRANSFERS_JSON})
    transfers = c.transfers(99)
    assert transfers == TRANSFERS_JSON
    assert transfers[0]["event"] == 1


def test_chips_used_reads_chips_key():
    c = make_client({"/api/entry/99/history/": HISTORY_JSON})
    chips = c.chips_used(99)
    assert [(chip["name"], chip["event"]) for chip in chips] == [("wildcard", 1)]


def test_chips_used_when_none_played():
    payload = copy.deepcopy(HISTORY_JSON)
    del payload["chips"]
    c = make_client({"/api/entry/99/history/": payload})
    assert c.chips_used(99) == []


def test_entry_summary_reads_points_world_rank_and_the_country_league():
    # The country league is found by the region's name among the system
    # leagues: "Overall" and "Liverpool" are system leagues too, and a
    # private league that happens to be called "Ireland" (type "x") must not
    # pass for it. Ireland's entry_rank in ENTRY_JSON is 9,446; the private
    # lookalike says 2.
    c = make_client({"/api/entry/99/": ENTRY_JSON})
    summary = c.entry_summary(99)
    assert (summary.total_points, summary.overall_rank) == (57, 1_000_000)
    assert (summary.region, summary.region_rank) == ("Ireland", 9_446)


def test_entry_summary_for_another_country_follows_the_region_name():
    payload = copy.deepcopy(ENTRY_JSON)
    payload["player_region_name"] = "Liverpool"  # any system league's name
    c = make_client({"/api/entry/99/": payload})
    assert c.entry_summary(99).region_rank == 55_000


def test_entry_summary_copes_with_nulls_and_no_matching_league():
    # A new entry: nothing played, no rank, no region, no leagues block.
    bare = {"summary_overall_points": None,
            "summary_overall_rank": None, "player_region_name": None}
    summary = make_client({"/api/entry/99/": bare}).entry_summary(99)
    assert summary.model_dump() == {
        "total_points": None, "overall_rank": None,
        "region": None, "region_rank": None,
    }
    # A region whose league the list does not hold: rank is None, the rest stands.
    odd = copy.deepcopy(ENTRY_JSON)
    odd["player_region_name"] = "Atlantis"
    summary = make_client({"/api/entry/99/": odd}).entry_summary(99)
    assert (summary.total_points, summary.region, summary.region_rank) == (57, "Atlantis", None)


def test_element_history_parses():
    c = make_client({"/api/element-summary/5/": ELEMENT_SUMMARY_JSON})
    history = c.element_history(5)
    assert len(history) == 1
    assert (history[0].round, history[0].minutes, history[0].total_points) == (1, 90, 12)
    # The fixture the row belongs to, which is what the fetch's filter reads.
    assert history[0].fixture == 1


def test_a_history_row_with_no_fixture_id_parses_as_zero():
    payload = copy.deepcopy(ELEMENT_SUMMARY_JSON)
    del payload["history"][0]["fixture"]
    c = make_client({"/api/element-summary/5/": payload})
    assert c.element_history(5)[0].fixture == 0


def test_a_history_row_carries_the_price_when_the_payload_has_one():
    # ``value`` is the player's price that gameweek in tenths: 55 is 5.5m.
    payload = copy.deepcopy(ELEMENT_SUMMARY_JSON)
    payload["history"][0]["value"] = 55
    c = make_client({"/api/element-summary/5/": payload})
    assert c.element_history(5)[0].value == 55


def test_a_history_row_without_a_price_parses_as_none():
    payload = copy.deepcopy(ELEMENT_SUMMARY_JSON)
    payload["history"][0].pop("value", None)
    c = make_client({"/api/element-summary/5/": payload})
    assert c.element_history(5)[0].value is None


def test_classic_league_requests_the_page_and_keeps_entry_and_rank():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.url.query.decode()))
        return httpx.Response(
            200,
            json={
                "standings": {
                    "results": [
                        {"entry": 11, "rank": 101, "player_name": "A", "total": 9},
                        {"entry": 12, "rank": 102, "player_name": "B", "total": 8},
                    ]
                }
            },
        )

    c = FplClient(http=httpx.Client(transport=httpx.MockTransport(handler)))
    rows = c.classic_league(314, 3)
    assert seen == [("/api/leagues-classic/314/standings/", "page_standings=3")]
    assert rows == [{"entry": 11, "rank": 101}, {"entry": 12, "rank": 102}]


def test_classic_league_with_no_standings_is_an_empty_page():
    c = FplClient(
        http=httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))
        )
    )
    assert c.classic_league(314, 99) == []


def test_element_summary_returns_this_season_and_the_ones_before_it():
    # One request, both halves of it: the season so far and the seasons behind
    # it. The pipeline needs both and the API serves them together.
    c = make_client({"/api/element-summary/5/": ELEMENT_SUMMARY_JSON})

    history, past = c.element_summary(5)

    assert [(h.round, h.minutes) for h in history] == [(1, 90)]
    assert [(s.season_name, s.minutes) for s in past] == [("2024/25", 3230)]


def test_element_summary_parses_a_full_past_season_row():
    # The live shape, checked against element-summary on 2026-08-22: five past
    # seasons, oldest first, each a full season's totals. Only two fields are
    # declared; the rest must be ignored rather than break the parse.
    live = {
        "fixtures": [],
        "history": [],
        "history_past": [
            {
                "season_name": "2025/26",
                "element_code": 154561,
                "start_cost": 55,
                "end_cost": 62,
                "total_points": 162,
                "minutes": 3330,
                "goals_scored": 0,
                "assists": 0,
                "clean_sheets": 19,
                "goals_conceded": 26,
                "saves": 60,
                "bonus": 11,
                "bps": 633,
                "influence": "541.6",
                "creativity": "33.5",
                "threat": "0.0",
                "ict_index": "57.5",
                "starts": 37,
                "expected_goals": "0.00",
                "expected_goals_conceded": "27.56",
            }
        ],
    }
    c = make_client({"/api/element-summary/1/": live})

    _, past = c.element_summary(1)

    assert len(past) == 1
    assert past[0].season_name == "2025/26"
    assert past[0].minutes == 3330


def test_element_summary_of_a_player_with_no_past_seasons():
    c = make_client({"/api/element-summary/5/": {"history": [], "fixtures": []}})
    assert c.element_summary(5) == ([], [])


def test_element_history_is_the_first_half_of_the_summary():
    # The backtest asks for the history alone; it must be the same list, off
    # the same one request.
    c = make_client({"/api/element-summary/5/": ELEMENT_SUMMARY_JSON})
    assert c.element_history(5) == c.element_summary(5)[0]


def test_requests_hit_the_real_fpl_base_url():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json=BOOTSTRAP_JSON)

    c = FplClient(http=httpx.Client(transport=httpx.MockTransport(handler)))
    c.bootstrap()
    assert seen == ["https://fantasy.premierleague.com/api/bootstrap-static/"]


def test_http_error_raises():
    c = make_client({})
    with pytest.raises(httpx.HTTPStatusError):
        c.bootstrap()


def test_http_error_raises_for_picks():
    c = make_client({})
    with pytest.raises(httpx.HTTPStatusError):
        c.picks(99, 1)


# --- politeness and patience -----------------------------------------------


def test_the_default_client_says_who_is_calling():
    # The FPL API is public, unauthenticated and someone else's; a scheduled
    # bot hitting it should at least be identifiable.
    assert default_http_client().headers["User-Agent"] == USER_AGENT


def test_a_client_built_without_one_gets_the_default():
    assert FplClient()._http.headers["User-Agent"] == USER_AGENT


def flaky_client(statuses: list[int]) -> tuple[FplClient, list, list[float]]:
    """A client whose responses follow ``statuses``, then 200 forever.

    Returns it with the list of requests it made and the sleeps it took, so a
    test can pin how many tries it had and how long it waited between them.
    """
    codes = list(statuses)
    seen: list[httpx.Request] = []
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        code = codes.pop(0) if codes else 200
        return httpx.Response(code, json=BOOTSTRAP_JSON)

    client = FplClient(
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=slept.append,
    )
    return client, seen, slept


def test_a_rate_limit_is_retried_after_a_wait():
    client, seen, slept = flaky_client([429])

    assert client.bootstrap().next_event().id == 2
    assert len(seen) == 2
    assert slept == [RETRY_BACKOFF[0]]


def test_server_errors_are_retried_with_a_growing_backoff():
    client, seen, slept = flaky_client([503, 500])

    assert client.bootstrap().next_event().id == 2
    assert len(seen) == 3
    assert slept == list(RETRY_BACKOFF)


def test_retries_are_bounded_and_the_last_failure_raises():
    client, seen, slept = flaky_client([429, 429, 429, 429])

    with pytest.raises(httpx.HTTPStatusError):
        client.bootstrap()
    assert len(seen) == len(RETRY_BACKOFF) + 1
    assert slept == list(RETRY_BACKOFF)


def test_a_404_is_an_answer_and_is_not_retried():
    # The picks endpoint 404s for a gameweek a manager did not play, and the
    # orchestrator reads that as "no squad". Retrying it wastes six seconds
    # to arrive at the same place.
    client, seen, slept = flaky_client([404])

    with pytest.raises(httpx.HTTPStatusError):
        client.bootstrap()
    assert len(seen) == 1
    assert slept == []


def broken_client(errors: list[Exception]) -> tuple[FplClient, list, list[float]]:
    """A client whose requests raise ``errors`` in turn, then answer 200."""
    pending = list(errors)
    seen: list[httpx.Request] = []
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if pending:
            raise pending.pop(0)
        return httpx.Response(200, json=BOOTSTRAP_JSON)

    client = FplClient(
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=slept.append,
    )
    return client, seen, slept


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slow")],
)
def test_a_request_that_never_got_an_answer_is_tried_again(error):
    # A dropped connection or a timeout is the API having a bad minute, as a
    # 503 is: the second try usually gets the answer.
    client, seen, slept = broken_client([error])

    assert client.bootstrap().next_event().id == 2
    assert len(seen) == 2
    assert slept == [RETRY_BACKOFF[0]]


def test_a_connection_that_keeps_failing_raises_after_the_same_bounded_tries():
    client, seen, slept = broken_client([httpx.ConnectError("refused")] * 4)

    with pytest.raises(httpx.ConnectError):
        client.bootstrap()
    assert len(seen) == len(RETRY_BACKOFF) + 1
    assert slept == list(RETRY_BACKOFF)


def test_a_200_costs_one_request_and_no_wait():
    client, seen, slept = flaky_client([])

    client.bootstrap()
    assert len(seen) == 1
    assert slept == []


def test_a_player_carries_his_permanent_codes():
    # `code` survives across seasons where `id` does not; it is the key the
    # prior-season file joins on. Zero defaults keep hand-built players
    # honest: no code means no last season, which is true of an invention.
    payload = {
        "id": 1, "web_name": "A", "team": 1, "element_type": 4,
        "now_cost": 55, "status": "a", "minutes": 90, "starts": 1,
        "total_points": 2, "bonus": 0, "saves": 0,
        "code": 223094, "team_code": 43,
    }
    player = Player.model_validate(payload)
    assert (player.code, player.team_code) == (223094, 43)
    payload.pop("code")
    payload.pop("team_code")
    bare = Player.model_validate(payload)
    assert (bare.code, bare.team_code) == (0, 0)


def test_a_fixture_carries_its_result_and_a_team_its_code():
    # The strength fit reads finished fixtures as results and joins the
    # vendored seasons on the club code that never resets. Defaults keep
    # old payloads honest: no score fields is a match nobody played.
    fixture = Fixture.model_validate({
        "id": 1, "event": 1, "team_h": 2, "team_a": 3,
        "finished": True, "kickoff_time": "2026-08-15T14:00:00Z",
        "team_h_score": 2, "team_a_score": 0,
    })
    assert (fixture.team_h_score, fixture.team_a_score) == (2, 0)
    assert fixture.kickoff_time == "2026-08-15T14:00:00Z"
    bare = Fixture.model_validate({"id": 2, "event": None, "team_h": 1, "team_a": 2})
    assert bare.team_h_score is None and bare.kickoff_time is None

    team = Team.model_validate({
        "id": 1, "name": "Arsenal", "short_name": "ARS", "code": 3,
        "strength_attack_home": 1, "strength_attack_away": 1,
        "strength_defence_home": 1, "strength_defence_away": 1,
        "strength_overall_home": 1, "strength_overall_away": 1,
    })
    assert team.code == 3


def test_a_player_carries_the_markets_pulse():
    # Net event transfers and last night's price move: the raw signal the
    # briefing's price watch reads. Zero defaults keep old payloads quiet.
    payload = {
        "id": 1, "web_name": "A", "team": 1, "element_type": 4,
        "now_cost": 55, "status": "a", "minutes": 90, "starts": 1,
        "total_points": 2, "bonus": 0, "saves": 0,
        "transfers_in_event": 812_341, "transfers_out_event": 12_003,
        "cost_change_event": 1,
    }
    player = Player.model_validate(payload)
    assert player.transfers_in_event == 812_341
    assert player.transfers_out_event == 12_003
    assert player.cost_change_event == 1
    for field in ("transfers_in_event", "transfers_out_event", "cost_change_event"):
        payload.pop(field)
    bare = Player.model_validate(payload)
    assert (bare.transfers_in_event, bare.transfers_out_event, bare.cost_change_event) == (0, 0, 0)


LIVE_JSON = {
    "elements": [
        {"id": 1, "stats": {"minutes": 90, "total_points": 6}, "explain": []},
        {"id": 5, "stats": {"minutes": 0, "total_points": 0}, "explain": []},
    ]
}


def test_an_event_reads_the_reviews_fields_and_defaults_without_them():
    payload = copy.deepcopy(BOOTSTRAP_JSON)
    payload["events"][0].update(data_checked=True, highest_score=121)
    events = make_client({"/api/bootstrap-static/": payload}).bootstrap().events
    assert (events[0].data_checked, events[0].average_entry_score, events[0].highest_score) == (True, 57, 121)
    # GW2 carries neither key: an event built without them is as it was.
    assert (events[1].data_checked, events[1].highest_score) == (False, None)


def test_live_maps_each_player_to_his_minutes_and_points():
    live = make_client({"/api/event/1/live/": LIVE_JSON}).live(1)
    assert live == {1: LiveStats(minutes=90, total_points=6), 5: LiveStats(minutes=0, total_points=0)}


def test_entry_week_keeps_what_picks_drops():
    payload = copy.deepcopy(PICKS_JSON)
    payload["active_chip"] = "3xc"
    payload["automatic_subs"] = [{"entry": 42, "element_in": 2, "element_out": 6, "event": 1}]
    payload["entry_history"]["points_on_bench"] = 9
    payload["entry_history"]["event_transfers_cost"] = 4
    week = make_client({"/api/entry/42/event/1/picks/": payload}).entry_week(42, 1)
    assert isinstance(week, EntryWeek)
    assert week.active_chip == "3xc"
    assert week.automatic_subs == [(2, 6)]
    assert (week.points, week.event_transfers_cost, week.points_on_bench, week.overall_rank) == (57, 4, 9, 1234567)
    captain = next(p for p in week.picks if p.is_captain)
    assert (captain.element, captain.multiplier) == (5, 2)


def test_entry_week_reads_a_null_cost_and_bench_as_zero():
    payload = copy.deepcopy(PICKS_JSON)
    payload["entry_history"]["event_transfers_cost"] = None
    week = make_client({"/api/entry/42/event/1/picks/": payload}).entry_week(42, 1)
    assert (week.event_transfers_cost, week.points_on_bench) == (0, 0)


def test_season_history_reads_the_current_rows():
    payload = {"current": [{"event": 1, "points": 57, "total_points": 57, "rank": 9, "overall_rank": 1_000_000},
                           {"event": 2, "points": 40, "total_points": 97, "rank": 9, "overall_rank": None}],
               "past": [], "chips": []}
    rows = make_client({"/api/entry/42/history/": payload}).season_history(42)
    assert rows == [HistoryRow(event=1, points=57, overall_rank=1_000_000), HistoryRow(event=2, points=40, overall_rank=None)]
