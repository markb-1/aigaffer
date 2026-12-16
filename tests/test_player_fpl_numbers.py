"""FPL's own forecast and ownership: read when usable, None when not, and
never a reason for the bootstrap not to load."""

import pytest

from aigaffer.data.models import Player

BASE = {
    "id": 1, "web_name": "A", "team": 1, "element_type": 3, "now_cost": 50, "status": "a",
    "minutes": 0, "starts": 0, "total_points": 0, "bonus": 0, "saves": 0,
}


def test_the_api_strings_are_read_as_numbers():
    player = Player(**BASE, ep_next="4.5", selected_by_percent="12.3")
    assert (player.ep_next, player.selected_by_percent) == (4.5, 12.3)


def test_a_payload_without_them_has_none():
    player = Player(**BASE)
    assert (player.ep_next, player.selected_by_percent) == (None, None)


@pytest.mark.parametrize(
    "value",
    [None, "", "n/a", "nan", float("nan"), "inf", "1e999", 10**400, [4.5], {"v": 1}, True],
    ids=["null", "blank", "text", "nan-text", "nan", "inf", "overflow-text", "huge-int",
         "list", "dict", "bool"],
)
def test_an_unusable_value_is_none_and_the_player_still_loads(value):
    player = Player(**BASE, ep_next=value, selected_by_percent=value)
    assert (player.ep_next, player.selected_by_percent) == (None, None)
