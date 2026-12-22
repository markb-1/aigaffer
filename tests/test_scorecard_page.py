"""The scorecard's page: what it says of a book of weeks, and what it draws."""

import re
from xml.etree import ElementTree

import pytest

from aigaffer import scorecard as sc
from aigaffer import scorecard_page as page
from aigaffer.scorecard_page import END, START, block, charts, full_page, publish


def scored(points=5, *, gw=None, missing=None, **changes) -> dict:
    """A week: the team ``points`` ahead of an average of 50, nothing else in it."""
    diff = {"points": points, **changes.pop("diff", {})}
    base = {
        "net": 50 + points, "average": 50, "advised": None, "differs": [], "moves": 0,
        "chip": None, "eleven": None, "pool": None, "calls": None, "diff": diff,
        "missing": missing or {m: "no_lineup" for m in sc.MEASURES if m not in diff},
    }
    return {**base, **changes}


def book(*weeks, first=1) -> dict:
    return {"v": 1, "weeks": {str(first + i): w for i, w in enumerate(weeks)}}


def ups(measure, values, **rest):
    return [scored(5 * (-1) ** i, diff={measure: v}, **rest) for i, v in enumerate(values)]


CLEAR = [5.0, 6.0] * 4


# --- the three lines that open it -------------------------------------------


def opening(text: str) -> str:
    return text.split("\n## ")[0]


def test_it_opens_with_how_the_team_is_doing():
    text = opening(full_page(book(scored(10), scored(-4))))
    assert "After GW2, the team is **6 points ahead** of the average manager (106 to 100)" in text
    behind = opening(full_page(book(scored(-7))))
    assert "the team is **7 points behind** the average manager" in behind
    assert "**level with** the average manager" in opening(full_page(book(scored(0))))
    assert "**1 point ahead**" in opening(full_page(book(scored(1))))


def test_nothing_proven_is_said_in_so_many_words():
    for text in (full_page(book(*ups("transfers", [1, -1] * 5))), block(book(scored()), "state")):
        assert "None of the bot's decisions is proven good or bad yet" in text


def test_what_is_proven_is_named_with_its_number():
    text = opening(full_page(book(*ups("transfers", CLEAR))))
    assert "Proven so far" in text and "None of" not in text
    assert "its transfers beat making none, by 5.5 points a week" in text
    worse = opening(full_page(book(*ups("gaffer_planner", [-v for v in CLEAR]))))
    assert "the gaffer's changes did worse than the planner left alone, by 5.5 points a week" in worse


def test_a_proven_lead_over_the_average_is_not_put_down_to_the_decisions():
    text = opening(full_page(book(*[scored(v) for v in CLEAR])))
    assert "The team's lead over the average manager looks like more than luck" in text
    assert "None of the bot's decisions is proven good or bad yet" in text
    behind = opening(full_page(book(*[scored(-v) for v in CLEAR])))
    assert "The team's gap to the average manager looks like more than bad luck" in behind


def test_a_decision_a_week_short_of_judging_can_be_the_one_to_watch():
    text = opening(full_page(book(*ups("transfers", [6, -2, 3, 5, -4, 4, 3]))))
    watch = text.split("What to watch")[1]
    assert "Transfers against making none" in watch and "needs at least 8 weeks" in watch


def test_what_to_watch_is_the_decision_nearest_an_answer():
    weeks = [scored(diff={"transfers": a, "captain_planner": b})
             for a, b in zip([6, -2, 3, 5, -4, 4, 3, 1], [5, -5] * 4, strict=True)]
    text = opening(full_page(book(*weeks)))
    assert "What to watch" in text
    assert "transfers against making none" in text.split("What to watch")[1].lower()


# --- the table of decisions -------------------------------------------------


def row(text: str, name: str) -> str:
    return next(line for line in text.splitlines() if line.startswith("|") and name in line)


def test_every_decision_has_its_total_its_range_and_the_weeks_that_differed():
    text = full_page(book(*ups("captain_planner", [0, 0, 4, 0, -1, 0, 0, 0, 0, 2])))
    found = row(text, "the planner's captain")
    assert "+5" in found and "3 of 10" in found and "Not proven either way" in found
    assert re.search(r"\+0\.5 \(−1\.0 to \+2\.0\)", found)


def test_a_decision_with_no_weeks_says_so():
    assert "no weeks yet" in row(full_page(book(scored())), "the planner's captain")


@pytest.mark.parametrize(
    ("values", "words"),
    [([5.0, 6.0], "Too early"), (CLEAR, "Yes, better"), ([-v for v in CLEAR], "Yes, worse"),
     ([0, 2.2, 0, 2.2, 0, 2.2, 0.2, 2], "Leaning better")],
)
def test_each_verdict_has_plain_words(values, words):
    assert words in row(full_page(book(*ups("transfers", values))), "making none")


def test_the_range_and_the_chance_of_a_false_flag_are_explained():
    text = full_page(book(scored()))
    assert "if it includes zero, this could be luck" in text
    assert "GW24" in text and "31%" in text and "39%" in text and "99%" in text


def test_the_transfers_row_states_both_of_its_biases():
    weeks = [scored(diff={"transfers": v}, moves=m) for v, m in ((3, 1), (0, 0), (2, 1))]
    text = full_page(book(*weeks))
    assert "2 of the 3 weeks had a transfer" in text
    assert "undersells" in text and "free transfer" in text


# --- the team and the advice ------------------------------------------------


def test_the_advised_teams_score_stands_beside_the_fielded_one():
    weeks = [scored(5), scored(4, advised=60), scored(6, advised=56, differs=["eleven"])]
    text = full_page(book(*weeks))
    # From GW2: fielded 54 + 56 = 110, advised 116, average 100.
    assert "Since GW2" in text and "110" in text and "116" in text and "6 more" in text
    assert "- A different eleven: GW3" in text


def test_the_differences_are_grouped_by_kind():
    weeks = [scored(differs=d) for d in (["squad"], ["bench", "captain"], [], ["captain"])]
    text = full_page(book(*weeks))
    assert "- Different players: GW1\n- A different captain: GW2 and GW4\n- The bench in another order: GW2" in text


def test_no_table_is_too_wide_for_the_page():
    for line in full_page(everything()).splitlines():
        assert line.count("|") <= 9, line


def test_weeks_that_cannot_be_compared_with_the_advice_are_not_called_the_same():
    text = full_page(book(scored(differs=None), scored(advised=55)))
    assert "GW1" in text.split("as advised")[1]


# --- chips, projections, minutes --------------------------------------------


def test_chips_have_a_gain_or_the_reason_for_none():
    weeks = [scored(chip={"name": "bench_boost", "gain": 5}), scored(chip={"name": "wildcard", "gain": None}),
             scored(chip={"name": "free_hit", "gain": -18})]
    text = full_page(book(*weeks))
    assert "+5" in row(text, "Bench Boost") and "GW1" in row(text, "Bench Boost")
    assert "one week can't judge it" in row(text, "Wildcard")
    assert "−18" in row(text, "Free Hit")
    assert "Bench Boost" not in full_page(book(scored())), "no chips, no table"


def eleven(projected, got, subs):
    return scored(diff={"eleven": got - projected}, eleven={"projected": projected, "scored": got, "subs": subs},
                  pool={"n": 400, "bias": 0.1, "order": 0.56, "order_played": 0.25, "fpl": None})


def test_projections_are_judged_as_picked_with_the_subs_beside():
    text = full_page(book(*[eleven(52.0, 45, 47), eleven(50.0, 44, 46)]))
    detail = text.split("## More detail")[1]
    assert "102" in detail and "89" in detail and "93" in detail
    assert "0.56" in detail and "0.25" in detail
    assert "0.56" not in text.split("## More detail")[0]


def calls(n=5, miss=70, ninety=75, model_n=0, model=0, own=0):
    return {"n": n, "miss": miss, "ninety": ninety, "model_n": model_n, "model": model, "own": own}


def test_minutes_calls_stand_beside_calling_everyone_at_ninety():
    detail = full_page(book(scored(calls=calls(5, 70, 60)), scored(calls=calls(5, 80, 90)))).split("## More detail")[1]
    section = detail.split("### Minutes calls")[1].split("###")[0]
    assert "Over 10 calls, the gaffer was out by 15.0 minutes on average" in section
    assert "90 every time would have been out by 15.0" in section
    assert "|" not in section and "Nearer" not in section


def half(n=0, own=0.0, model=0.0, own_sq=0.0, model_sq=0.0):
    return {"n": n, "own": own, "model": model, "own_sq": own_sq, "model_sq": model_sq}


def minutes_section(*weeks, first=1):
    return full_page(book(*weeks, first=first)).split("### Minutes calls")[1].split("\n### ")[0]


def split_week(moved, agreed):
    n = moved["n"] + agreed["n"]
    both = {key: moved[key] + agreed[key] for key in ("own", "model")}
    return scored(calls={**calls(n, both["own"], 10 * n, n, both["model"], both["own"]),
                         "split": {"moved": moved, "agreed": agreed}})


def test_calls_that_changed_the_models_number_stand_apart_from_those_that_agreed():
    section = minutes_section(
        scored(calls=calls(5, 70, 75)),
        split_week(half(1, 80, 36, 6400, 1296), half(2, 10, 12, 100, 144)),
        split_week(half(1, 0, 48, 0, 2304), half(0)),
        first=15,
    )
    # Moved: 80 and 0 against 36 and 48. The squares' means: 3200 and 1800.
    assert row(section, "Changed it by 5 minutes or more").count("|") == 7
    cells = [c.strip() for c in row(section, "Changed it by 5 minutes or more").split("|")[2:-1]]
    assert cells == ["2", "40.0", "42.0", "56.6", "42.4"]
    cells = [c.strip() for c in row(section, "Left it about the same").split("|")[2:-1]]
    assert cells == ["2", "5.0", "6.0", "7.1", "8.5"]
    cells = [c.strip() for c in row(section, "All of them").split("|")[2:-1]]
    assert cells == ["4", "22.5", "24.0", "40.3", "30.6"]
    assert "GW16" in section and "too early" in section.lower() and str(sc.MIN_WEEKS) in section


def test_the_page_claims_no_more_than_its_table_and_its_weeks_show():
    text = full_page(book(split_week(half(1, 10, 20, 100, 400), half(0)), first=16))
    assert "Some calls only agree" in text
    assert "is scored once" not in text and "scores are set once" in text


def test_a_week_whose_calls_could_not_be_split_is_drawn_without_them():
    section = minutes_section(scored(calls={**calls(4, 114, 13, 4, 82, 114), "split": None}), first=16)
    assert "|" not in section and "5 minutes or more" not in section


def test_a_kind_of_call_nobody_has_made_has_no_average():
    section = minutes_section(split_week(half(1, 10, 20, 100, 400), half(0)), first=16)
    cells = [c.strip() for c in row(section, "Left it about the same").split("|")[2:-1]]
    assert cells == ["0", "–", "–", "–", "–"]


def test_enough_weeks_are_not_called_early_and_still_get_no_verdict():
    weeks = [split_week(half(1, 10, 20, 100, 400), half(0)) for _ in range(sc.MIN_WEEKS)]
    section = minutes_section(*weeks, first=16)
    assert "too early" not in section.lower() and "no verdict" in section


def test_a_week_scored_before_the_split_was_kept_draws_the_page_it_always_did():
    section = minutes_section(scored(calls=calls(4, 114, 13, 4, 82, 114)), first=16)
    assert "On the 4 calls where the model's own minutes were saved" in section
    assert "|" not in section and "5 minutes or more" not in section


def test_proven_minutes_calls_give_no_second_figure_to_square():
    weeks = [scored(5 * (-1) ** i, diff={"minutes_ninety": v}, calls=calls()) for i, v in enumerate(CLEAR)]
    text = opening(full_page(book(*weeks)))
    assert "minutes calls are nearer than saying 90 for everyone." in text


def test_the_column_counts_weeks_the_score_differed():
    for text in (full_page(book(scored())), block(book(scored()), "state")):
        assert "Weeks the score differed" in text and "Weeks that differed" not in text


def test_weeks_are_listed_with_the_reason_for_each_gap():
    text = full_page(book(scored(missing={"transfers": "free_hit_week"}), scored()))
    assert sc.REASONS["free_hit_week"] in text


def test_a_run_of_weeks_is_named_by_its_ends():
    text = full_page(book(*[scored(missing={"transfers": "no_projection"}) for _ in range(5)]))
    assert "GW1 to GW5 (the projections weren't saved)" in text


def test_a_week_not_scored_yet_is_owned_up_to():
    weeks = book(scored(), scored())
    weeks["weeks"]["5"] = scored()
    for text in (full_page(weeks), block(weeks, "state")):
        assert "GW3 and GW4" in text and "not scored yet" in text
    assert "not scored yet" not in full_page(book(scored(), scored()))


def test_weeks_before_the_team_was_entered_are_not_points():
    weeks = book({"diff": {}, "missing": dict.fromkeys(sc.MEASURES, "no_entry")}, scored(10))
    text = full_page(weeks)
    assert "**10 points ahead**" in text and "not scored yet" not in text
    for name, svg in charts(weeks).items():
        ElementTree.fromstring(svg)


def test_the_words_are_the_agreed_ones():
    weeks = [eleven(52.0, 45, 47)] * 9
    for text in (full_page(book(*weeks)), block(book(*weeks), "state")):
        for word in ("solver", "owner", "Worth raising", "the bot is"):
            assert word not in text, word


# --- the charts -------------------------------------------------------------


def everything(n=9):
    return book(*[
        {**eleven(50.0 + i, 45 + i, 46), "calls": calls(5, 70 + i, 75, 4, 80, 66),
         "diff": {m: (-1) ** i * 2.0 + 1 for m in sc.MEASURES}, "missing": {}}
        for i in range(n)
    ])


def test_each_chart_is_drawn_for_light_and_dark():
    drawn = charts(everything())
    assert set(drawn) == {
        f"{name}-{theme}.svg" for name in ("points", "decisions", "eleven", "minutes") for theme in ("light", "dark")
    }
    for svg in drawn.values():
        root = ElementTree.fromstring(svg)
        assert root.get("role") == "img" and root.find("{*}title").text
        assert "http" not in svg.replace("http://www.w3.org/2000/svg", "")


def test_a_chart_without_the_weeks_for_it_is_not_drawn_or_shown():
    few = book(scored(), scored())
    assert set(charts(few)) == {"points-light.svg", "points-dark.svg"}
    text = full_page(few)
    assert "minutes-light.svg" not in text and "decisions-light.svg" not in text
    assert "points-light.svg" in text


def test_nothing_is_drawn_outside_the_picture():
    for svg in charts(everything(38)).values():
        root = ElementTree.fromstring(svg)
        _, _, width, height = map(float, root.get("viewBox").split())
        for node in root.iter():
            for name, limit in (("x", width), ("cx", width), ("x1", width), ("x2", width),
                                ("y", height), ("cy", height), ("y1", height), ("y2", height)):
                if node.get(name) is not None:
                    assert 0 <= float(node.get(name)) <= limit


def test_the_pictures_point_at_files_that_are_written(tmp_path):
    state = tmp_path / "state"
    (tmp_path / "README.md").write_text(f"a\n{START}\nold\n{END}\nb\n", encoding="utf-8")
    publish(state, everything())
    for source in (tmp_path / "README.md", state / "scorecard" / "README.md"):
        text = source.read_text(encoding="utf-8")
        links = re.findall(r'(?:src|srcset)="([^"]+)"', text) + re.findall(r"\]\(([^)#]+)\)", text)
        assert links
        for link in links:
            assert (source.parent / link).exists(), link


# --- the README -------------------------------------------------------------


def test_only_what_is_between_the_markers_changes(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{START}\nold words\n{END}\nafter\n", encoding="utf-8")
    publish(tmp_path / "state", book(scored()))
    text = readme.read_text(encoding="utf-8")
    assert text.startswith(f"before\n{START}\n") and text.endswith(f"{END}\nafter\n")
    assert "old words" not in text and "the team is" in text


@pytest.mark.parametrize("text", ["no markers\n", f"{START}\nonly one\n", f"{END}\n{START}\n", f"{START}{START}{END}"])
def test_a_readme_without_the_pair_is_left_alone(tmp_path, text):
    readme = tmp_path / "README.md"
    readme.write_text(text, encoding="utf-8")
    publish(tmp_path / "state", book(scored()))
    assert readme.read_text(encoding="utf-8") == text


def test_no_readme_is_made_where_there_was_none(tmp_path):
    publish(tmp_path / "state", book(scored()))
    assert not (tmp_path / "README.md").exists()


def test_windows_line_endings_are_kept(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_bytes(f"a\r\n{START}\r\n{END}\r\nb\r\n".encode())
    publish(tmp_path / "state", book(scored()))
    assert b"\n" not in readme.read_bytes().replace(b"\r\n", b"")


def test_the_repos_own_readme_has_the_block():
    from pathlib import Path

    text = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert text.count(START) == text.count(END) == 1 and text.index(START) < text.index(END)


def test_the_same_book_is_the_same_page():
    assert full_page(everything()) == full_page(everything())
    assert charts(everything()) == charts(everything())
