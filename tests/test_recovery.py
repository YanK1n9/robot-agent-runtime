"""The practice table and its expert. No simulator and no language model needed."""

import json

import pytest

from robot_agent.recovery import TEST_KINDS, TRAIN_KINDS, WORDS, Expert, TextTable, practice
from robot_agent.skills import Result
from robot_agent.tabletop_agent import identify, run_closed_loop, suggestion


@pytest.mark.parametrize("kinds, words, slips", [(TRAIN_KINDS, 0, 0), (TRAIN_KINDS, 0, .12), (TEST_KINDS, 1, .12)])
def test_the_expert_finishes_nearly_every_table(kinds, words, slips):
    good = 0
    for seed in range(150):
        table = TextTable(seed, kinds, words)
        trace = run_closed_loop(table, Expert(table, slips, seed))
        good += table.success() and trace.finished == "done"
    assert good >= 147


def test_practice_and_test_share_neither_objects_nor_wordings():
    assert not set(TRAIN_KINDS) & set(TEST_KINDS)
    for key in WORDS[0]:
        assert not set(WORDS[0][key]) & set(WORDS[1][key])
    text = json.dumps(practice(range(40)))
    for kind in TEST_KINDS:
        assert f"{kind}_1" not in text


def test_the_expert_removes_what_is_in_the_way_instead_of_repeating():
    """After `blocked_by` the noted answer deals with the first obstacle it has not dealt with yet."""
    seen = 0
    for note in practice(range(200), slips=0, trouble=0):
        last = note["messages"][-1]
        blocked = last["role"] == "tool" and json.loads(last["content"]).get("blocked_by")
        if blocked:
            seen += 1
            said = json.loads(note["answer"]["arguments"])
            if blocked[0].startswith("inside_"):
                assert note["answer"]["name"] == "close_drawer" and said["drawer"] in blocked[0]
            else:
                assert note["answer"]["name"] == "pick" and said["object"] in blocked
    assert seen > 40


def test_a_blocked_object_stays_blocked_until_the_neighbour_is_moved():
    table = next(t for t in (TextTable(seed, trouble=0) for seed in range(200)) if any(t.crowd.values()))
    name = next(n for n, c in table.crowd.items() if c)
    for _ in range(3):
        assert table.pick(name).code == "no_clear_grasp"
    for other in list(table.crowd[name]):
        table.open = dict.fromkeys(table.open, False)
        assert table.pick(other).ok and table.place("table").ok
    assert table.pick(name).ok


def test_the_expert_names_the_object_that_the_task_means():
    asked = 0
    for seed in range(300):
        table = TextTable(seed)
        if table.meaning:
            asked += 1
            sentence = identify(Expert(table), table.world.instruction, table.look().data["objects"])
            assert any(f"is {goal[1]}." in sentence for goal in table.goals if goal[0] == "at")
    assert asked > 20


def test_suggestions_spell_out_the_next_calls():
    blocked = Result(False, "pick", "no_clear_grasp", dict(blocked_by=["plate_1", "bowl_1"]))
    assert suggestion("pick", dict(object="cheese_1"), blocked) == \
        "Next call pick(plate_1), then place(table), then pick(cheese_1) again."
    covered = Result(False, "pick", "no_clear_grasp", dict(blocked_by=["inside_top_drawer"]))
    assert suggestion("pick", dict(object="plate_1"), covered) == "Next call close_drawer(top), then pick(plate_1) again."
    assert suggestion("pick", dict(object="plate_1"), Result(False, "pick", "motion_timeout")) is None


def test_an_instruction_is_wrong_once_its_bowl_was_moved_away():
    from robot_agent.recovery_scenes import meant
    table = {"akita_black_bowl_1": (.05, .05), "akita_black_bowl_2": (-.19, .32), "plate_1": (.07, .03),
             "glazed_rim_porcelain_ramekin_1": (-.19, .20), "cookies_1": (-.20, .40)}
    beside, between = "Pick the akita black bowl next to the plate and place it on the plate", \
        "Pick the akita black bowl between the plate and the ramekin and place it on the plate"
    assert meant(beside, table) == meant(between, table) == "akita_black_bowl_1"
    assert meant(between.replace("between", "not between"), table) == "akita_black_bowl_2"
    assert meant("Pick the akita black bowl next to the cookie box and place it on the plate", table) == "akita_black_bowl_2"
    moved = {**table, "akita_black_bowl_1": (.30, -.60)}
    assert meant(beside, moved) == meant(between, moved) == "akita_black_bowl_2"
    assert meant("Turn on the stove", table) is None


def test_the_published_audit_follows_from_the_stored_positions():
    from pathlib import Path
    from robot_agent.recovery_scenes import meant
    rows = json.loads((Path(__file__).parents[1] / "runs/recovery-test/instructions.json").read_text())
    for row in rows:
        assert row["holds"] == (meant(row["instruction"], row["centers"]) in (None, row["target"]))
    assert (sum(row["holds"] for row in rows), len(rows)) == (130, 160)
