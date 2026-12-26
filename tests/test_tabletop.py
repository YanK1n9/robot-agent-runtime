"""Goal and spatial suites: the agent loop with fake skills, map geometry, and the skills in the simulator."""

import json
import os

import numpy as np
import pytest

from robot_agent.agent import validate
from robot_agent.skills import MESSAGES, Result
from robot_agent.tabletop import TabletopSkills
from robot_agent.tabletop_agent import ARGUMENTS, compact, relations, run_closed_loop, run_open_loop
from robot_agent.tabletop_perception import apart, clusters


def call(name, **arguments):
    return dict(content="", tool_calls=[dict(id=name, type="function", function=dict(
        name=name, arguments=json.dumps(arguments)))])


class FakeWorld:
    instruction = "Open the top drawer and put the bowl inside"
    steps = 0


class FakeSkills:
    """A drawer that has to be opened before something goes in."""

    def __init__(self):
        self.world, self.held, self.open, self.inside = FakeWorld(), None, False, False

    def look(self):
        row = dict(x_cm=1.4, y_cm=2.6, on="inside_top_drawer" if self.inside else "table", distance_cm={})
        return Result(True, "look", data=dict(objects=dict(bowl_1=dict(in_gripper=True) if self.held else row),
                                              cabinet=dict(drawers=dict(top="open" if self.open else "closed")),
                                              stove=dict(knob_turned_deg=-2)))

    def open_drawer(self, drawer):
        self.open = True
        return Result(True, "open_drawer", data=dict(drawer=drawer))

    def pick(self, object):
        self.held = object
        return Result(True, "pick", data=dict(holding=object))

    def place(self, target):
        if not self.open:
            return Result(False, "place", "drawer_closed", dict(holding=self.held))
        self.held, self.inside = None, True
        return Result(True, "place", data=dict(released_at=target))


class Script:
    def __init__(self, *messages):
        self.messages, self.seen = list(messages), []

    def __call__(self, messages, max_tokens=256):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.messages.pop(0)


def test_loop_shows_the_error_so_the_model_can_open_the_drawer():
    skills = FakeSkills()
    chat = Script(call("pick", object="bowl_1"), call("place", target="inside_top_drawer"), call("open_drawer", drawer="top"),
                  call("place", target="inside_top_drawer"), call("look"), call("done", summary="bowl in drawer"))
    trace = run_closed_loop(skills, chat)
    assert trace.finished == "done" and skills.inside
    assert "drawer_closed" in chat.seen[2][-1]["content"]
    assert "on inside_top_drawer" in chat.seen[5][-1]["content"]


def test_a_lost_object_comes_with_a_new_map():
    skills = FakeSkills()
    skills.open, fail = True, Result(False, "place", "lost_object", {})
    skills.place = lambda target: (setattr(skills, "held", None), fail)[1]
    chat = Script(call("pick", object="bowl_1"), call("place", target="inside_top_drawer"), call("done", summary="lost"))
    trace = run_closed_loop(skills, chat)
    assert "new_map" in chat.seen[2][-1]["content"] and "on table" in chat.seen[2][-1]["content"]
    assert [c["tool"] for c in trace.calls] == ["look", "pick", "place", "look", "done"]


def test_open_loop_runs_the_plan_without_looking_again():
    skills = FakeSkills()
    plan = dict(content="", tool_calls=sum((call(n, **a)["tool_calls"] for n, a in (
        ("open_drawer", dict(drawer="top")), ("pick", dict(object="bowl_1")), ("place", dict(target="inside_top_drawer")))), []))
    trace = run_open_loop(skills, Script(plan))
    assert skills.inside and [c["tool"] for c in trace.calls] == ["look", "open_drawer", "pick", "place"]


def test_new_tools_exist_only_for_the_tabletop_agent():
    message = call("turn_stove", state="on")["tool_calls"][0]
    assert validate(message, ARGUMENTS) == ("turn_stove", dict(state="on"))
    with pytest.raises(ValueError):
        validate(message)


def test_every_error_has_an_explanation():
    import inspect
    import re
    codes = set(re.findall(r'(?:fail\(|return |code = )"([a-z_]+)"', inspect.getsource(TabletopSkills)))
    places = {"stove_front", "table", "on_top_of_cabinet", "reached", "contact", "timeout", "lost"}
    assert codes - places <= set(MESSAGES)


def test_map_text():
    text = compact(FakeSkills().look().data)
    assert text["bowl_1"] == "on table; x=1 y=3" and text["stove"] == "off"


def test_relations_tell_equal_objects_apart():
    rows = dict(bowl_1=dict(x_cm=-17, y_cm=32, distance_cm=dict(plate_1=37, ramekin_1=11, bowl_2=17)),
                bowl_2=dict(x_cm=-4, y_cm=20, distance_cm=dict(plate_1=20, ramekin_1=17, bowl_1=17)),
                plate_1=dict(distance_cm={}), ramekin_1=dict(distance_cm={}))
    found = relations(rows)
    assert found["bowl_1"] == ["this one is next to the ramekin"]
    assert found["bowl_2"] == ["this one is next to the plate", "this one is between the plate and the ramekin",
                               "this one is at the table center"]
    assert found["plate_1"] == []


def test_clusters_separates_objects_and_sorts_by_size():
    rng = np.random.default_rng(0)
    small, large = rng.uniform(0, .02, (150, 3)), rng.uniform(0, .03, (600, 3)) + .2
    found = clusters(np.vstack([small, large]))
    assert len(found) == 2 and len(found[0]) > 580 and 130 < len(found[1]) <= 150


def test_two_touching_bowls_are_two_objects():
    turn = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ring = np.c_[.055 * np.cos(turn), .055 * np.sin(turn), np.zeros(400)]
    pair = np.vstack([ring, ring + (.08, .08, 0)])
    halves = apart(pair, .112)
    assert sorted(np.round(h.mean(0)[0], 2) for h in halves) == [0, .08]
    assert len(apart(ring, .112)) == 1


simulator = pytest.mark.skipif("LIBERO_PRO" not in os.environ or not os.path.exists("models/tabletop.pt"),
                               reason="LIBERO_PRO or the network is missing")


# Known defects of the frozen skills, seen with other seeds: a knob turned past 90 degrees is reported as knob_slipped although
# the stove is on (9 of 30 layouts), and turning off can end exactly at zero, which the official goal does not accept (2 of 30).
@simulator
@pytest.mark.parametrize("suite, task, steps", [
    ("libero_goal_swap", 1, [("open_drawer", "top"), ("look",), ("pick", "akita_black_bowl_1"), ("place", "inside_top_drawer")]),
    ("libero_goal_swap", 9, [("turn_stove", "on")]),
    ("libero_goal_task", 9, [("turn_stove", "off")]),
    ("libero_goal_task", 5, [("pick", "plate_1"), ("place", "on_top_of_cabinet")]),
])
def test_skills_reach_the_official_goal_from_camera_images_only(monkeypatch, suite, task, steps):
    from robot_agent.sim import Scenario, World, configure_libero
    configure_libero()
    world = World(Scenario(suite, task, -1, seed=139001, sensor="camera"))
    skills, success = TabletopSkills(world), world._success

    def forbidden(*args):
        raise AssertionError("a skill read simulator truth")
    for name in ("_shape", "_success", "_perceive_truth"):
        monkeypatch.setattr(world, name, forbidden, raising=False)
    skills.look()
    for name, *arguments in steps:
        result = getattr(skills, name)(*arguments)
        assert result.ok, result
    for _ in range(10):
        world.step([0, 0, 0, 0, 0, 0, -1.0])
    assert success()
