"""Agent-loop tests with a fake robot and a scripted model. No simulator needed."""

import json

import pytest

from robot_agent.agent import run_closed_loop, run_open_loop, run_rule_retry, validate
from robot_agent.llm_server import PrefixCache, parse_message
from robot_agent.skills import Result


class FakeWorld:
    instruction = "put the soup in the basket"
    steps = 0


class FakeSkills:
    """The first pick misses unless the map was refreshed after the object moved."""

    def __init__(self, moved=True):
        self.world, self.stale, self.placed = FakeWorld(), False, False
        self.moved, self.held = moved, None

    def look(self):
        self.stale = False
        return Result(True, "look", data=dict(objects=dict(soup={}, basket={})))

    def pick(self, object):
        if self.moved:
            self.moved, self.stale = False, True
        if self.stale:
            return Result(False, "pick", "nothing_grasped", dict(finger_gap_cm=0.4))
        self.held = object
        return Result(True, "pick")

    def place(self, target):
        if not self.held:
            return Result(False, "place", "hand_empty")
        self.held, self.placed = None, True
        return Result(True, "place")


def call(name, **arguments):
    return dict(id="c", type="function", function=dict(name=name, arguments=json.dumps(arguments)))


def scripted(*turns):
    turns, seen = list(turns), []

    def chat(messages, max_tokens=256):
        seen.append([dict(m) for m in messages])
        return dict(role="assistant", content="", tool_calls=turns.pop(0))
    chat.seen = seen
    return chat


PLAN = [call("pick", object="soup"), call("place", target="basket")]


def test_open_loop_ignores_failures():
    skills = FakeSkills()
    trace = run_open_loop(skills, scripted(PLAN))
    assert not skills.placed
    assert [c["code"] for c in trace.calls] == ["ok", "nothing_grasped", "hand_empty"]


def test_rule_retry_recovers_with_the_same_plan():
    skills = FakeSkills()
    run_rule_retry(skills, scripted(PLAN))
    assert skills.placed


def test_verifying_rule_repeats_a_placement_that_missed():
    class Misses(FakeSkills):
        """The first release looks fine to the arm but the object lands beside the basket."""
        drops = 0

        def place(self, target):
            self.drops += 1
            return super().place(target)

        def look(self):
            soup = dict(inside="basket") if self.drops > 1 else {}
            return Result(True, "look", data=dict(objects=dict(soup=soup, basket={})))

    for verify, drops in ((False, 1), (True, 2)):
        skills = Misses(moved=False)
        run_rule_retry(skills, scripted(PLAN), verify=verify)
        assert skills.drops == drops


def test_closed_loop_recovers_and_sees_the_reason():
    skills = FakeSkills()
    chat = scripted([call("pick", object="soup")], [call("look")], [call("pick", object="soup")],
                    [call("place", target="basket")], [call("done", summary="ok")])
    trace = run_closed_loop(skills, chat)
    assert skills.placed and trace.finished == "done"
    assert "nothing_grasped" in chat.seen[1][-1]["content"]


def test_binary_feedback_hides_the_reason():
    chat = scripted([call("pick", object="soup")], [call("done", summary="")])
    run_closed_loop(FakeSkills(), chat, "binary")
    assert json.loads(chat.seen[1][-1]["content"]) == {"ok": False}


def test_closed_loop_stops_on_repeated_invalid_calls():
    chat = scripted(*[[call("fly", to="moon")]] * 3)
    trace = run_closed_loop(FakeSkills(), chat)
    assert trace.finished == "invalid" and len(trace.calls) == 1


@pytest.mark.parametrize("bad", [
    call("fly"), call("pick"), call("pick", object="a", force=9),
    dict(function=dict(name="pick", arguments="{oops")),
])
def test_validate_rejects_bad_calls(bad):
    with pytest.raises(ValueError):
        validate(bad)


def test_parse_message_reads_several_calls_and_keeps_broken_json():
    text = ('<tool_call>\n{"name": "look", "arguments": {}}\n</tool_call>\n'
            '<tool_call>\n{"name": "pick", "arguments": {"object": "soup"}}\n</tool_call>')
    names = [c["function"]["name"] for c in parse_message(text)["tool_calls"]]
    assert names == ["look", "pick"]
    assert "tool_calls" not in parse_message("<tool_call>{broken</tool_call>")


def test_prefix_cache_leaves_one_token_to_run():
    cache = PrefixCache(2)
    cache.add((1, 2, 3), "a")
    cache.add((1, 2, 9), "b")
    assert cache.longest((1, 2, 3)) == (2, "a")
    assert cache.longest((1, 2, 9, 4)) == (3, "b")
    cache.add((7,), "c")
    assert cache.longest((1, 2, 3, 4))[0] == 2  # the oldest entry was dropped
