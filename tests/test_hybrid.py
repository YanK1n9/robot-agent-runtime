"""Rule, loop and hybrid arms with a fake robot and a scripted model. No simulator needed."""

import json

from robot_agent import hybrid
from robot_agent.hybrid import compact, completed, run_hybrid, run_loop, run_rules
from robot_agent.skills import Result


class FakeWorld:
    instruction, steps = "put the butter in the basket", 0

    def __init__(self, news=None):
        self.news = news

    def message(self):
        news, self.news = (self.news, None) if self.spoken else (None, self.news)
        return news
    spoken = False

    def audit(self):
        pass


class FakeSkills:
    """Milk stands in the way of the butter until it is picked up and put down elsewhere."""

    def __init__(self, blocked=True, news=None):
        self.world, self.blocked = FakeWorld(news), blocked
        self.held, self.inside, self.extended = None, [], False

    def look(self):
        rows = {n: dict(x_cm=1.0, y_cm=2.0) for n in ("butter", "milk", "ketchup", "basket")}
        for name in self.inside:
            rows.setdefault(name, dict(x_cm=1.0, y_cm=2.0))["inside"] = "basket"
        return Result(True, "look", data=dict(objects=rows))

    def pick(self, object):
        if object == "butter" and self.blocked:
            return Result(False, "pick", "no_clear_grasp", dict(blocked_by=["milk"]))
        self.held, self.world.spoken = object, True
        return Result(True, "pick", data=dict(weight_g=300))

    def place(self, target):
        self.inside.append(self.held)
        self.held = None
        return Result(True, "place")

    def put_down(self):
        self.blocked = self.blocked and self.held != "milk"
        self.held = None
        return Result(True, "put_down")


def call(name, **arguments):
    return dict(id="c", type="function", function=dict(name=name, arguments=json.dumps(arguments)))


class Script:
    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def __call__(self, messages, max_tokens=256):
        self.seen.append([dict(m) for m in messages])
        return dict(role="assistant", content="", tool_calls=self.turns.pop(0))


PLAN = [call("pick", object="butter"), call("place", target="basket")]
CLEAR = [call("pick", object="milk"), call("put_down")]
DONE = [call("done", summary="ok")]


def test_only_the_expert_rule_clears_a_blocked_object():
    for clear, inside in ((False, []), (True, ["butter"])):
        skills = FakeSkills()
        run_rules(skills, Script(PLAN), clear=clear)
        assert skills.inside == inside


def test_hybrid_reports_the_blocker_and_lets_the_model_replan():
    skills, chat = FakeSkills(), Script(PLAN, CLEAR + PLAN, DONE)
    trace = run_hybrid(skills, chat)
    assert skills.inside == ["butter"] and trace.finished == "done"
    report = json.loads(chat.seen[1][-1]["content"])
    assert report["steps"][0]["blocked_by"] == ["milk"] and report["steps_not_run"] == 1


def test_hybrid_stops_its_batch_when_the_user_speaks():
    skills = FakeSkills(blocked=False, news="Give me the ketchup instead.")
    chat = Script(PLAN, [call("put_down"), call("pick", object="ketchup"), call("place", target="basket")], DONE)
    run_hybrid(skills, chat)
    assert skills.inside == ["ketchup"]
    assert chat.seen[1][-1] == dict(role="user", content="Give me the ketchup instead.")


def test_loop_receives_the_user_message_after_the_tool_result():
    skills = FakeSkills(blocked=False, news="Also the milk.")
    chat = Script(PLAN[:1], PLAN[1:], DONE)
    run_loop(skills, chat)
    assert [m["role"] for m in chat.seen[1][-2:]] == ["tool", "user"]


def test_rules_ask_again_when_the_plan_is_empty():
    skills = FakeSkills(blocked=False)
    run_rules(skills, Script([], PLAN))
    assert skills.inside == ["butter"]


def test_incomplete_plans_are_asked_for_again_and_then_completed():
    skills, chat = FakeSkills(blocked=False), Script(PLAN[:1], PLAN[:1])
    run_rules(skills, chat, container="basket")
    assert len(chat.seen) == 2 and skills.inside == ["butter"]
    assert [s[0] for s in completed([("pick", {}), ("pick", {}), ("put_down", {})])] == [
        "pick", "place", "pick", "put_down"]


def test_compact_map_keeps_what_the_model_needs():
    assert compact(dict(milk=dict(x_cm=3.4, y_cm=-9.7, height_cm=13, inside="basket"))) == {
        "milk": "x=3 y=-10 inside=basket"}


def test_only_requests_without_object_names_go_to_the_agent_model(monkeypatch):
    seen = {"milk"}
    monkeypatch.setattr(hybrid, "photo_check", lambda *_: ("photo", ({"ketchup"}, seen)))
    monkeypatch.setattr(hybrid, "intent", lambda chat, said, facts: ("text", ({"milk", "butter"}, set())))
    assert hybrid.routed_check(None, None, ["Put the ketchup in the basket."], [])[1] == ({"ketchup"}, seen)
    assert hybrid.routed_check(None, None, ["Pack everything made from milk."], [])[1] == ({"milk", "butter"}, seen)


def spoken_skills(wanted):
    """Real object names, and a checker that always wants the same objects."""
    skills = FakeSkills(blocked=False)
    look = lambda: {hybrid.SPOKEN[n] for n in skills.inside}
    return skills, lambda *_: ("text", (wanted, look()))


def test_guard_stops_an_unwanted_object_before_it_is_released():
    skills, check = spoken_skills({"milk"})
    pick = lambda name: [call("pick", object=name)]
    place, down = [call("place", target="basket_1")], [call("put_down")]
    chat = Script(pick("butter_1"), place, down, pick("milk_1"), place, DONE)
    trace = run_loop(skills, chat, check, before=True)
    assert skills.inside == ["milk_1"] and trace.finished == "done"
    assert json.loads(chat.seen[2][-1]["content"])["error"] == "not_wanted"


def test_guard_yields_when_the_agent_insists_but_the_end_is_reported_honestly():
    skills, check = spoken_skills({"milk"})
    place = [call("place", target="basket_1")]
    chat = Script([call("pick", object="butter_1")], place, place, DONE, DONE, DONE)
    trace = run_loop(skills, chat, check, before=True)
    assert skills.inside == ["butter_1"] and trace.finished == "unresolved"
