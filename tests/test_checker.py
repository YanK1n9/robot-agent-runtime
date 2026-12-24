"""Prompt, parser, synthetic cases and the checked loop. No simulator or vision model needed."""

import numpy as np

from robot_agent import checker
from robot_agent.challenges import GROUPS, SPOKEN, WORDING
from robot_agent.hybrid import run_loop
from test_hybrid import DONE, PLAN, FakeSkills, Script

NAMES = sorted(SPOKEN.values())


def test_answers_survive_a_round_trip_and_incomplete_ones_are_refused():
    text = checker.answer(NAMES, {"milk", "butter"}, {"milk"})
    assert checker.parse(text, NAMES) == ({"milk", "butter"}, {"milk"})
    assert checker.parse(text.rsplit("\n", 1)[0], NAMES) is None
    assert checker.complaint(({"milk"}, {"milk"})) is None
    assert checker.complaint(({"butter"}, {"milk"})) == (
        "wanted but not inside the basket: butter; inside the basket but not wanted: milk")


def test_training_cases_never_mention_the_held_out_categories():
    rng = np.random.default_rng(0)
    held_out = {frozenset(SPOKEN[m] for m in members) for members in GROUPS.values()}
    for _ in range(5000):
        case = checker.sample_case(rng)
        text = " ".join(case["messages"]).lower()
        assert not any(word in text for word in checker.HELD_OUT)
        assert case["kind"] != "category" or frozenset(case["wanted"]) not in held_out
        assert not any(word in checker.sample_text_case(rng)["prompt"].lower() for word in checker.HELD_OUT)
    assert all(any(w in WORDING["final"][g].lower() for w in checker.HELD_OUT) for g in GROUPS)


def test_weights_do_not_give_the_answer_away():
    rng = np.random.default_rng(1)
    rates = {True: [], False: []}
    for _ in range(6000):
        case = checker.sample_case(rng)
        if case["kind"] in ("list", "category", "change"):
            for name in NAMES:
                rates[name in case["wanted"]].append(any(f"{name} weighs" in f for f in case["facts"]))
    assert abs(np.mean(rates[True]) - np.mean(rates[False])) < .02


def test_a_rejected_done_sends_the_agent_back():
    seen = []

    def check(skills, chat, said, facts):
        seen.append((list(said), facts))
        return "", ({"butter"}, set(skills.inside))
    skills = FakeSkills(blocked=False, news="add nothing")
    chat = Script(DONE, *[[c] for c in PLAN], DONE)
    trace = run_loop(skills, chat, check)
    assert trace.finished == "done" and skills.inside == ["butter"]
    assert [c["code"] for c in trace.calls if c["tool"] == "check"] == ["rejected", "ok"]
    assert "wanted but not inside the basket: butter" in chat.seen[1][-1]["content"]
    assert seen[1][0] == ["put the butter in the basket", "add nothing"]


def test_facts_keep_weights_and_failures_but_not_placements():
    pick = lambda name, code="ok", **data: dict(tool="pick", arguments=dict(object=name), ok=code == "ok", code=code, data=data)
    calls = [pick("milk_1", "lost_object"), pick("milk_1", weight_g=290), pick("butter_1", "out_of_reach"),
             dict(tool="place", arguments=dict(target="basket_1"), ok=True, code="ok", data={})]
    assert checker.facts_of(calls) == ["The milk weighs 290 g.", "The butter is out of the robot's reach."]


def test_the_agent_can_overrule_a_stubborn_checker():
    check = lambda skills, chat, said, facts: ("", ({"butter"}, set()))
    trace = run_loop(FakeSkills(), Script(DONE, DONE, DONE), check)
    assert trace.finished == "done" and sum(c["tool"] == "check" for c in trace.calls) == 2


def test_descriptions_are_optional_in_answers():
    about = {n: f"some {n}, no fat" for n in NAMES}
    text = checker.answer(NAMES, {"milk"}, {"ketchup"}, about)
    assert "milk | some milk, no fat | wanted yes | inside no" in text
    assert checker.parse(text, NAMES) == ({"milk"}, {"ketchup"})
    assert checker.parse(text.replace("wanted ", "").replace("inside ", ""), NAMES) == ({"milk"}, {"ketchup"})
