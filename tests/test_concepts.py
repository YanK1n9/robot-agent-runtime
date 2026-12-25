import json
from pathlib import Path

import numpy as np

from robot_agent import checker
from robot_agent.checker_post import balance, concept_question, concept_set, reward
from robot_agent.concepts import DEVELOPMENT, FORBIDDEN, KNOWN, NAMES, TEST, usable
from robot_agent.concepts_report import summary

TRAIN = Path(__file__).parents[1] / "runs/concepts"
SCENE = dict(inside=["milk", "butter"], pictures=(0, 1))


def test_test_and_development_sets_are_well_formed():
    assert set(KNOWN) < set(TEST) and not set(TEST) & set(DEVELOPMENT)
    phrases = [p for group in (TEST, DEVELOPMENT) for _, listed in group.values() for p in listed]
    assert len(phrases) == len(set(phrases))
    assert all(set(wanted) <= set(NAMES) for group in (TEST, DEVELOPMENT) for wanted, _ in group.values())
    rows = concept_set(TEST, [SCENE], 2)
    assert len(rows) == 2 * sum(len(p) for _, p in TEST.values())


def test_training_requests_avoid_the_test_wording():
    if not (TRAIN / "uses.json").exists():
        return
    rows = usable(TRAIN)
    assert not [r["phrase"] for r in rows if FORBIDDEN.search(r["phrase"])]
    assert not {r["phrase"] for r in rows} & {p for _, listed in TEST.values() for p in listed}


def test_unsure_things_are_not_asked_about_and_rewards_rank_answers():
    row = dict(phrase="whatever is yellow", names=[*NAMES, "lemons"], yes=["butter", "lemons"], unsure=["orange juice"])
    for seed in range(20):
        case = concept_question(np.random.default_rng(seed), [row], balance([row]), SCENE)
        assert "orange juice" not in case["names"] and "orange juice" not in case["prompt"].split("Objects:")[1]
        truth = (set(case["wanted"]), set(case["inside"]))
        assert checker.parse(checker.answer(case["names"], *truth), case["names"]) == truth
        assert reward(truth, case) == 1 > reward((truth[0] ^ {"milk"}, truth[1]), case) > reward((truth[0] ^ {"milk", "ketchup"}, truth[1]), case)


def test_published_comparison_follows_from_the_stored_answers():
    folder = TRAIN / "final"
    if (folder / "summary.json").exists():
        assert summary(folder) == json.loads((folder / "summary.json").read_text())
