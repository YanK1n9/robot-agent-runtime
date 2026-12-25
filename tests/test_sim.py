"""Simulator tests. They need LIBERO and LIBERO_ASSETS."""

import os

import numpy as np
import pytest

if "LIBERO_ASSETS" not in os.environ:
    pytest.skip("LIBERO_ASSETS is not set", allow_module_level=True)

from robot_agent.sim import Scenario, World, configure_libero
from robot_agent.skills import Skills

configure_libero()
SOUP = "alphabet_soup_1"


def start(**options):
    world = World(Scenario("libero_object", 0, 3, **options))
    skills = Skills(world)
    skills.look()
    return world, skills


def test_pick_and_place_reaches_the_official_goal():
    world, skills = start()
    assert not world._success()
    assert skills.pick(SOUP).ok and skills.place("basket_1").ok
    for _ in range(10):
        world.step([0, 0, 0, 0, 0, 0, -1])
    assert world._success()


def test_moved_object_needs_a_fresh_look():
    world, skills = start(fault="moved")
    first = skills.pick(SOUP)
    assert first.code in ("nothing_grasped", "blocked")
    assert world.events[0]["fault"] == "moved"
    assert skills.pick(SOUP).ok is False      # the stale map repeats the mistake
    skills.look()
    assert skills.pick(SOUP).ok


def test_drop_is_detected_from_the_fingers():
    _, skills = start(fault="dropped")
    assert skills.pick(SOUP).ok
    assert skills.place("basket_1").code == "lost_object"
    assert skills.held is None


def test_skills_never_read_object_truth(monkeypatch):
    world, skills = start()

    def forbidden(*args):
        raise AssertionError("a skill read simulator truth")
    monkeypatch.setattr(world, "_shape", forbidden)
    monkeypatch.setattr(world, "_success", forbidden)
    assert skills.pick(SOUP).ok and skills.place("basket_1").ok


def test_same_scenario_gives_the_same_noise_and_motion():
    runs = []
    for _ in range(2):
        world, skills = start(noise_mm=10)
        skills.pick(SOUP)
        runs.append((skills.map[SOUP].center, world.steps, world.proprio().position))
    assert runs[0][0] == runs[1][0] and runs[0][1] == runs[1][1]
    np.testing.assert_allclose(runs[0][2], runs[1][2], atol=1e-6)


needs_cameras = pytest.mark.skipif(not os.path.exists("models/segmenter.pt"), reason="no segmenter weights")


@needs_cameras
def test_camera_pick_and_place_without_object_truth(monkeypatch):
    world = World(Scenario("libero_object", 0, 3, sensor="camera"))

    def forbidden(*args):
        raise AssertionError("camera sensing read simulator truth")
    with monkeypatch.context() as patch:
        for name in ("_shape", "_points", "_success"):
            patch.setattr(world, name, forbidden)
        skills = Skills(world)
        skills.look()
        assert skills.pick(SOUP).ok and skills.place("basket_1").ok
    for _ in range(10):
        world.step([0, 0, 0, 0, 0, 0, -1])
    assert world._success()
    world.close()


@pytest.mark.skipif("LIBERO_PRO" not in os.environ, reason="LIBERO_PRO is not set")
def test_libero_pro_reads_the_changed_instruction_and_does_not_carry_the_carton_away():
    world = World(Scenario("libero_object_task", 0, 0, sensor="camera"))
    assert "alphabet soup" not in world.instruction      # the file is still named after the original task
    world.close()
    # In this layout the open finger sat in a ledge of the milk carton and lifted it out of the basket again.
    world = World(Scenario("libero_object_swap", 6, -1, seed=110000, sensor="camera"))
    skills = Skills(world)
    skills.look()
    assert skills.pick("milk_1").ok and skills.place("basket_1").ok
    for _ in range(10):
        world.step([0, 0, 0, 0, 0, 0, -1])
    assert world._success()
    world.close()
