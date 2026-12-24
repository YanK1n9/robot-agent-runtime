"""Isaac Lab backend tests. They need the Isaac Lab environment and the Franka asset."""

import os
import time

import numpy as np
import pytest

pytest.importorskip("isaaclab_newton")
from robot_agent.isaac_world import PANDA, BASKET, Batch, IsaacWorld

if not PANDA.exists():
    pytest.skip("Franka asset is missing", allow_module_level=True)

from robot_agent.sim import Scenario
from robot_agent.skills import Skills

SETTLE = [0, 0, 0, 0, 0, 0, -1]


@pytest.fixture(scope="module")
def batch():
    return Batch(4, os.environ.get("ISAAC_DEVICE", "cuda:0"), cameras=True)


def start(batch, slot, **options):
    world = IsaacWorld(batch, slot, Scenario("isaac", 0, 21, **options))
    skills = Skills(world)
    skills.look()
    return world, skills


def run(batch, *works):
    results = batch.run(works, lambda slot, work: dict(value=work(slot)))
    for result in results:
        assert "error" not in result, result["error"]
    return [result["value"] for result in results]


def test_shared_skills_and_faults(batch):
    """Four different episodes share one simulation without disturbing each other."""
    def nominal(slot):
        world, skills = start(batch, slot)
        done = [skills.pick(n).ok and skills.place(BASKET).ok for n in world.goal]
        for _ in range(10):
            world.step(SETTLE)
        return done, world._success()

    def moved(slot):
        world, skills = start(batch, slot, fault="moved")
        first = skills.pick(world.goal[0])
        skills.look()
        return first.code, world.events[0]["fault"], skills.pick(world.goal[0]).ok

    def dropped(slot):
        world, skills = start(batch, slot, fault="dropped")
        return skills.pick(world.goal[0]).ok, skills.place(BASKET).code, skills.held

    def untouched(slot):
        world, _ = start(batch, slot)
        for _ in range(20):
            world.step(SETTLE)
        return world._success()
    a, b, c, d = run(batch, nominal, moved, dropped, untouched)
    assert a == ([True, True], True)
    assert b[0] in ("nothing_grasped", "blocked", "lost_object") and b[1:] == ("moved", True)
    assert c == (True, "lost_object", None)
    assert d is False


def test_waiting_arm_holds_still_while_others_move(batch):
    def waits(slot):
        world, _ = start(batch, slot)
        before = world.proprio().position
        ticks = batch.ticks
        batch.away(slot, time.sleep, 3)
        return abs(world.proprio().position - before).max(), batch.ticks - ticks

    def moves(slot):
        world, skills = start(batch, slot)
        return skills.pick(world.goal[0]).ok
    (drift, ticks), ok = run(batch, waits, moves)
    assert ok and ticks > 5 and drift < .003


def test_an_exception_does_not_stall_the_batch(batch):
    def broken(slot):
        raise RuntimeError("boom")
    results = batch.run([broken, lambda slot: start(batch, slot)[0].steps],
                        lambda slot, work: dict(value=work(slot)))
    assert "boom" in results[0]["error"] and results[1]["value"] == 0


def test_cameras_locate_every_object_without_reading_truth(batch, monkeypatch):
    def look(slot):
        world, _ = start(batch, slot, sensor="camera")
        truth = {name: world._shape(name) for name in world._names()}
        steps, shape = batch.ticks, world._shape
        world._shape = lambda *_: pytest.fail("perception read simulator truth")
        seen = world.perceive()
        assert batch.ticks == steps          # taking pictures costs no simulated time
        world._shape = shape
        assert set(seen) == set(truth)
        return max(np.hypot(*(np.array(seen[n].center) - truth[n][2])) for n in truth)
    assert max(run(batch, look, look)) < .015


def test_open_ended_tasks(batch):
    def weigh(slot):
        world, _ = start(batch, slot, sensor="camera", challenge="weigh")
        skills = Skills(world, extended=True)
        skills.look()
        full = next(iter(world._challenge.expected))
        result = skills.pick(full)
        assert abs(result.data["weight_g"] - 300) < 50 and not result.data["likely_empty"]
        assert skills.put_down().ok and not world._success()
        skills.look()
        assert skills.pick(full).ok and skills.place(BASKET).ok
        for _ in range(10):
            world.step(SETTLE)
        return world._success()

    def change(slot):
        world, _ = start(batch, slot, challenge="change")
        skills = Skills(world, extended=True)
        skills.look()
        assert world.message() is None
        assert skills.pick(sorted(world._challenge.expected)[0]).ok
        return bool(world.message()) and world.message() is None

    def blocked(slot):
        world, _ = start(batch, slot, challenge="blocked")
        skills = Skills(world, extended=True)
        skills.look()
        result = skills.pick(next(iter(world._challenge.expected)))
        return result.code == "no_clear_grasp" and bool(result.data["blocked_by"])
    assert run(batch, weigh, change, blocked) == [True] * 3


def test_dropped_thin_boxes_stay_on_the_table(batch):
    """They used to be pushed out below a thin table top."""
    def drop(slot):
        world, _ = start(batch, slot)
        rng = np.random.default_rng(slot)
        for name in ("cream_cheese_1", "butter_1"):
            pose = batch.poses[slot, batch.names.index(name)]
            pose[2] += rng.uniform(.2, .3)
            pose[3:] = rng.normal(size=4)
            pose[3:] /= np.linalg.norm(pose[3:])
        batch._edits.append(("items", slot, batch.poses[slot].copy()))
        for _ in range(30):
            world.step(SETTLE)
        return min(world._shape(name)[0] for name in world._names())
    for _ in range(3):
        assert min(run(batch, *[drop] * 4)) > -.01


def test_diverged_environment_does_not_stop_the_others(batch):
    """Keep this test last: it ruins one environment."""
    ruined = []

    def work(slot):
        world, skills = start(batch, slot)
        if not ruined:
            ruined.append(slot)
            batch.robot.write_joint_velocity_to_sim_index(
                velocity=batch.robot.data.joint_vel.torch[[slot]] * float("nan"),
                env_ids=batch.torch.tensor([slot], device=batch.env.device))
        done = [skills.pick(n).ok and skills.place(BASKET).ok for n in world.goal]
        for _ in range(10):
            world.step(SETTLE)
        return slot, done, world._success()
    results = run(batch, *[work] * 4)
    assert batch.broken == set(ruined)
    assert len(results) == 4 and all(slot not in ruined and done == [True, True] and success for slot, done, success in results)
