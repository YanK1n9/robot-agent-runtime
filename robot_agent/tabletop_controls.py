"""Negative controls for the goal and spatial suites, and the skill ceiling: scripted plans without a language model.

idle: only look. wrong: carry out another task of the same suite (goal) or move the other bowl (spatial).
right: the plan that the task asks for, with a simple rule that clears blocking objects.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .sim import TABLETOP, Scenario, World, configure_libero
from .tabletop import TabletopSkills

STATES = (3, 17, 31, 44)
BOWL, PLATE, CHEESE, BOTTLE = "akita_black_bowl_1", "plate_1", "cream_cheese_1", "wine_bottle_1"


def move(item, target):
    return [("pick", item), ("place", target)]


def drawer(item):
    return [("open_drawer", "top"), ("look",), *move(item, "inside_top_drawer")]


PLANS = dict(
    libero_goal_swap=[[("open_drawer", "middle")], drawer(BOWL), move(PLATE, "stove_front"), move(BOWL, PLATE), move(BOWL, "stove"),
                      move(BOWL, "on_top_of_cabinet"), move(CHEESE, BOWL), move(BOTTLE, "wine_rack"),
                      move(BOTTLE, "on_top_of_cabinet"), [("turn_stove", "on")]],
    libero_goal_task=[[("open_drawer", "bottom")], drawer(CHEESE), move(CHEESE, "stove_front"), move(BOTTLE, PLATE), move(PLATE, "stove"),
                      move(PLATE, "on_top_of_cabinet"), move(BOTTLE, BOWL), move(CHEESE, "wine_rack"), move(BOTTLE, BOWL),
                      [("turn_stove", "off")]])


def plan(world, skills, mode, suite, task):
    if suite in PLANS:
        return PLANS[suite][task if mode == "right" else (task + 3) % 10]
    # Which bowl is meant comes from the simulator here. The agent has to find out from the instruction.
    env = world._env
    body = env.objects_dict[env.parsed_problem["goal_state"][0][1]].root_body
    spot = env.sim.data.body_xpos[env.sim.model.body_name2id(body)]
    bowls = sorted((n for n in skills.map if "bowl" in n),
                   key=lambda n: np.linalg.norm(np.array([*skills.map[n].center, skills.map[n].bottom]) - spot))
    return move(bowls[0 if mode == "right" else -1], PLATE)


def episode(job):
    mode, suite, task, state = job
    configure_libero()
    world = World(Scenario(suite, task, state, seed=0, sensor="camera"))
    skills = TabletopSkills(world)
    skills.look()
    row = dict(mode=mode, suite=suite, task=task, state=state, instruction=world.instruction, start=world._success())
    if mode != "idle":
        steps = plan(world, skills, mode, suite, task)
        for name, *arguments in steps:
            result = getattr(skills, name)(*arguments)
            for blocker in result.data.get("blocked_by", []):
                if blocker in skills.map and skills.pick(blocker).ok:
                    skills.place("table")
            if result.data.get("blocked_by"):
                skills.look()
                result = getattr(skills, name)(*arguments)
            if not result.ok:
                break
        row.update(plan=steps, carried_out=result.ok)
    for _ in range(10):
        world.step([0, 0, 0, 0, 0, 0, -1.0])
    row["success"] = world._success()
    world.close()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    jobs = [(mode, suite, task, state) for mode in ("idle", "wrong", "right") for suite in TABLETOP for task in range(10)
            for state in STATES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(episode, jobs))
    summary = {mode: {key: sum(bool(r.get(key)) for r in rows if r["mode"] == mode)
                      for key in ("start", "carried_out", "success")} for mode in ("idle", "wrong", "right")}
    args.output.write_text(json.dumps(dict(episodes_per_mode=len(jobs) // 3, summary=summary, rows=rows), indent=1) + "\n")
    print(summary)
