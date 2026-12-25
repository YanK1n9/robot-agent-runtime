"""Negative controls for the LIBERO-PRO run: does the success check reward doing nothing, or moving the wrong object?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .control import OPEN
from .sim import LIBERO_PRO, PRO_TASKS, Scenario, World, configure_libero
from .skills import Skills

STATES = (3, 17, 31, 44)


def episode(job):
    mode, suite, task, state = job
    configure_libero()
    world = World(Scenario(suite, task, state, seed=0, sensor="camera"))
    skills = Skills(world)
    skills.look()
    target = next(f"{name}_1" for name in PRO_TASKS if name.replace("_", " ") in world.instruction)
    others = [name for name in world._env.objects_dict if name not in (target, "basket_1")]
    row = dict(mode=mode, suite=suite, task=task, state=state, instruction=world.instruction, start=world._success())
    if mode != "idle":
        row["moved"] = target if mode == "right" else others[state % len(others)]
        row["placed"] = skills.pick(row["moved"]).ok and skills.place("basket_1").ok
    for _ in range(10):
        world.step([0, 0, 0, 0, 0, 0, OPEN])
    row["success"] = world._success()
    world.close()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    jobs = [(mode, suite, task, state) for mode in ("idle", "wrong", "right")
            for suite in LIBERO_PRO for task in range(len(PRO_TASKS)) for state in STATES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(episode, jobs))
    summary = {mode: {key: sum(bool(r.get(key)) for r in rows if r["mode"] == mode)
                      for key in ("start", "placed", "success")} for mode in ("idle", "wrong", "right")}
    args.output.write_text(json.dumps(dict(episodes_per_mode=len(jobs) // 3, summary=summary, rows=rows), indent=1) + "\n")
    print(summary)
