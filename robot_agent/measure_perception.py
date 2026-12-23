"""Compare camera percepts with simulator truth on a range of initial states."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .render_training import TASKS
from .sim import Scenario, World, configure_libero
from .skills import Skills

COLUMNS = ("xy_mm", "top_mm", "bottom_mm", "narrow_mm", "long_mm")


def measure(scene):
    configure_libero()
    world = World(Scenario(*scene, sensor="camera"))
    skills = Skills(world)
    skills.look()
    rows, missed = [], []
    for name in world._env.objects_dict:
        bottom, top, center, narrow, long, _ = world._shape(name)
        seen = skills.map.get(name)
        if seen is None:
            missed.append((*scene, name))
            continue
        rows.append([1000 * float(v) for v in (
            np.hypot(*(np.array(seen.center) - center)), seen.top - top, seen.bottom - bottom,
            seen.narrow - narrow, seen.long - long)])
    false = [(*scene, name) for name in skills.map if name not in world._env.objects_dict]
    world.close()
    return rows, missed, false


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", type=int, nargs=2, help="first state and one past the last")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scenes = [(suite, task, state) for suite, task in TASKS for state in range(*args.states)]
    with ProcessPoolExecutor(min(26, os.cpu_count())) as pool:
        parts = list(pool.map(measure, scenes))
    errors = np.array([row for part in parts for row in part[0]])
    report = dict(states=args.states, scenes=len(scenes), located=len(errors),
                  missed=sum((p[1] for p in parts), []), false=sum((p[2] for p in parts), []),
                  absolute_error={name: dict(median=round(float(np.median(column)), 1),
                                             p95=round(float(np.percentile(column, 95)), 1),
                                             max=round(float(column.max()), 1))
                                  for name, column in zip(COLUMNS, abs(errors).T)})
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
