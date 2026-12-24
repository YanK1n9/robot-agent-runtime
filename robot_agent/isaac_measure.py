"""Compare camera percepts with simulator truth on Isaac Lab layouts."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import isaac_world
from .isaac_world import PAIRS, Batch, IsaacWorld
from .measure_perception import COLUMNS
from .sim import Scenario
from .skills import Skills


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", type=int, nargs=2, help="first layout seed and one past the last")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pictures", type=Path, help="also save the first scene's pictures here")
    args = parser.parse_args()
    scenes = [(task, state) for task in range(len(PAIRS)) for state in range(*args.states)]
    batch = Batch(min(36, len(scenes)), cameras=True)

    def work(slot, scene):
        world = IsaacWorld(batch, slot, Scenario("isaac", *scene, sensor="camera"))
        skills = Skills(world)
        skills.look()
        rows, missed = [], []
        for name in world._names():
            bottom, top, center, narrow, long, _ = world._shape(name)
            seen = skills.map.get(name)
            if seen is None:
                missed.append((*scene, name))
                continue
            rows.append([1000 * float(v) for v in (
                np.hypot(*(np.array(seen.center) - center)), seen.top - top, seen.bottom - bottom,
                seen.narrow - narrow, seen.long - long)])
        if args.pictures and scene == scenes[0]:
            import cv2
            from .demo import PALETTE
            frames, masks = world.last_view
            cv2.imwrite(str(args.pictures), np.vstack([np.hstack([
                f.color, PALETTE[m], np.repeat((np.clip(f.depth, 0, 2) * 127).astype(np.uint8)[..., None], 3, 2)])
                for f, m in zip(frames, masks)])[:, :, ::-1])
        return dict(rows=rows, missed=missed, false=[(*scene, n) for n in skills.map if n not in world._names()])
    parts = batch.run(scenes, work)
    for part in parts:
        if "error" in part:
            raise SystemExit(part["error"])
    errors = np.array([row for part in parts for row in part["rows"]])
    report = dict(weights=str(isaac_world.SEGMENTER), states=args.states, scenes=len(scenes), located=len(errors),
                  missed=sum((p["missed"] for p in parts), []), false=sum((p["false"] for p in parts), []),
                  absolute_error={name: dict(median=round(float(np.median(column)), 1),
                                             p95=round(float(np.percentile(column, 95)), 1),
                                             max=round(float(column.max()), 1))
                                  for name, column in zip(COLUMNS, abs(errors).T)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
