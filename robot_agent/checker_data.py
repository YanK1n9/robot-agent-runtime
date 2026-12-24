"""Automatically labelled pictures for the completion checker, from random final scenes in Isaac Lab.

No robot policy is involved: objects are dropped into the basket or knocked over, physics settles
them, and the simulator says what ended up inside.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .challenges import SPOKEN, contents
from .checker import sample_case, sample_contents
from .isaac_world import BASKET, OBJECTS, Batch, IsaacWorld
from .sim import Scenario
from .skills import Skills

NAMES = {spoken: name for name, spoken in SPOKEN.items()}
WAIT = [0, 0, 0, 0, 0, 0, -1.0]


def arrange(world, rng, inside, far):
    """Drop the chosen objects over the basket, one above the other, and disturb some others."""
    from scipy.spatial.transform import Rotation
    batch, slot = world.batch, world.slot
    center = world._shape(BASKET)[2]
    poses = batch.poses[slot].copy()

    def tilt(pose, angle):
        axis = rng.normal(size=3)
        pose[3:] = (Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)) * Rotation.from_quat(pose[3:])).as_quat()
    for level, spoken in enumerate(rng.permutation(inside)):
        name = NAMES[str(spoken)]
        pose = batch.shapes[name].pose(center + rng.uniform(-.035, .035, 2), rng.uniform(0, 2 * np.pi), .10 + .17 * level)
        tilt(pose, rng.choice([.1, 1.5]) * rng.random())
        poses[batch.names.index(name)] = pose
    if far:
        poses[batch.names.index(NAMES[far]), :2] = rng.uniform(.30, .33), rng.uniform(-.20, 0)
    for name in OBJECTS:      # knocked over, or lying right beside the basket
        if SPOKEN[name] not in inside and SPOKEN[name] != far and rng.random() < .12:
            pose = poses[batch.names.index(name)]
            if rng.random() < .5:
                pose[:2] = center + (rng.uniform(-.12, .12), -rng.uniform(.13, .17))
            pose[2] += .06
            tilt(pose, rng.uniform(.8, 1.6))
    batch._edits.append(("items", slot, poses))
    for _ in range(45):
        world.step(WAIT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("first", type=int, help="first layout seed; experiments use layouts below 1000")
    parser.add_argument("count", type=int)
    parser.add_argument("--envs", type=int, default=64)
    args = parser.parse_args()
    import cv2
    (args.output / "pictures").mkdir(parents=True, exist_ok=True)
    batch, start = Batch(args.envs, cameras=True), time.time()

    def work(slot, state):
        rng = np.random.default_rng([4711, state])
        case = sample_case(rng)
        world = IsaacWorld(batch, slot, Scenario("isaac", 0, state, sensor="camera"))
        arrange(world, rng, sample_contents(rng, case["wanted"]), case["far"])
        skills = Skills(world, extended=True)
        rows = skills.look().data["objects"]
        for i, frame in enumerate(world.last_view[0]):
            cv2.imwrite(str(args.output / "pictures" / f"{state}-{i}.png"), frame.color[:, :, ::-1])
        return case | dict(state=state, inside=sorted(SPOKEN[n] for n in contents(world)),
                           mapped=sorted(SPOKEN[n] for n, row in rows.items() if row.get("inside") and n in SPOKEN))
    rows = batch.run(range(args.first, args.first + args.count), work)
    errors = [row["error"] for row in rows if "error" in row]
    rows = [row for row in rows if "error" not in row]
    with open(args.output / f"cases-{args.first}.jsonl", "w") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    print(*errors[:2], sep="\n")
    print(f"DATA {len(rows)} scenes, {len(errors)} errors, {time.time() - start:.0f} s, done "
          f"{np.mean([r['inside'] == r['wanted'] for r in rows]):.2f}, map agrees with truth "
          f"{np.mean([r['inside'] == r['mapped'] for r in rows]):.3f}", flush=True)


if __name__ == "__main__":
    main()
