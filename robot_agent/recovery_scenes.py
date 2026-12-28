"""Find layouts of our own in which something is in the way of the task, with a script instead of a language model.

A scene is kept if the skills report `blocked_by` at least once and the script, which clears the way by a fixed rule, still
reaches the official goal. So the skills can solve every scene, and a failure there is one of deciding (or of bad luck in the
physics). What the language models make of a scene plays no part in the choice.

Moving the object can make the instruction wrong: "the bowl next to the plate" is then the other bowl. The first version did
not notice that, so 30 of the 160 scenes in runs/recovery-test are of this kind. `--audit` finds them; new scenes are checked.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .sim import TABLETOP, Scenario, World, configure_libero
from .tabletop import TabletopSkills
from .tabletop_controls import plan


LANDMARKS = {"plate": "plate_1", "ramekin": "glazed_rim_porcelain_ramekin_1", "cookie box": "cookies_1", "cookies box": "cookies_1"}


def meant(instruction, centers):
    """The bowl that an instruction of the spatial suites describes, or None if it does not tell bowls apart by their place
    on the table. Same idea as `tabletop_agent.relations`: of two bowls, the one that is nearer."""
    text, bowls = instruction.lower(), [name for name in centers if "bowl" in name]
    far = lambda bowl, spot: float(np.linalg.norm(np.subtract(centers[bowl], spot)))
    beside = next((name for said, name in LANDMARKS.items() if f"next to the {said} " in text), None)
    if len(bowls) < 2:
        return None
    if "between the plate and the ramekin" in text:
        order = sorted(bowls, key=lambda b: far(b, centers[LANDMARKS["plate"]]) + far(b, centers[LANDMARKS["ramekin"]]))
        return order[-1] if "not between" in text else order[0]
    if beside:
        return min(bowls, key=lambda b: far(b, centers[beside]))
    return min(bowls, key=lambda b: far(b, (0, 0))) if "table center" in text else None


def described(world):
    """Where things stand, and whether the instruction still means the object of the goal."""
    centers = {name: [round(float(v), 3) for v in world._shape(name)[2]] for name in world._names()}
    target = world._env.parsed_problem["goal_state"][0][1]
    return dict(target=target, centers=centers, holds=meant(world.instruction, centers) in (None, target))


def audit(spec):
    configure_libero()
    world = World(Scenario(**{**spec, "sensor": "state"}))
    try:
        return dict(scene=spec, instruction=world.instruction, **described(world))
    finally:
        world.close()


def attempt(skills, steps):
    """Carry out a plan. Returns whether something was in the way, and whether every step worked in the end."""
    blocked, waiting, tries = [], list(steps), 0
    while waiting and tries < 25:
        name, *arguments = waiting[0]
        tries, held = tries + 1, skills.held
        result = getattr(skills, name)(*arguments)
        if result.ok:
            waiting.pop(0)
            continue
        first = (result.data.get("blocked_by") or [""])[0]
        blocked += [first] if first else []
        if first.startswith("inside_"):
            drawer = first[7:-7]
            inside = len(waiting) > 1 and waiting[1] == ("place", first)
            waiting = [("close_drawer", drawer)] + ([("pick", *arguments), ("place", "table"), ("open_drawer", drawer)] if inside else []) + waiting
        elif first:
            waiting = [("pick", first), ("place", "table")] + waiting
        elif result.code == "drawer_closed":
            waiting = [("place", "table"), ("open_drawer", arguments[0][7:-7]), ("pick", skills.held)] + waiting
        elif result.code == "lost_object" and name == "place":
            waiting = [("look",), ("pick", held)] + waiting
        else:
            skills.look()
    return blocked, not waiting


def scene(job):
    suite, task, seed, how = job
    configure_libero()
    spec = Scenario(suite, task, -1, seed=seed, challenge=how)
    world = World(Scenario(**{**asdict(spec), "sensor": "camera"}))
    if not world.events or not described(world)["holds"]:
        world.close()
        return dict(scene=asdict(spec), blocked=[], start=False, success=False)
    try:
        skills, start = TabletopSkills(world), world._success()
        skills.look()
        steps = plan(world, skills, "right", suite, task)
        blocked, finished = attempt(skills, steps)
        for _ in range(10):
            world.step([0, 0, 0, 0, 0, 0, -1.0])
        return dict(scene=asdict(spec), blocked=blocked, finished=finished, start=start, success=world._success())
    except Exception as error:
        return dict(scene=asdict(spec), error=repr(error), blocked=[], start=False, success=False)
    finally:
        world.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=150000)
    parser.add_argument("--seeds", type=int, default=4, help="layouts per task and kind of obstruction")
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--audit", type=Path, metavar="PROTOCOL", help="check the instructions of these scenes instead")
    args = parser.parse_args()
    if args.audit:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(audit, json.loads(args.audit.read_text())["scenes"]))
        print(sum(r["holds"] for r in rows), "of", len(rows), "instructions still mean the object of the goal")
        args.output.write_text(json.dumps(rows, indent=1), newline="\n")
        return
    # Left out: tasks about a drawer or the stove only. There the original model already clears the way in 101 of 102 cases.
    jobs = [(suite, task, args.first + 1000 * i + 10 * task + (how == "covered"), how) for suite in TABLETOP
            for task in (range(1, 9) if "goal" in suite else range(10))
            for i in range(args.seeds) for how in ("crowded", "covered")]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(scene, jobs))
    met = [r for r in rows if r["blocked"] and not r["start"]]
    kept = [r for r in met if r["success"]]
    for suite in TABLETOP:
        for how in ("crowded", "covered"):
            part, seen = ([r for r in some if r["scene"]["suite"] == suite and r["scene"]["challenge"] == how] for some in (kept, met))
            print(suite, how, f"blocked {len(seen)}, solved by the script {len(part)}", sorted({r["scene"]["task"] for r in part}))
    print("errors", [r["error"] for r in rows if "error" in r][:3])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(tried=len(rows), blocked=len(met), kept=kept), indent=1), newline="\n")


if __name__ == "__main__":
    main()
