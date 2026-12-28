"""Run a frozen protocol in parallel simulator processes and score it."""

import argparse
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import agent, hybrid, tabletop_agent
from .agent import ChatClient
from .sim import TABLETOP, Scenario, World, configure_libero
from .skills import Skills
from .tabletop import TabletopSkills

ARMS = {**agent.ARMS, **hybrid.ARMS}


def episode(job):
    arm, spec = job
    world = None
    start = time.time()
    try:
        configure_libero()
        world = World(Scenario(**spec))
        chat = ChatClient()
        if spec["suite"] in TABLETOP:
            skills, arms = TabletopSkills(world), tabletop_agent.ARMS
        else:
            skills, arms = Skills(world), ARMS
        trace = arms[arm](skills, chat)
        policy_steps = world.steps
        for _ in range(10):  # let released objects settle before scoring
            world.step([0, 0, 0, 0, 0, 0, -1.0])
        return dict(arm=arm, scenario=spec, instruction=world.instruction, success=world._success(),
                    finished=trace.finished, expected=sorted(world._challenge.expected) if world._challenge else None, sim_steps=policy_steps, calls=trace.calls,
                    faults=world.events, llm=dict(
                        calls=chat.calls, prompt_tokens=chat.prompt_tokens,
                        completion_tokens=chat.completion_tokens, seconds=round(chat.seconds, 2)),
                    wall_seconds=round(time.time() - start, 2))
    except Exception:
        return dict(arm=arm, scenario=spec, error=traceback.format_exc())
    finally:
        if world:
            world.close()


def expand(protocol):
    jobs = [(arm, dict(scene, **condition)) for scene in protocol.get("scenes", []) for condition in protocol["conditions"].values()
            for arm in protocol["arms"]]
    for suite, tasks in protocol.get("tasks", {}).items():
        for task in tasks:
            for state in protocol["states"]:
                for seed in protocol.get("seeds") or [protocol["seed"]]:
                    for condition in protocol["conditions"].values():
                        spec = dict(suite=suite, task=task, state=state, seed=seed, **condition)
                        jobs += [(arm, spec) for arm in protocol["arms"]]
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Folder holding protocol.json")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    raw = (args.run / "protocol.json").read_bytes()
    protocol = json.loads(raw)
    if os.environ["LLM_MODEL"] != protocol["model"]:
        raise ValueError("LLM_MODEL differs from the frozen protocol.")
    folder = args.run / "episodes"
    folder.mkdir(exist_ok=True)
    pending = []
    for arm, spec in expand(protocol):
        path = folder / f"{arm}-{Scenario(**spec).key()}.json"
        if not path.exists():
            pending.append((path, (arm, spec)))
    print(f"{len(pending)} episodes to run", flush=True)
    failed = 0
    # Workers are not recycled: max_tasks_per_child hung the pool once every worker hit its limit.
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(episode, job): path for path, job in pending}
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            row["protocol_sha256"] = hashlib.sha256(raw).hexdigest()
            if "error" in row:
                failed += 1
                print(row["error"], flush=True)
                continue
            temporary = futures[future].with_suffix(".tmp")
            temporary.write_text(json.dumps(row, indent=1))
            temporary.rename(futures[future])
            if count % 50 == 0:
                print(f"{count}/{len(pending)}", flush=True)
    print(f"finished, {failed} infrastructure failures", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
