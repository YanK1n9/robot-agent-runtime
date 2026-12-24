"""Run a frozen protocol on the Isaac Lab backend: one GPU process, one thread per environment."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from .agent import ChatClient
from .evaluate import ARMS, expand
from .isaac_world import Batch, IsaacWorld
from .sim import Scenario
from .skills import Skills


class WaitingChat(ChatClient):
    """While the model answers, the other environments keep moving and this arm holds its pose."""

    def __init__(self, batch, slot):
        super().__init__()
        self.base_url = os.environ["LLM_BASE_URL"].split(",")[slot % len(os.environ["LLM_BASE_URL"].split(","))]
        self._batch, self._slot = batch, slot

    def __call__(self, messages, max_tokens=256):
        return self.away(super().__call__, messages, max_tokens)

    def away(self, call, *arguments):
        return self._batch.away(self._slot, call, *arguments)


def episode(batch, slot, arm, spec):
    start = time.time()
    world = IsaacWorld(batch, slot, Scenario(**spec))
    skills, chat = Skills(world), WaitingChat(batch, slot)
    trace = ARMS[arm](skills, chat)
    policy_steps = world.steps
    for _ in range(10):
        world.step([0, 0, 0, 0, 0, 0, -1.0])
    return dict(arm=arm, scenario=spec, instruction=world.instruction, success=world._success(),
                finished=trace.finished, expected=sorted(world._challenge.expected) if world._challenge else None,
                sim_steps=policy_steps, calls=trace.calls, faults=world.events, audits=world.audits,
                llm=dict(calls=chat.calls, prompt_tokens=chat.prompt_tokens,
                         completion_tokens=chat.completion_tokens, seconds=round(chat.seconds, 2)),
                wall_seconds=round(time.time() - start, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Folder holding protocol.json")
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    raw = (args.run / "protocol.json").read_bytes()
    protocol, digest = json.loads(raw), hashlib.sha256(raw).hexdigest()
    if os.environ["LLM_MODEL"] != protocol["model"]:
        raise ValueError("LLM_MODEL differs from the frozen protocol.")
    folder = args.run / "episodes"
    folder.mkdir(exist_ok=True)
    pending = [(arm, spec) for arm, spec in expand(protocol)
               if not (folder / f"{arm}-{Scenario(**spec).key()}.json").exists()]
    print(f"{len(pending)} episodes to run", flush=True)
    if not pending:
        return
    batch = Batch(min(args.envs, len(pending)), args.device,
                  cameras=any(spec.get("sensor") == "camera" for _, spec in pending))

    def work(slot, job):
        row = episode(batch, slot, *job) | dict(protocol_sha256=digest)
        path = folder / f"{job[0]}-{Scenario(**job[1]).key()}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(row, indent=1))
        temporary.rename(path)
        return row
    start = time.time()
    rows = batch.run(pending, work)
    errors = [row["error"] for row in rows if "error" in row]
    print(*errors, sep="\n")
    print(f"finished in {time.time() - start:.0f} s, {len(errors)} infrastructure failures", flush=True)
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
