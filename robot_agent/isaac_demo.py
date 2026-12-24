"""Film nine closed-loop episodes that run side by side in one Isaac Lab simulation."""

import argparse
import time

import cv2
import numpy as np

from .evaluate import ARMS
from .isaac_evaluate import WaitingChat
from .isaac_world import Batch, IsaacWorld
from .sim import Scenario
from .skills import Skills

WIDTH, HEIGHT, BAR, GRID = 416, 312, 40, 3
FAULTS = ("none", "moved", "dropped")
OPEN = ("change", "blocked", "fallback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--arm", default="closed_full")
    parser.add_argument("--open", action="store_true", help="film open-ended tasks with camera perception")
    parser.add_argument("--state", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=45)
    args = parser.parse_args()
    count = GRID * GRID
    batch = Batch(count, cameras=args.open, film=(WIDTH, HEIGHT))
    camera = batch.env.scene["film"]
    eyes = batch.origins + batch.torch.tensor([1.05, 0.0, .85], device=batch.env.device)
    camera.set_world_poses_from_view(eyes, batch.origins + batch.torch.tensor([-.10, .02, .05], device=batch.env.device))
    lines = [["", ""] for _ in range(count)]
    frames, moving = [], [0]

    def film():
        if not any(state == "submitted" for state in batch._state.values()):
            return
        moving[0] += 1
        if moving[0] % 2:
            return
        shots = camera.data.output["rgb"].torch[..., :3].cpu().numpy().astype(np.uint8)
        tiles = []
        for shot, (top, bottom) in zip(shots, lines):
            tile = np.zeros((HEIGHT + BAR, WIDTH, 3), np.uint8)
            tile[:HEIGHT] = shot[:, :, ::-1]
            for row, text in enumerate((top, bottom)):
                color = (110, 110, 255) if "failed" in text else (120, 230, 120) if "True" in text else (235, 235, 235)
                cv2.putText(tile, text, (6, HEIGHT + 15 + 18 * row), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)
            tiles.append(tile)
        frames.append(np.vstack([np.hstack(tiles[i:i + GRID]) for i in range(0, count, GRID)]))
    batch.after_tick = film

    class Narrated(Skills):
        def __getattribute__(self, name):
            value = super().__getattribute__(name)
            if name not in ("look", "pick", "place", "put_down"):
                return value

            def call(**arguments):
                lines[self.world.slot][:] = f"{name}({', '.join(arguments.values())})", ""
                result = value(**arguments)
                lines[self.world.slot][1] = "ok" if result.ok else f"failed: {result.code}"
                return result
            return call

    def work(slot, kind):
        extra = dict(sensor="camera", challenge=kind) if args.open else dict(fault=kind)
        world = IsaacWorld(batch, slot, Scenario("isaac", slot % 3, args.state + slot // 3, **extra))
        deliver = world.message

        def message():
            text = deliver()
            if text:
                lines[slot][:] = f"user: {text}", ""
                for _ in range(30):
                    batch.submit(slot, batch._target[slot].copy())      # time to read; the arm holds still
            return text
        world.message = message
        lines[slot][:] = f"user: {world.instruction}", ""
        for _ in range(40):
            batch.submit(slot, batch._target[slot].copy())
        ARMS[args.arm](Narrated(world), WaitingChat(batch, slot))
        for _ in range(10):
            world.step([0, 0, 0, 0, 0, 0, -1.0])
        lines[slot][:] = f"task: {kind}" if args.open else f"disturbance: {kind}", f"goal reached: {world._success()}"
        print(slot, kind, world._success(), flush=True)
        return {}
    start = time.time()
    for row in batch.run([(OPEN if args.open else FAULTS)[i // GRID] for i in range(count)], work):
        print(row.get("error", ""), end="")
    keep = frames[::max(1, int(np.ceil(len(frames) / (args.max_seconds * 20))))]
    keep += keep[-1:] * 40
    video = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 20, keep[0].shape[1::-1])
    for frame in keep:
        video.write(frame)
    video.release()
    print(f"{len(keep)} frames from {batch.ticks} ticks in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
