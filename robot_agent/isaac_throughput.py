"""Control steps per second of the Isaac Lab backend for one environment count."""

import argparse
import json
import subprocess
import time

import numpy as np

from .isaac_world import CONTROL_HZ, Batch, layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("envs", type=int)
    parser.add_argument("--ticks", type=int, default=60)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    batch = Batch(args.envs, args.device)
    base, rng = batch._target.copy(), np.random.default_rng(0)
    for env in range(args.envs):
        for name, (spot, yaw) in (layout(rng, batch.shapes) if env < 64 else {}).items():
            batch.poses[env, batch.names.index(name)] = batch.shapes[name].pose(spot, yaw)
    batch.poses[:] = batch.poses[np.arange(args.envs) % 64]        # 64 different layouts, repeated
    batch.write_items(batch.torch.arange(args.envs, device=batch.env.device), batch.poses)

    def advance(ticks):
        for _ in range(ticks):
            batch._target[:, :3] = base[:, :3] + rng.uniform((-.05, -.05, 0), (.05, .05, .05), (args.envs, 3))
            batch.tick()
    advance(15)                        # compile kernels and capture the graph
    start = time.perf_counter()
    advance(args.ticks)
    seconds = time.perf_counter() - start
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.splitlines()
    print("RATE", json.dumps(dict(
        envs=args.envs, control_hz=CONTROL_HZ, steps_per_second=round(args.envs * args.ticks / seconds, 1),
        ms_per_tick=round(1000 * seconds / args.ticks, 1), gpus=gpu)), flush=True)


if __name__ == "__main__":
    main()
