"""Measure how many control steps per second parallel simulator processes sustain."""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from .sim import Scenario, World, configure_libero


def worker(index, barrier, seconds, results):
    configure_libero()
    world = World(Scenario("libero_object", index % 10, 0))
    rng = np.random.default_rng(index)
    barrier.wait()
    start, steps = time.perf_counter(), 0
    while time.perf_counter() - start < seconds:
        world.step(np.append(rng.uniform(-.3, .3, 6), -1))
        steps += 1
    results.put(steps / (time.perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 16, 32, 64])
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    context, rows = mp.get_context("spawn"), []
    for count in args.workers:
        barrier, results = context.Barrier(count), context.Queue()
        processes = [context.Process(target=worker, args=(i, barrier, args.seconds, results))
                     for i in range(count)]
        for process in processes:
            process.start()
        rates = [results.get(timeout=120) for _ in processes]
        for process in processes:
            process.join()
        rows.append(dict(workers=count, steps_per_second=round(sum(rates), 1)))
        rows[-1]["scaling"] = round(rows[-1]["steps_per_second"]
                                    / (rows[0]["steps_per_second"] / rows[0]["workers"] * count), 3)
        print(rows[-1], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        cpus=len(os.sched_getaffinity(0)), control_hz=20, load_before=os.getloadavg(), rows=rows), indent=2))


if __name__ == "__main__":
    main()
