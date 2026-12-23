"""Replay the tool calls of a saved episode and render them as an annotated video."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .sim import Scenario, World, configure_libero
from .skills import Skills

WIDTH, HEIGHT, PANEL = 640, 480, 76


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera", default="agentview")
    parser.add_argument("--every", type=int, default=2)
    args = parser.parse_args()
    saved = json.loads(args.episode.read_text())
    configure_libero()
    world = World(Scenario(**saved["scenario"]))
    model, data = world._env.sim.model._model, world._env.sim.data._data
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0      # hide collision geometry
    video = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 20, (WIDTH, HEIGHT + PANEL))
    lines = ["", ""]

    def frame():
        renderer.update_scene(data, args.camera, options)
        image = np.zeros((HEIGHT + PANEL, WIDTH, 3), np.uint8)
        image[:HEIGHT] = renderer.render()[:, :, ::-1]
        for row, text in enumerate(lines):
            color = (110, 110, 255) if "failed" in text or "disturbance" in text else (235, 235, 235)
            cv2.putText(image, text, (12, HEIGHT + 30 + 30 * row), cv2.FONT_HERSHEY_SIMPLEX, .55,
                        color, 1, cv2.LINE_AA)
        video.write(image)

    original, count = world.step, [0]

    def step(action):
        before = len(world.events)
        original(action)
        if len(world.events) > before:
            lines[1] = f"injected disturbance: object {world.events[-1]['fault']}"
        count[0] += 1
        if count[0] % args.every == 0:
            frame()
    world.step = step
    skills = Skills(world)
    for call in saved["calls"]:
        name = call["tool"]
        lines[0] = f"agent: {name}({', '.join(call['arguments'].values()) if name != 'done' else ''})"
        if name == "done":
            lines[1] = f"official goal reached: {world._success()}"
            for _ in range(30):
                frame()
            break
        if name == "look":
            lines[1] = ""
        result = getattr(skills, name)(**call["arguments"])
        if (result.ok, result.code, world.steps) != (call["ok"], call["code"], call["sim_step"]):
            raise RuntimeError(f"Replay diverged at {call}")
        lines[1] = "ok" if result.ok else f"failed: {result.code}"
        for _ in range(12):
            frame()
    video.release()
    print(args.output, "replayed", len(saved["calls"]), "calls")


if __name__ == "__main__":
    main()
