"""Replay the tool calls of a saved episode and render them as an annotated video."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .sim import Scenario, World, configure_libero
from .skills import Skills

WIDTH, HEIGHT, PANEL, SIDE = 640, 480, 76, 240
PALETTE = np.array([(0, 0, 0), (66, 135, 245), (240, 220, 70), (90, 200, 120), (170, 90, 60), (240, 90, 60),
                    (220, 70, 160), (245, 160, 50), (90, 220, 230), (150, 100, 230), (250, 210, 40),
                    (150, 150, 150)], np.uint8)


def overlay(frame, mask):
    """What the segmentation network saw, tinted by predicted class."""
    image = np.where(mask[..., None] > 0, frame.color // 3 + PALETTE[mask] // 3 * 2, frame.color)
    return cv2.resize(image.astype(np.uint8), (SIDE, SIDE), interpolation=cv2.INTER_AREA)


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
    side = SIDE if world.sensor == "camera" else 0
    video = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 20, (WIDTH + side, HEIGHT + PANEL))
    lines = ["", ""]

    def frame():
        renderer.update_scene(data, args.camera, options)
        image = np.zeros((HEIGHT + PANEL, WIDTH + side, 3), np.uint8)
        image[:HEIGHT, :WIDTH] = renderer.render()[:, :, ::-1]
        if side and hasattr(world, "last_view"):
            for row, (view, mask) in enumerate(zip(*world.last_view)):
                image[row * SIDE:(row + 1) * SIDE, WIDTH:] = overlay(view, mask)[:, :, ::-1]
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
    skills = Skills(world, extended=bool(world.scenario.challenge))
    if world.scenario.challenge:
        lines[:] = [f"user: {world.instruction}", ""]
        for _ in range(50):
            frame()
    for call in saved["calls"]:
        name = call["tool"]
        lines[0] = f"agent: {name}({', '.join(call['arguments'].values()) if name != 'done' else ''})"
        if name == "done":
            lines[1] = f"goal reached: {world._success()}"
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
        news = world.message() if world.scenario.challenge else None
        if news:
            lines[:] = [f"user: {news}", ""]
            for _ in range(50):
                frame()
    video.release()
    print(args.output, "replayed", len(saved["calls"]), "calls")


if __name__ == "__main__":
    main()
