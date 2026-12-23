"""Render randomised, automatically labelled scenes for the segmentation network."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .perception import CLASSES, LOOK_AT, VIEWS, CameraRig
from .sim import Scenario, World, configure_libero

TASKS = [("libero_object", t) for t in range(10)] + [("libero_10", t) for t in (0, 1, 7)]
STATES = range(10)      # evaluation uses later initial states


def shuffle_scene(env, rng, home, floor):
    """Scatter the objects, tip some over, drop some in the basket, perturb the arm."""
    from scipy.spatial.transform import Rotation
    sim, placed = env.sim, []
    names = list(env.objects_dict)
    names.sort(key=lambda n: not n.startswith("basket"))
    for name in names:
        joint = env.objects_dict[name].joints[-1]
        qpos = home[name].copy()
        basket = name.startswith("basket")
        for _ in range(100):
            spot = rng.uniform((-.30, -.36), (.22, .36))
            gap = .19 if basket else rng.uniform(.05, .10)
            if all(np.linalg.norm(spot - p) > gap + r for p, r in placed):
                break
        turn = Rotation.from_euler("z", rng.uniform(-.3, .3) if basket else rng.uniform(-np.pi, np.pi))
        if not basket and rng.random() < .15:
            turn = Rotation.from_euler("yz", (np.pi / 2, rng.uniform(-np.pi, np.pi)))
            qpos[2] += .05
        elif not basket and placed and rng.random() < .15:
            spot = placed[0][0] + rng.uniform(-.03, .03, 2)
            qpos[2] += .10
        rotation = turn * Rotation.from_quat(qpos[[4, 5, 6, 3]])
        qpos[:2], qpos[3:] = spot, rotation.as_quat()[[3, 0, 1, 2]]
        sim.data.set_joint_qpos(joint, qpos)
        placed.append((spot, .10 if basket else 0))
    arm = env.robots[0]._ref_joint_pos_indexes
    posture = sim.data.qpos[arm].copy()
    for _ in range(150):
        sim.step()
        sim.data.qpos[arm], sim.data.qvel[env.robots[0]._ref_joint_vel_indexes] = posture, 0
    sim.data.qpos[arm] = posture + rng.uniform(-.35, .35, len(posture))
    sim.forward()
    if rng.random() < .25:  # an object in the gripper
        name = names[rng.integers(1, len(names))]
        joint = env.objects_dict[name].joints[-1]
        qpos = np.array(sim.data.get_joint_qpos(joint))
        site = env.robots[0].eef_site_id
        qpos[:3] = sim.data.site_xpos[site] - (0, 0, .03)
        sim.data.set_joint_qpos(joint, qpos)
        sim.forward()


def scenes(job):
    seed, count = job
    configure_libero()
    rng = np.random.default_rng([77, seed])
    suite, task = TASKS[seed % len(TASKS)]
    world = World(Scenario(suite, task, int(rng.choice(STATES))))
    env, sim = world._env, world._env.sim
    model = sim.model._model
    floor = min(world._shape(n)[0] for n in env.objects_dict)
    home = {n: np.array(sim.data.get_joint_qpos(o.joints[-1])) for n, o in env.objects_dict.items()}
    qpos = np.array(sim.data.qpos)
    lookup = np.zeros(model.ngeom + 1, np.uint8)     # last entry: background id -1
    for name, item in env.objects_dict.items():
        body = sim.model.body_name2id(item.root_body)
        kind = name.rsplit("_", 1)[0]
        if kind in CLASSES:
            lookup[:-1][model.body_rootid[model.geom_bodyid] == body] = CLASSES.index(kind) + 1
    lights = model.light_diffuse.copy(), model.vis.headlight.diffuse.copy(), model.vis.headlight.ambient.copy()
    rig = CameraRig(sim, rng, floor)
    images, masks = [], []
    for _ in range(count):
        sim.data.qpos[:], sim.data.qvel[:] = qpos, 0
        shuffle_scene(env, rng, home, floor)
        for value, original in zip((model.light_diffuse, model.vis.headlight.diffuse,
                                    model.vis.headlight.ambient), lights):
            value[:] = original * rng.uniform(.6, 1.4)
        views = [(a + rng.normal(0, 4), e + rng.normal(0, 3), d + rng.normal(0, .04),
                  LOOK_AT[0] + rng.normal(0, .02), rng.normal(0, .02), floor) for a, e, d in VIEWS]
        for frame, ids in rig.capture(views, labels=True):
            geoms = np.where(ids[..., 1] == 5, ids[..., 0], -1)    # 5 = mjOBJ_GEOM
            images.append(frame.color)
            masks.append(lookup[geoms])
    rig.close()
    world.close()
    return np.stack(images), np.stack(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=52)
    parser.add_argument("--scenes", type=int, default=30, help="scenes per job")
    parser.add_argument("--workers", type=int, default=52)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(scenes, [(i, args.scenes) for i in range(args.jobs)]))
    images, masks = (np.concatenate(p) for p in zip(*parts))
    job = np.repeat(np.arange(args.jobs), 2 * args.scenes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, images=images, masks=masks, job=job)
    print(images.shape, "pixels per class", np.bincount(masks.ravel(), minlength=len(CLASSES) + 1))


if __name__ == "__main__":
    main()
