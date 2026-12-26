"""Render randomised, automatically labelled scenes of the table with a cabinet, a stove and a wine rack."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .perception import CameraRig
from .sim import TABLETOP, Scenario, World, configure_libero
from .tabletop_perception import CLASSES, TABLE, VIEWS, lookup

SIZES = dict(akita_black_bowl=.056, plate=.07, cream_cheese=.045, wine_bottle=.025, cookies=.05,
             glazed_rim_porcelain_ramekin=.045)


def shuffle_scene(env, rng, home):
    """New places for fixtures and objects, drawers and knob in any position, a random arm posture."""
    from scipy.spatial.transform import Rotation
    sim, placed = env.sim, []
    model, data = sim.model._model, sim.data

    def free(radius):
        for _ in range(200):
            spot = rng.uniform((-.42, -.36), (.22, .36))
            if all(np.linalg.norm(spot - p) > radius + r for p, r in placed):
                break
        placed.append((spot, radius))
        return spot

    surfaces = []
    for name in sorted(env.fixtures_dict):
        if name == "main_table":
            continue
        body = sim.model.body_name2id(env.fixtures_dict[name].root_body)
        position, quaternion = home[name]
        spot = free(dict(wooden_cabinet_1=.15, flat_stove_1=.15, wine_rack_1=.13)[name])
        turn = Rotation.from_euler("z", rng.choice([0, np.pi / 2, np.pi, -np.pi / 2]) + rng.normal(0, .3))
        offset = turn.apply((.15, 0, 0))[:2] if "stove" in name else np.zeros(2)       # the burner, not the origin
        model.body_pos[body] = (*(spot - offset), position[2])
        model.body_quat[body] = (turn * Rotation.from_quat(np.roll(quaternion, -1))).as_quat()[[3, 0, 1, 2]]
        if name == "wooden_cabinet_1":
            surfaces.append((spot, 1.128))
        elif name == "flat_stove_1":
            surfaces.append((spot, .930))
    for name, item in env.fixtures_dict.items():
        for joint in item.joints:
            low, high = model.jnt_range[sim.model.joint_name2id(joint)]
            data.set_joint_qpos(joint, rng.uniform(low, high) if rng.random() < .4 else 0.0)
    for name in rng.permutation(sorted(env.objects_dict)):
        joint, qpos = env.objects_dict[name].joints[-1], home[name].copy()
        kind = name.rsplit("_", 1)[0]
        turn = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
        choice = rng.random()
        if surfaces and choice < .3:
            spot, height = surfaces[rng.integers(len(surfaces))]
            spot = spot + rng.uniform(-.03, .03, 2)
            qpos[2] += height - TABLE + .005
        elif placed and choice < .38 and "plate" not in kind:      # on top of whatever is there
            spot = placed[rng.integers(len(placed))][0] + rng.uniform(-.02, .02, 2)
            qpos[2] += .26
        else:
            spot = free(SIZES[kind])
        if rng.random() < .1:
            turn = Rotation.from_euler("yz", (np.pi / 2, rng.uniform(-np.pi, np.pi)))
            qpos[2] += .06
        qpos[:2] = spot
        qpos[3:] = (turn * Rotation.from_quat(qpos[[4, 5, 6, 3]])).as_quat()[[3, 0, 1, 2]]
        data.set_joint_qpos(joint, qpos)
    arm = env.robots[0]._ref_joint_pos_indexes
    posture = data.qpos[arm].copy()
    for _ in range(150):
        sim.step()
        data.qpos[arm], data.qvel[env.robots[0]._ref_joint_vel_indexes] = posture, 0
    data.qpos[arm] = posture + rng.uniform(-.35, .35, len(posture))
    sim.forward()
    if rng.random() < .3:      # an object in the gripper
        name = sorted(env.objects_dict)[rng.integers(len(env.objects_dict))]
        joint = env.objects_dict[name].joints[-1]
        qpos = np.array(data.get_joint_qpos(joint))
        qpos[:3] = data.site_xpos[env.robots[0].eef_site_id] + (rng.uniform(-.05, .05), rng.uniform(-.05, .05), -.04)
        data.set_joint_qpos(joint, qpos)
        sim.forward()


def scenes(job):
    seed, count = job
    configure_libero()
    rng = np.random.default_rng([78, seed])
    # Layouts of our own (state -1); the official initial states are never rendered.
    world = World(Scenario(TABLETOP[seed % len(TABLETOP)], seed // len(TABLETOP) % 10, -1, seed=140000 + seed))
    env, sim = world._env, world._env.sim
    model = sim.model._model
    home = {n: np.array(sim.data.get_joint_qpos(o.joints[-1])) for n, o in env.objects_dict.items()}
    for item in env.objects_dict:
        home[item][2] = min(home[item][2], .93)
    for name, item in env.fixtures_dict.items():
        if name != "main_table":
            body = sim.model.body_name2id(item.root_body)
            home[name] = model.body_pos[body].copy(), model.body_quat[body].copy()
    qpos, table = np.array(sim.data.qpos), lookup(sim)
    lights = model.light_diffuse.copy(), model.vis.headlight.diffuse.copy(), model.vis.headlight.ambient.copy()
    rig = CameraRig(sim, rng, TABLE)
    images, masks = [], []
    for _ in range(count):
        sim.data.qpos[:], sim.data.qvel[:] = qpos, 0
        shuffle_scene(env, rng, home)
        for value, original in zip((model.light_diffuse, model.vis.headlight.diffuse,
                                    model.vis.headlight.ambient), lights):
            value[:] = original * rng.uniform(.6, 1.4)
        views = [(a + rng.normal(0, 4), e + rng.normal(0, 3), d + rng.normal(0, .04), x + rng.normal(0, .02),
                  y + rng.normal(0, .02), z) for a, e, d, x, y, z in VIEWS]
        for frame, ids in rig.capture(views, labels=True):
            images.append(frame.color)
            masks.append(table[np.where(ids[..., 1] == 5, ids[..., 0], -1)])      # 5 = mjOBJ_GEOM
    rig.close()
    world.close()
    return np.stack(images), np.stack(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=80)
    parser.add_argument("--scenes", type=int, default=30, help="scenes per job")
    parser.add_argument("--workers", type=int, default=56)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(scenes, [(i, args.scenes) for i in range(args.jobs)]))
    images, masks = (np.concatenate(p) for p in zip(*parts))
    job = np.repeat(np.arange(args.jobs), len(VIEWS) * args.scenes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, images=images, masks=masks, job=job)
    print(images.shape, "pixels per class", np.bincount(masks.ravel(), minlength=len(CLASSES) + 1))


if __name__ == "__main__":
    main()
