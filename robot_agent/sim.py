"""LIBERO world: noisy perception, robot sensors and fault injection.

Objects are located either from simulator state plus noise ("state") or from two
rendered RGB-D cameras ("camera", see perception.py).

Only `perceive`, `proprio` and `step` are meant for the skills. Everything that
reads simulator truth starts with an underscore and is reserved for the sensor
model, the fault injector and the final evaluator.
"""

import contextlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

SETTLE_STEPS = 10
LIBERO_PRO = ("libero_object_swap", "libero_object_task")      # see fetch_libero_pro.py
PRO_TASKS = ("alphabet_soup", "bbq_sauce", "butter", "chocolate_pudding", "cream_cheese", "ketchup", "milk",
             "orange_juice", "salad_dressing", "tomato_sauce")


def configure_libero():
    """Point LIBERO at local assets without its interactive first-run prompt."""
    assets = os.environ.get("LIBERO_ASSETS")
    if not assets:
        raise RuntimeError("Set LIBERO_ASSETS to the LIBERO assets directory.")
    root = Path(metadata.distribution("hf-libero").locate_file("libero/libero"))
    folder = Path(tempfile.gettempdir()) / f"robot-agent-libero-{os.getpid()}"
    folder.mkdir(exist_ok=True)
    (folder / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"), "datasets": str(folder), "assets": assets,
    }))
    os.environ["LIBERO_CONFIG_PATH"] = str(folder)
    from libero import libero
    libero._assets_path_cache = assets


@dataclass(frozen=True)
class Percept:
    """What a pose estimator would report for one object (metres, radians)."""
    name: str
    center: tuple      # x, y of the footprint centre
    bottom: float
    top: float
    narrow: float      # smallest horizontal width
    long: float        # width perpendicular to it
    axis: float        # direction of the narrow width, in the horizontal plane


@dataclass(frozen=True)
class Proprio:
    position: np.ndarray
    rotation: np.ndarray
    opening: float     # distance between the two finger pads' joints
    force: np.ndarray  # wrist force sensor


@dataclass(frozen=True)
class Scenario:
    suite: str
    task: int
    state: int
    seed: int = 0
    noise_mm: float = 0.0
    fault: str = "none"   # none | moved | dropped
    sensor: str = "state"   # state | camera
    challenge: str = ""     # see challenges.py; empty for the original LIBERO goal
    wording: str = "dev"    # dev | test

    def key(self):
        name = f"{self.suite}-{self.task}-{self.state}-s{self.seed}-n{self.noise_mm:g}-{self.fault}"
        if self.sensor != "state":
            name += f"-{self.sensor}"
        return f"{name}-{self.challenge}-{self.wording}" if self.challenge else name


def bounding_footprint(points):
    """Bottom, top, centre, narrow width, long width and narrow axis of a point set."""
    angles = np.linspace(0, np.pi, 36, endpoint=False)
    spans = points[:, :2] @ np.array([np.cos(angles), np.sin(angles)])
    widths = np.ptp(spans, axis=0)
    best = int(np.argmin(widths))
    across = (best + 18) % 36
    mid = (spans.min(0) + spans.max(0)) / 2
    u = np.array([np.cos(angles[best]), np.sin(angles[best])])
    v = np.array([np.cos(angles[across]), np.sin(angles[across])])
    return (points[:, 2].min(), points[:, 2].max(), mid[best] * u + mid[across] * v,
            widths[best], widths[across], angles[best])


class World:
    def __init__(self, scenario):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv
        import torch

        self.scenario = scenario
        if scenario.suite in LIBERO_PRO:
            # The file names keep the original task; the perturbed instruction is only inside the file.
            root, stem = Path(os.environ["LIBERO_PRO"]), f"pick_up_the_{PRO_TASKS[scenario.task]}_and_place_it_in_the_basket"
            bddl = root / "bddl_files" / scenario.suite / f"{stem}.bddl"
            initial = root / "init_files" / scenario.suite / f"{stem}.pruned_init"
            self.instruction = re.search(r"\(:language ([^)]*)\)", bddl.read_text())[1].strip()
        else:
            with contextlib.redirect_stdout(None):
                suite = benchmark.get_benchmark_dict()[scenario.suite]()
            spec = suite.get_task(scenario.task)
            self.instruction = spec.language
            bddl = Path(get_libero_path("bddl_files")) / spec.problem_folder / spec.bddl_file
            initial = Path(get_libero_path("init_states")) / spec.problem_folder / spec.init_states_file
        self._wrapper = ControlEnv(
            bddl_file_name=str(bddl), horizon=100_000,
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        self._wrapper.seed(scenario.seed)
        if scenario.state < 0:      # a layout of our own, drawn from the regions in the task file; for development
            np.random.seed(scenario.seed)
        self._wrapper.reset()
        if scenario.state >= 0:
            self._wrapper.set_init_state(torch.load(initial, weights_only=False)[scenario.state])
        self._env = self._wrapper.env
        self._rng = np.random.default_rng(
            [scenario.seed, scenario.task, max(scenario.state, 0), int(scenario.noise_mm * 10)])
        self.sensor = scenario.sensor
        self._rig = None
        self._fault_used = False
        self._drop_in = None
        self._drop_left = 0
        self.steps = 0
        self.events, self.audits = [], []
        self._message = None
        self._challenge = None
        if scenario.challenge:
            from .challenges import Challenge
            self._challenge = Challenge(self, scenario.challenge, scenario.wording)
            self.instruction = self._challenge.instruction
        for _ in range(SETTLE_STEPS):
            self.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
        self.steps = 0

    def close(self):
        if self._rig:
            self._rig.close()
        self._wrapper.close()

    # ---- interface available to the skills -------------------------------

    def step(self, action):
        action = np.array(action, dtype=float)
        if self._drop_in is not None:
            self._drop_in -= 1
            if self._drop_in == 0:
                self._drop_in, self._drop_left = None, 12
                self.events.append(dict(step=self.steps, fault="dropped"))
        if self._drop_left:
            self._drop_left -= 1
            action[-1] = -1.0
        self._apply(action)
        self.steps += 1

    def _apply(self, action):
        self._obs, *_ = self._wrapper.step(action)

    def proprio(self):
        from scipy.spatial.transform import Rotation
        return Proprio(
            position=np.array(self._obs["robot0_eef_pos"]),
            rotation=Rotation.from_quat(self._obs["robot0_eef_quat"]).as_matrix(),
            opening=float(np.abs(self._obs["robot0_gripper_qpos"]).sum()),
            force=np.array(self._env.robots[0].ee_force))

    def perceive(self):
        """One detection per movable object or container that the sensor can see."""
        if self.sensor == "camera":
            return self._perceive_with_cameras()
        sigma = self.scenario.noise_mm / 1000
        found = {}
        for name in self._names():
            low, high, center, narrow, long, axis = self._shape(name)
            dx, dy, dz = self._rng.normal(0, 1, 3) * (sigma, sigma, sigma / 3)
            found[name] = Percept(name, (center[0] + dx, center[1] + dy), low + dz, high + dz,
                                  narrow, long, axis)
        return found

    def _perceive_with_cameras(self):
        from . import perception
        if self._rig is None:
            # The cameras aim at the table; mounting them is the only use of its true height.
            height = 0.43 if self.scenario.suite == "libero_10" else 0.0
            self._rig = perception.CameraRig(self._env.sim, self._rng, height)
            self._segmenter = perception.Segmenter(os.environ.get("SEGMENTER", "models/segmenter.pt"))
        frames = self._rig.capture()
        masks = self._segmenter([frame.color for frame in frames])
        self.last_view = frames, masks       # kept for the demo video
        return perception.locate(frames, masks)

    def notify(self, phase, name):
        """Tell the fault injector which phase started. Returns nothing to the caller."""
        if phase == "lifted" and self._challenge:
            self._message = self._challenge.on_lift() or self._message
        if self._fault_used:
            return
        if self.scenario.fault == "moved" and phase == "approach":
            self._fault_used = True
            self._displace(name)
        elif self.scenario.fault == "dropped" and phase == "transport":
            self._fault_used = True
            self._drop_in = 6

    def message(self):
        """A new message from the user, delivered once, or None."""
        text, self._message = self._message, None
        return text

    # ---- simulator truth --------------------------------------------------

    def audit(self):
        """Note for the final report what is in the basket right now. Returns nothing to the caller."""
        from .challenges import contents
        self.audits.append(dict(step=self.steps, inside=sorted(contents(self)), success=self._success()))

    def _names(self):
        return list(self._env.objects_dict)

    def _points(self, name):
        model, data = self._env.sim.model._model, self._env.sim.data._data
        clouds = []
        for geom_name in self._env.objects_dict[name].contact_geoms:
            geom = self._env.sim.model.geom_name2id(geom_name)
            size, kind = model.geom_size[geom], model.geom_type[geom]
            if kind == 7:  # mesh
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            else:
                corners = np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1).T
                half = {6: size, 2: size[[0, 0, 0]], 5: size[[0, 0, 1]],
                        3: size[[0, 0, 1]] + (0, 0, size[0])}[int(kind)]
                points = corners * half
            clouds.append(points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
        return np.vstack(clouds)

    def _shape(self, name):
        return bounding_footprint(self._points(name))

    def _shift(self, name, offset):
        """Move an object horizontally without changing its height or orientation."""
        joint = self._env.objects_dict[name].joints[-1]
        qpos = np.array(self._env.sim.data.get_joint_qpos(joint))
        qpos[:2] += offset
        self._env.sim.data.set_joint_qpos(joint, qpos)
        self._env.sim.forward()

    def _set_mass(self, name, mass):
        sim = self._env.sim
        body = sim.model.body_name2id(self._env.objects_dict[name].root_body)
        scale = mass / sim.model.body_mass[body]
        sim.model.body_mass[body] = mass
        sim.model.body_inertia[body] *= scale
        sim.forward()

    def _displace(self, name):
        """Slide the object 6-10 cm to a free spot, as if someone nudged it."""
        shapes = {n: self._shape(n) for n in self._names()}
        _, _, center, _, long, _ = shapes[name]
        for angle, radius in zip(self._rng.uniform(0, 2 * np.pi, 200), self._rng.uniform(.06, .10, 200)):
            offset = radius * np.array([np.cos(angle), np.sin(angle)])
            goal = center + offset
            clear = all(np.linalg.norm(goal - s[2]) > (long + s[4]) / 2 + .035
                        for n, s in shapes.items() if n != name)
            if clear and -.30 < goal[0] < .22 and abs(goal[1]) < .33:
                self._shift(name, offset)
                self.events.append(dict(step=self.steps, fault="moved", object=name,
                                        offset_mm=(1000 * offset).round(1).tolist()))
                return
        self.events.append(dict(step=self.steps, fault="moved_skipped", object=name))

    def _success(self):
        if self._challenge:
            return self._challenge.success()
        return bool(self._env._check_success())

    def describe(self):
        return asdict(self.scenario)
