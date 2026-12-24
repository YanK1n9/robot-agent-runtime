"""Isaac Lab backend: many tabletop worlds in one GPU simulation, driven by the unchanged skills.

`Batch` owns the simulation. Each `IsaacWorld` is one environment of it and offers the same
interface as the LIBERO `World`, so skills, controllers, agents, fault injection and the
open-ended tasks are shared. Every episode runs in its own thread. A physics step happens once
each active episode has either submitted an action or is waiting for a language model; waiting
arms hold their last target. Pictures are taken for all requesting episodes at once, between steps.

The objects are LIBERO's own meshes, textures and collision boxes (see export_objects.py).
Runs without Isaac Sim, on Isaac Lab's Newton (MuJoCo Warp) physics backend and renderer.
"""

import os
import threading
import traceback
from pathlib import Path

import numpy as np

from . import perception
from .control import POSITION_SCALE, ROTATION_SCALE
from .sim import SETTLE_STEPS, Proprio, World, bounding_footprint

OBJECTS = ("alphabet_soup_1", "tomato_sauce_1", "cream_cheese_1", "butter_1", "milk_1", "orange_juice_1",
           "ketchup_1")
BASKET = "basket_1"
MASS = 0.10
FRICTION, TWIST = 0.95, 0.3      # sliding and torsional, as in LIBERO; without the latter flat boxes pivot
PAD_FRICTION = 2.0               # LIBERO's finger pads; applies to every shape without its own material
HULLS = ("alphabet_soup_1", "tomato_sauce_1")     # over 20 boxes each; their joint hull has the same shape
BASE = (-0.51, 0.0, -0.017)      # robot base; the table top is z = 0
HOME = (-.0118, -.1572, .0041, -2.3816, .0006, 2.1703, .7787)
TIP_OFFSET = 0.097               # hand frame to the point between the finger pads
CONTROL_HZ, TORQUE_UPDATES, SUBSTEPS = 20, 5, 2     # torques at 100 Hz, physics at 200 Hz
PAIRS = (("alphabet_soup_1", "tomato_sauce_1"), ("cream_cheese_1", "butter_1"),
         ("alphabet_soup_1", "cream_cheese_1"), ("orange_juice_1", "butter_1"),
         ("ketchup_1", "butter_1"), ("tomato_sauce_1", "milk_1"))
ASSETS = Path(os.environ.get("ISAAC_ASSETS", "assets"))
PANDA = ASSETS / "franka" / "franka_panda.usda"
DOME, LAMP = 250.0, 900.0       # brighter light washes out the textures
SEGMENTER = os.environ.get("SEGMENTER", "models/segmenter.pt")     # trained on LIBERO renderings only


class Shape:
    """Geometry of one exported object: collision box corners in the body frame and its rest pose."""

    def __init__(self, name):
        from scipy.spatial.transform import Rotation
        self.name = name
        self.data = np.load(ASSETS / "objects" / f"{name}.npz")
        corners = np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1).T
        self.corners = np.vstack([
            Rotation.from_quat(np.roll(q, -1)).apply(corners * half) + position for q, half, position in
            zip(self.data["box_quaternion"], self.data["box_half"], self.data["box_position"])])
        rest = Rotation.from_quat(np.roll(self.data["rest_quaternion"], -1))
        axis = bounding_footprint(rest.apply(self.corners))[5]
        self.rest = Rotation.from_euler("z", -axis) * rest      # narrow side along x
        placed = self.rest.apply(self.corners)
        self.floor = -placed[:, 2].min()
        self.middle = (placed[:, :2].min(0) + placed[:, :2].max(0)) / 2
        self.long = np.ptp(placed[:, :2], axis=0).max()

    def pose(self, spot, yaw, lift=0.002):
        """Body pose that stands the object on the table with its footprint centred on `spot`."""
        from scipy.spatial.transform import Rotation
        turn = Rotation.from_euler("z", yaw)
        xy = np.asarray(spot) - turn.apply((*self.middle, 0))[:2]
        return np.array([*xy, self.floor + lift, *(turn * self.rest).as_quat()])


def write_usd(shape, path):
    """One rigid body with a textured visual mesh and invisible colliders."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    data = shape.data
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Object")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(.3 if shape.name == BASKET else MASS)

    def place(prim, position, quaternion):
        prim.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
        prim.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*map(float, quaternion)))
    mesh = UsdGeom.Mesh.Define(stage, "/Object/visual")
    faces = data["faces"]
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(data["vertices"].astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    uv = data["uv"][data["face_uv"].ravel()].astype(np.float32)
    uv[:, 1] = 1 - uv[:, 1]                       # MuJoCo counts texture rows from the top
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray.FromNumpy(uv))
    place(mesh, data["mesh_position"], data["mesh_quaternion"])
    material = UsdShade.Material.Define(stage, "/Object/paint")
    shader = UsdShade.Shader.Define(stage, "/Object/paint/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.7)
    reader = UsdShade.Shader.Define(stage, "/Object/paint/reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, "/Object/paint/texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{shape.name}.png")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    rubber = UsdShade.Material.Define(stage, "/Object/rubber")
    grip = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    grip.CreateStaticFrictionAttr(FRICTION)
    grip.CreateDynamicFrictionAttr(FRICTION)
    rubber.GetPrim().AddAppliedSchema("NewtonMaterialAPI")
    rubber.GetPrim().CreateAttribute("newton:torsionalFriction", Sdf.ValueTypeNames.Float).Set(TWIST)
    if shape.name in HULLS:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(shape.corners)
        points, faces = shape.corners, hull.simplices.copy()
        a, b, c = (points[faces[:, i]] for i in range(3))
        inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
        faces[inward] = faces[inward][:, ::-1]
        solid = UsdGeom.Mesh.Define(stage, "/Object/solid_0")
        used, faces = np.unique(faces, return_inverse=True)
        solid.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points[used].astype(np.float32)))
        solid.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
        solid.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(hull.simplices), 3, np.int32)))
        UsdPhysics.MeshCollisionAPI.Apply(solid.GetPrim()).CreateApproximationAttr("convexHull")
        solids = [solid]
    else:
        solids = []
        for i, (position, quaternion, half) in enumerate(zip(
                data["box_position"], data["box_quaternion"], data["box_half"])):
            solid = UsdGeom.Cube.Define(stage, f"/Object/solid_{i}")
            solid.CreateSizeAttr(2.0)
            place(solid, position, quaternion)
            solid.AddScaleOp().Set(Gf.Vec3f(*map(float, half)))
            solids.append(solid)
    for solid in solids:
        solid.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(solid.GetPrim())
        solid.GetPrim().CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(4)     # adds torsion
        UsdShade.MaterialBindingAPI.Apply(solid.GetPrim()).Bind(
            rubber, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.Save()


def view_pose(view):
    """Camera position and rotation (columns: right, down, forward), like MuJoCo's free camera."""
    azimuth, elevation, distance = np.deg2rad(view[0]), np.deg2rad(view[1]), view[2]
    target = np.array([*perception.LOOK_AT, 0.0] if len(view) == 3 else view[3:], float)
    forward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    return target - distance * forward, np.stack([right, np.cross(forward, right), forward], 1)


def environment_cfg(count, device, cameras=False, film=None):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
    from isaaclab.controllers import OperationalSpaceControllerCfg
    from isaaclab.envs import ManagerBasedEnvCfg
    from isaaclab.envs import mdp
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass
    from isaaclab_newton.physics import (MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg,
                                         NewtonShapeCfg)

    objects = {}
    for name in (*OBJECTS, BASKET):
        path = ASSETS / "objects" / f"{name}.usda"
        if not path.exists():
            write_usd(Shape(name), path)
        objects[name] = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/" + name, init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, .5)),
            spawn=sim_utils.UsdFileCfg(usd_path=str(path.resolve())))

    @configclass
    class Scene(InteractiveSceneCfg):
        # Solid down to the floor: thin boxes dropped on a thin slab can be pushed out below it.
        table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/table", init_state=AssetBaseCfg.InitialStateCfg(pos=(.10, 0, -.40)),
            spawn=sim_utils.CuboidCfg(size=(1.0, 1.0, .80), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                      physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0,
                                                                                      dynamic_friction=1.0),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.35, .22, .15))))
        light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=DOME))
        lamp = AssetBaseCfg(prim_path="/World/lamp", spawn=sim_utils.DistantLightCfg(intensity=LAMP),
                            init_state=AssetBaseCfg.InitialStateCfg(rot=(.28, .22, 0, .93)))
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot", enable_joint_wrench=True,
            spawn=sim_utils.UsdFileCfg(usd_path=str(PANDA.resolve()),
                                       variants={"Physics": "mujoco", "Colliders": "primitives"}),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=BASE, joint_pos={**{f"panda_joint{i + 1}": q for i, q in enumerate(HOME)},
                                     "panda_finger_joint.*": .04}),
            actuators=dict(
                # The asset's joint friction (40 N m s/rad) is tuned for position servos; torque control
                # needs almost none. 0.1 is what the LIBERO arm uses.
                arm=ImplicitActuatorCfg(
                    joint_names_expr=["panda_joint[1-7]"], stiffness=0.0, damping=0.0, viscous_friction=0.1,
                    joint_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0}),
                # LIBERO drives each finger with stiffness 1000 and at most 20 N. Here one drive moves
                # both fingers through the mimic joint, so it gets twice that.
                hand=ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint1"], stiffness=2000.0,
                                         damping=100.0, joint_effort_limit=40.0, armature=.1),
                follower=ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint2"], stiffness=0.0,
                                             damping=0.0, joint_effort_limit=1.0, armature=.1)))
        items = RigidObjectCollectionCfg(rigid_objects=objects)

    @configclass
    class Actions:
        # Same law as the LIBERO controller: task-space impedance, decoupled by the arm's inertia.
        arm = mdp.OperationalSpaceControllerActionCfg(
            asset_name="robot", joint_names=["panda_joint[1-7]"], body_name="panda_hand",
            body_offset=mdp.OperationalSpaceControllerActionCfg.OffsetCfg(pos=(0, 0, TIP_OFFSET)),
            controller_cfg=OperationalSpaceControllerCfg(
                target_types=["pose_abs"], impedance_mode="fixed", inertial_dynamics_decoupling=True,
                partial_inertial_dynamics_decoupling=True, gravity_compensation=True,
                motion_stiffness_task=150.0, motion_damping_ratio_task=1.0,
                nullspace_control="position", nullspace_stiffness=10.0),
            nullspace_joint_pos_target="default")
        hand = mdp.JointPositionActionCfg(asset_name="robot", joint_names=["panda_finger_joint1"],
                                          scale=1.0, use_default_offset=False)

    @configclass
    class Observations:
        @configclass
        class State(ObservationGroupCfg):
            joints = ObservationTermCfg(func=mdp.joint_pos)
        policy = State()

    @configclass
    class Events:
        pass

    cfg = ManagerBasedEnvCfg()
    cfg.scene = Scene(num_envs=count, env_spacing=2.0)
    if cameras or film:
        from isaaclab.sensors import CameraCfg
        from isaaclab_newton.renderers import NewtonWarpRendererCfg

        def camera(name, width, height, kinds, aperture):
            return CameraCfg(
                prim_path="{ENV_REGEX_NS}/" + name, width=width, height=height, data_types=kinds,
                update_latest_camera_pose=True,
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=aperture),
                renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True))
        kinds = ["rgb", "distance_to_image_plane"]
        for index in range(len(perception.VIEWS) if cameras else 0):
            setattr(cfg.scene, f"eye_{index}", camera(
                f"eye_{index}", perception.SIZE, perception.SIZE, kinds,
                2 * 24.0 * np.tan(np.deg2rad(perception.FOVY) / 2)))
        if film:
            cfg.scene.film = camera("film", *film, ["rgb"], 22.0)
    cfg.actions, cfg.observations, cfg.events = Actions(), Observations(), Events()
    cfg.decimation = TORQUE_UPDATES
    cfg.sim.dt = 1 / (CONTROL_HZ * TORQUE_UPDATES)
    cfg.sim.device = device
    cfg.sim.render_interval = TORQUE_UPDATES
    cfg.sim.physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(solver="newton", integrator="implicitfast", njmax=400, nconmax=200,
                                   impratio=10.0, cone="elliptic", iterations=50, ls_iterations=30,
                                   use_mujoco_contacts=False),
        collision_cfg=NewtonCollisionPipelineCfg(rigid_contact_max=400 * count),
        default_shape_cfg=NewtonShapeCfg(mu=PAD_FRICTION), num_substeps=SUBSTEPS)
    return cfg


class Batch:
    """All environments, their latest state as numpy arrays, and the lock-step scheduler."""

    def __init__(self, count, device="cuda:0", cameras=False, film=None):
        import torch
        from isaaclab.envs import ManagerBasedEnv
        self.torch, self.count = torch, count
        self.env = ManagerBasedEnv(environment_cfg(count, device, cameras, film))
        self.env.reset()
        self.robot, self.items = self.env.scene["robot"], self.env.scene["items"]
        self.names = list(self.items.body_names)
        self._inertia = self.items.data.body_inertia.torch.clone()      # as spawned, for MASS
        self.shapes = {name: Shape(name) for name in self.names}
        self.hand = self.robot.body_names.index("panda_hand")
        self.fingers = [i for i, n in enumerate(self.robot.joint_names) if "finger" in n]
        self.origins = self.env.scene.env_origins
        self._target = np.zeros((count, 8))      # position, quaternion (xyzw), finger position
        self._edits = []
        self._lock = threading.Condition()
        self.broken = set()                      # environments whose physics diverged; never used again
        self._state = {}                         # slot -> "running" | "submitted" | "looking" | "away"
        self.ticks = 0
        self.after_tick = lambda: None
        self._reset_arm(torch.arange(count, device=self.env.device))
        self._read()
        self._pictures, self._segment = {}, None
        self.eyes = [self.env.scene[f"eye_{i}"] for i in range(len(perception.VIEWS))] if cameras else []
        for eye, view in zip(self.eyes, perception.VIEWS):
            self.aim(eye, [view] * count)
        self._target[:, :3], self._target[:, 3:7], self._target[:, 7] = (
            self.position - np.array(BASE), self.quaternion, .04)
        self.home = self.position[0].copy(), self.quaternion[0].copy()

    def _read(self):
        from scipy.spatial.transform import Rotation
        data = self.robot.data
        hand = torch_cat(self.torch, data.body_link_pose_w.torch[:, self.hand], self.origins)
        fingers = data.joint_pos.torch[:, self.fingers].abs().sum(1, keepdim=True)
        wrench = data.body_joint_wrench.torch[:, self.hand, :3]
        poses = self.items.data.body_link_pose_w.torch.clone()
        poses[..., :3] -= self.origins[:, None]
        flat = self.torch.cat([hand, fingers, wrench, poses.flatten(1)], 1).cpu().numpy().astype(float)
        sick = ~np.isfinite(flat).all(1) | (np.linalg.norm(flat[:, 3:7], axis=1) < .5)
        if sick.any():
            self.broken |= set(np.flatnonzero(sick).tolist())
            flat[sick] = self._flat[sick]
        self._flat = flat
        self.quaternion = flat[:, 3:7]
        self.rotation = Rotation.from_quat(self.quaternion).as_matrix()
        self.position = flat[:, :3] + self.rotation[:, :, 2] * TIP_OFFSET
        self.opening, self.force = flat[:, 7], flat[:, 8:11]
        self.poses = flat[:, 11:].reshape(self.count, len(self.names), 7)

    def _reset_arm(self, ids):
        data = self.robot.data
        self.robot.write_joint_position_to_sim_index(position=data.default_joint_pos.torch[ids], env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=data.default_joint_vel.torch[ids], env_ids=ids)

    def write_items(self, ids, poses):
        pose = self.torch.tensor(poses, dtype=self.torch.float32, device=self.env.device)
        pose[..., :3] += self.origins[ids][:, None]
        self.items.write_body_pose_to_sim_index(body_poses=pose, env_ids=ids)
        self.items.write_body_com_velocity_to_sim_index(
            body_velocities=self.torch.zeros(*pose.shape[:2], 6, device=self.env.device), env_ids=ids)

    def tick(self):
        """Advance every environment by one 20 Hz control step."""
        self.apply_edits()
        self.env.step(self.torch.tensor(self._target, dtype=self.torch.float32, device=self.env.device))
        self._read()
        self.ticks += 1
        self.after_tick()

    def apply_edits(self):
        for kind, slot, value in self._edits:
            ids = self.torch.tensor([slot], device=self.env.device)
            if kind == "items":
                self.write_items(ids, value[None])
            elif kind == "mass":
                index = self.names.index(value[0])
                self.items.set_masses_index(
                    masses=self.torch.tensor([[value[1]]], dtype=self.torch.float32, device=self.env.device),
                    body_ids=[index], env_ids=ids)
                self.items.set_inertias_index(inertias=self._inertia[ids][:, [index]] * value[1] / MASS,
                                              body_ids=[index], env_ids=ids)
            else:
                self._reset_arm(ids)
        self._edits.clear()

    # ---- cameras ---------------------------------------------------------------

    def aim(self, camera, views):
        """Point one camera per environment. Views as in perception.VIEWS, in environment coordinates."""
        from scipy.spatial.transform import Rotation
        poses = [view_pose(view) for view in views]
        tensor = lambda values: self.torch.tensor(np.array(values), dtype=self.torch.float32, device=self.env.device)
        camera.set_world_poses(tensor([p for p, _ in poses]) + self.origins,
                               tensor([Rotation.from_matrix(m).as_quat() for _, m in poses]), convention="ros")

    def render(self, slots):
        """Colour and planar depth per camera for the given environments."""
        shots = []
        ids = self.torch.tensor(list(slots), device=self.env.device)
        for eye in self.eyes:
            eye.update(0.0, force_recompute=True)
            output = eye.data.output
            depth = output["distance_to_image_plane"].torch[ids].reshape(-1, perception.SIZE, perception.SIZE)
            depth = self.torch.where(self.torch.isfinite(depth) & (depth < 20), depth, 0)
            shots.append((output["rgb"].torch[ids][..., :3], depth.cpu().numpy()))
        return shots

    def _look(self):
        """Serve every episode that asked for pictures. The segmentation network runs once for all."""
        from .perception import CLASSES
        slots = [slot for slot, state in self._state.items() if state == "looking"]
        if self._segment is None:
            from .segmenter import UNet
            self._segment = UNet(len(CLASSES) + 1).to(self.env.device).eval()
            self._segment.load_state_dict(self.torch.load(SEGMENTER, map_location=self.env.device, weights_only=True))
        self.apply_edits()
        shots = self.render(slots)
        masks = []
        with self.torch.inference_mode():
            for color, _ in shots:
                x = color.permute(0, 3, 1, 2).float() / 255
                masks.append(self.torch.cat([self._segment(part).argmax(1) for part in x.split(16)]).cpu().numpy())
        for i, slot in enumerate(slots):
            self._pictures[slot] = [(color[i].cpu().numpy(), depth[i], mask[i])
                                    for (color, depth), mask in zip(shots, masks)]
            self._state[slot] = "running"

    # ---- scheduler -----------------------------------------------------------

    def run(self, jobs, work):
        """Run `work(world_factory, job)` for every job, one job per environment at a time."""
        jobs, results, lost = list(enumerate(jobs)), {}, {}

        def worker(slot):
            while True:
                with self._lock:
                    if not jobs:
                        del self._state[slot]
                        self._lock.notify_all()
                        return
                    index, job = jobs.pop(0)
                try:
                    results[index] = work(slot, job)
                except Diverged:       # start over in another environment, at most twice
                    with self._lock:
                        lost[index] = lost.get(index, 0) + 1
                        if lost[index] < 3:
                            jobs.insert(0, (index, job))
                        else:
                            results[index] = dict(error=f"physics diverged three times: {job}")
                        print(f"environment {slot} diverged, attempt {lost[index]}: {job}", flush=True)
                        del self._state[slot]
                        self._lock.notify_all()
                    return
                except Exception:      # an unfinished thread would stall every environment
                    results[index] = dict(error=traceback.format_exc())
        slots = [slot for slot in range(self.count) if slot not in self.broken][:len(jobs)]
        self._state = {slot: "running" for slot in slots}
        threads = [threading.Thread(target=worker, args=(slot,), daemon=True) for slot in slots]
        for thread in threads:
            thread.start()
        with self._lock:
            while self._state:
                self._lock.wait_for(lambda: "running" not in self._state.values()
                                    and (not self._state or {"submitted", "looking"} & set(self._state.values())))
                if not self._state:
                    break
                if "looking" in self._state.values():
                    self._look()
                    self._lock.notify_all()
                    continue
                self.tick()
                for slot, state in self._state.items():
                    if state == "submitted":
                        self._state[slot] = "running"
                self._lock.notify_all()
        for thread in threads:
            thread.join()
        results |= {i: dict(error=f"no healthy environment left: {job}") for i, job in jobs}
        return [results[i] for i in sorted(results)]

    def submit(self, slot, target):
        with self._lock:
            self._target[slot] = target
            self._state[slot] = "submitted"
            self._lock.notify_all()
            self._lock.wait_for(lambda: self._state[slot] == "running")
            if slot in self.broken:
                raise Diverged

    def pictures(self, slot):
        """Colour, depth and predicted classes from every camera; no simulated time passes."""
        with self._lock:
            self._state[slot] = "looking"
            self._lock.notify_all()
            self._lock.wait_for(lambda: self._state[slot] == "running")
            return self._pictures.pop(slot)

    def away(self, slot, call, *args, **kwargs):
        """Let the other environments continue while this one waits, for example for a model."""
        with self._lock:
            self._state[slot] = "away"
            self._lock.notify_all()
        try:
            return call(*args, **kwargs)
        finally:
            with self._lock:
                self._state[slot] = "running"


def torch_cat(torch, pose, origins):
    return torch.cat([pose[:, :3] - origins, pose[:, 3:7]], 1)


def layout(rng, shapes):
    """Object poses with room for the gripper, in a region like LIBERO's."""
    for _ in range(1000):
        spots = {BASKET: (np.array([0.0, .27]) + rng.uniform(-.01, .01, 2), 0.0)}
        for name in OBJECTS:
            for _ in range(200):
                spot = rng.uniform((-.22, -.30), (.16, .10))
                if all(np.linalg.norm(spot - other) > (shapes[name].long + shapes[n].long) / 2 + .045
                       for n, (other, _) in spots.items() if n != BASKET):
                    spots[name] = spot, rng.uniform(0, np.pi)
                    break
            else:
                break
        if len(spots) == len(OBJECTS) + 1:
            return spots
    raise RuntimeError("no free layout found")


class Diverged(Exception):
    """The physics of one environment produced invalid numbers."""


class IsaacWorld(World):
    """One environment of a `Batch` behind the interface the skills already use."""

    def __init__(self, batch, slot, scenario):
        self.batch, self.slot, self.scenario = batch, slot, scenario
        if scenario.sensor == "camera" and not batch.eyes:
            raise ValueError("Create the batch with cameras=True for camera scenarios.")
        self.goal = PAIRS[scenario.task]
        a, b = (name[:-2].replace("_", " ") for name in self.goal)
        self.instruction = f"put both the {a} and the {b} in the basket"
        self.sensor = scenario.sensor
        self._rng = np.random.default_rng([scenario.seed, scenario.task, scenario.state, 77])
        self._fault_used, self._drop_in, self._drop_left = False, None, 0
        self._challenge = self._message = None
        self.steps, self.events, self.audits = 0, [], []
        for name, (spot, yaw) in layout(self._rng, batch.shapes).items():
            batch.poses[slot, batch.names.index(name)] = batch.shapes[name].pose(spot, yaw)
        batch._edits += [("robot", slot, None), ("items", slot, batch.poses[slot].copy())]
        for name in OBJECTS:
            self._set_mass(name, MASS)
        if scenario.challenge:
            from .challenges import Challenge
            self._challenge = Challenge(self, scenario.challenge, scenario.wording)
            self.instruction = self._challenge.instruction
        for _ in range(SETTLE_STEPS):
            self._submit(batch.home, -1.0)
        self.steps = 0

    def close(self):
        pass

    def _submit(self, pose, grip):
        position, quaternion = pose
        self.batch.submit(self.slot, (*(np.asarray(position) - BASE), *quaternion, 0.0 if grip > 0 else .04))

    def _apply(self, action):
        from scipy.spatial.transform import Rotation
        action = np.clip(action, -1, 1)
        turn = Rotation.from_rotvec(action[3:6] * ROTATION_SCALE)
        pose = (self.batch.position[self.slot] + action[:3] * POSITION_SCALE,
                (turn * Rotation.from_quat(self.batch.quaternion[self.slot])).as_quat())
        self._submit(pose, action[6])

    def proprio(self):
        batch, i = self.batch, self.slot
        return Proprio(batch.position[i].copy(), batch.rotation[i].copy(), float(batch.opening[i]),
                       batch.force[i].copy())

    # ---- simulator truth ----------------------------------------------------

    def _names(self):
        return self.batch.names

    def _perceive_with_cameras(self):
        """Noisy depth and predicted classes only; the camera poses are the calibration."""
        frames, masks = [], []
        for (color, depth, mask), view in zip(self.batch.pictures(self.slot), perception.VIEWS):
            noise = self._rng.normal(0, perception.DEPTH_NOISE, depth.shape) * depth ** 2
            missing = self._rng.random(depth.shape) < 0.01
            frames.append(perception.Frame(color, np.where(missing | (depth == 0), 0, depth + noise),
                                           *view_pose(view)))
            masks.append(mask)
        self.last_view = frames, masks
        return perception.locate(frames, masks)

    def _points(self, name):
        from scipy.spatial.transform import Rotation
        pose = self.batch.poses[self.slot, self.batch.names.index(name)]
        return Rotation.from_quat(pose[3:]).apply(self.batch.shapes[name].corners) + pose[:3]

    def _shift(self, name, offset):
        self.batch.poses[self.slot, self.batch.names.index(name), :2] += offset
        self.batch._edits.append(("items", self.slot, self.batch.poses[self.slot].copy()))

    def _set_mass(self, name, mass):
        self.batch._edits.append(("mass", self.slot, (name, mass)))

    def _success(self):
        """Both goal objects rest inside the basket, or the open-ended task's own criterion holds."""
        if self._challenge:
            return self._challenge.success()
        _, rim, center, narrow, _, _ = self._shape(BASKET)
        for name in self.goal:
            bottom, _, spot, *_ = self._shape(name)
            if bottom > rim - .02 or max(abs(spot - center)) > narrow / 2:
                return False
        return True
