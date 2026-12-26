"""Estimate object poses from two calibrated RGB-D cameras.

The estimator receives colour, noisy depth and camera calibration only. Names come
from a segmentation network (see `train_segmenter.py`), geometry from the depth.
"""

from dataclasses import dataclass

import numpy as np

SIZE = 320
FOVY = 45.0
CLASSES = ("alphabet_soup", "cream_cheese", "salad_dressing", "bbq_sauce", "ketchup", "tomato_sauce",
           "butter", "milk", "chocolate_pudding", "orange_juice", "basket")
# Azimuth, elevation (degrees) and distance (metres) from the point the cameras look at.
VIEWS = ((130.0, -52.0, 1.15), (230.0, -52.0, 1.15))
LOOK_AT = (-0.04, 0.0)
DEPTH_NOISE = 0.002       # metres at one metre, growing with distance squared
MIN_POINTS = 40


@dataclass
class Frame:
    color: np.ndarray      # H x W x 3, uint8
    depth: np.ndarray      # metres along the optical axis, 0 where missing
    position: np.ndarray
    rotation: np.ndarray   # columns: right, down, forward

    def points(self):
        """World coordinates of every pixel."""
        focal = SIZE / 2 / np.tan(np.deg2rad(FOVY) / 2)
        v, u = np.mgrid[:SIZE, :SIZE] + 0.5
        rays = np.stack([(u - SIZE / 2) / focal, (v - SIZE / 2) / focal, np.ones_like(u)], -1)
        return (rays * self.depth[..., None]) @ self.rotation.T + self.position


class CameraRig:
    """Simulated sensors. This is the only class here that touches the simulator."""

    def __init__(self, sim, rng, floor):
        import mujoco
        self._mj = mujoco
        self._model, self._data = sim.model._model, sim.data._data
        self._model.vis.global_.offwidth = max(SIZE, self._model.vis.global_.offwidth)
        self._model.vis.global_.offheight = max(SIZE, self._model.vis.global_.offheight)
        self._renderer = mujoco.Renderer(self._model, SIZE, SIZE)
        self._options = mujoco.MjvOption()
        self._options.geomgroup[0] = 0       # collision shapes are not visible
        self._options.sitegroup[:] = 0
        self._rng, self._floor = rng, floor

    def capture(self, views=VIEWS, labels=False):
        return [self._capture(view, labels) for view in views]

    def _capture(self, view, labels):
        camera = self._mj.MjvCamera()
        camera.azimuth, camera.elevation, camera.distance = view[:3]
        camera.lookat[:] = (*LOOK_AT, self._floor) if len(view) == 3 else view[3:]
        self._model.vis.global_.fovy = FOVY
        renderer = self._renderer
        renderer.update_scene(self._data, camera, self._options)
        color = renderer.render().copy()
        eyes = renderer.scene.camera
        position = (np.array(eyes[0].pos) + eyes[1].pos) / 2
        forward, up = np.array(eyes[0].forward, float), np.array(eyes[0].up, float)
        rotation = np.stack([np.cross(forward, up), -up, forward], 1)
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        noise = self._rng.normal(0, DEPTH_NOISE, depth.shape) * depth ** 2
        missing = self._rng.random(depth.shape) < 0.01
        frame = Frame(color, np.where(missing, 0, depth + noise), position, rotation)
        if not labels:
            return frame
        renderer.enable_segmentation_rendering()
        ids = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        return frame, ids

    def close(self):
        self._renderer.close()


def support_height(clouds):
    """Height of the table or floor: the most common height in the workspace."""
    z = np.concatenate([c[(abs(c[..., 0] - LOOK_AT[0]) < .3) & (abs(c[..., 1]) < .35)][:, 2] for c in clouds])
    counts, edges = np.histogram(z, np.arange(-0.1, 1.5, 0.005))
    peak = edges[counts.argmax()]
    return float(np.median(z[abs(z - peak - 0.0025) < 0.008]))


def _main_cluster(points, cell=0.01):
    from scipy import ndimage
    index = np.floor((points[:, :2] - points[:, :2].min(0)) / cell).astype(int)
    grid = np.zeros(index.max(0) + 1, int)
    np.add.at(grid, tuple(index.T), 1)
    labels, count = ndimage.label(grid > 1, np.ones((3, 3)))
    if count == 0:
        return points[:0]
    inside = labels[tuple(index.T)]
    return points[inside == np.bincount(inside[inside > 0]).argmax()]


def footprint(points):
    """Tightest horizontal rectangle: centre, narrow width, long width and narrow direction."""
    angles = np.linspace(0, np.pi, 36, endpoint=False)
    spans = points[:, :2] @ np.array([np.cos(angles), np.sin(angles)])
    low, high = np.percentile(spans, [0.5, 99.5], axis=0)
    widths = high - low
    # Smallest area is steadier than smallest width when one side is hidden.
    best = int(np.argmin(widths * np.roll(widths, -18)))
    if widths[(best + 18) % 36] < widths[best]:
        best = (best + 18) % 36
    across, middle = (best + 18) % 36, (low + high) / 2
    directions = np.stack([np.cos(angles), np.sin(angles)], 1)
    center = middle[best] * directions[best] + middle[across] * directions[across]
    return center, widths[best], widths[across], angles[best]


def locate(frames, masks):
    """Fuse labelled depth from all views into one percept per recognised object."""
    from .sim import Percept
    clouds = [frame.points() for frame in frames]
    floor = support_height(clouds)
    found = {}
    for index, kind in enumerate(CLASSES, 1):
        points = np.concatenate([cloud[(mask == index) & (frame.depth > 0)]
                                 for frame, cloud, mask in zip(frames, clouds, masks)])
        points = points[points[:, 2] > floor + 0.006]
        if len(points) < MIN_POINTS:
            continue
        points = _main_cluster(points)
        if len(points) < MIN_POINTS:
            continue
        center, narrow, long, axis = footprint(points)
        name = f"{kind}_1"
        lowest, top = np.percentile(points[:, 2], [1, 99])
        # Contact with the table is hidden, so objects seen close to it are taken to stand on it.
        bottom = floor if lowest < floor + 0.03 else lowest
        found[name] = Percept(name, (float(center[0]), float(center[1])), float(bottom), float(top),
                              float(narrow), float(long), float(axis))
    return found


class Segmenter:
    """Per-pixel object classes for a list of colour images."""

    def __init__(self, path, classes=CLASSES):
        import torch
        from .segmenter import UNet
        self.torch = torch
        self.model = UNet(len(classes) + 1)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval()

    def __call__(self, images):
        x = self.torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
        with self.torch.inference_mode():
            return self.model(x).argmax(1).numpy()
