"""Camera perception for the table with a cabinet, a stove and a wine rack (LIBERO-PRO goal and spatial suites).

Same idea as perception.py: names come from a segmentation network, geometry from depth. New here are a third
camera, several objects of one kind, and fixtures with parts that move.
"""

from dataclasses import dataclass, field

import numpy as np

from .perception import MIN_POINTS, footprint, support_height
from .sim import Percept

CLASSES = ("akita_black_bowl", "plate", "cream_cheese", "wine_bottle", "cookies", "ramekin",
           "wine_rack", "cabinet", "drawer_handle", "stove", "stove_knob")
MOVABLE = CLASSES[:6]
TABLE = 0.90      # where the cameras are aimed; the measured height comes from depth
VIEWS = tuple((a, e, d, -0.10, 0.0, TABLE) for a, e, d in (
    (130.0, -52.0, 1.20), (230.0, -52.0, 1.20), (180.0, -78.0, 1.20)))
# Height of each kind of object. The upper edge is always visible, the lower one often is not.
HEIGHT = dict(akita_black_bowl=.053, plate=.017, cream_cheese=.020, wine_bottle=.159, cookies=.020, ramekin=.042)
BOWL = .112             # across its rim
DRAWERS = dict(top=.038, middle=.112, bottom=.180)      # handle below the cabinet top
LID = (.190, .254)       # depth and width of the cabinet
HANDLE_OUT = .032       # handle in front of the cabinet when its drawer is closed


@dataclass
class Scene:
    floor: float
    objects: dict = field(default_factory=dict)       # name -> Percept
    cabinet: Percept = None
    front: np.ndarray = None      # horizontal unit vector out of the drawers
    handles: dict = field(default_factory=dict)       # top | middle | bottom -> centre
    opened: dict = field(default_factory=dict)        # how far each drawer is out, metres
    stove: Percept = None
    knob: Percept = None
    knob_axis: float = 0.0        # direction of the ridge on the knob
    rack: Percept = None
    rack_points: np.ndarray = None
    clouds: dict = field(default_factory=dict)        # kind -> points


def clusters(points, cell=0.01):
    """Split a cloud into connected parts, largest first."""
    from scipy import ndimage
    index = np.floor((points - points.min(0)) / cell).astype(int)
    grid = np.zeros(index.max(0) + 1, int)
    np.add.at(grid, tuple(index.T), 1)
    labels, count = ndimage.label(grid > 1, np.ones((3, 3, 3)))
    inside = labels[tuple(index.T)]
    parts = [points[inside == i] for i in range(1, count + 1)]
    return sorted((p for p in parts if len(p) >= MIN_POINTS), key=len, reverse=True)


def apart(points, size):
    """Cut a cloud that is much longer than one object of this size: two bowls that touch look like one."""
    flat = points[:, :2]
    count = int(round(footprint(points)[2] / size))
    if count < 2:
        return [points]
    middle = flat.mean(0)
    along = np.linalg.svd(flat - middle, full_matrices=False)[2][0]
    centers = middle + np.outer(np.linspace(-1, 1, count) * size / 2 * (count - 1), along)
    for _ in range(20):
        nearest = np.linalg.norm(flat[:, None] - centers, axis=2).argmin(1)
        centers = np.array([flat[nearest == i].mean(0) if (nearest == i).any() else centers[i] for i in range(count)])
    return [points[nearest == i] for i in range(count) if (nearest == i).sum() >= MIN_POINTS]


def _percept(name, points, bottom, top):
    center, narrow, long, axis = footprint(points)
    return Percept(name, (float(center[0]), float(center[1])), float(bottom), float(top),
                   float(narrow), float(long), float(axis))


def locate(frames, masks):
    clouds = [frame.points() for frame in frames]
    scene = Scene(support_height(clouds))
    labelled = scene.clouds
    for index, kind in enumerate(CLASSES, 1):
        points = np.concatenate([cloud[(mask == index) & (frame.depth > 0)]
                                 for frame, cloud, mask in zip(frames, clouds, masks)])
        labelled[kind] = points[points[:, 2] > scene.floor + 0.004]
    for kind in MOVABLE:
        if len(labelled[kind]) < MIN_POINTS:
            continue
        found = []
        parts = clusters(labelled[kind])[:1]
        if kind == "akita_black_bowl":
            parts = [half for part in clusters(labelled[kind])[:2] for half in apart(part, BOWL)][:2]
        for part in parts:
            top = np.percentile(part[:, 2], 98)
            if kind == "akita_black_bowl":
                part = part[part[:, 2] > top - 0.02]      # the rim, seen from every side
            found.append(_percept("", part, max(scene.floor, top - HEIGHT[kind]), top))
        found.sort(key=lambda p: p.center)      # a fixed order that says nothing about the task
        for number, item in enumerate(found, 1):
            name = f"{kind}_{number}"
            scene.objects[name] = Percept(name, *[getattr(item, k) for k in (
                "center", "bottom", "top", "narrow", "long", "axis")])
    _cabinet(scene, labelled)
    _stove(scene, labelled)
    if len(labelled["wine_rack"]) > 5 * MIN_POINTS:
        points = clusters(labelled["wine_rack"], 0.02)[0]
        scene.rack, scene.rack_points = _percept("wine_rack", points, scene.floor, np.percentile(points[:, 2], 99.5)), points
    return scene


def _cabinet(scene, labelled):
    points = labelled["cabinet"]
    if len(points) < 5 * MIN_POINTS:
        return
    top = np.percentile(points[:, 2], 99)
    lid = points[points[:, 2] > top - 0.012]
    scene.cabinet = box = _percept("cabinet", lid, scene.floor, np.median(lid[:, 2]))
    handles = clusters(labelled["drawer_handle"]) if len(labelled["drawer_handle"]) >= MIN_POINTS else []
    center = np.array(box.center)
    if not handles:
        return
    away = np.mean([h[:, :2].mean(0) for h in handles], 0) - center
    sides = [np.array([np.cos(box.axis + t), np.sin(box.axis + t)]) for t in np.arange(4) * np.pi / 2]
    scene.front = max(sides, key=lambda side: side @ away)
    # The walls of an open drawer are nearly as high as the lid, so the depth is counted from the back edge.
    along = np.array([-scene.front[1], scene.front[0]])
    back = np.percentile(lid[:, :2] @ scene.front, 1)
    middle = np.percentile(lid[:, :2] @ along, [1, 99]).mean()
    center = scene.front * (back + LID[0] / 2) + along * middle
    scene.cabinet = box = Percept("cabinet", (float(center[0]), float(center[1])), box.bottom, box.top, *LID,
                                  float(np.arctan2(scene.front[1], scene.front[0]) % np.pi))
    half = LID[0] / 2
    for handle in handles:
        depth = box.top - np.median(handle[:, 2])
        name = min(DRAWERS, key=lambda k: abs(DRAWERS[k] - depth))
        if abs(DRAWERS[name] - depth) > .025 or name in scene.handles:
            continue
        low, high = np.percentile(handle[:, :2] @ scene.front, [2, 98])
        ends = np.percentile(handle[:, :2] @ along, [2, 98])
        spot = scene.front * high + along * ends.mean()       # middle of the outer edge
        scene.handles[name] = np.array([*spot, box.top - DRAWERS[name]])
        scene.opened[name] = float((spot - center) @ scene.front - half - HANDLE_OUT)


def _stove(scene, labelled):
    if len(labelled["stove"]) > 3 * MIN_POINTS:
        points = clusters(labelled["stove"])[0]
        top = np.percentile(points[:, 2], 95)
        scene.stove = _percept("stove", points, scene.floor, top)
    if len(labelled["stove_knob"]) >= MIN_POINTS:
        points = clusters(labelled["stove_knob"])[0]
        top = np.percentile(points[:, 2], 99)
        ridge = points[points[:, 2] > top - 0.012]
        scene.knob = _percept("stove_knob", points, scene.floor, top)
        if len(ridge) > 10:
            flat = ridge[:, :2] - ridge[:, :2].mean(0)
            _, _, axes = np.linalg.svd(flat, full_matrices=False)
            scene.knob_axis = float(np.arctan2(axes[0, 1], axes[0, 0]) % np.pi)


def lookup(sim):
    """Class of every geometry, for rendering labelled training images."""
    model = sim.model._model
    table = np.zeros(model.ngeom + 1, np.uint8)      # last entry: background id -1
    for geom in range(model.ngeom):
        body = sim.model.body_id2name(model.geom_bodyid[geom]) or ""
        root = sim.model.body_id2name(model.body_rootid[model.geom_bodyid[geom]]) or ""
        full = body if body else root
        kind = next((k for k in CLASSES if k in full), None)
        if "wooden_cabinet" in full:
            kind = "cabinet"
            if "cabinet_" in full.split("wooden_cabinet_1_", 1)[-1] and model.geom_group[geom] == 1 and model.geom_size[geom].max() < .08:
                kind = "drawer_handle"
        elif "flat_stove" in full:
            kind = "stove_knob" if "button" in full else "stove"
        if kind:
            table[geom] = CLASSES.index(kind) + 1
    return table
