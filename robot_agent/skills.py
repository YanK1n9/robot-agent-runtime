"""Typed robot skills with structured feedback for a language-model agent."""

from dataclasses import dataclass, field

import numpy as np

from .control import CLOSE, EMPTY_OPENING, OPEN, Arm

MAX_OPENING = 0.078       # widest object the fingers can straddle
FINGER_BOX = (0.022, 0.024)   # along and across the closing direction
HAND_BOX = (0.204, 0.063)
HAND_ABOVE_TIPS = 0.040   # the hand body starts this far above the fingertips
CLEARANCE = 0.05          # gap kept between carried object and obstacles
FORCE_LIMIT = 12.0        # newtons of extra wrist force that stop a descent
REACH = ((-0.36, 0.26), (-0.40, 0.40))

MESSAGES = {
    "unknown_object": "No object with that name is on the map.",
    "hand_full": "The gripper already holds an object. Place it first.",
    "hand_empty": "The gripper holds nothing, so there is nothing to place.",
    "out_of_reach": "The mapped position is outside the workspace.",
    "too_wide": "The object is wider than the gripper opening.",
    "no_clear_grasp": "Neighbouring objects block every grasp direction.",
    "blocked": "The hand touched something above the grasp height and backed off.",
    "nothing_grasped": "The fingers closed completely, so the object was not at its mapped position.",
    "lost_object": "The object slipped out of the gripper while moving. Its position is now unknown.",
    "motion_timeout": "The arm did not reach the requested pose in time.",
}


@dataclass
class Result:
    ok: bool
    skill: str
    code: str = "ok"
    data: dict = field(default_factory=dict)

    def full(self):
        body = dict(ok=self.ok, **self.data)
        if not self.ok:
            body.update(error=self.code, detail=MESSAGES[self.code])
        return body

    def binary(self):
        """Ablation: same outcome without the reason or any measurement."""
        keep = {k: v for k, v in self.data.items() if self.skill == "look"}
        return dict(ok=self.ok, **keep)


class Skills:
    """The map only changes on `look`, so a stale map is the agent's problem to notice."""

    def __init__(self, world):
        self.world = world
        self.arm = Arm(world)
        self.map = {}
        self.held = None
        self.home = world.proprio().position.copy()
        self.yaw = 0.0

    # ---- tools ------------------------------------------------------------

    def look(self):
        if self.world.sensor == "camera":
            self._clear_view()
        self.map = self.world.perceive()
        rows = {}
        for name, item in self.map.items():
            row = dict(x_cm=round(100 * float(item.center[0]), 1), y_cm=round(100 * float(item.center[1]), 1),
                       height_cm=round(100 * float((item.top - item.bottom)), 1))
            inside = self._container_of(name)
            if name == self.held:
                row["in_gripper"] = True
            elif inside:
                row["inside"] = inside
            rows[name] = row
        return Result(True, "look", data=dict(objects=rows))

    def pick(self, object):
        def fail(code, **data):
            return Result(False, "pick", code, data)

        if object not in self.map:
            return fail("unknown_object")
        if self.held:
            return fail("hand_full", holding=self.held)
        item = self.map[object]
        if not self._reachable(item.center):
            return fail("out_of_reach")
        if item.narrow > MAX_OPENING:
            return fail("too_wide", width_cm=round(float(100 * item.narrow), 1))
        height = item.top - item.bottom
        grasp_z = max(item.bottom + 0.008, item.top - min(0.030, 0.55 * height))
        grasp = self._plan_grasp(item, grasp_z)
        if grasp is None:
            return fail("no_clear_grasp")
        point, yaw = grasp

        travel = self._travel_height(exclude=())
        self.arm.move((*self.world.proprio().position[:2], travel), self.yaw, OPEN)
        outcome = self.arm.move((*point, travel), yaw, OPEN)
        self.yaw = yaw
        if outcome != "reached":
            return fail("motion_timeout")
        self.world.notify("approach", object)
        outcome = self.arm.move((*point, grasp_z), yaw, OPEN, speed=0.20,
                                force_limit=FORCE_LIMIT)
        z = self.world.proprio().position[2]
        if outcome != "reached" and z - grasp_z > 0.015:
            self._retreat(travel, OPEN)
            return fail("blocked" if outcome == "contact" else "motion_timeout",
                        stopped_above_grasp_cm=round(float(100 * (z - grasp_z)), 1))
        opening = self.arm.grip(CLOSE)
        if opening < EMPTY_OPENING:
            self._retreat(travel, OPEN)
            return fail("nothing_grasped", finger_gap_cm=round(100 * opening, 1))
        lift = (*self.world.proprio().position[:2], travel)
        if self.arm.move(lift, yaw, CLOSE, speed=0.20, holding=True) == "lost":
            self._retreat(travel, OPEN)
            return fail("lost_object")
        self.held = object
        self._hang = z - item.bottom  # how far the object reaches below the fingertips
        return Result(True, "pick", data=dict(holding=object, finger_gap_cm=round(100 * opening, 1)))

    def place(self, target):
        def fail(code, **data):
            return Result(False, "place", code, data)

        if not self.held:
            return fail("hand_empty")
        if target not in self.map or target == self.held:
            return fail("unknown_object")
        box, name = self.map[target], self.held
        if not self._reachable(box.center):
            return fail("out_of_reach")
        travel = self._travel_height(exclude=(name,)) + self._hang
        here = self.world.proprio().position
        spot = self._free_spot(box, name)
        self.world.notify("transport", name)
        for goal in ((*here[:2], travel), (*spot, travel)):
            outcome = self.arm.move(goal, self.yaw, CLOSE, holding=True)
            if outcome == "lost":
                self.held = None
                self._retreat(travel, OPEN)
                return fail("lost_object")
            if outcome == "timeout":
                return fail("motion_timeout", holding=name)
        # Lower until the object nearly touches the floor of the container or the hand
        # nearly touches its rim. Releasing higher up let tall cartons hang on a finger.
        lowest = max(box.bottom + self._hang + 0.01, box.top - HAND_ABOVE_TIPS + 0.01)
        outcome = self.arm.move((*spot, lowest), self.yaw, CLOSE, speed=0.12, holding=True,
                                force_limit=FORCE_LIMIT, timeout=80)
        self.held = None
        if outcome == "lost":
            self._retreat(travel, OPEN)
            return fail("lost_object")
        self.arm.grip(OPEN)
        self._retreat(travel, OPEN)
        return Result(True, "place", data=dict(released_over=target))

    # ---- planning helpers, all based on the perceived map -------------------

    def _reachable(self, center):
        return all(low <= value <= high for value, (low, high) in zip(center, REACH))

    def _container_of(self, name):
        item = self.map[name]
        for other in self.map.values():
            if (other.name != name and other.narrow > 0.12 and item.narrow < other.narrow
                    and max(abs(np.subtract(item.center, other.center))) < other.narrow / 2
                    and item.bottom < other.top):
                return other.name
        return None

    def _travel_height(self, exclude):
        tops = [item.top for name, item in self.map.items() if name not in exclude]
        return max(tops) + CLEARANCE

    def _free_spot(self, box, held):
        """Spread objects inside a container by keeping away from its contents."""
        inside = [i.center for n, i in self.map.items()
                  if n != held and self._container_of(n) == box.name]
        center = np.array(box.center)
        if not inside:
            return center
        shifts = [center + (dx, dy) for dx in (-.03, 0, .03) for dy in (-.03, 0, .03)]
        return max(shifts, key=lambda p: min(np.linalg.norm(p - np.array(c)) for c in inside))

    def _plan_grasp(self, item, grasp_z):
        """Grasp point and wrist yaw that fit the opening and keep fingers and hand clear."""
        others = [o for o in self.map.values() if o.name != item.name]
        along = np.array([-np.sin(item.axis), np.cos(item.axis)])
        slack = max(0.0, item.long / 2 - 0.015) if item.long - item.narrow > 0.015 else 0.0
        options = []
        for turn in np.deg2rad(np.arange(-90, 90, 15)):
            closing = np.pi / 2 + turn          # the fingers close along world y at yaw 0
            relative = closing - item.axis
            width = abs(np.cos(relative)) * item.narrow + abs(np.sin(relative)) * item.long
            if item.long - item.narrow < 0.01:  # nearly round or square footprint
                width = item.long
            if width > MAX_OPENING:
                continue
            axis = np.array([np.cos(closing), np.sin(closing)])
            boxes = [(sign * axis * (0.04 + FINGER_BOX[0] / 2), FINGER_BOX, item.bottom + 0.01)
                     for sign in (-1, 1)]
            boxes.append((np.zeros(2), HAND_BOX, grasp_z + HAND_ABOVE_TIPS))
            for shift in np.linspace(-slack, slack, 5) if slack else (0.0,):
                point = np.array(item.center) + shift * along
                gap = min((self._box_gap(point + offset, axis, box, other)
                           for offset, box, floor in boxes for other in others if other.top > floor),
                          default=1.0)
                if gap > 0:
                    cost = width + 0.01 * abs(turn) + 0.5 * abs(shift) - min(gap, 0.02)
                    options.append((cost, turn, tuple(point)))
        if not options:
            return None
        _, turn, point = min(options)
        return point, turn

    @staticmethod
    def _box_gap(center, axis, box, other):
        """Separating-axis distance between a gripper rectangle and an object footprint."""
        side = np.array([-axis[1], axis[0]])
        narrow = np.array([np.cos(other.axis), np.sin(other.axis)])
        long = np.array([-narrow[1], narrow[0]])
        offset = np.array(other.center) - center
        return max(
            abs(offset @ d) - (abs(d @ axis) * box[0] + abs(d @ side) * box[1]
                               + abs(d @ narrow) * other.narrow + abs(d @ long) * other.long) / 2
            for d in (axis, side, narrow, long))

    def _clear_view(self):
        """Move the arm out of the cameras' way before taking pictures."""
        grip = CLOSE if self.held else OPEN
        x, y, z = self.world.proprio().position
        high = self.home[2] + 0.08
        for goal in ((x, y, max(z, high)), (self.home[0] - 0.10, self.home[1], max(z, high))):
            if self.arm.move(goal, self.yaw, grip, tolerance=0.02, holding=bool(self.held)) == "lost":
                self.held = None
                grip = OPEN

    def _retreat(self, height, grip):
        x, y, z = self.world.proprio().position
        self.arm.move((x, y, max(z, height)), self.yaw, grip)
