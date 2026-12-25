"""Typed robot skills with structured feedback for a language-model agent."""

from dataclasses import dataclass, field, replace

import numpy as np

from .control import CLOSE, EMPTY_OPENING, OPEN, Arm

MAX_OPENING = 0.078       # widest object the fingers can straddle
FINGER_BOX = (0.022, 0.024)   # along and across the closing direction
HAND_BOX = (0.204, 0.063)
HAND_ABOVE_TIPS = 0.040   # the hand body starts this far above the fingertips
CLEARANCE = 0.05          # gap kept between carried object and obstacles
FORCE_LIMIT = 12.0        # newtons of extra wrist force that stop a descent
EMPTY_GRAMS = 100         # lighter than this counts as an empty package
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
    "no_free_spot": "There is no free spot on the table for the held object.",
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
    """The map only changes on `look`, so a stale map is the agent's problem to notice.

    `extended` adds weighing, the names of blocking neighbours and `put_down`.
    """

    def __init__(self, world, extended=False):
        self.extended = extended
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
            return fail("no_clear_grasp", **(dict(blocked_by=self._blockers(item, grasp_z))
                                             if self.extended else {}))
        point, yaw = grasp

        travel = self._travel_height(exclude=())
        self.arm.move((*self.world.proprio().position[:2], travel), self.yaw, OPEN)
        outcome = self.arm.move((*point, travel), yaw, OPEN)
        self.yaw = yaw
        if outcome != "reached":
            return fail("motion_timeout")
        tare = self._still_force(OPEN) if self.extended else None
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
        data = dict(holding=object, finger_gap_cm=round(100 * opening, 1))
        if self.extended:
            pull = np.linalg.norm(self._still_force(CLOSE) - tare)
            data["weight_g"] = int(round(1000 * float(pull) / 9.81, -1))
            data["likely_empty"] = data["weight_g"] < EMPTY_GRAMS
        self.world.notify("lifted", object)
        return Result(True, "pick", data=data)

    def put_down(self):
        """Set the held object on a free spot of the table."""
        def fail(code, **data):
            return Result(False, "put_down", code, data)

        if not self.held:
            return fail("hand_empty")
        name = self.held
        travel = self._travel_height(exclude=(name,)) + self._hang
        here = self.world.proprio().position
        spot = self._free_table_spot(name)
        if spot is None:
            return fail("no_free_spot", holding=name)
        table = min(item.bottom for item in self.map.values())
        for goal, limit in (((*here[:2], travel), None), ((*spot, travel), None),
                            ((*spot, table + self._hang + 0.004), FORCE_LIMIT)):
            outcome = self.arm.move(goal, self.yaw, CLOSE, holding=True, force_limit=limit,
                                    speed=0.30 if limit is None else 0.15)
            if outcome == "lost":
                self.held = None
                self._retreat(travel, OPEN)
                return fail("lost_object")
            if outcome == "timeout" and limit is None:
                return fail("motion_timeout", holding=name)
        self.held = None
        self.arm.grip(OPEN)
        self._retreat(travel, OPEN)
        self._believe(name, spot, table)
        return Result(True, "put_down", data=dict(x_cm=round(100 * float(spot[0]), 1),
                                                  y_cm=round(100 * float(spot[1]), 1)))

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
        self._shake_off()
        self._retreat(travel, OPEN)
        if self.extended:
            self._believe(name, spot, box.bottom + 0.01)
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

    def _believe(self, name, spot, bottom):
        """Record where an object was released, so the next release does not stack on top of it."""
        item = self.map.get(name)
        if item:
            self.map[name] = replace(item, center=(float(spot[0]), float(spot[1])), bottom=bottom,
                                     top=bottom + item.top - item.bottom)

    def _blockers(self, item, grasp_z):
        """Neighbours whose removal alone would open a grasp, else all close neighbours."""
        everything, single = self.map, []
        for name in everything:
            if name != item.name and everything[name].narrow <= MAX_OPENING:
                self.map = {k: v for k, v in everything.items() if k != name}
                if self._plan_grasp(item, grasp_z):
                    single.append(name)
        self.map = everything
        near = [n for n, o in everything.items() if n != item.name and o.narrow <= MAX_OPENING
                and np.linalg.norm(np.subtract(o.center, item.center)) < 0.13]
        return single or near

    def _free_table_spot(self, held):
        """Nearest table spot that leaves room for the hand around the object."""
        here = self.world.proprio().position[:2]
        others = [o for n, o in self.map.items() if n != held]
        item, best = self.map.get(held), None
        radius = (item.long if item else 0.08) / 2
        for x in np.arange(-.12, .19, .03):       # nearer the base the wrist runs into its limits
            for y in np.arange(-.32, .33, .03):
                spot = np.array([x, y])
                room = min((self._box_gap(spot, np.array([1.0, 0.0]), (2 * radius, 2 * radius), o)
                            for o in others), default=1.0)
                if room > 0.05:      # prefer spots the hand can also reach around later
                    cost = np.linalg.norm(spot - here) + 6 * max(0, 0.10 - room)
                    if best is None or cost < best[0]:
                        best = cost, spot
        return best and best[1]

    def _still_force(self, grip, steps=14, settle=8):
        """Mean wrist force while the arm holds its position."""
        state = self.world.proprio()
        goal, rotation, samples = state.position, state.rotation, []
        for tick in range(steps):
            state = self.arm._command(goal, rotation, grip)
            if tick >= settle:
                samples.append(state.force)
        return np.mean(samples, axis=0)

    def _free_spot(self, box, held):
        """Spread objects inside a container by keeping away from its contents."""
        inside = [i.center for n, i in self.map.items()
                  if n != held and self._container_of(n) == box.name]
        center = np.array(box.center)
        if self.extended:
            # Fill one side first. Shift mainly across the closing direction, where the open
            # fingers do not reach the rim.
            across = np.array([np.cos(self.yaw), np.sin(self.yaw)])
            closing = np.array([-across[1], across[0]])
            spots = [(a, b) for a in (-.038, .038, 0) for b in (0, -.02, .02)]
            room = [min((np.linalg.norm(center + a * across + b * closing - np.array(c)) for c in inside),
                        default=0) - 0.3 * abs(b) for a, b in spots]
            a, b = spots[int(np.argmax(room))]
            return center + a * across + b * closing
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
            edges = max(0.0, width - item.long)     # above zero when a square box would be held by two edges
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
                    cost = width + 2 * edges + 0.01 * abs(turn) + 0.5 * abs(shift) - min(gap, 0.02)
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

    def _shake_off(self):
        """Shift the open hand a little to both sides. A finger can sit in a ledge of a carton and carry it up again."""
        here, closing = self.world.proprio().position.copy(), np.array([-np.sin(self.yaw), np.cos(self.yaw), 0])
        for shift in (0.01, -0.01):
            self.arm.move(here + shift * closing, self.yaw, OPEN, force_limit=6, timeout=12)

    def _retreat(self, height, grip):
        x, y, z = self.world.proprio().position
        self.arm.move((x, y, max(z, height)), self.yaw, grip)
