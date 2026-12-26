"""Skills for a table with a cabinet, a stove and a wine rack (LIBERO-PRO goal and spatial suites).

They follow skills.py: a map that only changes on `look`, typed calls and failures with a reason. New are grasps at the
rim of bowls and plates, releases at an exact spot, tilted releases, dragging drawers open and turning a knob.
"""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .control import CLOSE, DOWN, EMPTY_OPENING, OPEN, Arm
from .sim import Percept
from .tabletop_perception import clusters
from .skills import FORCE_LIMIT, HAND_BOX, MAX_OPENING, MESSAGES, Result, Skills

TIP = 0.0092              # the fingertips reach this far below the controlled point
HAND = 0.031              # the hand starts this far above it
FINGER = (0.027, 0.021)   # thickness along and across the closing direction
FINGER_GAP = 0.0386       # inner side of an open finger, from the middle
RIM = dict(akita_black_bowl=(.0505, .020), plate=(.0605, .0065), ramekin=(.040, .018))      # radius, depth below the edge
DRAWER_FLOOR = 0.027      # the floor of a drawer is this far below its handle
FRONT_OF_STOVE = 0.10     # middle of the area in front of the stove, from its edge
OPENED = 0.147            # a drawer runs 16 cm
HOLD = 0.0                # keeps the fingers where they are
WIDE, NARROW = 0.078, 0.046      # finger gaps used to approach an object

MESSAGES.update({
    "drawer_closed": "That drawer is closed. Open it first.",
    "unknown_target": "There is no such place. Use an object name or one of the listed places.",
    "unknown_drawer": "The drawer must be top, middle or bottom.",
    "unknown_state": "The state must be on or off.",
    "not_seen": "The cameras do not see that part, so its position is unknown.",
    "hand_not_empty": "The gripper holds an object. Place it first.",
    "path_blocked": "Objects stand where the hand has to move. Put them somewhere else first.",
    "drawer_stuck": "The hand moved but the drawer did not follow far enough.",
    "drawer_slipped": "The drawer is still partly open.",
    "knob_slipped": "The knob did not turn far enough.",
})


CENTERED = .028          # farther from the middle of a plate or bowl than this, an object leans on its edge
PLATE_RADIUS = .069
PLATE_LIFT = (.14, .30)      # height and speed: high enough to hang free, so that it settles before the hand travels


def kind_of(name):
    return name.rsplit("_", 1)[0]


def flat(vector):
    return np.array([*vector, 0.0])


class TabletopSkills(Skills):
    PLACES = ("on_top_of_cabinet", "inside_top_drawer", "inside_middle_drawer", "inside_bottom_drawer", "stove",
              "stove_front", "wine_rack", "table")

    def __init__(self, world):
        super().__init__(world, extended=True)
        self.scene = None
        self._refused = []              # release spots where something was in the way
        self._offset = np.zeros(2)      # object centre seen from the hand, at yaw 0

    def _resolve(self, name):
        """A name as the model wrote it, completed if it can only mean one object: "bowl" where there is one bowl."""
        if name in self.map or name in self.PLACES:
            return name
        fits = [known for known in self.map if name.lower().replace(" ", "_") in known]
        return fits[0] if len(fits) == 1 else name

    # ---- tools ------------------------------------------------------------

    def look(self):
        self._clear_view()
        self.scene = self.world.perceive()
        self.map = dict(self.scene.objects)
        rows = {}
        for name, item in self.map.items():
            if name == self.held:
                rows[name] = dict(in_gripper=True)
                continue
            rows[name] = dict(x_cm=round(100 * item.center[0], 1), y_cm=round(100 * item.center[1], 1),
                              on=self._support_of(name), distance_cm=self._distances(name))
        data = dict(objects=rows)
        s = self.scene
        if s.cabinet:
            data["cabinet"] = dict(x_cm=round(100 * s.cabinet.center[0], 1), y_cm=round(100 * s.cabinet.center[1], 1),
                                   drawers={k: "open" if s.opened.get(k, 0) > .10 else "closed" for k in ("top", "middle", "bottom")})
        if s.stove:
            data["stove"] = dict(x_cm=round(100 * s.stove.center[0], 1), y_cm=round(100 * s.stove.center[1], 1),
                                 knob_turned_deg=self._knob_angle())
        if s.rack:
            data["wine_rack"] = dict(x_cm=round(100 * s.rack.center[0], 1), y_cm=round(100 * s.rack.center[1], 1))
        return Result(True, "look", data=data)

    def pick(self, object):
        def fail(code, **data):
            return Result(False, "pick", code, data)

        object = self._resolve(object)
        if object not in self.map:
            return fail("unknown_object")
        if self.held:
            return fail("hand_full", holding=self.held)
        item, kind = self.map[object], kind_of(object)
        grasps = self._rim_grasps(item, *RIM[kind]) if kind in RIM else self._body_grasps(item, kind)
        if not grasps:
            return fail("no_clear_grasp", blocked_by=self._neighbours(item))
        code = "no_clear_grasp"
        for cost, yaw, point, depth, gap in self._reachable_first(grasps, lambda g: ((*g[2], g[3]), self._down(g[1])), 3):
            self._shape_hand(gap)
            if self._travel(point, yaw, HOLD, 0.0) == "timeout":
                code = "motion_timeout"
                continue
            z = max(depth, self.scene.floor + TIP + .001)
            outcome = self._go((*point, z), self._leaning((*point, z), yaw), HOLD, speed=.20, force_limit=FORCE_LIMIT, tolerance=.004)
            stopped = self.world.proprio().position[2] - z
            if outcome != "reached" and stopped > .012:
                self._rise()
                code = "blocked"
                continue
            opening = self.arm.grip(CLOSE)
            if opening < EMPTY_OPENING / (3 if kind in RIM else 1):
                self._rise()
                code = "nothing_grasped"
                continue
            grasped = self.world.proprio().position.copy()
            self._rise(CLOSE, *(PLATE_LIFT if kind == "plate" else (.06, .30)))
            if self.world.proprio().opening < EMPTY_OPENING / (3 if kind in RIM else 1):
                self._rise()
                code = "lost_object"
                continue
            self.held, self._hang = object, grasped[2] - item.bottom
            self._offset = self._from_hand(np.array(item.center) - grasped[:2], yaw)
            if not self._see_held(kind, yaw):
                self.held = None
                self._rise()
                code = "lost_object"
                continue
            return Result(True, "pick", data=dict(holding=object))
        return fail(code)

    def place(self, target):
        def fail(code, **data):
            return Result(False, "place", code, data)

        target = self._resolve(target)
        if not self.held:
            return fail("hand_empty")
        name, kind = self.held, kind_of(self.held)
        goal = self._target(target, name)
        if isinstance(goal, str):
            return fail(goal, holding=name)
        spot, support = goal
        if target == "wine_rack":
            return self._place_on_rack(spot, support)
        spot, yaw, point = self._release_pose(spot, support, name, target)
        outcome = self._travel(point, yaw, CLOSE, self._reach_down if kind in RIM else self._hang, margin=self._radius(name) + np.linalg.norm(self._offset))
        if outcome != "reached":
            return self._lost("place") if outcome == "lost" else fail("motion_timeout", holding=name)
        if kind in RIM:      # it may have tipped on the way
            if not self._see_held(kind, yaw):
                return self._lost("place")
            point = np.array(spot) - Rotation.from_euler("z", yaw).as_matrix()[:2, :2] @ self._offset
        lowest = support + self._hang + (.004 if kind in RIM else .006)
        outcome = self._go((*point, lowest), yaw, CLOSE, speed=.12, holding=False, force_limit=FORCE_LIMIT, timeout=90, tolerance=.004)
        if outcome == "contact" and "bowl" not in kind_of(target) and self.world.proprio().position[2] > lowest + .03:
            self._rise(CLOSE)
            self._refused.append(np.array(spot))
            return self.place(target) if len(self._refused) < 3 else fail("blocked", holding=name)
        self.held, self._refused = None, []
        self._let_go()
        self.map[name] = replace(self.map[name], center=(float(spot[0]), float(spot[1])), bottom=float(support),
                                 top=float(support + self.map[name].top - self.map[name].bottom))
        return Result(True, "place", data=dict(released_at=target))

    def open_drawer(self, drawer):
        """Press the fingertips on the handle from above, drag it out, look, and pull again if it is not out far enough."""
        for attempt in range(4):
            result = self._pull(drawer, attempt)
            if not result.ok:
                return result
            self._clear_view()
            self.scene = self.world.perceive()
            out = self.scene.opened.get(drawer, 0)
            if out >= OPENED:
                return Result(True, "open_drawer", data=dict(drawer=drawer, open_cm=round(100 * out, 1)))
        return Result(False, "open_drawer", "drawer_stuck", dict(drawer=drawer, open_cm=round(100 * out, 1)))

    def _pull(self, drawer, attempt=0):
        def fail(code, **data):
            return Result(False, "open_drawer", code, data)

        if drawer not in ("top", "middle", "bottom"):
            return fail("unknown_drawer")
        if self.held:
            return fail("hand_not_empty", holding=self.held)
        if drawer not in self.scene.handles:
            return fail("not_seen")
        handle, front = self.scene.handles[drawer], flat(self.scene.front)
        blockers = self._in_front_of(handle)
        if blockers:
            return fail("path_blocked", blocked_by=blockers)
        self._clear_view()
        options = []
        for angle in (25, 32, 18):
            for flip in (1, -1):
                rotation = self._tilted(front, np.deg2rad(angle), flip)
                point = rotation[:, 2]
                under = np.cross(np.cross(point, [0, 0, -1.0]), point)      # lower side of the finger
                corner = TIP * point + .0105 * under / np.linalg.norm(under)
                # The handle is 16 mm deep with a 16 mm gap behind it. The lower corner of the fingertips goes into that gap.
                contact = handle - .024 * front + np.array([0, 0, .004]) - corner
                first, second = self.world.reach(contact, rotation), self.world.reach(contact + .17 * front, rotation)
                if max(first[0], second[0]) < .01:
                    options.append((abs(angle - 25) / 100 - min(first[1], second[1], .3), flip, rotation, contact))
        if not options:
            return fail("out_of_reach")
        # A second try turns the hand the other way round, if the arm can reach that.
        options.sort(key=lambda o: o[0])
        if attempt % 2:
            options = [o for o in options if o[1] != options[0][1]] or options
        _, _, rotation, contact = options[min(attempt // 2, len(options) - 1)]
        self.arm.grip(CLOSE)
        over = contact + np.array([0, 0, .012])
        start = over + .07 * front
        above = start.copy()
        above[2] = max(self._height((self.world.proprio().position[:2], start[:2]), 0.0, .05), start[2])
        self._rise(CLOSE, to=above[2])
        self._go(above, rotation, CLOSE)
        self._go(start, rotation, CLOSE, tolerance=.004)
        self._go(over, rotation, CLOSE, speed=.15, force_limit=8, tolerance=.003, timeout=60)
        self._go(contact, rotation, CLOSE, speed=.06, force_limit=5, tolerance=.002, timeout=30)
        begin = self.world.proprio().position.copy()
        # Pull while pushing down: the reference runs below the handle, so the arm keeps pressing.
        goal = begin + max(.05, .19 - self.scene.opened.get(drawer, 0)) * front
        self._drag(begin, goal, rotation, press=.02)
        here = self.world.proprio().position.copy()
        # Up out of the gap behind the handle first, then away from the drawer.
        self._go(here + .02 * front + (0, 0, .03), rotation, CLOSE, speed=.15, tolerance=.008)
        self._go(here + .06 * front + (0, 0, .06), rotation, CLOSE, tolerance=.015)
        return Result(True, "open_drawer")

    def close_drawer(self, drawer):
        """Push the drawer in with the closed fingers."""
        def fail(code, **data):
            return Result(False, "close_drawer", code, data)

        if self.held:
            return fail("hand_not_empty", holding=self.held)
        drawer = drawer.removeprefix("inside_").removesuffix("_drawer")
        handle, front = self.scene.handles.get(drawer), self.scene.front
        if handle is None:
            return fail("not_seen")
        out = self.scene.opened.get(drawer, 0)
        if out < .015:
            return Result(True, "close_drawer", data=dict(drawer=drawer))
        start = np.array([*(handle[:2] + .045 * front[:2]), handle[2] + TIP - .004])
        across = np.arctan2(front[1], front[0])      # the narrow side of the hand faces the drawer
        yaw = min(((across + turn + np.pi) % (2 * np.pi) - np.pi for turn in (0, np.pi)),
                  key=lambda y: -self.world.reach(start, self._down(y))[1])
        self.arm.grip(CLOSE)
        self._travel(start[:2], yaw, CLOSE, 0.0)
        self._go(start, yaw, CLOSE, speed=.2, force_limit=FORCE_LIMIT, tolerance=.006)
        self._go(start - flat(front) * (out + .035), yaw, CLOSE, speed=.15, tolerance=.008)
        self._rise(CLOSE)
        self._clear_view()
        self.scene = self.world.perceive()
        left = self.scene.opened.get(drawer, 0)
        if left > .03:
            return fail("drawer_slipped", drawer=drawer, still_open_cm=round(100 * left))
        return Result(True, "close_drawer", data=dict(drawer=drawer))

    def turn_stove(self, state):
        """Turn the knob, look, and try again if it needs more.

        On: grip the ridge and turn the wrist. Off: push the ridge against its stop with the closed fingers, because
        the wrist has no room to go past the stop when the knob is close to the base.
        """
        def fail(code, **data):
            return Result(False, "turn_stove", code, data)

        if state not in ("on", "off"):
            return fail("unknown_state")
        if self.held:
            return fail("hand_not_empty", holding=self.held)
        knob = self.scene.knob
        if knob is None:
            return fail("not_seen")
        for skip in range(3):
            twisted = state == "on" and skip < 2 and self._twist_knob()
            if not twisted and not self._push_knob(1 if state == "on" else -1, skip):
                return fail("out_of_reach")
            self._clear_view()
            self.scene = self.world.perceive()
            angle = self._knob_angle()
            if angle is None or (angle >= 40 if state == "on" else angle <= 3):
                break
        else:
            return fail("knob_slipped", knob_turned_deg=angle)
        return Result(True, "turn_stove", data=dict(turned=state))

    # ---- what the agent is told -----------------------------------------------

    def _support_of(self, name):
        """What the object rests on or in, judged from the map."""
        s, item = self.scene, self.map[name]
        center = np.array(item.center)
        if item.bottom < s.floor + .012:
            if s.stove and s.knob and np.linalg.norm(center - self._target("stove_front", name)[0][0]) < .038:
                return "stove_front"
            return "table"
        best = None
        places = [(n, o) for n, o in self.map.items() if n != name]
        places += [(n, b) for n, b in (("stove", s.stove), ("wine_rack", s.rack)) if b]
        for other, box in places:
            if self._inside(center, box) and (best is None or box.top > best[1]) and box.bottom < item.bottom + .005:
                best = other, box.top
        if s.cabinet:
            if self._inside(center, s.cabinet) and item.bottom > s.cabinet.top - .02:
                return "on_top_of_cabinet"
            for drawer, out in s.opened.items():
                offset = (center - s.handles[drawer][:2]) @ s.front
                if out > .05 and -.03 - out - .02 < offset < 0 and abs(item.bottom - s.handles[drawer][2] + DRAWER_FLOOR) < .03:
                    return f"inside_{drawer}_drawer"
        if best and best[0] in self.map and np.linalg.norm(center - self.map[best[0]].center) > CENTERED:
            return f"the edge of {best[0]}, not centered"
        return best[0] if best else "table"

    @staticmethod
    def _inside(point, box):
        offset = point - np.array(box.center)
        narrow = np.array([np.cos(box.axis), np.sin(box.axis)])
        return abs(offset @ narrow) < box.narrow / 2 and abs(offset @ (-narrow[1], narrow[0])) < box.long / 2

    def _distances(self, name):
        """Horizontal distance to every other object, nearest first."""
        center = np.array(self.map[name].center)
        rows = {n: round(100 * float(np.linalg.norm(np.array(o.center) - center)), 1)
                for n, o in self.map.items() if n != name}
        return dict(sorted(rows.items(), key=lambda row: row[1]))

    def _twist_knob(self, turn=np.deg2rad(70)):
        knob = self.scene.knob
        center, ridge = np.array(knob.center), self.scene.knob_axis
        away = np.array([np.cos(ridge), np.sin(ridge)])
        away *= np.sign(away @ (center - self.world.arm_base()[:2])) or 1.0      # the half of the ridge that is easier to reach

        def pose(yaw, part, lever, lean):      # the hand follows the ridge around the middle of the knob
            spin = Rotation.from_euler("z", part * turn).as_matrix()
            tilt = Rotation.from_rotvec(lean * np.cross([0, 0, 1], flat(away))).as_matrix()      # the wrist leans away from the base
            return np.array([*(center + spin[:2, :2] @ (lever * away)), knob.top - .017]), spin @ tilt @ self._down(yaw)

        options = []
        for lean in np.deg2rad((0, 20, 35)):
            for lever in (.012, .022):
                yaw = (ridge + turn / 2 + np.pi / 2) % np.pi - np.pi / 2 - turn / 2      # close across the ridge
                margins = [self.world.reach(*pose(yaw, part, lever, lean)) for part in (0, 1)]
                if max(m[0] for m in margins) < .01:
                    options.append((min(.5, *(m[1] for m in margins)) - .1 * lean, yaw, lever, lean))
        if not options:
            return False
        _, yaw, lever, lean = max(options, key=lambda o: o[0])
        start, rotation = pose(yaw, 0, lever, lean)
        self._shape_hand(.055)
        self._travel(start[:2], yaw, HOLD, 0.0)
        self._go(start + (0, 0, .05), rotation, HOLD, tolerance=.01)
        self._go(start, rotation, HOLD, speed=.2, force_limit=FORCE_LIMIT, tolerance=.004)
        self.arm.grip(CLOSE)
        for part in np.linspace(0, 1, 9)[1:]:
            if self.world.proprio().opening < .012:      # the ridge slipped out
                break
            self._go(*pose(yaw, part, lever, lean), CLOSE, timeout=10)
        self.yaw = yaw
        self._let_go()
        return True

    def _push_knob(self, sign, skip):
        """One push along an arc around the knob. The hand keeps its direction, so any comfortable one will do."""
        knob, ridge = self.scene.knob, self.scene.knob_axis
        center, angle = np.array(knob.center), self._knob_angle() or 0
        # On: 70 degrees from the off position. Off: past the stop, which ends the push by its force.
        sweep = np.deg2rad(max(20, 75 - angle) if sign > 0 else max(20, angle + 25))

        def point(part, half, lever):
            arm = np.array([np.cos(ridge), np.sin(ridge)]) * half
            side = -sign * np.array([-arm[1], arm[0]])
            turn = Rotation.from_euler("z", sign * part * sweep).as_matrix()[:2, :2]
            return np.array([*(center + turn @ (lever * arm + (.034 - .014 * min(1, 4 * part)) * side)), knob.top - .014])

        options = []
        for half in (1, -1):
            for lever in (.024,):
                for yaw in np.deg2rad((0, 45, -45, 90)):
                    for lean in np.deg2rad((0, 20)):
                        out = (center - self.world.arm_base()[:2]) / np.linalg.norm(center - self.world.arm_base()[:2])
                        rotation = Rotation.from_rotvec(lean * np.cross([0, 0, 1], flat(out))).as_matrix() @ self._down(yaw)
                        checks = [self.world.reach(point(part, half, lever), rotation) for part in (0, .5, 1)]
                        if max(c[0] for c in checks) < .01:
                            options.append((min(.5, *(c[1] for c in checks)) - .1 * lean - .02 * abs(yaw), half, lever, yaw, rotation))
        if not options:
            return False
        options.sort(key=lambda o: -o[0])
        _, half, lever, yaw, rotation = options[min(skip, len(options) - 1)]
        self.arm.grip(CLOSE)
        start = point(0, half, lever)
        self._travel(start[:2], yaw, CLOSE, 0.0)
        self._go(start + (0, 0, .05), rotation, CLOSE, tolerance=.01)
        self._go(start, rotation, CLOSE, speed=.2, force_limit=FORCE_LIMIT, tolerance=.004)
        for part in np.linspace(0, 1, 9)[1:]:
            self._go(point(part, half, lever), rotation, CLOSE, speed=.15, timeout=10)
            if sign < 0 and np.linalg.norm(self.world.proprio().force) > 35:      # the stop of the knob
                break
        self.yaw = yaw
        self._rise(CLOSE)
        return True

    def _knob_angle(self):
        """Angle of the ridge from the line between knob and burner, -90 to 90 degrees. Zero is off."""
        s = self.scene
        if not s.knob or not s.stove:
            return None
        line = np.subtract(s.stove.center, s.knob.center)
        angle = np.rad2deg(s.knob_axis - np.arctan2(line[1], line[0]))
        return int(round((angle + 90) % 180 - 90))

    # ---- motion -------------------------------------------------------------

    @staticmethod
    def _from_hand(offset, yaw):
        return Rotation.from_euler("z", -yaw).as_matrix()[:2, :2] @ offset

    def _see_held(self, kind, yaw):
        """Look at the object in the hand: how low it hangs and where its centre is. Rims make bowls and plates tip."""
        hand = self.world.proprio().position
        points = self.world.perceive().clouds[kind]
        near = points[(np.linalg.norm(points[:, :2] - hand[:2], axis=1) < .17) & (points[:, 2] > hand[2] - .20)
                      & (points[:, 2] < hand[2] + .03)]
        parts = [p for p in clusters(near, .012) if np.linalg.norm(p - hand, axis=1).min() < .05] if len(near) > 40 else []
        if not parts:
            return False
        if kind not in RIM:      # held at its middle, it stays as it was; the fingers hide too much of it to measure
            return True
        points = np.concatenate(parts)
        low, high = np.percentile(points, [1, 99], axis=0)
        center = (low + high)[:2] / 2
        self._hang = float(hand[2] - low[2])
        self._reach_down = max(self._hang, .135) if kind == "plate" else self._hang + .01      # on the way it may tip further
        if kind == "plate" and high[2] - low[2] > .06:
            # It hangs from the hand. Set down, it stands on its lower edge and falls over, the way it already leans.
            _, _, axes = np.linalg.svd(points - points.mean(0), full_matrices=False)
            fall = axes[2][:2] / np.linalg.norm(axes[2][:2])
            along = np.array([-fall[1], fall[0]])
            foot = (points[points[:, 2] < low[2] + .015][:, :2] @ fall).mean()
            tip = (points[points[:, 2] > high[2] - .015][:, :2] @ fall).mean()
            sideways = np.percentile(points[:, :2] @ along, [2, 98]).mean()
            center = (foot + PLATE_RADIUS * np.sign(tip - foot)) * fall + sideways * along
        self._offset = self._from_hand(center - hand[:2], yaw)
        return True

    def _shape_hand(self, gap):
        """Open or close the fingers to a gap and keep it."""
        for _ in range(30):
            state = self.world.proprio()
            if abs(state.opening - gap) < .004 or gap >= WIDE and state.opening > WIDE - .004:
                break
            self.arm._command(state.position, state.rotation, OPEN if state.opening < gap else CLOSE)

    def _go(self, goal, rotation, grip, speed=.30, timeout=None, **options):
        """Like `Arm.move`, but gives up soon after the time the distance should take."""
        distance = np.linalg.norm(np.asarray(goal) - self.world.proprio().position)
        return self.arm.move(goal, rotation, grip, speed=speed,
                             timeout=timeout or int(20 * distance / speed) + 22, **options)

    def _let_go(self):
        """Open just enough to free the object, so that the fingers do not push against a bowl or drawer from inside."""
        self._shape_hand(self.world.proprio().opening + .020)
        self._rise(HOLD, .06)
        self._shape_hand(WIDE)

    def _rise(self, grip=OPEN, by=.08, speed=.30, to=None):
        here, rotation = self.world.proprio().position.copy(), self.world.proprio().rotation
        here[2] = max(here[2] + (0 if to else by), to or 0)
        return self._go(here, rotation, grip, speed, tolerance=.015, timeout=60)

    def _ceiling(self, point):
        """Highest reachable position of a hand that points down: the stretched arm is a sphere around the shoulder."""
        base = self.world.arm_base()
        radius = np.linalg.norm(np.asarray(point)[:2] - base[:2]) - .088
        return base[2] + .333 - .210 + np.sqrt(max(0.0, .665 ** 2 - radius ** 2))

    def _closer(self, point, height):
        base, spot = self.world.arm_base()[:2], np.array(point[:2], float)
        while self._ceiling(spot) < height and np.linalg.norm(spot - base) > .35:
            spot -= .01 * (spot - base) / np.linalg.norm(spot - base)
        return spot

    def _travel(self, point, yaw, grip, hang, margin=0.0):
        """Up, across and stop above the goal, high enough for everything on the way."""
        here = self.world.proprio().position.copy()
        height = self._height((here[:2], np.array(point)), hang, margin)
        last = min(height, self._ceiling(point))
        speed = .20 if self.held and kind_of(self.held) in RIM else .30
        self._rise(grip, to=min(height, self._ceiling(here)))
        # Far from the base the stretched arm cannot go that high: cross closer to the base.
        legs = [self._closer(end, height) for end in (here, point) if self._ceiling(end) < height - .005]
        for spot in legs:
            self._go((*spot, height), yaw, grip, speed, tolerance=.02)
        outcome = self._go((*point, last), yaw, grip, speed, tolerance=.008)
        self.yaw = yaw
        if self.held and self.world.proprio().opening < EMPTY_OPENING / 3:
            return "lost"
        off = np.linalg.norm(self.world.proprio().position[:2] - np.array(point))
        return "timeout" if outcome == "timeout" and off > .03 else "reached"

    def _clear_view(self):
        """Move the hand up and back, out of the cameras' way."""
        here = self.world.proprio().position.copy()
        goal = self.home + (-.10, 0, .08)
        grip = CLOSE if self.held else OPEN
        height = max(goal[2], self._height((here[:2], goal[:2]), self._hang if self.held else 0.0, .06)) if self.scene else goal[2]
        self._rise(grip, to=min(height, self._ceiling(here)))
        self._go((*goal[:2], height), 0.0, grip, tolerance=.03)
        self.yaw = 0.0
        if self.held and self.world.proprio().opening < EMPTY_OPENING / 3:
            self.held = None

    def _height(self, path, hang, margin):
        """Lowest height of the hand that clears everything along a straight line."""
        start, end = path
        height = self.scene.floor + .05 + max(hang, TIP)
        spots = [start + t * (end - start) for t in np.linspace(0, 1, 12)]
        for box in self._obstacles():
            if box.name == self.held:
                continue
            gap = min(self._distance(spot, box) for spot in spots)
            if gap < max(margin, .02) + .012:
                height = max(height, box.top + max(hang, TIP) + .02)
            if gap < HAND_BOX[0] / 2 + .01:
                height = max(height, box.top - HAND + .02, box.top + TIP + .015 if gap < .075 and not hang else 0)
        return height

    @staticmethod
    def _distance(point, box):
        offset = point - np.array(box.center)
        narrow = np.array([np.cos(box.axis), np.sin(box.axis)])
        a, b = abs(offset @ narrow) - box.narrow / 2, abs(offset @ (-narrow[1], narrow[0])) - box.long / 2
        return float(np.hypot(max(a, 0), max(b, 0)))

    def _drag(self, begin, goal, rotation, press):
        steps = 55
        for tick in range(steps + 6):
            part = min(1, tick / steps)
            reference = begin + part * (goal - begin)
            state = self.world.proprio()
            reference = state.position + np.clip(reference - state.position, -.05, .05)
            reference[2] = min(begin[2], state.position[2]) - press
            self.arm._command(reference, rotation, CLOSE)

    @staticmethod
    def _tilted(front, angle, flip):
        """Hand pointing into the cabinet and down, thin side vertical; `angle` is measured from the horizontal."""
        point = -np.cos(angle) * front - np.array([0, 0, np.sin(angle)])
        side = flip * np.array([-front[1], front[0], 0])
        return np.stack([np.cross(side, point), side, point], 1)

    def _lost(self, skill):
        self.held = None
        self._rise()
        return Result(False, skill, "lost_object", {})

    # ---- planning -------------------------------------------------------------

    @staticmethod
    def _down(yaw):
        return Rotation.from_euler("z", yaw).as_matrix() @ DOWN

    def _leaning(self, position, yaw):
        """The hand, tilted around its closing direction if the folded arm cannot point straight down so close to its base."""
        best, best_margin = yaw, 0
        for lean in np.deg2rad((0, 15, -15, 25, -25)):
            closing = np.array([np.cos(yaw + np.pi / 2), np.sin(yaw + np.pi / 2), 0])
            rotation = Rotation.from_rotvec(lean * closing).as_matrix() @ self._down(yaw)
            error, margin, _ = self.world.reach(position, rotation)
            if error < .01 and margin > best_margin + .05:
                best, best_margin = rotation if lean else yaw, margin
            if best_margin > .15:
                break
        return best

    def _arm_hits(self, body):
        """Would the forearm or the wrist be inside the cabinet or the rack?"""
        for box in (self.scene.cabinet, self.scene.rack):
            if box:
                offset = body - (*box.center, 0)
                a = np.abs(offset @ (np.cos(box.axis), np.sin(box.axis), 0)) - box.narrow / 2
                b = np.abs(offset @ (-np.sin(box.axis), np.cos(box.axis), 0)) - box.long / 2
                if ((a < .01) & (b < .01) & (body[:, 2] < box.top + .01)).any():
                    return True
        return False

    def _reachable_first(self, options, pose, count, tries=16):
        """The cheapest options (cost first in each tuple) that keep the arm away from its joint limits."""
        good, poor = [], []
        for option in sorted(options, key=lambda o: o[0])[:tries]:
            error, margin, body = self.world.reach(*pose(option))
            if self._arm_hits(body):
                margin = min(margin, .02)
            if error < .01 and margin > .35:
                good.append(option)
                if len(good) == count:
                    break
            elif error < .01:
                poor.append((-margin, option))
        return good or [option for _, option in sorted(poor, key=lambda o: o[0])[:1]]

    def _obstacles(self):
        s = self.scene
        boxes = list(self.map.values())
        for box in (s.cabinet, s.stove, s.knob, s.rack):
            if box:
                boxes.append(box)
        if s.cabinet and s.front is not None:
            along = np.array([-s.front[1], s.front[0]])
            axis = float(np.arctan2(s.front[1], s.front[0]) % np.pi)
            for name, handle in s.handles.items():
                boxes.append(Percept(f"{name}_handle", tuple(handle[:2] - .008 * s.front), handle[2] - .008, handle[2] + .008, .016, .09, axis))
                out = s.opened.get(name, 0)
                if out > .03:
                    edge, wall = handle[:2] - .035 * s.front, handle[2] + .034
                    boxes.append(Percept(f"{name}_wall", tuple(edge), handle[2] - .03, wall, .012, .22, axis))
                    for side in (-1, 1):
                        middle = edge - out / 2 * s.front + side * .107 * along
                        boxes.append(Percept(f"{name}_wall", tuple(middle), handle[2] - .03, wall, out, .012, axis))
        return boxes

    def _gap(self, point, yaw, z, skip=(), opening=WIDE):
        """Free space around the open hand at a grasp or release pose, negative when something is hit."""
        closing = np.pi / 2 + yaw
        axis = np.array([np.cos(closing), np.sin(closing)])
        parts = [(sign * axis * (opening / 2 + FINGER[0] / 2), FINGER, z - TIP) for sign in (-1, 1)]
        parts.append((np.zeros(2), HAND_BOX, z + HAND))
        return min((self._box_gap(np.array(point) + offset, axis, size, box)
                    for offset, size, low in parts for box in self._obstacles()
                    if box.name not in skip and box.top > low + .002), default=1.0)

    def _rim_grasps(self, item, radius, depth):
        """Grasps around the edge. Where the camera sees the edge, its measured height and radius are used,
        because a bowl that leans on something has a high and a low side."""
        center, found = np.array(item.center), []
        cloud = self.scene.clouds.get(kind_of(item.name))
        cloud = cloud[(np.linalg.norm(cloud[:, :2] - center, axis=1) < radius + .03) & (cloud[:, 2] > item.bottom - .02)]
        direction = np.arctan2(cloud[:, 1] - center[1], cloud[:, 0] - center[0])
        edges = {}
        for angle in np.deg2rad(np.arange(0, 360, 15)):
            sector = cloud[np.abs((direction - angle + np.pi) % (2 * np.pi) - np.pi) < .15]
            if len(sector) > 12:
                top = np.percentile(sector[:, 2], 95)
                rim = sector[sector[:, 2] > top - .006]
                edges[angle] = top, float(np.median(np.linalg.norm(rim[:, :2] - center, axis=1)))
        leans = len(edges) > 8 and np.ptp([top for top, _ in edges.values()]) > .015
        for angle in np.deg2rad(np.arange(0, 360, 15)):
            z, reach, low = item.top - depth, radius, 0.0
            if leans:
                if angle not in edges:
                    continue
                top, reach = edges[angle]
                z, low = top - depth, max(t for t, _ in edges.values()) - top
            point = center + reach * np.array([np.cos(angle), np.sin(angle)])
            yaw = angle % np.pi - np.pi / 2
            gap = self._gap(point, yaw, z, (item.name,), NARROW)
            if gap > .002 and self._can_reach(point):
                found.append((.02 * abs(yaw) - 2 * min(gap, .015) + 3 * low + self._stretch(point), yaw, point, z, NARROW))
        return found

    def _body_grasps(self, item, kind):
        found = []
        z = item.top - .022 if kind == "wine_bottle" else item.bottom + .011
        slack = max(0.0, item.long / 2 - .02) if kind != "wine_bottle" else 0.0
        along = np.array([-np.sin(item.axis), np.cos(item.axis)])
        lifts = (0.0,) if kind == "wine_bottle" else (0.0, .004)      # gripping higher keeps the hand above low neighbours
        for turn in np.deg2rad((0, 15, -15, 30, -30, 45, -45, 90)):
            width = item.narrow / abs(np.cos(turn)) if abs(turn) < 1 else item.long
            if width > MAX_OPENING - .012:
                continue
            opening = min(WIDE, width + .025)
            yaw = (item.axis + turn) % np.pi - np.pi / 2
            for shift in np.linspace(-slack, slack, 5) if slack and abs(turn) < 1 else (0.0,):
                for lift in lifts:
                    point = np.array(item.center) + shift * along
                    gap = self._gap(point, yaw, z + lift, (item.name,), opening)
                    if gap > .001 and self._can_reach(point):
                        cost = .02 * abs(yaw) + .05 * min(abs(turn), .6) + abs(shift) - 2 * min(gap, .01) + 2 * lift
                        found.append((cost + self._stretch(point), yaw, point, z + lift, opening))
        return found

    def _neighbours(self, item):
        """What keeps the hand away: a drawer that is open above the object, else movable objects within the span of the
        hand, nearest first."""
        for box in self._obstacles():
            if box.name.endswith("_wall") and box.bottom > item.top - .02 and self._distance(np.array(item.center), box) < HAND_BOX[0] / 2:
                if self._under_drawer(item, box.name[:-5]):
                    return [f"inside_{box.name[:-5]}_drawer"]
        gaps = {n: self._distance(np.array(item.center), o) for n, o in self.map.items() if n != item.name}
        return [n for n in sorted(gaps, key=gaps.get) if gaps[n] < HAND_BOX[0] / 2 + .02][:2]

    def _under_drawer(self, item, drawer):
        handle, front = self.scene.handles[drawer], self.scene.front
        offset = np.array(item.center) - handle[:2]
        size = item.long / 2
        return offset @ front - size < .02 and offset @ front + size > -self.scene.opened[drawer] - .04 \
            and abs(offset @ (-front[1], front[0])) < .12 + size

    def _stretch(self, point):
        """Cost of points far from the base, where the arm is nearly straight."""
        return 1.5 * max(0.0, np.linalg.norm(np.asarray(point) - self.world.arm_base()[:2]) - .68)

    def _can_reach(self, point):
        return -.50 <= point[0] <= .28 and abs(point[1]) <= .42

    def _radius(self, name):
        return self.map[name].long / 2 if name in self.map else .05

    def _in_front_of(self, handle):
        """Objects that the hand would hit while it pulls a drawer out."""
        front = self.scene.front
        along = np.array([-front[1], front[0]])
        found = []
        for name, item in self.map.items():
            offset = np.array(item.center) - handle[:2]
            size = item.long / 2
            if 0 < offset @ front + size and offset @ front - size < .27 and abs(offset @ along) < HAND_BOX[0] / 2 + size + .005 \
                    and item.top > handle[2] - .015:
                found.append(name)
        return found

    def _release_pose(self, spot, support, name, target):
        """Hand position and yaw that bring the held object over the spot and leave room to open."""
        spots = self._roomy(spot, name, support) if isinstance(spot, list) else [(0.0, np.array(spot))]
        options, z = [], support + self._hang
        skip = (name, target) + (("cabinet",) if target == "on_top_of_cabinet" else ("stove",) if target == "stove" else ())
        for extra, spot in spots:
            for yaw in np.deg2rad(np.arange(-90, 91, 15)):
                point = spot - Rotation.from_euler("z", yaw).as_matrix()[:2, :2] @ self._offset
                gap = self._gap(point, yaw, z, skip, NARROW)
                cost = (0 if gap > .003 else 10 - 100 * gap) + .02 * abs(yaw - self.yaw) - min(gap, .02) + 5 * extra
                options.append((cost + self._stretch(point), yaw, point, spot))
        best = self._reachable_first(options, lambda o: ((*o[2], z), self._down(o[1])), 1)
        if best:
            return best[0][3], best[0][1], best[0][2]
        return spots[0][1], self.yaw, spots[0][1] - self._offset

    def _target(self, target, held):
        """Where the bottom centre of the held object should go: (x, y), height. Or an error code."""
        s = self.scene
        if target in self.map and target != held:
            item = self.map[target]
            inside = .010 if kind_of(target) == "akita_black_bowl" else .006 if kind_of(target) == "plate" else item.top - item.bottom
            return np.array(item.center), item.bottom + inside
        if target == "on_top_of_cabinet" and s.cabinet:
            return self._grid(s.cabinet, .06), s.cabinet.top
        if target.startswith("inside_") and target.endswith("_drawer"):
            drawer = target.split("_")[1]
            if drawer not in s.handles:
                return "not_seen"
            if s.opened.get(drawer, 0) < .10:
                return "drawer_closed"
            handle = s.handles[drawer]
            edge = handle[:2] - .035 * s.front
            return edge - (s.opened[drawer] / 2 - .003) * s.front, handle[2] - DRAWER_FLOOR
        if target == "stove" and s.stove:
            return self._grid(s.stove, .05), s.stove.top
        if target == "stove_front" and s.stove and s.knob:
            away = np.array(s.stove.center) - np.array(s.knob.center)
            away /= np.linalg.norm(away)
            middle, side = np.array(s.stove.center) + (s.stove.long / 2 + FRONT_OF_STOVE) * away, np.array([-away[1], away[0]])
            return [middle + a * away + b * side for a in (0, .01) for b in (0, .01, -.01, .018, -.018)], s.floor
        if target == "wine_rack" and s.rack:
            return self._rack_spot()
        if target == "table":
            spot = self._free_table_spot(held)
            return (spot, s.floor) if spot is not None else "no_free_spot"
        return "unknown_target"

    @staticmethod
    def _grid(box, reach):
        axis = np.array([np.cos(box.axis), np.sin(box.axis)])
        side = np.array([-axis[1], axis[0]])
        steps = (0, reach / 2, -reach / 2, reach, -reach)
        return [np.array(box.center) + a * min(1, box.narrow / box.long) * axis + b * side for a in steps for b in steps]

    def _roomy(self, spots, held, support):
        """Spots in order of preference: free of whatever stands above the support, close to the first one."""
        radius = self.map[held].long / 2 if held in self.map else .05
        others = [o for o in self._obstacles() if o.name != held and o.top > support + .012 and "handle" not in o.name]
        cost = [.1 * np.linalg.norm(spot - spots[0])
                - min(min((self._distance(spot, o) for o in others), default=1) - radius, .02) for spot in spots]
        cost = [c + sum(np.linalg.norm(spot - o) < .03 for o in self._refused) for c, spot in zip(cost, spots)]
        return [(cost[i], spots[i]) for i in np.argsort(cost)[:6]]

    def _free_table_spot(self, held):
        """Nearest table spot with room for the object and the hand, away from furniture and drawers."""
        here = self.world.proprio().position[:2]
        others = [o for o in self._obstacles() if o.name != held]
        front, best = self.scene.front, None
        for x in np.arange(-.30, .13, .03):
            for y in np.arange(-.33, .34, .03):
                spot = np.array([x, y])
                room, way = min((self._distance(spot, o) for o in others), default=1.0) - self._radius(held), False
                if self.scene.cabinet is not None and front is not None:      # keep the way of the drawers free
                    offset = spot - self.scene.cabinet.center
                    way = offset @ front > 0 and abs(offset @ (-front[1], front[0])) < .20 and offset @ front < .45
                if room > .035:
                    cost = way + np.linalg.norm(spot - here) + 4 * max(0, .09 - room) + self._stretch(spot)
                    if best is None or cost < best[0]:
                        best = cost, spot
        return best and best[1]

    # ---- wine rack ------------------------------------------------------------

    def _rack_spot(self):
        """Lower edge of the upper board and the direction it rises in."""
        points = self.scene.rack_points
        high = points[points[:, 2] > self.scene.floor + .215]
        center = high[:, :2].mean(0)
        _, _, axes = np.linalg.svd(np.c_[high[:, :2] - center, high[:, 2] - high[:, 2].mean()], full_matrices=False)
        normal = axes[2] * np.sign(axes[2][2])
        downhill = normal[:2] / np.linalg.norm(normal[:2])
        self._downhill, self._slope = downhill, float(np.arccos(np.clip(normal[2], -1, 1)))
        along = np.array([-downhill[1], downhill[0]])
        reach = np.percentile(high[:, :2] @ downhill, 98)
        middle = np.percentile(high[:, :2] @ along, [2, 98]).mean()
        edge = downhill * reach + along * middle
        plane = high.mean(0)
        height = plane[2] - (edge - plane[:2]) @ normal[:2] / normal[2]
        return edge, float(height)

    def _place_on_rack(self, edge, height):
        name, uphill = self.held, -self._downhill
        tilt = np.deg2rad(38) if kind_of(name) == "wine_bottle" else 0.0
        inward = .035 if kind_of(name) == "wine_bottle" else .05
        spot = np.array([*(edge + inward * uphill), height + inward * np.tan(self._slope) + .012])
        yaw = self.yaw
        lean = Rotation.from_rotvec(tilt * np.cross([0, 0, 1], flat(uphill))).as_matrix()
        rotation = lean @ Rotation.from_euler("z", yaw).as_matrix() @ DOWN
        # From the held object's bottom centre to the hand, in the upright pose, then leaned with it.
        lever = np.array([*(-Rotation.from_euler("z", yaw).as_matrix()[:2, :2] @ self._offset), self._hang])
        goal = spot + lean @ lever
        before = goal + .10 * flat(self._downhill) + np.array([0, 0, .06])
        self._travel(before[:2], yaw, CLOSE, self._hang)
        top = self.world.proprio().position[2]
        self._go((*before[:2], max(top, before[2])), rotation, CLOSE, tolerance=.015)
        self._go(before, rotation, CLOSE, tolerance=.015)
        self._go(goal + np.array([0, 0, .03]), rotation, CLOSE, speed=.2, tolerance=.01)
        self._go(goal, rotation, CLOSE, speed=.10, force_limit=8, timeout=60)
        self.held = None
        self.arm.grip(OPEN)
        self._rise()
        return Result(True, "place", data=dict(released_at="wine_rack"))
