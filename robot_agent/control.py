"""Cartesian motion on top of the operational-space impedance controller."""

import numpy as np
from scipy.spatial.transform import Rotation

STEP_HZ = 20
POSITION_SCALE = 0.05   # metres commanded by a unit action
ROTATION_SCALE = 0.5    # radians commanded by a unit action
GAIN = 2.5              # the controller covers only part of a commanded delta per step
LEAD = 0.05             # how far the reference may run ahead of the arm
DOWN = np.diag([1.0, -1.0, -1.0])
OPEN, CLOSE = -1.0, 1.0
EMPTY_OPENING = 0.006   # fingers this close together hold nothing


class Arm:
    def __init__(self, world):
        self.world = world

    def _command(self, reference, target_rotation, grip):
        state = self.world.proprio()
        action = np.zeros(7)
        action[:3] = GAIN * (reference - state.position) / POSITION_SCALE
        turn = Rotation.from_matrix(target_rotation @ state.rotation.T).as_rotvec()
        action[3:6] = GAIN * turn / ROTATION_SCALE
        action[:6] = np.clip(action[:6], -1, 1)
        action[6] = grip
        self.world.step(action)
        return self.world.proprio()

    def move(self, goal, yaw, grip, speed=0.30, tolerance=0.006, force_limit=None, holding=False,
             timeout=160):
        """Follow a straight line. Returns 'reached', 'contact', 'lost' or 'timeout'."""
        goal = np.asarray(goal, dtype=float)
        # `yaw` turns a hand that points straight down; a full rotation matrix is used as it is.
        rotation = yaw if np.ndim(yaw) == 2 else Rotation.from_euler("z", yaw).as_matrix() @ DOWN
        state = self.world.proprio()
        reference, tare = state.position.copy(), None
        for tick in range(timeout):
            remaining = goal - reference
            distance = np.linalg.norm(remaining)
            if np.linalg.norm(reference - state.position) < LEAD and distance > 0:
                reference = reference + remaining * min(1, speed / STEP_HZ / distance)
            state = self._command(reference, rotation, grip)
            if holding and state.opening < EMPTY_OPENING:
                return "lost"
            if force_limit is not None:
                if tick == 4:
                    tare = state.force
                elif tick > 4 and np.linalg.norm(state.force - tare) > force_limit:
                    return "contact"
            turn = Rotation.from_matrix(rotation @ state.rotation.T).magnitude()
            if np.linalg.norm(goal - state.position) < tolerance and turn < 0.06:
                return "reached"
        return "timeout"

    def grip(self, command, steps=12):
        state = self.world.proprio()
        for _ in range(steps):
            state = self._command(state.position, state.rotation, command)
        return state.opening
