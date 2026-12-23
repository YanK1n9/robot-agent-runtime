"""Geometry tests for the RGB-D estimator, with a hand-made scene. No simulator needed."""

import numpy as np

from robot_agent.perception import CLASSES, FOVY, SIZE, Frame, footprint, locate


def rotated_box(width, length, angle, count=4000):
    rng = np.random.default_rng(0)
    points = rng.uniform(-.5, .5, (count, 3)) * (width, length, .05)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points[:, :2] = points[:, :2] @ turn.T
    return points


def test_footprint_recovers_size_and_direction():
    center, narrow, long, axis = footprint(rotated_box(.04, .09, np.deg2rad(30)) + (.1, -.2, 0))
    np.testing.assert_allclose(center, (.1, -.2), atol=.002)
    np.testing.assert_allclose((narrow, long), (.04, .09), atol=.003)
    assert abs(np.rad2deg(axis) - 30) <= 5


def overhead_frame(objects, height=1.0):
    """A camera looking straight down at boxes given as (x, y, half size, top)."""
    focal = SIZE / 2 / np.tan(np.deg2rad(FOVY) / 2)
    depth, mask = np.full((SIZE, SIZE), height), np.zeros((SIZE, SIZE), int)
    v, u = np.mgrid[:SIZE, :SIZE] + .5
    for kind, x, y, half, top in objects:
        z = height - top
        inside = (abs((u - SIZE / 2) * z / focal - x) < half) & (abs(-(v - SIZE / 2) * z / focal - y) < half)
        depth[inside], mask[inside] = z, CLASSES.index(kind) + 1
    rotation = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    return Frame(np.zeros((SIZE, SIZE, 3), np.uint8), depth, np.array([0, 0, height]), rotation), mask


def test_locate_reports_position_height_and_skips_unseen_objects():
    frame, mask = overhead_frame([("milk", .10, -.05, .03, .08)])
    found = locate([frame], [mask])
    assert set(found) == {"milk_1"}
    milk = found["milk_1"]
    np.testing.assert_allclose(milk.center, (.10, -.05), atol=.004)
    assert abs(milk.top - .08) < .003 and abs(milk.narrow - .06) < .006


def test_stray_labels_do_not_move_an_object():
    frame, mask = overhead_frame([("milk", .10, -.05, .03, .08), ("butter", -.2, .1, .02, .03)])
    mask[mask == CLASSES.index("butter") + 1] = CLASSES.index("milk") + 1
    np.testing.assert_allclose(locate([frame], [mask])["milk_1"].center, (.10, -.05), atol=.004)
