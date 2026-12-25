"""Inside the GPS line in a corner already begun: no steering back out to the line (2026-12-19, D19)."""
import math

import numpy as np

from opbridge.turnassist import FollowConfig, RouteFollower, line_comes_across, pursuit

# GPS line in the car frame (x ahead, y left) 33 deg into a left turn, 1.7 m inside the line, as read from the recording at 53.0 s
D19 = np.array([[0.0, 0.0], [1.0, -0.6], [2.0, -1.2], [3.0, -1.6], [4.2, -1.5], [5.4, -0.9], [6.5, 0.2], [7.4, 1.6], [8.2, 3.2], [9.0, 5.4],
                [9.8, 8.6], [10.6, 13.8]])


def _steer(path, **cfg) -> float:
    f = RouteFollower(FollowConfig(**cfg))
    for i in range(12):
        st, _, _ = f.step(i * 0.05, path, 0.0, yaw_rate=0.0)
    return st


def test_drives_straight_until_the_line_comes_across():
    k, brg, _ = pursuit(D19, 4.2)
    assert k < 0 and brg > 10  # the look-ahead point alone asks for a right turn in the middle of a left turn
    assert _steer(D19, no_outward=False) > 0.3
    assert abs(_steer(D19)) < 0.05
    mirrored = D19 * [1.0, -1.0]
    assert _steer(mirrored, no_outward=False) < -0.3 and abs(_steer(mirrored)) < 0.05


def test_before_the_corner_it_still_steers_back_to_the_line():
    a = np.radians(np.arange(0, 91, 10))
    arc = np.stack([9.0 + 6.0 * np.sin(a), -2.0 + 6.0 * (1 - np.cos(a))], axis=1)
    path = np.vstack([[[0.0, 0.0]], [[x, -2.0] for x in range(2, 9)], arc, [[15.0, y] for y in range(5, 12)]])
    k, _, look = pursuit(path, 4.2)
    assert k < 0 and not line_comes_across(path, k, look)
    assert _steer(path) > 0.1


def test_other_lines_are_left_alone():
    a = np.radians(np.arange(0, 91, 10))
    left = np.vstack([[[0.0, 0.0]], np.stack([2.0 + 6.0 * np.sin(a), 6.0 * (1 - np.cos(a))], axis=1), [[8.0, y] for y in range(7, 14)]])
    k, _, look = pursuit(left, 4.2)
    assert k > 0 and not line_comes_across(left, k, look) and _steer(left) < -0.2  # an ordinary left turn
    side = np.array([[0.0, 0.0], [3.0, -2.0], [4.5, -3.0], [6.0, -4.0], [9.0, -6.0], [12.0, -8.0]])
    k, _, look = pursuit(side, 4.2)
    assert not line_comes_across(side, k, look) and _steer(side) > 0.2  # leads away to the right and stays there
    assert not line_comes_across(None, 0.1, 4.0) and not line_comes_across(left, 0.0, 4.0)
    assert math.isclose(_steer(np.array([[0.0, 0.0], [5.0, 0.0], [15.0, 0.0], [25.0, 0.0]])), 0.0, abs_tol=1e-6)
