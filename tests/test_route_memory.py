"""The GPS line put together from the readings of the last moments (opbridge/routememory.py)."""
import math

import numpy as np

from opbridge.routememory import RouteMemory
from opbridge.turnassist import RouteFollower


def _seen(world, x, y, h, start, n=400):
    """What the minimap shows of the line from this pose: nothing nearer than start, a straight fill instead."""
    c, s = math.cos(h), math.sin(h)
    e = world - (x, y)
    p = np.stack([e[:, 0] * c + e[:, 1] * s, -e[:, 0] * s + e[:, 1] * c], axis=1)
    d = np.hypot(*p.T)
    i = int(np.argmin(d))
    p = p[i:][d[i:] >= start][:n]
    g = float(np.hypot(*p[0]))
    m = max(2, int(g))
    return np.vstack([np.stack([np.linspace(0, p[0, 0], m, endpoint=False), np.linspace(0, p[0, 1], m, endpoint=False)], 1), p]), g


def _brg(p, look=5.0):
    """Bearing (deg, right positive) to where the line is look metres away."""
    d = np.hypot(*p.T)
    i = int(np.nonzero(d >= look)[0][0])
    q = p[i - 1] + (p[i] - p[i - 1]) * (look - d[i - 1]) / (d[i] - d[i - 1])
    return math.degrees(math.atan2(-q[1], q[0]))


def _corner():
    s = np.arange(0.0, 40.0, 0.1)
    return np.vstack([np.stack([s[:115], 0 * s[:115]], 1), np.stack([0 * s + 11.5, -s], 1)])  # right turn after 11.5 m


def test_the_start_read_on_and_off_does_not_move_the_aim_point():
    """D405: the first drawn point 2 m and 5 m away in turn, just before a bend: the aim point jumped by 10-20 deg."""
    w, m = _corner(), RouteMemory()
    raw, kept, true = [], [], []
    for i in range(30):
        x, h = 2.0 + 0.2 * i, 0.0
        line, g = _seen(w, x, 1.5, h, 2.0 if i % 4 < 2 else 7.0)
        p, f = m.update(0.1 * i, line, g, h, h, 2.0)
        raw.append(_brg(line))
        kept.append(_brg(p))
        true.append(_brg(_seen(w, x, 1.5, h, 2.0)[0]))
    err = lambda q: np.abs(np.array(q[5:]) - true[5:])  # noqa: E731
    assert err(raw).max() > 10.0
    assert err(kept).max() < 6.0


def test_one_wrong_reading_is_outvoted_and_a_new_route_is_taken():
    s = np.arange(0.0, 40.0)
    ahead, right = np.stack([s, 0 * s], 1), np.stack([0.5 * s, -0.866 * s], 1)
    m = RouteMemory()
    for i in range(6):
        p, _ = m.update(0.1 * i, ahead, 2.0, 0.0, 0.0, 0.0)
    p, _ = m.update(0.6, right, 2.0, 0.0, 0.0, 0.0)
    assert abs(_brg(p)) < 1.0
    for i in range(7, 14):
        p, _ = m.update(0.1 * i, right, 2.0, 0.0, 0.0, 0.0)
    assert abs(_brg(p) - 60.0) < 1.0


def test_turning_on_the_spot_and_map_metres():
    """The line stays where it is in the world while the camera and the car turn; k: real metres per map metre."""
    w, m = np.stack([np.arange(0.0, 80.0), np.zeros(80)], 1), RouteMemory()
    for i in range(8):
        h = math.radians(5.0 * i)  # to the left: the line moves to the right
        line, g = _seen(w, 10.0, 0.0, h, 3.0)
        p, f = m.update(0.1 * i, line / 2.5, g / 2.5, h, h, 0.0, 2.5)
    assert abs(_brg(p * 2.5) - 35.0) < 1.0
    assert abs(f * 2.5 - 3.0) < 1.1


def test_few_readings_pass_through():
    m = RouteMemory()
    line = np.stack([np.arange(0.0, 20.0), np.zeros(20)], 1)
    p, f = m.update(0.0, line, 3.0, 0.0, 0.0, 2.0)
    assert p is line and f == 3.0
    m.clear()
    assert m.update(5.0, line, 3.0, 0.0, 0.0, 2.0)[0] is line


def test_route_that_comes_back_past_us_keeps_its_far_part():
    out = np.stack([np.arange(0.0, 30.0), np.zeros(30)], 1)
    back = np.stack([np.arange(29.0, -20.0, -1.0), np.full(49, 6.0)], 1)
    w, m = np.vstack([out, back]), RouteMemory()
    for i in range(5):
        p, _ = m.update(0.1 * i, w, 2.0, 0.0, 0.0, 0.0)
    assert abs(_brg(p)) < 1.0 and np.hypot(*(p[-1] - w[-1])) < 0.1


def test_follower_knows_what_was_really_sent():
    f = RouteFollower()
    path = np.stack([np.arange(0.0, 20.0), -0.05 * np.arange(0.0, 20.0) ** 2], 1)
    for i in range(20):
        f.step(0.05 * i, path, 2.0)
    assert abs(f.hist[-1][1]) > 0.01
    f.sent(0.0)
    assert f.hist[-1][1] == 0.0 and f.u == 0.0
