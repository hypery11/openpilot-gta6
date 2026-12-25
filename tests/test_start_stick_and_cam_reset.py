"""Standing start with the wheel at full lock and the throttle at 0.5 spun the car round (2026-12-20, D72: onto the sidewalk);
and the R3 camera reset must not fire for the chase camera's normal lag in a turn."""
import math

import numpy as np

from opbridge.supervisor import SupervisorConfig, cam_needs_reset
from opbridge.turnassist import FollowConfig, RouteFollower


DT, LAG = 0.05, 9


def start(slide_known, deg, slide=8.0, gain=1.4):
    """Closed loop: the car as fitted to 32 recorded starts, from rest onto a road that goes off at deg (left positive)."""
    c = FollowConfig()
    if not slide_known:
        c.start_slide_mps = 0.0
    f = RouteFollower(c)
    a, s = math.radians(deg), np.arange(0.0, 60.0, 0.5)
    road = np.stack([s * math.cos(a), s * math.sin(a)], axis=1)
    x = y = psi = v = r = 0.0
    eff, thr_, sticks, path = [0.0] * (LAG + 1), [0.0] * (LAG + 1), [], None
    for i in range(200):
        if i % 2 == 0:
            d = road - [x, y]
            q = np.stack([d[:, 0] * math.cos(psi) + d[:, 1] * math.sin(psi), d[:, 1] * math.cos(psi) - d[:, 0] * math.sin(psi)], 1)
            path = q[int(np.argmin(np.hypot(*d.T))):][:40]
        u, thr, brk = f.step(i * DT, path, v)
        sticks.append(u)
        eff.append(f.effect(u))
        thr_.append(thr)
        r += (eff[-1 - LAG] * (gain * v + slide * thr_[-1 - LAG]) - r) * 0.25
        psi -= r * DT
        v = max(0.0, v + (9.0 * thr_[-1 - LAG + 1] - 0.9 - 0.25 * v - 6.0 * brk) * DT)
        x, y = x + v * math.cos(psi) * DT, y + v * math.sin(psi) * DT
    return np.array(sticks), abs(x * math.sin(a) - y * math.cos(a))


def test_stick_comes_back_in_time_after_a_sliding_start():
    sure = [start(True, side * deg) for side in (-1, 1) for deg in (40.0, 60.0, 75.0)]
    for side, (u, off) in zip((-1, -1, -1, 1, 1, 1), sure):
        assert (u * side).max() < 0.6, "swung over to the other side"  # stick right positive, road left positive
        assert off < 0.5
    blind = [start(False, side * deg)[0] * side for side in (-1, 1) for deg in (40.0, 60.0, 75.0)]
    assert max(b.max() for b in blind) > max((u * s).max() for s, (u, _) in zip((-1, -1, -1, 1, 1, 1), sure))


def test_slide_only_at_walking_pace_with_throttle():
    f = RouteFollower(FollowConfig())
    assert f._slide(0.0, 0.5) == 6.0 and 2.0 < f._slide(1.5, 0.5) < 4.0
    assert f._slide(3.0, 0.5) == 1.0 and f._slide(8.0, 0.5) == 1.0
    assert f._slide(0.5, 0.0) == 1.0


def test_turn_still_to_come_after_a_standing_start():
    """D75: full lock and throttle 0.5 at a standstill, half a second later at 1.9 m/s. The car turned 1 deg more, 39 were expected."""
    c = FollowConfig()
    f = RouteFollower(c)
    for i in range(40):
        f.hist.append((i * 0.05, -c.k_full, 0.5))
    turn = lambda v: math.degrees(float(np.sum(f._pending(2.0, v))) * v * 0.05)
    assert turn(0.0) == 0.0
    most = math.degrees(c.k_full * (1.9 + c.start_slide_mps * 0.5) * c.predict_s)  # what the fitted car does at most
    assert 0.8 * most < turn(1.9) < 1.05 * most


def test_camera_lag_in_a_turn_is_no_reason_for_a_reset():
    s = SupervisorConfig()
    assert not cam_needs_reset(40.0, 0.5, s)
    assert not cam_needs_reset(-58.0, 1.0, s)
    assert cam_needs_reset(40.0, s.cam_reset_off_s + 0.1, s)  # stays off: something holds it there
    assert cam_needs_reset(178.0, 0.0, s) and cam_needs_reset(-75.0, 0.0, s)  # looking back after a recovery
    assert not cam_needs_reset(20.0, 9.0, s)
