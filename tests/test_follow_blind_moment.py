"""Pressing R3 in the middle of a turn makes the camera look back for about half a second: no usable GPS line. The target direction used to
stay frozen while the car turned on (2026-12-20, D66: stick at the stop, then the other way, over the sidewalk), and the first reading after
each swing turned the line with the old arrow angle (target jumped by > 30 deg in 99 % of 453 cases)."""
import math

import numpy as np
import pytest

from opbridge.loop.nav import arrow_doubtful
from opbridge.turnassist import FollowConfig, RouteFollower

LINE = np.stack([np.arange(0.0, 40.0, 1.0), np.zeros(40)], axis=1)  # the road: along x, y = 0 (world, m)


def drive(blind: tuple[float, float], seconds: float = 6.0, v: float = 1.7, psi0: float = 0.45):
    """The car starts psi0 rad to the right of the road's direction and steers back; during `blind` there is no line.
    Returns times, headings (rad, left +) and the targets."""
    f = RouteFollower(FollowConfig())
    dt, x, y, psi = 0.05, 0.0, 0.0, -psi0
    sent, H, B = [0.0] * 200, [], []
    lag = int(round(f.cfg.predict_s / dt))
    for i in range(int(seconds / dt)):
        t = i * dt
        d = LINE - [x, y]
        c, s = math.cos(psi), math.sin(psi)
        q = np.stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c], axis=1)
        q = np.vstack([[[0.0, 0.0]], q[q[:, 0] > 0.0]])
        u, _, _ = f.step(t, None if blind[0] <= t < blind[1] else q, v, yaw_rate=None)
        sent.append(f.effect(u) * f.cfg.plant_gain)  # 1/m, right +
        psi -= v * sent[-1 - lag] * dt
        x, y = x + v * math.cos(psi) * dt, y + v * math.sin(psi) * dt
        H.append(psi)
        B.append(f.info.get("brg"))
    return np.arange(len(H)) * dt, np.array(H), B


@pytest.mark.parametrize("start", [0.8, 1.0, 1.4])
def test_half_a_second_without_a_line_hardly_changes_the_turn(start):
    _, seen, _ = drive((99.0, 99.0))
    _, blind, _ = drive((start, start + 0.55))
    assert np.degrees(blind.max()) < np.degrees(seen.max()) + 4.0  # no swing to the other side
    assert np.degrees(np.abs(blind - seen)).max() < 6.0


def test_the_target_follows_the_car_while_there_is_no_line():
    t, psi, brg = drive((1.0, 1.55))
    i, j = int(1.0 / 0.05) - 1, int(1.5 / 0.05)
    turned = math.degrees(psi[j] - psi[i])  # left +
    assert turned > 3.0
    assert brg[j] - brg[i] > 0.5 * turned  # the car turned left, the target moves to the right


def test_without_a_line_for_long_it_still_stops():
    f = RouteFollower(FollowConfig())
    for i in range(20):
        f.step(0.05 * i, LINE, 2.0)
    out = None
    for i in range(20, 20 + int((f.cfg.hold_s + 0.5) / 0.05)):
        out = f.step(0.05 * i, None, 2.0)
    assert f.info.get("lost") and out[1] == 0.0 and out[2] > 0.0


def test_readings_whose_direction_is_not_known_are_left_out():
    assert arrow_doubtful(None, jumped=True, since_press=99.0)  # 180 deg away from the last one, not confirmed yet
    assert arrow_doubtful(None, jumped=False, since_press=0.5)  # blurred while the camera swings
    assert not arrow_doubtful(None, jumped=False, since_press=5.0)  # blurred otherwise: the last angle is good enough
    assert not arrow_doubtful(178.0, jumped=False, since_press=0.5)  # looking back, read and confirmed
