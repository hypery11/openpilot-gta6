"""The minimap zooms with the speed: route following gets the route in real metres (opbridge/mapscale.py)."""
import math
from collections import deque
from types import SimpleNamespace

import numpy as np

from opbridge.loop.nav import NavMixin
from opbridge.mapscale import SCALE, MapScale
from opbridge.turnassist import RouteFollower


def test_scale_follows_the_speed_slowly():
    m = MapScale()
    assert m.update(0.0, 0.0) == SCALE[0]
    assert m.update(0.05, 10.0) < 1.7  # no jump
    for i in range(400):
        m.update(0.1 + 0.05 * i, 10.0)
    assert abs(m.k - 3.7) < 0.01
    assert m.update(100.0, 0.0) == SCALE[0]  # after a pause: the present speed


def _nav(k, line_y=0.0, side="right", phase="manual"):
    x = np.arange(0.0, 13.0)
    route = np.vstack([np.stack([x, 0 * x], axis=1), np.stack([0 * x[1:] + 12.0, -x[1:]], axis=1)])  # right turn after 12 map metres
    return SimpleNamespace(follow_line=(0.0, route, 0.0), ww_latched=False, oncoming=SimpleNamespace(wrong=False), ww_uturn_said=False, ww_t=-9.0,
                           ww_lines=None, line_y=line_y, turn=SimpleNamespace(phase=phase, side=side), map_scale=SimpleNamespace(k=k),
                           line_samples=deque())


def test_path_is_in_real_metres():
    p = NavMixin._follow_path(_nav(2.5, phase="exit"), 0.1)
    assert abs(p[:, 0].max() - 30.0) < 0.1
    q = NavMixin._follow_path(_nav(2.5, phase="exit"), 0.1, real=False)
    assert abs(q[:, 0].max() - 12.0) < 0.1


def test_sideways_shift_is_in_real_metres():
    for k in (1.0, 2.5):
        p = NavMixin._follow_path(_nav(k), 0.1)  # right turn: 0.6 m to the outside
        assert abs(np.interp(6.0 * k, p[: len(p) // 3, 0], p[: len(p) // 3, 1]) - 0.6) < 0.05
        p = NavMixin._follow_path(_nav(k, line_y=1.5, side="left"), 0.1)  # the line was 1.5 m left of our lane
        assert abs(np.interp(6.0 * k, p[: len(p) // 3, 0], p[: len(p) // 3, 1]) + 1.5) < 0.05


def _cut(k, scale=2.5):
    """Drives the turn above (12 map metres = 30 m away) and returns how far the car gets inside the corner of the line."""
    corner = 12.0 * scale
    x = y = psi = cut = 0.0
    v, dt, f = 2.5, 0.05, RouteFollower()
    late = deque([0.0] * 14)  # 0.7 s from the stick to the turn
    s = np.arange(0.0, 60.0, 1.0)
    line = np.where(s[:, None] < corner, np.stack([s, 0 * s], axis=1), np.stack([0 * s + corner, corner - s], axis=1))
    for i in range(600):
        j = int(np.argmin(np.hypot(line[:, 0] - x, line[:, 1] - y)))
        g = line[j + 1:] - [x, y]
        if len(g) < 12:
            break
        g = np.stack([g[:, 0] * math.cos(psi) + g[:, 1] * math.sin(psi), -g[:, 0] * math.sin(psi) + g[:, 1] * math.cos(psi)], axis=1)
        u, _, _ = f.step(1.0 + i * dt, np.vstack([[0.0, 0.0], g]) / scale * k, v, yaw_rate=late[0] * v)
        late.append(-f.effect(u))
        psi += v * late.popleft() * dt
        x += v * math.cos(psi) * dt
        y += v * math.sin(psi) * dt
        cut = max(cut, min(corner - x, -y))  # inside: short of the new road and already off the old one
    return cut


def test_corner_is_cut_less_than_with_the_fixed_scale():
    assert _cut(1.0) > 2.0 * _cut(2.5)
    assert _cut(2.5) < 2.5
    assert _cut(2.5 * 1.4) < _cut(1.0) and _cut(2.5 / 1.4) < _cut(1.0)  # the typical error of the table


def _behind_nav(ww_latched=True, oncoming=False, ww_behind=None):
    x = np.arange(0.0, 20.0)
    route = np.stack([-x, 0 * x + 0.5], axis=1)  # the route runs straight behind us
    return SimpleNamespace(follow_line=(0.0, route, 0.0), ww_latched=ww_latched, oncoming=SimpleNamespace(wrong=oncoming), ww_uturn_said=False,
                           ww_t=-9.0, ww_lines=None, line_y=0.0, turn=None, map_scale=SimpleNamespace(k=1.0), line_samples=deque(),
                           ww_behind=ww_behind)


def test_route_turned_behind_by_our_own_recovery_is_no_wrong_carriageway():
    # D127: at the latch the route was ahead (ww_behind False); later it read as behind -> shift right, no U-turn
    n = _behind_nav(ww_behind=False)
    NavMixin._follow_path(n, 0.1)
    assert n.ww_uturn_said is False


def test_route_behind_at_the_latch_is_a_wrong_carriageway():
    n = _behind_nav(ww_behind=None)  # first route reading after the latch: behind
    NavMixin._follow_path(n, 0.1)
    assert n.ww_behind is True and n.ww_uturn_said is True


def test_oncoming_vehicles_need_no_latch_check():
    n = _behind_nav(ww_latched=False, oncoming=True, ww_behind=None)
    NavMixin._follow_path(n, 0.1)
    assert n.ww_uturn_said is True
