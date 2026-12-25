"""Route following does not hand over while the GPS line leads somewhere else (2026-12-19, D26: handed over in the middle of a turn)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from opbridge.loop.gates import GatesMixin
from opbridge.supervisor import SupervisorConfig


def _car(deg_right, k=1.6, age=0.1, traffic=False, n=40):
    s = np.arange(0.0, n) * 0.5
    a = -math.radians(deg_right)
    return SimpleNamespace(route_xy=(100.0 - age, np.stack([s * math.cos(a), s * math.sin(a)], axis=1)), sup=SupervisorConfig(),
                           map_scale=SimpleNamespace(k=k), _in_traffic=lambda now: traffic)


@pytest.mark.parametrize("deg, elsewhere", [(0, False), (20, False), (-20, False), (35, True), (-35, True), (90, True), (170, True)])
def test_line_direction_decides(deg, elsewhere):
    assert GatesMixin._route_elsewhere(_car(deg), 100.0) is elsewhere


def test_behind_us_in_traffic_openpilot_drives_on():
    assert not GatesMixin._route_elsewhere(_car(170, traffic=True), 100.0)
    assert GatesMixin._route_elsewhere(_car(60, traffic=True), 100.0)


def test_no_fresh_line_no_opinion():
    assert not GatesMixin._route_elsewhere(_car(90, age=2.0), 100.0)
    car = _car(90)
    car.route_xy = (100.0, None)
    assert not GatesMixin._route_elsewhere(car, 100.0)
    car.route_xy = None
    assert not GatesMixin._route_elsewhere(car, 100.0)


def test_distance_is_in_real_metres():
    """A right-angle bend 8 map metres ahead: 8 m away at a standstill zoom of 1, beyond 12 m when the map is zoomed out."""
    x = np.arange(0.0, 8.5, 0.5)
    route = np.vstack([np.stack([x, 0 * x], axis=1), np.stack([0 * x[1:] + 8.0, -2.0 * x[1:]], axis=1)])
    for k, elsewhere in ((1.0, False), (0.6, True), (2.5, False)):
        car = _car(0, k=k)
        car.route_xy = (100.0, route)
        assert GatesMixin._route_elsewhere(car, 100.0) is elsewhere, k
