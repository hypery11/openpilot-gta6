"""Stopping at the destination: the readings are those of recorded arrivals (route pixels against metres to go)."""
import numpy as np
import pytest

from opbridge.arrival import Arrival
from opbridge.routeodo import RouteSpeed

LEFT = [11, 11.01, 28, 30, 40, 60, 100]
PX = [0, 160, 160, 200, 460, 767, 1058]  # medians of 110 drives


def _drive(v0=11.0, d0=400.0, label_ends=25.0, pin_stays=False, slows=True, stop_at=None, a=None, seconds=120.0):
    """A car that does what it is told, 20 steps a second. → (arrival, metres left at the end, speeds, events)"""
    a, v, x, ev, vs = a or Arrival(), v0, 0.0, [], []
    for i in range(int(seconds * 20)):
        t, left = i * 0.05, d0 - x
        if i % 4 == 0:
            a.see(t, 160 if pin_stays and left <= 28 else int(np.interp(left, LEFT, PX)))
        if e := a.update(t, v, left if left > label_ends else None, True):
            ev.append((e, round(left)))
        top = a.cruise_kph(v)
        acc = 0.0 if top is None or top / 3.6 >= v or not slows else -0.5
        if slows and a.decel(v):
            acc = -a.decel(v)
        if stop_at is not None and left <= stop_at:
            acc = -4.0
        v = max(0.0, v + acc * 0.05)
        x += v * 0.05
        vs.append(v)
        if a.phase == "arrived":
            break
    return a, d0 - x, vs, ev


@pytest.mark.parametrize("v0", [8.0, 11.0, 16.7])
def test_slows_down_and_stops_before_the_pin(v0):
    a, left, vs, ev = _drive(v0)
    assert a.phase == "arrived" and 4 < left < 16
    assert [e.split(",")[0] for e, _ in ev] == ["end of the route line", "arrived at the destination"]
    assert max(np.diff(vs) / -0.05) < 1.6  # no hard braking


def test_pin_beside_the_road_stays_on_the_map():
    a, left, _, _ = _drive(pin_stays=True)
    assert a.phase == "arrived" and 4 < left < 16


def test_nothing_changes_far_away():
    a = Arrival()
    a.update(0.0, 16.0, 2500.0, True)
    assert a.phase == "" and a.cruise_kph(16.0) is None and a.decel(16.0) == 0.0


def test_line_out_of_sight_behind_the_car_is_not_the_destination():
    """D318: 604 m to go, the route behind the car, only the pin on the edge of the minimap."""
    a = Arrival()
    for i in range(100):
        a.see(i * 0.2, 162)
        assert a.update(i * 0.2, 3.0, 604.0, True) == ""
    assert a.phase == "near" and a.decel(3.0) == 0.0


def test_one_bad_look_at_the_minimap_is_not_enough():
    a = Arrival()
    for i, px in enumerate([700, 700, 0, 700, 160, 700]):
        a.see(i * 0.2, px)
        a.update(i * 0.2, 5.0, 50.0 - i, True)
        assert a.phase == "near"


def test_driver_on_the_gas_drives_past():
    a, left, _, ev = _drive(slows=False, seconds=42)
    assert left < -20 and a.phase == "" and ev[-1][0].startswith("not stopping")
    assert a.cruise_kph(11.0) is None  # as before


def test_traffic_stands_just_before_the_pin():
    a, left, _, _ = _drive(stop_at=24.0)
    assert a.phase == "arrived" and left > 18


def test_a_red_light_further_away_is_not_the_destination():
    a, left, _, _ = _drive(stop_at=45.0, seconds=60)
    assert a.phase == "near" and left > 35


def test_a_new_destination_ends_the_wait():
    a, *_ = _drive()
    t = a._t
    assert a.hold
    for i in range(1, 10):  # the map is open or no destination yet
        a.see(t + i * 0.2, 0)
        assert a.update(t + i * 0.2, 0.0, None, False) == ""
    for i in range(10, 13):
        a.see(t + i * 0.2, 1200)
        a.update(t + i * 0.2, 0.0, 850.0, False)
    assert a.phase == "" and not a.hold


def test_somebody_else_drives():
    a = Arrival()
    a.see(0.0, 160)
    a.see(0.2, 160)
    assert a.update(0.3, 5.0, 25.0, False) == "" and a.phase == ""


def test_distance_left_from_the_speed_filter():
    f = RouteSpeed()
    assert f.left() is None
    for i in range(200):
        t = i * 0.05
        if i % 2 == 0 and t < 8:
            f.see(t, round(300 - 10 * t), True)
        f.step(t, 10.0, 0.3, 0.0)
        if 2 < t < 8:
            assert abs(f.left() - (300 - 10 * t)) < 2
    assert abs(f.left() - 200) < 4  # two seconds without a reading
    for i in range(200, 260):
        f.step(i * 0.05, 10.0, 0.3, 0.0)
    assert f.left() is None
