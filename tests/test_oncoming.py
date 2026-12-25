"""Vehicles that come towards us and pass on our right = wrong carriageway (opbridge/oncoming.py; 2026-12-19, D15)."""
import math
from types import SimpleNamespace

from opbridge.loop.nav import NavMixin
from opbridge.oncoming import OncomingSide, oncoming_speed

CAM = {"focal_w": 0.5 / math.tan(math.radians(35)), "aspect": 16 / 9, "height_m": 3.1, "pitch_deg": 6.5, "cam_x": -9.6}


def box(ahead, right, width=1.9, slope=1.0):
    """Box of a vehicle `ahead` metres in front of us and `right` metres to the right. slope: the road makes the ground distance
    come out this many times too long."""
    d = ahead - CAM["cam_x"]
    f, aspect = CAM["focal_w"], CAM["aspect"]
    cx, w = 0.5 + right * f / d, width * f / d
    y = 0.5 + aspect * f * math.tan(math.atan2(CAM["height_m"], d * slope) - math.radians(CAM["pitch_deg"]))
    return ("car", 0.8, (cx - w / 2, y - 0.08, cx + w / 2, y))


def drive(o, cars, v, t0=0.0, seconds=4.0, slope=lambda ahead: 1.0):
    """cars: (distance at the start, right, speed over ground towards us)."""
    t = 0.0
    while t < seconds:
        pos = [(a - (u + v) * t, r) for a, r, u in cars]
        o.update(t0 + t, [box(a, r, slope=slope(a)) for a, r in pos if 2.0 < a < 60.0], v, **CAM)
        t += 0.1
    return o


def test_two_oncoming_cars_on_our_right_are_enough():
    o = drive(OncomingSide(), [(40, 3.5, 12)], 6.0)
    assert not o.wrong
    assert drive(o, [(40, 3.5, 12)], 6.0, t0=5.0).wrong


def test_oncoming_traffic_on_our_left_is_normal():
    o = OncomingSide()
    for i in range(6):
        drive(o, [(40, -3.5, 12)], 12.0, t0=5.0 * i)
    assert o.count(30.0, "left") >= 4 and not o.wrong


def test_parked_cars_and_slower_traffic_on_our_right_do_not_count():
    o = OncomingSide()
    for i in range(4):
        drive(o, [(30, 3.5, 0), (44, 3.5, -5)], 12.0, t0=5.0 * i)
    assert not o.passed


def test_queue_at_a_red_light_seen_uphill():
    """2026-11-30: the ground distance was twice too long far away, so a standing queue seemed to come towards us."""
    o = OncomingSide()
    for i in range(3):
        drive(o, [(24, 5.0, 0)], 12.0, t0=5.0 * i, slope=lambda a: 1.0 + max(0.0, a - 6.0) / 18.0)
    assert not o.passed


def test_crossing_traffic_does_not_count():
    o = OncomingSide()
    for i in range(3):
        for k in range(20):
            o.update(5.0 * i + 0.1 * k, [box(30 - 1.0 * k, -8 + 0.8 * k)], 0.0, **CAM)
    assert not o.passed


def test_back_on_the_right_side_when_they_pass_on_the_left():
    o = OncomingSide()
    for i in range(2):
        drive(o, [(40, 3.5, 12)], 6.0, t0=5.0 * i)
    assert o.wrong and o.last_right > 5.0
    for i in range(2, 4):
        drive(o, [(40, -3.5, 12)], 6.0, t0=5.0 * i)
    assert not o.wrong


def _nav(wrong):
    n = SimpleNamespace(offroad=SimpleNamespace(active=lambda now: False), oncoming=SimpleNamespace(wrong=wrong), engaged_t=95.0,
                        sup=SimpleNamespace(traffic_after_engaged_s=20.0), traffic_t=0.0, lane_seen_t=0.0)
    return NavMixin._in_traffic(n, 100.0)


def test_turning_around_is_allowed_against_the_traffic():
    assert _nav(wrong=False)  # in normal traffic: no turning around
    assert not _nav(wrong=True)


def test_nothing_is_counted_during_a_turn():
    """D89: in a left turn the traffic going straight on passes on our right."""
    turn = SimpleNamespace(phase="manual", manual=True)
    assert oncoming_speed(5.0, False, turn, False) is None and oncoming_speed(5.0, True, turn, False) is None
    out = SimpleNamespace(phase="exit", manual=True)
    assert oncoming_speed(5.0, False, out, True) is None  # just turned, still in the junction


def test_everything_else_counts_as_before():
    out = SimpleNamespace(phase="exit", manual=True)  # route following without a turn (D15)
    assert oncoming_speed(5.0, False, out, False) == 5.0 and oncoming_speed(0.5, False, out, False) is None
    idle = SimpleNamespace(phase="", manual=False)
    assert oncoming_speed(12.0, True, idle, False) == 12.0 and oncoming_speed(12.0, True, None, False) == 12.0
    assert oncoming_speed(12.0, False, idle, False) is None and oncoming_speed(12.0, False, None, False) is None
