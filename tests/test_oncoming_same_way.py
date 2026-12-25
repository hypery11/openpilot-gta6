"""Traffic going OUR way on our left or in our lane = we are not on the wrong side of the road (opbridge/oncoming.py
same_min_u; 2026-12-25, D365: night motorway work zone, the white right edge line under sodium lamps read as yellow, the plain
wrong-side rule steered onto the shoulder into the barrels). run.py: no latch for same_hold_s after such a vehicle, and a
latch is dropped when one shows."""
import math

from opbridge.oncoming import OncomingConfig, OncomingSide

CAM = {"focal_w": 0.5 / math.tan(math.radians(35)), "aspect": 16 / 9, "height_m": 3.1, "pitch_deg": 6.5, "cam_x": -9.6}


def box(ahead, right, width=1.9, slope=1.0):
    """Box of a vehicle `ahead` metres in front of us and `right` metres to the right (same as tests/test_oncoming.py)."""
    d = ahead - CAM["cam_x"]
    f, aspect = CAM["focal_w"], CAM["aspect"]
    cx, w = 0.5 + right * f / d, width * f / d
    y = 0.5 + aspect * f * math.tan(math.atan2(CAM["height_m"], d * slope) - math.radians(CAM["pitch_deg"]))
    return ("car", 0.8, (cx - w / 2, y - 0.08, cx + w / 2, y))


def drive(cars, v_true, v_read=None, seconds=4.0, slope=lambda ahead: 1.0, passing=True, o=None):
    """cars: (distance at the start, right, its speed in OUR direction). Returns the OncomingSide."""
    o = o or OncomingSide()
    v_read = v_true if v_read is None else v_read
    t = 0.0
    while t < seconds:
        pos = [(a + (s - v_true) * t, r) for a, r, s in cars]
        o.update(t, [box(a, r, slope=slope(a)) for a, r in pos if 2.0 < a < 60.0], v_read, passing=passing, **CAM)
        t += 0.1
    return o


def test_slower_car_ahead_in_the_left_lane_goes_our_way():
    o = drive([(30, -3.5, 18.0)], 22.0)
    assert o.last_same > 0 and o.same_info[1] < -2.5


def test_d365_car_pulling_away_while_we_drive_off():
    """D365 #1: we were at 1-4 m/s, the cars in the left lane moved off at ~10 m/s."""
    o = drive([(15, -3.0, 10.0)], 1.0)
    assert o.last_same > 0 and o.same_info[2] > 4.0


def test_car_ahead_in_our_own_lane_goes_our_way():
    assert drive([(20, 0.0, 15.0)], 16.0).last_same > 0


def test_parked_car_on_our_left_does_not():
    assert drive([(40, -3.0, 0.0)], 12.0).last_same < 0


def test_parked_car_with_our_speed_read_1_6x_too_high_does_not():
    assert drive([(40, -3.0, 0.0)], 7.5, v_read=12.0).last_same < 0


def test_parked_car_uphill_does_not():
    """ground distance up to twice too long far away: the larger of the two closing speeds is used"""
    assert drive([(40, -3.0, 0.0)], 12.0, slope=lambda a: 1.0 + max(0.0, a - 6.0) / 18.0).last_same < 0


def test_oncoming_car_on_our_left_does_not():
    assert drive([(45, -3.5, -12.0)], 12.0).last_same < 0


def test_car_going_our_way_on_our_right_does_not():
    """in the correct lanes beside the yellow line: that is where same-way traffic is when we ARE on the wrong side"""
    assert drive([(30, 3.5, 18.0)], 22.0).last_same < 0


def test_frontage_road_far_left_does_not():
    assert drive([(30, -12.0, 18.0)], 22.0).last_same < 0


def test_watch_only_does_not_count_passing_vehicles():
    """passing=False (during the wrong-side latch): oncoming cars passing on our right neither count nor change the verdict"""
    o = drive([(40, 3.5, -12.0)], 6.0, seconds=5.0, passing=False)
    o = drive([(40, 3.5, -12.0)], 6.0, seconds=5.0, passing=False, o=o)
    assert not o.passed and not o.wrong


def test_defaults():
    c = OncomingConfig()
    assert c.same_hold_s == 10.0 and c.same_right_m == 0.5 and c.same_min_u == 4.0


def drive_bend(cars, v, curv, seconds=4.0):
    """road with constant curvature curv (1/m, right positive); cars: (distance, right of OUR path, speed in our direction)"""
    o = OncomingSide()
    t = 0.0
    while t < seconds:
        pos = [(a + (s - v) * t, r) for a, r, s in cars]
        o.update(t, [box(a, r + 0.5 * curv * a * a) for a, r in pos if 2.0 < a < 60.0], v, curv=curv, **CAM)
        t += 0.1
    return o


def test_left_bend_on_the_wrong_side_the_correct_lane_does_not_count():
    """we are in the oncoming lane of a left bend (R 100 m); same-way traffic in the correct lane 3.5 m to our right shows
    up LEFT of straight ahead in the picture (28 m: -0.4 m); relative to the planned path it stays on the right"""
    assert drive_bend([(28, 3.5, 18.0)], 20.0, -0.01).last_same < 0


def test_left_bend_car_ahead_in_our_lane_still_counts():
    assert drive_bend([(25, 0.0, 16.0)], 18.0, -0.006).last_same > 0


def test_tight_turn_is_not_judged():
    assert drive_bend([(20, 0.0, 10.0)], 10.0, 0.05).last_same < 0


def test_far_away_is_not_judged():
    """a faster car 40-45 m ahead: beyond same_max_ahead_m"""
    assert drive([(40, -3.5, 24.0)], 22.0).last_same < 0
