"""The GPS line bends away while openpilot, without a lane in sight, goes straight on (opbridge/supervisor.py: BendAway)."""
import numpy as np
import pytest

from opbridge.supervisor import BendAway

BEND = [(float(x), 0.0 if x < 4 else 0.12 * (x - 4) ** 2) for x in range(15)]  # 5.9 m to the left at 11 m
STRAIGHT = [(float(x), 0.2) for x in range(20)]


def _run(line, curv=0.0, v=4.0, blind=True, n=12, step=0.25):
    """-> index of the reading at which route following takes over"""
    rule = BendAway()
    return next((i for i in range(n) if rule.update(100.0 + i * step, line(i) if callable(line) else line, curv, v, blind)), None)


def test_hands_over_half_a_second_after_the_bend_shows():
    assert _run(BEND) == 2
    assert _run([(x, -y) for x, y in BEND]) == 2


@pytest.mark.parametrize("kw", [
    dict(line=STRAIGHT),
    dict(line=BEND, curv=2 * 5.9 / 121),  # openpilot takes the bend itself
    dict(line=BEND, blind=False),  # a lane is in sight, or a turn is in progress
    dict(line=BEND, v=0.3),  # standing: nothing happens yet
    dict(line=BEND, v=17.5),  # above 60 km/h
    dict(line=lambda i: BEND if i % 2 else STRAIGHT),  # flickers
    dict(line=lambda i: BEND if i % 2 else [(x, -y) for x, y in BEND]),  # jumps from side to side
    dict(line=None),
])
def test_no_hand_over(kw):
    assert _run(**kw) is None


def test_hands_over_at_junction_speed_too():
    """2026-12-23, D160: 44 km/h off a ramp into a junction; the 40 km/h limit held the hand-over back until the far kerb"""
    assert _run(BEND, v=12.2) == 2
    assert _run(BEND, v=16.5) == 2


def test_one_reading_seen_many_times_is_one_reading():
    rule = BendAway()
    assert not any(rule.update(100.0, BEND, 0.0, 4.0, True) for _ in range(200))


def test_a_line_that_leaves_to_the_side_counts_too():
    assert BendAway.apart([(0.0, 0.0), (0.5, 3.0), (2.0, 9.0)], 0.0) == pytest.approx(9.0)
    assert BendAway.apart(np.array(STRAIGHT), 0.0) == pytest.approx(0.2)


LEAVING = [[(float(x), -k * 0.02 * x * x) for x in range(15)] for k in range(0, 8)]  # 0, 2.4, 4.8, 7.3 ... m to the right at 11 m


def _weak(lines, weak=True, step=0.25, **kw):
    rule = BendAway(**kw)
    return next((i for i, p in enumerate(lines) if rule.update(100.0 + i * step, p, 0.0, 6.0, False, weak)), None)


def test_one_weak_line_and_the_gps_line_leaves_our_path():
    """2026-12-19, D23: into the oncoming lanes with one line at 0.2-0.5"""
    assert _weak(LEAVING) == 5  # beyond 5 m from reading 3 on, half a second later


def test_weak_needs_a_line_that_was_ours_just_before():
    assert _weak([LEAVING[5]] * 20) is None  # never on our path
    assert _weak(LEAVING[:2] + [LEAVING[2]] * 18 + LEAVING[3:]) is None  # 4.5 s ago


def test_weak_ignores_a_line_a_few_lanes_over():
    parallel = [(float(x), -6.0) for x in range(15)]
    assert _weak([LEAVING[0]] * 3 + [parallel] * 10) is None
    assert _run(parallel) == 2  # without any lane in sight it still counts


def test_weak_off_means_off():
    assert _weak(LEAVING, weak=False) is None


def test_the_line_is_followed_while_the_lane_is_in_sight():
    """on our path while both lines were seen, then one fades: counts from the first weak reading"""
    rule = BendAway()
    for i in range(8):
        assert not rule.update(100.0 + i * 0.25, LEAVING[0], 0.0, 6.0, False, False)
    out = [rule.update(102.0 + i * 0.25, LEAVING[5], 0.0, 6.0, False, True) for i in range(4)]
    assert out == [False, False, True, True]


def _shape(*y):
    """Line through the sideways positions measured 3, 5, 8, 11 and 14 m ahead (None = ends before)"""
    return [(0.0, 0.0)] + [(x, q) for x, q in zip((3.0, 5.0, 8.0, 11.0, 14.0), y) if q is not None]


@pytest.mark.parametrize("line", [
    _shape(-1.4, -2.3, -3.7, -4.8, -5.7),  # D80: straight road, right turn 42 m further on
    _shape(-1.2, -2.4, -4.0, -5.4, -6.7),  # D74
    _shape(-1.4, -2.3, -3.7, -4.3, -4.3),  # D75, at the junction
])
def test_a_line_beside_us_on_a_straight_road_is_no_bend(line):
    """2026-12-20: route following took over from openpilot for lines 17-27 deg off that lay 4.3-5.4 m beside its path"""
    assert _run(line) is None


@pytest.mark.parametrize("line", [
    _shape(-1.5, -3.2, -6.9, -10.9, -14.8),  # D72
    _shape(-1.1, -2.3, -6.0, -13.1, None),  # D75, first hand-over
    _shape(-0.7, -2.1, -8.3, None, None),  # D73: the line ends before 11 m
    _shape(-2.4, -3.6, -5.0, -6.2, -7.4),  # gentle, but 6 m off
])
def test_real_bends_still_hand_over_at_once(line):
    assert _run(line) == 2
