"""The GPS line bends away while openpilot, without a lane in sight, goes straight on (opbridge/supervisor.py: BendAway)."""
import numpy as np
import pytest

from opbridge.supervisor import BendAway, bend_watch

BEND = [(float(x), 0.0 if x < 4 else 0.12 * (x - 4) ** 2) for x in range(15)]  # 5.9 m to the left at 11 m
STRAIGHT = [(float(x), 0.2) for x in range(20)]
K = 3.5  # real metres per metre of the minimap at about 30 km/h (opbridge/mapscale.py)


def _plan(curv=0.0, end=80.0):
    """openpilot's plan in real metres, left positive: a bend of this curvature, `end` metres long"""
    x = np.linspace(0.0, end, 33)
    return x, 0.5 * curv * x * x


def _run(line, curv=0.0, v=4.0, blind=True, n=12, step=0.25, k=K, plan=None, only=None):
    """-> index of the reading at which route following takes over"""
    rule = BendAway()
    plan = _plan(curv) if plan is None else plan
    return next((i for i in range(n) if rule.update(100.0 + i * step, line(i) if callable(line) else line, plan, curv, k, v, blind, only)), None)


def test_hands_over_half_a_second_after_the_bend_shows():
    assert _run(BEND) == 2
    assert _run([(x, -y) for x, y in BEND]) == 2


@pytest.mark.parametrize("kw", [
    dict(line=STRAIGHT),
    dict(line=BEND, curv=2 * 5.9 / (121 * K)),  # openpilot takes the bend itself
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
    assert not any(rule.update(100.0, BEND, _plan(), 0.0, K, 4.0, True) for _ in range(200))


def test_a_line_that_leaves_to_the_side_counts_too():
    assert BendAway.apart([(0.0, 0.0), (0.5, 3.0), (2.0, 9.0)], _plan(), 0.0, K) == pytest.approx(9.0)
    assert BendAway.apart(np.array(STRAIGHT), _plan(), 0.0, K) == pytest.approx(0.2)


def test_the_plan_is_in_real_metres_and_the_line_in_map_metres():
    """2026-12-31, D425 at 76 s: openpilot was in the bend, its plan 13.8 m to the left 41 m ahead; read as map metres with the curvature
    (0.0138) that was 0.8 m, the line 6.3 m to the left "bent away", and route following took the car out of the bend"""
    line = [(0.0, 0.0), (5.0, 1.0), (11.0, 6.3), (14.0, 9.0)]
    x = np.linspace(0.0, 77.0, 33)
    plan = (x, 13.8 * (x / 41.0) ** 2)
    assert BendAway.apart(line, plan, 0.0138, 3.73) == pytest.approx(2.6, abs=0.1)
    assert _run(line, curv=0.0138, plan=plan, k=3.73) is None


def test_a_plan_that_goes_the_other_way_counts():
    """2026-12-31, D429: the line to the left, the plan straight on over the edge of the ramp"""
    line = _shape(0.6, 1.6, 3.4, 3.2, 3.0)
    assert _run(line) is None
    assert _run(line, curv=-0.02) == 2


def test_a_short_plan_goes_on_with_the_curvature():
    """Plans that end before the place looked at (slow, or about to stop) swing about at their end: 9 wrong hand-overs in 261 drives"""
    wild = np.linspace(0.0, 20.0, 33)
    assert BendAway.apart(STRAIGHT, (wild, -0.1 * wild**2), 0.0, K) == pytest.approx(0.2)
    assert BendAway.apart(STRAIGHT, (wild, 0.0 * wild), 0.01, K) == pytest.approx(0.2 - 0.5 * 0.01 * K * 121)
    assert BendAway.apart(STRAIGHT, None, 0.0, K) == pytest.approx(0.2)  # no plan yet
    back = np.concatenate([np.linspace(0.0, 45.0, 20), np.linspace(44.0, 30.0, 13)])  # turns more than 90 deg
    assert BendAway.apart(STRAIGHT, (back, 0.1 * np.arange(33.0)), 0.0, K) == pytest.approx(0.2 - 0.1 * 38.5 / 45.0 * 19 / K)


def test_keep_left_covers_only_the_next_corner():
    """"Keep left, 0 m": a line that leaves to the left is the road openpilot misses (2027-01-02, D435: 16 s too late, into a flower bed),
    one that goes right is the corner after it (D436, same junction: openpilot was in its lane)"""
    assert _run(BEND, only="left") == 2
    assert _run([(x, -y) for x, y in BEND], only="left") is None
    assert _run([(x, -y) for x, y in BEND], only="right") == 2


class Instr:
    def __init__(self, kind, side, dist_m):
        self.kind, self.side, self.dist_m = kind, side, dist_m


@pytest.mark.parametrize("instr, beside, want", [
    (None, 0.0, (True, None)),
    (Instr("turn", "left", 12.0), 0.0, (False, None)),  # the business of TurnAssist
    (Instr("turn", "left", None), 0.0, (False, None)),
    (Instr("turn", "left", 29.0), 0.0, (True, None)),  # the road may bend before the turn (D21, D202)
    (Instr("keep", "left", 0.0), 0.5, (True, "left")),  # D435
    (Instr("keep", "left", None), 0.5, (True, "left")),
    (Instr("keep", "left", 0.0), -5.0, (True, "left")),
    (Instr("keep", "left", 60.0), 0.5, (True, "left")),
    (Instr("keep", "right", 81.0), 3.0, (True, None)),  # D284: the line on the side nobody asked for, the fork still far
    (Instr("other", "left", 138.0), 0.0, (True, None)),
])
def test_what_an_announcement_leaves_to_the_rule(instr, beside, want):
    """-> (the rule may look, only at lines that leave to this side)"""
    assert bend_watch(instr, beside, BendAway.turn_m) == want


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
