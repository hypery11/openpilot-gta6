"""The lane the game wants, read from the GPS line (2026-12-31), and the lane change for it."""
import numpy as np
import pytest

from opbridge.crossing import alongside
from opbridge.navinstr import TurnInstr
from opbridge.turnassist import KeepAssist, LineLane

X = np.linspace(0.0, 60.0, 30)


def line(y, bend=0.0):
    """GPS line in map metres, y to the left of us; it starts at the arrow and runs over to its lane (as on the minimap)."""
    x = np.arange(0.0, 13.0)
    return np.stack([x, np.minimum(x / 3.0, 1.0) * y + bend * x * x], axis=1)


def feed(lane, y, t0, t1, k=5.0, dt=0.25):
    out = []
    for t in np.arange(t0, t1, dt):
        out.append(lane.update(t, t, LineLane.beside(line(y), X, 0 * X, k)))
    return out


@pytest.mark.parametrize("y,side", [(1.3, "left"), (-2.0, "right"), (-0.3, "own"), (0.3, "own"), (-0.9, "own"), (7.0, "own")])
def test_the_side_after_three_seconds(y, side):
    lane = LineLane()
    s = feed(lane, y, 10.0, 14.0)
    assert s[-1] == side and s[0] == "own" and lane.lean == side
    if side != "own":
        assert s.index(side) == 12  # 3 s at 4 readings a second


def test_a_bend_is_not_a_lane():
    """Line and plan bend together: compared with each other, in the same unit (map metres / real metres)."""
    k, b = 5.0, 0.03
    assert LineLane.beside(line(-0.3, b), X, b / k * X * X, k) == pytest.approx(-0.3, abs=0.06)
    assert LineLane.beside(line(-0.3, b), X, 0 * X, k) > 0.2  # openpilot goes straight on where the line bends


def test_a_line_that_cannot_be_read():
    assert LineLane.beside(None, X, 0 * X, 5.0) is None and LineLane.beside(line(1.3)[:5], X, 0 * X, 5.0) is None
    lane = LineLane()
    assert feed(lane, 1.3, 10.0, 14.0)[-1] == "left"
    assert lane.update(14.3, 14.2, None) == "left" and lane.update(15.2, 14.9, None) is None and lane.lean is None
    assert feed(lane, 1.3, 15.5, 17.5)[-1] == "own"  # counts from the start again


def test_a_route_that_jumps_back_by_itself():
    lane = LineLane()
    assert set(feed(lane, -1.9, 10.0, 12.6)) == {"own"} and set(feed(lane, -0.3, 12.6, 15.0)) == {"own"} and lane.lean == "own"


def keep(**kw):
    a = dict(now=0.0, instr=None, v_mps=15.0, engaged=True, outer_gap=None, lc_state=0) | kw
    return a


def test_the_line_alone_starts_a_lane_change_and_ends_it():
    k = KeepAssist()
    assert k.update(**keep(line_side="left", lean="left")) == "signal" and k.blinker == "left" and k.torque(0.2) > 1200
    assert k.update(**keep(now=0.6, line_side="left", lean="left", lc_state=2)) == "changing"
    assert k.update(**keep(now=3.0, line_side="own", lean="own", lc_state=2)) == "changing"  # the line jumped over with us
    assert k.update(**keep(now=5.0, line_side="own", lean="own", lc_state=1)) == "settle" and k.changes == 1
    assert k.update(**keep(now=5.1, line_side="own", lean="own")) == "" and k.blinker is None


def test_two_lanes_over():
    k = KeepAssist()
    k.update(**keep(line_side="left", lean="left"))
    k.update(**keep(now=0.6, line_side="left", lean="left", lc_state=2))
    assert k.update(**keep(now=5.0, line_side="left", lean="left", lc_state=1)) == "settle"
    assert k.update(**keep(now=8.1, line_side="left", lean="left")) == "" and k.changes == 1
    assert k.update(**keep(now=8.2, line_side="left", lean="left")) == "signal"


def test_words_do_nothing_while_the_line_is_in_our_lane():
    """D409, D420: "keep right" in the right lane -> along the shoulder, onto the grass."""
    r = TurnInstr("right", 120.0, "keep")
    assert KeepAssist().update(**keep(instr=r, line_side="own", lean="own")) == ""
    assert KeepAssist().update(**keep(instr=r, line_side="left", lean="left")) == "signal"
    k = KeepAssist()
    k.update(**keep(instr=r, line_side="left", lean="left"))
    assert k.side == "left"
    # the words agree with the line: no need to wait
    assert KeepAssist().update(**keep(instr=r, line_side="own", lean="right")) == "signal"
    # the line cannot be read: the words are all there is
    assert KeepAssist().update(**keep(instr=r)) == "signal"


def test_not_for_the_lane_of_the_pin():
    assert KeepAssist().update(**keep(line_side="right", lean="right", left_m=120.0)) == ""
    assert KeepAssist().update(**keep(line_side="right", lean="right", left_m=400.0)) == "signal"


def test_a_vehicle_beside_us():
    k = KeepAssist()
    assert k.update(**keep(line_side="right", lean="right", beside={"right"})) == "" and k.blinker is None
    assert k.update(**keep(now=1.0, line_side="right", lean="right", beside={"left"})) == "signal"
    assert k.update(**keep(now=1.2, line_side="right", lean="right", beside={"right"})) == "" and k.blinker is None  # not begun yet
    k.update(**keep(now=1.5, line_side="right", lean="right"))
    k.update(**keep(now=2.0, line_side="right", lean="right", lc_state=2))
    assert k.update(**keep(now=2.2, line_side="right", lean="right", lc_state=2, beside={"right"})) == "changing"  # under way
    van, ahead, oncoming = (0.02, 0.45, 0.30, 0.80), (0.70, 0.45, 0.80, 0.56), (0.62, 0.40, 0.99, 0.95)
    minimap = (0.0, 0.70, 0.18, 0.99)
    assert alongside([("van", 0.9, van)]) == set() and alongside([("car", 0.8, van)]) == {"left"}
    assert alongside([("car", 0.8, ahead), ("car", 0.8, minimap)]) == set() and alongside([("truck", 0.8, oncoming)]) == {"right"}


def test_no_blinker_below_the_lane_change_speed():
    """Below 32 km/h a blinker is the wish to turn at the junction."""
    k = KeepAssist()
    k.update(**keep(line_side="left", lean="left"))
    assert k.blinker == "left"
    assert k.update(**keep(now=0.5, v_mps=8.9, line_side="left", lean="left")) == "settle" and k.blinker is None
    k = KeepAssist()
    k.update(**keep(line_side="left", lean="left"))
    k.update(**keep(now=0.6, line_side="left", lean="left", lc_state=2))
    assert k.update(**keep(now=1.0, v_mps=8.9, line_side="left", lean="left", lc_state=2)) == "changing" and k.blinker is None
