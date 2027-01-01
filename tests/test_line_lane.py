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


def parting(y, at_m, slope):
    """A line one lane over that leaves for good from at_m (map metres ahead) on: the roads part there."""
    x = np.arange(0.0, 25.0)
    side = 1.0 if y > 0 else -1.0
    return np.stack([x, np.minimum(x / 3.0, 1.0) * y + side * slope * np.maximum(x - at_m, 0.0)], axis=1)


def test_the_lane_has_to_last_until_we_are_in_it():
    """2027-01-01: of 38 lane changes asked for in the recordings, 5 came too late: an island (D241), barrels (D244), a crash
    cushion (D220) between us and the lane. The line itself shows it 3.5 s ahead."""
    k, v = 5.0, 15.0  # 3.5 s = 52 m = 10.5 map metres
    far = np.linspace(0.0, 120.0, 60)
    lasts = lambda xy, v=v: LineLane.lasts(xy, far, 0 * far, k, v)  # noqa: E731
    assert lasts(line(1.3)) and lasts(line(-2.0)) and lasts(parting(1.3, 12.0, 0.8))
    assert not lasts(parting(-2.0, 4.0, 0.8)) and not lasts(parting(1.3, 4.0, 0.8))
    assert lasts(parting(-2.0, 7.0, 0.8), v=8.0)  # slower: the change is over before that
    assert lasts(line(1.3)[:8]) and lasts(None)  # a short line that stays beside us: no reason against it
    assert not lasts(parting(-2.0, 4.0, 0.8)[:10])  # D241: it left the minimap sideways before that place


def test_no_lane_change_without_room():
    k = KeepAssist()
    a = dict(line_side="right", lean="right")
    assert k.update(**keep(**a, v_mps=5.0, room=False)) == "" and not k.last_event  # too slow for a lane change anyway
    assert k.update(**keep(**a, room=False)) == "" and k.blinker is None and "too late" in k.last_event
    assert k.update(**keep(now=1.0, **a, room=True)) == "signal"
    assert k.update(**keep(now=1.5, **a, room=True, lc_state=2)) == "changing"
    assert k.update(**keep(now=2.0, **a, room=False, lc_state=2)) == "changing"  # under way: finish it


def test_no_lane_change_right_before_a_junction_or_split():
    """D240: "keep right" in 12 m at 55 km/h, road works between the roads; D220: in 25 m at 41 km/h, a guard rail 3 s later; D289: a
    right turn in 13 m. The limit held only while the line could not be read."""
    k = KeepAssist()
    a = dict(line_side="own", lean="right")
    assert k.update(**keep(instr=TurnInstr("right", 12.0, "keep"), **a)) == "" and "too late" in k.last_event
    assert k.update(**keep(now=1.0, instr=TurnInstr("right", 45.0, "keep"), **a)) == "signal"
    a = dict(line_side="right", lean="right")
    for instr, v in ((TurnInstr("right", 13.0, "turn"), 12.0), (TurnInstr("left", 12.0, "keep"), 12.0), (TurnInstr("right", 25.0, "keep"), 11.4)):
        assert KeepAssist().update(**keep(instr=instr, v_mps=v, **a)) == ""
    assert KeepAssist().update(**keep(instr=TurnInstr("right", None, "turn"), **a)) == "signal"
