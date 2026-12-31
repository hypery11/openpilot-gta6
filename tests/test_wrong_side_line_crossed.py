"""The same yellow line first on our left and then on our right = we drove over it (opbridge/wrongway.py: CrossedLine)."""
import math

import pytest

from opbridge.wrongway import WrongWay, YellowLine

STEP = 0.1


def _drive(y0=2.0, deg=5.0, v=10.0, secs=8.0, seen=lambda t, y: True, extra=lambda t: [], yaw=0.0, driving=lambda t: True, reads=None):
    """Drive at an angle over a yellow line y0 metres to our left. -> (seconds until "wrong side", seconds until the line is under us)"""
    ww, y, th, under = WrongWay(), y0, math.radians(deg), None
    for i in range(int(secs / STEP)):
        t = i * STEP
        ys = reads(t) if reads else ([y] if seen(t, y) else [])
        ww.update(100.0 + t, [YellowLine(q, 0.0, 300) for q in ys + extra(t)], v, yaw=yaw, driving=driving(t))
        if under is None and y < 0:
            under = t
        if ww.active:
            return t, under
        th += yaw * STEP
        y -= v * STEP * math.sin(th)
    return None, under


def test_a_line_that_went_from_left_to_right_counts_at_once():
    t, under = _drive()
    assert under < t < under + 1.3  # 0.7 m beyond it, read twice: not another 1.2 s on top


def test_the_line_may_be_out_of_sight_while_the_car_hides_it():
    """D425: read at 3.4 m on the left, nothing for 2.6 s, then 2.4 m on the right with gaps"""
    t, under = _drive(y0=3.4, deg=7.0, v=10.0, seen=lambda t, y: y > 2.5 or (y < -1.2 and int(t / STEP) % 3 != 0))
    assert t is not None and t < under + 2.0


@pytest.mark.parametrize("kw", [
    dict(deg=0.0),  # along it
    dict(deg=5.0, secs=2.0),  # not over it yet
    dict(deg=5.0, seen=lambda t, y: y > 0 or int(t / STEP) % 4 == 0, driving=lambda t: False),  # route following drives
    dict(reads=lambda t: [2.0] if t < 3 else [-4.8] if int(t / STEP) % 4 == 0 else []),  # another line, 7 m away
    dict(reads=lambda t: [2.0] + ([-3.2] if int(t / STEP) % 4 == 0 else [])),  # yellow on both sides
    dict(deg=0.0, reads=lambda t: [2.0] if t < 1 else [-2.2] if 7.0 < t and int(t / STEP) % 4 == 0 else []),  # 60 m further on
])
def test_not_the_same_line(kw):
    assert _drive(**kw)[0] is None


def test_the_line_from_the_beginning_on_the_right_still_needs_the_full_time():
    ww, t = WrongWay(), 0.0
    while not ww.active:
        ww.update(100.0 + t, [YellowLine(-2.0, 0.0, 300)], 10.0, yaw=0.0, driving=True)
        t += STEP
    assert t == pytest.approx(ww.cfg.hold_s, abs=0.25)
