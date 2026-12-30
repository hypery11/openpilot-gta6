"""RouteSpeed: the speed from the picture, corrected with the distance to the destination on the minimap (2026-12-30)."""

import math
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from opbridge.routeodo import LABEL_BOX, RouteSpeed, RouteSpeedConfig, label_crop
from opbridge.state import MotionEstimator

C = RouteSpeedConfig()
HOLD = (C.rolling + C.drag * 16.0) / C.throttle_accel  # holds 16 m/s on a level road


def drive(true_v, pic_v, seconds=30.0, fine=True, late=0.1, start=900.0, shown=None, pedals=lambda t: (HOLD, 0.0), readings=True):
    """20 pictures and 10 readings a second; returns [(t, true speed, speed of the filter)]. shown(t, metres) = what is on the display."""
    r, left, out, wait = RouteSpeed(), start, [], []
    for i in range(int(seconds * 20)):
        t = i * 0.05
        left -= true_v(t) * 0.05
        if readings and i % 2 == 0:
            m = left if shown is None else shown(t, left)
            if m is not None:
                wait.append((t, float(math.floor(m)) if fine else round(m / 10.0) * 10.0))
        while wait and wait[0][0] <= t - late:
            r.see(*wait.pop(0), fine)
        out.append((t, true_v(t), r.step(t, pic_v(t), *pedals(t))))
    return out


def error(out, a=5.0, b=1e9):
    return float(np.mean([abs(v - u) for t, u, v in out if a <= t <= b]))


def swing(t):
    return 16.0 + 1.7 * math.sin(2 * math.pi * t / 9.0)  # wrong by 4.3 km/h (sd) for seconds at a time, as recorded


def test_slow_errors_of_the_picture_are_corrected():
    assert error(drive(lambda t: 16.0, swing, readings=False)) > 0.9
    assert error(drive(lambda t: 16.0, swing)) < 0.35
    assert error(drive(lambda t: 16.0, swing, fine=False, start=3000.0)) < 0.7  # 10 m steps


def test_a_real_change_of_speed_is_followed():
    def v(t):
        return 16.0 if t < 10.0 else max(9.0, 16.0 - 1.2 * (t - 10.0))
    out = drive(v, lambda t: v(max(0.0, t - 0.5)), pedals=lambda t: (0.0, 0.0) if 10.0 <= t < 15.8 else (HOLD, 0.0))
    assert error(out) < 0.35 and max(abs(q - u) for t, u, q in out if t > 5.0) < 1.2


@pytest.mark.parametrize("fine", [True, False])
def test_a_picture_that_reads_far_too_low_or_too_high(fine):
    # unlit road (2026-12-19): 10 km/h at a true 61; D156: the other way round
    assert error(drive(lambda t: 17.0, lambda t: 3.0, fine=fine, start=5000.0 if not fine else 900.0), a=6.0) < 1.5
    assert error(drive(lambda t: 12.0, lambda t: 16.0, fine=fine, start=5000.0 if not fine else 900.0), a=6.0) < 1.5


def test_without_a_destination_it_follows_the_picture():
    out = drive(lambda t: 16.0, swing, readings=False)
    assert max(abs(v - swing(t)) for t, _, v in out if t > 3.0) < 0.8
    # the readings stop in the middle: back to the picture within a few seconds
    out = drive(lambda t: 16.0, lambda t: 13.0, shown=lambda t, m: m if t < 10.0 else None)
    assert [v for t, _, v in out if t < 10.0][-1] > 15.0 and out[-1][2] == pytest.approx(13.0, abs=0.3)


def test_misreads_and_new_routes():
    def shown(t, m):
        k = round(t * 10)
        return m / 100.0 if k % 37 == 5 else m + (900.0 if t > 12.0 else 0.0) - (300.0 if t > 20.0 else 0.0)
    out = drive(lambda t: 16.0, swing, shown=shown)
    assert error(out) < 0.8 and max(abs(v - 16.0) for t, _, v in out if t > 3.0) < 2.8


def test_driving_away_from_the_destination_does_not_look_slow():
    """D318: the distance grew, 16 km/h was read at 39: openpilot would have stepped on the throttle."""
    away = 0.0

    def shown(t, m):
        nonlocal away
        away = max(away, 2 * 12.0 * (t - 10.0))
        return m + away
    out = drive(lambda t: 12.0, lambda t: 12.0, shown=shown)
    assert min(v for t, _, v in out if t > 3.0) > 10.5


def test_off_the_route_the_picture_sets_a_lower_limit():
    out = drive(lambda t: 13.0, lambda t: 13.0, shown=lambda t, m: m if t < 10.0 else 770.0 - 1.5 * (t - 10.0))
    assert min(v for t, _, v in out if t > 3.0) > 0.6 * 13.0 - 0.3


def test_late_readings_are_not_corrected_twice():
    for late in (0.0, 0.2, 0.4):
        assert error(drive(lambda t: 16.0, lambda t: 13.0, late=late), a=6.0) < 0.4, late


def test_standing_and_pulling_away():
    def v(t):
        return 0.0 if t < 8.0 else min(14.0, 2.5 * (t - 8.0))
    out = drive(v, lambda t: v(max(0.0, t - 0.5)), pedals=lambda t: (0.0, 0.0) if t < 8.0 else (0.45, 0.0))
    assert max(q for t, _, q in out if t < 8.0) < 0.3
    assert max(abs(q - u) for t, u, q in out if t > 8.0) < 2.0


@pytest.mark.parametrize("fine,start", [(False, 1404.0), (False, 1396.0), (True, 700.0)])
@pytest.mark.parametrize("before", [0.0, 6.0])
def test_after_a_start_the_unchanged_reading_does_not_hold_the_speed_down(fine, start, before):
    """2026-12-30 D403: "1.40 km" for the first 10 m; 7 km/h at a true 19, too much curve asked, across the road onto the grass.
    before: seconds of standing with the throttle already pressed for the last one (the car needs 0.8 s to move)"""
    def v(t):
        return min(12.0, max(0.0, 2.6 * (t - before - 0.8)))
    out = drive(v, lambda t: v(max(0.0, t - 0.4)), seconds=before + 8.0, fine=fine, start=start,
                pedals=lambda t: (0.0, 0.0) if t < before else (0.45, 0.0))
    late = [(t, u, q) for t, u, q in out if u > 2.0]
    assert min(q / u for _, u, q in late) > 0.67
    assert max(abs(q - u) for _, u, q in late) < 2.8


def test_slowing_with_the_pedals_released_is_not_learned_as_resistance():
    """The game brakes by itself without R2 at low speed; taken for a resistance it held the speed down after the next start"""
    def v(t):
        return max(0.0, 6.0 - 3.0 * t)
    r = RouteSpeed()
    for i in range(80):
        t = i * 0.05
        r.step(t, v(max(0.0, t - 0.4)), 0.0, 0.0)
    assert -1.0 < r.x[2] < 0.5


def test_the_corrected_speed_is_the_one_that_is_reported():
    m = MotionEstimator()
    for i in range(100):
        m.update(0.05 * (i + 1), 10.0, 0.0, None, lambda v: v + 0.02 * i)
    assert m.m.v == pytest.approx(10.0 + 0.02 * 99) and m.speed.v == pytest.approx(10.0)
    assert m.m.a == pytest.approx(0.4, abs=0.05)  # the acceleration belongs to it, too


def test_the_reader_gets_the_right_piece_and_passes_it_on(monkeypatch):
    import cv2

    from opbridge.loop import nav

    rng = np.random.default_rng(0)
    nv12 = cv2.GaussianBlur(rng.integers(16, 235, (1620, 1920), np.uint8), (0, 0), 4)
    x0, y0, x1, y1 = LABEL_BOX
    whole = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)[y0:y1, x0:x1]
    assert np.abs(label_crop(nv12).astype(int) - whole).max() <= 2
    me = SimpleNamespace(exit=threading.Event(), label_q=queue.Queue(), route_speed=RouteSpeed(), route_read=None)
    seen = []

    def read(crop, darkest=False):
        seen.append(darkest)
        if len(seen) == 1:
            return None  # the grey picture gives nothing: second try
        if len(seen) == 3:
            me.exit.set()
            raise ValueError("broken picture")  # must not end the thread
        return 412.0, "m"
    monkeypatch.setattr(nav, "read_route_label", read)
    me.label_q.put((7.0, whole))
    me.label_q.put((7.1, whole))
    nav.NavMixin.label_loop(me)
    assert seen == [False, True, False] and list(me.route_speed.new) == [(7.0, 412.0, True)]
