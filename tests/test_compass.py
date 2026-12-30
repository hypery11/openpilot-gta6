"""The N mark on the edge of the minimap as a compass (opbridge/compass.py)."""
import math

import cv2
import numpy as np
import pytest

from opbridge.compass import CENTRE, Compass, _mark, camera_bearing


def _picture(bearing_deg, r=150, noise=6.0, seed=0):
    g = np.random.default_rng(seed).normal(120, noise, (1080, 1920)).clip(0, 255).astype(np.uint8)
    a = math.radians(bearing_deg)  # looking east: north is to the left
    x, y = round(CENTRE[0] - r * math.sin(a) - 7.5), round(CENTRE[1] - r * math.cos(a) - 7.5)
    m = _mark()
    y0, x0 = min(max(y, 865), 1055), min(max(x, 20), 335)
    g[y0 : y0 + 15, x0 : x0 + 15] = m
    want = -math.degrees(math.atan2(x0 + 7.5 - CENTRE[0], CENTRE[1] - y0 - 7.5)) % 360
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), want


@pytest.mark.parametrize("deg", [0, 45, 90, 135, 200, 270, 359])
def test_bearing_from_the_mark(deg):
    im, want = _picture(deg)
    assert abs((camera_bearing(im) - want + 180) % 360 - 180) < 1.0


def test_no_mark_no_bearing():
    im, _ = _picture(0)
    im[860:1076, 14:356] = 120
    assert camera_bearing(im) is None
    assert camera_bearing(np.zeros((720, 1280, 3), np.uint8)) is None


def test_hidden_mark_goes_on_with_the_chase_camera():
    c = Compass()
    assert c.update(0.0, 90.0, 0.0) == pytest.approx(math.radians(-90))
    h = c.update(0.4, None, 20.0)  # the car points 20 deg right of the camera: it follows to the right
    assert math.degrees(h) == pytest.approx(-98.0, abs=0.1)
    for i in range(1, 6):
        c.update(0.4 + 0.5 * i, None, 20.0)
        assert not c.slipped
    assert c.update(3.0, 120.0, 20.0) == pytest.approx(math.radians(-120)) and c.slipped  # back again: at once, older headings do not fit
    c.update(3.1, 121.0, 0.0)
    assert not c.slipped


def test_never_seen_mark_still_gives_the_turn():
    c = Compass()
    a = c.update(0.0, None, 30.0)
    assert math.degrees(c.update(0.5, None, 30.0) - a) == pytest.approx(-15.0, abs=0.1)


def test_a_jump_needs_a_second_reading():
    c = Compass()
    c.update(0.0, 10.0, 0.0)
    assert math.degrees(c.update(0.1, 150.0, 0.0)) == pytest.approx(-10.0)  # another white spot
    assert math.degrees(c.update(0.2, 11.0, 0.0)) == pytest.approx(-11.0)
    c.update(0.3, 200.0, 0.0)
    assert math.degrees(c.update(0.4, 205.0, 0.0)) == pytest.approx(-205.0)  # the camera was really turned (R3)


def test_across_north_is_no_jump():
    c = Compass()
    c.update(0.0, 358.0, 0.0)
    assert math.degrees(c.update(0.1, 3.0, 0.0)) == pytest.approx(-3.0)
