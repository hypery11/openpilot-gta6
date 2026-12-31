"""The center line of the road beyond a junction, 20 to 50 m ahead (opbridge/wrongway.py: yellow_lines_far)."""
import math

import cv2
import numpy as np
import pytest

from opbridge.wrongway import yellow_lines, yellow_lines_far
from tests.test_yellow_dim import VIEW

W, H = 1920, 1080


def pixel(x, y):
    """road point (metres ahead of the car's middle, to the left) -> picture"""
    hfov, h, cam_x, pitch = VIEW[0], VIEW[1], VIEW[2], math.radians(VIEW[3])
    f, x = 0.5 * W / math.tan(math.radians(hfov) / 2), x - cam_x
    z, d = x * math.cos(pitch) + h * math.sin(pitch), h * math.cos(pitch) - x * math.sin(pitch)
    return W / 2 - f * y / z, H / 2 + f * d / z


def street(lines, x0=18.0, x1=60.0, links=(), light=95):
    img = np.full((H, W, 3), light, np.uint8)
    img = cv2.add(img, np.random.default_rng(1).integers(0, 6, (H, W, 1), np.uint8).repeat(3, 2))
    quad = lambda a, b, y0, y1: cv2.fillPoly(img, [np.array([pixel(a, y0), pixel(b, y0), pixel(b, y1), pixel(a, y1)]).round().astype(np.int32)], (40, 150, 200))  # noqa: E731
    for y in lines:
        for k in (-0.17, 0.05):  # a double line
            quad(x0, x1, y + k, y + k + 0.12)
    for x, a, b in links:
        quad(x, x + 0.5, a, b)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_a_line_beyond_the_junction_is_read():
    """2026-12-31, D423: from the stop line it was in sight for 40 s, straight ahead and a little to the right, and never read"""
    img = street([-1.5])
    assert yellow_lines(img, *VIEW) == []
    assert any(q.y_m == pytest.approx(-1.5, abs=0.4) for q in yellow_lines_far(img, *VIEW))


def test_two_center_lines_joined_by_cross_pieces_are_two_lines():
    img = street([-1.0, -1.8], links=[(x, -1.8, -1.0) for x in (30.0, 36.0, 42.0)])
    ys = [q.y_m for q in yellow_lines_far(img, *VIEW)]
    assert any(y == pytest.approx(-1.0, abs=0.35) for y in ys) and any(y == pytest.approx(-1.85, abs=0.35) for y in ys), ys


def test_no_line_on_a_plain_road_or_from_a_blob():
    assert yellow_lines_far(street([]), *VIEW) == []
    img = street([])
    x, y = pixel(30.0, -2.0)
    cv2.circle(img, (int(x), int(y)), 30, (40, 150, 200), -1)  # a flower bed, a taxi far away
    assert yellow_lines_far(img, *VIEW) == []


def test_near_and_far_reading_of_one_line_count_once():
    from opbridge.wrongway import YellowLine, with_far
    near, far = [YellowLine(-1.2, 0.0, 300)], [YellowLine(-1.5, 0.0, 60), YellowLine(-2.4, 0.0, 60)]
    assert [q.y_m for q in with_far(near, far)] == [-1.2, -2.4]
    assert with_far([], far) == far


def test_the_way_back_leads_to_the_right_of_a_line_still_ahead():
    from opbridge.wrongway import recovery_path
    path = recovery_path(yellow_lines_far(street([-1.5]), *VIEW))
    assert path is not None and path[-1][1] == pytest.approx(-3.4, abs=0.8)
