"""Yellow lines in poor light (opbridge/wrongway.py: yellow_lines_dim), used only together with the GPS line."""
import math

import numpy as np
import pytest

from opbridge.supervisor import YellowAndLine
from opbridge.wrongway import yellow_lines, yellow_lines_dim

HFOV, CAM_H, CAM_X, PITCH = 70.0, 3.1, -9.6, 7.0
VIEW = (HFOV, CAM_H, CAM_X, PITCH, None, 0.0)


def road(y_line, colour=(95, 150, 170), light=1.0):
    """Chase picture of a grey road with one painted line at y_line (m, left positive); light: 1 = day"""
    import cv2

    W, H = 1920, 1080
    f, p = 0.5 * W / math.tan(math.radians(HFOV) / 2), math.radians(PITCH)
    R = np.array([[0.0, -1.0, 0.0], [-math.sin(p), 0.0, -math.cos(p)], [math.cos(p), 0.0, -math.sin(p)]])

    def px(x, y):
        q = R @ np.array([x - CAM_X, y, -CAM_H])
        return f * q[0] / q[2] + W / 2, f * q[1] / q[2] + H / 2

    img = np.full((H, W, 3), 110, np.uint8)
    img[: H // 3] = (200, 160, 120)
    if y_line is not None:
        for x in np.arange(1.0, 40.0, 0.5):
            quad = [px(x, y_line + 0.075), px(x + 0.5, y_line + 0.075), px(x + 0.5, y_line - 0.075), px(x, y_line - 0.075)]
            cv2.fillConvexPoly(img, np.round(np.array(quad)).astype(np.int32), colour)
    return np.clip(img * light, 0, 255).astype(np.uint8)


def test_by_day_both_find_it():
    for find in (yellow_lines, yellow_lines_dim):
        assert any(abs(q.y_m + 2.0) < 0.4 for q in find(road(-2.0), *VIEW))


@pytest.mark.parametrize("light", [0.5, 0.35, 0.28])
def test_after_sunset_only_the_dim_one_finds_it(light):
    if light < 0.4:  # at half the light the painted line of this drawing is still yellow enough for the other one
        assert yellow_lines(road(-2.0, light=light), *VIEW) == []
    assert any(abs(q.y_m + 2.0) < 0.4 for q in yellow_lines_dim(road(-2.0, light=light), *VIEW))


@pytest.mark.parametrize("light", [1.0, 0.35])
def test_white_line_or_bare_road_is_not_yellow(light):
    assert yellow_lines_dim(road(-2.0, (230, 230, 230), light), *VIEW) == []
    assert yellow_lines_dim(road(None, light=light), *VIEW) == []


def test_the_two_signs_with_gaps_as_read_in_d50():
    """D50, 248-251.4 s at about 5 Hz: line on the right read for 1.1 s, gone for 1 s, read again; GPS line 2.5 m to the right"""
    seen = {0.2: -1.6, 0.4: -2.2, 0.7: -2.5, 0.9: -2.6, 1.1: -2.6, 1.3: -2.5, 2.4: -1.4, 2.7: -1.9, 2.9: -2.0}
    rule, now = YellowAndLine(), 0.0
    while now < 4.0:
        y = [v for t, v in seen.items() if t <= now < t + 0.22]
        if rule.update(now, y, -2.5, 8.8, True):
            break
        now += 0.05
    assert now < 1.6  # the car stood nose to nose 5 s later


def test_the_way_back_never_leads_to_the_left():
    """D50 read again: yellow lines as the detector gave them at 248.8, 251.9 and 254.8 s."""
    from opbridge.wrongway import YellowLine, recovery_path

    def at6(*ys, angle=0.0):
        p = recovery_path([YellowLine(y, angle, 300) for y in ys])
        return None if p is None else float(np.interp(6.0, p[:, 0], p[:, 1]))

    assert at6(-2.5) == pytest.approx(-4.4)  # as before: half a lane right of the line
    assert at6(5.7) is None  # stray line far to the left: not followed
    assert at6(-2.2, 1.3) == pytest.approx(-4.1)  # the line still to be crossed, not the nearer one
    assert at6(0.5) == pytest.approx(-1.4)  # line passing under the car
    assert at6(2.6) == 0.0  # already right of it: straight on, not back towards it
    assert at6(0.8, -9.0) == pytest.approx(-1.1)  # a far line on the right belongs to another road
    assert recovery_path([]) is None
