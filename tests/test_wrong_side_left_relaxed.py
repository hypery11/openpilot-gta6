""""None on the left" uses a looser line test (WrongWayConfig.left_relaxed, 2026-12-23 D231): low sun turned our white right lane
line yellow while the real centre line lay clearly on the left, as the diagonal hatch of a left-turn pocket (7 m) and as a median
edge 9.5 m out; the strict test takes neither (angle > 25 deg, farther than 6 m), so "yellow only on the right" latched twice."""
import math

import numpy as np

from opbridge.wrongway import WrongWay, WrongWayConfig, YellowLine, yellow_left_relaxed, yellow_lines

HFOV, CAM_H, CAM_X, PITCH = 70.0, 3.1, -9.6, 7.0
VIEW = (HFOV, CAM_H, CAM_X, PITCH, None, 0.0)
YELLOW = (95, 150, 170)  # BGR


def road(*lines):
    """Chase picture of a grey road; lines: (y at x = 6 m (m, left positive), angle (deg, left positive))"""
    import cv2

    W, H = 1920, 1080
    f, p = 0.5 * W / math.tan(math.radians(HFOV) / 2), math.radians(PITCH)
    R = np.array([[0.0, -1.0, 0.0], [-math.sin(p), 0.0, -math.cos(p)], [math.cos(p), 0.0, -math.sin(p)]])

    def px(x, y):
        q = R @ np.array([x - CAM_X, y, -CAM_H])
        return f * q[0] / q[2] + W / 2, f * q[1] / q[2] + H / 2

    img = np.full((H, W, 3), 110, np.uint8)
    img[: H // 3] = (200, 160, 120)
    for y6, ang in lines:
        k = math.tan(math.radians(ang))
        for x in np.arange(1.0, 30.0, 0.5):
            y0, y1 = y6 + k * (x - 6.0), y6 + k * (x + 0.5 - 6.0)
            quad = [px(x, y0 + 0.075), px(x + 0.5, y1 + 0.075), px(x + 0.5, y1 - 0.075), px(x, y0 - 0.075)]
            cv2.fillConvexPoly(img, np.round(np.array(quad)).astype(np.int32), YELLOW)
    return img


def test_median_edge_far_out_on_the_left_is_found_only_by_the_looser_test():
    img = road((-2.1, 0.0), (9.5, 0.0))
    strict = yellow_lines(img, *VIEW)
    assert strict and all(q.y_m < -0.5 for q in strict)
    assert any(abs(q.y_m - 9.5) < 0.8 for q in yellow_left_relaxed(img, *VIEW))


def test_turn_pocket_hatch_on_the_left_is_found_only_by_the_looser_test():
    img = road((-3.9, 0.0), (5.0, -35.0))
    assert all(q.y_m < -0.5 for q in yellow_lines(img, *VIEW))
    assert yellow_left_relaxed(img, *VIEW)


def test_the_looser_test_reports_nothing_on_the_right():
    assert yellow_left_relaxed(road((-2.1, 0.0)), *VIEW) == []
    assert yellow_left_relaxed(road((-2.1, 0.0), (-6.0, 30.0)), *VIEW) == []


def first_alarm(left_every=None, seconds=8.0, dt=0.1):
    ww = WrongWay()
    for i in range(int(seconds / dt) + 1):
        lines = [YellowLine(-2.1, 0.0, 300)]
        if left_every and i % left_every == 0:
            lines.append(YellowLine(9.5, 0.0, 300))
        if ww.update(i * dt, lines, 15.0):
            return i * dt
    return None


def test_yellow_on_the_left_in_every_other_picture_vetoes_the_latch():
    assert first_alarm(left_every=1) is None
    assert first_alarm(left_every=2) is None
    assert first_alarm(left_every=None) is not None


def test_config_defaults():
    c = WrongWayConfig()
    assert c.left_relaxed and c.left_max_angle_deg > c.max_angle_deg and c.left_max_side_m > c.max_side_m
