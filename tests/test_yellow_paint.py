"""A white line in coloured light is not a yellow line: the line is compared with the road beside it (opbridge/wrongway.py)."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from opbridge.wrongway import WrongWay, WrongWayConfig, paint_colour, white_paint, yellow_lines
from tests.test_yellow_dim import VIEW

YELLOW, WHITE, ASPHALT = (0.10, 0.50, 0.75), (0.75, 0.75, 0.75), (0.10, 0.10, 0.10)  # reflectance, BGR
SODIUM, HEADLIGHT, DAY = (0.10, 0.50, 1.0), (0.45, 0.85, 1.0), (1.0, 1.0, 1.0)  # colour of the light, BGR


def scene(y_line: float, paint, light, level: float) -> np.ndarray:
    """A road under one lamp, 1080p: linear light = reflectance x colour of the light x level, then sRGB."""
    from tests.test_yellow_dim import road
    mask = road(y_line, (255, 255, 255), 1.0).astype(int)
    base = road(None, light=1.0).astype(int)
    line = np.abs(mask - base).sum(2) > 60
    refl = np.where(line[..., None], np.array(paint), np.array(ASPHALT))
    lin = np.clip(refl * np.array(light) * level, 0, 1)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return cv2.GaussianBlur((srgb * 255).astype(np.uint8), (3, 3), 0)


NO_TINT = replace(WrongWayConfig(), tint_b=999.0, tint_a=999.0)  # the picture as a whole may be tinted: that has its own test


@pytest.mark.parametrize("light,level", [(SODIUM, 0.30), (HEADLIGHT, 0.80)])
def test_white_line_on_the_right_in_coloured_light_is_not_yellow(light, level):
    img = scene(-2.0, WHITE, light, level)
    assert yellow_lines(img, *VIEW, replace(NO_TINT, paint_check=False)), "the scene must fool the plain test"
    assert yellow_lines(img, *VIEW, NO_TINT) == []


@pytest.mark.parametrize("light,level", [(SODIUM, 0.30), (HEADLIGHT, 0.80), (DAY, 0.30), (DAY, 1.0), (DAY, 3.0)])
def test_yellow_line_on_the_right_is_still_found(light, level):
    lines = yellow_lines(scene(-2.0, YELLOW, light, level), *VIEW, NO_TINT)
    assert any(abs(q.y_m + 2.0) < 0.4 for q in lines)


def test_the_other_line_of_a_double_yellow_is_not_the_road_beside_it():
    """Read as two lines, the right one has the left one beside it, not the road: yellow next to yellow is still yellow
    (2026-12-23, a real wrong side at night: one such picture cost the alarm)."""
    def srgb(paint):
        return np.array([255 * (1.055 * (r * lamp * 0.30) ** (1 / 2.4) - 0.055) for r, lamp in zip(paint, SODIUM)])
    img = np.empty((40, 100, 3), np.uint8)
    img[:] = srgb(ASPHALT)
    img[:, 58:66] = img[:, 69:73] = srgb(YELLOW)  # the left line fills the place where the road is looked for
    others = np.zeros(img.shape[:2], np.uint8)
    others[:, 58:66] = 1
    ys, xs = (q.ravel() for q in np.mgrid[5:35, 69:73])
    assert not white_paint(paint_colour(img, others, ys, xs), NO_TINT)
    assert white_paint(paint_colour(img, np.zeros_like(others), ys, xs), NO_TINT), "the drawing must show the fault"


def test_lines_on_the_left_are_not_touched():
    """A yellow line on the left speaks against an alarm: it stays as easy to see as before."""
    img = scene(2.0, WHITE, HEADLIGHT, 0.80)
    assert len(yellow_lines(img, *VIEW, NO_TINT)) == len(yellow_lines(img, *VIEW, replace(NO_TINT, paint_check=False))) > 0


def test_no_wrong_side_alarm_from_a_white_edge_line_in_the_headlights():
    """D396: twice in one night drive, the second time the car ended on the grass."""
    white, yellow = (yellow_lines(scene(-2.4, p, HEADLIGHT, 0.80), *VIEW, NO_TINT) for p in (WHITE, YELLOW))
    before = yellow_lines(scene(-2.4, WHITE, HEADLIGHT, 0.80), *VIEW, replace(NO_TINT, paint_check=False))
    for lines, alarm in ((white, False), (yellow, True), (before, True)):
        w = WrongWay()
        for k in range(20):
            w.update(k * 0.2, lines, 16.0)
        assert w.active is alarm
