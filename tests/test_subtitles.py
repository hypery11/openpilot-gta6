"""Subtitles that reach into the minimap must not be read as the GPS line (opgta6/vision/subtitles.py)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from opgta6.vision.minimap import MinimapConfig, MinimapRoute
from opgta6.vision.subtitles import route_coloured, subtitle_boxes

TEAL = (217, 247, 165)  # BGR of the GPS line and of the speaker's name
ROOT = Path(__file__).resolve().parent.parent


def _frame(text_from: float | None, y: int = 957, w: int = 1920, h: int = 1080, name: int = 3, color=TEAL) -> np.ndarray:
    """grey road; a centred text line that starts at text_from (1080p pixels), the first `name` characters in the GPS line's colour"""
    im = np.full((1080, 1920, 3), 90, np.uint8)
    if text_from is not None:
        for i, x in enumerate(np.arange(text_from, 1920 - text_from - 50, 54).astype(int)):
            col = color if i < name else (255, 255, 255)
            for x0, y0, x1, y1 in ((x + 4, y - 20, x + 46, y - 20), (x + 4, y, x + 46, y), (x + 4, y + 18, x + 46, y + 18), (x + 25, y - 20, x + 25, y + 18)):
                cv2.line(im, (x0, y0), (x1, y1), (0, 0, 0), 11)
                cv2.line(im, (x0, y0), (x1, y1), col, 5)
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) if h != 1080 else im


def test_finds_the_left_end_from_the_right_end():
    (x0, y0, _, y1), = subtitle_boxes(_frame(200))
    assert 165 <= x0 <= 206 and y0 <= 932 and y1 >= 980


def test_upper_line_and_smaller_pictures():
    (x0, y0, _, y1), = subtitle_boxes(_frame(200, y=893))
    assert x0 <= 206 and y1 < 930
    assert len(subtitle_boxes(_frame(200, w=1280, h=720))) == 1


@pytest.mark.parametrize("im", [
    _frame(None),
    _frame(600),  # a short line does not reach the minimap
    np.full((1080, 1920, 3), 255, np.uint8),
    np.zeros((1080, 1920, 3), np.uint8),
    np.zeros((40, 60, 3), np.uint8),
    np.zeros((200, 10, 3), np.uint8),
])
def test_nothing_on_the_minimap(im):
    assert subtitle_boxes(im) == []


def test_only_a_name_in_the_colour_of_the_route_is_hidden():
    for im, hidden in ((_frame(200), True), (_frame(200, w=1280, h=720), True), (_frame(200, color=(150, 250, 250)), False),
                       (_frame(200, color=(240, 160, 245)), False), (_frame(200, name=0), False)):
        box, = subtitle_boxes(im)
        assert (route_coloured(im, box) is not None) == hidden


def test_the_route_under_other_text_stays():
    cfg = MinimapConfig.load(ROOT / "configs" / "minimap_gta6.json")
    im = _frame(175, name=2, color=(150, 250, 250))
    cv2.line(im, (182, 1000), (182, 890), TEAL, 14)
    assert MinimapRoute(cfg).process(im).found


def test_bright_ground_beside_the_text_does_not_move_its_left_end():
    im = _frame(200)
    im[925:990, 1740:] = 235  # planks in the sun, right behind the last letter
    (x0, _, _, _), = subtitle_boxes(im)
    assert 150 <= x0 <= 206


def test_lane_lines_are_not_text():
    im = _frame(None)
    for x in range(300, 1900, 250):
        cv2.line(im, (x, 1079), (960 + (x - 960) // 3, 700), (255, 255, 255), 14)
    assert subtitle_boxes(im) == []


def test_the_name_is_not_the_route():
    cfg = MinimapConfig.load(ROOT / "configs" / "minimap_gta6.json")
    im = _frame(205)
    cv2.line(im, (182, 1000), (182, 890), TEAL, 14)  # the route: straight ahead of the arrow
    straight = _frame(None)
    cv2.line(straight, (182, 1000), (182, 890), TEAL, 14)
    want, got = MinimapRoute(cfg).process(straight), MinimapRoute(cfg).process(im)
    assert want.found
    # the part under the text may be missing, but nothing leads to the right
    assert not got.found or abs(float(got.route_xy[-1, 1])) < 2.0
