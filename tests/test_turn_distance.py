"""The distance of the turn instruction: a number that lost a digit does not fit the length of its line and counts as unreadable.

2026-12-30, D406: "133 公尺" read as 13 with nothing read before; route following began the turn 110 m early, on a bridge."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from opbridge.navinstr import DIST_BOX, _read_dist, number_fits

CROPS = sorted((Path(__file__).parent / "data" / "turn_label").glob("*.png"))


def line(right):
    g = np.zeros((26, 222), np.uint8)
    g[6:22, 10:right + 1] = 255
    return g


@pytest.mark.parametrize("right,number,cut", [
    (103, "133", "13"), (103, "128", "12"), (103, "123", "1"), (96, "113", "11"), (97, "131", "31"), (90, "111", "11"),
    (93, "38", "8"), (88, "13", "1"), (82, "11", "1"),
])
def test_only_the_whole_number_fits_the_line(right, number, cut):
    assert number_fits(line(right), number)
    assert not number_fits(line(right), cut)


def test_an_empty_line_fits_nothing():
    assert not number_fits(np.zeros((26, 222), np.uint8), "5")


@pytest.mark.parametrize("p", CROPS, ids=lambda p: p.stem)
def test_blurred_numbers_are_read_whole_or_not_at_all(p):
    """crops of D406 and D114, named <true number>_<what was read before>"""
    x0, y0, x1, y1 = DIST_BOX
    picture = np.zeros((1080, 1920, 3), np.uint8)
    picture[y0:y1, x0:x1] = cv2.imread(str(p))
    assert _read_dist(picture) in (None, float(p.stem.split("_")[0]))
