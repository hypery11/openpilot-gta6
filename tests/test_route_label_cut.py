"""Distance label: a number that lost its last digits is not a distance (2026-12-31: "679" read as 6, the destination seemed 6 m away)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from opbridge.routeodo import _blank_behind, read_route_label

DATA = Path(__file__).parent / "data" / "route_label_cut"


@pytest.mark.parametrize("p", sorted(DATA.glob("D*.png")), ids=lambda p: p.stem)
def test_number_that_lost_digits_is_not_read(p):
    c = cv2.imread(str(p))
    assert read_route_label(c) is None


@pytest.mark.parametrize("p", sorted(DATA.glob("ok_*.png")), ids=lambda p: p.stem)
def test_whole_number_is_read(p):
    assert read_route_label(cv2.imread(str(p))) == (float(p.stem.split("_")[-1]), "m")


def _label(background, line=None, digit=False):
    c = np.full((36, 204, 3), background, np.uint8)
    if line:
        cv2.line(c, (0, 18), (203, 22), line, 3)
    if digit:  # its white is as faint as the background, only the outline shows
        cv2.putText(c, "7", (62, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(c, "7", (62, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, background, 1)
    return c


def test_faint_digit_behind_the_number():
    assert not _blank_behind(_label((140, 160, 150), digit=True), 62)


@pytest.mark.parametrize("background", [(140, 160, 150), (30, 45, 20)])
def test_nothing_or_only_the_route_line_behind_the_number(background):
    assert _blank_behind(_label(background), 60)
    assert _blank_behind(_label(background, line=(230, 255, 70)), 60)
