"""Route-distance label on the light daytime minimap (2026-12-25, D341/D343 crops in tests/data/hud_day, file name =
route_<true value>_<frame>.png). Before the edge cleanup the templates read 13 of 21 and the tesseract fallback read 530 as 80."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from opbridge.routeodo import LABEL_BOX, read_route_distance

DATA = Path(__file__).resolve().parent / "data" / "hud_day"


def _frame(crop: np.ndarray) -> np.ndarray:
    f = np.full((1080, 1920, 3), 120, np.uint8)
    x0, y0, x1, y1 = LABEL_BOX
    f[y0:y1, x0:x1] = crop
    return f


def test_daylight_labels_read_and_never_wrong():
    if not DATA.is_dir():
        pytest.skip("local test data (tests/data is not published)")
    crops = sorted(DATA.glob("route_*.png"))
    assert len(crops) >= 20
    right = wrong = 0
    for p in crops:
        truth = float(p.stem.split("_")[1])
        r = read_route_distance(_frame(cv2.imread(str(p))))
        if r is None:
            continue
        if r[0] == truth:
            right += 1
        else:
            wrong += 1
    assert wrong == 0
    assert right >= 15


def test_bright_top_row_does_not_join_the_digits():
    """A bright line along the top row of the label box (minimap edge, road) must not merge all columns into one glyph."""
    if not DATA.is_dir():
        pytest.skip("local test data (tests/data is not published)")
    p = DATA / "route_538_50.png"
    crop = cv2.imread(str(p))
    crop[0, :] = 255
    r = read_route_distance(_frame(crop))
    assert r is not None and r[0] == 538.0
