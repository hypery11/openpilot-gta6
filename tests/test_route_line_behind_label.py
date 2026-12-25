"""The cyan route line behind the remaining-distance text must not leave the speed guard without readings.

2026-12-23, D173 (night ramp): the line ran behind "1.97 公里" for 4 s, the grey reading gave nothing, RouteSpeedGuard had no route
speed while the estimate read 46 km/h at a true 64-72, and the car reached the ramp-end junction at about 70. The darkest colour
channel keeps the white text and darkens the cyan. Crops of the label box (LABEL_BOX) from that recording; local data only."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from opbridge import routeodo

DATA = Path(__file__).parent / "data" / "route_line_label"
LINE = sorted(DATA.glob("d173_*.png"))


def _full(crop: np.ndarray) -> np.ndarray:
    """Put a label-box crop back into a 1920x1080 picture."""
    im = np.zeros((1080, 1920, 3), np.uint8)
    x0, y0, x1, y1 = routeodo.LABEL_BOX
    im[y0:y1, x0:x1] = crop
    return im


@pytest.mark.parametrize("p", LINE, ids=lambda p: p.stem)
def test_line_behind_the_text_reads_with_the_darkest_channel(p):
    want = float(p.stem.split("_")[-1])
    im = _full(cv2.imread(str(p)))
    assert routeodo.read_route_distance(im) is None  # the D173 failure
    assert routeodo.read_route_distance(im, darkest=True) == (want, "km")


def test_crops_are_there():
    if not LINE:
        pytest.skip("local test data (tests/data is not published)")
    assert len(LINE) == 4


def test_grey_reading_is_kept_where_it_works():
    """Where the grey reading works it is the one used: the darkest channel read 1.79 here (template score 0.699 < 0.7, then
    tesseract), the grey one 1.75."""
    p = DATA / "grey_reads_d173_63s_1750.png"
    if not p.exists():
        pytest.skip("local test data (tests/data is not published)")
    assert routeodo.read_route_distance(_full(cv2.imread(str(p)))) == (1750.0, "km")
