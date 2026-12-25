"""A HUD number cut off by a blurred last digit must read as nothing, not as its first digits.

2026-12-22, D128 (dark ramp): the remaining distance "884 公尺" read as 8 and "871 公尺" as 87, so the route speed never formed for
12 s while the optical flow read ~0; the stuck recovery reversed a car that was rolling down the ramp."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from opbridge import hudocr, routeodo

DATA = Path(__file__).parent / "data" / "hud_cut"
CUT_CROPS = sorted(DATA.glob("route_*.png"))


@pytest.mark.parametrize("p", CUT_CROPS, ids=lambda p: p.stem)
def test_cut_off_route_distance_reads_as_cut(p):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    assert hudocr.read_number(g, 215) == hudocr.CUT


@pytest.mark.parametrize("p", CUT_CROPS, ids=lambda p: p.stem)
def test_cut_off_number_is_not_handed_to_tesseract(p, monkeypatch):
    def no_tesseract(img):
        raise AssertionError("tesseract must not guess a cut-off number")

    monkeypatch.setattr(routeodo, "_tesseract", no_tesseract)
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    assert routeodo.ocr_digits(g, 215, (r"\d+\.\d{2}", r"\d{1,3}")) is None


def test_without_the_check_the_old_prefix_comes_back(monkeypatch):
    """The crops really are the D128 failure: with the check off they read as the first digits."""
    if not DATA.is_dir():
        pytest.skip("local test data (tests/data is not published)")
    monkeypatch.setattr(hudocr, "END_GAP_PX", None)
    got = {p.stem: hudocr.read_number(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), 215) for p in CUT_CROPS}
    # a shorter prefix of the true number (which one depends on the templates: "87" until 2026-12-25, "8" since)
    for stem, true in (("route_884_read_as_8", "884"), ("route_871_read_as_87", "871")):
        assert got[stem] is not None and got[stem][0] and true.startswith(got[stem][0]) and len(got[stem][0]) < len(true)


def test_one_threshold_reading_the_whole_number_wins(monkeypatch):
    """CUT only when every threshold that read something saw the cut."""
    answers = iter([hudocr.CUT, ("884", 0.9)])
    monkeypatch.setattr(hudocr, "_read_once", lambda gray, thr, tp, clean_edges=False: next(answers))
    assert hudocr.read_number(np.zeros((36, 204), np.uint8), 215, templates={"0": np.zeros((24, 22))}) == ("884", 0.9)


def test_labelled_samples_still_read():
    ok, n = hudocr.evaluate(verbose=False)
    assert ok == n
