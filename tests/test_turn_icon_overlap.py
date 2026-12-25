"""The arrow of the turn instruction when a minimap icon touches the arrow box (2026-12-20, D66: its black outline counted as part of
the arrow, "turn left" was read as "other" for 36 s and the turn was never prepared). Drawn pictures only."""
import cv2
import numpy as np
import pytest

from opbridge.navinstr import _icon_side

CYAN, DARK, PINK = (222, 255, 66), (20, 20, 20), (150, 90, 230)  # BGR


def icon(kind: str, side: str) -> np.ndarray:
    """64 x 64 arrow box as the game draws it: dark rounded corners, stem and head."""
    im = np.full((64, 64, 3), CYAN, np.uint8)
    for x, y in ((61, 0), (61, 61)):
        im[y:y + 3, x:x + 3] = DARK
    if kind == "turn":
        cv2.line(im, (37, 50), (37, 26), DARK, 4)
        cv2.line(im, (37, 26), (27, 26), DARK, 4)
        cv2.fillPoly(im, [np.array([[16, 26], [28, 19], [28, 33]])], DARK)
    else:  # keep: the stem bends 45 degrees
        cv2.line(im, (40, 50), (40, 35), DARK, 4)
        cv2.line(im, (40, 35), (26, 20), DARK, 4)
        cv2.fillPoly(im, [np.array([[18, 13], [32, 17], [22, 27]])], DARK)
    return im if side == "left" else im[:, ::-1].copy()


def with_map_icon(im: np.ndarray, x: int) -> np.ndarray:
    """Upper edge of a map icon (pink, black outline) over the lower edge of the box."""
    im = im.copy()
    cv2.rectangle(im, (x, 60), (x + 22, 70), PINK, -1)
    cv2.rectangle(im, (x, 60), (x + 22, 70), DARK, 3)
    return im


@pytest.mark.parametrize("kind", ["turn", "keep"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_plain_arrow(kind, side):
    assert _icon_side(icon(kind, side)) == side


@pytest.mark.parametrize("kind", ["turn", "keep"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("x", range(-16, 62, 6))
def test_a_map_icon_at_the_edge_does_not_change_the_side(kind, side, x):
    assert _icon_side(with_map_icon(icon(kind, side), x)) == side


def test_no_box_and_straight_on():
    assert _icon_side(np.full((64, 64, 3), 60, np.uint8)) is None
    im = np.full((64, 64, 3), CYAN, np.uint8)
    cv2.line(im, (32, 50), (32, 14), DARK, 5)
    assert _icon_side(im) == "other"
    assert _icon_side(with_map_icon(im, -6)) == "other"
