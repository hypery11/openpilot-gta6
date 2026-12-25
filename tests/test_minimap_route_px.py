import cv2
import numpy as np

from opbridge.minimap_dest import route_px


def _frame(route: bool) -> np.ndarray:
    f = np.full((1080, 1920, 3), (120, 160, 120), np.uint8)  # green-grey map
    cv2.line(f, (60, 1050), (300, 880), (200, 200, 200), 14)  # a road
    if route:
        cv2.line(f, (183, 1014), (300, 880), (235, 230, 40), 6)  # the cyan route line (BGR)
    return f


def test_route_line_counts_and_plain_map_does_not():
    assert route_px(_frame(True)) >= 300
    assert route_px(_frame(False)) == 0


def test_water_is_not_route():
    f = _frame(False)
    f[900:1000, 40:200] = (150, 135, 60)  # minimap water: cyan hue but dark (V ~150)
    assert route_px(f) < 100
