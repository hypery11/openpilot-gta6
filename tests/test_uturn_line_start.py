"""The GPS line turns back on the minimap: it is read from its start, also when the way back passes closer to the car."""
import cv2
import numpy as np

from opgta6.vision.minimap import MinimapConfig, MinimapRoute


def _line(points, from_start=True):
    """GPS line through points (metres: ahead, to the left) on an empty minimap."""
    m = MinimapRoute(MinimapConfig.load("configs/minimap_gta6.json"))
    m.cfg.trace_from_start = from_start
    img = np.full((1080, 1920, 3), (84, 72, 70), np.uint8)
    m.process(img)
    x0, y0, _, _ = m.roi_px
    px = m.ego_to_px(np.asarray(points, float)) / m.scale + (x0, y0)
    cv2.polylines(img, [np.round(px).astype(np.int32)], False, (230, 222, 77), 15)
    return m.process(img)


# D13: the car is on the wrong carriageway, the line starts ahead on the right, turns back and passes on the left
UTURN = [(8.0, -7.0), (22.0, -7.0), (25.0, -4.5), (25.0, -0.5), (22.0, 2.0), (-12.0, 2.0)]


def test_uturn_is_read_from_the_start():
    r = _line(UTURN)
    assert r.found
    assert r.route_xy[len(r.route_xy) // 4][1] < -4.0  # first to the right, to the start of the line
    assert r.route_xy[-1][1] > 0.5 and r.route_xy[-1][0] < 6.0  # and at the end back past the car


def test_before_it_ran_backwards():
    r = _line(UTURN, from_start=False)
    assert r.found and r.route_xy[:, 1].max() > 0.5
    assert r.route_xy[-1][1] < -4.0  # ended where the route starts


def test_ordinary_lines_are_not_changed():
    # The game does not draw the line behind the car, so "one end inside, one at the border" is a start, not a destination
    for pts in ([(3.0, 0.5), (60.0, 0.5)], [(3.0, 0.5), (20.0, 0.5), (20.0, 60.0)], [(3.0, 0.0), (18.0, 0.0), (18.0, -10.0)],  # destination on the map
                [(3.0, -4.0), (60.0, -4.0)]):
        a, b = _line(pts), _line(pts, from_start=False)
        assert a.found and b.found and len(a.route_xy) == len(b.route_xy) and np.allclose(a.route_xy, b.route_xy)
