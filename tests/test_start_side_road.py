"""Start hold: a red spot counts only where a road joins ours ahead on the minimap (opbridge/sideroad.py).

2026-12-26, all 43 start holds of 3 s and more looked at: 31 were tower lamps, billboards, signs and tail lights, 26 of them on a
road without a junction in sight. All 49 stands at a light that was seen turning green show a side road."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from opbridge.loop.gates import GatesMixin
from opbridge.mapscale import SCALE
from opbridge.sideroad import SideRoad
from opbridge.supervisor import RedHold
from opgta6.vision.minimap import MinimapConfig

ROOT = Path(__file__).resolve().parents[1]

GRASS, ROAD, CYAN = (60, 70, 20), (88, 80, 82), (225, 255, 64)  # night colours of the game's minimap


@pytest.fixture
def side():
    return SideRoad(MinimapConfig.load(ROOT / "configs/minimap_gta6.json"), SCALE[0])


def picture(side, roads, route=((0, 0), (44, 0))):
    """A 1920x1080 picture with a minimap; roads: (x0, x1, y0, y1) in real metres, x ahead, y to the left."""
    bgr = np.full((1080, 1920, 3), 30, np.uint8)
    side.map.process(bgr)  # sets up the geometry
    x0, y0, x1, y1 = side.map.roi_px
    roi, s = bgr[y0:y1, x0:x1], (x1 - x0) / side.map.work_wh[0]
    roi[:] = GRASS

    def px(points):
        return np.round(side.map.ego_to_px(np.array(points, float) / side.scale) * s).astype(np.int32)

    for a, b, c, d in roads:
        cv2.fillPoly(roi, [px([(a, c), (b, c), (b, d), (a, d)])], ROAD)
    if route is not None:
        cv2.polylines(roi, [px(route)], False, CYAN, 9)
    return bgr


OWN = (-6, 48, 6, -6)


def test_a_straight_road_has_no_side_road(side):
    b = picture(side, [OWN])
    assert side.widening(b) < 3.0
    assert not side.none_ahead(b)  # one reading is not enough
    assert side.none_ahead(b)


def test_the_other_carriageway_is_no_side_road(side):
    b = picture(side, [OWN, (-6, 48, 28, 12)])
    side.none_ahead(b)
    assert side.none_ahead(b)


@pytest.mark.parametrize("cross", [(20, 32, 45, -45), (30, 42, 45, 0), (14, 22, 0, -45)])
def test_a_crossing_and_a_street_on_one_side(side, cross):
    b = picture(side, [OWN, cross])
    assert side.widening(b) > 15.0
    assert not side.none_ahead(b) and not side.none_ahead(b)


def test_no_road_on_the_minimap_is_unknown(side):
    """Menu, cut-scene, minimap switched off: as before, the red light counts."""
    b = np.full((1080, 1920, 3), (200, 40, 40), np.uint8)
    assert side.widening(b) is None
    assert not side.none_ahead(b) and not side.none_ahead(b)


def test_a_side_road_seen_again_counts_at_once(side):
    free, cross = picture(side, [OWN]), picture(side, [OWN, (20, 32, 45, -45)])
    side.none_ahead(free)
    assert side.none_ahead(free)
    assert not side.none_ahead(cross)
    assert not side.none_ahead(free)


def bridge(**kw):
    return SimpleNamespace(**{"in_junction": False, "no_side_road": False, "red_hold": RedHold(), "red_light_t": 7.0, **kw})


def test_red_counts_unless_there_is_no_junction_at_the_start():
    red = GatesMixin._red_seen_t
    assert red(bridge()) == 7.0
    assert red(bridge(in_junction=True)) < 0
    b = bridge(no_side_road=True)
    assert red(b) < 0
    b.red_hold.update(1.0, 5.0, True, False, 1.0, -1e9, False)  # has driven: every red light counts again
    assert red(b) == 7.0


def test_the_start_hold_ends_and_does_not_come_back():
    b, held = bridge(), []
    for i in range(200):
        t = 0.05 * i
        b.red_light_t = t  # the lamp is lit all the time
        b.no_side_road = t >= 1.0
        held.append(b.red_hold.update(t, 0.0, True, True, 0.0, GatesMixin._red_seen_t(b), False))
    assert held[10] and not any(held[21:])
