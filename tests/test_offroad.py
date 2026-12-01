"""Off-road detection from the minimap (opbridge/minimap_dest.py): synthetic minimaps, colors measured in GTA6."""

import cv2
import numpy as np

from opbridge.minimap_dest import ARROW_X, ARROW_Y, OffRoad, road_around_arrow

ROAD_BGR = (101, 116, 125)  # beige road paint, daytime (H ~20, S ~45)
GREEN_BGR = (85, 115, 90)  # terrain fill, daytime (H ~55, S ~65)
CYAN_BGR = (230, 220, 60)  # route line


def minimap(road_w: int | None, route: bool = False) -> np.ndarray:
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[868:1064, 18:346] = GREEN_BGR
    if road_w is not None:  # a straight road under the arrow, along the minimap's up axis
        x = int(ARROW_X)
        img[868:1064, x - road_w // 2:x + road_w // 2] = ROAD_BGR
        if route:
            img[868:int(ARROW_Y), x - 4:x + 4] = CYAN_BGR
    cv2.circle(img, (int(ARROW_X), int(ARROW_Y)), 8, (40, 40, 40), -1)  # the arrow's dark disc
    return img


def test_on_road_vs_terrain():
    road, green = road_around_arrow(minimap(24))
    assert road > 0.3 and green < 0.7
    road, green = road_around_arrow(minimap(None))
    assert road < 0.05 and green > 0.9


def test_route_on_road_counts_as_road():
    road, _ = road_around_arrow(minimap(12, route=True))
    assert road > 0.2


def test_scales_with_frame_size():
    small = cv2.resize(minimap(None), (1280, 720), interpolation=cv2.INTER_AREA)
    road, green = road_around_arrow(small)
    assert road < 0.05 and green > 0.9


def test_offroad_debounce_and_hysteresis():
    o = OffRoad(hold_s=1.0, stale_s=2.0)
    assert not o.update(0.0, (0.0, 0.95))
    assert not o.active(0.5)
    assert o.update(1.1, (0.02, 0.9))  # off the road for > 1 s
    assert o.active(1.2)
    assert not o.update(1.5, (0.15, 0.8))  # between the thresholds: no change
    assert o.active(1.6)
    assert o.update(2.0, (0.6, 0.3))  # clearly on a road again
    assert not o.active(2.1)


def test_offroad_stale_and_hidden_minimap():
    o = OffRoad(hold_s=0.5, stale_s=2.0)
    o.update(0.0, (0.0, 1.0))
    o.update(0.6, (0.0, 1.0))
    assert o.active(0.7)
    assert not o.update(1.0, None)  # minimap hidden (cinematic camera): no new reading
    assert not o.active(3.0)  # old reading = unknown = not off the road


def test_offroad_clears_when_minimap_unreadable():
    o = OffRoad(hold_s=0.5)
    o.update(0.0, (0.0, 1.0))
    o.update(0.6, (0.0, 1.0))
    assert o.active(0.7)
    assert o.update(1.0, (0.0, 0.0))  # dusk: neither road nor terrain reads -> unknown, not off the road
    assert not o.active(1.1)


def test_dusk_palette():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[868:1064, 18:346] = (40, 46, 12)  # dark teal terrain at dusk (H ~84, S ~190, V ~46)
    road, green = road_around_arrow(img)
    assert road < 0.05 and green > 0.9
    x = int(ARROW_X)
    img[868:1064, x - 12:x + 12] = (82, 75, 74)  # dim gray road at dusk (S ~25, V ~82)
    road, _ = road_around_arrow(img)
    assert road > 0.3


def test_pale_grass_is_not_road():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[868:1064, 18:346] = (129, 150, 133)  # pale field green: H 54, S 36, V 150 (passes the "gray" test too)
    road, green = road_around_arrow(img)
    assert green > 0.9 and road < 0.05
