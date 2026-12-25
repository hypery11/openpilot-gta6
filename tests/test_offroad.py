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


def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    b, g, r = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def _night_city(road_hsv, block_hsv) -> np.ndarray:
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[868:1064, 18:346] = _hsv_bgr(*block_hsv)
    x = int(ARROW_X)
    img[868:1064, x - 40:x + 40] = _hsv_bgr(*road_hsv)  # a wide road under the arrow (D157: four lanes, minimap zoomed in)
    cv2.circle(img, (int(ARROW_X), int(ARROW_Y)), 8, (40, 40, 40), -1)
    return img


def test_night_city_road_counts_only_with_the_night_band():
    """2026-12-23 D157: blue-gray night road (H 120, S 42, V 74) read 0.17 road and refused a start in a real lane."""
    img = _night_city((120, 42, 74), (122, 141, 29))
    assert road_around_arrow(img)[0] < 0.1  # default unchanged (OffRoad in the bridge)
    assert road_around_arrow(img, night_blue=True)[0] > 0.9


def test_night_band_leaves_out_blocks_and_water():
    for fill in [(122, 141, 29), (125, 123, 31), (126, 134, 63), (120, 113, 63)]:  # building blocks, water (D157/D106/D123)
        img = np.zeros((1080, 1920, 3), np.uint8)
        img[868:1064, 18:346] = _hsv_bgr(*fill)
        cv2.circle(img, (int(ARROW_X), int(ARROW_Y)), 8, (40, 40, 40), -1)
        assert road_around_arrow(img, night_blue=True)[0] < 0.05, fill


def test_night_city_block_counts_as_terrain_only_with_blocks():
    """2026-12-23 D157: on the sidewalk the arrow stood on block colour (H 120, S 128, V 27); OffRoad knew only green."""
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[868:1064, 18:346] = _hsv_bgr(120, 128, 27)
    cv2.circle(img, (int(ARROW_X), int(ARROW_Y)), 8, (40, 40, 40), -1)
    assert road_around_arrow(img, night_blue=True)[1] < 0.05
    road, terrain = road_around_arrow(img, night_blue=True, blocks=True)
    assert road < 0.05 and terrain > 0.9
    off = OffRoad()
    for k in range(15):
        off.update(k * 0.1, (road, terrain))
    assert off.active(1.4)


def test_night_road_beside_a_block_is_not_off_the_road():
    """A lane at the edge of a block: the night road paint must still read as road (night band), so OffRoad stays quiet."""
    img = _night_city((120, 42, 74), (122, 141, 29))
    road, terrain = road_around_arrow(img, night_blue=True, blocks=True)
    assert road > 0.9 and terrain < 0.1
    img[868:1064, int(ARROW_X):346] = _hsv_bgr(122, 141, 29)  # block from the arrow's middle to the right: half and half
    road, terrain = road_around_arrow(img, night_blue=True, blocks=True)
    off = OffRoad()
    for k in range(15):
        off.update(k * 0.1, (road, terrain))
    assert road > 0.3 and not off.active(1.4)


def test_night_water_is_not_a_block():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[868:1064, 18:346] = _hsv_bgr(126, 134, 63)  # D123: water beside a bridge at night
    cv2.circle(img, (int(ARROW_X), int(ARROW_Y)), 8, (40, 40, 40), -1)
    assert road_around_arrow(img, night_blue=True, blocks=True)[1] < 0.05
