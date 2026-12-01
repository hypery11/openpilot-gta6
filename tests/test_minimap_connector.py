"""Joining the GPS route along minimap roads instead of a straight line across grass (opgta6/vision/minimap.py).

Synthetic minimaps with the colors measured in GTA6 (daytime): beige roads, green terrain, cyan route.
"""

import numpy as np

from opgta6.vision.minimap import MinimapConfig, MinimapRoute

W, H = 300, 200
ARROW = (150, 150)
ROAD = (101, 116, 125)  # beige (BGR), H ~20 S ~49
GRASS = (85, 115, 90)  # green, H ~55 S ~66
CYAN = (230, 220, 60)  # route line, H ~87


def cfg() -> MinimapConfig:
    return MinimapConfig(
        roi=(0.0, 0.0, 1.0, 1.0), arrow_xy=(ARROW[0] / W, ARROW[1] / H), heading_up=True, corner_radius_frac=0.0,
        hsv_ranges=[[70, 35, 200, 96, 255, 255]], m_per_px=0.25, ref_height=H, route_width_frac=6 / H,
        max_work_height=H, min_route_len_m=8.0, max_start_gap_m=25.0, connector_min_m=3.0, connector_max_m=60.0,
        method="thin",
    )


def canvas() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = GRASS
    img[:, 135:166] = ROAD  # our road, straight ahead
    return img


def run(img: np.ndarray):
    return MinimapRoute(cfg()).process(img)


def test_route_on_parallel_road_is_joined_along_the_roads():
    img = canvas()
    img[:, 205:236] = ROAD  # parallel road beyond a grass median
    img[70:91, 135:236] = ROAD  # a crossing road 15 m ahead
    img[0:101, 217:224] = CYAN  # the route runs on the parallel road
    res = run(img)
    assert res.found and res.connector_xy is not None
    conn = res.connector_xy
    # first drives forward along our own road (|left| stays within our road), only then turns across
    fwd_part = conn[conn[:, 0] < 12.0]
    assert len(fwd_part) >= 3 and np.abs(fwd_part[:, 1]).max() < 4.0
    assert conn[-1][0] > 12.0 and conn[-1][1] < -10.0  # joins the route ahead, to the right
    # the route that is followed starts with the connector
    assert np.allclose(res.route_xy[0], [0.0, 0.0])


def test_route_across_a_median_with_no_connection_is_withheld():
    img = canvas()
    img[:, 205:236] = ROAD
    img[0:101, 217:224] = CYAN
    res = run(img)
    assert not res.found and res.reason.startswith("route_across_terrain")
    assert res.route_xy is None and res.approach_xy is None


def test_route_starting_ahead_on_our_road_keeps_the_straight_start():
    img = canvas()
    img[0:132, 147:154] = CYAN  # the line fades out just ahead of the arrow
    res = run(img)
    assert res.found and res.connector_xy is None
    assert np.allclose(res.route_xy[0], [0.0, 0.0])


def test_off_road_start_still_heads_straight_for_the_route():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = GRASS  # we are in a field
    img[:, 205:236] = ROAD
    img[0:101, 217:224] = CYAN
    res = run(img)
    assert not (res.reason or "").startswith("route_across_terrain")
    assert res.found or res.approach_xy is not None


# ---------------------------------------------------------------- openpilot's path against the minimap roads
def _straight(x0: float, x1: float, y: float = 0.0) -> np.ndarray:
    xs = np.arange(x0, x1 + 0.01, 0.5)
    return np.stack([xs, np.full_like(xs, y)], axis=1)


def test_ego_to_px_inverts_px_to_ego_with_perspective():
    c = cfg()
    c.persp_horizon_y, c.persp_ratio = -0.48, 1.2
    mm = MinimapRoute(c)
    mm.process(canvas())
    xy = np.array([[3.0, 0.0], [10.0, 2.5], [20.0, -4.0], [25.0, 1.0]])
    back = mm.px_to_ego(mm.ego_to_px(xy))
    assert np.allclose(back, xy, atol=1e-6)


def test_path_on_the_road_is_not_flagged():
    mm = MinimapRoute(cfg())
    mm.process(canvas())
    off, checked, road = mm.path_terrain(_straight(0.0, 30.0))
    assert off is None and checked >= 20.0 and road > 0.9


def test_path_turning_off_the_road_is_flagged_where_it_leaves():
    mm = MinimapRoute(cfg())
    mm.process(canvas())  # our road is 31 px = 7.75 m wide, grass on both sides
    xs = np.arange(0.0, 30.0, 0.5)
    ys = np.where(xs < 8.0, 0.0, (xs - 8.0) * 1.0)  # straight 8 m, then 45 deg to the left
    off, _, _ = mm.path_terrain(np.stack([xs, ys], axis=1))
    # the car's right side (1.5 m) leaves the road when the centre is ~5 m left: x ~ 8 + (3.9 + 1.5) ~ 13 m
    assert off is not None and 10.0 <= off <= 16.0


def test_driving_along_a_narrow_median_is_not_flagged():
    img = canvas()
    img[:, 166:206] = ROAD  # a second carriageway to the right ...
    img[:, 164:168] = GRASS  # ... behind a 1 m grass median right next to our lane
    mm = MinimapRoute(cfg())
    mm.process(img)
    # the path hugs the median: its centre runs on the median strip itself
    off, _, _ = mm.path_terrain(_straight(0.0, 30.0, y=-(165 - ARROW[0]) * 0.25))
    assert off is None
