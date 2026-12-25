"""Minimap route: synthetic HUD (pink route, known geometry) -> heading error, turn ahead, behaviour when no route is found, config save/load."""

import os
import math
import time

import cv2
import numpy as np
import pytest

from opgta6.vision.minimap import (
    COLOR_PRESETS,
    MinimapConfig,
    MinimapRoute,
    demo_route,
    render_demo_frame,
)

SIZES = [(1280, 720), (1920, 1080)]


def _arc(R: float, length: float, sign: float = 1.0) -> np.ndarray:
    t = np.linspace(0.0, length / R, 200)
    return np.stack([R * np.sin(t), sign * R * (1 - np.cos(t))], axis=1)


@pytest.mark.parametrize("wh", SIZES)
def test_straight(wh):
    mr = MinimapRoute()
    r = mr.process(render_demo_frame(demo_route("straight"), *wh))
    assert r.found, r.reason
    assert abs(math.degrees(r.heading_err_rad)) < 1.0
    assert abs(math.degrees(r.heading_err_far_rad)) < 1.0
    assert r.turn_ahead == 0 and r.turn_distance_m is None
    assert r.route_len_m > 120
    assert r.confidence > 0.4
    # route polyline: ego coordinates, starting at the ego car, going forward
    p = r.route_xy
    assert np.allclose(p[0], 0.0) and p[-1, 0] > 120 and np.all(np.abs(p[:, 1]) < 1.5)
    assert r.mask is not None and r.mask.dtype == np.uint8 and r.mask.max() == 255


@pytest.mark.parametrize("wh", SIZES)
def test_left_curve(wh):
    R = 120.0
    r = MinimapRoute().process(render_demo_frame(_arc(R, 190.0), *wh))
    assert r.found, r.reason
    cfg = MinimapConfig()
    # bearing at arc length s on a circular arc = s / (2R)
    assert math.degrees(r.heading_err_rad) == pytest.approx(math.degrees(cfg.near_m / (2 * R)), abs=1.5)
    assert math.degrees(r.heading_err_far_rad) == pytest.approx(math.degrees(cfg.far_m / (2 * R)), abs=1.5)
    assert r.heading_err_far_rad > r.heading_err_rad > 0  # left bend: left positive, larger farther out
    assert r.turn_ahead == 0  # a gentle 120 m radius bend is not an "intersection turn"
    assert 0.5 / R < r.curvature_ahead < 2.0 / R


@pytest.mark.parametrize("wh", SIZES)
def test_right_turn_ahead(wh):
    # 60 m straight then a 90° right turn of radius 12 m: turn midpoint at 60 + 12·π/4 ≈ 69.4 m
    r = MinimapRoute().process(render_demo_frame(demo_route("right_turn"), *wh))
    assert r.found, r.reason
    assert abs(math.degrees(r.heading_err_rad)) < 1.5  # still straight close in
    assert r.turn_ahead == -1
    assert r.turn_distance_m == pytest.approx(60 + 12 * math.pi / 4, abs=8.0)
    assert math.degrees(r.turn_angle_rad) == pytest.approx(-90.0, abs=15.0)
    assert r.turn_radius_m is not None and r.turn_radius_m < 25.0
    assert r.heading_err_far_rad < -math.radians(5)  # the far lookahead point is already on the right, past the turn
    assert r.curvature_ahead is not None and r.curvature_ahead < 0


def test_left_turn_ahead():
    r = MinimapRoute().process(render_demo_frame(demo_route("left_turn")))
    assert r.found and r.turn_ahead == 1
    assert math.degrees(r.turn_angle_rad) == pytest.approx(90.0, abs=15.0)


def test_missing_route():
    r = MinimapRoute().process(render_demo_frame(None))
    assert not r.found and r.reason == "no_route_pixels"
    assert r.heading_err_rad is None and r.route_xy is None and r.confidence == 0.0


def test_hud_faded_out_with_pink_world():
    """HUD faded out: the minimap is gone and the world happens to contain something pink (neon sign, pink car) -> must not be taken as the route."""
    img = render_demo_frame(None, draw_hud=False)
    cfg = MinimapConfig()
    x0, y0 = int(cfg.roi[0] * 1280), int(cfg.roi[1] * 720)
    cv2.rectangle(img, (x0 + 80, y0 + 60), (x0 + 130, y0 + 110), (200, 64, 255), -1)  # pink block
    cv2.circle(img, (x0 + 40, y0 + 30), 12, (190, 70, 250), -1)
    r = MinimapRoute().process(img)
    assert not r.found


def test_partially_faded_route_lowers_or_rejects():
    r = MinimapRoute().process(render_demo_frame(demo_route("straight"), route_alpha=0.15))
    assert (not r.found) or r.confidence < 0.6


def test_icon_breaks_route_still_followed():
    """Route cut by an icon (white dot): nearby components must be merged and the turn still detected."""
    cfg = MinimapConfig()
    img = render_demo_frame(demo_route("right_turn"), cfg=cfg)
    x0, y0 = round(cfg.roi[0] * 1280), round(cfg.roi[1] * 720)
    rw, rh = round(cfg.roi[2] * 1280) - x0, round(cfg.roi[3] * 720) - y0
    ax, ay = x0 + cfg.arrow_xy[0] * rw, y0 + cfg.arrow_xy[1] * rh
    mpp = cfg.m_per_px
    cv2.circle(img, (int(ax), int(ay - 35 / mpp)), 5, (240, 240, 240), -1)
    r = MinimapRoute(cfg).process(img)
    assert r.found, r.reason
    assert r.route_len_m > 120 and r.turn_ahead == -1


def test_route_behind_arrow_ignored():
    """Route passes from behind the ego car through the arrow and continues ahead: the forward part must be chosen."""
    x = np.linspace(-60.0, 150.0, 120)
    r = MinimapRoute().process(render_demo_frame(np.stack([x, np.zeros_like(x)], axis=1)))
    assert r.found
    assert r.route_xy[-1, 0] > 100 and abs(math.degrees(r.heading_err_rad)) < 1.5


def test_pink_blip_far_from_route_ignored():
    cfg = MinimapConfig()
    img = render_demo_frame(demo_route("straight"), cfg=cfg)
    x0, y0 = round(cfg.roi[0] * 1280), round(cfg.roi[1] * 720)
    cv2.circle(img, (x0 + 30, y0 + 40), 6, (200, 64, 255), -1)  # distant pink icon
    r = MinimapRoute(cfg).process(img)
    assert r.found and abs(math.degrees(r.heading_err_rad)) < 1.0


def test_offset_route_bearing_sign():
    """Route starts at the ego car, shifts 8 m left between 20-40 m, then runs parallel -> positive (left) bearing, far route direction about 0."""
    x = np.linspace(0.0, 200.0, 201)
    y = np.interp(x, [0.0, 20.0, 40.0, 200.0], [0.0, 0.0, 8.0, 8.0])
    r = MinimapRoute().process(render_demo_frame(np.stack([x, y], axis=1)))
    assert r.found
    assert r.heading_err_rad > math.radians(3) and r.heading_err_far_rad > math.radians(3)
    tail = r.route_xy[r.route_xy[:, 0] > 60]
    d = tail[-1] - tail[0]
    assert abs(math.degrees(math.atan2(d[1], d[0]))) < 2.0
    assert r.turn_ahead == 0


@pytest.mark.parametrize("psi_deg", [0.0, 35.0, -120.0])
def test_north_up_mode_uses_arrow_direction(psi_deg):
    """North-up minimap: the white arrow's direction gives the car heading; the result must match the heading-up case."""
    cfg = MinimapConfig(heading_up=False)
    img = render_demo_frame(demo_route("right_turn"), cfg=cfg, heading_map_rad=math.radians(psi_deg))
    r = MinimapRoute(cfg).process(img)
    assert r.found, r.reason
    assert abs(math.degrees(r.heading_err_rad)) < 3.0
    assert r.turn_ahead == -1
    assert r.turn_distance_m == pytest.approx(69.4, abs=10.0)


def test_arrow_check_rejects_missing_hud():
    cfg = MinimapConfig(arrow_check=True)
    mr = MinimapRoute(cfg)
    assert mr.process(render_demo_frame(demo_route("straight"), cfg=cfg)).found
    r = mr.process(render_demo_frame(demo_route("straight"), cfg=cfg, draw_arrow=False))
    assert not r.found and r.reason.startswith("arrow_not_found")


def test_presets_and_config_roundtrip(tmp_path):
    assert set(COLOR_PRESETS) >= {"gta6_pink", "gtav_purple", "gtav_yellow"}
    cfg = MinimapConfig(color_preset="gtav_purple")
    assert cfg.hsv_ranges == COLOR_PRESETS["gtav_purple"]
    cfg.apply_preset("gtav_yellow")
    assert cfg.color_preset == "gtav_yellow"
    with pytest.raises(KeyError):
        cfg.apply_preset("nope")
    cfg.roi = (0.02, 0.7, 0.2, 0.98)
    cfg.hsv_ranges = [[170, 80, 90, 5, 255, 255], [10, 50, 60, 20, 255, 255]]  # hue range wrapping past 0
    cfg.heading_up = False
    for name in ("mm.json", "mm.toml"):
        p = cfg.save(tmp_path / name)
        back = MinimapConfig.load(p)
        assert back == cfg, name


def test_hue_wraparound_mask():
    hsv = np.array([[[175, 200, 200], [3, 200, 200], [90, 200, 200]]], np.uint8)
    m = MinimapRoute.hsv_mask(hsv, [[170, 80, 90, 5, 255, 255]])
    assert m.tolist() == [[255, 255, 0]]


def test_gtav_purple_preset_detects_purple_route():
    cfg = MinimapConfig(color_preset="gtav_purple")
    img = render_demo_frame(demo_route("left_turn"), cfg=cfg, route_bgr=(242, 76, 164))  # RGB(164, 76, 242)
    r = MinimapRoute(cfg).process(img)
    assert r.found and r.turn_ahead == 1
    # the pink default does not see a purple route
    assert not MinimapRoute(MinimapConfig()).process(img).found


def test_draw_and_timing():
    mr = MinimapRoute()
    img = render_demo_frame(demo_route("right_turn"))
    r = mr.process(img)
    out = mr.draw(img.copy(), r)
    assert out.shape == img.shape and not np.array_equal(out, img)
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        mr.process(img)
        ts.append(time.perf_counter() - t0)
    # measured about 1.5-2.5 ms (M4 Pro); this only catches obvious regressions. GitHub's shared machines are up to 5 times slower (10.9 ms once)
    assert np.median(ts) < (0.030 if os.environ.get("CI") else 0.010)


def test_plan_fields():
    r = MinimapRoute().process(render_demo_frame(demo_route("right_turn")))
    f = r.plan_fields()
    assert f["heading_err_rad"] == r.heading_err_rad and f["path_xy"] is r.route_xy
    assert f["debug"]["mm_turn_ahead"] == -1
    assert MinimapRoute().process(render_demo_frame(None)).plan_fields() == {}


# ---------------------------------------------------------------- tuning tool (no window)
def _load_tuner_module():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "tools" / "minimap_tune.py"
    spec = importlib.util.spec_from_file_location("minimap_tune", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tuner_hsv_from_samples_wraps_hue():
    mt = _load_tuner_module()
    rng = np.random.default_rng(0)
    h = np.concatenate([rng.integers(172, 180, 50), rng.integers(0, 6, 50)])
    s = np.stack([h, rng.integers(150, 250, 100), rng.integers(160, 255, 100)], axis=1)
    lo_h, s_lo, v_lo, hi_h, s_hi, v_hi = mt.hsv_range_from_samples(s)
    assert lo_h > hi_h and lo_h >= 160 and hi_h <= 15  # wraps past 0
    assert s_lo < 150 and v_lo < 160 and s_hi == v_hi == 255
    lo_h, _, _, hi_h, _, _ = mt.hsv_range_from_samples(np.array([[159, 190, 250]] * 10))
    assert lo_h <= 159 <= hi_h and hi_h - lo_h < 15


def test_tuner_roi_arrow_and_sampling(tmp_path):
    mt = _load_tuner_module()
    cfg_path = tmp_path / "minimap.toml"
    tuner = mt.Tuner(MinimapConfig(color_preset="gtav_yellow"), cfg_path)
    img = render_demo_frame(demo_route("left_turn"))
    tuner.set_frame(img)
    assert not tuner.process().found  # wrong color
    d = MinimapConfig()
    x0, y0, x1, y1 = d.roi[0] * 1280, d.roi[1] * 720, d.roi[2] * 1280, d.roi[3] * 720
    # first draw a wrong ROI, then the correct one
    tuner.on_key(ord("r"))
    tuner.on_mouse(mt.MAIN, cv2.EVENT_LBUTTONDOWN, 300, 300)
    tuner.on_mouse(mt.MAIN, cv2.EVENT_LBUTTONUP, 500, 500)
    assert tuner.cfg.roi[0] == pytest.approx(300 / 1280, abs=1e-3)
    tuner.on_mouse(mt.MAIN, cv2.EVENT_LBUTTONDOWN, int(x0), int(y0))
    tuner.on_mouse(mt.MAIN, cv2.EVENT_LBUTTONUP, int(x1), int(y1))
    # click the arrow
    tuner.on_key(ord("a"))
    ax, ay = x0 + 0.5 * (x1 - x0), y0 + 0.62 * (y1 - y0)
    tuner.on_mouse(mt.MAIN, cv2.EVENT_LBUTTONDOWN, int(round(ax)), int(round(ay)))
    assert tuner.cfg.arrow_xy == pytest.approx((0.5, 0.62), abs=0.01)
    # pick the color on the route (can also click in the zoom window)
    tuner.on_key(ord("c"))
    tuner.render()
    z, zx0, zy0 = tuner.zoom_geom
    tuner.on_mouse(mt.ZOOM, cv2.EVENT_LBUTTONDOWN, int((ax - zx0) * z), int((ay - 30 / 1.5 - zy0) * z))
    tuner.on_mouse(mt.MAIN, cv2.EVENT_LBUTTONDOWN, int(ax), int(ay - 40 / 1.5))
    r = tuner.process()
    assert r.found and r.turn_ahead == 1
    tuner.on_key(ord("s"))
    back = MinimapConfig.load(cfg_path)
    assert back.hsv_ranges == tuner.cfg.hsv_ranges and back.roi == tuner.cfg.roi
    main, zoom = tuner.render()
    assert main.shape == img.shape and zoom.ndim == 3
    assert tuner.on_key(ord("q")) is False
