"""Clip selection in tools/make_clip.py and the geometry of opbridge/hud.draw (no recording or game footage needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_clip  # noqa: E402
from opbridge import hud  # noqa: E402

GEO = {"chase": {"hfov": 70.0, "h": 3.1, "x": -9.6}, "vcam": {"x": 1.0, "h": 1.5}, "r2c": 1.65, "pitch": 6.5}


def _rec(active: np.ndarray, v: float = 12.0) -> make_clip.Recording:
    ids = np.arange(len(active), dtype=np.int64) + 1
    tel = {int(f): {"frame": int(f), "active": bool(a), "v_ego": v, "md_curv": 0.004, "rec": "", "alert": "",
                    "aeb": None, "lead": None} for f, a in zip(ids, active)}
    return make_clip.Recording(Path("."), ids, tel, None, "gta-vcam")


def test_find_segments_only_returns_fully_engaged_windows():
    act = np.zeros(1200, bool)
    act[300:700] = True  # 20 s engaged
    segs = make_clip.find_segments(_rec(act), dur=15.0)
    assert segs, "a 20 s engaged stretch holds a 15 s window"
    for s in segs:
        i0 = int(round(s.start * make_clip.FPS))
        assert act[i0:i0 + 300].all()


def test_find_segments_skips_recovery_and_short_runs():
    act = np.zeros(1200, bool)
    act[100:350] = True  # 12.5 s: short of 15 s
    rec = _rec(act)
    assert make_clip.find_segments(rec, dur=15.0) == []
    act2 = np.ones(1200, bool)
    rec2 = _rec(act2)
    for f in range(200, 1100, 250):  # a recovery every 12.5 s: no complete 15 s window
        rec2.tel[f]["rec"] = "reverse"
    assert make_clip.find_segments(rec2, dur=15.0) == []


def test_longest_run_measures_distance():
    act = np.zeros(2000, bool)
    act[100:400] = True
    act[500:1700] = True  # 60 s
    s0, length, dist = make_clip.longest_run(_rec(act, v=10.0))
    assert abs(s0 - 25.0) < 1e-6 and abs(length - 60.0) < 1e-6 and abs(dist - 600.0) < 1.0


def _yellow_x(img: np.ndarray) -> float:
    b, g, r = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    m = (r > 200) & (g > 180) & (b < 80)  # hud.YELLOW = (0, 220, 255) BGR
    ys, xs = np.nonzero(m)
    assert len(xs), "lead marker not drawn"
    return float(xs.mean())


def test_lead_marker_side_follows_openpilot_yrel_left_positive():
    # radard's yRel is left-positive (= −model y): a lead with yRel > 0 must be drawn on the left half of the image
    for y_rel, left in ((3.0, True), (-3.0, False)):
        img = np.zeros((720, 1280, 3), np.uint8)
        hud.draw(img, {**GEO, "state": "engaged", "lead": [30.0, y_rel]}, debug=False)
        x = _yellow_x(img[100:])  # the "lead 30 m" in the top status bar isn't yellow, but skip it to avoid a false hit
        assert (x < 640) == left, (y_rel, x)


def test_path_is_drawn_on_the_road_not_at_camera_height():
    # modelV2.position has z ≈ 0 (camera height); drawing must add the camera's height above ground so the path lands on the road below the horizon
    img = np.zeros((720, 1280, 3), np.uint8)
    xs = np.linspace(0, 40, 17)
    pkt = {**GEO, "state": "engaged", "path": [xs.tolist(), [0.0] * 17, [0.0] * 17]}
    hud.draw(img, pkt, debug=False)
    g = (img[..., 1] > 30) & (img[..., 0] < img[..., 1])
    rows = np.nonzero(g[120:].any(axis=1))[0] + 120
    x0 = xs[xs > GEO["r2c"]][0]  # first drawn point (ahead of the car)
    road = hud.project(np.array([[x0, 0.0, GEO["vcam"]["h"]]]), pkt, 1280, 720)[0][1]
    floating = hud.project(np.array([[x0, 0.0, 0.0]]), pkt, 1280, 720)[0][1]
    assert abs(rows.max() - road) <= 3, (rows.max(), road)
    assert road - floating > 40  # the two differ a lot: without the height it would float in mid-air
