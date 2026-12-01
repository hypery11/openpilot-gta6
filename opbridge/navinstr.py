#!/usr/bin/env python3
"""GTA6 navigation turn instruction (the dark box above the minimap: "左轉/右轉" (turn left/right) + "87 公尺" (87 m) + an
arrow in the cyan square on its right) → direction and distance.

  read_turn(bgr) → TurnInstr(side="left"|"right"|"other", dist_m=87.0) or None (no instruction box)

- Instruction box present: the cyan square (x 270–334, y 812–876 on 1920x1080) is filled → yes.
- Direction: shape of the black arrow in the square. In "↰" (left turn) the arrowhead is top left and the stem bottom
  right; "↱" (right turn) is the reverse → horizontal centroid of the black pixels in the top half − that of the bottom
  half: negative = left, positive = right, about equal = other (straight, U-turn…).
- Distance: the digits of the second white text line (y 847–868) go to tesseract (as in routeodo); "公尺" (meters) is an
  integer, "公里" (km) has a decimal.
The Chinese characters are not read (the arrow is enough for direction), so no Chinese OCR is needed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

ICON_BOX = (270, 812, 334, 876)
DIST_BOX = (40, 845, 262, 871)
TITLE_BOX = (36, 819, 268, 846)  # first line ("左轉" turn left, "右轉" turn right, "靠左行駛" keep left…)
# First-line white text width: 2 glyphs (左轉/右轉) 49 px; 3 glyphs (左迴轉 U-turn) 75 px; 4 glyphs (靠左行駛) 101 px
TURN_TITLE_MAX_PX = 62
KEEP_TITLE_MIN_PX = 88


@dataclass(frozen=True)
class TurnInstr:
    side: str  # "left" / "right" / "other"
    dist_m: float | None
    # "turn" (左轉/右轉 turn left/right, 2 glyphs), "other" (3 glyphs, e.g. 左迴轉 U-turn),
    # "keep" (靠左/靠右行駛 keep left/right, 4 glyphs)
    kind: str = "turn"


def _icon_side(icon_bgr: np.ndarray) -> str | None:
    import cv2

    hsv = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (80, 60, 170), (100, 255, 255))
    if cyan.mean() / 255.0 < 0.55:  # square is not cyan → no instruction box
        return None
    g = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2GRAY)
    dark = g < 90
    h, w = dark.shape
    ys, xs = np.nonzero(dark)
    if len(xs) < 40:
        return "other"
    top, bot = ys < h * 0.45, ys > h * 0.55
    if top.sum() < 10 or bot.sum() < 10:
        return "other"
    d = (xs[top].mean() - xs[bot].mean()) / w
    if d < -0.08:
        return "left"
    if d > 0.08:
        return "right"
    return "other"


def _read_dist(bgr: np.ndarray) -> float | None:
    import cv2

    from opbridge.routeodo import ocr_digits

    x0, y0, x1, y1 = DIST_BOX
    g = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    out = ocr_digits(g, thr=200, patterns=(r"\d+\.\d", r"\d{1,4}"))
    if out is None:
        return None
    if re.fullmatch(r"\d+\.\d+", out):
        return float(out) * 1000.0
    if re.fullmatch(r"\d{1,4}", out):
        return float(out)
    return None


def read_turn(bgr: np.ndarray) -> TurnInstr | None:
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = ICON_BOX
    side = _icon_side(bgr[y0:y1, x0:x1])
    if side is None:
        return None
    tx0, ty0, tx1, ty1 = TITLE_BOX
    cols = (cv2.cvtColor(bgr[ty0:ty1, tx0:tx1], cv2.COLOR_BGR2GRAY) >= 200).sum(axis=0)
    xs = np.where(cols > 0)[0]
    width = int(xs[-1] - xs[0]) if len(xs) else 0
    kind = "turn" if width <= TURN_TITLE_MAX_PX else "keep" if width >= KEEP_TITLE_MIN_PX else "other"  # other: U-turn etc.
    return TurnInstr(side, _read_dist(bgr), kind)


# rotation center of the player arrow on the minimap (1920x1080; = roi + arrow_xy in configs/minimap_gta6.json)
ARROW_C = (182.4, 1014.5)


def arrow_heading(bgr: np.ndarray, center: tuple[float, float] = ARROW_C) -> float | None:
    """Direction of the minimap player arrow (degrees, right positive) = heading of the car relative to the camera.

    GTA6's minimap rotates with the camera, not with the car (measured 2026-11-20 by turning the camera in place: the map
    turned with it and the arrow pointed where the car really faces). In turns the camera lags the car, so "straight up" on
    the minimap is not the car's heading → a route computed from the minimap must be rotated back into the car frame, by
    exactly this angle.
    The arrow is about 10 px and its colors invert with the minimap theme: at night a white "➤" in a dark circle, by day
    a dark "➤" in a white circle (measured by day 2026-11-20: looking only for white pixels took in the whole white
    disc, the symmetry axis went wrong and it read 129°). Method: the median inside the circle (radius 6 px, avoiding
    the rim) is the background; the minority of pixels opposite to the background is the arrow → find the
    mirror-symmetry axis through the centroid → the third moment
    along the axis (longer on the tip side) gives the direction."""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    cx, cy = center
    x0, y0 = int(round(cx)) - 12, int(round(cy)) - 12
    g = cv2.cvtColor(bgr[y0:y0 + 25, x0:x0 + 25], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return _arrow_from_gray(g, cx - x0, cy - y0)


def arrow_heading_luma(y_plane: np.ndarray, center: tuple[float, float] = ARROW_C) -> float | None:
    """Same as arrow_heading, but reads the NV12 Y (luma) plane directly: no full-frame BGR conversion (about 3 ms) →
    can run every other frame (for the virtual camera's yaw compensation). Y is video range (16–235) → mapped back to
    0–255 gray first so the thresholds match the BGR version."""
    import cv2

    h, w = y_plane.shape[:2]
    cx, cy = center
    if (w, h) != (1920, 1080):
        sx, sy = w / 1920.0, h / 1080.0
        x0s, y0s = int(round((cx - 12) * sx)), int(round((cy - 12) * sy))
        crop = cv2.resize(y_plane[y0s:y0s + int(round(25 * sy)), x0s:x0s + int(round(25 * sx))], (25, 25),
                          interpolation=cv2.INTER_AREA)
    else:
        x0s, y0s = int(round(cx)) - 12, int(round(cy)) - 12
        crop = y_plane[y0s:y0s + 25, x0s:x0s + 25]
    g = np.clip((crop.astype(np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)
    x0, y0 = int(round(cx)) - 12, int(round(cy)) - 12
    return _arrow_from_gray(g, cx - x0, cy - y0)


def _arrow_from_gray(g: np.ndarray, c0x_px: float, c0y_px: float) -> float | None:
    """25×25 grayscale (arrow center at (c0x_px, c0y_px)) → arrow angle (degrees, right positive); not an arrow → None."""
    import cv2

    up = 4
    g = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c0x, c0y = c0x_px * up, c0y_px * up
    disk = np.hypot(xx - c0x, yy - c0y) <= 6.0 * up
    base = float(np.median(g[disk]))
    # Arrow = the class differing from the background by 50+ and opposite to it; bright background → dark arrow
    wgt = (np.clip(base - g - 50.0, 0.0, None) if base > 150.0 else np.clip(g - base - 50.0, 0.0, None)) * disk
    tot = float(wgt.sum())
    frac = float(np.count_nonzero(wgt > 0)) / float(np.count_nonzero(disk))
    if tot < 25.0 * 40.0 * up * up or not 0.12 <= frac <= 0.6:  # no arrow, or the whole patch was taken in (not an arrow)
        return None
    mx, my = float((wgt * xx).sum() / tot), float((wgt * yy).sum() / tot)
    if math.hypot(mx - c0x, my - c0y) > 3.0 * up:
        return None
    best, best_s = None, -1.0
    sq = float((wgt * wgt).sum())
    for deg in range(0, 180, 2):
        a = math.radians(deg)
        ux, uy = math.sin(a), -math.cos(a)  # axis direction (deg = 0: up)
        # Mirror across the line through the centroid with direction u: p' = 2·((p−m)·u)u − (p−m) + m
        m = np.array([[2 * ux * ux - 1, 2 * ux * uy, 0.0], [2 * ux * uy, 2 * uy * uy - 1, 0.0]], np.float32)
        m[0, 2] = mx - (m[0, 0] * mx + m[0, 1] * my)
        m[1, 2] = my - (m[1, 0] * mx + m[1, 1] * my)
        r = cv2.warpAffine(wgt, m, (w, h), flags=cv2.INTER_LINEAR)
        sc = float((wgt * r).sum()) / max(sq, 1e-6)
        if sc > best_s:
            best, best_s = deg, sc
    # 2° grid → parabolic interpolation to sub-degree
    def score(deg: float) -> float:
        a = math.radians(deg)
        ux, uy = math.sin(a), -math.cos(a)
        m = np.array([[2 * ux * ux - 1, 2 * ux * uy, 0.0], [2 * ux * uy, 2 * uy * uy - 1, 0.0]], np.float32)
        m[0, 2] = mx - (m[0, 0] * mx + m[0, 1] * my)
        m[1, 2] = my - (m[1, 0] * mx + m[1, 1] * my)
        return float((wgt * cv2.warpAffine(wgt, m, (w, h), flags=cv2.INTER_LINEAR)).sum()) / max(sq, 1e-6)
    s0, sm, sp = best_s, score(best - 2), score(best + 2)
    den = sm - 2 * s0 + sp
    deg = best + (0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (sm - sp) / den, -1, 1)) * 2.0)
    if best_s < 0.6:  # not symmetric: not an arrow (covered by another icon, etc.)
        return None
    a = math.radians(deg)
    ux, uy = math.sin(a), -math.cos(a)
    proj = (xx - mx) * ux + (yy - my) * uy
    skew = float((wgt * proj ** 3).sum())
    if skew < 0:  # tip is on the other side
        deg += 180.0
    return float((deg + 180.0) % 360.0 - 180.0)


def rotate_route(route_xy: np.ndarray, heading_deg: float) -> np.ndarray:
    """Minimap route (camera frame, x forward, y left) → car-heading frame. heading_deg = arrow_heading() (car heading right
    of the camera = positive): car heading right by δ → a point straight ahead of the camera appears δ to the left from the
    car → rotate the whole route left (counterclockwise) by δ."""
    a = math.radians(heading_deg)
    c, s_ = math.cos(a), math.sin(a)
    p = np.asarray(route_xy, float)
    return np.stack([p[:, 0] * c - p[:, 1] * s_, p[:, 0] * s_ + p[:, 1] * c], axis=1)


def route_cues(frame: np.ndarray, cfg) -> dict | None:
    """Route line on the minimap (rotating with the car heading) nearest the arrow: dir = direction of the route itself,
    to = bearing toward the nearest point (degrees, right positive, relative to the car heading), off = nearest distance /
    minimap height. Not found → None."""
    import math

    import cv2

    from opgta6.vision.minimap import MinimapRoute

    h, w = frame.shape[:2]
    x0, y0, x1, y1 = (int(round(cfg.roi[0] * w)), int(round(cfg.roi[1] * h)), int(round(cfg.roi[2] * w)),
                      int(round(cfg.roi[3] * h)))
    roi = frame[y0:y1, x0:x1]
    mask = MinimapRoute.hsv_mask(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), cfg.hsv_ranges)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ax, ay = cfg.arrow_xy[0] * (x1 - x0), cfg.arrow_xy[1] * (y1 - y0)
    best, bd = None, 1e9
    for k in range(1, n):
        if st[k][4] < 50:
            continue
        ys, xs = np.nonzero(lab == k)
        d = float(np.min(np.hypot(xs - ax, ys - ay)))
        if d < bd:
            best, bd = (xs, ys), d
    if best is None:
        return None
    xs, ys = best
    dist = np.hypot(xs - ax, ys - ay)
    i = int(np.argmin(dist))
    to = math.degrees(math.atan2(xs[i] - ax, -(ys[i] - ay))) if dist[i] > 2 else 0.0
    direction = None
    if dist.max() - dist.min() >= 15:
        near, far = dist <= np.percentile(dist, 15), dist >= np.percentile(dist, 85)
        direction = math.degrees(math.atan2(xs[far].mean() - xs[near].mean(), -(ys[far].mean() - ys[near].mean())))
    return {"dir": None if direction is None else round(direction, 1), "to": round(to, 1),
            "off": round(float(dist[i]) / max(1, (y1 - y0)), 3)}
