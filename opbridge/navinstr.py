#!/usr/bin/env python3
"""GTA6 navigation turn instruction (the dark box above the minimap: "左轉/右轉" (turn left/right) + "87 公尺" (87 m) + an
arrow in the cyan square on its right) → direction and distance.

  read_turn(bgr) → TurnInstr(side="left"|"right"|"other", dist_m=87.0) or None (no instruction box)

- Instruction box present: the cyan square (x 270–334, y 812–876 on 1920x1080) is filled → yes.
- Direction: shape of the black arrow in the square. In "↰" (left turn) the arrowhead is top left and the stem bottom
  right; "↱" (right turn) is the reverse → horizontal centroid of the black pixels in the top half − that of the bottom
  half: negative = left, positive = right, about equal = other (straight, U-turn…).
- Distance: the digits of the second white text line (y 847–868), read as in routeodo; "公尺" (meters) is an integer, "公里"
  (km, has a decimal) counts as unreadable. The length of the line must fit the number (number_fits).
The Chinese characters are not read (the arrow is enough for direction), so no Chinese OCR is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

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
    # Only the inner part of the box: an icon at the edge of the minimap reaches into its lower edge, and the black outline
    # counted as arrow (2026-12-20, D66: "turn left" read as "other" for 36 s, the turn was never prepared)
    dark[:int(0.08 * h)] = dark[int(0.82 * h):] = False
    dark[:, :int(0.1 * w)] = dark[:, int(0.9 * w):] = False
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


# The line starts at a fixed x and ends with "公尺", so where it ends says how wide the number is: LINE_END + the widths of its
# digits, within 2 px in 2093 crops of 107 recordings. A number that lost a faint digit ends at least 8 px too early
LINE_END = 64.5
DIGIT_PX, ONE_PX = 14.3, 8.5
LINE_TOL_PX = 5.0


def number_fits(gray: np.ndarray, number: str) -> bool:
    """Whether the line of text in DIST_BOX is as long as "<number> 公尺" is. 2026-12-30, D406: "133" and "123" in a blurred picture
    read as 13 and 12 with nothing read before; route following began the turn 110 m early, on a bridge."""
    xs = np.nonzero((gray >= 180).any(axis=0))[0]
    want = LINE_END + sum(ONE_PX if c == "1" else DIGIT_PX for c in number if c != ".")
    return len(xs) > 0 and abs(float(xs[-1]) - want) <= LINE_TOL_PX


def _read_dist(bgr: np.ndarray) -> float | None:
    import cv2

    from opbridge.routeodo import ocr_digits

    x0, y0, x1, y1 = DIST_BOX
    g = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    out = ocr_digits(g, thr=200, patterns=(r"\d+\.\d", r"\d{1,4}"), fits=lambda s: number_fits(g, s))
    if out is None:
        return None
    # Kilometres count as unreadable: nothing looks that far ahead, and in 107 recordings the box showed none (the two readings of
    # 11.2 and 1.2 km were 113 and 102 m)
    return float(out) if "." not in out else None


class DistCheck:
    """A distance reading that falls faster than any car drives is held back until two more readings confirm it.

    A held-back reading comes out as unreadable (dist_m None): TurnAssist treats that as "not seen" for at most lost_s. A true
    sudden fall (route recalculated to a nearer turn) is taken two readings (about 1 s) later. A rise is always taken (next
    instruction); after `stale_s` without a reading anything is taken. Numbers that lost a digit ("111" read as 11: D125, D126,
    D406) are refused by number_fits already."""

    def __init__(self, max_mps: float = 40.0, margin_m: float = 10.0, stale_s: float = 3.0, confirm_n: int = 3) -> None:
        self.max_mps, self.margin_m, self.stale_s, self.confirm_n = max_mps, margin_m, stale_s, confirm_n
        self.last: tuple[float, float] | None = None  # (time, accepted distance)
        self.chain: list[tuple[float, float]] = []  # held-back readings that agree with each other

    def _fits(self, t0: float, d0: float, t: float, d: float) -> bool:
        return d >= d0 - (self.max_mps * max(0.0, t - t0) + self.margin_m)

    def update(self, t: float, instr: TurnInstr | None) -> TurnInstr | None:
        if instr is None or instr.dist_m is None:
            return instr
        d = instr.dist_m
        if self.last is not None and t - self.last[0] > self.stale_s:
            self.last, self.chain = None, []
        if self.last is None or self._fits(*self.last, t, d):
            self.last, self.chain = (t, d), []
            return instr
        if self.chain:
            p = self.chain[-1]
            if not (t - p[0] <= self.stale_s and self._fits(*p, t, d) and d <= p[1] + self.margin_m):
                self.chain = []
        self.chain.append((t, d))
        if len(self.chain) >= self.confirm_n:
            self.last, self.chain = (t, d), []  # the readings agree: the fall is real
            return instr
        return TurnInstr(instr.side, None, instr.kind)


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
    the rim) is the background; the minority of pixels opposite to the background is the arrow → compare
    it with the arrow's outline turned to every angle. (Until 2026-12-19 its mirror-symmetry axis was used; the arrow is almost an
    equilateral triangle, so blurred pictures read 120° wrong: -22° as +95°, and each time R3 was pressed.)"""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    cx, cy = center
    x0, y0 = int(round(cx)) - 12, int(round(cy)) - 12
    g = cv2.cvtColor(bgr[y0:y0 + 25, x0:x0 + 25], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return _arrow_from_gray(g, cx - x0, cy - y0)


# Share of the arrow's angle that the virtual camera is turned by. Checked 2026-12-20 on 44 stretches of 39 recordings
# against the car's sideways motion between its lane lines (needs no angle at all): below about 6° only 10–25 % of the
# reading is real. Turned by all of it, the error of the car's heading in the lane grew from 0.90° to 1.71° in bends and
# from 1.59° to 3.73° in tight bends (windows of 1 s). Above 7° there were too few pictures with lane lines; the first
# measurement (2026-11-20, tight bends) supports the full angle there.
CAM_TURN_SHARE = ((6.0, 0.25), (12.0, 1.0))  # (arrow angle, share): constant outside, straight line between


def camera_turn(arrow_deg: float) -> float:
    """Smoothed arrow angle (degrees, right positive) → how far to turn the virtual camera."""
    (a0, s0), (a1, s1) = CAM_TURN_SHARE
    return arrow_deg * (s0 + (s1 - s0) * min(1.0, max(0.0, (abs(arrow_deg) - a0) / (a1 - a0))))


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
    bank = _arrow_bank()
    q = cv2.resize(cv2.getRectSubPix(wgt.astype(np.float32), (ARROW_S, ARROW_S), (mx, my)), (ARROW_S // 2, ARROW_S // 2), interpolation=cv2.INTER_AREA).ravel()
    q = q - q.mean()
    score = bank @ (q / max(float(np.linalg.norm(q)), 1e-6))
    k, n = int(np.argmax(score)), len(score)
    best = float(score[k])
    apart = np.abs((np.arange(n) - k + n // 2) % n - n // 2) * (360.0 / n)
    if best < ARROW_MIN_SCORE or best - float(score[apart >= 60.0].max()) < ARROW_MIN_LEAD:
        return None  # not an arrow, covered by an icon, or blurred so much that another direction fits as well
    sm, sp = float(score[k - 1]), float(score[(k + 1) % n])  # 2° grid → parabolic interpolation to sub-degree
    den = sm - 2 * best + sp
    deg = (k + (0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (sm - sp) / den, -1, 1)))) * (360.0 / n)
    return float((deg + 180.0) % 360.0 - 180.0)


# Outline of the arrow in px, tip up: fitted to the average of 1800 clear pictures, day and night (correlation 0.993)
ARROW_OUTLINE = ((0.0, -5.5), (4.0, 2.5), (0.0, 1.0), (-4.0, 2.5))
ARROW_S = 56  # side of the compared patch at 4x
# Limits measured on 127,000 pictures from 23 drives: clear arrows score 0.98 with a lead of 0.036 over any direction 60° or
# more away; these limits keep 99.4 % of the readings, 0.01 % of them more than 40° off their neighbours.
ARROW_MIN_SCORE = 0.85
ARROW_MIN_LEAD = 0.01


@lru_cache(maxsize=1)
def _arrow_bank() -> np.ndarray:
    """The outline turned to 0, 2, ... 358°, centred on its centroid, one normalized row each."""
    import cv2

    rows, side, k = [], ARROW_S, 4
    for deg in range(0, 360, 2):
        a = math.radians(deg)
        pts = np.array([(x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)) for x, y in ARROW_OUTLINE])
        big = np.zeros((side * k, side * k), np.uint8)
        cv2.fillPoly(big, [np.round(pts * 4 * k + side * k / 2).astype(np.int32)], 255)
        im = cv2.resize(cv2.GaussianBlur(big.astype(np.float32), (0, 0), 0.5 * 4 * k), (side, side), interpolation=cv2.INTER_AREA)
        yy, xx = np.mgrid[0:side, 0:side]
        c = (float((im * xx).sum() / im.sum()), float((im * yy).sum() / im.sum()))
        v = cv2.resize(cv2.getRectSubPix(im, (side, side), c), (side // 2, side // 2), interpolation=cv2.INTER_AREA).ravel()
        v = v - v.mean()
        rows.append(v / np.linalg.norm(v))
    return np.stack(rows).astype(np.float32)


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
