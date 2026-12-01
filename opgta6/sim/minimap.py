"""HUD minimap (GTA-radar style): rounded rectangle at bottom left, car heading up, pink GPS route.

Geometry follows docs/ARCHITECTURE.md, "Simulator HUD and camera defaults", exactly; the perception module's
defaults (MinimapRoute in opgta6/vision/minimap.py) must match it:
- normalized extent x in [0.015, 0.175], y in [0.73, 0.97] (rounded rectangle)
- car heading up; player arrow at (0.5, 0.62) within the minimap rectangle
- roads light gray, dark background; GPS route pink RGB(255, 64, 200), along the center of our two travel lanes,
  line width about 1.2% of the picture height
- scale: 1 pixel is about 1.5 meters on a 1280x720 picture (other resolutions scale with picture height)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .course import Course

SUBPIX = 4  # sub-pixel bits for cv2 drawing
SUBPIX_SCALE = 1 << SUBPIX


@dataclass(frozen=True)
class MinimapSpec:
    x0: float = 0.015
    x1: float = 0.175
    y0: float = 0.73
    y1: float = 0.97
    arrow_x: float = 0.5  # player arrow (normalized coordinates within the minimap rectangle)
    arrow_y: float = 0.62
    route_rgb: tuple[int, int, int] = (255, 64, 200)
    route_thickness_frac: float = 0.012  # route line width / picture height
    meters_per_px_720: float = 1.5  # meters per pixel on a 720p picture
    road_thickness_m: float = 21.0  # roads drawn wider than real on the minimap (GTA style)
    road_rgb: tuple[int, int, int] = (178, 182, 186)
    bg_rgb: tuple[int, int, int] = (44, 52, 58)
    border_rgb: tuple[int, int, int] = (20, 22, 24)
    corner_radius_frac: float = 0.014  # corner radius / picture height
    route_ahead_m: float = 500.0
    arrow_rgb: tuple[int, int, int] = (245, 245, 245)
    arrow_len_frac: float = 0.024  # arrow length / picture height


@dataclass(frozen=True)
class MinimapGeometry:
    """Pixel geometry of the minimap (for the perception module and tests)."""

    x0: int
    y0: int
    x1: int
    y1: int
    arrow_u: float  # arrow center (full-picture pixel coordinates)
    arrow_v: float
    meters_per_px: float
    route_width_px: float  # route width (pixels, = 1.2% of picture height)
    route_bgr: tuple[int, int, int]

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def minimap_geometry(width: int, height: int, spec: MinimapSpec | None = None) -> MinimapGeometry:
    spec = spec or MinimapSpec()
    x0, x1 = int(round(spec.x0 * width)), int(round(spec.x1 * width))
    y0, y1 = int(round(spec.y0 * height)), int(round(spec.y1 * height))
    r, g, b = spec.route_rgb
    return MinimapGeometry(
        x0, y0, x1, y1,
        x0 + spec.arrow_x * (x1 - x0), y0 + spec.arrow_y * (y1 - y0),
        spec.meters_per_px_720 * 720.0 / height,
        spec.route_thickness_frac * height,
        (b, g, r),
    )


def _rounded_rect_mask(w: int, h: int, r: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    r = max(0, min(r, w // 2, h // 2))
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return m


def _bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (rgb[2], rgb[1], rgb[0])


class MinimapRenderer:
    def __init__(self, course: Course, width: int, height: int, spec: MinimapSpec | None = None) -> None:
        self.course = course
        self.spec = spec or MinimapSpec()
        self.geom = minimap_geometry(width, height, self.spec)
        g = self.geom
        self.w, self.h = g.width, g.height
        self.ax = self.spec.arrow_x * self.w  # arrow coordinates on the small canvas
        self.ay = self.spec.arrow_y * self.h
        self.mpp = g.meters_per_px
        # Width is drawn as a "meters-wide band polygon" for exact width (cv2 thick lines can only be odd pixel widths).
        # cv2.fillPoly fills boundary pixels on both sides, so the real width is about 1 px more -> inset each side by 0.5 px to compensate.
        self.road_half_m = 0.5 * self.spec.road_thickness_m - 0.5 * self.mpp
        self.route_half_m = 0.5 * self.spec.route_thickness_frac * height * self.mpp - 0.5 * self.mpp
        self.canvas = np.empty((self.h, self.w, 3), np.uint8)
        r = int(round(self.spec.corner_radius_frac * height))
        self.mask = _rounded_rect_mask(self.w, self.h, r)
        # Border: a ring around the mask edge
        er = cv2.erode(self.mask, np.ones((3, 3), np.uint8))
        self.border = (self.mask > 0) & (er == 0)
        cs = course.samples(2.0)
        self.cs = cs
        self.cx_, self.cy_ = cs.x, cs.y
        tc = course.layout.travel_center
        self.tc = tc
        self.road_l = cs.offset(self.road_half_m)
        self.road_r = cs.offset(-self.road_half_m)
        self.route_l = cs.offset(tc + self.route_half_m)
        self.route_r = cs.offset(tc - self.route_half_m)
        self.ds = course.length / len(cs.s)
        # Visible radius: arrow to farthest corner + road width
        far = max(math.hypot(px - self.ax, py - self.ay) for px in (0, self.w) for py in (0, self.h))
        self.view_r = far * self.mpp + self.road_half_m + 10.0
        self.arrow_len = max(6.0, self.spec.arrow_len_frac * height)

    def _strip(self, left, right, idx, ox, oy, heading) -> np.ndarray:
        a = self._to_px(left[0][idx], left[1][idx], ox, oy, heading)
        b = self._to_px(right[0][idx], right[1][idx], ox, oy, heading)
        return np.concatenate([a, b[::-1]])

    def _to_px(self, x: np.ndarray, y: np.ndarray, ox: float, oy: float, heading: float) -> np.ndarray:
        """World -> small-canvas pixels (heading direction up). Returns (N, 2) int32 (with sub-pixel bits)."""
        c, s = math.cos(heading), math.sin(heading)
        dx, dy = x - ox, y - oy
        fwd = dx * c + dy * s
        left = -dx * s + dy * c
        u = self.ax - left / self.mpp
        v = self.ay - fwd / self.mpp
        return np.round(np.stack([u, v], axis=1) * SUBPIX_SCALE).astype(np.int32)

    def render(self, img: np.ndarray, x: float, y: float, map_heading: float, s_car: float, arrow_yaw: float | None = None) -> None:
        """Draw onto img (full picture). x, y: player position; map_heading: direction pointing up; s_car: player position along the course."""
        sp = self.spec
        cv = self.canvas
        cv[:] = _bgr(sp.bg_rgb)
        n = len(self.cs.s)
        # Roads: continuous runs of the center line within the visible radius, drawn as fixed meters-wide band polygons
        near = (self.cx_ - x) ** 2 + (self.cy_ - y) ** 2 < self.view_r**2
        polys = []
        for idx in _runs(near):
            idx = np.concatenate([[idx[0] - 1], idx, [idx[-1] + 1]]) % n
            polys.append(self._strip(self.road_l, self.road_r, idx, x, y, map_heading))
        if polys:
            cv2.fillPoly(cv, polys, _bgr(sp.road_rgb), cv2.LINE_AA, SUBPIX)
        # GPS route: from the player's s forward route_ahead_m, along the center of our two lanes (-3.5 m), width = 1.2% of picture height
        i0 = int(math.ceil(s_car / self.ds)) % n
        cnt = int(sp.route_ahead_m / self.ds)
        idx = (i0 + np.arange(cnt)) % n
        lx0, ly0, _ = self.course.pose(s_car, self.tc + self.route_half_m)
        rx0, ry0, _ = self.course.pose(s_car, self.tc - self.route_half_m)
        lx = np.concatenate([[lx0], self.route_l[0][idx]])
        ly = np.concatenate([[ly0], self.route_l[1][idx]])
        rx = np.concatenate([[rx0], self.route_r[0][idx]])
        ry = np.concatenate([[ry0], self.route_r[1][idx]])
        route = np.concatenate([self._to_px(lx, ly, x, y, map_heading), self._to_px(rx, ry, x, y, map_heading)[::-1]])
        cv2.fillPoly(cv, [route], self.geom.route_bgr, cv2.LINE_AA, SUBPIX)
        # Player arrow
        a = 0.0 if arrow_yaw is None else -(arrow_yaw - map_heading)  # clockwise positive in the image
        L = self.arrow_len
        pts = np.array([[0.0, -0.55 * L], [0.42 * L, 0.45 * L], [0.0, 0.22 * L], [-0.42 * L, 0.45 * L]])
        ca, sa = math.cos(a), math.sin(a)
        rot = pts @ np.array([[ca, sa], [-sa, ca]])
        tri = np.round((rot + [self.ax, self.ay]) * SUBPIX_SCALE).astype(np.int32)
        cv2.fillPoly(cv, [tri], _bgr(sp.arrow_rgb), cv2.LINE_AA, SUBPIX)
        cv2.polylines(cv, [tri], True, (30, 30, 30), 1, cv2.LINE_AA, SUBPIX)
        cv[self.border] = _bgr(sp.border_rgb)
        g = self.geom
        roi = img[g.y0 : g.y1, g.x0 : g.x1]
        cv2.copyTo(cv, self.mask, roi)


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    """Index runs of consecutive True in a circular boolean array (including wrap-around)."""
    n = len(mask)
    if not mask.any():
        return []
    if mask.all():
        return [np.arange(n + 1) % n]
    m = mask.astype(np.int8)
    d = np.diff(m)
    starts = list(np.nonzero(d == 1)[0] + 1)
    ends = list(np.nonzero(d == -1)[0] + 1)
    if mask[0]:
        starts = [0] + starts
    if mask[-1]:
        ends = ends + [n]
    runs = list(zip(starts, ends))
    if mask[0] and mask[-1] and len(runs) > 1:
        (_, e0), (sl, _) = runs[0], runs[-1]
        runs = runs[1:-1] + [(sl, e0 + n)]
    return [np.arange(s, e) % n for s, e in runs]
