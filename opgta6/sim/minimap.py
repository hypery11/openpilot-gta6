"""HUD 小地圖（仿 GTA 雷達）：左下圓角矩形、車頭朝上、粉紅色 GPS 路線。

幾何完全依 docs/ARCHITECTURE.md「模擬器 HUD 與鏡頭預設」，感知模組
（opgta6/vision/minimap.py 的 MinimapRoute）的預設值要與這裡對得上：
- 正規化範圍 x ∈ [0.015, 0.175]、y ∈ [0.73, 0.97]（圓角矩形）
- 車頭朝上；玩家箭頭在小地圖矩形內 (0.5, 0.62)
- 道路淺灰、背景深色；GPS 路線粉紅 RGB(255, 64, 200)，沿我方行車方向兩車道的中心，
  線寬約畫面高度的 1.2%
- 比例：1280×720 畫面上 1 像素約 1.5 公尺（其他解析度依畫面高度等比例縮放）
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .course import Course

SUBPIX = 4  # cv2 繪圖的次像素位元數
SUBPIX_SCALE = 1 << SUBPIX


@dataclass(frozen=True)
class MinimapSpec:
    x0: float = 0.015
    x1: float = 0.175
    y0: float = 0.73
    y1: float = 0.97
    arrow_x: float = 0.5  # 玩家箭頭（小地圖矩形內的正規化座標）
    arrow_y: float = 0.62
    route_rgb: tuple[int, int, int] = (255, 64, 200)
    route_thickness_frac: float = 0.012  # 路線線寬 / 畫面高度
    meters_per_px_720: float = 1.5  # 720 p 畫面上每像素公尺數
    road_thickness_m: float = 21.0  # 小地圖上道路畫得比實際寬（GTA 風格）
    road_rgb: tuple[int, int, int] = (178, 182, 186)
    bg_rgb: tuple[int, int, int] = (44, 52, 58)
    border_rgb: tuple[int, int, int] = (20, 22, 24)
    corner_radius_frac: float = 0.014  # 圓角半徑 / 畫面高度
    route_ahead_m: float = 500.0
    arrow_rgb: tuple[int, int, int] = (245, 245, 245)
    arrow_len_frac: float = 0.024  # 箭頭長 / 畫面高度


@dataclass(frozen=True)
class MinimapGeometry:
    """小地圖的像素幾何（給感知模組與測試用）。"""

    x0: int
    y0: int
    x1: int
    y1: int
    arrow_u: float  # 箭頭中心（整張畫面像素座標）
    arrow_v: float
    meters_per_px: float
    route_width_px: float  # 路線寬（像素，= 1.2% 畫面高）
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
        self.ax = self.spec.arrow_x * self.w  # 箭頭在小畫布內的座標
        self.ay = self.spec.arrow_y * self.h
        self.mpp = g.meters_per_px
        # 線寬用「公尺寬的帶狀多邊形」畫，寬度精確（cv2 粗線寬度只能是奇數像素）。
        # cv2.fillPoly 兩側邊界像素都會填，實際寬度約多 1 px → 每側內縮 0.5 px 補償。
        self.road_half_m = 0.5 * self.spec.road_thickness_m - 0.5 * self.mpp
        self.route_half_m = 0.5 * self.spec.route_thickness_frac * height * self.mpp - 0.5 * self.mpp
        self.canvas = np.empty((self.h, self.w, 3), np.uint8)
        r = int(round(self.spec.corner_radius_frac * height))
        self.mask = _rounded_rect_mask(self.w, self.h, r)
        # 外框：遮罩邊緣一圈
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
        # 可見半徑：箭頭到最遠角落 + 道路寬
        far = max(math.hypot(px - self.ax, py - self.ay) for px in (0, self.w) for py in (0, self.h))
        self.view_r = far * self.mpp + self.road_half_m + 10.0
        self.arrow_len = max(6.0, self.spec.arrow_len_frac * height)

    def _strip(self, left, right, idx, ox, oy, heading) -> np.ndarray:
        a = self._to_px(left[0][idx], left[1][idx], ox, oy, heading)
        b = self._to_px(right[0][idx], right[1][idx], ox, oy, heading)
        return np.concatenate([a, b[::-1]])

    def _to_px(self, x: np.ndarray, y: np.ndarray, ox: float, oy: float, heading: float) -> np.ndarray:
        """世界 → 小畫布像素（heading 方向朝上）。回傳 (N, 2) int32（含次像素位元）。"""
        c, s = math.cos(heading), math.sin(heading)
        dx, dy = x - ox, y - oy
        fwd = dx * c + dy * s
        left = -dx * s + dy * c
        u = self.ax - left / self.mpp
        v = self.ay - fwd / self.mpp
        return np.round(np.stack([u, v], axis=1) * SUBPIX_SCALE).astype(np.int32)

    def render(self, img: np.ndarray, x: float, y: float, map_heading: float, s_car: float, arrow_yaw: float | None = None) -> None:
        """畫到 img（整張畫面）上。x, y：玩家位置；map_heading：朝上的方向；s_car：玩家沿賽道位置。"""
        sp = self.spec
        cv = self.canvas
        cv[:] = _bgr(sp.bg_rgb)
        n = len(self.cs.s)
        # 道路：中心線在可見半徑內的連續段，畫成固定公尺寬的帶狀多邊形
        near = (self.cx_ - x) ** 2 + (self.cy_ - y) ** 2 < self.view_r**2
        polys = []
        for idx in _runs(near):
            idx = np.concatenate([[idx[0] - 1], idx, [idx[-1] + 1]]) % n
            polys.append(self._strip(self.road_l, self.road_r, idx, x, y, map_heading))
        if polys:
            cv2.fillPoly(cv, polys, _bgr(sp.road_rgb), cv2.LINE_AA, SUBPIX)
        # GPS 路線：從玩家所在 s 往前 route_ahead_m，沿我方兩車道中心（-3.5 m），寬 = 1.2% 畫面高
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
        # 玩家箭頭
        a = 0.0 if arrow_yaw is None else -(arrow_yaw - map_heading)  # 影像中順時針為正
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
    """循環布林陣列中連續 True 的索引段（含頭尾相接）。"""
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
