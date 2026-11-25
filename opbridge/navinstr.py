#!/usr/bin/env python3
"""GTA6 導航的轉彎指示（小地圖上方的深色框：「左轉／右轉」＋「87 公尺」＋右邊青色方塊裡的箭頭）→ 方向與距離。

  read_turn(bgr) → TurnInstr(side="left"|"right"|"other", dist_m=87.0) 或 None（沒有指示框）

- 有沒有指示框：青色方塊（1920x1080 上 x 270–334、y 812–876）佔滿 → 有。
- 方向：方塊裡黑色箭頭的形狀。「↰」（左轉）箭頭頭部在左上、豎線在右下；「↱」（右轉）相反 →
  上半部黑色像素的水平重心 − 下半部的水平重心：負 = 左轉、正 = 右轉、差不多 = 其他（直行、迴轉…）。
- 距離：第二行白字（y 847–868）數字部分給 tesseract（同 routeodo 的做法）；「公尺」整數、「公里」帶小數。
不認中文字（方向從箭頭判斷就夠了），所以不需要中文 OCR。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

ICON_BOX = (270, 812, 334, 876)
DIST_BOX = (40, 845, 262, 871)
TITLE_BOX = (36, 819, 268, 846)  # 第一行（「左轉」「右轉」「靠左行駛」…）
TURN_TITLE_MAX_PX = 62  # 第一行白字寬度：2 個字（左轉／右轉）49 px；3 個字（左迴轉）75 px；4 個字（靠左行駛）101 px
KEEP_TITLE_MIN_PX = 88


@dataclass(frozen=True)
class TurnInstr:
    side: str  # "left" / "right" / "other"
    dist_m: float | None
    kind: str = "turn"  # "turn"（左轉／右轉，2 個字）、"other"（左迴轉等 3 個字）、"keep"（靠左／靠右行駛，4 個字）


def _icon_side(icon_bgr: np.ndarray) -> str | None:
    import cv2

    hsv = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (80, 60, 170), (100, 255, 255))
    if cyan.mean() / 255.0 < 0.55:  # 方塊不是青色 → 沒有指示框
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
    kind = "turn" if width <= TURN_TITLE_MAX_PX else "keep" if width >= KEEP_TITLE_MIN_PX else "other"  # other：迴轉等
    return TurnInstr(side, _read_dist(bgr), kind)


ARROW_C = (182.4, 1014.5)  # 小地圖上玩家箭頭的旋轉中心（1920x1080；= configs/minimap_gta6.json 的 roi + arrow_xy）


def arrow_heading(bgr: np.ndarray, center: tuple[float, float] = ARROW_C) -> float | None:
    """小地圖玩家箭頭的方向（度，右正）= 車頭相對鏡頭的偏角。

    GTA6 的小地圖跟著「鏡頭」轉、不是跟著車頭轉（2026-11-20 原地轉鏡頭實測：地圖跟著轉，箭頭轉向車頭真正的方向）。
    轉彎時鏡頭落後車頭，小地圖上「正上方」就不是車頭方向 → 小地圖算出的路線要轉回車頭座標，而轉多少就是這個角度。
    箭頭約 10 px，配色隨小地圖主題相反：夜間是深色圓裡的白色「➤」，白天是白色圓裡的深色「➤」（2026-11-20 白天實測：
    只找白色像素時整個白色圓盤都算進去，對稱軸亂掉、讀成 129°）。做法：圓內（半徑 6 px，避開外圈）的中位數當底色，
    和底色相反、佔少數的像素就是箭頭 → 以質心為中心找鏡射對稱軸 → 沿軸三階矩（尖端那側較長）定方向。"""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    cx, cy = center
    x0, y0 = int(round(cx)) - 12, int(round(cy)) - 12
    g = cv2.cvtColor(bgr[y0:y0 + 25, x0:x0 + 25], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return _arrow_from_gray(g, cx - x0, cy - y0)


def arrow_heading_luma(y_plane: np.ndarray, center: tuple[float, float] = ARROW_C) -> float | None:
    """同 arrow_heading，但直接讀 NV12 的 Y（亮度）平面：不用整張轉 BGR（約 3 ms）→ 可以每兩張畫面讀一次（虛擬相機的
    偏航補償用）。Y 是 video range（16–235）→ 換回 0–255 的灰階再算，門檻和 BGR 版一致。"""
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
    """25×25 灰階（箭頭中心在 (c0x_px, c0y_px)）→ 箭頭角度（度，右正）；不是箭頭 → None。"""
    import cv2

    up = 4
    g = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c0x, c0y = c0x_px * up, c0y_px * up
    disk = np.hypot(xx - c0x, yy - c0y) <= 6.0 * up
    base = float(np.median(g[disk]))
    # 箭頭 = 和底色差 50 以上、跟底色相反的那一類；底色亮 → 箭頭暗
    wgt = (np.clip(base - g - 50.0, 0.0, None) if base > 150.0 else np.clip(g - base - 50.0, 0.0, None)) * disk
    tot = float(wgt.sum())
    frac = float(np.count_nonzero(wgt > 0)) / float(np.count_nonzero(disk))
    if tot < 25.0 * 40.0 * up * up or not 0.12 <= frac <= 0.6:  # 沒有箭頭，或整片都算進去（不是箭頭）
        return None
    mx, my = float((wgt * xx).sum() / tot), float((wgt * yy).sum() / tot)
    if math.hypot(mx - c0x, my - c0y) > 3.0 * up:
        return None
    best, best_s = None, -1.0
    sq = float((wgt * wgt).sum())
    for deg in range(0, 180, 2):
        a = math.radians(deg)
        ux, uy = math.sin(a), -math.cos(a)  # 軸方向（deg = 0：往上）
        # 對過質心、方向 u 的直線鏡射：p' = 2·((p−m)·u)u − (p−m) + m
        m = np.array([[2 * ux * ux - 1, 2 * ux * uy, 0.0], [2 * ux * uy, 2 * uy * uy - 1, 0.0]], np.float32)
        m[0, 2] = mx - (m[0, 0] * mx + m[0, 1] * my)
        m[1, 2] = my - (m[1, 0] * mx + m[1, 1] * my)
        r = cv2.warpAffine(wgt, m, (w, h), flags=cv2.INTER_LINEAR)
        sc = float((wgt * r).sum()) / max(sq, 1e-6)
        if sc > best_s:
            best, best_s = deg, sc
    # 2° 網格 → 拋物線內插到次度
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
    if best_s < 0.6:  # 不對稱：不是箭頭（被別的圖示蓋住等）
        return None
    a = math.radians(deg)
    ux, uy = math.sin(a), -math.cos(a)
    proj = (xx - mx) * ux + (yy - my) * uy
    skew = float((wgt * proj ** 3).sum())
    if skew < 0:  # 尖端在另一側
        deg += 180.0
    return float((deg + 180.0) % 360.0 - 180.0)


def rotate_route(route_xy: np.ndarray, heading_deg: float) -> np.ndarray:
    """小地圖（鏡頭座標，x 前、y 左）的路線 → 車頭座標。heading_deg = arrow_heading()（車頭在鏡頭右邊 = 正）：
    車頭往右偏 δ → 鏡頭正前方的點在車頭看來偏左 δ → 整條路線往左（逆時針）轉 δ。"""
    a = math.radians(heading_deg)
    c, s_ = math.cos(a), math.sin(a)
    p = np.asarray(route_xy, float)
    return np.stack([p[:, 0] * c - p[:, 1] * s_, p[:, 0] * s_ + p[:, 1] * c], axis=1)


def route_cues(frame: np.ndarray, cfg) -> dict | None:
    """小地圖（隨車頭旋轉）上離箭頭最近的導航線：dir＝路線本身的方向、to＝走向最近那一點的方位（度，右正，
    相對車頭）、off＝最近距離／小地圖高度。找不到 → None。"""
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
