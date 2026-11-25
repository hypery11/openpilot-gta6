"""小地圖上的導航青色（路線／目的地圖釘）在哪個方向：開車時小地圖沒畫出路線也能先往目的地開（opbridge/run.py），
步行時也用同一個（tools/walk_to.py）。"""

from __future__ import annotations

import math

import numpy as np

# 1920×1080 畫面上的小地圖（左下）與玩家箭頭的位置
MAP_X0, MAP_Y0, MAP_X1, MAP_Y1 = 18, 868, 346, 1064  # 圖釘在邊緣時會凸出小地圖框
ARROW_X, ARROW_Y = 183.0, 1014.0


def cyan_direction(bgr: np.ndarray) -> tuple[float, float] | None:
    """小地圖上導航青色像素的方向（度，0 = 鏡頭前方、右正）與中位距離（px）；看不到 → None。"""
    import cv2

    crop = bgr[MAP_Y0:MAP_Y1, MAP_X0:MAP_X1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 導航線／圖釘：H 85–90、V 200–255；小地圖上的水：H 91–96、V 120–150（2026-11-20 量的）→ 用亮度分開
    m = (hsv[..., 0] >= 76) & (hsv[..., 0] <= 92) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 185)
    ys, xs = np.nonzero(m)
    if len(xs) < 6:
        return None
    dx = xs + MAP_X0 - ARROW_X
    dy = ys + MAP_Y0 - ARROW_Y
    d = np.hypot(dx, dy)
    far = (d >= 12) & (d <= 60)
    if far.sum() < 4:
        # 線都在箭頭旁邊（到了），或只看得到很遠的圖釘（在邊緣）
        if (d < 12).sum() >= 4:
            return 0.0, float(np.median(d))
        far = d > 12
        if far.sum() < 4:
            return None
    dist = float(np.median(d[far]))
    ang = np.degrees(np.arctan2(dx[far], -dy[far]))
    # 角度的中位數（避開 ±180 斷點：以圓平均為中心）
    c = math.degrees(math.atan2(np.sin(np.radians(ang)).mean(), np.cos(np.radians(ang)).mean()))
    rel = (ang - c + 180.0) % 360.0 - 180.0
    return float(c + np.median(rel)), dist
