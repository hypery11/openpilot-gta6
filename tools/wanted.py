"""GTA6 通緝等級（HUD 右上角的星星）：自動測試用的遊戲狀態。

被通緝時 openpilot 開得慢、路口停等，警察幾分鐘內就會追上逮捕（2026-11-21 三次：偷車有目擊者 → 一星 →
開不到 4 分鐘在路口「落網」、在別處重生、目的地被清掉）。偷到車之後先看有沒有星星：有就先甩掉（開遠一點、躲起來），
星星消失才開始測試。

星星畫在 1920×1080 畫面的右上角：第一顆中心約 (1872, 44)、直徑約 24 px，往左每顆間隔約 35 px（多顆時）。
被看見時是白色；離開警察視線（搜索中）時變灰、會閃。用星形樣板做正規化相關比對（亮度無關 → 白、灰都抓得到）。
樣板是程式畫出來的五角星（不是遊戲截圖）：和以前從畫面裁下來的樣板相比，494 張存檔畫面的判斷完全一致。

  uv run python tools/wanted.py frame.jpg ...     # 印出每張的星數
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# 五角星樣板（28×26、暗底白星；外徑 13.75 px、內外徑比 0.38、中心比格子中心低 0.5 px）
STAR_SIZE = (28, 26)
STAR_R_OUT, STAR_RATIO, STAR_DY = 13.75, 0.38, 0.5
STAR0 = (1872, 44)  # 第一顆（最右）星星中心（1920×1080）
STEP = 35  # 往左每顆的間隔（px）
MAX_STARS = 5
_tpl: np.ndarray | None = None


def star_template(bg: float = 12.0, fg: float = 205.0, ss: int = 16) -> np.ndarray:
    """畫一顆五角星（ss 倍超取樣再縮小 = 反鋸齒），float32 灰階。"""
    import math

    import cv2

    w, h = STAR_SIZE
    img = np.full((h * ss, w * ss), bg, np.float32)
    cx, cy = w / 2 * ss, (h / 2 + STAR_DY) * ss
    pts = []
    for i in range(10):
        r = STAR_R_OUT * (1.0 if i % 2 == 0 else STAR_RATIO) * ss
        a = -math.pi / 2 + i * math.pi / 5
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    cv2.fillPoly(img, [np.array(pts, np.int32)], fg, lineType=cv2.LINE_AA)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _template() -> np.ndarray:
    global _tpl
    if _tpl is None:
        _tpl = star_template()
    return _tpl


def star_scores(bgr: np.ndarray) -> list[float]:
    """每個星星位置（由右往左）的樣板相關分數（−1..1）。"""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    t = _template()
    th, tw = t.shape
    out = []
    for k in range(MAX_STARS):
        cx, cy = STAR0[0] - k * STEP, STAR0[1]
        x0, y0 = cx - tw // 2 - 6, cy - th // 2 - 6
        roi = g[max(0, y0): y0 + th + 12, max(0, x0): x0 + tw + 12]
        if roi.shape[0] < th or roi.shape[1] < tw or float(roi.std()) < 4.0:
            out.append(0.0)
            continue
        out.append(float(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED).max()))
    return out


_tpl_edge: np.ndarray | None = None


def _edges(g: np.ndarray) -> np.ndarray:
    """梯度大小（正規化）：只看輪廓，實心／空心星星、亮／暗背景都一樣。"""
    import cv2

    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def star_edge_scores(bgr: np.ndarray) -> list[float]:
    """同 star_scores，但比對輪廓（梯度大小）。灰色空心星星在亮的天空上，灰階樣板只有 0.2（2026-11-21 清晨），
    輪廓比對不受填色和背景亮度影響。"""
    import cv2

    global _tpl_edge
    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    if _tpl_edge is None:
        _tpl_edge = _edges(_template())
    t = _tpl_edge
    th, tw = t.shape
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    out = []
    for k in range(MAX_STARS):
        cx, cy = STAR0[0] - k * STEP, STAR0[1]
        x0, y0 = cx - tw // 2 - 6, cy - th // 2 - 6
        roi = g[max(0, y0): y0 + th + 12, max(0, x0): x0 + tw + 12]
        if roi.shape[0] < th or roi.shape[1] < tw or float(roi.std()) < 4.0:
            out.append(0.0)
            continue
        e = _edges(roi)
        out.append(float(cv2.matchTemplate(e, t, cv2.TM_CCOEFF_NORMED).max()))
    return out


def wanted_icons(bgr: np.ndarray) -> int:
    """被通緝時星星下面那排紅色圓形圖示（換衣服、變裝、換車的提示）：中心約 y 79、x 1807／1841／1875，
    每個約 260–390 px。比星星穩：路燈、夜空的亮點會讓星星樣板誤判（2026-11-21 加油站的路燈 0.76），紅圓圈不會。"""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr[60:100, 1780:1900], cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] <= 8) | (hsv[..., 0] >= 170)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 90)).astype(np.uint8)
    k, _, st, cen = cv2.connectedComponentsWithStats(red, connectivity=8)
    n = 0
    for i in range(1, k):
        a = int(st[i, cv2.CC_STAT_AREA])
        w, h = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
        if 180 <= a <= 520 and 16 <= w <= 30 and 16 <= h <= 30 and abs(cen[i][1] + 60 - 79) <= 6:
            n += 1
    return n


def is_wanted(bgr: np.ndarray) -> bool:
    """有被通緝：紅色圖示 ≥ 2 個，或第一格星星的輪廓很像（≥ 0.48），或灰階樣板很像（≥ 0.9）、相鄰兩格都有點像（≥ 0.55）。
    警察跟丟、在搜索時星星變成灰色空心、紅色圖示也不見了，樣板分數只有 0.6 左右（2026-11-21 早上兩顆灰星：
    0.65／0.61，之前漏判）。路燈之類的誤判只會落在一格，兩格同時像的只有真的星星。"""
    # 輪廓比對（star_edge_scores）：1,213 張存檔畫面裡，被通緝的 ≥ 0.52、沒被通緝的最高 0.41 → 門檻 0.48
    if wanted_icons(bgr) >= 2 or star_edge_scores(bgr)[0] >= 0.48:
        return True
    sc = star_scores(bgr)
    return sc[0] >= 0.9 or (sc[0] >= 0.55 and sc[1] >= 0.55)


def wanted_level(bgr: np.ndarray, thr: float = 0.75) -> int:
    """星星數（0 = 沒被通緝）：由右往左連續比對成功的個數。"""
    n = 0
    for s in star_scores(bgr):
        if s < thr:
            break
        n += 1
    return n


if __name__ == "__main__":
    import cv2

    for p in sys.argv[1:]:
        im = cv2.imread(p)
        if im is None:
            print(p, "unreadable")
            continue
        sc = star_scores(im)
        print(f"{Path(p).name}: wanted {is_wanted(im)} icons {wanted_icons(im)} stars {wanted_level(im)} "
              f"scores {[round(s, 2) for s in sc]}")
