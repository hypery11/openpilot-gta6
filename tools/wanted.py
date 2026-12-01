"""GTA6 wanted level (the stars at the top right of the HUD): game state for automated testing.

While wanted, openpilot drives slowly and waits at intersections, and the police catch up and arrest you within minutes (three times on 2026-11-21: car theft with a witness → one star →
"busted" at an intersection within 4 minutes of driving, respawned elsewhere, destination cleared). After stealing a car, check for stars first: if there are any, lose them first (drive far away, hide),
and start testing only once the stars are gone.

The stars are drawn at the top right of the 1920×1080 frame: the first one centered at about (1872, 44), about 24 px in diameter, each further one about 35 px to the left (when there are several).
They are white while you are seen; out of police sight (searching) they turn gray and blink. Normalized correlation against a star template (brightness-independent → catches both white and gray).
The template is a five-pointed star drawn in code (not a game screenshot): compared with the old template cropped from the screen, decisions on 494 saved frames are identical.

  uv run python tools/wanted.py frame.jpg ...     # print the star count for each image
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# five-pointed star template (28×26, white star on dark; outer radius 13.75 px, inner/outer ratio 0.38, center 0.5 px below the cell center)
STAR_SIZE = (28, 26)
STAR_R_OUT, STAR_RATIO, STAR_DY = 13.75, 0.38, 0.5
STAR0 = (1872, 44)  # center of the first (rightmost) star (1920×1080)
STEP = 35  # spacing of each further star to the left (px)
MAX_STARS = 5
_tpl: np.ndarray | None = None


def star_template(bg: float = 12.0, fg: float = 205.0, ss: int = 16) -> np.ndarray:
    """Draw a five-pointed star (ss× supersampled, then downscaled = antialiased), float32 grayscale."""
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
    """Template correlation score (−1..1) at each star position (right to left)."""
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
    """Gradient magnitude (normalized): outline only, so filled/hollow stars and bright/dark backgrounds look the same."""
    import cv2

    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def star_edge_scores(bgr: np.ndarray) -> list[float]:
    """Like star_scores, but matching outlines (gradient magnitude). A gray hollow star on a bright sky scores only 0.2 against the grayscale template (early morning 2026-11-21);
    outline matching is not affected by fill color or background brightness."""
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
    """The row of red round icons below the stars while wanted (hints to change clothes, disguise, switch cars): centers at about y 79, x 1807/1841/1875,
    each about 260–390 px. More stable than the stars: streetlights and bright spots in the night sky can fool the star template (a gas-station streetlight at 0.76 on 2026-11-21), the red circles cannot."""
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
    """Wanted: ≥ 2 red icons, or the first star slot's outline matches closely (≥ 0.48), or the grayscale template matches closely (≥ 0.9) with two adjacent slots both somewhat similar (≥ 0.55).
    When the police lose you and search, the stars turn gray and hollow and the red icons disappear, and template scores are only about 0.6 (two gray stars on the morning of 2026-11-21:
    0.65/0.61, previously missed). False positives such as streetlights land in only one slot; only real stars make two slots match at once."""
    # outline matching (star_edge_scores): on 1,213 saved frames, wanted ≥ 0.52 and not wanted at most 0.41 → threshold 0.48
    if wanted_icons(bgr) >= 2 or star_edge_scores(bgr)[0] >= 0.48:
        return True
    sc = star_scores(bgr)
    return sc[0] >= 0.9 or (sc[0] >= 0.55 and sc[1] >= 0.55)


def wanted_level(bgr: np.ndarray, thr: float = 0.75) -> int:
    """Number of stars (0 = not wanted): count of consecutive successful matches from right to left."""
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
