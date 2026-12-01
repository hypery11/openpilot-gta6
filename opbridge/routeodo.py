#!/usr/bin/env python3
"""Use the "remaining route distance" on the game minimap as an odometer
to calibrate the optical-flow speed scale (speed_scale) online.

Why: the scale of optical-flow speed depends on the chase camera's height and pitch, and every car's chase camera differs.
Measured on a pickup on 2026-11-20 (daytime): true speed from the route distance 46.4 km/h, estimate only about 39.7 →
14% low, so the car kept going faster than the set speed.
The route distance (GTA6: "X.XX km" or "NNN m", top left of the minimap) is computed by the game itself; while driving
along the route, its decrease per second is the true speed.

  read_route_distance(bgr) → (metres, "km"|"m") or None (needs tesseract)
  SpeedScaleCalibrator: one window every 12 s compares "route distance
  decrease" with "integrated estimated speed" → nudges the scale

Windows where the route is recalculated (distance jumps), OCR misreads, or
the car leaves the route (distance doesn't decrease steadily) are discarded.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass

import numpy as np

from opgta6.paths import config_dir

LABEL_BOX = (36, 886, 240, 922)  # position of the route distance text on 1920x1080 (top left of the minimap)
STATE = config_dir() / "speed_scale.json"


def _tesseract(img: np.ndarray) -> str:
    import cv2

    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        cv2.imwrite(path, img)
        return subprocess.run(["tesseract", path, "-", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789."],
                              capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    finally:
        os.unlink(path)


def ocr_digits(gray: np.ndarray, thr: int = 215, patterns: tuple[str, ...] = (r"\d+(\.\d+)?",)) -> str | None:
    """Leading digits of a line of white text (grayscale) → the first tesseract result matching patterns; unreadable → None.

    Digit span: white (>= thr) columns, up to the first gap >= 6 px wide (the unit text follows).
    Reads once with each of three preprocessings, then majority vote (ties go to the soft threshold): soft threshold (also
    works on the light daytime minimap), inverted grayscale + Otsu (most accurate at night, only the outline survives in
    daytime), contrast stretch. (Hard threshold + nearest-neighbour
    upscaling got only 4/11: 8 and 5 often read as 3 and 9.)"""
    import cv2

    # Try template matching on the HUD font first (opbridge/hudocr.py:
    # 32/32, < 2 ms); fall back to tesseract only when unsure
    try:
        from opbridge.hudocr import read_number

        r = read_number(gray, thr)
        if r is not None and r[1] >= 0.7 and any(re.fullmatch(p, r[0]) for p in patterns):
            return r[0]
    except (OSError, KeyError, ValueError):
        pass  # no template file
    cols = (gray >= thr).sum(axis=0)
    xs = np.where(cols > 0)[0]
    if len(xs) < 5:
        return None
    end, run = None, 0
    for x in range(int(xs[0]), int(xs[-1]) + 1):
        run = run + 1 if cols[x] == 0 else 0
        if run >= 6:
            end = x - run + 1
            break
    if end is None:
        return None
    c8 = gray[:, max(0, int(xs[0]) - 3): end + 2]
    c = c8.astype(np.float32)

    def pad(img: np.ndarray, k: int, b: int) -> np.ndarray:
        return cv2.copyMakeBorder(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), b, b, b, b,
                                  cv2.BORDER_CONSTANT, value=255)

    # (1) soft threshold: only very bright pixels (text) turn black, the background and dark
    # text outline turn white, anti-aliasing kept (also works on the light daytime minimap)
    soft = (255.0 * (1.0 - np.clip((c - (float(thr) - 45.0)) / 80.0, 0.0, 1.0))).astype(np.uint8)
    _, v1 = cv2.threshold(pad(soft, 4, 20), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # (2) inverted grayscale + Otsu (most accurate on the dark night background; in daytime only the outline survives)
    _, v2 = cv2.threshold(pad(255 - c8, 4, 20), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # (3) contrast stretch
    lo, hi = np.percentile(c, 5), np.percentile(c, 99.5)
    v3 = pad((255 - np.clip((c - lo) / max(1.0, hi - lo) * 255, 0, 255)).astype(np.uint8), 5, 30)
    outs = []
    for img in (v1, v2, v3):
        out = _tesseract(img)
        if out and any(re.fullmatch(p, out) for p in patterns):
            outs.append(out)
    if not outs:
        return None
    # majority vote; ties go to the earlier one in priority order
    best = max(set(outs), key=lambda o: (outs.count(o), -outs.index(o)))
    return best


def read_route_distance(bgr: np.ndarray, thr: int = 215) -> tuple[float, str] | None:
    """Remaining route distance at the top left of the minimap → (metres, unit)."""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = LABEL_BOX
    out = ocr_digits(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), thr, (r"\d+\.\d{2}", r"\d{1,3}"))
    if out is None:
        return None
    if re.fullmatch(r"\d+\.\d{2}", out):
        return float(out) * 1000.0, "km"
    if re.fullmatch(r"\d{1,3}", out):
        return float(out), "m"
    return None


@dataclass
class CalibConfig:
    window_s: float = 12.0  # window length
    min_samples: int = 12  # minimum route-distance readings per window
    # estimated distance travelled must be at least this (the km display moves in 10 m steps → error < 17% above 60 m)
    min_est_m: float = 60.0
    max_resid_m: float = 12.0  # linear regression residual (distance jump = route recalculated)
    # Sane range for a single window's "true / estimated" ratio. 2026-11-20: near the destination the route distance dropped
    # slower than the distance driven (the route detours to the marker); measured 0.64 → the scale fell from 1.0 to 0.85 and
    # was saved → every later drive underestimated speed by 15%. Narrowed, and no learning near the destination
    ratio_range: tuple[float, float] = (0.8, 1.25)
    min_dist_m: float = 150.0  # route distance in the window below this (almost at the destination) → don't learn
    gain: float = 0.35  # how far to move towards the ratio per window (log space)
    scale_range: tuple[float, float] = (0.7, 1.6)
    jump_m: float = 60.0  # a single reading farther than this from the prediction → treated as a misread


class SpeedScaleCalibrator:
    def __init__(self, scale: float = 1.0, cfg: CalibConfig | None = None) -> None:
        self.cfg = cfg or CalibConfig()
        self.scale = scale
        self.gt: deque[tuple[float, float, float]] = deque()  # (time, route distance, estimated odometer at that time)
        self.est_total = 0.0  # integral of estimated speed (keeps accumulating; a window takes end minus start)
        self.t0: float | None = None
        self._last: tuple[float, float] | None = None  # previous estimated speed (for integration)
        self.updates = 0
        self.outliers = 0
        self.last_info = ""

    def reset_window(self, t: float) -> None:
        self.gt.clear()
        self.t0 = t

    def add_est(self, t: float, v: float) -> None:
        """Estimated speed (already multiplied by the current scale) → integrated into estimated distance."""
        if self._last is not None and 0 < t - self._last[0] < 0.5:
            self.est_total += 0.5 * (self._last[1] + max(0.0, v)) * (t - self._last[0])
        self._last = (t, max(0.0, v))
        if self.t0 is None:
            self.t0 = t

    def add_gt(self, t: float, dist_m: float) -> float | None:
        """One route-distance reading. Evaluates when the window is full; returns the new scale if it changed."""
        c = self.cfg
        if self.t0 is None:
            self.t0 = t
        if self.gt:
            tp, dp, ep = self.gt[-1]
            pred = dp - (self.est_total - ep)  # previous reading minus the estimated distance driven since
            if abs(dist_m - pred) > c.jump_m + 0.3 * (self.est_total - ep):
                # OCR occasionally misreads (about 1 in 10: 5→9, dropped decimal point) → drop just this
                # reading; only 3 mismatches in a row mean the route was recalculated → restart the window
                self.outliers += 1
                if self.outliers < 3:
                    return None
                self.reset_window(t)
        self.outliers = 0
        self.gt.append((t, dist_m, self.est_total))
        if t - self.t0 < c.window_s:
            return None
        out = self._evaluate()
        self.reset_window(t)
        return out

    def _evaluate(self) -> float | None:
        c = self.cfg
        a = np.array(self.gt) if self.gt else np.zeros((0, 3))
        est_m = float(a[-1, 2] - a[0, 2]) if len(a) else 0.0  # estimated distance over the same period
        if len(a) < c.min_samples or est_m < c.min_est_m:
            self.last_info = f"skip (n={len(a)}, est {est_m:.0f} m)"
            return None
        if float(a[:, 1].min()) < c.min_dist_m:
            self.last_info = f"skip (near the destination: {float(a[:, 1].min()):.0f} m)"
            return None
        coef = np.polyfit(a[:, 0], a[:, 1], 1)
        resid = float(np.std(a[:, 1] - np.polyval(coef, a[:, 0])))
        span = float(a[-1, 0] - a[0, 0])
        gt_m = -coef[0] * span
        if resid > c.max_resid_m or gt_m <= 0:
            self.last_info = f"skip (resid {resid:.0f} m, gt {gt_m:.0f} m)"
            return None
        ratio = gt_m / max(1e-3, est_m)
        if not c.ratio_range[0] <= ratio <= c.ratio_range[1]:
            self.last_info = f"skip (ratio {ratio:.2f})"
            return None
        new = float(np.clip(self.scale * ratio ** c.gain, *c.scale_range))
        self.last_info = f"gt {gt_m:.0f} m vs est {est_m:.0f} m (ratio {ratio:.2f})"
        self.scale = new
        self.updates += 1
        return new


def _read_state() -> dict:
    try:
        d = json.loads(STATE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load_scale(default: float = 1.0, profile: str = "gta-vcam") -> float:
    """Scale learned for this profile on the previous drive. Stored per profile: the simulator and GTA have different
    optical-flow scales, and a shared value contaminates both (2026-11-21: a simulator regression test picked up the 0.966
    learned in GTA and underestimated speed by 6%). The old format {"scale": x} was learned in GTA."""
    d = _read_state()
    v = d.get(profile)
    if v is None and profile == "gta-vcam":
        v = d.get("scale")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if 0.5 < v < 2.0 else default


def save_scale(scale: float, profile: str = "gta-vcam") -> None:
    try:
        d = _read_state()
        if "scale" in d and "gta-vcam" not in d:
            d["gta-vcam"] = d["scale"]
        d.pop("scale", None)
        d[profile] = round(scale, 4)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(d))
    except OSError:
        pass
