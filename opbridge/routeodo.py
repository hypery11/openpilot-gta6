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
import math
import threading
import os
import re
import subprocess
import tempfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from opbridge.actuators import BRAKE_GAIN, BRAKE_LEAST, BRAKE_START, ROLL_DECEL_V, ROLL_THROTTLE, self_stop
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


def ocr_digits(gray: np.ndarray, thr: int = 215, patterns: tuple[str, ...] = (r"\d+(\.\d+)?",), accept: float = 0.7,
               clean_edges: bool = False, fallback: bool = True, fits: Callable[[str], bool] | None = None,
               ends: Callable[[int], bool] | None = None) -> str | None:
    """Leading digits of a line of white text (grayscale) → the first tesseract result matching patterns; unreadable → None.

    Digit span: white (>= thr) columns, up to the first gap >= 6 px wide (the unit text follows).
    Reads once with each of three preprocessings, then majority vote (ties go to the soft threshold): soft threshold (also
    works on the light daytime minimap), inverted grayscale + Otsu (most accurate at night, only the outline survives in
    daytime), contrast stretch. fits: a result it refuses counts as not read. (Hard threshold + nearest-neighbour
    upscaling got only 4/11: 8 and 5 often read as 3 and 9.)"""
    import cv2

    # Try template matching on the HUD font first (opbridge/hudocr.py:
    # 32/32, < 2 ms); fall back to tesseract only when unsure
    try:
        from opbridge.hudocr import read_number

        r = read_number(gray, thr, clean_edges=clean_edges, ends=ends)
        if r is not None and r[0] == "":
            return None  # cut-off number (hudocr.CUT): tesseract guesses worse on these (replay 2026-12-22, see hudocr.CUT)
        if r is not None and r[1] >= accept and any(re.fullmatch(p, r[0]) for p in patterns) and (fits is None or fits(r[0])):
            return r[0]
    except (OSError, KeyError, ValueError):
        pass  # no template file
    if not fallback:
        return None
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
        if out and any(re.fullmatch(p, out) for p in patterns) and (fits is None or fits(out)):
            outs.append(out)
    if not outs:
        return None
    # majority vote; ties go to the earlier one in priority order
    best = max(set(outs), key=lambda o: (outs.count(o), -outs.index(o)))
    return best


def read_route_distance(bgr: np.ndarray, thr: int = 215, darkest: bool = False) -> tuple[float, str] | None:
    """Remaining route distance at the top left of the minimap → (metres, unit).

    darkest: read the darkest colour channel instead of the grey image. The white text stays white, the cyan route line drawn
    behind it turns dark (red channel). 2026-12-23, D173: on a ramp the line ran behind "1.97 公里" for 4 s, the grey reading
    gave nothing, and the speed estimate had no distance while it read 46 km/h at a true 64-72. Only as a second try
    when the grey reading gives nothing: on pictures both read, they disagree 7 % of the time (the templates were made from grey),
    and of the extra readings 11 of 85 that could be checked were wrong (logs/services/label-fallback-eval.txt)."""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = LABEL_BOX
    return read_route_label(bgr[y0:y1, x0:x1], thr, darkest)


def label_crop(nv12: np.ndarray) -> np.ndarray:
    """The part of a 1920x1080 NV12 picture that read_route_label needs (BGR)."""
    import cv2

    x0, y0, x1, y1 = LABEL_BOX
    return cv2.cvtColor(np.vstack([nv12[y0:y1, x0:x1], nv12[1080 + y0 // 2:1080 + y1 // 2, x0:x1]]), cv2.COLOR_YUV2BGR_NV12)


def _blank_behind(crop: np.ndarray, x: int, dark: float = 50.0, stroke: float = 60.0) -> bool:
    """Nothing written right behind column x of the label? By day the white of a digit can be too faint to be read, its black outline
    is not: "679" read as 6 and "177" as 1, four times in a row, and the destination seemed 6 m away (2026-12-30, D405, D406). Judged by
    the brightest channel, where the cyan route line behind the text is not dark. 5149 labels of 50 drives (scratch/op10/label_gap4.py):
    refuses 68 of 73 numbers that lost digits and 0.6 % of the right ones."""
    m = crop.max(axis=2).astype(int)
    g = m[8:29, x + 2:x + 5]
    if g.shape[1] < 2:
        return True
    low = g.min(axis=0)
    darker = float(np.median(m[:, 100:])) - np.sort(low)[1] > dark  # than the rest of the label
    return not (darker and np.sort(np.percentile(g, 90, axis=0) - low)[1] > stroke)  # and light and dark within a column: a stroke


def read_route_label(crop: np.ndarray, thr: int = 215, darkest: bool = False) -> tuple[float, str] | None:
    """read_route_distance for the piece LABEL_BOX of the picture (about 1 ms)."""
    import cv2

    g = np.ascontiguousarray(crop.min(axis=2)) if darkest else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # 2026-12-25: edge cleanup + template answers from 0.6 (daytime templates score 0.61-0.68 on correct reads; below 0.7 the
    # tesseract fallback read 530 as 80, 39 as 89). 9 recordings D332-D343 at 4 Hz, judged against a robust line through all
    # readings: templates alone day 49.6 -> 80.7 % of pictures read, night/dawn 71.0 -> 94.2 %; D341 1 -> 74 %.
    # No tesseract fallback any more: with it the full reader (7 recordings, 2 Hz) read 73.3 % right and 12.0 % WRONG (5 -> 9,
    # 3 -> 5: 525 -> 925, 397 -> 596, D339's 3xx -> 5xx); templates alone now 86.6 % right, 0.14 % wrong (fallback kept: 89.1 / 1.6 %).
    out = ocr_digits(g, thr, (r"\d+\.\d{2}", r"\d{1,3}"), accept=0.6, clean_edges=True, fallback=False, ends=lambda x: _blank_behind(crop, x))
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
    # The value stored for the next drive moves much more slowly. 2026-12-20: at sunset single windows pulled the scale down to the
    # 0.70 limit, it was stored, and the next drives started 17 % too slow. 90 windows of one car: the first window of a drive was off
    # by 12 % on average (worst 22) with the last value of the drive before, by 9 % (worst 13) with this; later windows do not care
    keep_gain: float = 0.05
    scale_range: tuple[float, float] = (0.7, 1.6)
    jump_m: float = 60.0  # a single reading farther than this from the prediction → treated as a misread
    # The scale belongs to the optical flow: no learning from a window in which fewer pictures than this gave a flow speed. 68 drives replayed, small car: more than 25 % too fast 11.4 -> 6.5 % of the time,
    # mean error 2.05 -> 1.85 m/s, more than 25 % too slow 9.0 -> 10.4 %; 0.3 and 0.7 were both worse
    min_flow: float = 0.5


class SpeedScaleCalibrator:
    def __init__(self, scale: float = 1.0, cfg: CalibConfig | None = None) -> None:
        self.cfg = cfg or CalibConfig()
        self.scale = scale
        self.keep = scale  # slow average of what the windows asked for: the start value of the next drive
        self.gt: deque[tuple[float, float, float]] = deque()  # (time, route distance, estimated odometer at that time)
        self.est_total = 0.0  # integral of estimated speed (keeps accumulating; a window takes end minus start)
        self.t0: float | None = None
        self._last: tuple[float, float] | None = None  # previous estimated speed (for integration)
        self.updates = 0
        self.outliers = 0
        self.last_info = ""
        self.pics = self.pics_flow = 0  # pictures in this window, and those with a flow speed

    def reset_window(self, t: float) -> None:
        self.gt.clear()
        self.t0 = t
        self.pics = self.pics_flow = 0

    def see_flow(self, ok: bool) -> None:
        """Once per picture: did the optical flow give a speed?"""
        self.pics += 1
        self.pics_flow += bool(ok)

    def add_est(self, t: float, v: float) -> None:
        """Speed from the optical flow (already multiplied by the current scale) → integrated into estimated distance."""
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
        if self.pics_flow < c.min_flow * self.pics:
            self.last_info = f"skip (flow in {self.pics_flow} of {self.pics} pictures)"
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
        self.keep = float(np.clip(self.keep * (self.scale * ratio / self.keep) ** c.keep_gain, *c.scale_range))
        self.scale = new
        self.updates += 1
        return new


@dataclass
class RouteSpeedConfig:
    fine_sd_m: float = 0.4  # the display shows whole metres below 1 km ...
    coarse_sd_m: float = 5.0  # ... and 10 m steps above
    gate_sd: float = 4.0  # further from the expected distance than this = a misread, or another route
    gate_m: float = 3.0  # but never closer than this (10 times that in the 10 m steps)
    reroute_n: int = 4  # this many in a row that agree with each other = another route: go on from there
    picture_late_s: float = 0.5  # the speed from the picture is this old (23 recorded drives)
    # Its error is slow (1.2 m/s for seconds at 60 km/h), so one picture of 20 a second says little; and it is a share of the speed: full
    # at picture_full, picture_low of it at a standstill. With the same error at every speed (until 2026-12-30) the picture hardly
    # counted after a start, the reading stood at "1.40 km" and we took 7 km/h for a true 19: openpilot asked for 2.5 times the curve
    # it needed and the car crossed the road (D403). More than a third too low after pulling away, 24 drives read in 10 m steps:
    # 24 % of the time, now 4 %, picture alone 5 % (in metres 11 %, 5 %, 5 %); scratch/op10/speed/coarse_eval.py
    picture_sd: float = 8.0
    picture_full: float = 16.0  # m/s
    picture_low: float = 0.15
    picture_usual: float = 1.5  # m/s; further off than this it counts for less and less (unlit roads: 10 km/h read at a true 61)
    alone_sd: float = 1.5  # the same while no distance can be read: follow the picture
    alone_s: float = 2.0
    # Never below this share of the picture's speed when that is at least floor_v: then we have left the route (D318, turning off it: the
    # distance shrank slowly, 10 km/h instead of 45). The picture was never that much too fast in 76 other drives
    floor_share: float = 0.6
    floor_v: float = 8.0
    # What the pedals do: throttle_accel x throttle - rolling - drag x speed (5023 moments of 24 drives, true speed from the metres); L2,
    # the released R2 and creeping: opbridge/actuators.py
    throttle_accel: float = 4.7
    throttle_lag_s: float = 0.3  # this late
    drag: float = 0.054
    rolling: float = 0.27  # hills and other cars: learned from there on, and forgotten within rolling_s
    rolling_s: float = 10.0
    accel_noise: float = 0.8  # what the pedals do not explain
    accel_noise_manual: float = 3.0  # somebody else is on the pedals
    hold_noise: float = 0.2  # how fast hills change


class RouteSpeed:
    """The car's speed from the picture, corrected by the distance to the destination on the minimap.

    The distance is the game's own number, shown in whole metres below 1 km: the best measure of speed there is. Until 2026-12-30 it
    only served as a lower limit when the picture read far too low (RouteSpeedGuard). The speed from the picture is off by 4.4 km/h
    (sd) for seconds at a time and 0.5 s late; openpilot corrected those errors as if they were real, so the true speed swung by as
    much, and the driving model carried on every slowing: "needless braking". With the distance the mean error is 1.7 instead of 3.7
    km/h (true speed from every second reading, the filter had only the others; better in 21 of 21 drives, scratch/op10/speed/est_split.py).

    A Kalman filter: way, speed and resistance (hills, the car) moved on by the pedals, corrected by both sources, each at the moment it belongs to. Without a
    destination it follows the picture."""

    def __init__(self, cfg: RouteSpeedConfig | None = None) -> None:
        self.cfg = cfg or RouteSpeedConfig()
        self.new: deque[tuple[float, float, bool]] = deque(maxlen=20)  # readings since the last step (reader thread)
        self.reset()

    def reset(self) -> None:
        self.new.clear()
        self.x: np.ndarray | None = None  # way (m), speed (m/s), resistance (m/s²)
        self.P = np.eye(3)
        self.past: deque[list[float]] = deque()  # [time, way, speed] of the last 1.5 s
        self.engine = self.brake = self.cut_s = 0.0
        self.t = 0.0
        self.zero: float | None = None  # way + distance left, constant while we follow one route
        self.odd: list[float] = []  # `zero` of readings in a row that do not fit
        self.good_t = -1e9  # last reading that did
        self.last: deque[tuple[float, float]] = deque()  # readings of the last second
        self.way: deque[tuple[float, float, float]] = deque()  # [time, distance, step of the display] of the last 3 s

    def see(self, t: float, dist_m: float, fine: bool) -> None:
        """A distance read from the picture of time t; fine: whole metres, not 10 m steps."""
        self.new.append((t, float(dist_m), bool(fine)))

    def step(self, t: float, v_pic: float, thr: float | None, brk: float) -> float:
        """v_pic: speed from the picture; thr, brk: the pedals we send (thr None = somebody else drives). Returns the speed."""
        c = self.cfg
        v_pic = max(0.0, v_pic)
        if self.x is None or t - self.t > 1.0 or t < self.t:
            self.reset()
            self.engine, self.brake = thr or 0.0, brk
            self.x, self.P, self.t = np.array([0.0, v_pic, -c.rolling]), np.diag([1.0, 4.0, 0.3]), t
        dt, self.t = t - self.t, t
        self.engine += dt / (c.throttle_lag_s + dt) * ((thr or 0.0) - self.engine)
        self.brake += dt / (c.throttle_lag_s + dt) * (brk - self.brake)
        cut = thr is not None and (thr < 0.8 * ROLL_THROTTLE or brk > 0.8 * BRAKE_LEAST)  # the game brakes by itself
        self.cut_s = self.cut_s + dt if cut else 0.0
        v, a = float(self.x[1]), 0.0
        if thr is not None:
            a = c.throttle_accel * self.engine - c.drag * v
            if self.brake > 0.5 * BRAKE_LEAST:
                a = min(a, c.rolling - BRAKE_START - BRAKE_GAIN * self.brake)
            if self.cut_s > c.throttle_lag_s:
                a = min(a, c.rolling - self_stop(v))
            a += self.x[2]
            if not cut and self.engine > 0.8 * ROLL_THROTTLE and v < ROLL_DECEL_V[0]:
                a = max(a, 0.0)  # it creeps: this throttle alone never stops the car
        keep = math.exp(-dt / c.rolling_s)
        self.x = np.array([self.x[0] + v * dt, max(0.0, v + a * dt), -c.rolling + keep * (self.x[2] + c.rolling)])
        f = np.array([[1.0, dt, 0.0], [0.0, 1.0, 0.0 if thr is None else dt], [0.0, 0.0, keep]])
        q = c.accel_noise_manual if thr is None else c.accel_noise
        self.P = f @ self.P @ f.T + np.diag([1e-4, q * q * dt, c.hold_noise ** 2 * dt])
        self.past.append([t, float(self.x[0]), float(self.x[1])])
        while len(self.past) > 2 and self.past[1][0] <= t - 1.5:
            self.past.popleft()
        e = v_pic - self._then(t - c.picture_late_s, 2)
        share = min(1.0, max(c.picture_low, max(float(self.x[1]), v_pic, self._shrinks()) / c.picture_full))
        self._correct(1, e, share * c.picture_sd * max(1.0, abs(e) / c.picture_usual) if t - self.good_t < c.alone_s else c.alone_sd)
        while self.new:
            self._distance(*self.new.popleft())
        if v_pic >= c.floor_v and self.x[1] < c.floor_share * v_pic:
            self._correct(1, c.floor_share * v_pic - self.x[1], 0.1)
            self.zero, self.odd, self.good_t = None, [], -1e9
        return float(self.x[1])

    def _distance(self, t: float, dist_m: float, fine: bool) -> None:
        c = self.cfg
        sd = c.fine_sd_m if fine else c.coarse_sd_m
        while self.last and t - self.last[0][0] > 1.0:
            self.last.popleft()
        grown = sum(dist_m > d + (1.5 if fine else 15.0) for _, d in self.last) > 1  # one smaller reading may be a misread
        self.last.append((t, dist_m))
        self.way.append((t, dist_m, 1.0 if fine else 10.0))
        while t - self.way[0][0] > 3.0:
            self.way.popleft()
        if grown:
            # Nobody gets further away by driving along the route: we drive away from the destination, or the route is a new one. Taken
            # as a way we did not make, it read 16 km/h at 39 (D318), and openpilot would have stepped on the throttle
            self.way.clear()
            self.zero, self.odd, self.good_t = None, [], -1e9
            return
        zero = self._then(t, 1) + dist_m
        if self.zero is not None:
            e = self.zero - zero  # > 0: further on than we thought
            if abs(e) <= max(c.gate_sd * math.sqrt(self.P[0, 0] + sd * sd), c.gate_m * (1.0 if fine else 10.0)):
                self.odd = []
                self.good_t = t
                self._correct(0, e, sd)
                return
        self.odd = [*(z for z in self.odd[-c.reroute_n:] if abs(z - zero) < 15.0), zero]
        if self.zero is None or len(self.odd) >= c.reroute_n:
            self.zero, self.odd = zero, []
            self.P[0, :] = self.P[:, 0] = 0.0
            self.P[0, 0] = sd * sd

    def left(self) -> float | None:
        """Metres to the destination now, None = not known; counted on for 3 s when the distance cannot be read."""
        if self.zero is None or self.x is None or self.t - self.good_t > 3.0:
            return None
        return max(0.0, self.zero - float(self.x[0]))

    def _shrinks(self) -> float:
        """At least this fast (m/s) the distance has gone down in the last 3 s, whatever we believe: on an unlit road the picture and with
        it our estimate can read 10 km/h at a true 61, and must not be trusted for being slow."""
        w = self.way
        if len(w) < 8 or self.t - w[-1][0] > 1.0:
            return 0.0
        first, last = sorted(d for _, d, _ in list(w)[:3])[1], sorted(d for _, d, _ in list(w)[-3:])[1]
        return max(0.0, first - last - w[-1][2]) / max(1.0, w[-1][0] - w[0][0])

    def _then(self, t: float, k: int) -> float:
        """Way (k = 1) or speed (k = 2) at time t."""
        return float(np.interp(t, [p[0] for p in self.past], [p[k] for p in self.past]))

    def _correct(self, k: int, e: float, sd: float) -> None:
        g = self.P[:, k] / (self.P[k, k] + sd * sd)
        self.P = self.P - np.outer(g, self.P[k, :])
        self.x = self.x + g * e
        self.x[1], self.x[2] = max(0.0, self.x[1]), min(1.5, max(-3.5, self.x[2]))
        for p in self.past:  # the past moves with it: a reading that comes late must not correct the same error twice
            p[1] += (g[0] - g[1] * (self.t - p[0])) * e
            p[2] += g[1] * e


_STATE_LOCK = threading.Lock()


def _read_state() -> dict:
    try:
        d = json.loads(STATE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def stored(profile: str = "gta-vcam") -> float | None:
    """The scale of the previous drive, None = never measured."""
    v = load_scale(-1.0, profile)
    return v if v > 0.0 else None


def load_body(profile: str = "gta-vcam") -> float | None:
    """Width of the car the stored scale belongs to (share of the picture), None = not known (opbridge/camheight.py)."""
    try:
        v = float(_read_state().get(f"{profile}:body"))
    except (TypeError, ValueError):
        return None
    return v if 0.05 < v < 0.6 else None


def save_body(width: float, profile: str = "gta-vcam") -> None:
    save_scale(width, f"{profile}:body")


def load_own_box(profile: str = "gta-vcam") -> tuple[float, ...] | None:
    """Our own car in the chase picture when the stored scale was measured: x0, y0, x1, y1 (shares of the picture, with the margins of
    the mask) and the margin at the top. None = not known."""
    try:
        v = tuple(float(x) for x in _read_state().get(f"{profile}:own_box"))
    except (TypeError, ValueError):
        return None
    return v if len(v) == 5 and 0.0 <= v[0] < v[2] <= 1.0 and 0.0 <= v[1] < v[3] <= 1.0 and abs(v[4]) < 0.2 else None


def save_own_box(box, profile: str = "gta-vcam") -> None:
    """box None: forget it (another vehicle, not measured yet)."""
    _save(f"{profile}:own_box", None if box is None else [round(float(x), 4) for x in box])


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
    _save(profile, round(scale, 4))


def _save(key: str, value) -> None:
    """Change one entry of the state file. The navigation thread and the main loop both write: one at a time, and never half a file."""
    try:
        with _STATE_LOCK:
            d = _read_state()
            if "scale" in d and "gta-vcam" not in d:
                d["gta-vcam"] = d["scale"]
            d.pop("scale", None)
            d[key] = value
            STATE.parent.mkdir(parents=True, exist_ok=True)
            tmp = STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(d))
            tmp.replace(STATE)
    except OSError:
        pass
