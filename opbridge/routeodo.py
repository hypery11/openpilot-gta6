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
import threading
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


def ocr_digits(gray: np.ndarray, thr: int = 215, patterns: tuple[str, ...] = (r"\d+(\.\d+)?",), accept: float = 0.7,
               clean_edges: bool = False, fallback: bool = True) -> str | None:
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

        r = read_number(gray, thr, clean_edges=clean_edges)
        if r is not None and r[0] == "":
            return None  # cut-off number (hudocr.CUT): tesseract guesses worse on these (replay 2026-12-22, see hudocr.CUT)
        if r is not None and r[1] >= accept and any(re.fullmatch(p, r[0]) for p in patterns):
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
        if out and any(re.fullmatch(p, out) for p in patterns):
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
    gave nothing, and RouteSpeedGuard had no route speed while the estimate read 46 km/h at a true 64-72. Only as a second try
    when the grey reading gives nothing: on pictures both read, they disagree 7 % of the time (the templates were made from grey),
    and of the extra readings 11 of 85 that could be checked were wrong (logs/services/label-fallback-eval.txt)."""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = LABEL_BOX
    crop = bgr[y0:y1, x0:x1]
    g = np.ascontiguousarray(crop.min(axis=2)) if darkest else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # 2026-12-25: edge cleanup + template answers from 0.6 (daytime templates score 0.61-0.68 on correct reads; below 0.7 the
    # tesseract fallback read 530 as 80, 39 as 89). 9 recordings D332-D343 at 4 Hz, judged against a robust line through all
    # readings: templates alone day 49.6 -> 80.7 % of pictures read, night/dawn 71.0 -> 94.2 %; D341 1 -> 74 %.
    # No tesseract fallback any more: with it the full reader (7 recordings, 2 Hz) read 73.3 % right and 12.0 % WRONG (5 -> 9,
    # 3 -> 5: 525 -> 925, 397 -> 596, D339's 3xx -> 5xx); templates alone now 86.6 % right, 0.14 % wrong (fallback kept: 89.1 / 1.6 %).
    out = ocr_digits(g, thr, (r"\d+\.\d{2}", r"\d{1,3}"), accept=0.6, clean_edges=True, fallback=False)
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
    # The scale belongs to the optical flow: no learning from a window in which fewer pictures than this gave a flow speed (the rest of the
    # estimate came from the pedals or the odometry). 68 drives replayed, small car: more than 25 % too fast 11.4 -> 6.5 % of the time,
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
    # route-distance readings used for one speed. 3.5 s is too short for the thresholds below: at a steady 17 m/s, read twice a
    # second, the 10 m steps of the display can make it 20
    window_s: float = 4.5
    min_samples: int = 5
    min_span_s: float = 3.0
    max_resid_m: float = 9.0  # the km display moves in 10 m steps (rms 3 m); more scatter = reroute or misreads
    min_inliers: float = 0.75
    max_age_s: float = 1.5  # no reading for this long -> no opinion
    # the route says we are faster by more than on_abs (m/s) and by on_rel -> take over; back within off_abs -> let go.
    # Until 2026-12-20: 4.0, 0.3, 2.0. On smooth motorways the optical flow is usable 1-14 % of the time; in D44 the estimate was
    # more than 25 % too low for 18 % of the time, and in a gentle bend (true 65-70 km/h, estimate 49-57) the car did not turn enough
    # and ran along the guard rail. With these values 6 % (replay). On 15 recordings with stops the mean error is smaller
    on_abs: float = 2.5
    on_rel: float = 0.17
    off_abs: float = 1.0
    # below fast_v the old values: there the estimate is better, and the route speed is mostly stop and go
    fast_v: float = 10.0
    slow_on_abs: float = 4.0
    slow_on_rel: float = 0.3
    slow_off_abs: float = 2.0
    max_v: float = 60.0
    # A reading the car cannot have reached since the last one (max_v, plus slack for the 10 m steps) is a misread. 2026-12-20, D54:
    # 2520 -> 2920 and 2490 -> 2 m, four within 4.5 s; the line fit gave up and the estimate fell to 28 km/h at a true 79, throttle on.
    # This many in a row that agree with each other = the route was recalculated
    slack_m: float = 30.0
    reroute_n: int = 3


class RouteSpeedGuard:
    """Catches a speed estimate that is far too low, using the route distance on the minimap.

    2026-12-19, unlit highway at night: only the car's own headlight pool was visible, optical flow and the model's
    odometry both read about 10 km/h at a true 46-77 km/h, so openpilot kept the throttle on until the car left the road.
    One direction only: the distance can shrink more slowly than we drive (detours, near the destination), so the route
    never proves that we are slower than estimated, and correcting downwards would make the car speed up.

    The route speed is an average, so it describes the middle of the window, 2-3 s ago. Taken as the present speed it kept
    the estimate at 33-44 km/h while the car had all but stopped, and the car went on braking in the middle of the road
    (first live night drive) -> floor() takes off what our own pedals have slowed the car by since then."""

    def __init__(self, cfg: RouteSpeedConfig | None = None) -> None:
        self.cfg = cfg or RouteSpeedConfig()
        self.gt: deque[tuple[float, float]] = deque()
        self.est: deque[tuple[float, float, float]] = deque()  # (time, estimate, expected deceleration <= 0)
        self.v_route: float | None = None  # speed along the route over the window (m/s)
        self.active = False
        self.activations = 0
        self.odd: list[tuple[float, float]] = []  # readings in a row that do not continue self.gt

    def add_est(self, t: float, v: float, a_pedals: float = 0.0) -> None:
        """a_pedals: deceleration to expect from our own pedals (state.pedal_decel, <= 0)."""
        self.est.append((t, max(0.0, v), min(0.0, a_pedals)))
        while self.est and t - self.est[0][0] > self.cfg.window_s + self.cfg.max_age_s:
            self.est.popleft()

    def add_gt(self, t: float, dist_m: float) -> None:
        c = self.cfg
        while self.gt and t - self.gt[0][0] > c.window_s:
            self.gt.popleft()
        if self.gt and not self._follows(self.gt[-1], t, dist_m):
            self.odd = [*self.odd, (t, dist_m)] if self.odd and self._follows(self.odd[-1], t, dist_m) else [(t, dist_m)]
            if len(self.odd) < c.reroute_n:
                return
            self.gt = deque(self.odd)
        else:
            self.gt.append((t, dist_m))
        self.odd = []
        self.v_route = self._fit()
        if self.v_route is None:
            self.active = False
            return
        lo, hi = self.gt[0][0], self.gt[-1][0]
        e = [v for te, v, _ in self.est if lo <= te <= hi]
        if not e:
            self.active = False
            return
        gap = self.v_route - float(np.mean(e))
        fast = self.v_route >= c.fast_v
        on = max(c.on_abs, c.on_rel * self.v_route) if fast else max(c.slow_on_abs, c.slow_on_rel * self.v_route)
        if self.active:
            self.active = gap > (c.off_abs if fast else c.slow_off_abs)
        elif gap > on:
            self.active = True
            self.activations += 1

    def _follows(self, last: tuple[float, float], t: float, dist_m: float) -> bool:
        """Could the car have got from the last reading to this one?"""
        c = self.cfg
        return last[1] - c.max_v * (t - last[0]) - c.slack_m <= dist_m <= last[1] + c.slack_m

    def _fit(self) -> float | None:
        """Median of pairwise slopes (single misreads do not matter); None when the readings do not form one line."""
        c = self.cfg
        a = np.array(self.gt)
        if len(a) < c.min_samples or a[-1, 0] - a[0, 0] < c.min_span_s:
            return None
        i, j = np.triu_indices(len(a), 1)
        dt = a[j, 0] - a[i, 0]
        k = dt > 1.0
        if not k.any():
            return None
        slope = float(np.median((a[j, 1] - a[i, 1])[k] / dt[k]))
        r = a[:, 1] - slope * a[:, 0]
        ok = np.abs(r - np.median(r)) <= c.max_resid_m
        if float(np.mean(ok)) < c.min_inliers:
            return None
        # a straight line through the good readings averages the 10 m steps of the display out better than the median slope
        slope = float(np.polyfit(a[ok, 0], a[ok, 1], 1)[0])
        return -slope if 0.0 <= -slope <= c.max_v else None

    def floor(self, t: float) -> float | None:
        """The speed we are at least doing, or None while the estimate agrees with the route or nothing can be read."""
        if not self.active or self.v_route is None or not self.gt or t - self.gt[-1][0] > self.cfg.max_age_s:
            return None
        t_mid = 0.5 * (self.gt[0][0] + self.gt[-1][0])
        v, t_prev = self.v_route, t_mid
        for te, _, a in self.est:
            if te > t_mid:
                v += a * min(0.2, te - t_prev)
                t_prev = te
        return max(0.0, v)


class TrueSpeedRatio:
    """True speed / estimated speed of this vehicle, for the cruise speed only (1.0 = the estimate is right, or not known yet).

    Tall vehicles have a higher chase camera: everything looks smaller and slower. 2026-12-19, lifted pickup: estimate 45-65 km/h
    at a true 80, for hours, because SpeedScaleCalibrator refuses ratios above 1.25. Correcting the estimate itself would be
    wrong: openpilot's picture is smaller by the same factor, so the curvature it asks for is 1.3-1.5 times too tight, and the
    two errors cancel in the steering. So the estimate stays, and the set speed is divided by this ratio.

    start: the ratio learned on the previous drive (load_ratio). Learning takes 25-110 s; 2026-12-19, D35: in that time the
    pickup took a bend at a true 70 km/h or more and crossed the median. With another car a remembered ratio is wrong on the
    slow side only, until two windows have shown the new one.

    A flow dropout makes the driven distance too short, so the ratio too high: 2026-12-20, D41, small car (true 1.0), dark smooth
    motorway: two such windows gave 1.45, the set speed fell from 60 to 41 and the car slowed down in fast traffic. A window with
    the flow in doubt for more than max_doubt of the time may therefore lower the ratio, but not raise it."""

    window_s, min_n, agree = 12.0, 12, 1.2
    lo, hi = 1.2, 2.0  # below lo = leave it alone; above hi = the estimate failed (unlit road), not a matter of scale
    min_est_mps, min_dist_m, resid_m = 4.0, 150.0, 15.0
    max_doubt = 0.5

    def __init__(self, start: float = 1.0) -> None:
        self.ratio = start if self.lo <= start <= self.hi else 1.0
        self.reset()

    def reset(self) -> None:
        """Maybe another vehicle: measure anew, but keep the ratio until then (usually we got back into the same one)."""
        self.gt: list[tuple[float, float, float, float]] = []  # (time, route distance, estimated distance driven, seconds in doubt)
        self.recent: deque[float] = deque(maxlen=2)
        self.driven, self._last = 0.0, None
        self.doubt, self._seen = 0.0, None

    def drop(self) -> None:
        """Reversing or turning around: the route distance means nothing, start the window again."""
        self.gt = []

    def set_speed(self, kph: float | None) -> float | None:
        """Wanted true speed -> what openpilot has to be set to. Whole km/h: the cruise buttons cannot reach 40.5."""
        return kph if kph is None or self.ratio == 1.0 else float(round(kph / self.ratio))

    def add_est(self, t: float, v: float | None, sure: bool = True) -> None:
        """v: speed from the flow, None = no reading; sure: see FlowDoubt."""
        if self._seen is not None and (not sure or t - self._seen > 0.5):
            self.doubt += t - self._seen
        self._seen = t
        if v is None:
            return
        if self._last is not None and 0.0 < t - self._last[0] < 0.5:
            self.driven += 0.5 * (self._last[1] + max(0.0, v)) * (t - self._last[0])
        self._last = (t, max(0.0, v))

    def add_gt(self, t: float, dist_m: float) -> float | None:
        """One route-distance reading; returns the ratio when it changes."""
        if self.gt and t - self.gt[-1][0] > 3.0:
            self.gt = []
        self.gt.append((t, dist_m, self.driven, self.doubt))
        if t - self.gt[0][0] < self.window_s:
            return None
        a, self.gt = np.array(self.gt), []
        span, est = a[-1, 0] - a[0, 0], a[-1, 2] - a[0, 2]
        if len(a) < self.min_n or est / span < self.min_est_mps:
            return None
        i, j = np.triu_indices(len(a), 1)
        k = a[j, 0] - a[i, 0] > 2.0
        slope = float(np.median(((a[j, 1] - a[i, 1])[k]) / ((a[j, 0] - a[i, 0])[k])))
        r = a[:, 1] - slope * a[:, 0]
        fits = np.abs(r - np.median(r)) <= self.resid_m
        if fits.mean() < 0.75 or a[fits, 1].min() < self.min_dist_m:
            return None  # new route, misreads, or almost there
        q = -slope * span / est
        if not 0.5 < q <= self.hi:
            self.recent.clear()
            return None
        if q >= self.lo and a[-1, 3] - a[0, 3] > self.max_doubt * span:
            return None
        self.recent.append(q)
        if len(self.recent) < 2 or max(self.recent) > self.agree * min(self.recent):
            return None
        q = float(np.sqrt(self.recent[0] * self.recent[1]))
        q = q if q >= self.lo else 1.0
        if abs(q / self.ratio - 1.0) < 0.05:
            return None
        self.ratio = q
        return q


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


def load_ratio(profile: str = "gta-vcam") -> float:
    """TrueSpeedRatio of the previous drive; 1.0 = none."""
    try:
        v = float(_read_state().get(f"{profile}:true_ratio", 1.0))
    except (TypeError, ValueError):
        return 1.0
    return v if TrueSpeedRatio.lo <= v <= TrueSpeedRatio.hi else 1.0


def save_ratio(ratio: float, profile: str = "gta-vcam") -> None:
    save_scale(ratio, f"{profile}:true_ratio")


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
